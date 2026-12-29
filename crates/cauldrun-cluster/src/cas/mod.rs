//! Local-first `SHA-256` Content-Addressed Storage ([`LocalCas`]) with crash-safe named
//! retention pins, bounded-disk LRU mark-and-sweep garbage collection ([`CasGcReport`]),
//! constant-memory streaming chunked I/O (`put_reader` / `get_writer`), streaming chunked
//! `ChaCha20-Poly1305` AEAD encryption, resumable partial uploads ([`ResumableUpload`]),
//! target-triple binary artifact keying ([`TargetArtifactKey`]), and the pluggable
//! [`BlobStoreBackend`] trait seam.
#![forbid(unsafe_code)]

pub mod fastcdc;

pub use fastcdc::{
    CHUNKED_MANIFEST_MAGIC, ChunkRef, ChunkedBlobManifest, DeltaSyncReport, FastCdcConfig,
    chunk_slice, compress_chunk, decompress_chunk, diff_missing_chunks, reassemble_from_chunks,
};

use crate::blob::STREAM_CHUNK_BYTES;
use crate::crypto::{EncryptedEnvelope, EnvelopeKey, aead_open, aead_seal};
use crate::policy::RetentionPolicy;
use crate::{BlobDigest, BlobStore, BlobStoreStats, ClusterError};
use cauldrun_core::hash::Sha256;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use zeroize::Zeroize;

const PIN_LEDGER_FILE: &str = "pins.ledger";
const PIN_LEDGER_HEADER: &str = "CAULDRUN-PINS-V1";
const STREAM_ENC_MAGIC: &[u8; 4] = b"CSTE";
const STREAM_ENC_VERSION: u8 = 1;
const AEAD_TAG_LEN: usize = 16;

static PIN_TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Pluggable content-addressed storage backend trait.
///
/// Implemented by local [`BlobStore`], [`LocalCas`], and optional presigned HTTP/TLS object
/// stores (`HttpPresignedCas` under `feature = "http-cas"`) without changing worker protocols.
pub trait BlobStoreBackend: Send + Sync {
    /// Verify `BlobDigest::compute(&data) == digest` and insert the blob, returning `true` when
    /// newly inserted or `false` if already present.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::DigestMismatch`] on digest mismatch or [`ClusterError::Io`] if
    /// persistence fails.
    fn put_verified(&self, digest: BlobDigest, data: Vec<u8>) -> Result<bool, ClusterError>;

    /// Fetch a cached blob by SHA-256 [`BlobDigest`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if backing storage cannot be read.
    fn get(&self, digest: &BlobDigest) -> Result<Option<Arc<[u8]>>, ClusterError>;

    /// Return `true` if `digest` is currently present in this store.
    fn contains(&self, digest: &BlobDigest) -> bool;

    /// Return the subset of `digests` absent from this store.
    fn missing(&self, digests: &[BlobDigest]) -> Vec<BlobDigest>;

    /// Remove `digest` from this store if present, returning `true` if an entry was removed.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if backing storage deletion fails.
    fn delete(&self, digest: &BlobDigest) -> Result<bool, ClusterError>;

    /// Snapshot current store capacity and deduplication metrics.
    fn stats(&self) -> BlobStoreStats;
}

impl BlobStoreBackend for BlobStore {
    fn put_verified(&self, digest: BlobDigest, data: Vec<u8>) -> Result<bool, ClusterError> {
        BlobStore::put_verified(self, digest, data)
    }

    fn get(&self, digest: &BlobDigest) -> Result<Option<Arc<[u8]>>, ClusterError> {
        Ok(BlobStore::get(self, digest))
    }

    fn contains(&self, digest: &BlobDigest) -> bool {
        BlobStore::contains(self, digest)
    }

    fn missing(&self, digests: &[BlobDigest]) -> Vec<BlobDigest> {
        BlobStore::missing(self, digests)
    }

    fn delete(&self, digest: &BlobDigest) -> Result<bool, ClusterError> {
        Ok(BlobStore::remove(self, digest))
    }

    fn stats(&self) -> BlobStoreStats {
        BlobStore::stats(self)
    }
}

/// Content-addressed key for compiled binary artifacts (such as compiled `.va` / `.osdi` models
/// or native kernels), binding `(source_digest, target_triple)` so heterogeneous clusters never
/// execute an incompatible host binary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetArtifactKey {
    /// SHA-256 digest of the canonical platform-neutral source artifact (e.g. Verilog-A source).
    pub source_digest: BlobDigest,
    /// Target platform triple (`"<arch>-<os>"`, e.g. `"aarch64-macos"`, `"x86_64-windows"`).
    pub target_triple: String,
}

impl TargetArtifactKey {
    /// Construct a key pairing `source_digest` with an explicit `target_triple`.
    pub fn new(source_digest: BlobDigest, target_triple: impl Into<String>) -> Self {
        Self {
            source_digest,
            target_triple: target_triple.into(),
        }
    }

    /// Construct a key for the current host architecture & OS.
    pub fn for_current_host(source_digest: BlobDigest) -> Self {
        Self::new(source_digest, host_target_triple())
    }

    /// Deterministic SHA-256 index digest for `(source_digest, target_triple)`.
    pub fn index_digest(&self) -> BlobDigest {
        let mut buf = Vec::with_capacity(64 + self.target_triple.len());
        buf.extend_from_slice(b"cauldrun-target-artifact-v1:");
        buf.extend_from_slice(self.source_digest.as_bytes());
        buf.extend_from_slice(self.target_triple.as_bytes());
        BlobDigest::compute(&buf)
    }
}

/// Canonical target identifier for the local host (`"<arch>-<os>"`).
#[inline]
pub fn host_target_triple() -> String {
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

/// Summary report returned by [`LocalCas::gc_unreferenced`] and [`LocalCas::gc_all_unpinned`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CasGcReport {
    /// Number of unpinned blobs deleted during garbage collection.
    pub blobs_reclaimed: usize,
    /// Total bytes freed across reclaimed blobs.
    pub bytes_reclaimed: u64,
    /// Number of pinned/referenced blobs preserved by the mark phase.
    pub pinned_preserved: usize,
    /// Total persistent CAS bytes remaining after garbage collection.
    pub remaining_bytes: u64,
}

/// Resumable chunked upload session for transferring large blobs over flaky WAN/Wi-Fi links
/// without restarting from byte `0` after an interruption.
#[derive(Debug)]
pub struct ResumableUpload<'a> {
    cas: &'a LocalCas,
    upload_id: String,
    expected_digest: Option<BlobDigest>,
    part_path: Option<PathBuf>,
    mem_buf: Vec<u8>,
    committed_bytes: u64,
}

impl<'a> ResumableUpload<'a> {
    /// Identifier of this resumable upload session.
    #[inline]
    pub fn upload_id(&self) -> &str {
        &self.upload_id
    }

    /// Number of contiguous bytes already durably committed (resume offset after reconnect).
    #[inline]
    pub const fn committed_bytes(&self) -> u64 {
        self.committed_bytes
    }

    /// Append `chunk` strictly at `offset == self.committed_bytes()`, advancing the durable
    /// committed offset.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `offset != self.committed_bytes()`, or
    /// [`ClusterError::Io`] on filesystem write failure.
    pub fn append_chunk(&mut self, offset: u64, chunk: &[u8]) -> Result<u64, ClusterError> {
        if offset != self.committed_bytes {
            return Err(ClusterError::Protocol {
                message: format!(
                    "resumable upload `{}` offset mismatch: expected {}, got {offset}",
                    self.upload_id, self.committed_bytes
                ),
            });
        }

        if let Some(ref path) = self.part_path {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            file.write_all(chunk)?;
            file.flush()?;
        } else {
            self.mem_buf.extend_from_slice(chunk);
        }

        self.committed_bytes = self.committed_bytes.saturating_add(chunk.len() as u64);
        Ok(self.committed_bytes)
    }

    /// Finalize this upload by computing/verifying its streaming SHA-256 digest and atomically
    /// promoting the artifact into [`LocalCas`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::DigestMismatch`] if `expected_digest` was provided and does not
    /// match the uploaded bytes, or [`ClusterError::Io`] on filesystem failure.
    pub fn finish(self) -> Result<(BlobDigest, u64), ClusterError> {
        let total = self.committed_bytes;

        if let Some(ref path) = self.part_path {
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; STREAM_CHUNK_BYTES];

            {
                let file = File::open(path)?;
                let mut reader = BufReader::with_capacity(STREAM_CHUNK_BYTES, file);
                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                }
            }

            let actual = BlobDigest::from_bytes(hasher.finalize());
            if let Some(expected) = self.expected_digest
                && actual != expected
            {
                let _ = fs::remove_file(path);
                return Err(ClusterError::DigestMismatch { expected, actual });
            }

            self.cas.persistent.promote_disk_file(path, actual, total)?;
            self.cas.touch_lru(actual);
            Ok((actual, total))
        } else {
            let actual = BlobDigest::compute(&self.mem_buf);
            if let Some(expected) = self.expected_digest
                && actual != expected
            {
                return Err(ClusterError::DigestMismatch { expected, actual });
            }

            self.cas.persistent.put_verified(actual, self.mem_buf)?;
            self.cas.touch_lru(actual);
            Ok((actual, total))
        }
    }

    /// Discard the partial upload file and cancel the session.
    pub fn abort(self) {
        if let Some(ref path) = self.part_path {
            let _ = fs::remove_file(path);
        }
    }
}

/// Standalone local-first `SHA-256` Content-Addressed Storage engine (`#![forbid(unsafe_code)]`),
/// usable directly without networking (for Layer 3.5 run ledgers, waveform pyramids, and compiled
/// model caches) or shared with peer workers.
///
/// Supports:
/// - Plaintext content-addressed blobs and `(source_sha256, target_triple)` compiled artifacts;
/// - Crash-safe named retention tags (`pin_tag` / `unpin_tag`), optional `max_cas_bytes` LRU
///   quota, and atomic mark-and-sweep [`Self::gc_unreferenced`];
/// - Constant-memory (`256 KiB` buffer) streaming [`Self::put_reader`] / [`Self::get_writer`],
///   streaming chunked `ChaCha20-Poly1305` encryption, and [`ResumableUpload`] partial recovery;
/// - Strict [`RetentionPolicy::RamOnly`] isolation keeping ephemeral blobs strictly in RAM.
#[derive(Debug)]
pub struct LocalCas {
    persistent: Arc<BlobStore>,
    ephemeral: Arc<BlobStore>,
    target_index: RwLock<HashMap<BlobDigest, BlobDigest>>,
    manifest_deps: RwLock<HashMap<BlobDigest, Vec<BlobDigest>>>,
    compressed_index: RwLock<HashMap<BlobDigest, (BlobDigest, u32, bool)>>,
    pins: RwLock<BTreeMap<String, BTreeSet<BlobDigest>>>,
    lru_ticks: RwLock<HashMap<BlobDigest, AtomicU64>>,
    access_clock: AtomicU64,
    max_cas_bytes: RwLock<Option<u64>>,
}

impl LocalCas {
    /// Create a purely in-memory [`LocalCas`] (zero filesystem I/O).
    pub fn in_memory() -> Self {
        Self {
            persistent: Arc::new(BlobStore::in_memory()),
            ephemeral: Arc::new(BlobStore::in_memory()),
            target_index: RwLock::new(HashMap::new()),
            manifest_deps: RwLock::new(HashMap::new()),
            compressed_index: RwLock::new(HashMap::new()),
            pins: RwLock::new(BTreeMap::new()),
            lru_ticks: RwLock::new(HashMap::new()),
            access_clock: AtomicU64::new(1),
            max_cas_bytes: RwLock::new(None),
        }
    }

    /// Create a disk-backed [`LocalCas`] storing persistent blobs under `dir` (and reloading any
    /// crash-persisted `pins.ledger` automatically) while keeping [`RetentionPolicy::RamOnly`]
    /// blobs strictly in RAM.
    pub fn with_disk_dir(dir: PathBuf) -> Self {
        let loaded_pins = load_pin_ledger(&dir).unwrap_or_default();

        Self {
            persistent: Arc::new(BlobStore::with_disk_dir(dir)),
            ephemeral: Arc::new(BlobStore::in_memory()),
            target_index: RwLock::new(HashMap::new()),
            manifest_deps: RwLock::new(HashMap::new()),
            compressed_index: RwLock::new(HashMap::new()),
            pins: RwLock::new(loaded_pins),
            lru_ticks: RwLock::new(HashMap::new()),
            access_clock: AtomicU64::new(1),
            max_cas_bytes: RwLock::new(None),
        }
    }

    /// Create a disk-backed [`LocalCas`] with an explicit persistent disk quota `max_cas_bytes`
    /// enforced by [`Self::gc_unreferenced`].
    pub fn with_disk_dir_and_quota(dir: PathBuf, max_cas_bytes: u64) -> Self {
        let cas = Self::with_disk_dir(dir);
        cas.set_max_cas_bytes(Some(max_cas_bytes));
        cas
    }

    /// Configure or clear the persistent CAS LRU quota (`max_cas_bytes`) enforced during
    /// [`Self::gc_unreferenced`].
    pub fn set_max_cas_bytes(&self, max_bytes: Option<u64>) {
        let mut guard = self
            .max_cas_bytes
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = max_bytes;
    }

    /// Read the currently configured persistent CAS byte quota (`None` = sweep all unpinned).
    pub fn max_cas_bytes(&self) -> Option<u64> {
        *self.max_cas_bytes.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Borrow the underlying persistent [`BlobStore`] (for sharing with peer workers).
    #[inline]
    pub fn persistent_store(&self) -> &Arc<BlobStore> {
        &self.persistent
    }

    /// Atomically attach (or replace) a named retention pin tag (such as `"tapeout-rev1"` or an
    /// active run ledger ID) protecting every digest in `digests` from garbage collection.
    ///
    /// Persisted atomically to `<disk_dir>/pins.ledger` when disk-backed.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `tag` is empty or contains newlines/tabs, or
    /// [`ClusterError::Io`] if atomic ledger persistence fails.
    pub fn pin_tag(
        &self,
        tag: impl Into<String>,
        digests: &[BlobDigest],
    ) -> Result<(), ClusterError> {
        let tag = tag.into();
        if tag.is_empty() || tag.contains('\n') || tag.contains('\r') || tag.contains('\t') {
            return Err(ClusterError::Protocol {
                message: "pin tag must be non-empty and free of control characters".into(),
            });
        }

        let set: BTreeSet<BlobDigest> = digests.iter().copied().collect();

        {
            let mut guard = self.pins.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(tag, set);

            if let Some(dir) = self.persistent.disk_dir() {
                persist_pin_ledger(dir, &guard)?;
            }
        }

        for &d in digests {
            self.touch_lru(d);
        }

        Ok(())
    }

    /// Remove a named retention pin tag so its previously pinned blobs become eligible for GC
    /// (unless referenced by another tag).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if atomic ledger persistence fails.
    pub fn unpin_tag(&self, tag: &str) -> Result<bool, ClusterError> {
        let mut guard = self.pins.write().unwrap_or_else(|e| e.into_inner());
        let removed = guard.remove(tag).is_some();

        if removed && let Some(dir) = self.persistent.disk_dir() {
            persist_pin_ledger(dir, &guard)?;
        }

        Ok(removed)
    }

    /// Return `true` if `digest` is currently protected by at least one named retention pin tag
    /// (directly or transitively through a pinned [`ChunkedBlobManifest`]).
    pub fn is_pinned(&self, digest: &BlobDigest) -> bool {
        let roots: Vec<BlobDigest> = {
            let guard = self.pins.read().unwrap_or_else(|e| e.into_inner());
            if guard.values().any(|set| set.contains(digest)) {
                return true;
            }
            guard.values().flat_map(|s| s.iter().copied()).collect()
        };

        for root in roots {
            if let Some(deps) = self.chunked_manifest_deps(&root)
                && deps.contains(digest)
            {
                return true;
            }
        }

        false
    }

    /// Snapshot all active named retention pin tags and their protected digests.
    pub fn pinned_tags(&self) -> BTreeMap<String, Vec<BlobDigest>> {
        let guard = self.pins.read().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().copied().collect()))
            .collect()
    }

    /// Run crash-safe mark-and-sweep garbage collection over persistent blobs.
    ///
    /// - Every blob protected by a named retention tag ([`Self::pin_tag`]) is **always preserved**.
    /// - If `max_cas_bytes` is `Some(quota)`, evicts unpinned blobs in strict LRU order until
    ///   total persistent bytes fit within `quota`.
    /// - If `max_cas_bytes` is `None`, sweeps all unpinned persistent blobs.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] on filesystem error.
    pub fn gc_unreferenced(&self) -> Result<CasGcReport, ClusterError> {
        let quota = self.max_cas_bytes();
        self.gc_with_target_quota(quota)
    }

    /// Sweep every unpinned persistent blob regardless of [`Self::max_cas_bytes`], preserving all
    /// pinned retention tags.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] on filesystem error.
    pub fn gc_all_unpinned(&self) -> Result<CasGcReport, ClusterError> {
        self.gc_with_target_quota(Some(0))
    }

    fn gc_with_target_quota(&self, target_quota: Option<u64>) -> Result<CasGcReport, ClusterError> {
        // Mark phase: collect all pinned roots and expand transitive chunk dependencies of any
        // pinned `ChunkedBlobManifest` so GC never reclaims live FastCDC chunks.
        let mut pinned_set: HashSet<BlobDigest> = {
            let guard = self.pins.read().unwrap_or_else(|e| e.into_inner());
            guard.values().flat_map(|s| s.iter().copied()).collect()
        };

        let roots: Vec<BlobDigest> = pinned_set.iter().copied().collect();
        for root in roots {
            if let Some(deps) = self.chunked_manifest_deps(&root) {
                for dep in deps {
                    pinned_set.insert(dep);
                }
            }
        }

        let all_blobs = self.persistent.list_digests_with_sizes();
        let lru_snapshot: HashMap<BlobDigest, u64> = {
            let guard = self.lru_ticks.read().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .map(|(&digest, tick)| (digest, tick.load(Ordering::Relaxed)))
                .collect()
        };

        let mut total_bytes = 0u64;
        let mut pinned_preserved = 0usize;
        let mut unpinned: Vec<(BlobDigest, u64, u64)> = Vec::new();

        for (digest, size) in all_blobs {
            total_bytes = total_bytes.saturating_add(size);
            if pinned_set.contains(&digest) {
                pinned_preserved += 1;
            } else {
                let tick = lru_snapshot.get(&digest).copied().unwrap_or(0);
                unpinned.push((digest, size, tick));
            }
        }

        // Oldest-accessed blobs evicted first.
        unpinned.sort_by_key(|&(_d, _sz, tick)| tick);

        let mut blobs_reclaimed = 0usize;
        let mut bytes_reclaimed = 0u64;

        for (digest, size, _tick) in unpinned {
            if let Some(quota) = target_quota
                && total_bytes <= quota
            {
                break;
            }

            // Re-check pin state immediately before deletion to remain safe under concurrent pinning.
            if self.is_pinned(&digest) {
                pinned_preserved += 1;
                continue;
            }

            if self.persistent.remove(&digest) {
                blobs_reclaimed += 1;
                bytes_reclaimed = bytes_reclaimed.saturating_add(size);
                total_bytes = total_bytes.saturating_sub(size);

                let mut lru = self.lru_ticks.write().unwrap_or_else(|e| e.into_inner());
                lru.remove(&digest);
            }
        }

        Ok(CasGcReport {
            blobs_reclaimed,
            bytes_reclaimed,
            pinned_preserved,
            remaining_bytes: total_bytes,
        })
    }

    /// Store a plaintext blob respecting `retention` (`RamOnly` never touches disk) and return
    /// its SHA-256 [`BlobDigest`].
    pub fn put_with_retention(&self, data: Vec<u8>, retention: RetentionPolicy) -> BlobDigest {
        let digest = match retention {
            RetentionPolicy::RamOnly { .. } => self.ephemeral.put(data),
            RetentionPolicy::DiskCache { .. } => self.persistent.put(data),
        };
        self.touch_lru(digest);
        digest
    }

    /// Stream a potentially multi-gigabyte blob from `reader` into `LocalCas` using a fixed
    /// `256 KiB` buffer, returning `(digest, total_bytes)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] on read or write failure.
    pub fn put_reader<R: Read>(
        &self,
        reader: &mut R,
        retention: RetentionPolicy,
    ) -> Result<(BlobDigest, u64), ClusterError> {
        let (digest, total) = match retention {
            RetentionPolicy::RamOnly { .. } => self.ephemeral.put_reader(reader)?,
            RetentionPolicy::DiskCache { .. } => self.persistent.put_reader(reader)?,
        };
        self.touch_lru(digest);
        Ok((digest, total))
    }

    /// Stream a stored blob directly to `writer` using a fixed `256 KiB` buffer while verifying
    /// its SHA-256 integrity.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::DigestMismatch`] on corruption or [`ClusterError::Io`] on I/O error.
    pub fn get_writer<W: Write>(
        &self,
        digest: &BlobDigest,
        writer: &mut W,
    ) -> Result<Option<u64>, ClusterError> {
        if let Some(n) = self.ephemeral.get_writer(digest, writer)? {
            self.touch_lru(*digest);
            return Ok(Some(n));
        }

        let res = self.persistent.get_writer(digest, writer)?;
        if res.is_some() {
            self.touch_lru(*digest);
        }
        Ok(res)
    }

    /// Begin or resume a chunked [`ResumableUpload`] session identified by `upload_id`.
    ///
    /// When disk-backed, calling this again with the same `upload_id` after an interrupted
    /// transfer automatically detects `<disk_dir>/uploads/<upload_id>.part` and resumes from
    /// [`ResumableUpload::committed_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `upload_id` contains path separators or is empty,
    /// or [`ClusterError::Io`] on filesystem failure.
    pub fn begin_resumable_upload(
        &self,
        upload_id: &str,
        expected_digest: Option<BlobDigest>,
    ) -> Result<ResumableUpload<'_>, ClusterError> {
        if upload_id.is_empty()
            || !upload_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            || upload_id.contains("..")
        {
            return Err(ClusterError::Protocol {
                message: format!("invalid resumable upload_id `{upload_id}`"),
            });
        }

        if let Some(dir) = self.persistent.disk_dir() {
            let uploads_dir = dir.join("uploads");
            fs::create_dir_all(&uploads_dir)?;

            let part_path = uploads_dir.join(format!("{upload_id}.part"));
            let committed_bytes = if part_path.is_file() {
                fs::metadata(&part_path)?.len()
            } else {
                0
            };

            Ok(ResumableUpload {
                cas: self,
                upload_id: upload_id.to_owned(),
                expected_digest,
                part_path: Some(part_path),
                mem_buf: Vec::new(),
                committed_bytes,
            })
        } else {
            Ok(ResumableUpload {
                cas: self,
                upload_id: upload_id.to_owned(),
                expected_digest,
                part_path: None,
                mem_buf: Vec::new(),
                committed_bytes: 0,
            })
        }
    }

    /// Retrieve a blob from either the RAM-only ephemeral tier or the persistent disk tier.
    pub fn get_plain(&self, digest: &BlobDigest) -> Option<Arc<[u8]>> {
        let found = self
            .ephemeral
            .get(digest)
            .or_else(|| self.persistent.get(digest));

        if found.is_some() {
            self.touch_lru(*digest);
        }

        found
    }

    /// Client-side encrypt `plaintext` into an [`EncryptedEnvelope`] for `authorized_zones`, store
    /// ONLY the ciphertext envelope under `retention`, and return `(envelope_digest, plaintext_digest)`.
    pub fn put_encrypted(
        &self,
        plaintext: &[u8],
        aad: &[u8],
        dek: &EnvelopeKey,
        nonce: [u8; 12],
        authorized_zones: &[(&str, &EnvelopeKey)],
        retention: RetentionPolicy,
    ) -> (BlobDigest, BlobDigest) {
        let envelope = EncryptedEnvelope::seal(plaintext, aad, dek, nonce, authorized_zones);
        let plaintext_digest = envelope.plaintext_digest;
        let envelope_bytes = envelope.to_bytes();
        let envelope_digest = self.put_with_retention(envelope_bytes, retention);
        (envelope_digest, plaintext_digest)
    }

    /// Fetch an [`EncryptedEnvelope`] by `envelope_digest` and decrypt it using `(zone, kek)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the envelope is missing or malformed,
    /// [`ClusterError::UnauthorizedTrustZone`] if `zone` is not authorized, or
    /// [`ClusterError::EnvelopeAuthFailed`] if AEAD or plaintext-digest verification fails.
    pub fn get_decrypted(
        &self,
        envelope_digest: &BlobDigest,
        zone: &str,
        kek: &EnvelopeKey,
    ) -> Result<Vec<u8>, ClusterError> {
        let raw = self
            .get_plain(envelope_digest)
            .ok_or_else(|| ClusterError::Protocol {
                message: format!("encrypted envelope {envelope_digest} not found in LocalCas"),
            })?;
        let env = EncryptedEnvelope::from_bytes(&raw)?;
        env.open(zone, kek)
    }

    /// Stream-encrypt a potentially multi-gigabyte artifact from `reader` using chunked
    /// `ChaCha20-Poly1305` AEAD (`256 KiB` frames, unique per-chunk nonces, explicit final-chunk
    /// authentication preventing truncation/reordering), storing ONLY ciphertext in `LocalCas`.
    ///
    /// Returns `(ciphertext_digest, plaintext_digest, plaintext_bytes)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] or [`ClusterError::Io`] on encryption or I/O failure.
    pub fn put_encrypted_reader<R: Read>(
        &self,
        reader: &mut R,
        aad: &[u8],
        dek: &EnvelopeKey,
        base_nonce: [u8; 12],
        authorized_zones: &[(&str, &EnvelopeKey)],
        retention: RetentionPolicy,
    ) -> Result<(BlobDigest, BlobDigest, u64), ClusterError> {
        let mut header = Vec::with_capacity(128 + aad.len());
        header.extend_from_slice(STREAM_ENC_MAGIC);
        header.push(STREAM_ENC_VERSION);
        header.extend_from_slice(&base_nonce);
        header.extend_from_slice(&(aad.len() as u32).to_le_bytes());
        header.extend_from_slice(aad);
        header.extend_from_slice(&(authorized_zones.len() as u32).to_le_bytes());

        for (idx, &(zone, kek)) in authorized_zones.iter().enumerate() {
            let mut wrap_nonce = base_nonce;
            wrap_nonce[0] ^= 0x5A;
            let idx_b = (idx as u32).to_le_bytes();
            wrap_nonce[8] ^= idx_b[0];
            wrap_nonce[9] ^= idx_b[1];
            wrap_nonce[10] ^= idx_b[2];
            wrap_nonce[11] ^= idx_b[3];

            let mut wrap_aad = Vec::with_capacity(24 + zone.len());
            wrap_aad.extend_from_slice(b"cauldrun-stream-wrap-v1:");
            wrap_aad.extend_from_slice(zone.as_bytes());

            let wrapped = aead_seal(kek, &wrap_nonce, &wrap_aad, dek.as_bytes())?;
            let z = zone.as_bytes();
            header.extend_from_slice(&(z.len() as u32).to_le_bytes());
            header.extend_from_slice(z);
            header.extend_from_slice(&wrap_nonce);
            header.extend_from_slice(&wrapped);
        }

        struct EncryptingStreamReader<'a, R: Read> {
            inner: &'a mut R,
            dek: &'a EnvelopeKey,
            base_nonce: [u8; 12],
            aad: &'a [u8],
            plain_hasher: Sha256,
            plain_bytes: u64,
            chunk_idx: u64,
            eof_sent: bool,
            out_buf: Vec<u8>,
            out_pos: usize,
            read_buf: Vec<u8>,
            next_buf: Vec<u8>,
            buffered_len: Option<usize>,
        }

        impl<R: Read> EncryptingStreamReader<'_, R> {
            fn fill_chunk(&mut self) -> std::io::Result<bool> {
                if self.eof_sent {
                    return Ok(false);
                }

                // Read current chunk (either prefetched from previous iteration or fresh).
                let cur_len = if let Some(n) = self.buffered_len.take() {
                    n
                } else {
                    read_full_chunk(self.inner, &mut self.read_buf)?
                };

                // Peek ahead one chunk so we know definitively if `cur` is the final chunk.
                let next_len = if cur_len == 0 {
                    0
                } else {
                    read_full_chunk(self.inner, &mut self.next_buf)?
                };
                let is_final = next_len == 0;

                if !is_final {
                    self.buffered_len = Some(next_len);
                } else {
                    self.eof_sent = true;
                }

                let plain_slice = &self.read_buf[..cur_len];
                self.plain_hasher.update(plain_slice);
                self.plain_bytes = self.plain_bytes.saturating_add(cur_len as u64);

                let chunk_nonce = derive_stream_chunk_nonce(&self.base_nonce, self.chunk_idx);
                let chunk_aad = build_stream_chunk_aad(self.chunk_idx, is_final, self.aad);

                let sealed = aead_seal(self.dek, &chunk_nonce, &chunk_aad, plain_slice)
                    .map_err(|err| std::io::Error::other(err.to_string()))?;

                self.out_buf.clear();
                self.out_pos = 0;
                self.out_buf.push(u8::from(is_final));
                self.out_buf
                    .extend_from_slice(&(sealed.len() as u32).to_le_bytes());
                self.out_buf.extend_from_slice(&sealed);
                self.chunk_idx = self.chunk_idx.saturating_add(1);

                if !is_final {
                    std::mem::swap(&mut self.read_buf, &mut self.next_buf);
                }

                Ok(true)
            }
        }

        impl<R: Read> Read for EncryptingStreamReader<'_, R> {
            fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
                while self.out_pos >= self.out_buf.len() {
                    if !self.fill_chunk()? {
                        return Ok(0);
                    }
                }

                let avail = self.out_buf.len() - self.out_pos;
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + take]);
                self.out_pos += take;
                Ok(take)
            }
        }

        let mut enc_reader = EncryptingStreamReader {
            inner: reader,
            dek,
            base_nonce,
            aad,
            plain_hasher: Sha256::new(),
            plain_bytes: 0,
            chunk_idx: 0,
            eof_sent: false,
            out_buf: header,
            out_pos: 0,
            read_buf: vec![0u8; STREAM_CHUNK_BYTES],
            next_buf: vec![0u8; STREAM_CHUNK_BYTES],
            buffered_len: None,
        };

        let (ct_digest, _ct_len) = self.put_reader(&mut enc_reader, retention)?;
        let pt_digest = BlobDigest::from_bytes(enc_reader.plain_hasher.finalize());
        let pt_bytes = enc_reader.plain_bytes;

        Ok((ct_digest, pt_digest, pt_bytes))
    }

    /// Stream-decrypt an artifact previously stored by [`Self::put_encrypted_reader`] directly
    /// into `writer` with constant `~256 KiB` RAM overhead, verifying every chunk's Poly1305 tag
    /// and the final-chunk terminator flag.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::UnauthorizedTrustZone`], [`ClusterError::EnvelopeAuthFailed`],
    /// [`ClusterError::Protocol`], or [`ClusterError::Io`] on failure.
    pub fn get_decrypted_writer<W: Write>(
        &self,
        ciphertext_digest: &BlobDigest,
        zone: &str,
        kek: &EnvelopeKey,
        writer: &mut W,
    ) -> Result<(BlobDigest, u64), ClusterError> {
        let mut source: Box<dyn Read> = if let Some(mem) = self.ephemeral.get(ciphertext_digest) {
            Box::new(std::io::Cursor::new(mem))
        } else if let Some(dir) = self.persistent.disk_dir() {
            let path = crate::blob::blob_file_path(dir, *ciphertext_digest);
            if path.is_file() {
                Box::new(BufReader::with_capacity(
                    STREAM_CHUNK_BYTES,
                    File::open(path)?,
                ))
            } else if let Some(mem) = self.persistent.get(ciphertext_digest) {
                Box::new(std::io::Cursor::new(mem))
            } else {
                return Err(ClusterError::Protocol {
                    message: format!("encrypted stream blob {ciphertext_digest} not found"),
                });
            }
        } else if let Some(mem) = self.persistent.get(ciphertext_digest) {
            Box::new(std::io::Cursor::new(mem))
        } else {
            return Err(ClusterError::Protocol {
                message: format!("encrypted stream blob {ciphertext_digest} not found"),
            });
        };

        self.touch_lru(*ciphertext_digest);

        let mut magic = [0u8; 4];
        source.read_exact(&mut magic)?;
        if &magic != STREAM_ENC_MAGIC {
            return Err(ClusterError::Protocol {
                message: "invalid encrypted stream magic".into(),
            });
        }

        let mut ver = [0u8; 1];
        source.read_exact(&mut ver)?;
        if ver[0] != STREAM_ENC_VERSION {
            return Err(ClusterError::Protocol {
                message: "unsupported encrypted stream version".into(),
            });
        }

        let mut base_nonce = [0u8; 12];
        source.read_exact(&mut base_nonce)?;

        let aad_len = read_u32_le(&mut source)? as usize;
        if aad_len > 1024 * 1024 {
            return Err(ClusterError::Protocol {
                message: "encrypted stream AAD exceeds 1 MiB".into(),
            });
        }
        let mut aad = vec![0u8; aad_len];
        source.read_exact(&mut aad)?;

        let zone_count = read_u32_le(&mut source)? as usize;
        if zone_count > 1024 {
            return Err(ClusterError::Protocol {
                message: "encrypted stream zone count exceeds limit".into(),
            });
        }

        let mut matched_wrap: Option<([u8; 12], Vec<u8>)> = None;
        for _ in 0..zone_count {
            let z_len = read_u32_le(&mut source)? as usize;
            if z_len > 1024 {
                return Err(ClusterError::Protocol {
                    message: "encrypted stream zone name exceeds limit".into(),
                });
            }
            let mut z_bytes = vec![0u8; z_len];
            source.read_exact(&mut z_bytes)?;
            let z_name = String::from_utf8(z_bytes).map_err(|_| ClusterError::Protocol {
                message: "invalid UTF-8 zone name in encrypted stream".into(),
            })?;

            let mut wrap_nonce = [0u8; 12];
            source.read_exact(&mut wrap_nonce)?;

            let mut wrapped = vec![0u8; 32 + AEAD_TAG_LEN];
            source.read_exact(&mut wrapped)?;

            if z_name == zone {
                matched_wrap = Some((wrap_nonce, wrapped));
            }
        }

        let Some((wrap_nonce, wrapped)) = matched_wrap else {
            return Err(ClusterError::UnauthorizedTrustZone {
                zone: zone.to_owned(),
            });
        };

        let mut wrap_aad = Vec::with_capacity(24 + zone.len());
        wrap_aad.extend_from_slice(b"cauldrun-stream-wrap-v1:");
        wrap_aad.extend_from_slice(zone.as_bytes());

        let mut dek_vec = aead_open(kek, &wrap_nonce, &wrap_aad, &wrapped)?;
        if dek_vec.len() != 32 {
            dek_vec.zeroize();
            return Err(ClusterError::EnvelopeAuthFailed);
        }
        let mut dek_bytes = [0u8; 32];
        dek_bytes.copy_from_slice(&dek_vec);
        dek_vec.zeroize();
        let dek = EnvelopeKey::from_bytes(dek_bytes);
        dek_bytes.zeroize();

        let mut plain_hasher = Sha256::new();
        let mut total_plain = 0u64;
        let mut chunk_idx = 0u64;

        loop {
            let mut flag = [0u8; 1];
            source.read_exact(&mut flag)?;
            let is_final = flag[0] != 0;

            let ct_len = read_u32_le(&mut source)? as usize;
            if !(AEAD_TAG_LEN..=STREAM_CHUNK_BYTES + AEAD_TAG_LEN).contains(&ct_len) {
                return Err(ClusterError::Protocol {
                    message: format!("invalid encrypted stream chunk length {ct_len}"),
                });
            }

            let mut ct = vec![0u8; ct_len];
            source.read_exact(&mut ct)?;

            let chunk_nonce = derive_stream_chunk_nonce(&base_nonce, chunk_idx);
            let chunk_aad = build_stream_chunk_aad(chunk_idx, is_final, &aad);
            let plain = aead_open(&dek, &chunk_nonce, &chunk_aad, &ct)?;

            plain_hasher.update(&plain);
            writer.write_all(&plain)?;
            total_plain = total_plain.saturating_add(plain.len() as u64);
            chunk_idx = chunk_idx.saturating_add(1);

            if is_final {
                break;
            }
        }

        writer.flush()?;
        Ok((BlobDigest::from_bytes(plain_hasher.finalize()), total_plain))
    }

    /// Store a compiled binary artifact indexed by `(source_sha256, target_triple)` so
    /// heterogeneous machines retrieve only binaries matching their own host triple.
    pub fn put_target_artifact(&self, key: &TargetArtifactKey, binary: Vec<u8>) -> BlobDigest {
        let bin_digest = self.persistent.put(binary);
        let mut idx = self.target_index.write().unwrap_or_else(|e| e.into_inner());
        idx.insert(key.index_digest(), bin_digest);
        drop(idx);
        self.touch_lru(bin_digest);
        bin_digest
    }

    /// Retrieve a compiled binary artifact matching `(source_sha256, target_triple)`, or `None`
    /// if no binary has been built for that target triple yet.
    pub fn get_target_artifact(&self, key: &TargetArtifactKey) -> Option<Arc<[u8]>> {
        let bin_digest = {
            let idx = self.target_index.read().unwrap_or_else(|e| e.into_inner());
            *idx.get(&key.index_digest())?
        };
        self.touch_lru(bin_digest);
        self.persistent.get(&bin_digest)
    }

    /// Partition `data` with normalized Gear-hash `FastCDC`, optionally compress compressible
    /// chunks with automatic passthrough for incompressible chunks, store all chunks and the
    /// canonical [`ChunkedBlobManifest`] under `retention`, and return
    /// `(manifest_digest, manifest)`.
    ///
    /// Pinning `manifest_digest` via [`Self::pin_tag`] (or [`Self::pin_chunked_blob`])
    /// automatically protects both the manifest and every chunk it references during garbage
    /// collection.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `config` is invalid.
    pub fn put_chunked_blob(
        &self,
        data: &[u8],
        config: &FastCdcConfig,
        retention: RetentionPolicy,
    ) -> Result<(BlobDigest, ChunkedBlobManifest), ClusterError> {
        let mut manifest = chunk_slice(data, config)?;
        let mut processed: HashMap<BlobDigest, (BlobDigest, u32, bool)> =
            HashMap::with_capacity(manifest.chunks.len());

        for chunk in &mut manifest.chunks {
            if let Some(&(stored_digest, stored_len, compressed)) = processed.get(&chunk.digest) {
                chunk.stored_digest = stored_digest;
                chunk.stored_len = stored_len;
                chunk.compressed = compressed;
                continue;
            }

            let slice = chunk.slice(data).ok_or_else(|| ClusterError::Protocol {
                message: "FastCDC chunk bounds out of range".into(),
            })?;

            if config.compress_chunks {
                let cached = {
                    let guard = self
                        .compressed_index
                        .read()
                        .unwrap_or_else(|e| e.into_inner());
                    guard.get(&chunk.digest).copied()
                };

                if let Some((stored_digest, stored_len, compressed)) = cached
                    && self.contains(&stored_digest)
                {
                    self.touch_lru(stored_digest);
                    chunk.stored_digest = stored_digest;
                    chunk.stored_len = stored_len;
                    chunk.compressed = compressed;
                } else {
                    let encoded = compress_chunk(slice);
                    if encoded.len() < slice.len() {
                        let stored_len =
                            u32::try_from(encoded.len()).map_err(|_| ClusterError::Protocol {
                                message: "compressed chunk length exceeds u32".into(),
                            })?;
                        let stored_digest = self.put_with_retention(encoded, retention);
                        chunk.stored_digest = stored_digest;
                        chunk.stored_len = stored_len;
                        chunk.compressed = true;
                    } else {
                        if !self.contains(&chunk.digest) {
                            let _ = self.put_with_retention(slice.to_vec(), retention);
                        } else {
                            self.touch_lru(chunk.digest);
                        }
                        chunk.stored_digest = chunk.digest;
                        chunk.stored_len = chunk.raw_len;
                        chunk.compressed = false;
                    }

                    let mut guard = self
                        .compressed_index
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    guard.insert(
                        chunk.digest,
                        (chunk.stored_digest, chunk.stored_len, chunk.compressed),
                    );
                }
            } else {
                if !self.contains(&chunk.digest) {
                    let _ = self.put_with_retention(slice.to_vec(), retention);
                } else {
                    self.touch_lru(chunk.digest);
                }
                chunk.stored_digest = chunk.digest;
                chunk.stored_len = chunk.raw_len;
                chunk.compressed = false;
            }

            processed.insert(
                chunk.digest,
                (chunk.stored_digest, chunk.stored_len, chunk.compressed),
            );
        }

        let manifest_bytes = manifest.to_bytes();
        let manifest_digest = self.put_with_retention(manifest_bytes, retention);
        self.register_manifest_deps(manifest_digest, manifest.unique_stored_digests());

        Ok((manifest_digest, manifest))
    }

    /// Retrieve and decode a stored [`ChunkedBlobManifest`] by `manifest_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the stored bytes are not a valid manifest.
    pub fn get_chunked_manifest(
        &self,
        manifest_digest: &BlobDigest,
    ) -> Result<Option<ChunkedBlobManifest>, ClusterError> {
        let Some(raw) = self.get_plain(manifest_digest) else {
            return Ok(None);
        };

        let manifest = ChunkedBlobManifest::from_bytes(&raw)?;
        self.register_manifest_deps(*manifest_digest, manifest.unique_stored_digests());
        Ok(Some(manifest))
    }

    /// Reconstruct a chunked blob from its stored [`ChunkedBlobManifest`] and chunks, verifying
    /// every chunk's `SHA-256` and the full reassembled blob's `SHA-256`.
    ///
    /// Returns `Ok(None)` if `manifest_digest` is not present in this store.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the manifest or any referenced chunk is missing or
    /// malformed, or [`ClusterError::DigestMismatch`] on integrity failure.
    pub fn get_chunked_blob(
        &self,
        manifest_digest: &BlobDigest,
    ) -> Result<Option<Vec<u8>>, ClusterError> {
        let Some(manifest) = self.get_chunked_manifest(manifest_digest)? else {
            return Ok(None);
        };

        let rebuilt = reassemble_from_chunks(&manifest, |chunk| {
            self.get_plain(&chunk.stored_digest)
                .ok_or_else(|| ClusterError::Protocol {
                    message: format!(
                        "missing FastCDC chunk {} (stored {}) in LocalCas",
                        chunk.digest, chunk.stored_digest
                    ),
                })
        })?;

        Ok(Some(rebuilt))
    }

    /// Return the unique CAS chunk `stored_digest`s referenced by `manifest` that are absent from
    /// this [`LocalCas`].
    pub fn missing_chunk_digests(&self, manifest: &ChunkedBlobManifest) -> Vec<BlobDigest> {
        let mut seen = HashSet::new();
        let mut missing = Vec::new();

        for chunk in &manifest.chunks {
            if !self.contains(&chunk.stored_digest) && seen.insert(chunk.stored_digest) {
                missing.push(chunk.stored_digest);
            }
        }

        missing
    }

    /// Synchronize only the missing chunks (and manifest if absent) of `manifest` from `peer` into
    /// `self` under `retention`, verifying every transferred chunk's `SHA-256` and returning a
    /// [`DeltaSyncReport`] with exact wire-byte transfer telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `peer` is missing a required chunk,
    /// [`ClusterError::DigestMismatch`] if a transferred chunk fails `SHA-256` verification, or
    /// [`ClusterError::Io`] on storage failure.
    pub fn sync_delta_from_peer<B: BlobStoreBackend + ?Sized>(
        &self,
        peer: &B,
        manifest: &ChunkedBlobManifest,
        retention: RetentionPolicy,
    ) -> Result<DeltaSyncReport, ClusterError> {
        let missing = self.missing_chunk_digests(manifest);
        let mut bytes_transferred = 0u64;

        for digest in &missing {
            let payload = peer.get(digest)?.ok_or_else(|| ClusterError::Protocol {
                message: format!("peer missing FastCDC chunk {digest}"),
            })?;

            let actual = BlobDigest::compute(&payload);
            if actual != *digest {
                return Err(ClusterError::DigestMismatch {
                    expected: *digest,
                    actual,
                });
            }

            bytes_transferred = bytes_transferred.saturating_add(payload.len() as u64);
            let _ = self.put_with_retention(payload.to_vec(), retention);
        }

        let manifest_bytes = manifest.to_bytes();
        let manifest_digest = BlobDigest::compute(&manifest_bytes);

        if !self.contains(&manifest_digest) {
            bytes_transferred = bytes_transferred.saturating_add(manifest_bytes.len() as u64);
            let _ = self.put_with_retention(manifest_bytes, retention);
        } else {
            self.touch_lru(manifest_digest);
        }

        self.register_manifest_deps(manifest_digest, manifest.unique_stored_digests());

        let chunks_transferred = missing.len();
        let total_chunks = manifest.chunks.len();
        let chunks_reused = total_chunks.saturating_sub(chunks_transferred);

        Ok(DeltaSyncReport {
            blob_digest: manifest.blob_digest,
            manifest_digest,
            total_chunks,
            chunks_transferred,
            chunks_reused,
            bytes_transferred,
            total_logical_bytes: manifest.total_bytes,
        })
    }

    /// Pin a chunked blob's manifest and every chunk it references under retention tag `tag`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::pin_tag`].
    pub fn pin_chunked_blob(
        &self,
        tag: impl Into<String>,
        manifest: &ChunkedBlobManifest,
    ) -> Result<(), ClusterError> {
        let all = manifest.all_cas_digests();
        let manifest_digest = all[0];
        self.register_manifest_deps(manifest_digest, all[1..].to_vec());
        self.pin_tag(tag, &all)
    }

    fn register_manifest_deps(&self, manifest_digest: BlobDigest, deps: Vec<BlobDigest>) {
        let mut guard = self
            .manifest_deps
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(manifest_digest, deps);
    }

    fn chunked_manifest_deps(&self, digest: &BlobDigest) -> Option<Vec<BlobDigest>> {
        {
            let guard = self.manifest_deps.read().unwrap_or_else(|e| e.into_inner());
            if let Some(deps) = guard.get(digest) {
                return Some(deps.clone());
            }
        }

        let raw = self.persistent.get(digest)?;
        if !ChunkedBlobManifest::is_manifest_bytes(&raw) {
            return None;
        }

        let manifest = ChunkedBlobManifest::from_bytes(&raw).ok()?;
        let deps = manifest.unique_stored_digests();
        self.register_manifest_deps(*digest, deps.clone());
        Some(deps)
    }

    /// Immediately wipe all [`RetentionPolicy::RamOnly`] blobs (e.g. on `ttl_job_end`).
    pub fn purge_ephemeral(&self) {
        self.ephemeral.clear();
    }

    /// Combined statistics across the persistent CAS tier.
    pub fn persistent_stats(&self) -> BlobStoreStats {
        self.persistent.stats()
    }

    /// Statistics for the RAM-only ephemeral tier.
    pub fn ephemeral_stats(&self) -> BlobStoreStats {
        self.ephemeral.stats()
    }

    fn touch_lru(&self, digest: BlobDigest) {
        // Fast path: update existing entry atomically under a shared `.read()` lock so concurrent
        // readers scale linearly without serializing on an exclusive write lock.
        {
            let guard = self.lru_ticks.read().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = guard.get(&digest) {
                let cur_clock = self.access_clock.load(Ordering::Relaxed);
                if slot.load(Ordering::Relaxed) < cur_clock {
                    let tick = self.access_clock.fetch_add(1, Ordering::Relaxed) + 1;
                    slot.fetch_max(tick, Ordering::Relaxed);
                }
                return;
            }
        }

        let tick = self.access_clock.fetch_add(1, Ordering::Relaxed) + 1;
        let mut guard = self.lru_ticks.write().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(digest)
            .and_modify(|slot| {
                slot.fetch_max(tick, Ordering::Relaxed);
            })
            .or_insert_with(|| AtomicU64::new(tick));
    }
}

impl BlobStoreBackend for LocalCas {
    fn put_verified(&self, digest: BlobDigest, data: Vec<u8>) -> Result<bool, ClusterError> {
        let inserted = self.persistent.put_verified(digest, data)?;
        self.touch_lru(digest);
        Ok(inserted)
    }

    fn get(&self, digest: &BlobDigest) -> Result<Option<Arc<[u8]>>, ClusterError> {
        Ok(self.get_plain(digest))
    }

    fn contains(&self, digest: &BlobDigest) -> bool {
        self.ephemeral.contains(digest) || self.persistent.contains(digest)
    }

    fn missing(&self, digests: &[BlobDigest]) -> Vec<BlobDigest> {
        digests
            .iter()
            .copied()
            .filter(|d| !self.contains(d))
            .collect()
    }

    fn delete(&self, digest: &BlobDigest) -> Result<bool, ClusterError> {
        let a = self.ephemeral.remove(digest);
        let b = self.persistent.remove(digest);
        if a || b {
            let mut lru = self.lru_ticks.write().unwrap_or_else(|e| e.into_inner());
            lru.remove(digest);
        }
        Ok(a || b)
    }

    fn stats(&self) -> BlobStoreStats {
        self.persistent.stats()
    }
}

fn read_full_chunk<R: Read>(reader: &mut R, dst: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let n = reader.read(&mut dst[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

fn read_u32_le<R: Read>(reader: &mut R) -> Result<u32, ClusterError> {
    let mut b = [0u8; 4];
    reader.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn derive_stream_chunk_nonce(base_nonce: &[u8; 12], chunk_idx: u64) -> [u8; 12] {
    let mut out = *base_nonce;
    let idx = chunk_idx.to_le_bytes();

    for i in 0..8 {
        out[4 + i] ^= idx[i];
    }

    out
}

fn build_stream_chunk_aad(chunk_idx: u64, is_final: bool, aad: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + aad.len());
    out.extend_from_slice(b"cauldrun-stream-chunk-v1:");
    out.extend_from_slice(&chunk_idx.to_le_bytes());
    out.push(u8::from(is_final));
    out.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    out.extend_from_slice(aad);
    out
}

fn persist_pin_ledger(
    dir: &Path,
    pins: &BTreeMap<String, BTreeSet<BlobDigest>>,
) -> Result<(), ClusterError> {
    fs::create_dir_all(dir)?;

    let mut content = String::from(PIN_LEDGER_HEADER);
    content.push('\n');

    for (tag, digests) in pins {
        for digest in digests {
            content.push_str(tag);
            content.push('\t');
            content.push_str(&digest.to_hex());
            content.push('\n');
        }
    }

    let nonce = PIN_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = dir.join(format!("{PIN_LEDGER_FILE}.{pid}.{nonce}.tmp"));
    let final_path = dir.join(PIN_LEDGER_FILE);

    fs::write(&tmp_path, content.as_bytes())?;
    fs::rename(&tmp_path, &final_path)?;
    Ok(())
}

fn load_pin_ledger(dir: &Path) -> Result<BTreeMap<String, BTreeSet<BlobDigest>>, ClusterError> {
    let path = dir.join(PIN_LEDGER_FILE);
    if !path.is_file() {
        return Ok(BTreeMap::new());
    }

    let raw = fs::read_to_string(&path)?;
    let mut lines = raw.lines();
    if lines.next() != Some(PIN_LEDGER_HEADER) {
        return Ok(BTreeMap::new());
    }

    let mut map: BTreeMap<String, BTreeSet<BlobDigest>> = BTreeMap::new();
    for line in lines {
        if let Some((tag, hex)) = line.split_once('\t')
            && let Ok(digest) = BlobDigest::from_hex(hex)
        {
            map.entry(tag.to_owned()).or_default().insert(digest);
        }
    }

    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_cas_separates_target_triples_enforces_ram_only_and_encrypts_envelopes() {
        let cas = LocalCas::in_memory();
        let src_digest = BlobDigest::compute(b"module bsim4(d, g, s, b); endmodule");

        let mac_key = TargetArtifactKey::new(src_digest, "aarch64-macos");
        let win_key = TargetArtifactKey::new(src_digest, "x86_64-windows");

        cas.put_target_artifact(&mac_key, b"macho-arm64-binary".to_vec());
        cas.put_target_artifact(&win_key, b"pe-x86_64-binary".to_vec());

        assert_eq!(
            cas.get_target_artifact(&mac_key).unwrap().as_ref(),
            b"macho-arm64-binary"
        );
        assert_eq!(
            cas.get_target_artifact(&win_key).unwrap().as_ref(),
            b"pe-x86_64-binary"
        );
        assert!(
            cas.get_target_artifact(&TargetArtifactKey::new(src_digest, "x86_64-linux"))
                .is_none()
        );

        let ram_digest = cas.put_with_retention(
            b"ephemeral-secret".to_vec(),
            RetentionPolicy::RamOnly { ttl_job_end: true },
        );
        assert!(cas.contains(&ram_digest));
        cas.purge_ephemeral();
        assert!(!cas.contains(&ram_digest));
        assert!(cas.get_target_artifact(&mac_key).is_some());

        let dek = EnvelopeKey::derive_from_secret(b"dek-seed", b"cas-test");
        let kek = EnvelopeKey::derive_from_secret(b"kek-seed", b"zone:personal");
        let (env_digest, pt_digest) = cas.put_encrypted(
            b"foundry-pdk-secret-params",
            b"aad-v1",
            &dek,
            [7u8; 12],
            &[("personal", &kek)],
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        assert_ne!(env_digest, pt_digest);
        let raw_stored = cas.get_plain(&env_digest).expect("stored ciphertext");
        assert!(!raw_stored.windows(7).any(|w| w == b"foundry"));

        let dec = cas
            .get_decrypted(&env_digest, "personal", &kek)
            .expect("decrypt");
        assert_eq!(dec.as_slice(), b"foundry-pdk-secret-params");
    }

    #[test]
    fn local_cas_16_thread_concurrent_readers_update_atomic_lru_and_preserve_hot_blobs() {
        let cas = Arc::new(LocalCas::in_memory());
        let mut digests = Vec::with_capacity(32);

        for i in 0..32u64 {
            let payload = vec![i as u8; 1024];
            let d = cas.put_with_retention(payload, RetentionPolicy::DiskCache { max_ttl: None });
            digests.push(d);
        }

        // 16 concurrent reader threads read all 32 blobs + non-existent misses without
        // write-lock serialization on `lru_ticks`.
        let missing_digest = BlobDigest::compute(b"never-stored-blob");
        let digests_ref = &digests;
        std::thread::scope(|scope| {
            for tid in 0..16usize {
                let cas = Arc::clone(&cas);
                scope.spawn(move || {
                    for iter in 0..500usize {
                        let idx = (tid * 7 + iter) % digests_ref.len();
                        let got = cas.get_plain(&digests_ref[idx]).expect("blob present");
                        assert_eq!(got.len(), 1024);
                        assert_eq!(got[0], idx as u8);

                        if iter % 50 == 0 {
                            assert!(cas.get_plain(&missing_digest).is_none());
                        }
                    }
                });
            }
        });

        // Cache misses must never pollute `lru_ticks`.
        assert!(!cas.lru_ticks.read().unwrap().contains_key(&missing_digest));

        // Touch the first 8 blobs last so they become strictly the most-recently-used entries,
        // then run quota GC allowing only 8 KiB (8 blobs) -> exactly those 8 hot blobs survive!
        for &d in &digests[..8] {
            let _ = cas.get_plain(&d).expect("hot blob present");
        }

        cas.set_max_cas_bytes(Some(8 * 1024));
        let gc = cas.gc_unreferenced().expect("gc_unreferenced");
        assert_eq!(gc.blobs_reclaimed, 24);
        assert_eq!(gc.remaining_bytes, 8 * 1024);

        for &d in &digests[..8] {
            assert!(
                cas.contains(&d),
                "most-recently-read blob must survive LRU GC"
            );
        }
        for &d in &digests[8..] {
            assert!(!cas.contains(&d), "cold blob must be evicted by LRU GC");
        }
    }
}
