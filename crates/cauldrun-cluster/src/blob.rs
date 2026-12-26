//! Pure-Rust FIPS 180-4 SHA-256 content digests ([`BlobDigest`]) and thread-safe
//! content-addressed artifact caching ([`BlobStore`]) with bounded-memory streaming I/O.
#![forbid(unsafe_code)]

use crate::ClusterError;
use cauldrun_core::hash::{Sha256, encode_hex};
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Fixed streaming I/O buffer size (`256 KiB`) used by [`BlobStore::put_reader`] and
/// [`BlobStore::get_writer`] so multi-gigabyte artifacts transfer with constant RSS.
pub const STREAM_CHUNK_BYTES: usize = 256 * 1024;

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Pure-Rust FIPS 180-4 SHA-256 content digest (`32` bytes).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlobDigest([u8; 32]);

impl BlobDigest {
    /// Compute the SHA-256 digest of `data`.
    #[inline]
    pub fn compute(data: &[u8]) -> Self {
        Self(Sha256::digest(data))
    }

    /// Construct a [`BlobDigest`] directly from raw 32-byte SHA-256 bytes.
    #[inline]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Borrow the raw 32-byte SHA-256 digest.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Format this digest as a 64-character lowercase hexadecimal string.
    #[inline]
    pub fn to_hex(&self) -> String {
        encode_hex(&self.0)
    }

    /// Parse a 64-character hexadecimal SHA-256 digest string.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `hex` is not 64 valid hex digits.
    pub fn from_hex(hex: &str) -> Result<Self, ClusterError> {
        let bytes = hex.as_bytes();
        if bytes.len() != 64 {
            return Err(ClusterError::Protocol {
                message: format!(
                    "expected 64 hex chars for SHA-256 digest, got {}",
                    bytes.len()
                ),
            });
        }

        let mut out = [0u8; 32];
        for (idx, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let hi = decode_nibble(chunk[0])?;
            let lo = decode_nibble(chunk[1])?;
            out[idx] = (hi << 4) | lo;
        }

        Ok(Self(out))
    }
}

impl fmt::Debug for BlobDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlobDigest({})", self.to_hex())
    }
}

impl fmt::Display for BlobDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

#[inline]
fn decode_nibble(b: u8) -> Result<u8, ClusterError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(ClusterError::Protocol {
            message: format!("invalid hex byte 0x{b:02x} in SHA-256 digest"),
        }),
    }
}

/// Snapshot of [`BlobStore`] caching and deduplication telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlobStoreStats {
    /// Unique blobs currently cached in memory.
    pub blobs_stored: usize,
    /// Total payload bytes currently retained in memory.
    pub total_bytes: usize,
    /// Total distinct blob insertions (`PutBlob` / [`BlobStore::put`]) performed.
    pub put_calls: u64,
    /// Total transfers avoided via content-addressed deduplication checks or duplicate puts.
    pub dedup_hits: u64,
    /// Total digest probes where the blob was absent and had to be uploaded.
    pub missing_probes: u64,
    /// Total payload bytes ingested by [`BlobStore::put`] / [`BlobStore::put_verified`] /
    /// [`BlobStore::put_reader`].
    pub bytes_received: u64,
}

/// Thread-safe content-addressed artifact cache keyed by SHA-256 [`BlobDigest`].
///
/// Used on both coordinators and remote workers so large read-only job payloads (circuit netlists,
/// DSPF parasitics, foundry PDK libraries, compiled device models) transfer **once** per worker
/// across thousands of corners or parameter sweeps.
#[derive(Debug)]
pub struct BlobStore {
    disk_dir: Option<PathBuf>,
    entries: RwLock<HashMap<BlobDigest, Arc<[u8]>>>,
    put_calls: AtomicU64,
    dedup_hits: AtomicU64,
    missing_probes: AtomicU64,
    bytes_received: AtomicU64,
}

impl BlobStore {
    /// Create an empty in-memory content-addressed blob cache.
    pub fn in_memory() -> Self {
        Self {
            disk_dir: None,
            entries: RwLock::new(HashMap::new()),
            put_calls: AtomicU64::new(0),
            dedup_hits: AtomicU64::new(0),
            missing_probes: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
        }
    }

    /// Create a content-addressed blob cache backed by an on-disk directory `dir` (created lazily).
    pub fn with_disk_dir(dir: PathBuf) -> Self {
        Self {
            disk_dir: Some(dir),
            ..Self::in_memory()
        }
    }

    /// Optional backing on-disk directory for this store.
    #[inline]
    pub fn disk_dir(&self) -> Option<&Path> {
        self.disk_dir.as_deref()
    }

    /// Insert `data` into the store and return its SHA-256 [`BlobDigest`].
    ///
    /// If the digest is already present, increments `dedup_hits` without replacing the stored slice.
    pub fn put(&self, data: impl Into<Vec<u8>>) -> BlobDigest {
        let bytes = data.into();
        let digest = BlobDigest::compute(&bytes);
        let _ = self.insert_verified_inner(digest, bytes);
        digest
    }

    /// Verify that `data` hashes to `expected`, then insert it into the store.
    ///
    /// Returns `Ok(true)` if the blob was newly stored, or `Ok(false)` if it was already cached.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::DigestMismatch`] if `BlobDigest::compute(&data) != expected`.
    pub fn put_verified(&self, expected: BlobDigest, data: Vec<u8>) -> Result<bool, ClusterError> {
        let actual = BlobDigest::compute(&data);
        if actual != expected {
            return Err(ClusterError::DigestMismatch { expected, actual });
        }

        Ok(self.insert_verified_inner(expected, data))
    }

    /// Stream a potentially multi-gigabyte artifact from `reader` into this store using a fixed
    /// [`STREAM_CHUNK_BYTES`] (`256 KiB`) buffer, returning `(digest, total_bytes)`.
    ///
    /// When backed by a `disk_dir`, writes directly to an atomic temporary file and renames it
    /// into place without buffering the full blob in RAM.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] on read or filesystem write failures.
    pub fn put_reader<R: Read>(&self, reader: &mut R) -> Result<(BlobDigest, u64), ClusterError> {
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        let mut total_bytes = 0u64;

        if let Some(ref dir) = self.disk_dir {
            fs::create_dir_all(dir)?;

            let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let tmp_path = dir.join(format!("ingest.{pid}.{nonce}.tmp"));

            let write_result = (|| -> std::io::Result<()> {
                let file = File::create(&tmp_path)?;
                let mut writer = BufWriter::with_capacity(STREAM_CHUNK_BYTES, file);

                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    writer.write_all(&buf[..n])?;
                    total_bytes = total_bytes.saturating_add(n as u64);
                }

                writer.flush()?;
                Ok(())
            })();

            if let Err(err) = write_result {
                let _ = fs::remove_file(&tmp_path);
                return Err(ClusterError::Io(err));
            }

            let digest = BlobDigest::from_bytes(hasher.finalize());
            let final_path = blob_file_path(dir, digest);

            if final_path.is_file() {
                let _ = fs::remove_file(&tmp_path);
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                return Ok((digest, total_bytes));
            }

            if let Err(err) = fs::rename(&tmp_path, &final_path) {
                let _ = fs::remove_file(&tmp_path);
                if !final_path.is_file() {
                    return Err(ClusterError::Io(err));
                }
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                return Ok((digest, total_bytes));
            }

            self.put_calls.fetch_add(1, Ordering::Relaxed);
            self.bytes_received
                .fetch_add(total_bytes, Ordering::Relaxed);
            Ok((digest, total_bytes))
        } else {
            let mut full = Vec::new();

            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                full.extend_from_slice(&buf[..n]);
                total_bytes = total_bytes.saturating_add(n as u64);
            }

            let digest = BlobDigest::from_bytes(hasher.finalize());
            let _ = self.insert_verified_inner(digest, full);
            Ok((digest, total_bytes))
        }
    }

    /// Stream a stored blob directly to `writer` using a fixed [`STREAM_CHUNK_BYTES`] (`256 KiB`)
    /// buffer while incrementally verifying its SHA-256 digest matches `digest`.
    ///
    /// Returns `Ok(Some(bytes_written))` if present, or `Ok(None)` if not found.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::DigestMismatch`] if backing bytes fail integrity verification or
    /// [`ClusterError::Io`] on I/O failures.
    pub fn get_writer<W: Write>(
        &self,
        digest: &BlobDigest,
        writer: &mut W,
    ) -> Result<Option<u64>, ClusterError> {
        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if let Some(found) = guard.get(digest) {
                let slice = Arc::clone(found);
                drop(guard);

                let mut hasher = Sha256::new();
                for chunk in slice.chunks(STREAM_CHUNK_BYTES) {
                    hasher.update(chunk);
                    writer.write_all(chunk)?;
                }
                writer.flush()?;

                let actual = BlobDigest::from_bytes(hasher.finalize());
                if actual != *digest {
                    return Err(ClusterError::DigestMismatch {
                        expected: *digest,
                        actual,
                    });
                }

                return Ok(Some(slice.len() as u64));
            }
        }

        let Some(ref dir) = self.disk_dir else {
            return Ok(None);
        };

        let path = blob_file_path(dir, *digest);
        if !path.is_file() {
            return Ok(None);
        }

        let file = File::open(&path)?;
        let mut reader = BufReader::with_capacity(STREAM_CHUNK_BYTES, file);
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        let mut total = 0u64;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            writer.write_all(&buf[..n])?;
            total = total.saturating_add(n as u64);
        }

        writer.flush()?;

        let actual = BlobDigest::from_bytes(hasher.finalize());
        if actual != *digest {
            return Err(ClusterError::DigestMismatch {
                expected: *digest,
                actual,
            });
        }

        Ok(Some(total))
    }

    /// Promote an already-verified on-disk temporary file directly into the CAS at `digest`
    /// without re-reading it into memory.
    pub(crate) fn promote_disk_file(
        &self,
        tmp_path: &Path,
        digest: BlobDigest,
        byte_len: u64,
    ) -> Result<bool, ClusterError> {
        let Some(ref dir) = self.disk_dir else {
            return Err(ClusterError::Protocol {
                message: "promote_disk_file requires a disk-backed BlobStore".into(),
            });
        };

        fs::create_dir_all(dir)?;
        let final_path = blob_file_path(dir, digest);

        if final_path.is_file() {
            let _ = fs::remove_file(tmp_path);
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }

        if let Err(err) = fs::rename(tmp_path, &final_path) {
            let _ = fs::remove_file(tmp_path);
            if final_path.is_file() {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            return Err(ClusterError::Io(err));
        }

        self.put_calls.fetch_add(1, Ordering::Relaxed);
        self.bytes_received.fetch_add(byte_len, Ordering::Relaxed);
        Ok(true)
    }

    fn insert_verified_inner(&self, digest: BlobDigest, data: Vec<u8>) -> bool {
        let byte_len = data.len() as u64;

        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if guard.contains_key(&digest) {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                return false;
            }
        }

        if let Some(ref dir) = self.disk_dir {
            let _ = write_blob_atomic(dir, digest, &data);
        }

        let arc: Arc<[u8]> = Arc::from(data);
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());

        if guard.contains_key(&digest) {
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            return false;
        }

        guard.insert(digest, arc);
        self.put_calls.fetch_add(1, Ordering::Relaxed);
        self.bytes_received.fetch_add(byte_len, Ordering::Relaxed);
        true
    }

    /// Check whether `digest` is cached in memory or on disk.
    pub fn contains(&self, digest: &BlobDigest) -> bool {
        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if guard.contains_key(digest) {
                return true;
            }
        }

        if let Some(ref dir) = self.disk_dir {
            let path = blob_file_path(dir, *digest);
            if path.is_file() {
                return true;
            }
        }

        false
    }

    /// Return the subset of `digests` not currently present in this store, updating hit/miss stats.
    pub fn missing(&self, digests: &[BlobDigest]) -> Vec<BlobDigest> {
        let mut out = Vec::new();

        for &digest in digests {
            if self.contains(&digest) {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.missing_probes.fetch_add(1, Ordering::Relaxed);
                out.push(digest);
            }
        }

        out
    }

    /// Retrieve a cached blob by [`BlobDigest`], transparently hydrating from `disk_dir` if present.
    pub fn get(&self, digest: &BlobDigest) -> Option<Arc<[u8]>> {
        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if let Some(found) = guard.get(digest) {
                return Some(Arc::clone(found));
            }
        }

        let dir = self.disk_dir.as_ref()?;
        let path = blob_file_path(dir, *digest);
        let bytes = fs::read(&path).ok()?;

        if BlobDigest::compute(&bytes) != *digest {
            return None;
        }

        let arc: Arc<[u8]> = Arc::from(bytes);
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(*digest).or_insert_with(|| Arc::clone(&arc));
        Some(Arc::clone(entry))
    }

    /// List all unique `(digest, byte_size)` pairs currently held in memory or on disk without
    /// loading disk blob payloads into RAM.
    pub fn list_digests_with_sizes(&self) -> Vec<(BlobDigest, u64)> {
        let mut sizes: HashMap<BlobDigest, u64> = {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            guard.iter().map(|(&d, v)| (d, v.len() as u64)).collect()
        };

        if let Some(ref dir) = self.disk_dir
            && let Ok(entries) = fs::read_dir(dir)
        {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                let Some(hex) = name_str.strip_suffix(".blob") else {
                    continue;
                };
                if let Ok(digest) = BlobDigest::from_hex(hex)
                    && let Ok(meta) = entry.metadata()
                    && meta.is_file()
                {
                    sizes.entry(digest).or_insert(meta.len());
                }
            }
        }

        sizes.into_iter().collect()
    }

    /// Remove `digest` from in-memory and optional on-disk cache, returning `true` if removed.
    pub fn remove(&self, digest: &BlobDigest) -> bool {
        let mem_removed = {
            let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(digest).is_some()
        };

        let disk_removed = if let Some(ref dir) = self.disk_dir {
            fs::remove_file(blob_file_path(dir, *digest)).is_ok()
        } else {
            false
        };

        mem_removed || disk_removed
    }

    /// Evict `digest` from the in-memory cache while preserving any on-disk file.
    pub fn evict_from_memory(&self, digest: &BlobDigest) -> bool {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(digest).is_some()
    }

    /// Clear all cached in-memory entries (used to wipe RAM-only ephemeral stores on job end).
    pub fn clear(&self) {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    /// Snapshot current blob count, memory usage, transfer count, and deduplication hits.
    pub fn stats(&self) -> BlobStoreStats {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let blobs_stored = guard.len();
        let total_bytes: usize = guard.values().map(|v| v.len()).sum();

        BlobStoreStats {
            blobs_stored,
            total_bytes,
            put_calls: self.put_calls.load(Ordering::Relaxed),
            dedup_hits: self.dedup_hits.load(Ordering::Relaxed),
            missing_probes: self.missing_probes.load(Ordering::Relaxed),
            bytes_received: self.bytes_received.load(Ordering::Relaxed),
        }
    }
}

pub(crate) fn blob_file_path(dir: &Path, digest: BlobDigest) -> PathBuf {
    dir.join(format!("{}.blob", digest.to_hex()))
}

fn write_blob_atomic(dir: &Path, digest: BlobDigest, bytes: &[u8]) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;

    let final_path = blob_file_path(dir, digest);
    if final_path.is_file() {
        return Ok(());
    }

    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = dir.join(format!("{}.{pid}.{nonce}.tmp", digest.to_hex()));

    fs::write(&tmp_path, bytes)?;
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        if final_path.is_file() {
            return Ok(());
        }
        return Err(err);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors_and_hex_roundtrip() {
        assert_eq!(
            BlobDigest::compute(b"").to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let abc = BlobDigest::compute(b"abc");
        assert_eq!(
            abc.to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(BlobDigest::from_hex(&abc.to_hex()).unwrap(), abc);

        assert_eq!(
            BlobDigest::compute(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
                .to_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn blob_store_deduplicates_and_rejects_digest_mismatch() {
        let store = BlobStore::in_memory();
        let data = b"shared-50mb-dspf-netlist-header".to_vec();
        let digest = BlobDigest::compute(&data);

        assert_eq!(store.missing(&[digest]), vec![digest]);
        assert!(store.put_verified(digest, data.clone()).unwrap());
        assert!(!store.put_verified(digest, data.clone()).unwrap());
        assert!(store.missing(&[digest]).is_empty());

        let got = store.get(&digest).expect("cached blob");
        assert_eq!(got.as_ref(), data.as_slice());

        let wrong = BlobDigest::compute(b"different");
        assert!(matches!(
            store.put_verified(wrong, data),
            Err(ClusterError::DigestMismatch { .. })
        ));

        let stats = store.stats();
        assert_eq!(stats.blobs_stored, 1);
        assert_eq!(stats.put_calls, 1);
        assert_eq!(stats.dedup_hits, 2);
        assert_eq!(stats.missing_probes, 1);
    }
}
