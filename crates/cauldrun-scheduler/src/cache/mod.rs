//! Unified zero-copy `mmap` content-addressed local disk cache ([`MmapDiskCache`]).
//!
//! Backs `GSD1`, `GFC1`, `SymbolicLu`, `HSACO`, `MTLBinaryArchive`, `FftWisdom`,
//! `HardwareWisdom`, and `pv-dag` artifacts with:
//! - Deterministic SHA-256 keys combining `(namespace, HostFingerprint, key_digest)`
//! - Atomic write-temp → `sync_all()` → `rename` (strictly zero torn reads across processes)
//! - Cross-process advisory locking (`flock` / `LockFileEx`) serializing index updates & eviction
//! - 64-byte aligned on-disk headers carrying magic, version, payload length, and SHA-256 checksum
//! - Automatic self-healing quarantine or removal of corrupted/truncated entries
//! - Zero-copy read-only `mmap` handles ([`MmapCacheEntry`]) and LRU quota eviction
#![deny(unsafe_op_in_unsafe_fn)]

mod platform;

use cauldrun_core::HostFingerprint;
use cauldrun_core::hash::{Sha256, decode_hex, encode_hex};
use platform::{FileIdentity, FileLockGuard, MmapBacking};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// 8-byte on-disk magic header identifying a Cauldrun `MmapDiskCache` entry (`"CLDCACHE"`).
pub const MMAP_CACHE_MAGIC: [u8; 8] = *b"CLDCACHE";

/// On-disk entry header schema version.
pub const MMAP_CACHE_VERSION: u32 = 1;

/// Exact on-disk header size (`64` bytes), ensuring mapped payload bytes begin on a 64-byte
/// cache-line / SIMD alignment boundary within the page-aligned `mmap`.
pub const MMAP_CACHE_HEADER_BYTES: usize = 64;

/// Default maximum total on-disk cache size (`512 MiB`).
pub const DEFAULT_MMAP_CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// Default maximum number of cached entries retained on disk.
pub const DEFAULT_MMAP_CACHE_MAX_ENTRIES: usize = 4096;

/// Default maximum number of verified read-only `mmap` mappings kept warm in process RAM.
pub const DEFAULT_MMAP_CACHE_MAX_WARM_MAPPINGS: usize = 256;

/// Standard cache namespace for `GSD1` binary geometry/state artifacts.
pub const CACHE_NS_GSD1: &str = "GSD1";

/// Standard cache namespace for `GFC1` compiled field/circuit artifacts.
pub const CACHE_NS_GFC1: &str = "GFC1";

/// Standard cache namespace for sparse `SymbolicLu` elimination trees and fill patterns.
pub const CACHE_NS_SYMBOLIC_LU: &str = "SymbolicLu";

/// Standard cache namespace for compiled AMD ROCm `HSACO` code objects.
pub const CACHE_NS_HSACO: &str = "HSACO";

/// Standard cache namespace for Apple Metal `MTLBinaryArchive` shader binaries.
pub const CACHE_NS_MTL_BINARY_ARCHIVE: &str = "MTLBinaryArchive";

/// Standard cache namespace for FFT plan wisdom.
pub const CACHE_NS_FFT_WISDOM: &str = "FftWisdom";

/// Standard cache namespace for `HardwareWisdom` host calibration profiles.
pub const CACHE_NS_HARDWARE_WISDOM: &str = "HardwareWisdom";

/// Standard cache namespace for physical-verification DAG (`pv-dag`) artifacts.
pub const CACHE_NS_PV_DAG: &str = "pv-dag";

const LRU_INDEX_MAGIC: [u8; 8] = *b"CLDLRUX1";
const LRU_INDEX_HEADER_BYTES: usize = 24;
const LRU_INDEX_RECORD_BYTES: usize = 48;

static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`MmapDiskCache`] operations.
#[non_exhaustive]
#[derive(Debug)]
pub enum MmapCacheError {
    /// Invalid [`MmapCacheConfig`] parameter.
    InvalidConfig {
        /// Explanation of the invalid configuration.
        message: String,
    },

    /// Invalid cache namespace or key argument.
    InvalidKey {
        /// Explanation of the invalid key argument.
        message: String,
    },

    /// Entry exceeds the configured `max_bytes` quota.
    EntryTooLarge {
        /// Total on-disk entry size (`MMAP_CACHE_HEADER_BYTES + payload_len`).
        entry_bytes: u64,
        /// Configured cache quota ceiling in bytes.
        max_bytes: u64,
    },

    /// Underlying filesystem, advisory lock, or `mmap` I/O error.
    Io {
        /// Operation label describing where the I/O failure occurred.
        operation: &'static str,
        /// Underlying OS I/O error.
        source: io::Error,
    },
}

impl fmt::Display for MmapCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { message } => write!(f, "invalid MmapDiskCache config: {message}"),
            Self::InvalidKey { message } => write!(f, "invalid MmapDiskCache key: {message}"),
            Self::EntryTooLarge {
                entry_bytes,
                max_bytes,
            } => write!(
                f,
                "cache entry ({entry_bytes} bytes) exceeds max_bytes quota ({max_bytes} bytes)"
            ),
            Self::Io { operation, source } => {
                write!(f, "MmapDiskCache I/O error during {operation}: {source}")
            }
        }
    }
}

impl std::error::Error for MmapCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Checksum verification policy for [`MmapDiskCache::get`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChecksumVerifyMode {
    /// Verify the full payload SHA-256 on every cold load from disk and whenever the on-disk file
    /// identity `(dev, ino, len, mtime)` changes; warm stat-validated `mmap` hits reuse the
    /// already-verified read-only mapping in single-digit microseconds.
    #[default]
    OnLoad,

    /// Re-compute the full payload SHA-256 on every [`MmapDiskCache::get`] call.
    Always,
}

/// Configuration for opening or creating an [`MmapDiskCache`].
#[derive(Clone, Debug)]
pub struct MmapCacheConfig {
    /// Root cache directory holding `entries/`, `.cache.lock`, `lru.idx`, and optional
    /// `quarantine/`.
    pub root_dir: PathBuf,
    /// Maximum total on-disk bytes across cached entries (`>= MMAP_CACHE_HEADER_BYTES`).
    pub max_bytes: u64,
    /// Maximum total number of cached entries retained on disk (`>= 1`).
    pub max_entries: usize,
    /// When `true`, corrupted or truncated files are moved into `<root_dir>/quarantine/` instead
    /// of being deleted immediately.
    pub quarantine_corrupt: bool,
    /// Payload SHA-256 verification strategy on read.
    pub verify_mode: ChecksumVerifyMode,
    /// Maximum verified read-only `mmap` entries retained warm in process memory.
    pub max_warm_mappings: usize,
}

impl MmapCacheConfig {
    /// Construct a default [`MmapCacheConfig`] rooted at `root_dir`.
    #[inline]
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
            max_bytes: DEFAULT_MMAP_CACHE_MAX_BYTES,
            max_entries: DEFAULT_MMAP_CACHE_MAX_ENTRIES,
            quarantine_corrupt: false,
            verify_mode: ChecksumVerifyMode::OnLoad,
            max_warm_mappings: DEFAULT_MMAP_CACHE_MAX_WARM_MAPPINGS,
        }
    }

    /// Set the maximum on-disk cache byte quota.
    #[must_use]
    #[inline]
    pub const fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Set the maximum number of cached entries retained on disk.
    #[must_use]
    #[inline]
    pub const fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Configure whether corrupted entries are moved to `quarantine/` (`true`) or removed
    /// immediately (`false`, default).
    #[must_use]
    #[inline]
    pub const fn with_quarantine_corrupt(mut self, quarantine_corrupt: bool) -> Self {
        self.quarantine_corrupt = quarantine_corrupt;
        self
    }

    /// Configure checksum verification mode on `get`.
    #[must_use]
    #[inline]
    pub const fn with_verify_mode(mut self, verify_mode: ChecksumVerifyMode) -> Self {
        self.verify_mode = verify_mode;
        self
    }

    /// Set the maximum number of verified read-only mappings cached warm in process RAM.
    #[must_use]
    #[inline]
    pub const fn with_max_warm_mappings(mut self, max_warm_mappings: usize) -> Self {
        self.max_warm_mappings = max_warm_mappings;
        self
    }
}

/// Point-in-time metrics and quota telemetry for an [`MmapDiskCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MmapCacheStats {
    /// Successful cache hits served by this handle.
    pub hits: u64,
    /// Cache misses (including missing entries and self-healed corrupt entries).
    pub misses: u64,
    /// Successful atomic `put` operations executed by this handle.
    pub puts: u64,
    /// Total entries evicted by LRU quota enforcement on this handle.
    pub evictions: u64,
    /// Corrupted or truncated entries quarantined/removed on read.
    pub corrupt_entries: u64,
    /// Last observed live entry count on disk.
    pub entry_count: usize,
    /// Last observed total on-disk bytes across cached entries.
    pub total_bytes: u64,
    /// Configured `max_bytes` ceiling.
    pub max_bytes: u64,
    /// Configured `max_entries` ceiling.
    pub max_entries: usize,
}

/// Derive the canonical 32-byte SHA-256 content-addressed cache key from
/// `(namespace, fingerprint, key_digest)`.
///
/// Uses length-prefixed framing across every variable-length field so namespaces and GPU/arch
/// strings can never collide across boundaries.
pub fn compute_cache_key(
    namespace: &str,
    fingerprint: &HostFingerprint,
    key_digest: [u8; 32],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update_len_prefixed(b"cauldrun.mmap_disk_cache.v1");
    hasher.update_len_prefixed(namespace.as_bytes());
    hasher.update(&fingerprint.schema_version.to_le_bytes());
    hasher.update_len_prefixed(fingerprint.arch.as_str().as_bytes());
    hasher.update(&(fingerprint.cpu_cores as u64).to_le_bytes());
    hasher.update(&(fingerprint.fast_cores as u64).to_le_bytes());
    hasher.update(&(fingerprint.l1d_bytes as u64).to_le_bytes());
    hasher.update(&(fingerprint.l2_bytes as u64).to_le_bytes());
    hasher.update(&(fingerprint.l3_slc_bytes as u64).to_le_bytes());
    hasher.update(&[
        u8::from(fingerprint.has_sme2),
        u8::from(fingerprint.has_avx512),
        u8::from(fingerprint.gpu_is_uma),
    ]);
    hasher.update_len_prefixed(fingerprint.gpu_name.as_str().as_bytes());
    hasher.update(&key_digest);
    hasher.finalize()
}

/// Zero-copy read-only `mmap` handle to a validated cached payload.
///
/// Unmaps cleanly on `Drop` (when the last clone is dropped). Exposes payload bytes directly via
/// [`Self::as_slice`] and `Deref<Target = [u8]>`.
#[derive(Clone)]
pub struct MmapCacheEntry {
    backing: Arc<MmapBacking>,
    payload_len: usize,
    key_hash: [u8; 32],
    payload_sha256: [u8; 32],
}

impl MmapCacheEntry {
    /// Borrow the validated cached payload bytes strictly zero-copy.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let end = MMAP_CACHE_HEADER_BYTES + self.payload_len;
        &self.backing.as_slice()[MMAP_CACHE_HEADER_BYTES..end]
    }

    /// Payload length in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.payload_len
    }

    /// Return `true` when the cached payload has zero bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.payload_len == 0
    }

    /// Derived 32-byte SHA-256 cache key identifying this entry.
    #[inline]
    pub const fn key_hash(&self) -> [u8; 32] {
        self.key_hash
    }

    /// Verified 32-byte SHA-256 digest of the payload bytes.
    #[inline]
    pub const fn payload_sha256(&self) -> [u8; 32] {
        self.payload_sha256
    }

    /// Return `true` if this view is backed directly by an OS `mmap` / `MapViewOfFile` mapping
    /// (`false` under Miri's portable fallback).
    #[inline]
    pub fn is_mmap_backed(&self) -> bool {
        self.backing.is_mmap_backed()
    }
}

impl Deref for MmapCacheEntry {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for MmapCacheEntry {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for MmapCacheEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmapCacheEntry")
            .field("len", &self.payload_len)
            .field("key_hash", &encode_hex(&self.key_hash))
            .field("mmap_backed", &self.is_mmap_backed())
            .finish()
    }
}

struct WarmEntry {
    identity: FileIdentity,
    backing: Arc<MmapBacking>,
    payload_len: usize,
    payload_sha256: [u8; 32],
    last_used: u64,
}

#[derive(Default)]
struct WarmState {
    mappings: HashMap<[u8; 32], WarmEntry>,
    pending_touches: HashMap<[u8; 32], u64>,
    touch_clock: u64,
}

impl WarmState {
    fn record_touch(&mut self, key: [u8; 32]) -> u64 {
        self.touch_clock = self.touch_clock.wrapping_add(1).max(1);
        let tick = self.touch_clock;
        self.pending_touches.insert(key, tick);
        tick
    }

    fn insert_mapping(&mut self, key: [u8; 32], entry: WarmEntry, max_warm: usize) {
        if max_warm == 0 {
            return;
        }

        if self.mappings.len() >= max_warm
            && !self.mappings.contains_key(&key)
            && let Some(oldest_key) = self
                .mappings
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| *k)
        {
            self.mappings.remove(&oldest_key);
        }

        self.mappings.insert(key, entry);
    }

    fn drain_touches_sorted(&mut self) -> Vec<([u8; 32], u64)> {
        let mut touches: Vec<([u8; 32], u64)> = self.pending_touches.drain().collect();
        touches.sort_unstable_by_key(|&(_, tick)| tick);
        touches
    }
}

struct ParsedHeader {
    payload_len: usize,
    payload_sha256: [u8; 32],
}

fn encode_entry_header(
    payload_len: u64,
    payload_sha256: &[u8; 32],
) -> [u8; MMAP_CACHE_HEADER_BYTES] {
    let created_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u64, |d| d.as_nanos().min(u64::MAX as u128) as u64);

    let mut hdr = [0u8; MMAP_CACHE_HEADER_BYTES];
    hdr[0..8].copy_from_slice(&MMAP_CACHE_MAGIC);
    hdr[8..12].copy_from_slice(&MMAP_CACHE_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&payload_len.to_le_bytes());
    hdr[24..32].copy_from_slice(&created_ns.to_le_bytes());
    hdr[32..64].copy_from_slice(payload_sha256);
    hdr
}

fn decode_entry_header(raw: &[u8], file_len: usize) -> Option<ParsedHeader> {
    if raw.len() < MMAP_CACHE_HEADER_BYTES || file_len < MMAP_CACHE_HEADER_BYTES {
        return None;
    }

    if raw[0..8] != MMAP_CACHE_MAGIC {
        return None;
    }

    let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if version != MMAP_CACHE_VERSION {
        return None;
    }

    let payload_len_u64 = u64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ]);
    let payload_len = usize::try_from(payload_len_u64).ok()?;
    let expected_file_len = MMAP_CACHE_HEADER_BYTES.checked_add(payload_len)?;

    if expected_file_len != file_len || raw.len() != file_len {
        return None;
    }

    let mut payload_sha256 = [0u8; 32];
    payload_sha256.copy_from_slice(&raw[32..64]);

    Some(ParsedHeader {
        payload_len,
        payload_sha256,
    })
}

fn format_entry_file_name<'a>(key_hash: &[u8; 32], buf: &'a mut [u8; 68]) -> &'a str {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    for (idx, &byte) in key_hash.iter().enumerate() {
        buf[idx * 2] = HEX[(byte >> 4) as usize];
        buf[idx * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }

    buf[64..68].copy_from_slice(b".cdc");
    // Every byte written into `buf` is valid ASCII (`[0-9a-f]` + `".cdc"`).
    std::str::from_utf8(buf).expect("ASCII hex filename")
}

fn entry_file_name(key_hash: &[u8; 32]) -> String {
    let mut buf = [0u8; 68];
    format_entry_file_name(key_hash, &mut buf).to_owned()
}

struct LruIndex {
    next_seq: u64,
    records: HashMap<[u8; 32], (u64, u64)>,
}

impl LruIndex {
    fn load(path: &Path) -> Self {
        let Ok(bytes) = fs::read(path) else {
            return Self {
                next_seq: 1,
                records: HashMap::new(),
            };
        };

        if bytes.len() < LRU_INDEX_HEADER_BYTES || bytes[0..8] != LRU_INDEX_MAGIC {
            return Self {
                next_seq: 1,
                records: HashMap::new(),
            };
        }

        let next_seq = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let count_u64 = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let Ok(count) = usize::try_from(count_u64) else {
            return Self {
                next_seq: 1,
                records: HashMap::new(),
            };
        };

        let Some(expected_len) = count
            .checked_mul(LRU_INDEX_RECORD_BYTES)
            .and_then(|n| n.checked_add(LRU_INDEX_HEADER_BYTES))
        else {
            return Self {
                next_seq: 1,
                records: HashMap::new(),
            };
        };

        if bytes.len() != expected_len {
            return Self {
                next_seq: 1,
                records: HashMap::new(),
            };
        }

        let mut records = HashMap::with_capacity(count);
        let mut off = LRU_INDEX_HEADER_BYTES;

        for _ in 0..count {
            let mut key = [0u8; 32];
            key.copy_from_slice(&bytes[off..off + 32]);
            let seq = u64::from_le_bytes([
                bytes[off + 32],
                bytes[off + 33],
                bytes[off + 34],
                bytes[off + 35],
                bytes[off + 36],
                bytes[off + 37],
                bytes[off + 38],
                bytes[off + 39],
            ]);
            let size = u64::from_le_bytes([
                bytes[off + 40],
                bytes[off + 41],
                bytes[off + 42],
                bytes[off + 43],
                bytes[off + 44],
                bytes[off + 45],
                bytes[off + 46],
                bytes[off + 47],
            ]);
            records.insert(key, (seq, size));
            off += LRU_INDEX_RECORD_BYTES;
        }

        Self {
            next_seq: next_seq.max(1),
            records,
        }
    }

    fn save_atomic(&self, path: &Path) -> io::Result<()> {
        let mut buf = Vec::with_capacity(
            LRU_INDEX_HEADER_BYTES + self.records.len() * LRU_INDEX_RECORD_BYTES,
        );
        buf.extend_from_slice(&LRU_INDEX_MAGIC);
        buf.extend_from_slice(&self.next_seq.to_le_bytes());
        buf.extend_from_slice(&(self.records.len() as u64).to_le_bytes());

        for (key, &(seq, size)) in &self.records {
            buf.extend_from_slice(key);
            buf.extend_from_slice(&seq.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
        }

        let pid = std::process::id();
        let nonce = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_file_name(format!(".lru.idx.{pid}.{nonce}.tmp"));

        let write_res = (|| -> io::Result<()> {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            f.write_all(&buf)?;
            f.sync_all()?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Err(err) = atomic_replace(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        Ok(())
    }
}

fn atomic_replace(tmp_path: &Path, dst_path: &Path) -> io::Result<()> {
    match fs::rename(tmp_path, dst_path) {
        Ok(()) => Ok(()),
        #[cfg(target_os = "windows")]
        Err(_) => {
            let _ = fs::remove_file(dst_path);
            fs::rename(tmp_path, dst_path)
        }
        #[cfg(not(target_os = "windows"))]
        Err(err) => Err(err),
    }
}

/// Unified zero-copy `mmap` content-addressed local disk cache with atomic writes, cross-process
/// advisory locks, checksum self-healing, and LRU quota eviction.
pub struct MmapDiskCache {
    config: MmapCacheConfig,
    entries_dir: PathBuf,
    quarantine_dir: PathBuf,
    lock_path: PathBuf,
    index_path: PathBuf,
    warm: Mutex<WarmState>,
    hits: AtomicU64,
    misses: AtomicU64,
    puts: AtomicU64,
    evictions: AtomicU64,
    corrupt_entries: AtomicU64,
    entry_count: AtomicUsize,
    total_bytes: AtomicU64,
}

impl MmapDiskCache {
    /// Compute a canonical 32-byte `SHA-256` key digest from arbitrary raw key bytes for passing
    /// to [`Self::get`], [`Self::put`], [`Self::remove`], or [`Self::entry_path`].
    #[inline]
    pub fn digest_key(key_bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(key_bytes)
    }

    /// Open or initialize an [`MmapDiskCache`] at `config.root_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::InvalidConfig`] if `max_bytes < MMAP_CACHE_HEADER_BYTES` or
    /// `max_entries == 0`, or [`MmapCacheError::Io`] if directory creation or initial scan fails.
    pub fn open(config: MmapCacheConfig) -> Result<Self, MmapCacheError> {
        if config.max_bytes < MMAP_CACHE_HEADER_BYTES as u64 {
            return Err(MmapCacheError::InvalidConfig {
                message: format!(
                    "max_bytes ({}) must be >= MMAP_CACHE_HEADER_BYTES ({MMAP_CACHE_HEADER_BYTES})",
                    config.max_bytes
                ),
            });
        }

        if config.max_entries == 0 {
            return Err(MmapCacheError::InvalidConfig {
                message: "max_entries must be >= 1".into(),
            });
        }

        let entries_dir = config.root_dir.join("entries");
        let quarantine_dir = config.root_dir.join("quarantine");
        let lock_path = config.root_dir.join(".cache.lock");
        let index_path = config.root_dir.join("lru.idx");

        fs::create_dir_all(&entries_dir).map_err(|source| MmapCacheError::Io {
            operation: "create entries directory",
            source,
        })?;

        if config.quarantine_corrupt {
            fs::create_dir_all(&quarantine_dir).map_err(|source| MmapCacheError::Io {
                operation: "create quarantine directory",
                source,
            })?;
        }

        let cache = Self {
            config,
            entries_dir,
            quarantine_dir,
            lock_path,
            index_path,
            warm: Mutex::new(WarmState::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            puts: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            corrupt_entries: AtomicU64::new(0),
            entry_count: AtomicUsize::new(0),
            total_bytes: AtomicU64::new(0),
        };

        // Initialize cached disk totals from current directory contents.
        let (count, bytes) = cache.scan_disk_totals();
        cache.entry_count.store(count, Ordering::Release);
        cache.total_bytes.store(bytes, Ordering::Release);

        Ok(cache)
    }

    /// Root cache directory on disk.
    #[inline]
    pub fn root_dir(&self) -> &Path {
        &self.config.root_dir
    }

    /// Active [`MmapCacheConfig`].
    #[inline]
    pub const fn config(&self) -> &MmapCacheConfig {
        &self.config
    }

    /// Resolve the deterministic on-disk file path for `(namespace, fingerprint, key_digest)`.
    pub fn entry_path(
        &self,
        namespace: &str,
        fingerprint: &HostFingerprint,
        key_digest: [u8; 32],
    ) -> PathBuf {
        let key_hash = compute_cache_key(namespace, fingerprint, key_digest);
        self.entries_dir.join(entry_file_name(&key_hash))
    }

    /// Capture a point-in-time [`MmapCacheStats`] snapshot.
    pub fn stats(&self) -> MmapCacheStats {
        MmapCacheStats {
            hits: self.hits.load(Ordering::Acquire),
            misses: self.misses.load(Ordering::Acquire),
            puts: self.puts.load(Ordering::Acquire),
            evictions: self.evictions.load(Ordering::Acquire),
            corrupt_entries: self.corrupt_entries.load(Ordering::Acquire),
            entry_count: self.entry_count.load(Ordering::Acquire),
            total_bytes: self.total_bytes.load(Ordering::Acquire),
            max_bytes: self.config.max_bytes,
            max_entries: self.config.max_entries,
        }
    }

    /// Atomically store `payload` under `(namespace, fingerprint, key_digest)` and enforce LRU
    /// quotas under the cross-process advisory lock.
    ///
    /// Writes to a unique sibling temporary file, calls `sync_all()`, and publishes via atomic
    /// `rename` so concurrent readers in other threads or processes never observe a torn entry.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::InvalidKey`] if `namespace` is empty,
    /// [`MmapCacheError::EntryTooLarge`] if `MMAP_CACHE_HEADER_BYTES + payload.len() > max_bytes`,
    /// or [`MmapCacheError::Io`] on filesystem or locking failure.
    pub fn put(
        &self,
        namespace: &str,
        fingerprint: &HostFingerprint,
        key_digest: [u8; 32],
        payload: &[u8],
    ) -> Result<[u8; 32], MmapCacheError> {
        if namespace.is_empty() {
            return Err(MmapCacheError::InvalidKey {
                message: "cache namespace must be non-empty".into(),
            });
        }

        let entry_bytes = (MMAP_CACHE_HEADER_BYTES as u64)
            .checked_add(payload.len() as u64)
            .ok_or(MmapCacheError::EntryTooLarge {
                entry_bytes: u64::MAX,
                max_bytes: self.config.max_bytes,
            })?;

        if entry_bytes > self.config.max_bytes {
            return Err(MmapCacheError::EntryTooLarge {
                entry_bytes,
                max_bytes: self.config.max_bytes,
            });
        }

        let key_hash = compute_cache_key(namespace, fingerprint, key_digest);
        let payload_sha256 = Sha256::digest(payload);
        let header = encode_entry_header(payload.len() as u64, &payload_sha256);

        let hex = encode_hex(&key_hash);
        let final_path = self.entries_dir.join(format!("{hex}.cdc"));
        let pid = std::process::id();
        let nonce = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.entries_dir.join(format!(".tmp.{hex}.{pid}.{nonce}"));

        let write_result = (|| -> io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(&header)?;
            file.write_all(payload)?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(MmapCacheError::Io {
                operation: "write and sync temporary entry",
                source,
            });
        }

        if let Err(source) = atomic_replace(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(MmapCacheError::Io {
                operation: "atomic rename cache entry",
                source,
            });
        }

        // Invalidate any stale in-process mapping for `key_hash` and record fresh access.
        {
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
            warm.mappings.remove(&key_hash);
            warm.record_touch(key_hash);
        }

        // Update cross-process LRU index and enforce `max_bytes` / `max_entries` quotas.
        self.update_index_and_evict(Some((key_hash, entry_bytes)))?;
        self.puts.fetch_add(1, Ordering::Relaxed);

        Ok(key_hash)
    }

    /// Look up `(namespace, fingerprint, key_digest)` and return a zero-copy read-only
    /// [`MmapCacheEntry`], or `Ok(None)` on miss.
    ///
    /// Corrupted or truncated files are automatically quarantined/removed and treated cleanly as
    /// cache misses without panicking or returning an error.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::InvalidKey`] if `namespace` is empty, or [`MmapCacheError::Io`]
    /// for unexpected non-`NotFound` OS errors while opening or mapping an entry.
    pub fn get(
        &self,
        namespace: &str,
        fingerprint: &HostFingerprint,
        key_digest: [u8; 32],
    ) -> Result<Option<MmapCacheEntry>, MmapCacheError> {
        if namespace.is_empty() {
            return Err(MmapCacheError::InvalidKey {
                message: "cache namespace must be non-empty".into(),
            });
        }

        let key_hash = compute_cache_key(namespace, fingerprint, key_digest);
        let mut name_buf = [0u8; 68];
        let path = self
            .entries_dir
            .join(format_entry_file_name(&key_hash, &mut name_buf));

        // Fast warm path: stat-validate cached read-only mmap view without re-opening or re-hashing
        // when the on-disk `(dev, ino, len, mtime)` identity is unchanged.
        if self.config.verify_mode == ChecksumVerifyMode::OnLoad {
            let meta = match fs::metadata(&path) {
                Ok(m) => m,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
                    warm.mappings.remove(&key_hash);
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                Err(source) => {
                    return Err(MmapCacheError::Io {
                        operation: "stat cache entry",
                        source,
                    });
                }
            };

            let disk_id = FileIdentity::from_metadata(&meta);
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());

            if let Some(cached) = warm.mappings.get(&key_hash)
                && cached.identity == disk_id
            {
                let backing = Arc::clone(&cached.backing);
                let payload_len = cached.payload_len;
                let payload_sha256 = cached.payload_sha256;
                let tick = warm.record_touch(key_hash);
                if let Some(slot) = warm.mappings.get_mut(&key_hash) {
                    slot.last_used = tick;
                }
                drop(warm);

                self.hits.fetch_add(1, Ordering::Relaxed);

                return Ok(Some(MmapCacheEntry {
                    backing,
                    payload_len,
                    key_hash,
                    payload_sha256,
                }));
            }

            warm.mappings.remove(&key_hash);
        }

        // Cold load path: open, map read-only, validate 64-byte header + full SHA-256 digest.
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            Err(source) => {
                return Err(MmapCacheError::Io {
                    operation: "open cache entry",
                    source,
                });
            }
        };

        let meta = file.metadata().map_err(|source| MmapCacheError::Io {
            operation: "fstat cache entry",
            source,
        })?;
        let identity = FileIdentity::from_metadata(&meta);
        let Ok(file_len) = usize::try_from(meta.len()) else {
            drop(file);
            self.handle_corrupt_entry(&path, key_hash, identity);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };

        if file_len < MMAP_CACHE_HEADER_BYTES {
            drop(file);
            self.handle_corrupt_entry(&path, key_hash, identity);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        let backing = match MmapBacking::map_readonly(&file, file_len) {
            Ok(b) => Arc::new(b),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            Err(source) => {
                return Err(MmapCacheError::Io {
                    operation: "mmap cache entry",
                    source,
                });
            }
        };

        // Close file descriptor immediately; OS mapping remains valid.
        drop(file);

        let raw = backing.as_slice();
        let Some(parsed) = decode_entry_header(raw, file_len) else {
            drop(backing);
            self.handle_corrupt_entry(&path, key_hash, identity);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };

        let payload = &raw[MMAP_CACHE_HEADER_BYTES..MMAP_CACHE_HEADER_BYTES + parsed.payload_len];
        let actual_sha = Sha256::digest(payload);

        if actual_sha != parsed.payload_sha256 {
            drop(backing);
            self.handle_corrupt_entry(&path, key_hash, identity);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        // Validated entry: cache warm read-only mapping and record LRU touch.
        {
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
            let tick = warm.record_touch(key_hash);

            if self.config.verify_mode == ChecksumVerifyMode::OnLoad {
                warm.insert_mapping(
                    key_hash,
                    WarmEntry {
                        identity,
                        backing: Arc::clone(&backing),
                        payload_len: parsed.payload_len,
                        payload_sha256: parsed.payload_sha256,
                        last_used: tick,
                    },
                    self.config.max_warm_mappings,
                );
            }
        }

        self.hits.fetch_add(1, Ordering::Relaxed);

        Ok(Some(MmapCacheEntry {
            backing,
            payload_len: parsed.payload_len,
            key_hash,
            payload_sha256: parsed.payload_sha256,
        }))
    }

    /// Remove a specific cached entry from disk and the warm mapping table, returning `true` if
    /// an entry was removed.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::InvalidKey`] if `namespace` is empty, or [`MmapCacheError::Io`]
    /// if acquiring the advisory lock or removing the file fails.
    pub fn remove(
        &self,
        namespace: &str,
        fingerprint: &HostFingerprint,
        key_digest: [u8; 32],
    ) -> Result<bool, MmapCacheError> {
        if namespace.is_empty() {
            return Err(MmapCacheError::InvalidKey {
                message: "cache namespace must be non-empty".into(),
            });
        }

        let key_hash = compute_cache_key(namespace, fingerprint, key_digest);
        let mut name_buf = [0u8; 68];
        let path = self
            .entries_dir
            .join(format_entry_file_name(&key_hash, &mut name_buf));

        let _lock = FileLockGuard::lock_exclusive(&self.lock_path).map_err(|source| {
            MmapCacheError::Io {
                operation: "acquire advisory lock for remove",
                source,
            }
        })?;

        {
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
            warm.mappings.remove(&key_hash);
            warm.pending_touches.remove(&key_hash);
        }

        let removed = match fs::remove_file(&path) {
            Ok(()) => true,
            Err(err) if err.kind() == io::ErrorKind::NotFound => false,
            Err(source) => {
                return Err(MmapCacheError::Io {
                    operation: "remove cache entry",
                    source,
                });
            }
        };

        let mut index = LruIndex::load(&self.index_path);
        index.records.remove(&key_hash);
        let _ = index.save_atomic(&self.index_path);

        let (count, bytes) = self.scan_disk_totals();
        self.entry_count.store(count, Ordering::Release);
        self.total_bytes.store(bytes, Ordering::Release);

        Ok(removed)
    }

    /// Synchronize pending in-process LRU touches and explicitly enforce `max_bytes` /
    /// `max_entries` quotas under the cross-process advisory lock, returning the number of entries
    /// evicted.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::Io`] if lock acquisition or index persistence fails.
    pub fn enforce_quota(&self) -> Result<u64, MmapCacheError> {
        self.update_index_and_evict_with_limits(
            None,
            self.config.max_bytes,
            self.config.max_entries,
        )
    }

    /// Synchronize pending in-process LRU touches and evict oldest entries down to explicit
    /// ad-hoc `(max_bytes, max_entries)` ceilings without recreating the [`MmapDiskCache`],
    /// returning the number of entries evicted.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::Io`] if lock acquisition or index persistence fails.
    pub fn enforce_quota_to(
        &self,
        max_bytes: u64,
        max_entries: usize,
    ) -> Result<u64, MmapCacheError> {
        self.update_index_and_evict_with_limits(None, max_bytes, max_entries)
    }

    /// Refresh and return live `(entry_count, total_bytes)` directly from disk.
    pub fn disk_usage(&self) -> (usize, u64) {
        let (count, bytes) = self.scan_disk_totals();
        self.entry_count.store(count, Ordering::Release);
        self.total_bytes.store(bytes, Ordering::Release);
        (count, bytes)
    }

    fn handle_corrupt_entry(&self, path: &Path, key_hash: [u8; 32], corrupt_id: FileIdentity) {
        self.corrupt_entries.fetch_add(1, Ordering::Relaxed);

        {
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
            warm.mappings.remove(&key_hash);
            warm.pending_touches.remove(&key_hash);
        }

        // Acquire advisory lock and verify the file inode still matches the corrupted instance so
        // a concurrent atomic replacement by another writer is never accidentally unlinked.
        let Ok(_lock) = FileLockGuard::lock_exclusive(&self.lock_path) else {
            return;
        };

        let Ok(cur_meta) = fs::metadata(path) else {
            return;
        };

        if !FileIdentity::from_metadata(&cur_meta).same_inode(&corrupt_id) {
            return;
        }

        if self.config.quarantine_corrupt {
            let _ = fs::create_dir_all(&self.quarantine_dir);
            let pid = std::process::id();
            let nonce = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let q_name = format!("{}.{pid}.{nonce}.corrupt", encode_hex(&key_hash));
            let q_path = self.quarantine_dir.join(q_name);

            if fs::rename(path, &q_path).is_err() {
                let _ = fs::remove_file(path);
            }
        } else {
            let _ = fs::remove_file(path);
        }

        let mut index = LruIndex::load(&self.index_path);
        index.records.remove(&key_hash);
        let _ = index.save_atomic(&self.index_path);

        let (count, bytes) = self.scan_disk_totals();
        self.entry_count.store(count, Ordering::Release);
        self.total_bytes.store(bytes, Ordering::Release);
    }

    fn update_index_and_evict(
        &self,
        just_written: Option<([u8; 32], u64)>,
    ) -> Result<u64, MmapCacheError> {
        self.update_index_and_evict_with_limits(
            just_written,
            self.config.max_bytes,
            self.config.max_entries,
        )
    }

    fn update_index_and_evict_with_limits(
        &self,
        just_written: Option<([u8; 32], u64)>,
        max_bytes: u64,
        max_entries: usize,
    ) -> Result<u64, MmapCacheError> {
        let _lock = FileLockGuard::lock_exclusive(&self.lock_path).map_err(|source| {
            MmapCacheError::Io {
                operation: "acquire advisory lock for LRU eviction",
                source,
            }
        })?;

        let mut index = LruIndex::load(&self.index_path);

        let pending_touches = {
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
            warm.drain_touches_sorted()
        };

        for (key, _) in pending_touches {
            if let Some(entry) = index.records.get_mut(&key) {
                index.next_seq = index.next_seq.wrapping_add(1).max(1);
                entry.0 = index.next_seq;
            }
        }

        // Scan live `.cdc` files currently on disk.
        let mut live: Vec<([u8; 32], u64, u128, u64)> = Vec::new();
        let mut total_bytes: u64 = 0;

        let read_dir = fs::read_dir(&self.entries_dir).map_err(|source| MmapCacheError::Io {
            operation: "scan entries directory",
            source,
        })?;

        for dir_entry in read_dir {
            let Ok(de) = dir_entry else {
                continue;
            };
            let file_name = de.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let Some(stem) = name_str.strip_suffix(".cdc") else {
                continue;
            };
            let Some(key_hash) = decode_hex(stem) else {
                continue;
            };

            let Ok(meta) = de.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }

            let byte_len = meta.len();
            let mtime_ns = FileIdentity::from_metadata(&meta).mtime_nanos();
            let seq = index.records.get(&key_hash).map_or(0, |&(s, _)| s);

            total_bytes = total_bytes.saturating_add(byte_len);
            live.push((key_hash, seq, mtime_ns, byte_len));
        }

        let protected_key = just_written.map(|(k, _)| k);

        if let Some((written_key, written_bytes)) = just_written {
            index.next_seq = index.next_seq.wrapping_add(1).max(1);
            let new_seq = index.next_seq;
            index.records.insert(written_key, (new_seq, written_bytes));

            if let Some(slot) = live.iter_mut().find(|e| e.0 == written_key) {
                slot.1 = new_seq;
                slot.3 = written_bytes;
            }
        }

        // Order oldest-first by `(logical_seq, mtime_ns, key_hash)` for deterministic LRU eviction.
        live.sort_unstable_by_key(|a| (a.1, a.2, a.0));

        let mut evicted: u64 = 0;
        let mut live_count = live.len();
        let mut evicted_keys: HashSet<[u8; 32]> = HashSet::new();

        for &(key_hash, _, _, byte_len) in &live {
            if total_bytes <= max_bytes && live_count <= max_entries {
                break;
            }

            if protected_key == Some(key_hash) {
                continue;
            }

            let victim_path = self.entries_dir.join(entry_file_name(&key_hash));
            let _ = fs::remove_file(&victim_path);

            total_bytes = total_bytes.saturating_sub(byte_len);
            live_count = live_count.saturating_sub(1);
            evicted += 1;
            evicted_keys.insert(key_hash);
        }

        if !evicted_keys.is_empty() {
            let mut warm = self.warm.lock().unwrap_or_else(|e| e.into_inner());
            for key in &evicted_keys {
                warm.mappings.remove(key);
                warm.pending_touches.remove(key);
            }
        }

        // Rebuild index containing only surviving entries.
        let mut new_records = HashMap::with_capacity(live_count);
        for &(key_hash, seq, _, byte_len) in &live {
            if !evicted_keys.contains(&key_hash) {
                new_records.insert(key_hash, (seq, byte_len));
            }
        }
        index.records = new_records;

        index
            .save_atomic(&self.index_path)
            .map_err(|source| MmapCacheError::Io {
                operation: "save LRU index",
                source,
            })?;

        if evicted > 0 {
            self.evictions.fetch_add(evicted, Ordering::Relaxed);
        }
        self.entry_count.store(live_count, Ordering::Release);
        self.total_bytes.store(total_bytes, Ordering::Release);

        Ok(evicted)
    }

    fn scan_disk_totals(&self) -> (usize, u64) {
        let Ok(read_dir) = fs::read_dir(&self.entries_dir) else {
            return (0, 0);
        };

        let mut count = 0usize;
        let mut bytes = 0u64;

        for de in read_dir.flatten() {
            let fname = de.file_name();
            let Some(s) = fname.to_str() else {
                continue;
            };
            if !s.ends_with(".cdc") {
                continue;
            }
            if let Ok(meta) = de.metadata()
                && meta.is_file()
            {
                count += 1;
                bytes = bytes.saturating_add(meta.len());
            }
        }

        (count, bytes)
    }
}

impl fmt::Debug for MmapDiskCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmapDiskCache")
            .field("root_dir", &self.config.root_dir)
            .field("stats", &self.stats())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cauldrun_core::{HARDWARE_WISDOM_SCHEMA_VERSION, WisdomStr};

    fn test_fp(gpu: &str) -> HostFingerprint {
        HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("aarch64"),
            cpu_cores: 12,
            fast_cores: 8,
            l1d_bytes: 131_072,
            l2_bytes: 16_777_216,
            l3_slc_bytes: 33_554_432,
            has_sme2: true,
            has_avx512: false,
            gpu_name: WisdomStr::from_str_truncating(gpu),
            gpu_is_uma: true,
        }
    }

    fn temp_cache_dir(tag: &str) -> PathBuf {
        let pid = std::process::id();
        let nonce = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("cauldrun-mmap-cache-unit-{tag}-{pid}-{nonce}"))
    }

    #[test]
    fn key_derivation_isolates_namespaces_and_host_fingerprints() {
        let fp_a = test_fp("Apple M6 Pro");
        let fp_b = test_fp("Apple M6 Max");
        let digest = Sha256::digest(b"kernel-ir-v1");

        let k1 = compute_cache_key(CACHE_NS_GSD1, &fp_a, digest);
        let k2 = compute_cache_key(CACHE_NS_GFC1, &fp_a, digest);
        let k3 = compute_cache_key(CACHE_NS_GSD1, &fp_b, digest);
        let k4 = compute_cache_key(CACHE_NS_GSD1, &fp_a, digest);

        assert_eq!(k1, k4);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
    }

    #[test]
    fn put_get_quarantine_and_lru_eviction_roundtrip() {
        let dir = temp_cache_dir("basic");
        let _ = fs::remove_dir_all(&dir);

        let fp = test_fp("Apple M6 Pro");
        let cache = MmapDiskCache::open(
            MmapCacheConfig::new(&dir)
                .with_max_entries(2)
                .with_max_bytes(1024 * 1024)
                .with_quarantine_corrupt(true),
        )
        .expect("open cache");

        let d1 = Sha256::digest(b"entry-1");
        let d2 = Sha256::digest(b"entry-2");
        let d3 = Sha256::digest(b"entry-3");

        cache
            .put(CACHE_NS_SYMBOLIC_LU, &fp, d1, b"payload-one")
            .unwrap();
        cache
            .put(CACHE_NS_SYMBOLIC_LU, &fp, d2, b"payload-two")
            .unwrap();

        // Promote d1 to MRU; d2 becomes LRU.
        let hit1 = cache
            .get(CACHE_NS_SYMBOLIC_LU, &fp, d1)
            .unwrap()
            .expect("d1 hit");
        assert_eq!(hit1.as_slice(), b"payload-one");
        drop(hit1);

        // Inserting d3 must evict d2 (LRU), keeping d1 and d3.
        cache
            .put(CACHE_NS_SYMBOLIC_LU, &fp, d3, b"payload-three")
            .unwrap();
        assert!(cache.get(CACHE_NS_SYMBOLIC_LU, &fp, d2).unwrap().is_none());
        assert_eq!(
            cache
                .get(CACHE_NS_SYMBOLIC_LU, &fp, d1)
                .unwrap()
                .unwrap()
                .as_slice(),
            b"payload-one"
        );
        assert_eq!(
            cache
                .get(CACHE_NS_SYMBOLIC_LU, &fp, d3)
                .unwrap()
                .unwrap()
                .as_slice(),
            b"payload-three"
        );

        // Corrupt d3 on disk and verify quarantine + miss without panic.
        let d3_path = cache.entry_path(CACHE_NS_SYMBOLIC_LU, &fp, d3);
        let mut raw = fs::read(&d3_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&d3_path, &raw).unwrap();

        assert!(cache.get(CACHE_NS_SYMBOLIC_LU, &fp, d3).unwrap().is_none());
        assert!(!d3_path.exists());
        assert!(cache.stats().corrupt_entries >= 1);

        let quarantined = fs::read_dir(dir.join("quarantine")).unwrap().count();
        assert_eq!(quarantined, 1);

        // Empty 0-byte payload roundtrip.
        let d_empty = Sha256::digest(b"empty-entry");
        cache.put(CACHE_NS_GSD1, &fp, d_empty, b"").unwrap();
        let empty_hit = cache
            .get(CACHE_NS_GSD1, &fp, d_empty)
            .unwrap()
            .expect("empty payload hit");
        assert!(empty_hit.is_empty());
        assert_eq!(empty_hit.as_slice(), b"");
        drop(empty_hit);

        let _ = fs::remove_dir_all(&dir);
    }
}
