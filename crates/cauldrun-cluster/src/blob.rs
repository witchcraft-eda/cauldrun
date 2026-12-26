//! Pure-Rust FIPS 180-4 SHA-256 content digests ([`BlobDigest`]) and thread-safe
//! content-addressed artifact caching ([`BlobStore`]).
#![forbid(unsafe_code)]

use crate::ClusterError;
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Pure-Rust FIPS 180-4 SHA-256 content digest (`32` bytes).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlobDigest([u8; 32]);

impl BlobDigest {
    /// Compute the SHA-256 digest of `data`.
    pub fn compute(data: &[u8]) -> Self {
        let mut state = H0;
        let mut block = [0u8; 64];
        let mut block_len = 0usize;
        let total_bits = (data.len() as u64).wrapping_mul(8);
        let mut rem = data;

        while rem.len() >= 64 {
            block.copy_from_slice(&rem[..64]);
            compress(&mut state, &block);
            rem = &rem[64..];
        }

        if !rem.is_empty() {
            block[..rem.len()].copy_from_slice(rem);
            block_len = rem.len();
        }

        block[block_len] = 0x80;
        block_len += 1;

        if block_len > 56 {
            block[block_len..64].fill(0);
            compress(&mut state, &block);
            block_len = 0;
        }

        block[block_len..56].fill(0);
        block[56..64].copy_from_slice(&total_bits.to_be_bytes());
        compress(&mut state, &block);

        let mut out = [0u8; 32];
        for (i, word) in state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }

        Self(out)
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
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);

        for byte in self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }

        out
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

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];

    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }

    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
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
    /// Total payload bytes ingested by [`BlobStore::put`] / [`BlobStore::put_verified`].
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

fn blob_file_path(dir: &std::path::Path, digest: BlobDigest) -> PathBuf {
    dir.join(format!("{}.blob", digest.to_hex()))
}

fn write_blob_atomic(
    dir: &std::path::Path,
    digest: BlobDigest,
    bytes: &[u8],
) -> std::io::Result<()> {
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
