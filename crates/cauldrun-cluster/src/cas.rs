//! Local-first `SHA-256` Content-Addressed Storage ([`LocalCas`]), target-triple binary artifact
//! keying ([`TargetArtifactKey`]), client-side envelope encryption integration, and the pluggable
//! [`BlobStoreBackend`] trait seam for tiered/commercial object-store backends.
#![forbid(unsafe_code)]

use crate::crypto::{EncryptedEnvelope, EnvelopeKey};
use crate::policy::RetentionPolicy;
use crate::{BlobDigest, BlobStore, BlobStoreStats, ClusterError};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

/// Pluggable content-addressed storage backend trait.
///
/// Implemented by local [`BlobStore`] / [`LocalCas`] and designed as the clean extension seam for
/// future tiered/org-wide S3, GCS, or OCI object-store backends without changing worker protocols.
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

/// Standalone local-first `SHA-256` Content-Addressed Storage engine (`#![forbid(unsafe_code)]`),
/// usable directly without networking (for run ledgers, waveform pointers, and compiled model
/// caches) or shared with peer workers.
///
/// Supports:
/// - Plaintext content-addressed blobs and `(source_sha256, target_triple)` compiled artifacts;
/// - Optional client-side [`EncryptedEnvelope`] sealing/unwrapping so disk/object layers never
///   store plaintext for sensitive PDKs or netlists;
/// - Strict [`RetentionPolicy::RamOnly`] isolation keeping ephemeral blobs strictly in RAM.
#[derive(Debug)]
pub struct LocalCas {
    persistent: Arc<BlobStore>,
    ephemeral: Arc<BlobStore>,
    target_index: RwLock<HashMap<BlobDigest, BlobDigest>>,
}

impl LocalCas {
    /// Create a purely in-memory [`LocalCas`] (zero filesystem I/O).
    pub fn in_memory() -> Self {
        Self {
            persistent: Arc::new(BlobStore::in_memory()),
            ephemeral: Arc::new(BlobStore::in_memory()),
            target_index: RwLock::new(HashMap::new()),
        }
    }

    /// Create a disk-backed [`LocalCas`] storing persistent blobs under `dir` while keeping
    /// [`RetentionPolicy::RamOnly`] blobs strictly in RAM.
    pub fn with_disk_dir(dir: PathBuf) -> Self {
        Self {
            persistent: Arc::new(BlobStore::with_disk_dir(dir)),
            ephemeral: Arc::new(BlobStore::in_memory()),
            target_index: RwLock::new(HashMap::new()),
        }
    }

    /// Borrow the underlying persistent [`BlobStore`] (for sharing with peer workers).
    #[inline]
    pub fn persistent_store(&self) -> &Arc<BlobStore> {
        &self.persistent
    }

    /// Store a plaintext blob respecting `retention` (`RamOnly` never touches disk) and return
    /// its SHA-256 [`BlobDigest`].
    pub fn put_with_retention(&self, data: Vec<u8>, retention: RetentionPolicy) -> BlobDigest {
        match retention {
            RetentionPolicy::RamOnly { .. } => self.ephemeral.put(data),
            RetentionPolicy::DiskCache { .. } => self.persistent.put(data),
        }
    }

    /// Retrieve a blob from either the RAM-only ephemeral tier or the persistent disk tier.
    pub fn get_plain(&self, digest: &BlobDigest) -> Option<Arc<[u8]>> {
        self.ephemeral
            .get(digest)
            .or_else(|| self.persistent.get(digest))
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
    /// [`ClusterError::EnvelopeAuthFailed`] if MAC or plaintext-digest verification fails.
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

    /// Store a compiled binary artifact indexed by `(source_sha256, target_triple)` so
    /// heterogeneous machines retrieve only binaries matching their own host triple.
    pub fn put_target_artifact(&self, key: &TargetArtifactKey, binary: Vec<u8>) -> BlobDigest {
        let bin_digest = self.persistent.put(binary);
        let mut idx = self.target_index.write().unwrap_or_else(|e| e.into_inner());
        idx.insert(key.index_digest(), bin_digest);
        bin_digest
    }

    /// Retrieve a compiled binary artifact matching `(source_sha256, target_triple)`, or `None`
    /// if no binary has been built for that target triple yet.
    pub fn get_target_artifact(&self, key: &TargetArtifactKey) -> Option<Arc<[u8]>> {
        let bin_digest = {
            let idx = self.target_index.read().unwrap_or_else(|e| e.into_inner());
            *idx.get(&key.index_digest())?
        };
        self.persistent.get(&bin_digest)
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
}

impl BlobStoreBackend for LocalCas {
    fn put_verified(&self, digest: BlobDigest, data: Vec<u8>) -> Result<bool, ClusterError> {
        self.persistent.put_verified(digest, data)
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
        Ok(a || b)
    }

    fn stats(&self) -> BlobStoreStats {
        self.persistent.stats()
    }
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

        // RamOnly blobs purge cleanly without touching persistent store.
        let ram_digest = cas.put_with_retention(
            b"ephemeral-secret".to_vec(),
            RetentionPolicy::RamOnly { ttl_job_end: true },
        );
        assert!(cas.contains(&ram_digest));
        cas.purge_ephemeral();
        assert!(!cas.contains(&ram_digest));
        assert!(cas.get_target_artifact(&mac_key).is_some());

        // Client-side envelope encryption stores only ciphertext.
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
}
