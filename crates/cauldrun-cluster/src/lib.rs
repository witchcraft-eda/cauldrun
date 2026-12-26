//! Domain-neutral, `#![forbid(unsafe_code)]` local-first & distributed `SHA-256` CAS with
//! client-side envelope encryption, pull-based peer worker pool for owned hardware, mDNS /
//! 6-digit PIN pairing, fine-grained attested Trust-Zone policies, `< 50 ms` remote cancellation,
//! and clean extension trait seams for commercial autoscalers (`Kubernetes`, `Slurm`, `LSF`).
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod blob;
mod cas;
mod client;
mod crypto;
mod pairing;
mod policy;
mod protocol;
mod pull;
mod worker;

pub use blob::{BlobDigest, BlobStore, BlobStoreStats};
pub use cas::{BlobStoreBackend, LocalCas, TargetArtifactKey, host_target_triple};
pub use client::{ClusterCancelToken, ClusterClient, ClusterJob, ClusterJobReport};
pub use crypto::{
    EncryptedEnvelope, EnvelopeKey, WrappedZoneKey, constant_time_eq, hkdf_sha256_expand,
    hkdf_sha256_extract, hmac_sha256,
};
pub use pairing::{MDNS_SERVICE_TYPE, MdnsAnnouncement, PairingSession, validate_six_digit_pin};
pub use policy::{
    ArtifactPolicy, AttestedClaims, AttestedIdentity, DefaultPolicyEngine, LabelSelector,
    NodeProvisioner, PolicyEngine, ProvisionRequest, ProvisionedNode, RetentionPolicy,
    StaticPeerProvisioner, TrustRoot,
};
pub use protocol::{
    ChunkProgress, ChunkResult, ChunkSpec, JobLimits, MAX_FRAME_BYTES, WorkerCapabilities,
    deterministic_chunk_seed,
};
pub use pull::{PoliteWorkstationConfig, PullCoordinator, PullWorker};
pub use worker::{ClusterWorker, RemoteChunkContext};

/// Errors returned by the distributed cluster transport, CAS, pairing, and trust-zone policy engine.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ClusterError {
    /// Underlying TCP or filesystem I/O failure.
    #[error("cluster I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Wire framing or protocol invariant violation.
    #[error("cluster protocol error: {message}")]
    Protocol {
        /// Explanation of the malformed or unexpected wire message.
        message: String,
    },

    /// Uploaded blob payload did not match its advertised SHA-256 [`BlobDigest`].
    #[error("blob SHA-256 mismatch: expected {expected}, got {actual}")]
    DigestMismatch {
        /// Expected SHA-256 digest.
        expected: BlobDigest,
        /// Actual SHA-256 digest computed over received bytes.
        actual: BlobDigest,
    },

    /// Client-side envelope encryption MAC, key-wrap, or plaintext digest verification failed.
    #[error("encrypted envelope authentication failed")]
    EnvelopeAuthFailed,

    /// Requested trust zone is not authorized to unwrap an encrypted blob's DEK.
    #[error("trust zone `{zone}` is not authorized to unwrap encrypted envelope")]
    UnauthorizedTrustZone {
        /// Rejected trust-zone name.
        zone: String,
    },

    /// Input artifact policies have an empty or contradictory intersection.
    #[error("artifact trust-zone policy conflict: {message}")]
    PolicyConflict {
        /// Explanation of the conflicting constraints.
        message: String,
    },

    /// No live attested worker satisfies the intersected trust-zone policy.
    #[error("no eligible attested workers match job policy: {message}")]
    NoEligibleWorkers {
        /// Summary of unsatisfied policy requirements.
        message: String,
    },

    /// 6-digit pairing PIN handshake failed (invalid PIN, expired, or replayed).
    #[error("cluster pairing failed: {message}")]
    PairingFailed {
        /// Explanation of the pairing rejection.
        message: String,
    },

    /// Peer's cryptographic [`AttestedIdentity`] signature failed verification or expired.
    #[error("invalid peer attestation: {message}")]
    InvalidAttestation {
        /// Explanation of the attestation failure.
        message: String,
    },

    /// No live worker nodes remain available to execute pending chunks.
    #[error("no live cluster workers available")]
    NoAvailableWorkers,

    /// Remote job was cooperatively cancelled via [`ClusterCancelToken`].
    #[error("cluster job cancelled")]
    Cancelled,

    /// Remote chunk exceeded its configured [`JobLimits::chunk_timeout`].
    #[error("cluster chunk {chunk_id} timed out")]
    Timeout {
        /// Identifier of the chunk that timed out.
        chunk_id: u64,
    },

    /// Worker handler returned an application-level error for a chunk.
    #[error("cluster chunk {chunk_id} failed: {message}")]
    ChunkFailed {
        /// Identifier of the chunk that failed.
        chunk_id: u64,
        /// Diagnostic string returned by the worker handler.
        message: String,
    },

    /// Chunk failed transport/timeout recovery more than [`JobLimits::max_retries`] times.
    #[error("cluster chunk {chunk_id} exhausted retries after {attempts} attempts")]
    RetriesExhausted {
        /// Identifier of the chunk whose retry budget was exhausted.
        chunk_id: u64,
        /// Total attempts performed.
        attempts: u32,
    },
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
