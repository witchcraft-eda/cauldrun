//! Domain-neutral, `#![forbid(unsafe_code)]` local-first & distributed `SHA-256` CAS with
//! audited `ChaCha20-Poly1305` client-side envelope encryption, real TLS 1.3 mutual-TLS
//! (`rustls` + `rustls-pure`, Ed25519 X.509 certificates embedding [`AttestedClaims`]) pull-based
//! peer worker pool for owned hardware, SPAKE2 6-digit PIN pairing, live UDP multicast mDNS
//! (`224.0.0.251:5353`), `< 50 ms` remote cancellation, standalone `cauldrun-worker` daemon
//! templates, and clean extension trait seams for commercial autoscalers (`Kubernetes`, `Slurm`,
//! `LSF`).
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod blob;
mod cas;
mod client;
mod crypto;
mod daemon;
mod dag;
mod dag_adaptive;
mod fuzz_hooks;
#[cfg(feature = "http-cas")]
mod http_cas;
mod mdns;
mod pairing;
mod panel_cache;
mod policy;
mod protocol;
mod pull;
pub mod sandbox;
pub mod simtest;
mod tls;
mod worker;

pub use blob::{BlobDigest, BlobStore, BlobStoreStats, STREAM_CHUNK_BYTES};
pub use cas::{
    BlobStoreBackend, CHUNKED_MANIFEST_MAGIC, CasGcReport, ChunkRef, ChunkedBlobManifest,
    DeltaSyncReport, FastCdcConfig, LocalCas, ResumableUpload, TargetArtifactKey, chunk_slice,
    compress_chunk, decompress_chunk, diff_missing_chunks, host_target_triple,
    reassemble_from_chunks,
};
pub use client::{ClusterCancelToken, ClusterClient, ClusterJob, ClusterJobReport};
pub use crypto::{
    EncryptedEnvelope, EnvelopeKey, WrappedZoneKey, aead_open, aead_seal, constant_time_eq,
    fill_random, hkdf_sha256_expand, hkdf_sha256_extract, hmac_sha256, random_bytes_32,
    random_nonce,
};
pub use daemon::{
    ServiceTemplateKind, WorkerCliAction, WorkerDaemonConfig, parse_worker_cli_args,
    render_service_template, worker_cli_help,
};
pub use dag::{
    DagExecutionReport, DagExecutor, DagNode, DagNodeOutput, DagNodeReceipt, DagSpec,
    TaskReceiptCache, canonical_policy_digest, compute_dag_action_key,
};
pub use dag_adaptive::{
    AdaptiveDagAction, AdaptiveDagReport, AdaptiveWaveSnapshot, DagBranchDecision,
};
pub use fuzz_hooks::{
    fuzz_decode_encrypted_envelope, fuzz_decode_mdns_packet, fuzz_decode_wire_frame,
    fuzz_parse_pairing_uri,
};
#[cfg(feature = "http-cas")]
pub use http_cas::{HttpPresignedCas, PresignedUrlProvider, StaticPrefixUrlProvider};
pub use mdns::{
    MDNS_MULTICAST_V4, MDNS_PORT, MDNS_SERVICE_TYPE, MdnsAnnouncement, MdnsBrowser, MdnsResponder,
    decode_mdns_response, encode_mdns_query, encode_mdns_response, is_mdns_service_query,
};
pub use pairing::{
    PairingClient, PairingGrant, PairingServer, PairingSession, Spake2CoordinatorExchange,
    Spake2WorkerHandshake, validate_six_digit_pin,
};
pub use panel_cache::{PanelCacheStats, PanelKey, PanelLease, SingleTransferPanelBuffer};
pub use policy::{
    ArtifactPolicy, AttestedClaims, AttestedIdentity, DefaultPolicyEngine, FleetPacingMode,
    LabelSelector, NodeProvisioner, OsPowerThermalProbe, PolicyEngine, PowerSource,
    PowerThermalHysteresis, PowerThermalHysteresisConfig, PowerThermalProbe, PowerThermalSnapshot,
    ProvisionRequest, ProvisionedNode, RetentionPolicy, SimulatedPowerThermalProbe,
    StaticPeerProvisioner, ThermalPressure, TrustRoot, decode_power_thermal_labels,
    encode_power_thermal_labels,
};
pub use protocol::{
    ChunkProgress, ChunkResult, ChunkSpec, JobLimits, MAX_FRAME_BYTES, PeerHardwareSummary,
    WorkerCapabilities, deterministic_chunk_seed,
};
pub use pull::{
    ClusterRoutingOptions, CostTierPolicy, PoliteWorkstationConfig, PullCoordinator, PullWorker,
    StragglerPolicy, WorkloadAffinity,
};
pub use sandbox::{
    ENV_SANDBOX_ROLE, ENV_SHM_BULK_BYTES, ENV_SHM_BULK_NAME, ENV_SHM_RING_NAME, SandboxBackend,
    SandboxError, SandboxProfile, SandboxedChild, SandboxedCommand, WorkerSandboxPolicy,
    WorkerSandboxRole, confine_current_process, current_sandbox_backend, spawn_sandboxed,
};
pub use simtest::{
    DEFAULT_SIM_BASE_EPOCH_S, SimAdaptiveDagRunReport, SimClock, SimCluster, SimDagRunReport,
    SimFaultEvent, SimFaultKind, SimFaultProfile, SimRng, SimWorkerSpec,
};
pub use tls::{
    ATTESTED_CLAIMS_OID, CertRevocationList, NodeTlsIdentity, build_coordinator_server_config,
    build_worker_client_config, extract_claims_from_cert_der, tls_crypto_provider,
};
pub use worker::{ClusterWorker, RemoteChunkContext};

/// Errors returned by the distributed cluster transport, TLS 1.3 mTLS, CAS, SPAKE2 pairing,
/// and trust-zone policy engine.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ClusterError {
    /// Underlying TCP, UDP, or filesystem I/O failure.
    #[error("cluster I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Wire framing or protocol invariant violation.
    #[error("cluster protocol error: {message}")]
    Protocol {
        /// Explanation of the malformed or unexpected wire message.
        message: String,
    },

    /// Cryptographic primitive, OS CSPRNG, or key/certificate generation failure.
    #[error("cluster cryptography error: {message}")]
    Crypto {
        /// Explanation of the cryptographic failure.
        message: String,
    },

    /// TLS 1.3 mutual-TLS configuration, certificate verification, or handshake failure.
    #[error("cluster TLS 1.3 error: {message}")]
    Tls {
        /// Explanation of the TLS failure.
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

    /// Client-side AEAD envelope authentication, key-unwrap, or plaintext digest check failed.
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

    /// SPAKE2 6-digit pairing PIN handshake failed (invalid PIN, expired, locked out, or replayed).
    #[error("cluster pairing failed: {message}")]
    PairingFailed {
        /// Explanation of the pairing rejection.
        message: String,
    },

    /// Peer's cryptographic [`AttestedIdentity`] or X.509 certificate attestation failed.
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

    /// Submitted [`DagSpec`] contains a cyclic dependency.
    #[error("cyclic DAG dependency: {message}")]
    CyclicDag {
        /// Diagnostic explaining the cycle.
        message: String,
    },

    /// OS-enforced process sandbox validation or confinement failure.
    #[error("cluster sandbox error: {0}")]
    Sandbox(#[from] SandboxError),
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
