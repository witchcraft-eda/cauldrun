//! Domain-neutral, `#![forbid(unsafe_code)]` distributed task-offload transport,
//! SHA-256 content-addressed artifact cache, out-of-band remote cancellation (`< 50 ms`),
//! and fault-tolerant deterministic replay for `cauldrun`.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod blob;
mod client;
mod protocol;
mod worker;

pub use blob::{BlobDigest, BlobStore, BlobStoreStats};
pub use client::{ClusterCancelToken, ClusterClient, ClusterJob, ClusterJobReport};
pub use protocol::{
    ChunkProgress, ChunkResult, ChunkSpec, JobLimits, MAX_FRAME_BYTES, WorkerCapabilities,
    deterministic_chunk_seed,
};
pub use worker::{ClusterWorker, RemoteChunkContext};

/// Errors returned by the distributed cluster transport and content-addressed blob cache.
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
