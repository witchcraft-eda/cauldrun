//! Remote [`ClusterWorker`] TCP server with content-addressed [`BlobStore`] deduplication
//! and out-of-band instant `CancelJob` preemption.
#![forbid(unsafe_code)]

use crate::protocol::{
    MAX_FRAME_BYTES, WireMessage, read_frame, sanitize_progress_fraction, write_frame,
};
use crate::{BlobDigest, BlobStore, ClusterError, WorkerCapabilities};
use cauldrun_core::JobPriority;
use std::collections::{HashMap, HashSet};
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

type CheckpointSink<'a> = dyn Fn(&[u8]) -> Option<BlobDigest> + 'a;
pub(crate) type ProgressSink<'a> = dyn Fn(f32, u64, Vec<u8>, bool) -> bool + 'a;

/// Execution context passed to a [`ClusterWorker`] or [`crate::PullWorker`] chunk handler.
pub struct RemoteChunkContext<'a> {
    job_id: u64,
    generation: u64,
    priority: JobPriority,
    chunk_id: u64,
    seed: u64,
    max_memory_bytes: u64,
    timeout: Duration,
    blob_digests: &'a [BlobDigest],
    blobs: &'a BlobStore,
    cancel_flag: &'a AtomicBool,
    chunk_cancel_flag: Option<&'a AtomicBool>,
    resume_checkpoint: Option<&'a [u8]>,
    checkpoint_sink: Option<&'a CheckpointSink<'a>>,
    progress_sink: Option<&'a ProgressSink<'a>>,
}

impl<'a> RemoteChunkContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        job_id: u64,
        generation: u64,
        priority: JobPriority,
        chunk_id: u64,
        seed: u64,
        max_memory_bytes: u64,
        timeout: Duration,
        blob_digests: &'a [BlobDigest],
        blobs: &'a BlobStore,
        cancel_flag: &'a AtomicBool,
    ) -> Self {
        Self {
            job_id,
            generation,
            priority,
            chunk_id,
            seed,
            max_memory_bytes,
            timeout,
            blob_digests,
            blobs,
            cancel_flag,
            chunk_cancel_flag: None,
            resume_checkpoint: None,
            checkpoint_sink: None,
            progress_sink: None,
        }
    }

    pub(crate) const fn with_recovery(
        mut self,
        chunk_cancel_flag: Option<&'a AtomicBool>,
        resume_checkpoint: Option<&'a [u8]>,
        checkpoint_sink: Option<&'a CheckpointSink<'a>>,
    ) -> Self {
        self.chunk_cancel_flag = chunk_cancel_flag;
        self.resume_checkpoint = resume_checkpoint;
        self.checkpoint_sink = checkpoint_sink;
        self
    }

    pub(crate) const fn with_progress_sink(
        mut self,
        progress_sink: Option<&'a ProgressSink<'a>>,
    ) -> Self {
        self.progress_sink = progress_sink;
        self
    }

    /// Coordinator-assigned job identifier.
    #[inline]
    pub const fn job_id(&self) -> u64 {
        self.job_id
    }

    /// Monotonic generation epoch carried by this job.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Priority lane (`Interactive` or `Batch`) requested by the coordinator.
    #[inline]
    pub const fn priority(&self) -> JobPriority {
        self.priority
    }

    /// Idempotent chunk identifier within the job.
    #[inline]
    pub const fn chunk_id(&self) -> u64 {
        self.chunk_id
    }

    /// Topology-independent deterministic 64-bit seed derived for `(job_seed, chunk_id)`.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Advisory memory budget in bytes (`0` = unbounded).
    #[inline]
    pub const fn max_memory_bytes(&self) -> u64 {
        self.max_memory_bytes
    }

    /// Per-chunk wall-clock timeout configured by the coordinator.
    #[inline]
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Content-addressed blob digests declared as inputs for this chunk.
    #[inline]
    pub fn blob_digests(&self) -> &'a [BlobDigest] {
        self.blob_digests
    }

    /// Look up a pre-synced read-only input blob by SHA-256 [`BlobDigest`].
    #[inline]
    pub fn blob(&self, digest: &BlobDigest) -> Option<Arc<[u8]>> {
        self.blobs.get(digest)
    }

    /// Optional checkpoint payload saved by an earlier preempted or straggling attempt of this
    /// chunk, enabling seamless continuation on a migrated worker.
    #[inline]
    pub fn resume_checkpoint(&self) -> Option<&'a [u8]> {
        self.resume_checkpoint
    }

    /// Persist an intermediate checkpoint blob and stream it asynchronously to the coordinator so
    /// a preempted or migrated peer can resume from this state without repeating prior work.
    #[inline]
    pub fn save_checkpoint(&self, data: &[u8]) -> Option<BlobDigest> {
        self.checkpoint_sink.and_then(|sink| sink(data))
    }

    /// Stream an ordered live progress / thin-client payload frame back to the coordinator over
    /// the active transport (bounded by [`MAX_FRAME_BYTES`]).
    ///
    /// Returns `true` if the frame was accepted for delivery, or `false` if no progress stream is
    /// attached or `payload` exceeds the wire frame limit.
    #[inline]
    pub fn report_stream_frame(
        &self,
        fraction: f32,
        sequence: u64,
        payload: Vec<u8>,
        is_final: bool,
    ) -> bool {
        // Reserve 64 bytes for the WireMessage::ChunkProgress header envelope.
        if payload.len().saturating_add(64) > MAX_FRAME_BYTES {
            return false;
        }

        let clamped = sanitize_progress_fraction(fraction);
        self.progress_sink
            .is_some_and(|sink| sink(clamped, sequence, payload, is_final))
    }

    /// Non-blocking check returning `true` immediately when the coordinator cancels this job,
    /// supersedes this chunk attempt via straggler speculation, or the worker shuts down.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
            || self
                .chunk_cancel_flag
                .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

type ChunkHandlerFn =
    dyn Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static;

struct QueuedChunk {
    job_id: u64,
    generation: u64,
    priority: JobPriority,
    chunk_id: u64,
    seed: u64,
    max_memory_bytes: u64,
    timeout_ms: u64,
    blob_digests: Vec<BlobDigest>,
    payload: Vec<u8>,
    cancel_flag: Arc<AtomicBool>,
}

/// Listening remote compute worker accepting TCP connections from [`crate::ClusterClient`].
///
/// Each accepted connection splits frame reading from chunk execution so out-of-band `CancelJob`
/// messages flip the active chunk's [`RemoteChunkContext::is_cancelled`] flag immediately
/// (`< 1 ms` on loopback).
pub struct ClusterWorker {
    local_addr: SocketAddr,
    blobs: Arc<BlobStore>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
    conn_threads: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl ClusterWorker {
    /// Bind a new worker listener on `addr` advertising `capabilities`, storing deduplicated
    /// blobs in `blobs`, and executing each incoming chunk with `handler`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if binding `addr` fails.
    pub fn bind<F>(
        addr: SocketAddr,
        capabilities: WorkerCapabilities,
        blobs: Arc<BlobStore>,
        handler: F,
    ) -> Result<Self, ClusterError>
    where
        F: Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static,
    {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let conn_threads: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
        let handler: Arc<ChunkHandlerFn> = Arc::new(handler);

        let accept_shutdown = Arc::clone(&shutdown);
        let accept_blobs = Arc::clone(&blobs);
        let accept_conns = Arc::clone(&conn_threads);

        let accept_thread = thread::Builder::new()
            .name(format!("cauldrun-worker-accept-{}", capabilities.hostname))
            .spawn(move || {
                while !accept_shutdown.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_nodelay(true);

                            let caps = capabilities.clone();
                            let b = Arc::clone(&accept_blobs);
                            let h = Arc::clone(&handler);
                            let sd = Arc::clone(&accept_shutdown);

                            if let Ok(handle) = thread::Builder::new()
                                .name("cauldrun-worker-conn".into())
                                .spawn(move || serve_connection(stream, caps, b, h, sd))
                                && let Ok(mut list) = accept_conns.lock()
                            {
                                list.push(handle);
                            }
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => {
                            if accept_shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
            })
            .map_err(ClusterError::Io)?;

        Ok(Self {
            local_addr,
            blobs,
            shutdown,
            accept_thread: Some(accept_thread),
            conn_threads,
        })
    }

    /// Socket address this worker is listening on (useful when binding port `0`).
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Shared [`BlobStore`] used by this worker.
    #[inline]
    pub fn blob_store(&self) -> &Arc<BlobStore> {
        &self.blobs
    }

    /// Signal shutdown and wait for the accept loop and active connections to stop.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);

        // Nudge non-blocking accept loop promptly if needed.
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }

        let handles = {
            let mut guard = self.conn_threads.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };

        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for ClusterWorker {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn serve_connection(
    mut reader: TcpStream,
    capabilities: WorkerCapabilities,
    blobs: Arc<BlobStore>,
    handler: Arc<ChunkHandlerFn>,
    shutdown: Arc<AtomicBool>,
) {
    let Ok(writer_stream) = reader.try_clone() else {
        return;
    };

    let _ = reader.set_read_timeout(Some(Duration::from_millis(50)));
    let writer = Arc::new(Mutex::new(writer_stream));
    let cancel_flags: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let cancelled_jobs: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));

    let (tx, rx) = mpsc::channel::<QueuedChunk>();

    let exec_writer = Arc::clone(&writer);
    let exec_blobs = Arc::clone(&blobs);
    let exec_handler = Arc::clone(&handler);
    let exec_shutdown = Arc::clone(&shutdown);

    let exec_thread = thread::Builder::new()
        .name("cauldrun-worker-exec".into())
        .spawn(move || {
            while let Ok(chunk) = rx.recv() {
                if exec_shutdown.load(Ordering::Acquire)
                    || chunk.cancel_flag.load(Ordering::Acquire)
                {
                    let reply = WireMessage::ChunkFailed {
                        job_id: chunk.job_id,
                        chunk_id: chunk.chunk_id,
                        cancelled: true,
                        message: "cancelled before execution".into(),
                    };
                    if let Ok(mut w) = exec_writer.lock() {
                        let _ = write_frame(&mut *w, &reply);
                    }
                    continue;
                }

                let prog_writer = Arc::clone(&exec_writer);
                let job_id = chunk.job_id;
                let chunk_id = chunk.chunk_id;
                let progress_cb =
                    move |fraction: f32, sequence: u64, payload: Vec<u8>, is_final: bool| -> bool {
                        let msg = WireMessage::ChunkProgress {
                            job_id,
                            chunk_id,
                            fraction_bits: sanitize_progress_fraction(fraction).to_bits(),
                            sequence,
                            is_final,
                            payload,
                        };
                        prog_writer
                            .lock()
                            .ok()
                            .is_some_and(|mut w| write_frame(&mut *w, &msg).is_ok())
                    };

                let ctx = RemoteChunkContext::new(
                    chunk.job_id,
                    chunk.generation,
                    chunk.priority,
                    chunk.chunk_id,
                    chunk.seed,
                    chunk.max_memory_bytes,
                    Duration::from_millis(chunk.timeout_ms),
                    &chunk.blob_digests,
                    &exec_blobs,
                    &chunk.cancel_flag,
                )
                .with_progress_sink(Some(&progress_cb));

                let reply = match (exec_handler)(&ctx, &chunk.payload) {
                    Ok(out) if !ctx.is_cancelled() => WireMessage::ChunkCompleted {
                        job_id: chunk.job_id,
                        chunk_id: chunk.chunk_id,
                        payload: out,
                    },
                    Ok(_) => WireMessage::ChunkFailed {
                        job_id: chunk.job_id,
                        chunk_id: chunk.chunk_id,
                        cancelled: true,
                        message: "job cancelled".into(),
                    },
                    Err(msg) => WireMessage::ChunkFailed {
                        job_id: chunk.job_id,
                        chunk_id: chunk.chunk_id,
                        cancelled: ctx.is_cancelled(),
                        message: msg,
                    },
                };

                if let Ok(mut w) = exec_writer.lock()
                    && write_frame(&mut *w, &reply).is_err()
                {
                    break;
                }
            }
        });

    while !shutdown.load(Ordering::Acquire) {
        let msg = match read_frame(&mut reader) {
            Ok(msg) => msg,
            Err(ClusterError::Io(ref err))
                if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
            {
                continue;
            }
            Err(_) => break,
        };

        match msg {
            WireMessage::Hello => {
                let reply = WireMessage::HelloAck(capabilities.clone());
                if let Ok(mut w) = writer.lock()
                    && write_frame(&mut *w, &reply).is_err()
                {
                    break;
                }
            }
            WireMessage::CheckBlobs { digests } => {
                let missing = blobs.missing(&digests);
                let reply = WireMessage::MissingBlobs { digests: missing };
                if let Ok(mut w) = writer.lock()
                    && write_frame(&mut *w, &reply).is_err()
                {
                    break;
                }
            }
            WireMessage::PutBlob { digest, data } => {
                let reply = match blobs.put_verified(digest, data) {
                    Ok(stored) => WireMessage::PutBlobAck { digest, stored },
                    Err(err) => WireMessage::ChunkFailed {
                        job_id: 0,
                        chunk_id: 0,
                        cancelled: false,
                        message: err.to_string(),
                    },
                };
                if let Ok(mut w) = writer.lock()
                    && write_frame(&mut *w, &reply).is_err()
                {
                    break;
                }
            }
            WireMessage::RunChunk {
                job_id,
                generation,
                priority,
                chunk_id,
                seed,
                max_memory_bytes,
                timeout_ms,
                blob_digests,
                checkpoint_digest: _,
                payload,
            } => {
                let already_cancelled = {
                    let guard = cancelled_jobs.lock().unwrap_or_else(|e| e.into_inner());
                    guard.contains(&job_id)
                };

                let flag = {
                    let mut guard = cancel_flags.lock().unwrap_or_else(|e| e.into_inner());
                    let entry = guard
                        .entry(job_id)
                        .or_insert_with(|| Arc::new(AtomicBool::new(already_cancelled)));
                    if already_cancelled {
                        entry.store(true, Ordering::Release);
                    }
                    Arc::clone(entry)
                };

                if tx
                    .send(QueuedChunk {
                        job_id,
                        generation,
                        priority,
                        chunk_id,
                        seed,
                        max_memory_bytes,
                        timeout_ms,
                        blob_digests,
                        payload,
                        cancel_flag: flag,
                    })
                    .is_err()
                {
                    break;
                }
            }
            WireMessage::CancelJob { job_id } => {
                {
                    let mut guard = cancelled_jobs.lock().unwrap_or_else(|e| e.into_inner());
                    guard.insert(job_id);
                }

                let guard = cancel_flags.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(flag) = guard.get(&job_id) {
                    flag.store(true, Ordering::Release);
                }
            }
            WireMessage::Shutdown => break,
            _ => {}
        }
    }

    // Cancel any in-flight chunks if the connection closes or worker shuts down.
    {
        let guard = cancel_flags.lock().unwrap_or_else(|e| e.into_inner());
        for flag in guard.values() {
            flag.store(true, Ordering::Release);
        }
    }

    drop(tx);
    if let Ok(handle) = exec_thread {
        let _ = handle.join();
    }
}
