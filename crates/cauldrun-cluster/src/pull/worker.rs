#[cfg(doc)]
use super::PullCoordinator;
use super::TLS_POLL_TIMEOUT;
use super::config::PoliteWorkstationConfig;
use crate::protocol::{FrameReader, WireMessage, sanitize_progress_fraction, write_frame};
use crate::tls::{NodeTlsIdentity, build_worker_client_config};
use crate::{BlobDigest, BlobStore, ClusterError, RemoteChunkContext, WorkerCapabilities};
use cauldrun_core::JobPriority;
use rustls::{ClientConnection, StreamOwned};
use rustls_pki_types::ServerName;
use std::collections::{HashMap, HashSet};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const ACTIVE_TLS_POLL_TIMEOUT: Duration = Duration::from_micros(250);

type PullHandlerFn =
    dyn Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static;

/// Outbound TLS 1.3 mTLS pull-based peer worker dialing a [`PullCoordinator`] (requiring zero
/// open inbound ports on the worker machine) with X.509-attested identity, polite workstation
/// mode, and checkpointed preemption notifications.
pub struct PullWorker {
    shutdown: Arc<AtomicBool>,
    yield_count: Arc<AtomicU64>,
    worker_thread: Option<JoinHandle<()>>,
}

impl PullWorker {
    /// Dial `coordinator_addr` outbound over TLS 1.3 mutual TLS using `identity` (presenting
    /// the worker's Ed25519 X.509 client certificate and pinning `identity.ca_cert_der`),
    /// register `capabilities`, and begin pulling chunks under `polite` workstation governance.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] on TCP failure, [`ClusterError::Tls`] if the TLS 1.3 mTLS
    /// handshake fails (wrong CA, expired, or revoked cert), or [`ClusterError::Protocol`] on
    /// registration failure.
    pub fn connect<F>(
        coordinator_addr: SocketAddr,
        identity: NodeTlsIdentity,
        capabilities: WorkerCapabilities,
        blobs: Arc<BlobStore>,
        polite: PoliteWorkstationConfig,
        handler: F,
    ) -> Result<Self, ClusterError>
    where
        F: Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static,
    {
        let client_cfg = build_worker_client_config(&identity)?;
        let server_name = ServerName::from(coordinator_addr.ip());

        let mut stream = TcpStream::connect_timeout(&coordinator_addr, Duration::from_secs(5))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

        let mut conn =
            ClientConnection::new(client_cfg, server_name).map_err(|err| ClusterError::Tls {
                message: format!("failed to initialize TLS client connection: {err}"),
            })?;

        while conn.is_handshaking() {
            conn.complete_io(&mut stream)
                .map_err(|err| ClusterError::Tls {
                    message: format!("TLS 1.3 mTLS handshake failed: {err}"),
                })?;
        }

        let _ = stream.set_read_timeout(Some(TLS_POLL_TIMEOUT));
        let _ = stream.set_write_timeout(None);

        let mut tls_stream = StreamOwned::new(conn, stream);
        let mut frame_reader = FrameReader::new();

        write_frame(
            &mut tls_stream,
            &WireMessage::RegisterPullWorker { capabilities },
        )?;

        let deadline = Instant::now() + Duration::from_secs(5);
        let ack = loop {
            match frame_reader.poll_read_frame(&mut tls_stream) {
                Ok(Some(msg)) => break msg,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        return Err(ClusterError::Tls {
                            message: "timed out awaiting RegisterAck over TLS 1.3 mTLS".into(),
                        });
                    }
                }
                Err(ClusterError::Io(err)) => {
                    return Err(ClusterError::Tls {
                        message: format!("TLS 1.3 mTLS connection rejected by coordinator: {err}"),
                    });
                }
                Err(err) => return Err(err),
            }
        };

        match ack {
            WireMessage::RegisterAck { accepted: true, .. } => {}
            WireMessage::RegisterAck {
                accepted: false,
                message,
            } => {
                return Err(ClusterError::InvalidAttestation { message });
            }
            other => {
                return Err(ClusterError::Protocol {
                    message: format!("expected RegisterAck, got {other:?}"),
                });
            }
        }

        let shutdown = Arc::new(AtomicBool::new(false));
        let yield_count = Arc::new(AtomicU64::new(0));
        let handler: Arc<PullHandlerFn> = Arc::new(handler);

        let sd = Arc::clone(&shutdown);
        let yc = Arc::clone(&yield_count);

        let worker_thread = thread::Builder::new()
            .name("cauldrun-pull-worker".into())
            .spawn(move || {
                serve_pull_worker(tls_stream, frame_reader, blobs, polite, handler, sd, yc)
            })
            .map_err(ClusterError::Io)?;

        Ok(Self {
            shutdown,
            yield_count,
            worker_thread: Some(worker_thread),
        })
    }

    /// Number of times polite workstation mode yielded before starting a background chunk
    /// (due to desktop GPU yield, `PauseBarrier`, or `MemoryBudget` pressure).
    #[inline]
    pub fn polite_yield_count(&self) -> u64 {
        self.yield_count.load(Ordering::Acquire)
    }

    /// Gracefully disconnect and stop this pull worker.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PullWorker {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

struct PullQueuedChunk {
    job_id: u64,
    generation: u64,
    priority: JobPriority,
    chunk_id: u64,
    seed: u64,
    max_memory_bytes: u64,
    timeout_ms: u64,
    blob_digests: Vec<BlobDigest>,
    checkpoint_digest: Option<BlobDigest>,
    payload: Vec<u8>,
    cancel_flag: Arc<AtomicBool>,
    chunk_cancel_flag: Arc<AtomicBool>,
}

type ChunkCancelMap = Arc<Mutex<HashMap<(u64, u64), Arc<AtomicBool>>>>;

fn serve_pull_worker(
    mut tls_stream: StreamOwned<ClientConnection, TcpStream>,
    mut frame_reader: FrameReader,
    blobs: Arc<BlobStore>,
    polite: PoliteWorkstationConfig,
    handler: Arc<PullHandlerFn>,
    shutdown: Arc<AtomicBool>,
    yield_count: Arc<AtomicU64>,
) {
    let cancel_flags: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let chunk_cancel_flags: ChunkCancelMap = Arc::new(Mutex::new(HashMap::new()));
    let cancelled_jobs: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));
    let cancelled_chunks: Arc<Mutex<HashSet<(u64, u64)>>> = Arc::new(Mutex::new(HashSet::new()));

    let (chunk_tx, chunk_rx) = mpsc::channel::<PullQueuedChunk>();
    let (reply_tx, reply_rx) = mpsc::channel::<WireMessage>();

    let exec_blobs = Arc::clone(&blobs);
    let exec_handler = Arc::clone(&handler);
    let exec_shutdown = Arc::clone(&shutdown);
    let exec_yields = Arc::clone(&yield_count);

    let exec_thread = thread::Builder::new()
        .name("cauldrun-pull-exec".into())
        .spawn(move || {
            let poll_sleep = if polite.yield_poll_interval.is_zero() {
                Duration::from_millis(5)
            } else {
                polite.yield_poll_interval
            };

            while let Ok(chunk) = chunk_rx.recv() {
                let mut sent_paused_notice = false;

                // Polite workstation mode: pause background batch chunks while desktop GPU yield
                // or PauseBarrier is active, notifying coordinator so idle peers can speculate.
                while !exec_shutdown.load(Ordering::Acquire)
                    && !chunk.cancel_flag.load(Ordering::Acquire)
                    && !chunk.chunk_cancel_flag.load(Ordering::Acquire)
                {
                    let paused = polite.pause_probe.as_ref().is_some_and(|p| p());
                    let gpu_busy = chunk.priority == JobPriority::Batch
                        && polite.gpu_yield_probe.as_ref().is_some_and(|p| p());

                    if !paused && !gpu_busy {
                        break;
                    }

                    if !sent_paused_notice {
                        sent_paused_notice = true;
                        let _ = reply_tx.send(WireMessage::ChunkPaused {
                            job_id: chunk.job_id,
                            chunk_id: chunk.chunk_id,
                            checkpoint_digest: chunk.checkpoint_digest,
                        });
                    }

                    exec_yields.fetch_add(1, Ordering::AcqRel);
                    thread::sleep(poll_sleep);
                }

                if exec_shutdown.load(Ordering::Acquire)
                    || chunk.cancel_flag.load(Ordering::Acquire)
                    || chunk.chunk_cancel_flag.load(Ordering::Acquire)
                {
                    let _ = reply_tx.send(WireMessage::ChunkFailed {
                        job_id: chunk.job_id,
                        chunk_id: chunk.chunk_id,
                        cancelled: true,
                        message: "cancelled before execution".into(),
                    });
                    continue;
                }

                let need_bytes = if chunk.max_memory_bytes > 0 {
                    chunk.max_memory_bytes
                } else {
                    polite.default_chunk_memory_bytes
                };

                let _mem_guard = if let Some(ref budget) = polite.memory_budget {
                    match budget.try_reserve(need_bytes) {
                        Ok(guard) => Some(guard),
                        Err(err) => {
                            exec_yields.fetch_add(1, Ordering::AcqRel);
                            let _ = reply_tx.send(WireMessage::ChunkFailed {
                                job_id: chunk.job_id,
                                chunk_id: chunk.chunk_id,
                                cancelled: false,
                                message: err.to_string(),
                            });
                            continue;
                        }
                    }
                } else {
                    None
                };

                let resume_blob = chunk
                    .checkpoint_digest
                    .and_then(|digest| exec_blobs.get(&digest));

                let job_id = chunk.job_id;
                let chunk_id = chunk.chunk_id;
                let ckpt_blobs = Arc::clone(&exec_blobs);
                let ckpt_tx = reply_tx.clone();
                let checkpoint_cb = move |data: &[u8]| -> Option<BlobDigest> {
                    let digest = ckpt_blobs.put(data.to_vec());
                    let _ = ckpt_tx.send(WireMessage::ChunkCheckpoint {
                        job_id,
                        chunk_id,
                        checkpoint_digest: digest,
                        data: data.to_vec(),
                    });
                    Some(digest)
                };

                let prog_tx = reply_tx.clone();
                let progress_cb =
                    move |fraction: f32, sequence: u64, payload: Vec<u8>, is_final: bool| -> bool {
                        prog_tx
                            .send(WireMessage::ChunkProgress {
                                job_id,
                                chunk_id,
                                fraction_bits: sanitize_progress_fraction(fraction).to_bits(),
                                sequence,
                                is_final,
                                payload,
                            })
                            .is_ok()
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
                .with_recovery(
                    Some(&chunk.chunk_cancel_flag),
                    resume_blob.as_deref(),
                    Some(&checkpoint_cb),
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

                if reply_tx.send(reply).is_err() {
                    break;
                }
            }
        });

    let mut active_chunks = 0usize;

    while !shutdown.load(Ordering::Acquire) {
        let mut write_failed = false;
        while let Ok(outbound) = reply_rx.try_recv() {
            let is_terminal = matches!(
                outbound,
                WireMessage::ChunkCompleted { .. } | WireMessage::ChunkFailed { .. }
            );
            if write_frame(&mut tls_stream, &outbound).is_err() {
                write_failed = true;
                break;
            }
            if is_terminal && active_chunks > 0 {
                active_chunks -= 1;
                if active_chunks == 0 {
                    let _ = tls_stream
                        .get_ref()
                        .set_read_timeout(Some(TLS_POLL_TIMEOUT));
                }
            }
        }
        if write_failed {
            break;
        }

        let msg = match frame_reader.poll_read_frame(&mut tls_stream) {
            Ok(Some(msg)) => msg,
            Ok(None) => continue,
            Err(_) => break,
        };

        match msg {
            WireMessage::CheckBlobs { digests } => {
                let missing = blobs.missing(&digests);
                if write_frame(
                    &mut tls_stream,
                    &WireMessage::MissingBlobs { digests: missing },
                )
                .is_err()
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
                if write_frame(&mut tls_stream, &reply).is_err() {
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
                checkpoint_digest,
                payload,
            } => {
                let already_cancelled = cancelled_jobs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(&job_id);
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

                let chunk_cancelled = cancelled_chunks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(&(job_id, chunk_id));
                let chunk_flag = {
                    let mut guard = chunk_cancel_flags.lock().unwrap_or_else(|e| e.into_inner());
                    let entry = guard
                        .entry((job_id, chunk_id))
                        .or_insert_with(|| Arc::new(AtomicBool::new(chunk_cancelled)));
                    if chunk_cancelled {
                        entry.store(true, Ordering::Release);
                    }
                    Arc::clone(entry)
                };

                if chunk_tx
                    .send(PullQueuedChunk {
                        job_id,
                        generation,
                        priority,
                        chunk_id,
                        seed,
                        max_memory_bytes,
                        timeout_ms,
                        blob_digests,
                        checkpoint_digest,
                        payload,
                        cancel_flag: flag,
                        chunk_cancel_flag: chunk_flag,
                    })
                    .is_err()
                {
                    break;
                }

                if active_chunks == 0 {
                    let _ = tls_stream
                        .get_ref()
                        .set_read_timeout(Some(ACTIVE_TLS_POLL_TIMEOUT));
                }
                active_chunks += 1;
            }
            WireMessage::CancelJob { job_id } => {
                cancelled_jobs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(job_id);
                if let Some(flag) = cancel_flags
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&job_id)
                {
                    flag.store(true, Ordering::Release);
                }
            }
            WireMessage::CancelChunk { job_id, chunk_id } => {
                cancelled_chunks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert((job_id, chunk_id));
                if let Some(flag) = chunk_cancel_flags
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&(job_id, chunk_id))
                {
                    flag.store(true, Ordering::Release);
                }
            }
            WireMessage::Shutdown => break,
            _ => {}
        }
    }

    {
        let guard = cancel_flags.lock().unwrap_or_else(|e| e.into_inner());
        for flag in guard.values() {
            flag.store(true, Ordering::Release);
        }
    }

    drop(chunk_tx);
    if let Ok(handle) = exec_thread {
        let _ = handle.join();
    }
}
