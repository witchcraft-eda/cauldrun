//! Pull-based peer worker pool ([`PullCoordinator`] + [`PullWorker`]) for owned hardware
//! (zero open worker firewall ports, zero SSH), with attested trust-zone filtering, polite
//! workstation throttling (`MemoryBudget` + desktop GPU yield + `PauseBarrier` drain),
//! `< 50 ms` remote cancellation, and automatic worker-drop retry.
#![forbid(unsafe_code)]

use crate::pairing::current_unix_seconds;
use crate::policy::{
    ArtifactPolicy, AttestedIdentity, DefaultPolicyEngine, PolicyEngine, TrustRoot,
};
use crate::protocol::{WireMessage, deterministic_chunk_seed, read_frame, write_frame};
use crate::{
    BlobDigest, BlobStore, ChunkProgress, ChunkResult, ClusterCancelToken, ClusterError,
    ClusterJob, ClusterJobReport, RemoteChunkContext, WorkerCapabilities,
};
use cauldrun_core::{JobPriority, MemoryBudget};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

static NEXT_PULL_JOB_ID: AtomicU64 = AtomicU64::new(10_000);

/// Polite workstation resource-governance configuration for a [`PullWorker`].
///
/// Wires directly into CR13's [`MemoryBudget`], desktop GPU-yield probe (`HardwareArbiter`),
/// and cooperative pause/drain probe (`PauseBarrier` / `SIGTERM`) so background peer workers
/// never disrupt foreground desktop work or OOM-kill a shared workstation.
#[derive(Clone, Default)]
pub struct PoliteWorkstationConfig {
    /// Optional cooperative [`MemoryBudget`] checked before executing each pulled chunk.
    pub memory_budget: Option<Arc<MemoryBudget>>,
    /// Advisory bytes reserved from `memory_budget` per pulled chunk when no per-job limit is set.
    pub default_chunk_memory_bytes: u64,
    /// Optional probe returning `true` when the desktop workstation GPU is busy with interactive
    /// 3D/UI workloads (background `Batch` chunks yield briefly before executing).
    pub gpu_yield_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Optional probe returning `true` when graceful checkpoint/preemption pause is requested.
    pub pause_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Poll interval while politely yielding to foreground desktop GPU or pause barriers.
    pub yield_poll_interval: Duration,
}

impl std::fmt::Debug for PoliteWorkstationConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoliteWorkstationConfig")
            .field("has_memory_budget", &self.memory_budget.is_some())
            .field(
                "default_chunk_memory_bytes",
                &self.default_chunk_memory_bytes,
            )
            .field("has_gpu_yield_probe", &self.gpu_yield_probe.is_some())
            .field("has_pause_probe", &self.pause_probe.is_some())
            .finish()
    }
}

struct RegisteredPullPeer {
    identity: AttestedIdentity,
    capabilities: WorkerCapabilities,
    reader: Mutex<TcpStream>,
    writer: Arc<Mutex<TcpStream>>,
    synced_blobs: Mutex<HashSet<BlobDigest>>,
    alive: AtomicBool,
}

impl RegisteredPullPeer {
    fn send_cancel(&self, job_id: u64) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }
        if let Ok(mut w) = self.writer.lock() {
            let _ = write_frame(&mut *w, &WireMessage::CancelJob { job_id });
        }
    }

    fn ensure_blobs_synced(
        &self,
        digests: &[BlobDigest],
        blobs: &HashMap<BlobDigest, Arc<[u8]>>,
    ) -> Result<u64, ClusterError> {
        let mut to_check = Vec::new();
        {
            let synced = self.synced_blobs.lock().unwrap_or_else(|e| e.into_inner());
            for &d in digests {
                if !synced.contains(&d) && !to_check.contains(&d) {
                    to_check.push(d);
                }
            }
        }

        if to_check.is_empty() {
            return Ok(0);
        }

        {
            let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            write_frame(
                &mut *w,
                &WireMessage::CheckBlobs {
                    digests: to_check.clone(),
                },
            )?;
        }

        let missing = {
            let mut r = self.reader.lock().unwrap_or_else(|e| e.into_inner());
            let _ = r.set_read_timeout(Some(Duration::from_secs(10)));
            match read_frame(&mut *r)? {
                WireMessage::MissingBlobs { digests } => digests,
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!(
                            "expected MissingBlobs from pull worker `{}`, got {other:?}",
                            self.identity.claims.node_id
                        ),
                    });
                }
            }
        };

        let mut uploaded = 0u64;
        for digest in missing {
            let data = blobs.get(&digest).ok_or_else(|| ClusterError::Protocol {
                message: format!("chunk references unknown local blob {digest}"),
            })?;

            {
                let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                write_frame(
                    &mut *w,
                    &WireMessage::PutBlob {
                        digest,
                        data: data.to_vec(),
                    },
                )?;
            }

            {
                let mut r = self.reader.lock().unwrap_or_else(|e| e.into_inner());
                match read_frame(&mut *r)? {
                    WireMessage::PutBlobAck {
                        digest: ack_digest, ..
                    } if ack_digest == digest => {
                        uploaded += 1;
                    }
                    other => {
                        return Err(ClusterError::Protocol {
                            message: format!(
                                "expected PutBlobAck from pull worker `{}`, got {other:?}",
                                self.identity.claims.node_id
                            ),
                        });
                    }
                }
            }
        }

        {
            let mut synced = self.synced_blobs.lock().unwrap_or_else(|e| e.into_inner());
            for d in to_check {
                synced.insert(d);
            }
        }

        Ok(uploaded)
    }
}

/// Coordinator listening on a single port for outbound connections from attested [`PullWorker`]
/// nodes (workers require zero open inbound firewall ports and zero SSH).
pub struct PullCoordinator {
    local_addr: SocketAddr,
    trust_root: TrustRoot,
    policy_engine: Arc<dyn PolicyEngine>,
    peers: Arc<Mutex<Vec<Arc<RegisteredPullPeer>>>>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl PullCoordinator {
    /// Bind a [`PullCoordinator`] on `addr` using `trust_root` and [`DefaultPolicyEngine`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if binding `addr` fails.
    pub fn bind(addr: SocketAddr, trust_root: TrustRoot) -> Result<Self, ClusterError> {
        Self::bind_with_policy_engine(addr, trust_root, Arc::new(DefaultPolicyEngine))
    }

    /// Bind a [`PullCoordinator`] with a custom [`PolicyEngine`] implementation.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if binding `addr` fails.
    pub fn bind_with_policy_engine(
        addr: SocketAddr,
        trust_root: TrustRoot,
        policy_engine: Arc<dyn PolicyEngine>,
    ) -> Result<Self, ClusterError> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let peers: Arc<Mutex<Vec<Arc<RegisteredPullPeer>>>> = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let accept_peers = Arc::clone(&peers);
        let accept_shutdown = Arc::clone(&shutdown);
        let accept_root = trust_root.clone();

        let accept_thread = thread::Builder::new()
            .name("cauldrun-pull-coord-accept".into())
            .spawn(move || {
                while !accept_shutdown.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_nodelay(true);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));

                            if let Ok(WireMessage::RegisterPullWorker {
                                identity,
                                capabilities,
                            }) = read_frame(&mut stream)
                            {
                                let verified =
                                    accept_root.verify(&identity, current_unix_seconds());
                                match verified {
                                    Ok(()) => {
                                        let ack = WireMessage::RegisterAck {
                                            accepted: true,
                                            message: String::new(),
                                        };
                                        if write_frame(&mut stream, &ack).is_ok()
                                            && let Ok(writer_stream) = stream.try_clone()
                                        {
                                            let peer = Arc::new(RegisteredPullPeer {
                                                identity,
                                                capabilities,
                                                reader: Mutex::new(stream),
                                                writer: Arc::new(Mutex::new(writer_stream)),
                                                synced_blobs: Mutex::new(HashSet::new()),
                                                alive: AtomicBool::new(true),
                                            });
                                            let mut list = accept_peers
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner());
                                            list.push(peer);
                                        }
                                    }
                                    Err(err) => {
                                        let _ = write_frame(
                                            &mut stream,
                                            &WireMessage::RegisterAck {
                                                accepted: false,
                                                message: err.to_string(),
                                            },
                                        );
                                    }
                                }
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
            trust_root,
            policy_engine,
            peers,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    /// Coordinator socket address for workers to dial outbound.
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Coordinator [`TrustRoot`] fingerprint for mDNS / pairing URI advertisements.
    #[inline]
    pub fn trust_root_fingerprint(&self) -> String {
        self.trust_root.fingerprint()
    }

    /// Number of currently live, cryptographically attested pull workers connected.
    pub fn live_worker_count(&self) -> usize {
        let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter(|p| p.alive.load(Ordering::Acquire))
            .count()
    }

    /// Wait up to `timeout` until at least `min_workers` attested pull workers have connected.
    pub fn wait_for_workers(&self, min_workers: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while self.live_worker_count() < min_workers {
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(5));
        }
        true
    }

    /// Snapshot attested node IDs and capabilities of all currently live pull workers.
    pub fn connected_workers(&self) -> Vec<(String, WorkerCapabilities)> {
        let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter(|p| p.alive.load(Ordering::Acquire))
            .map(|p| (p.identity.claims.node_id.clone(), p.capabilities.clone()))
            .collect()
    }

    /// Submit `job` subject to the strict intersection of `input_policies` (`PDK ∩ netlist ∩ project`),
    /// routing work strictly to attested pull workers matching the intersected trust-zone policy.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`] if `input_policies` conflict,
    /// [`ClusterError::NoEligibleWorkers`] if no live attested worker satisfies the effective
    /// policy, [`ClusterError::Cancelled`] on remote cancellation, or
    /// [`ClusterError::RetriesExhausted`] if retries fail.
    pub fn submit_job_with_policy(
        &self,
        job: &ClusterJob,
        input_policies: &[ArtifactPolicy],
        cancel: &ClusterCancelToken,
    ) -> Result<ClusterJobReport, ClusterError> {
        self.submit_job_with_policy_and_progress(job, input_policies, cancel, |_| {})
    }

    /// Submit `job` with strict trust-zone policy enforcement and streaming chunk progress.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::submit_job_with_policy`].
    pub fn submit_job_with_policy_and_progress<P>(
        &self,
        job: &ClusterJob,
        input_policies: &[ArtifactPolicy],
        cancel: &ClusterCancelToken,
        on_progress: P,
    ) -> Result<ClusterJobReport, ClusterError>
    where
        P: Fn(ChunkProgress) + Sync,
    {
        let job_id = NEXT_PULL_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let effective = self.policy_engine.effective_policy(input_policies)?;

        if cancel.is_cancelled() {
            return Err(ClusterError::Cancelled);
        }

        if job.chunks.is_empty() {
            return Ok(ClusterJobReport {
                job_id,
                results: Vec::new(),
                retries: 0,
                blobs_uploaded: 0,
            });
        }

        let eligible: Vec<Arc<RegisteredPullPeer>> = {
            let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .filter(|p| {
                    p.alive.load(Ordering::Acquire)
                        && self
                            .policy_engine
                            .authorize_worker(&effective, &p.identity.claims)
                })
                .cloned()
                .collect()
        };

        if eligible.is_empty() {
            return Err(ClusterError::NoEligibleWorkers {
                message: format!(
                    "no connected attested worker matches intersected compute selector {:?}",
                    effective.compute_selector.required
                ),
            });
        }

        struct PendingItem {
            slot_idx: usize,
            attempts: u32,
        }

        struct SharedState {
            queue: VecDeque<PendingItem>,
            results: Vec<Option<ChunkResult>>,
            completed: usize,
            in_flight: usize,
            active_workers: usize,
            retries: u32,
            blobs_uploaded: u64,
            error: Option<ClusterError>,
            aborted: bool,
        }

        let total_chunks = job.chunks.len();
        let mut queue = VecDeque::with_capacity(total_chunks);
        for slot_idx in 0..total_chunks {
            queue.push_back(PendingItem {
                slot_idx,
                attempts: 0,
            });
        }

        let shared = Arc::new((
            Mutex::new(SharedState {
                queue,
                results: vec![None; total_chunks],
                completed: 0,
                in_flight: 0,
                active_workers: eligible.len(),
                retries: 0,
                blobs_uploaded: 0,
                error: None,
                aborted: false,
            }),
            Condvar::new(),
        ));

        let stop_watcher = Arc::new(AtomicBool::new(false));
        let watcher = cancel.is_cancellable().then(|| {
            let c_clone = cancel.clone();
            let w_peers = eligible.clone();
            let w_shared = Arc::clone(&shared);
            let w_stop = Arc::clone(&stop_watcher);

            thread::Builder::new()
                .name("cauldrun-pull-cancel".into())
                .spawn(move || {
                    c_clone.wait_cancelled_or_stop(&w_stop);
                    if c_clone.is_cancelled() {
                        {
                            let mut st = w_shared.0.lock().unwrap_or_else(|e| e.into_inner());
                            st.aborted = true;
                            if st.error.is_none() {
                                st.error = Some(ClusterError::Cancelled);
                            }
                            w_shared.1.notify_all();
                        }
                        for peer in &w_peers {
                            peer.send_cancel(job_id);
                        }
                    }
                })
                .ok()
        });

        let progress_ref = &on_progress;

        thread::scope(|scope| {
            for peer in &eligible {
                let peer = Arc::clone(peer);
                let shared = Arc::clone(&shared);
                let cancel = cancel.clone();

                scope.spawn(move || {
                    loop {
                        let item = {
                            let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if st.aborted || cancel.is_cancelled() {
                                    st.active_workers = st.active_workers.saturating_sub(1);
                                    shared.1.notify_all();
                                    return;
                                }

                                if let Some(next) = st.queue.pop_front() {
                                    st.in_flight += 1;
                                    break next;
                                }

                                if st.completed == total_chunks || st.in_flight == 0 {
                                    st.active_workers = st.active_workers.saturating_sub(1);
                                    shared.1.notify_all();
                                    return;
                                }

                                st = shared.1.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                        };

                        let spec = &job.chunks[item.slot_idx];
                        let seed = deterministic_chunk_seed(job.job_seed, spec.chunk_id);
                        let timeout_ms =
                            job.limits.chunk_timeout.as_millis().min(u64::MAX as u128) as u64;

                        let exec_res = (|| -> Result<(Vec<u8>, u64), ClusterError> {
                            let uploaded =
                                peer.ensure_blobs_synced(&spec.blob_digests, &job.blobs)?;

                            if cancel.is_cancelled() {
                                return Err(ClusterError::Cancelled);
                            }

                            {
                                let mut w = peer.writer.lock().unwrap_or_else(|e| e.into_inner());
                                write_frame(
                                    &mut *w,
                                    &WireMessage::RunChunk {
                                        job_id,
                                        generation: job.generation,
                                        priority: job.priority,
                                        chunk_id: spec.chunk_id,
                                        seed,
                                        max_memory_bytes: job.limits.max_memory_bytes,
                                        timeout_ms,
                                        blob_digests: spec.blob_digests.clone(),
                                        payload: spec.payload.clone(),
                                    },
                                )?;
                            }

                            let deadline = Instant::now() + job.limits.chunk_timeout;
                            let mut r = peer.reader.lock().unwrap_or_else(|e| e.into_inner());
                            let _ = r.set_read_timeout(Some(Duration::from_millis(25)));

                            loop {
                                if cancel.is_cancelled() {
                                    peer.send_cancel(job_id);
                                    return Err(ClusterError::Cancelled);
                                }
                                if Instant::now() >= deadline {
                                    peer.send_cancel(job_id);
                                    return Err(ClusterError::Timeout {
                                        chunk_id: spec.chunk_id,
                                    });
                                }

                                match read_frame(&mut *r) {
                                    Ok(WireMessage::ChunkCompleted {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        payload,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        return Ok((payload, uploaded));
                                    }
                                    Ok(WireMessage::ChunkFailed {
                                        cancelled,
                                        message,
                                        chunk_id,
                                        ..
                                    }) => {
                                        if cancelled || cancel.is_cancelled() {
                                            return Err(ClusterError::Cancelled);
                                        }
                                        return Err(ClusterError::ChunkFailed {
                                            chunk_id,
                                            message,
                                        });
                                    }
                                    Ok(_) => continue,
                                    Err(ClusterError::Io(ref err))
                                        if matches!(
                                            err.kind(),
                                            ErrorKind::WouldBlock | ErrorKind::TimedOut
                                        ) =>
                                    {
                                        continue;
                                    }
                                    Err(err) => return Err(err),
                                }
                            }
                        })();

                        match exec_res {
                            Ok((payload, uploaded)) => {
                                let completed_now = {
                                    let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                    st.in_flight = st.in_flight.saturating_sub(1);
                                    st.blobs_uploaded = st.blobs_uploaded.saturating_add(uploaded);
                                    st.results[item.slot_idx] = Some(ChunkResult {
                                        chunk_id: spec.chunk_id,
                                        payload,
                                    });
                                    st.completed += 1;
                                    let c = st.completed;
                                    shared.1.notify_all();
                                    c
                                };

                                progress_ref(ChunkProgress {
                                    job_id,
                                    chunk_id: spec.chunk_id,
                                    completed_chunks: completed_now,
                                    total_chunks,
                                });
                            }
                            Err(ClusterError::Cancelled) => {
                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.aborted = true;
                                if st.error.is_none() {
                                    st.error = Some(ClusterError::Cancelled);
                                }
                                st.active_workers = st.active_workers.saturating_sub(1);
                                shared.1.notify_all();
                                return;
                            }
                            Err(ClusterError::ChunkFailed { chunk_id, message }) => {
                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.aborted = true;
                                if st.error.is_none() {
                                    st.error =
                                        Some(ClusterError::ChunkFailed { chunk_id, message });
                                }
                                st.active_workers = st.active_workers.saturating_sub(1);
                                shared.1.notify_all();
                                return;
                            }
                            Err(_) => {
                                peer.alive.store(false, Ordering::Release);

                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.active_workers = st.active_workers.saturating_sub(1);

                                let next_attempt = item.attempts + 1;
                                if next_attempt > job.limits.max_retries {
                                    st.aborted = true;
                                    if st.error.is_none() {
                                        st.error = Some(ClusterError::RetriesExhausted {
                                            chunk_id: spec.chunk_id,
                                            attempts: next_attempt,
                                        });
                                    }
                                } else if st.active_workers == 0 {
                                    st.aborted = true;
                                    if st.error.is_none() {
                                        st.error = Some(ClusterError::NoAvailableWorkers);
                                    }
                                } else {
                                    st.retries += 1;
                                    st.queue.push_front(PendingItem {
                                        slot_idx: item.slot_idx,
                                        attempts: next_attempt,
                                    });
                                }

                                shared.1.notify_all();
                                return;
                            }
                        }
                    }
                });
            }
        });

        stop_watcher.store(true, Ordering::Release);
        cancel.wake_watchers();
        if let Some(Some(handle)) = watcher {
            let _ = handle.join();
        }

        let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = st.error.take() {
            return Err(err);
        }
        if cancel.is_cancelled() {
            return Err(ClusterError::Cancelled);
        }

        let mut results = Vec::with_capacity(total_chunks);
        for slot in st.results.drain(..) {
            let Some(res) = slot else {
                return Err(ClusterError::NoAvailableWorkers);
            };
            results.push(res);
        }

        Ok(ClusterJobReport {
            job_id,
            results,
            retries: st.retries,
            blobs_uploaded: st.blobs_uploaded,
        })
    }

    /// Gracefully shut down the coordinator listener and notify connected pull workers.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);

        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }

        let peers = {
            let mut guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for peer in peers {
            if let Ok(mut w) = peer.writer.lock() {
                let _ = write_frame(&mut *w, &WireMessage::Shutdown);
            }
        }
    }
}

impl Drop for PullCoordinator {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

type PullHandlerFn =
    dyn Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static;

/// Outbound pull-based peer worker dialing a [`PullCoordinator`] (requiring zero open inbound
/// ports on the worker machine) with attested identity registration and polite workstation mode.
pub struct PullWorker {
    shutdown: Arc<AtomicBool>,
    yield_count: Arc<AtomicU64>,
    worker_thread: Option<JoinHandle<()>>,
}

impl PullWorker {
    /// Dial `coordinator_addr` outbound, register `identity` + `capabilities`, and begin pulling
    /// chunks under `polite` workstation resource governance.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] on connection failure or [`ClusterError::InvalidAttestation`]
    /// if the coordinator rejects `identity`.
    pub fn connect<F>(
        coordinator_addr: SocketAddr,
        identity: AttestedIdentity,
        capabilities: WorkerCapabilities,
        blobs: Arc<BlobStore>,
        polite: PoliteWorkstationConfig,
        handler: F,
    ) -> Result<Self, ClusterError>
    where
        F: Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static,
    {
        let mut stream = TcpStream::connect_timeout(&coordinator_addr, Duration::from_secs(5))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));

        write_frame(
            &mut stream,
            &WireMessage::RegisterPullWorker {
                identity,
                capabilities,
            },
        )?;

        match read_frame(&mut stream)? {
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
            .spawn(move || serve_pull_worker(stream, blobs, polite, handler, sd, yc))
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
    payload: Vec<u8>,
    cancel_flag: Arc<AtomicBool>,
}

fn serve_pull_worker(
    mut reader: TcpStream,
    blobs: Arc<BlobStore>,
    polite: PoliteWorkstationConfig,
    handler: Arc<PullHandlerFn>,
    shutdown: Arc<AtomicBool>,
    yield_count: Arc<AtomicU64>,
) {
    let Ok(writer_stream) = reader.try_clone() else {
        return;
    };

    let _ = reader.set_read_timeout(Some(Duration::from_millis(25)));
    let writer = Arc::new(Mutex::new(writer_stream));
    let cancel_flags: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let cancelled_jobs: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));

    let (tx, rx) = mpsc::channel::<PullQueuedChunk>();

    let exec_writer = Arc::clone(&writer);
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

            while let Ok(chunk) = rx.recv() {
                // Polite workstation mode: pause background batch chunks while desktop GPU yield
                // or PauseBarrier is active, while keeping interactive chunks immediate.
                while !exec_shutdown.load(Ordering::Acquire)
                    && !chunk.cancel_flag.load(Ordering::Acquire)
                {
                    let paused = polite.pause_probe.as_ref().is_some_and(|p| p());
                    let gpu_busy = chunk.priority == JobPriority::Batch
                        && polite.gpu_yield_probe.as_ref().is_some_and(|p| p());

                    if !paused && !gpu_busy {
                        break;
                    }

                    exec_yields.fetch_add(1, Ordering::AcqRel);
                    thread::sleep(poll_sleep);
                }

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

                // Cooperative MemoryBudget reservation for polite workstation safety.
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
                            let reply = WireMessage::ChunkFailed {
                                job_id: chunk.job_id,
                                chunk_id: chunk.chunk_id,
                                cancelled: false,
                                message: err.to_string(),
                            };
                            if let Ok(mut w) = exec_writer.lock() {
                                let _ = write_frame(&mut *w, &reply);
                            }
                            continue;
                        }
                    }
                } else {
                    None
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
                );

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
            WireMessage::CheckBlobs { digests } => {
                let missing = blobs.missing(&digests);
                if let Ok(mut w) = writer.lock()
                    && write_frame(&mut *w, &WireMessage::MissingBlobs { digests: missing })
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

                if tx
                    .send(PullQueuedChunk {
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

    drop(tx);
    if let Ok(handle) = exec_thread {
        let _ = handle.join();
    }
}
