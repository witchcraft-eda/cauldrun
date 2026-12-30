//! Coordinator [`ClusterClient`] with SHA-256 blob deduplication, out-of-band remote
//! cancellation (`< 50 ms`), automatic worker-drop retry, and deterministic tree reduction.
#![forbid(unsafe_code)]

use crate::protocol::{
    WireMessage, deterministic_chunk_seed, read_frame, write_frame, write_put_blob_frame,
};
use crate::{
    BlobDigest, BlobStore, ChunkProgress, ChunkResult, ChunkSpec, ClusterError, JobLimits,
    WorkerCapabilities,
};
use cauldrun_core::{DeterministicFold, JobPriority};
use cauldrun_scheduler::ExecutionContext;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{ErrorKind, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);
const CLIENT_PUT_BLOB_MAX_IN_FLIGHT_FRAMES: usize = 16;
const CLIENT_PUT_BLOB_MAX_IN_FLIGHT_BYTES: usize = 4 * 1024 * 1024;

/// Cooperative cancellation token broadcast out-of-band to all active remote workers.
#[derive(Clone, Debug)]
pub struct ClusterCancelToken {
    inner: Option<Arc<CancelState>>,
}

#[derive(Debug)]
struct CancelState {
    cancelled: AtomicBool,
    linked_ctx: Option<ExecutionContext>,
    lock: Mutex<()>,
    cv: Condvar,
}

impl ClusterCancelToken {
    /// Non-cancellable token (zero allocation).
    #[inline]
    pub const fn none() -> Self {
        Self { inner: None }
    }

    /// Create a fresh cancellable token that can be cloned and triggered from any thread.
    pub fn new() -> Self {
        Self {
            inner: Some(Arc::new(CancelState {
                cancelled: AtomicBool::new(false),
                linked_ctx: None,
                lock: Mutex::new(()),
                cv: Condvar::new(),
            })),
        }
    }

    /// Create a [`ClusterCancelToken`] linked to a scheduler [`ExecutionContext`] so both local
    /// cooperative cancellation and deadline expiration automatically propagate out-of-band to
    /// remote cluster workers (`< 50 ms`).
    pub fn from_execution_context(ctx: &ExecutionContext) -> Self {
        Self {
            inner: Some(Arc::new(CancelState {
                cancelled: AtomicBool::new(ctx.is_cancelled()),
                linked_ctx: Some(ctx.clone()),
                lock: Mutex::new(()),
                cv: Condvar::new(),
            })),
        }
    }

    /// Trigger cancellation immediately, waking any active remote cancel broadcaster.
    pub fn cancel(&self) {
        if let Some(ref state) = self.inner {
            let _guard = state.lock.lock().unwrap_or_else(|e| e.into_inner());
            state.cancelled.store(true, Ordering::Release);
            state.cv.notify_all();
        }
    }

    /// Return `true` if explicit cancellation has been triggered or any linked
    /// [`ExecutionContext`] has been cancelled or expired.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.inner.as_ref().is_some_and(|state| {
            if state.cancelled.load(Ordering::Acquire) {
                return true;
            }

            if state
                .linked_ctx
                .as_ref()
                .is_some_and(ExecutionContext::is_cancelled)
            {
                state.cancelled.store(true, Ordering::Release);
                return true;
            }

            false
        })
    }

    #[inline]
    pub(crate) fn is_cancellable(&self) -> bool {
        self.inner.is_some()
    }

    pub(crate) fn wake_watchers(&self) {
        if let Some(ref state) = self.inner {
            let _g = state.lock.lock().unwrap_or_else(|e| e.into_inner());
            state.cv.notify_all();
        }
    }

    pub(crate) fn wait_cancelled_or_stop(&self, stop: &AtomicBool) {
        let Some(ref state) = self.inner else {
            return;
        };

        let mut guard = state.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !self.is_cancelled() && !stop.load(Ordering::Acquire) {
            let wait_dur = state
                .linked_ctx
                .as_ref()
                .and_then(ExecutionContext::remaining_time)
                .map_or(Duration::from_millis(5), |rem| {
                    rem.min(Duration::from_millis(5))
                });

            if wait_dur.is_zero() {
                if self.is_cancelled() {
                    break;
                }
                continue;
            }

            let (next, _) = state
                .cv
                .wait_timeout(guard, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
        }
    }
}

impl Default for ClusterCancelToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Complete specification of a distributed job submitted via [`ClusterClient::submit_job`].
#[derive(Clone, Debug)]
pub struct ClusterJob {
    /// Deterministic base seed combined with each `chunk_id` via [`deterministic_chunk_seed`].
    pub job_seed: u64,
    /// Monotonic generation epoch carried across remote workers.
    pub generation: u64,
    /// Priority lane (`Interactive` > `Batch`).
    pub priority: JobPriority,
    /// Resource ceilings and automatic retry policy.
    pub limits: JobLimits,
    /// Shared content-addressed input blobs referenced by `chunks`.
    pub blobs: HashMap<BlobDigest, Arc<[u8]>>,
    /// Idempotent chunks to execute across the worker fleet.
    pub chunks: Vec<ChunkSpec>,
}

impl ClusterJob {
    /// Create a new batch job with `job_seed` and `chunks`.
    pub fn new(job_seed: u64, chunks: Vec<ChunkSpec>) -> Self {
        Self {
            job_seed,
            generation: 1,
            priority: JobPriority::Batch,
            limits: JobLimits::default(),
            blobs: HashMap::new(),
            chunks,
        }
    }

    /// Attach a shared read-only input blob, returning its SHA-256 [`BlobDigest`].
    pub fn add_blob(&mut self, data: impl Into<Vec<u8>>) -> BlobDigest {
        let bytes = data.into();
        let digest = BlobDigest::compute(&bytes);
        self.blobs.entry(digest).or_insert_with(|| Arc::from(bytes));
        digest
    }

    /// Attach an already-stored blob from a local [`BlobStore`].
    pub fn attach_store_blob(&mut self, store: &BlobStore, digest: BlobDigest) -> bool {
        if let Some(arc) = store.get(&digest) {
            self.blobs.insert(digest, arc);
            true
        } else {
            false
        }
    }

    /// Set the priority lane for this job.
    #[must_use]
    pub const fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = priority;
        self
    }

    /// Set the generation epoch for this job.
    #[must_use]
    pub const fn with_generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    /// Set the per-chunk limits and retry policy for this job.
    #[must_use]
    pub const fn with_limits(mut self, limits: JobLimits) -> Self {
        self.limits = limits;
        self
    }
}

/// Completed job results and retry/transfer telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterJobReport {
    /// Coordinator-assigned job identifier.
    pub job_id: u64,
    /// Completed chunk results sorted in canonical `chunks` submission order.
    pub results: Vec<ChunkResult>,
    /// Number of chunk retries triggered by worker disconnects or timeouts.
    pub retries: u32,
    /// Number of speculative backup attempts launched for straggling or paused peers.
    pub speculations: u32,
    /// Number of blob `PutBlob` uploads performed over the network for this job.
    pub blobs_uploaded: u64,
}

struct WorkerConn {
    addr: SocketAddr,
    capabilities: WorkerCapabilities,
    reader: Mutex<TcpStream>,
    writer: Arc<Mutex<TcpStream>>,
    synced_blobs: Mutex<HashSet<BlobDigest>>,
    alive: AtomicBool,
}

impl WorkerConn {
    fn connect(addr: SocketAddr) -> Result<Self, ClusterError> {
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));

        write_frame(&mut stream, &WireMessage::Hello)?;
        let capabilities = match read_frame(&mut stream)? {
            WireMessage::HelloAck(caps) => caps,
            other => {
                return Err(ClusterError::Protocol {
                    message: format!("expected HelloAck from {addr}, got {other:?}"),
                });
            }
        };

        let writer_stream = stream.try_clone()?;

        Ok(Self {
            addr,
            capabilities,
            reader: Mutex::new(stream),
            writer: Arc::new(Mutex::new(writer_stream)),
            synced_blobs: Mutex::new(HashSet::new()),
            alive: AtomicBool::new(true),
        })
    }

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
                        message: format!("expected MissingBlobs from {}, got {other:?}", self.addr),
                    });
                }
            }
        };

        let mut pending_uploads: Vec<(BlobDigest, &Arc<[u8]>)> = Vec::with_capacity(missing.len());
        for digest in missing {
            let data = blobs.get(&digest).ok_or_else(|| ClusterError::Protocol {
                message: format!("chunk references unknown local blob {digest}"),
            })?;
            pending_uploads.push((digest, data));
        }

        let mut in_flight: VecDeque<(BlobDigest, usize)> =
            VecDeque::with_capacity(CLIENT_PUT_BLOB_MAX_IN_FLIGHT_FRAMES);
        let mut in_flight_bytes = 0usize;
        let mut next_send = 0usize;
        let mut uploaded = 0u64;

        while next_send < pending_uploads.len() || !in_flight.is_empty() {
            {
                let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                let mut sent_any = false;

                while next_send < pending_uploads.len() {
                    let (digest, data) = pending_uploads[next_send];
                    let blob_len = data.len();

                    if !in_flight.is_empty()
                        && (in_flight.len() >= CLIENT_PUT_BLOB_MAX_IN_FLIGHT_FRAMES
                            || in_flight_bytes.saturating_add(blob_len)
                                > CLIENT_PUT_BLOB_MAX_IN_FLIGHT_BYTES)
                    {
                        break;
                    }

                    write_put_blob_frame(&mut *w, digest, data, false)?;
                    in_flight.push_back((digest, blob_len));
                    in_flight_bytes = in_flight_bytes.saturating_add(blob_len);
                    next_send += 1;
                    sent_any = true;
                }

                if sent_any {
                    w.flush()?;
                }
            }

            if let Some((expected_digest, expected_len)) = in_flight.front().copied() {
                let mut r = self.reader.lock().unwrap_or_else(|e| e.into_inner());
                match read_frame(&mut *r)? {
                    WireMessage::PutBlobAck {
                        digest: ack_digest, ..
                    } if ack_digest == expected_digest => {
                        in_flight.pop_front();
                        in_flight_bytes = in_flight_bytes.saturating_sub(expected_len);
                        uploaded += 1;
                    }
                    other => {
                        return Err(ClusterError::Protocol {
                            message: format!(
                                "expected PutBlobAck for {expected_digest} from {}, got {other:?}",
                                self.addr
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

/// Coordinator connected to one or more remote [`crate::ClusterWorker`] nodes.
pub struct ClusterClient {
    workers: Vec<Arc<WorkerConn>>,
}

impl ClusterClient {
    /// Connect to every worker socket in `addrs` and exchange [`WorkerCapabilities`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::NoAvailableWorkers`] if `addrs` is empty, or [`ClusterError::Io`] /
    /// [`ClusterError::Protocol`] if a worker handshake fails.
    pub fn connect(addrs: &[SocketAddr]) -> Result<Self, ClusterError> {
        if addrs.is_empty() {
            return Err(ClusterError::NoAvailableWorkers);
        }

        let mut workers = Vec::with_capacity(addrs.len());
        for &addr in addrs {
            workers.push(Arc::new(WorkerConn::connect(addr)?));
        }

        Ok(Self { workers })
    }

    /// Snapshot the negotiated [`WorkerCapabilities`] of all currently live workers.
    pub fn worker_capabilities(&self) -> Vec<WorkerCapabilities> {
        self.workers
            .iter()
            .filter(|w| w.alive.load(Ordering::Acquire))
            .map(|w| w.capabilities.clone())
            .collect()
    }

    /// Number of currently live worker connections.
    #[inline]
    pub fn live_worker_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.alive.load(Ordering::Acquire))
            .count()
    }

    /// Submit `job` across the connected worker fleet and return results in canonical chunk order.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Cancelled`] if `cancel` fires, [`ClusterError::NoAvailableWorkers`]
    /// if all workers disconnect, [`ClusterError::ChunkFailed`] if a worker returns an application
    /// error, or [`ClusterError::RetriesExhausted`] if a chunk exceeds `job.limits.max_retries`.
    pub fn submit_job(
        &self,
        job: &ClusterJob,
        cancel: &ClusterCancelToken,
    ) -> Result<ClusterJobReport, ClusterError> {
        self.submit_job_with_progress(job, cancel, |_| {})
    }

    /// Submit `job` with a streaming per-chunk progress callback `on_progress`.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::submit_job`].
    pub fn submit_job_with_progress<P>(
        &self,
        job: &ClusterJob,
        cancel: &ClusterCancelToken,
        on_progress: P,
    ) -> Result<ClusterJobReport, ClusterError>
    where
        P: Fn(ChunkProgress) + Sync,
    {
        let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);

        if cancel.is_cancelled() {
            return Err(ClusterError::Cancelled);
        }

        if job.chunks.is_empty() {
            return Ok(ClusterJobReport {
                job_id,
                results: Vec::new(),
                retries: 0,
                speculations: 0,
                blobs_uploaded: 0,
            });
        }

        let live_workers: Vec<Arc<WorkerConn>> = self
            .workers
            .iter()
            .filter(|w| w.alive.load(Ordering::Acquire))
            .cloned()
            .collect();

        if live_workers.is_empty() {
            return Err(ClusterError::NoAvailableWorkers);
        }

        struct PendingItem {
            slot_idx: usize,
            attempts: u32,
        }

        struct SharedJobState {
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
            Mutex::new(SharedJobState {
                queue,
                results: vec![None; total_chunks],
                completed: 0,
                in_flight: 0,
                active_workers: live_workers.len(),
                retries: 0,
                blobs_uploaded: 0,
                error: None,
                aborted: false,
            }),
            Condvar::new(),
        ));

        let stop_cancel_watcher = Arc::new(AtomicBool::new(false));
        let cancel_clone = cancel.clone();
        let watcher_workers = live_workers.clone();
        let watcher_shared = Arc::clone(&shared);
        let watcher_stop = Arc::clone(&stop_cancel_watcher);

        let watcher = cancel.inner.is_some().then(|| {
            thread::Builder::new()
                .name("cauldrun-cluster-cancel".into())
                .spawn(move || {
                    cancel_clone.wait_cancelled_or_stop(&watcher_stop);
                    if cancel_clone.is_cancelled() {
                        {
                            let mut st = watcher_shared.0.lock().unwrap_or_else(|e| e.into_inner());
                            st.aborted = true;
                            if st.error.is_none() {
                                st.error = Some(ClusterError::Cancelled);
                            }
                            watcher_shared.1.notify_all();
                        }

                        for worker in &watcher_workers {
                            worker.send_cancel(job_id);
                        }
                    }
                })
                .ok()
        });

        let progress_ref = &on_progress;

        thread::scope(|scope| {
            for worker in &live_workers {
                let worker = Arc::clone(worker);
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

                        let exec_res = (|| -> Result<(Vec<u8>, u64, u64), ClusterError> {
                            let uploaded =
                                worker.ensure_blobs_synced(&spec.blob_digests, &job.blobs)?;

                            if cancel.is_cancelled() {
                                return Err(ClusterError::Cancelled);
                            }

                            {
                                let mut w = worker.writer.lock().unwrap_or_else(|e| e.into_inner());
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
                                        checkpoint_digest: None,
                                        payload: spec.payload.clone(),
                                    },
                                )?;
                            }

                            let deadline = Instant::now() + job.limits.chunk_timeout;
                            let mut r = worker.reader.lock().unwrap_or_else(|e| e.into_inner());
                            let _ = r.set_read_timeout(Some(Duration::from_millis(25)));
                            let mut next_completion_seq = 0u64;

                            loop {
                                if cancel.is_cancelled() {
                                    worker.send_cancel(job_id);
                                    return Err(ClusterError::Cancelled);
                                }

                                if Instant::now() >= deadline {
                                    worker.send_cancel(job_id);
                                    return Err(ClusterError::Timeout {
                                        chunk_id: spec.chunk_id,
                                    });
                                }

                                match read_frame(&mut *r) {
                                    Ok(WireMessage::ChunkProgress {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        fraction_bits,
                                        sequence,
                                        is_final,
                                        payload,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        next_completion_seq =
                                            next_completion_seq.max(sequence.saturating_add(1));
                                        let completed_now = {
                                            let st =
                                                shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                            st.completed
                                        };
                                        progress_ref(ChunkProgress::stream_frame(
                                            job_id,
                                            spec.chunk_id,
                                            completed_now,
                                            total_chunks,
                                            f32::from_bits(fraction_bits),
                                            sequence,
                                            payload,
                                            is_final,
                                        ));
                                    }
                                    Ok(WireMessage::ChunkCompleted {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        payload,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        return Ok((payload, uploaded, next_completion_seq));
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
                            Ok((payload, uploaded, completion_seq)) => {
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

                                progress_ref(ChunkProgress::completed(
                                    job_id,
                                    spec.chunk_id,
                                    completed_now,
                                    total_chunks,
                                    completion_seq,
                                ));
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
                            Err(_transport_or_timeout) => {
                                // Mark this worker dead and re-enqueue the chunk for retry on
                                // surviving workers.
                                worker.alive.store(false, Ordering::Release);

                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.active_workers = st.active_workers.saturating_sub(1);

                                if cancel.is_cancelled() {
                                    st.aborted = true;
                                    if st.error.is_none() {
                                        st.error = Some(ClusterError::Cancelled);
                                    }
                                    shared.1.notify_all();
                                    return;
                                }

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

        stop_cancel_watcher.store(true, Ordering::Release);
        if let Some(ref state) = cancel.inner {
            let _g = state.lock.lock().unwrap_or_else(|e| e.into_inner());
            state.cv.notify_all();
        }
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
            speculations: 0,
            blobs_uploaded: st.blobs_uploaded,
        })
    }

    /// Deterministically reduce completed [`ChunkResult`] payloads using a canonical fixed-arity
    /// [`DeterministicFold`] tree, guaranteeing bit-identical floating-point results regardless
    /// of worker count, execution order, or drop/retry topology.
    pub fn reduce_deterministic<T, Map, Combine>(
        results: &[ChunkResult],
        fold: DeterministicFold,
        identity: impl Fn() -> T,
        map_chunk: Map,
        combine: Combine,
    ) -> T
    where
        Map: Fn(&ChunkResult) -> T,
        Combine: Fn(T, T) -> T,
    {
        if results.is_empty() {
            return identity();
        }

        let leaf_size = fold.leaf_size();
        let mut leaves = Vec::with_capacity(fold.leaf_count(results.len()));

        for chunk_slice in results.chunks(leaf_size) {
            let mut acc = identity();
            for chunk in chunk_slice {
                acc = combine(acc, map_chunk(chunk));
            }
            leaves.push(acc);
        }

        fold.reduce_leaves(leaves, identity, combine)
    }
}
