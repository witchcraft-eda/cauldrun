//! TLS 1.3 mutual-TLS pull-based peer worker pool ([`PullCoordinator`] + [`PullWorker`]) for
//! owned hardware (zero open worker firewall ports, zero SSH), enforcing X.509-embedded attested
//! [`AttestedClaims`] trust-zone policies, live [`CertRevocationList`] checks, hot certificate
//! rotation, polite workstation throttling (`MemoryBudget` + desktop GPU yield + `PauseBarrier`
//! drain), `< 50 ms` remote cancellation, and automatic worker-drop retry.
#![forbid(unsafe_code)]

use crate::pairing::{PairingServer, PairingSession};
use crate::policy::{ArtifactPolicy, AttestedClaims, DefaultPolicyEngine, PolicyEngine, TrustRoot};
use crate::protocol::{FrameReader, WireMessage, deterministic_chunk_seed, write_frame};
use crate::tls::{
    CertRevocationList, NodeTlsIdentity, build_coordinator_server_config,
    build_worker_client_config, extract_claims_from_cert_der,
};
use crate::{
    BlobDigest, BlobStore, ChunkProgress, ChunkResult, ClusterCancelToken, ClusterError,
    ClusterJob, ClusterJobReport, RemoteChunkContext, WorkerCapabilities,
};
use cauldrun_core::{JobPriority, MemoryBudget};
use rustls::{ClientConnection, ServerConfig, ServerConnection, StreamOwned};
use rustls_pki_types::ServerName;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

static NEXT_PULL_JOB_ID: AtomicU64 = AtomicU64::new(10_000);
const DEFAULT_COORD_CERT_TTL: Duration = Duration::from_secs(30 * 24 * 3600);
const TLS_POLL_TIMEOUT: Duration = Duration::from_millis(5);

/// Cost-tier routing strategy controlling how [`PullCoordinator`] chooses between free owned
/// LAN hardware (`cost_tier = 0`) and paid burst/cloud workers (`cost_tier > 0`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CostTierPolicy {
    /// Route to all policy-authorized workers, ordering lowest `cost_tier` (and highest VRAM /
    /// core count) first so owned hardware claims chunks first.
    #[default]
    PreferLowestCost,
    /// Strictly pin execution to live workers in the lowest currently available `cost_tier`
    /// (e.g., `100%` on free owned LAN machines when alive, spilling to higher tiers only if all
    /// cheaper workers are unavailable).
    LowestCostOnly,
}

/// Heterogeneous hardware & cost-tier routing preferences passed to
/// [`PullCoordinator::submit_job_with_routing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClusterRoutingOptions {
    /// Cost-tier prioritization policy (`PreferLowestCost` vs. `LowestCostOnly`).
    pub cost_tier_policy: CostTierPolicy,
    /// Optional hard ceiling on worker [`WorkerCapabilities::cost_tier`] (`Some(0)` strictly
    /// forbids burst/cloud spend).
    pub max_cost_tier: Option<u8>,
    /// Require workers advertising Metal or HIP GPU acceleration (`has_metal || has_hip`).
    pub require_gpu: bool,
    /// Minimum advertised GPU VRAM working-set bytes (`0` = unconstrained).
    pub min_vram_bytes: u64,
}

/// Polite workstation resource-governance configuration for a [`PullWorker`].
///
/// Wires directly into [`MemoryBudget`], OS desktop GPU-yield probes (`HardwareArbiter`),
/// and cooperative pause/drain probes (`PauseBarrier` / `SIGTERM`) so background peer workers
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

struct TlsPeerIo {
    stream: StreamOwned<ServerConnection, TcpStream>,
    reader: FrameReader,
}

impl TlsPeerIo {
    fn write_msg(&mut self, msg: &WireMessage) -> Result<(), ClusterError> {
        write_frame(&mut self.stream, msg)
    }

    fn poll_msg(&mut self) -> Result<Option<WireMessage>, ClusterError> {
        self.reader.poll_read_frame(&mut self.stream)
    }

    fn read_msg_blocking(&mut self, timeout: Duration) -> Result<WireMessage, ClusterError> {
        let deadline = Instant::now() + timeout;

        loop {
            if let Some(msg) = self.poll_msg()? {
                return Ok(msg);
            }

            if Instant::now() >= deadline {
                return Err(ClusterError::Io(std::io::Error::new(
                    ErrorKind::TimedOut,
                    "timed out waiting for pull worker frame",
                )));
            }
        }
    }
}

struct RegisteredPullPeer {
    cert_serial: Vec<u8>,
    claims: AttestedClaims,
    capabilities: WorkerCapabilities,
    io: Mutex<TlsPeerIo>,
    pending_cancels: Mutex<Vec<u64>>,
    synced_blobs: Mutex<HashSet<BlobDigest>>,
    alive: AtomicBool,
}

impl RegisteredPullPeer {
    fn request_cancel(&self, job_id: u64) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }

        if let Ok(mut pending) = self.pending_cancels.lock()
            && !pending.contains(&job_id)
        {
            pending.push(job_id);
        }

        // Fast-path immediate send if I/O is currently idle; otherwise the active chunk loop
        // drains `pending_cancels` within <= 5 ms.
        if let Ok(mut io) = self.io.try_lock() {
            self.flush_pending_cancels_locked(&mut io);
        }
    }

    fn flush_pending_cancels_locked(&self, io: &mut TlsPeerIo) {
        let jobs = {
            let mut pending = self
                .pending_cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *pending)
        };

        for job_id in jobs {
            let _ = io.write_msg(&WireMessage::CancelJob { job_id });
        }
    }

    fn ensure_blobs_synced_locked(
        &self,
        io: &mut TlsPeerIo,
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

        io.write_msg(&WireMessage::CheckBlobs {
            digests: to_check.clone(),
        })?;

        let missing = match io.read_msg_blocking(Duration::from_secs(10))? {
            WireMessage::MissingBlobs { digests } => digests,
            other => {
                return Err(ClusterError::Protocol {
                    message: format!(
                        "expected MissingBlobs from pull worker `{}`, got {other:?}",
                        self.claims.node_id
                    ),
                });
            }
        };

        let mut uploaded = 0u64;

        for digest in missing {
            let data = blobs.get(&digest).ok_or_else(|| ClusterError::Protocol {
                message: format!("chunk references unknown local blob {digest}"),
            })?;

            io.write_msg(&WireMessage::PutBlob {
                digest,
                data: data.to_vec(),
            })?;

            match io.read_msg_blocking(Duration::from_secs(30))? {
                WireMessage::PutBlobAck {
                    digest: ack_digest, ..
                } if ack_digest == digest => {
                    uploaded += 1;
                }
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!(
                            "expected PutBlobAck from pull worker `{}`, got {other:?}",
                            self.claims.node_id
                        ),
                    });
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

/// TLS 1.3 mutual-TLS coordinator listening on a single port for outbound connections from
/// attested [`PullWorker`] nodes (workers require zero open inbound firewall ports and zero SSH).
pub struct PullCoordinator {
    local_addr: SocketAddr,
    trust_root: TrustRoot,
    revocations: Arc<CertRevocationList>,
    tls_config: Arc<RwLock<Arc<ServerConfig>>>,
    policy_engine: Arc<dyn PolicyEngine>,
    peers: Arc<Mutex<Vec<Arc<RegisteredPullPeer>>>>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl PullCoordinator {
    /// Bind a TLS 1.3 mTLS [`PullCoordinator`] on `addr` using `trust_root` and
    /// [`DefaultPolicyEngine`].
    ///
    /// Automatically issues an Ed25519 X.509 server certificate covering `localhost`,
    /// `127.0.0.1`, `::1`, and `addr.ip()`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] or [`ClusterError::Tls`] if binding or TLS setup fails.
    pub fn bind(addr: SocketAddr, trust_root: TrustRoot) -> Result<Self, ClusterError> {
        Self::bind_with_options(addr, trust_root, &[], Arc::new(DefaultPolicyEngine))
    }

    /// Bind a TLS 1.3 mTLS [`PullCoordinator`] with a custom [`PolicyEngine`] implementation.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] or [`ClusterError::Tls`] if binding or TLS setup fails.
    pub fn bind_with_policy_engine(
        addr: SocketAddr,
        trust_root: TrustRoot,
        policy_engine: Arc<dyn PolicyEngine>,
    ) -> Result<Self, ClusterError> {
        Self::bind_with_options(addr, trust_root, &[], policy_engine)
    }

    /// Bind a TLS 1.3 mTLS [`PullCoordinator`] with additional DNS/IP Subject Alternative Names
    /// (for LAN, Tailscale, or WireGuard endpoints) and a custom [`PolicyEngine`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] or [`ClusterError::Tls`] if binding or TLS setup fails.
    pub fn bind_with_options(
        addr: SocketAddr,
        trust_root: TrustRoot,
        extra_san_hosts: &[&str],
        policy_engine: Arc<dyn PolicyEngine>,
    ) -> Result<Self, ClusterError> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let bound_ip_str = local_addr.ip().to_string();
        let mut san_list: Vec<&str> = vec!["localhost", "127.0.0.1", "::1"];
        if !local_addr.ip().is_unspecified() {
            san_list.push(&bound_ip_str);
        }
        san_list.extend_from_slice(extra_san_hosts);

        let revocations = Arc::new(CertRevocationList::new());
        let server_identity =
            trust_root.issue_coordinator_cert(&san_list, DEFAULT_COORD_CERT_TTL)?;
        let server_cfg = build_coordinator_server_config(
            trust_root.ca_cert_der(),
            &server_identity,
            Arc::clone(&revocations),
        )?;

        let tls_config = Arc::new(RwLock::new(server_cfg));
        let peers: Arc<Mutex<Vec<Arc<RegisteredPullPeer>>>> = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let accept_peers = Arc::clone(&peers);
        let accept_shutdown = Arc::clone(&shutdown);
        let accept_tls = Arc::clone(&tls_config);

        let accept_thread = thread::Builder::new()
            .name("cauldrun-pull-coord-accept".into())
            .spawn(move || {
                while !accept_shutdown.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let cfg = {
                                let guard = accept_tls.read().unwrap_or_else(|e| e.into_inner());
                                Arc::clone(&*guard)
                            };
                            if let Ok(peer) = accept_mtls_worker(stream, cfg) {
                                let mut list =
                                    accept_peers.lock().unwrap_or_else(|e| e.into_inner());
                                list.push(peer);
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
            revocations,
            tls_config,
            policy_engine,
            peers,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    /// Coordinator socket address for workers to dial outbound over TLS 1.3 mTLS.
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Coordinator [`TrustRoot`] fingerprint for mDNS / pairing URI advertisements.
    #[inline]
    pub fn trust_root_fingerprint(&self) -> String {
        self.trust_root.fingerprint()
    }

    /// Borrow the live [`CertRevocationList`] enforced during every TLS 1.3 mTLS handshake.
    #[inline]
    pub fn revocation_list(&self) -> &Arc<CertRevocationList> {
        &self.revocations
    }

    /// Immediately revoke `node_id` in the live CRL and disconnect any currently connected peer
    /// holding that identity.
    pub fn revoke_node(&self, node_id: &str) {
        self.revocations.revoke_node(node_id);

        let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        for peer in guard.iter() {
            if peer.claims.node_id == node_id {
                peer.alive.store(false, Ordering::Release);
            }
        }
    }

    /// Immediately revoke a specific X.509 certificate `serial` in the live CRL (supporting
    /// zero-downtime rotation where the node reconnects with a freshly rotated certificate).
    pub fn revoke_cert_serial(&self, serial: &[u8]) {
        self.revocations.revoke_serial(serial);

        let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        for peer in guard.iter() {
            if peer.cert_serial.as_slice() == serial {
                peer.alive.store(false, Ordering::Release);
            }
        }
    }

    /// Hot-rotate this coordinator's Ed25519 TLS 1.3 server certificate without restarting the
    /// listener. All new mTLS handshakes immediately serve the rotated certificate.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] or [`ClusterError::Tls`] if certificate issuance fails.
    pub fn rotate_coordinator_cert(
        &self,
        extra_san_hosts: &[&str],
        validity: Duration,
    ) -> Result<NodeTlsIdentity, ClusterError> {
        let bound_ip_str = self.local_addr.ip().to_string();
        let mut san_list: Vec<&str> = vec!["localhost", "127.0.0.1", "::1"];
        if !self.local_addr.ip().is_unspecified() {
            san_list.push(&bound_ip_str);
        }
        san_list.extend_from_slice(extra_san_hosts);

        let new_identity = self
            .trust_root
            .issue_coordinator_cert(&san_list, validity)?;
        let new_cfg = build_coordinator_server_config(
            self.trust_root.ca_cert_der(),
            &new_identity,
            Arc::clone(&self.revocations),
        )?;

        let mut guard = self.tls_config.write().unwrap_or_else(|e| e.into_inner());
        *guard = new_cfg;

        Ok(new_identity)
    }

    /// Open a temporary single-use SPAKE2 6-digit PIN [`PairingServer`] bound on `pair_addr`
    /// that mints Ed25519 mTLS credentials trusted by this coordinator.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] or [`ClusterError::Io`] on setup failure.
    pub fn open_pairing_server(
        &self,
        pair_addr: SocketAddr,
        session: Arc<PairingSession>,
    ) -> Result<PairingServer, ClusterError> {
        PairingServer::bind(pair_addr, self.trust_root.clone(), session)
    }

    /// Number of currently live, TLS 1.3 mTLS attested pull workers connected.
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
            .map(|p| (p.claims.node_id.clone(), p.capabilities.clone()))
            .collect()
    }

    /// Submit `job` subject to the strict intersection of `input_policies` (`PDK ∩ netlist ∩ project`),
    /// routing work strictly to attested TLS 1.3 mTLS pull workers matching the intersected policy.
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
        self.submit_job_with_routing(
            job,
            input_policies,
            &ClusterRoutingOptions::default(),
            cancel,
            on_progress,
        )
    }

    /// Submit `job` with strict trust-zone policy enforcement, heterogeneous cost-tier & GPU
    /// capability routing ([`ClusterRoutingOptions`]), and streaming chunk progress.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`], [`ClusterError::NoEligibleWorkers`],
    /// [`ClusterError::Cancelled`], or [`ClusterError::RetriesExhausted`].
    pub fn submit_job_with_routing<P>(
        &self,
        job: &ClusterJob,
        input_policies: &[ArtifactPolicy],
        routing: &ClusterRoutingOptions,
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

        let mut eligible: Vec<Arc<RegisteredPullPeer>> = {
            let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .filter(|p| {
                    if !p.alive.load(Ordering::Acquire) {
                        return false;
                    }
                    if !self.policy_engine.authorize_worker(&effective, &p.claims) {
                        return false;
                    }
                    if let Some(max_tier) = routing.max_cost_tier
                        && p.capabilities.cost_tier > max_tier
                    {
                        return false;
                    }
                    if routing.require_gpu && !(p.capabilities.has_metal || p.capabilities.has_hip)
                    {
                        return false;
                    }
                    if p.capabilities.vram_bytes < routing.min_vram_bytes {
                        return false;
                    }
                    true
                })
                .cloned()
                .collect()
        };

        if eligible.is_empty() {
            return Err(ClusterError::NoEligibleWorkers {
                message: format!(
                    "no connected attested worker matches policy {:?} and routing {:?}",
                    effective.compute_selector.required, routing
                ),
            });
        }

        // Order lowest cost_tier first, then highest GPU VRAM and CPU core capacity.
        eligible.sort_by(|a, b| {
            a.capabilities
                .cost_tier
                .cmp(&b.capabilities.cost_tier)
                .then_with(|| b.capabilities.vram_bytes.cmp(&a.capabilities.vram_bytes))
                .then_with(|| b.capabilities.cpu_cores.cmp(&a.capabilities.cpu_cores))
        });

        if routing.cost_tier_policy == CostTierPolicy::LowestCostOnly {
            let min_tier = eligible[0].capabilities.cost_tier;
            eligible.retain(|p| p.capabilities.cost_tier == min_tier);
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
                            peer.request_cancel(job_id);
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
                            let mut io = peer.io.lock().unwrap_or_else(|e| e.into_inner());
                            let uploaded = peer.ensure_blobs_synced_locked(
                                &mut io,
                                &spec.blob_digests,
                                &job.blobs,
                            )?;

                            if cancel.is_cancelled() {
                                return Err(ClusterError::Cancelled);
                            }

                            io.write_msg(&WireMessage::RunChunk {
                                job_id,
                                generation: job.generation,
                                priority: job.priority,
                                chunk_id: spec.chunk_id,
                                seed,
                                max_memory_bytes: job.limits.max_memory_bytes,
                                timeout_ms,
                                blob_digests: spec.blob_digests.clone(),
                                payload: spec.payload.clone(),
                            })?;

                            let deadline = Instant::now() + job.limits.chunk_timeout;

                            loop {
                                peer.flush_pending_cancels_locked(&mut io);

                                if cancel.is_cancelled() {
                                    let _ = io.write_msg(&WireMessage::CancelJob { job_id });
                                    return Err(ClusterError::Cancelled);
                                }

                                if Instant::now() >= deadline {
                                    let _ = io.write_msg(&WireMessage::CancelJob { job_id });
                                    return Err(ClusterError::Timeout {
                                        chunk_id: spec.chunk_id,
                                    });
                                }

                                match io.poll_msg()? {
                                    Some(WireMessage::ChunkCompleted {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        payload,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        return Ok((payload, uploaded));
                                    }
                                    Some(WireMessage::ChunkFailed {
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
                                    Some(_) | None => continue,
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
            if let Ok(mut io) = peer.io.lock() {
                let _ = io.write_msg(&WireMessage::Shutdown);
            }
        }
    }
}

impl Drop for PullCoordinator {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn accept_mtls_worker(
    mut stream: TcpStream,
    server_cfg: Arc<ServerConfig>,
) -> Result<Arc<RegisteredPullPeer>, ClusterError> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut conn = ServerConnection::new(server_cfg).map_err(|err| ClusterError::Tls {
        message: format!("failed to initialize TLS server connection: {err}"),
    })?;

    while conn.is_handshaking() {
        conn.complete_io(&mut stream)
            .map_err(|err| ClusterError::Tls {
                message: format!("TLS 1.3 mTLS client handshake rejected: {err}"),
            })?;
    }

    let leaf_cert = conn
        .peer_certificates()
        .and_then(|certs| certs.first())
        .ok_or_else(|| ClusterError::InvalidAttestation {
            message: "peer presented no client certificate during TLS 1.3 mTLS handshake".into(),
        })?;

    let (cert_serial, claims) = extract_claims_from_cert_der(leaf_cert.as_ref())?;

    let _ = stream.set_read_timeout(Some(TLS_POLL_TIMEOUT));
    let _ = stream.set_write_timeout(None);

    let mut io = TlsPeerIo {
        stream: StreamOwned::new(conn, stream),
        reader: FrameReader::new(),
    };

    match io.read_msg_blocking(Duration::from_secs(5))? {
        WireMessage::RegisterPullWorker { capabilities } => {
            io.write_msg(&WireMessage::RegisterAck {
                accepted: true,
                message: String::new(),
            })?;

            Ok(Arc::new(RegisteredPullPeer {
                cert_serial,
                claims,
                capabilities,
                io: Mutex::new(io),
                pending_cancels: Mutex::new(Vec::new()),
                synced_blobs: Mutex::new(HashSet::new()),
                alive: AtomicBool::new(true),
            }))
        }
        other => Err(ClusterError::Protocol {
            message: format!("expected RegisterPullWorker after mTLS handshake, got {other:?}"),
        }),
    }
}

type PullHandlerFn =
    dyn Fn(&RemoteChunkContext<'_>, &[u8]) -> Result<Vec<u8>, String> + Send + Sync + 'static;

/// Outbound TLS 1.3 mTLS pull-based peer worker dialing a [`PullCoordinator`] (requiring zero
/// open inbound ports on the worker machine) with X.509-attested identity and polite workstation
/// mode.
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
    payload: Vec<u8>,
    cancel_flag: Arc<AtomicBool>,
}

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
    let cancelled_jobs: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));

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

                if reply_tx.send(reply).is_err() {
                    break;
                }
            }
        });

    // Single-owner TLS 1.3 I/O loop: drains outbound exec replies and polls incoming frames
    // with 5 ms timeout, ensuring zero TLS record races and < 10 ms out-of-band cancellation.
    while !shutdown.load(Ordering::Acquire) {
        let mut write_failed = false;
        while let Ok(outbound) = reply_rx.try_recv() {
            if write_frame(&mut tls_stream, &outbound).is_err() {
                write_failed = true;
                break;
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

    drop(chunk_tx);
    if let Ok(handle) = exec_thread {
        let _ = handle.join();
    }
}
