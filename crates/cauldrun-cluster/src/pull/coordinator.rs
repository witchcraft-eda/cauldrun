#[cfg(doc)]
use super::PullWorker;
use super::peer::{RegisteredPullPeer, accept_mtls_worker};
use crate::pairing::{PairingServer, PairingSession};
use crate::policy::{
    DefaultPolicyEngine, FleetPacingMode, OsPowerThermalProbe, PolicyEngine,
    PowerThermalHysteresis, PowerThermalHysteresisConfig, PowerThermalProbe, PowerThermalSnapshot,
    TrustRoot,
};
use crate::protocol::WireMessage;
use crate::tls::{CertRevocationList, NodeTlsIdentity, build_coordinator_server_config};
use crate::{ClusterError, WorkerCapabilities};
use rustls::ServerConfig;
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const DEFAULT_COORD_CERT_TTL: Duration = Duration::from_secs(30 * 24 * 3600);

/// TLS 1.3 mutual-TLS coordinator listening on a single port for outbound connections from
/// attested [`PullWorker`] nodes (workers require zero open inbound firewall ports and zero SSH).
pub struct PullCoordinator {
    local_addr: SocketAddr,
    trust_root: TrustRoot,
    revocations: Arc<CertRevocationList>,
    tls_config: Arc<RwLock<Arc<ServerConfig>>>,
    pub(super) policy_engine: Arc<dyn PolicyEngine>,
    pub(super) peers: Arc<Mutex<Vec<Arc<RegisteredPullPeer>>>>,
    power_probe: RwLock<Arc<dyn PowerThermalProbe>>,
    pacing_hysteresis: Mutex<PowerThermalHysteresis>,
    local_node_id: RwLock<Option<String>>,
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
            power_probe: RwLock::new(Arc::new(OsPowerThermalProbe::new())),
            pacing_hysteresis: Mutex::new(PowerThermalHysteresis::default()),
            local_node_id: RwLock::new(None),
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

    /// Install a custom [`PowerThermalProbe`] (for example [`crate::SimulatedPowerThermalProbe`]
    /// in CI tests or a custom platform telemetry source) queried by
    /// [`crate::CostTierPolicy::PowerThermalAware`].
    pub fn set_power_thermal_probe(&self, probe: Arc<dyn PowerThermalProbe>) {
        let mut guard = self.power_probe.write().unwrap_or_else(|e| e.into_inner());
        *guard = probe;
    }

    /// Configure the [`PowerThermalHysteresisConfig`] smoothing battery and thermal transitions
    /// for [`crate::CostTierPolicy::PowerThermalAware`].
    pub fn set_power_thermal_hysteresis(&self, config: PowerThermalHysteresisConfig) {
        let mut guard = self
            .pacing_hysteresis
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = PowerThermalHysteresis::new(config);
    }

    /// Identify the local co-located worker's attested `node_id` so live local power/thermal
    /// telemetry from this coordinator's [`PowerThermalProbe`] dynamically updates that peer's
    /// shedding eligibility without requiring worker reconnects.
    pub fn set_local_node_id(&self, node_id: Option<String>) {
        let mut guard = self
            .local_node_id
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = node_id;
    }

    /// Return the configured local co-located worker `node_id`, if any.
    pub fn local_node_id(&self) -> Option<String> {
        self.local_node_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Sample the active [`PowerThermalProbe`], advance the hysteresis state machine, and return
    /// `(snapshot, pacing_mode)`.
    pub fn sample_power_thermal(&self) -> (PowerThermalSnapshot, FleetPacingMode) {
        let probe = {
            let guard = self.power_probe.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&*guard)
        };
        let snapshot = probe.sample();

        let mode = {
            let mut hyst = self
                .pacing_hysteresis
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            hyst.evaluate(snapshot)
        };

        (snapshot, mode)
    }

    /// Return the current hysteresis [`FleetPacingMode`] without advancing the probe.
    pub fn current_pacing_mode(&self) -> FleetPacingMode {
        self.pacing_hysteresis
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mode()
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
