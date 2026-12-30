//! Deterministic 64-bit-seeded cluster fault-injection and replay harness ([`SimCluster`],
//! [`SimClock`], [`SimRng`], [`SimFaultProfile`], [`SimFaultEvent`], [`SimDagRunReport`], and
//! [`SimWorkerSpec`]).
//!
//! Strictly `#![forbid(unsafe_code)]` with zero external dependencies, executing real [`DagSpec`]
//! graphs, [`TaskReceiptCache`], [`LocalCas`], [`TrustRoot`] Ed25519 attestation,
//! [`CertRevocationList`], [`PauseBarrier`], [`PowerThermalHysteresis`], and [`BlobDigest`] frame
//! verification over a virtualized transport and virtual clock so any single `u64` seed replays
//! bit-identically with `0` lost outputs and `0` duplicated outputs across recovery.
#![forbid(unsafe_code)]

use crate::cas::{BlobStoreBackend, LocalCas};
use crate::dag::{
    DagExecutionReport, DagNode, DagNodeOutput, DagNodeReceipt, DagSpec, TaskReceiptCache,
    canonical_policy_digest, compute_dag_action_key,
};
use crate::dag_adaptive::{
    AdaptiveDagAction, AdaptiveDagReport, AdaptiveDagState, AdaptiveWaveSnapshot,
};
use crate::policy::{
    ArtifactPolicy, AttestedClaims, AttestedIdentity, DefaultPolicyEngine, PolicyEngine,
    PowerThermalHysteresis, PowerThermalHysteresisConfig, PowerThermalSnapshot, ThermalPressure,
    TrustRoot,
};
use crate::pull::{ClusterRoutingOptions, CostTierPolicy, StragglerPolicy};
use crate::tls::CertRevocationList;
use crate::{BlobDigest, ClusterCancelToken, ClusterError, WorkerCapabilities};
use cauldrun_core::JobPriority;
use cauldrun_core::hash::Sha256;
use cauldrun_scheduler::PauseBarrier;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// Fixed virtual Unix epoch baseline (`2025-10-10T00:00:00Z`) guaranteeing zero host-clock
/// dependence during deterministic simulation replays.
pub const DEFAULT_SIM_BASE_EPOCH_S: u64 = 1_760_054_400;

const SIM_FRAME_MAGIC: &[u8; 4] = b"CSIM";
const SIM_FRAME_VERSION: u8 = 1;

/// Deterministic 64-bit pseudo-random number generator (SplitMix64) seeded from a single `u64`.
///
/// Produces bit-identical sequences across platforms, architectures, and runs with zero ambient
/// entropy or floating-point rounding dependence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimRng {
    seed: u64,
    state: u64,
}

impl SimRng {
    /// Construct a new [`SimRng`] initialized from `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { seed, state: seed }
    }

    /// Return the original 64-bit seed used to initialize this PRNG.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Advance the SplitMix64 state and return the next pseudo-random `u64`.
    #[inline]
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Return the next pseudo-random `u32`.
    #[inline]
    pub const fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Return a deterministic value uniformly reduced into `0..upper_exclusive` (`0` if `<= 1`).
    #[inline]
    pub const fn gen_range_u64(&mut self, upper_exclusive: u64) -> u64 {
        if upper_exclusive <= 1 {
            return 0;
        }
        self.next_u64() % upper_exclusive
    }

    /// Return a deterministic `usize` in `0..upper_exclusive` (`0` if `<= 1`).
    #[inline]
    pub const fn gen_range_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        (self.next_u64() % (upper_exclusive as u64)) as usize
    }

    /// Return a deterministic signed offset in `[-max_abs, +max_abs]`.
    #[inline]
    pub fn gen_signed_range(&mut self, max_abs: u64) -> i64 {
        if max_abs == 0 {
            return 0;
        }

        let magnitude = (self.gen_range_u64(max_abs) + 1).min(i64::MAX as u64) as i64;
        if (self.next_u64() & 1) == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    /// Evaluate a Bernoulli trial expressed in integer basis points (`0..=10_000`, where
    /// `10_000` is `100%`).
    #[inline]
    pub const fn hit_bps(&mut self, probability_bps: u16) -> bool {
        if probability_bps == 0 {
            return false;
        }
        if probability_bps >= 10_000 {
            return true;
        }
        (self.next_u64() % 10_000) < (probability_bps as u64)
    }

    /// Fill `dst` with deterministic pseudo-random bytes.
    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let (chunks, rem) = dst.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }

        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }

    /// Derive an independent deterministic sub-stream tagged by `domain_tag`.
    #[inline]
    pub const fn fork(&mut self, domain_tag: u64) -> Self {
        let mixed = self.next_u64() ^ domain_tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self::new(mixed)
    }
}

/// Deterministic virtual monotonic and wall-clock time source supporting per-worker signed
/// coordinator↔worker clock skew.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimClock {
    base_epoch_s: u64,
    now_ms: u64,
    worker_skew_ms: BTreeMap<String, i64>,
}

impl SimClock {
    /// Construct a new [`SimClock`] starting at `now_ms = 0` anchored at `base_epoch_s`.
    pub fn new(base_epoch_s: u64) -> Self {
        Self {
            base_epoch_s,
            now_ms: 0,
            worker_skew_ms: BTreeMap::new(),
        }
    }

    /// Return the coordinator's current virtual monotonic timestamp in milliseconds.
    #[inline]
    pub const fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// Return the coordinator's current virtual Unix timestamp in whole seconds.
    #[inline]
    pub const fn now_unix_s(&self) -> u64 {
        self.base_epoch_s.saturating_add(self.now_ms / 1000)
    }

    /// Advance the virtual monotonic clock by `delta_ms` milliseconds, returning the updated time.
    #[inline]
    pub const fn advance_ms(&mut self, delta_ms: u64) -> u64 {
        self.now_ms = self.now_ms.saturating_add(delta_ms);
        self.now_ms
    }

    /// Advance the virtual monotonic clock to at least `target_ms`.
    #[inline]
    pub const fn advance_to_ms(&mut self, target_ms: u64) -> u64 {
        if target_ms > self.now_ms {
            self.now_ms = target_ms;
        }
        self.now_ms
    }

    /// Configure signed clock skew (`worker_time - coordinator_time`, in milliseconds) for
    /// `worker_id`.
    pub fn set_worker_skew_ms(&mut self, worker_id: impl Into<String>, skew_ms: i64) {
        self.worker_skew_ms.insert(worker_id.into(), skew_ms);
    }

    /// Return the signed clock skew in milliseconds for `worker_id` (`0` if synchronized).
    #[inline]
    pub fn worker_skew_ms(&self, worker_id: &str) -> i64 {
        self.worker_skew_ms.get(worker_id).copied().unwrap_or(0)
    }

    /// Compute the virtual monotonic timestamp observed locally by `worker_id`.
    #[inline]
    pub fn worker_now_ms(&self, worker_id: &str) -> u64 {
        apply_signed_offset_u64(self.now_ms, self.worker_skew_ms(worker_id))
    }

    /// Compute the virtual Unix timestamp (seconds) observed locally by `worker_id`.
    #[inline]
    pub fn worker_now_unix_s(&self, worker_id: &str) -> u64 {
        let base_ms = self.base_epoch_s.saturating_mul(1000);
        let coord_epoch_ms = base_ms.saturating_add(self.now_ms);
        apply_signed_offset_u64(coord_epoch_ms, self.worker_skew_ms(worker_id)) / 1000
    }
}

impl Default for SimClock {
    fn default() -> Self {
        Self::new(DEFAULT_SIM_BASE_EPOCH_S)
    }
}

#[inline]
fn apply_signed_offset_u64(base: u64, delta: i64) -> u64 {
    if delta >= 0 {
        base.saturating_add(delta as u64)
    } else {
        base.saturating_sub(delta.unsigned_abs())
    }
}

/// Specification of one virtual worker participating in a [`SimCluster`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimWorkerSpec {
    /// Unique worker node identifier.
    pub node_id: String,
    /// Attested trust-zone claims bound into this worker's Ed25519 identity.
    pub claims: AttestedClaims,
    /// Advertised compute capabilities and cost tier.
    pub capabilities: WorkerCapabilities,
    /// Initial electrical power and thermal state.
    pub initial_power: PowerThermalSnapshot,
    /// Simulated baseline chunk compute latency in virtual milliseconds.
    pub base_latency_ms: u64,
    /// Initial certificate lifetime in virtual seconds (`0` defaults to `3600 s`).
    pub cert_ttl_s: u64,
    /// Initial signed coordinator↔worker clock skew in milliseconds.
    pub initial_clock_skew_ms: i64,
}

impl SimWorkerSpec {
    /// Construct a plugged-in AC, thermally nominal worker in the `"personal"` trust zone.
    pub fn personal(node_id: impl Into<String>) -> Self {
        let id = node_id.into();
        let power = PowerThermalSnapshot::ac_nominal(0);
        let capabilities = WorkerCapabilities::detect_local(id.clone()).with_power_thermal(power);

        Self {
            claims: AttestedClaims::personal(id.clone()),
            node_id: id,
            capabilities,
            initial_power: power,
            base_latency_ms: 8,
            cert_ttl_s: 3600,
            initial_clock_skew_ms: 0,
        }
    }

    /// Override attested [`AttestedClaims`] for this worker.
    #[must_use]
    pub fn with_claims(mut self, claims: AttestedClaims) -> Self {
        self.claims = claims;
        self
    }

    /// Override advertised [`WorkerCapabilities`].
    #[must_use]
    pub fn with_capabilities(mut self, capabilities: WorkerCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Override initial [`PowerThermalSnapshot`] and synchronize capability labels.
    #[must_use]
    pub fn with_power_thermal(mut self, snapshot: PowerThermalSnapshot) -> Self {
        self.initial_power = snapshot;
        self.capabilities = self.capabilities.with_power_thermal(snapshot);
        self
    }

    /// Override simulated baseline compute latency in virtual milliseconds.
    #[must_use]
    pub const fn with_base_latency_ms(mut self, base_latency_ms: u64) -> Self {
        self.base_latency_ms = base_latency_ms;
        self
    }

    /// Override initial certificate lifetime in virtual seconds.
    #[must_use]
    pub const fn with_cert_ttl_s(mut self, cert_ttl_s: u64) -> Self {
        self.cert_ttl_s = cert_ttl_s;
        self
    }

    /// Override initial signed coordinator↔worker clock skew in milliseconds.
    #[must_use]
    pub const fn with_clock_skew_ms(mut self, initial_clock_skew_ms: i64) -> Self {
        self.initial_clock_skew_ms = initial_clock_skew_ms;
        self
    }
}

/// Fault-injection probabilities (in basis points `0..=10_000`) and recovery parameters governing
/// [`SimCluster::execute_dag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimFaultProfile {
    /// Probability (bps) per attempt of a sudden worker drop / mid-flight disconnect.
    pub worker_drop_bps: u16,
    /// Probability (bps) per attempt of a workstation [`PauseBarrier`] / thermal-battery stall.
    pub pause_barrier_stall_bps: u16,
    /// Probability (bps) per frame transfer of a partial chunk write or corrupted frame digest.
    pub partial_write_corrupt_bps: u16,
    /// Probability (bps) per scheduling step of a TLS certificate expiry or [`CertRevocationList`]
    /// revocation.
    pub cert_expiry_or_revoke_bps: u16,
    /// Probability (bps) per scheduling step of injecting coordinator↔worker clock skew.
    pub clock_skew_bps: u16,
    /// Maximum absolute injected clock skew in virtual milliseconds.
    pub max_clock_skew_ms: u64,
    /// Maximum tolerated coordinator↔worker clock skew before lease/auth fencing rejects an attempt.
    pub max_skew_tolerance_ms: u64,
    /// Virtual milliseconds before a dropped worker reconnects.
    pub reconnect_delay_ms: u64,
    /// Virtual milliseconds before a stalled workstation releases its [`PauseBarrier`].
    pub stall_duration_ms: u64,
    /// Maximum retry attempts allowed per DAG node before failing with
    /// [`ClusterError::RetriesExhausted`].
    pub max_retries_per_node: u32,
    /// Whether workers with expired or serial-revoked certificates automatically rotate keys/certs
    /// after handshake rejection (permanently node-revoked workers stay quarantined).
    pub allow_cert_auto_rotation: bool,
}

impl SimFaultProfile {
    /// Zero-fault baseline profile verifying clean DAG execution with no injected failures.
    pub const fn none() -> Self {
        Self {
            worker_drop_bps: 0,
            pause_barrier_stall_bps: 0,
            partial_write_corrupt_bps: 0,
            cert_expiry_or_revoke_bps: 0,
            clock_skew_bps: 0,
            max_clock_skew_ms: 0,
            max_skew_tolerance_ms: 5_000,
            reconnect_delay_ms: 40,
            stall_duration_ms: 35,
            max_retries_per_node: 8,
            allow_cert_auto_rotation: true,
        }
    }

    /// High-intensity chaos profile reliably exercising all 5 fault classes across every seed
    /// while preserving eventual liveness and zero lost/duplicated outputs.
    pub const fn chaos() -> Self {
        Self {
            worker_drop_bps: 1_500,
            pause_barrier_stall_bps: 1_500,
            partial_write_corrupt_bps: 1_500,
            cert_expiry_or_revoke_bps: 1_200,
            clock_skew_bps: 1_400,
            max_clock_skew_ms: 45_000,
            max_skew_tolerance_ms: 5_000,
            reconnect_delay_ms: 40,
            stall_duration_ms: 35,
            max_retries_per_node: 64,
            allow_cert_auto_rotation: true,
        }
    }
}

impl Default for SimFaultProfile {
    fn default() -> Self {
        Self::chaos()
    }
}

/// Classification of an injected fault or recovery transition recorded in [`SimFaultEvent`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimFaultKind {
    /// Worker abruptly dropped its virtual connection mid-chunk.
    WorkerDrop,
    /// Workstation engaged [`PauseBarrier`] / battery-thermal throttling and yielded with checkpoint.
    PauseBarrierThermalStall,
    /// Virtual transport experienced a truncated partial write or corrupted SHA-256 frame digest.
    PartialWriteOrDigestCorruption,
    /// Worker certificate expired (or fell outside validity under skewed virtual time).
    TlsCertExpired,
    /// Worker certificate serial or node ID was rejected by [`CertRevocationList`].
    TlsCertRevoked,
    /// Coordinator↔worker clock skew was injected (and fenced when exceeding tolerance).
    ClockSkewInjected,
    /// Worker rotated its Ed25519 certificate to a fresh serial and validity window.
    CertRotated,
    /// Previously dropped worker reconnected after backoff.
    WorkerReconnected,
    /// Failed or stalled DAG node was cleanly redistributed for retry.
    TaskRedistributed,
    /// DAG execution halted cleanly due to cooperative [`ClusterCancelToken`] cancellation.
    TaskCancelled,
}

impl SimFaultKind {
    /// Numeric discriminant used in canonical replay digest hashing.
    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::WorkerDrop => 1,
            Self::PauseBarrierThermalStall => 2,
            Self::PartialWriteOrDigestCorruption => 3,
            Self::TlsCertExpired => 4,
            Self::TlsCertRevoked => 5,
            Self::ClockSkewInjected => 6,
            Self::CertRotated => 7,
            Self::WorkerReconnected => 8,
            Self::TaskRedistributed => 9,
            Self::TaskCancelled => 10,
        }
    }
}

/// Deterministic log entry describing one injected fault or recovery step during simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimFaultEvent {
    /// Coordinator virtual monotonic timestamp (milliseconds) when the event occurred.
    pub at_ms: u64,
    /// Fault or recovery category.
    pub kind: SimFaultKind,
    /// Worker node identifier involved, if applicable.
    pub worker_id: Option<String>,
    /// DAG node identifier involved, if applicable.
    pub node_id: Option<String>,
    /// One-based task attempt number (`0` for cluster-wide events).
    pub attempt: u32,
    /// Deterministic diagnostic summary string.
    pub detail: String,
}

/// Complete report returned by [`SimCluster::execute_dag`] including receipts, exact fault trace,
/// invariant counters, and canonical replay digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimDagRunReport {
    /// 64-bit simulation seed governing this run.
    pub seed: u64,
    /// Deterministic DAG execution report and receipts.
    pub dag_report: DagExecutionReport,
    /// Ordered trace of all injected faults and recovery transitions.
    pub events: Vec<SimFaultEvent>,
    /// Total dispatch attempts issued across all DAG nodes.
    pub total_attempts: usize,
    /// Total retries performed after injected faults.
    pub total_retries: usize,
    /// Count of stale/late speculative completions fenced off before duplicate commit.
    pub duplicate_commits_prevented: usize,
    /// Count of DAG nodes missing outputs or missing CAS blobs (invariant: `0`).
    pub lost_outputs: usize,
    /// Count of DAG nodes committed more than once (invariant: `0`).
    pub duplicated_outputs: usize,
    /// Final coordinator virtual clock timestamp in milliseconds.
    pub final_clock_ms: u64,
    /// Canonical SHA-256 digest over seed, receipts, counters, and full [`Self::events`] trace.
    pub replay_digest: BlobDigest,
}

impl SimDagRunReport {
    /// Count how many events of `kind` occurred during this simulated run.
    pub fn fault_count(&self, kind: SimFaultKind) -> usize {
        self.events.iter().filter(|e| e.kind == kind).count()
    }

    /// Count total injected faults across all 5 primary fault classes.
    pub fn total_injected_faults(&self) -> usize {
        self.events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    SimFaultKind::WorkerDrop
                        | SimFaultKind::PauseBarrierThermalStall
                        | SimFaultKind::PartialWriteOrDigestCorruption
                        | SimFaultKind::TlsCertExpired
                        | SimFaultKind::TlsCertRevoked
                        | SimFaultKind::ClockSkewInjected
                )
            })
            .count()
    }
}

/// Complete report returned by [`SimCluster::run_adaptive_dag`] including dynamic `Ask/Tell`
/// rounds, skipped/early-exit telemetry, full fault trace, invariant counters, and canonical
/// replay digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimAdaptiveDagRunReport {
    /// 64-bit simulation seed governing this run.
    pub seed: u64,
    /// Adaptive DAG execution report (receipts, cache hits, skipped nodes, early-exit reason,
    /// rounds executed, and dynamically appended node count).
    pub adaptive_report: AdaptiveDagReport,
    /// Ordered trace of all injected faults and recovery transitions.
    pub events: Vec<SimFaultEvent>,
    /// Total dispatch attempts issued across all executed DAG nodes.
    pub total_attempts: usize,
    /// Total retries performed after injected faults.
    pub total_retries: usize,
    /// Count of stale/late speculative completions fenced off before duplicate commit.
    pub duplicate_commits_prevented: usize,
    /// Count of non-skipped DAG nodes missing outputs or CAS blobs (invariant: `0`).
    pub lost_outputs: usize,
    /// Count of DAG nodes committed more than once or committed while skipped (invariant: `0`).
    pub duplicated_outputs: usize,
    /// Final coordinator virtual clock timestamp in milliseconds.
    pub final_clock_ms: u64,
    /// Canonical SHA-256 digest over seed, adaptive report, counters, and full [`Self::events`].
    pub replay_digest: BlobDigest,
}

impl SimAdaptiveDagRunReport {
    /// Count how many events of `kind` occurred during this simulated adaptive run.
    pub fn fault_count(&self, kind: SimFaultKind) -> usize {
        self.events.iter().filter(|e| e.kind == kind).count()
    }

    /// Count total injected faults across all 5 primary fault classes.
    pub fn total_injected_faults(&self) -> usize {
        self.events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    SimFaultKind::WorkerDrop
                        | SimFaultKind::PauseBarrierThermalStall
                        | SimFaultKind::PartialWriteOrDigestCorruption
                        | SimFaultKind::TlsCertExpired
                        | SimFaultKind::TlsCertRevoked
                        | SimFaultKind::ClockSkewInjected
                )
            })
            .count()
    }
}

struct SimWorkerState {
    spec: SimWorkerSpec,
    online: bool,
    reconnect_at_ms: u64,
    pause_barrier: PauseBarrier,
    stalled_until_ms: u64,
    power_snapshot: PowerThermalSnapshot,
    hysteresis: PowerThermalHysteresis,
    cert_serial: [u8; 16],
    identity: AttestedIdentity,
    permanently_revoked: bool,
    completed_chunks: usize,
    faults_experienced: usize,
}

/// Virtualized transport frame carrying a completed DAG node response + SHA-256 integrity digest.
#[derive(Debug)]
struct SimTransportFrame {
    node_id: String,
    action_key: BlobDigest,
    generation: u64,
    output_blobs: Vec<BlobDigest>,
    metadata: Vec<u8>,
    payload_digest: BlobDigest,
}

impl SimTransportFrame {
    fn encode(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(
            64 + self.node_id.len() + self.output_blobs.len() * 32 + self.metadata.len(),
        );

        push_len_bytes(&mut body, self.node_id.as_bytes());
        body.extend_from_slice(self.action_key.as_bytes());
        body.extend_from_slice(&self.generation.to_le_bytes());
        body.extend_from_slice(&(self.output_blobs.len() as u32).to_le_bytes());

        for d in &self.output_blobs {
            body.extend_from_slice(d.as_bytes());
        }

        push_len_bytes(&mut body, &self.metadata);
        body.extend_from_slice(self.payload_digest.as_bytes());

        let frame_digest = BlobDigest::compute(&body);

        let mut wire = Vec::with_capacity(4 + 1 + 4 + body.len() + 32);
        wire.extend_from_slice(SIM_FRAME_MAGIC);
        wire.push(SIM_FRAME_VERSION);
        wire.extend_from_slice(&(body.len() as u32).to_le_bytes());
        wire.extend_from_slice(&body);
        wire.extend_from_slice(frame_digest.as_bytes());
        wire
    }

    fn decode_verified(wire: &[u8]) -> Result<Self, ClusterError> {
        if wire.len() < 4 + 1 + 4 + 32 {
            return Err(ClusterError::Protocol {
                message: "truncated simulated transport frame header".into(),
            });
        }

        if &wire[0..4] != SIM_FRAME_MAGIC || wire[4] != SIM_FRAME_VERSION {
            return Err(ClusterError::Protocol {
                message: "invalid simulated transport frame magic or version".into(),
            });
        }

        let body_len = u32::from_le_bytes(wire[5..9].try_into().unwrap()) as usize;
        let expected_total = 9usize
            .checked_add(body_len)
            .and_then(|v| v.checked_add(32))
            .ok_or_else(|| ClusterError::Protocol {
                message: "simulated transport frame length overflow".into(),
            })?;

        if wire.len() != expected_total {
            return Err(ClusterError::Protocol {
                message: format!(
                    "partial simulated transport write: expected {expected_total} bytes, got {}",
                    wire.len()
                ),
            });
        }

        let body = &wire[9..9 + body_len];
        let mut expected_bytes = [0u8; 32];
        expected_bytes.copy_from_slice(&wire[9 + body_len..]);
        let expected_digest = BlobDigest::from_bytes(expected_bytes);
        let actual_digest = BlobDigest::compute(body);

        if actual_digest != expected_digest {
            return Err(ClusterError::DigestMismatch {
                expected: expected_digest,
                actual: actual_digest,
            });
        }

        let mut pos = 0usize;
        let node_id = String::from_utf8(take_len_bytes(body, &mut pos)?).map_err(|_| {
            ClusterError::Protocol {
                message: "invalid UTF-8 node_id in simulated frame".into(),
            }
        })?;
        let action_key = take_digest(body, &mut pos)?;
        let generation = u64::from_le_bytes(take_slice(body, &mut pos, 8)?.try_into().unwrap());
        let out_count =
            u32::from_le_bytes(take_slice(body, &mut pos, 4)?.try_into().unwrap()) as usize;

        let mut output_blobs = Vec::with_capacity(out_count);
        for _ in 0..out_count {
            output_blobs.push(take_digest(body, &mut pos)?);
        }

        let metadata = take_len_bytes(body, &mut pos)?;
        let payload_digest = take_digest(body, &mut pos)?;

        if pos != body.len() {
            return Err(ClusterError::Protocol {
                message: "trailing bytes in simulated transport frame".into(),
            });
        }

        Ok(Self {
            node_id,
            action_key,
            generation,
            output_blobs,
            metadata,
            payload_digest,
        })
    }
}

/// Deterministic, single-threaded virtual cluster fault-injection harness executing real
/// [`DagSpec`] graphs over a virtualized transport and [`SimClock`] from a single 64-bit seed.
pub struct SimCluster {
    seed: u64,
    rng: SimRng,
    clock: SimClock,
    trust_root: TrustRoot,
    crl: CertRevocationList,
    cas: Arc<LocalCas>,
    receipt_cache: Arc<TaskReceiptCache>,
    policy_engine: DefaultPolicyEngine,
    routing: ClusterRoutingOptions,
    faults: SimFaultProfile,
    workers: Vec<SimWorkerState>,
}

impl SimCluster {
    /// Construct a new deterministic [`SimCluster`] seeded from a single 64-bit `seed`.
    pub fn new(seed: u64, workers: Vec<SimWorkerSpec>, faults: SimFaultProfile) -> Self {
        let mut root_seed = [0u8; 16];
        root_seed[..8].copy_from_slice(b"cr24sim!");
        root_seed[8..16].copy_from_slice(&seed.to_le_bytes());

        let trust_root = TrustRoot::derive(&root_seed);
        Self::with_trust_root(seed, trust_root, workers, faults)
    }

    /// Construct a deterministic [`SimCluster`] reusing a pre-derived [`TrustRoot`] (useful when
    /// running thousands of seeds quickly against a shared deterministic CA).
    pub fn with_trust_root(
        seed: u64,
        trust_root: TrustRoot,
        worker_specs: Vec<SimWorkerSpec>,
        faults: SimFaultProfile,
    ) -> Self {
        let mut rng = SimRng::new(seed);
        let mut clock = SimClock::new(DEFAULT_SIM_BASE_EPOCH_S);
        let base_s = clock.now_unix_s();

        let mut workers = Vec::with_capacity(worker_specs.len());
        for spec in worker_specs {
            let mut serial = [0u8; 16];
            rng.fill_bytes(&mut serial);
            serial[0] &= 0x7f;
            serial[0] |= 0x01;

            let ttl_s = if spec.cert_ttl_s == 0 {
                3600
            } else {
                spec.cert_ttl_s
            };

            let claims = spec
                .claims
                .clone()
                .with_validity(base_s, base_s.saturating_add(ttl_s));
            let identity = trust_root.attest(claims);

            clock.set_worker_skew_ms(spec.node_id.clone(), spec.initial_clock_skew_ms);

            let mut hysteresis =
                PowerThermalHysteresis::new(PowerThermalHysteresisConfig::default());
            let _ = hysteresis.evaluate(spec.initial_power);

            workers.push(SimWorkerState {
                power_snapshot: spec.initial_power,
                spec,
                online: true,
                reconnect_at_ms: 0,
                pause_barrier: PauseBarrier::new(),
                stalled_until_ms: 0,
                hysteresis,
                cert_serial: serial,
                identity,
                permanently_revoked: false,
                completed_chunks: 0,
                faults_experienced: 0,
            });
        }

        let routing = ClusterRoutingOptions {
            cost_tier_policy: CostTierPolicy::PowerThermalAware,
            straggler_policy: StragglerPolicy::adaptive(),
            ..ClusterRoutingOptions::default()
        };

        Self {
            seed,
            rng,
            clock,
            trust_root,
            crl: CertRevocationList::new(),
            cas: Arc::new(LocalCas::in_memory()),
            receipt_cache: Arc::new(TaskReceiptCache::new()),
            policy_engine: DefaultPolicyEngine,
            routing,
            faults,
            workers,
        }
    }

    /// Borrow the simulation's content-addressed [`LocalCas`].
    #[inline]
    pub fn cas(&self) -> &Arc<LocalCas> {
        &self.cas
    }

    /// Borrow the simulation's [`TaskReceiptCache`].
    #[inline]
    pub fn receipt_cache(&self) -> &Arc<TaskReceiptCache> {
        &self.receipt_cache
    }

    /// Borrow the virtual [`SimClock`].
    #[inline]
    pub const fn clock(&self) -> &SimClock {
        &self.clock
    }

    /// Borrow the live [`CertRevocationList`].
    #[inline]
    pub const fn crl(&self) -> &CertRevocationList {
        &self.crl
    }

    /// Override [`ClusterRoutingOptions`] for subsequent DAG executions.
    pub fn set_routing(&mut self, routing: ClusterRoutingOptions) {
        self.routing = routing;
    }

    /// Return the 64-bit simulation seed.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Execute `dag` deterministically across the simulated worker pool while injecting faults
    /// configured by [`SimFaultProfile`], verifying `TaskReceiptCache` memoization, TLS/CRL
    /// enforcement, [`PauseBarrier`] stalls, transport frame integrity, clock-skew fencing, and
    /// zero lost or duplicated outputs.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::CyclicDag`], [`ClusterError::PolicyConflict`],
    /// [`ClusterError::NoEligibleWorkers`], [`ClusterError::Cancelled`],
    /// [`ClusterError::RetriesExhausted`], or any application error returned by `runner`.
    pub fn execute_dag<F>(
        &mut self,
        dag: &DagSpec,
        cancel: &ClusterCancelToken,
        runner: F,
    ) -> Result<SimDagRunReport, ClusterError>
    where
        F: Fn(
            &DagNode,
            &[BlobDigest],
            &dyn BlobStoreBackend,
        ) -> Result<DagNodeOutput, ClusterError>,
    {
        let waves = dag.topological_waves()?;

        let mut receipts: BTreeMap<String, DagNodeReceipt> = BTreeMap::new();
        let mut commit_counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut events: Vec<SimFaultEvent> = Vec::new();
        let mut counters = SimRunCounters::default();

        for wave in waves {
            let wave_nodes: Vec<&DagNode> = wave.into_iter().map(|i| &dag.nodes[i]).collect();

            self.execute_wave_nodes(
                &wave_nodes,
                cancel,
                &runner,
                &mut receipts,
                &mut commit_counts,
                &mut events,
                &mut counters,
            )?;
        }

        let mut lost_outputs = 0usize;
        let mut duplicated_outputs = 0usize;

        for node in &dag.nodes {
            match receipts.get(&node.id) {
                None => lost_outputs += 1,
                Some(receipt) => {
                    if !receipt.output_blobs.iter().all(|d| self.cas.contains(d)) {
                        lost_outputs += 1;
                    }
                }
            }

            let commits = commit_counts.get(&node.id).copied().unwrap_or(0);
            if commits > 1 {
                duplicated_outputs += (commits - 1) as usize;
            }
        }

        let dag_report = DagExecutionReport {
            receipts,
            cache_hits: counters.cache_hits,
            executed_nodes: counters.executed_nodes,
        };

        let final_clock_ms = self.clock.now_ms();
        let replay_digest = compute_replay_digest(
            self.seed,
            &dag_report,
            &events,
            counters.total_attempts,
            counters.total_retries,
            counters.duplicate_commits_prevented,
            final_clock_ms,
        );

        Ok(SimDagRunReport {
            seed: self.seed,
            dag_report,
            events,
            total_attempts: counters.total_attempts,
            total_retries: counters.total_retries,
            duplicate_commits_prevented: counters.duplicate_commits_prevented,
            lost_outputs,
            duplicated_outputs,
            final_clock_ms,
            replay_digest,
        })
    }

    /// Execute a dynamic `Ask/Tell` + conditional early-exit adaptive DAG deterministically under
    /// CR24's 64-bit-seeded fault-injection harness (worker drops, pause/thermal stalls, partial
    /// writes, cert expiry/revocation, and clock skew), preserving bit-identical replay and `0`
    /// lost or duplicated outputs across all executed nodes.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `max_rounds == 0`, `max_rounds` is exceeded, or an
    /// appended/skipped node ID is invalid; [`ClusterError::CyclicDag`];
    /// [`ClusterError::PolicyConflict`]; [`ClusterError::NoEligibleWorkers`];
    /// [`ClusterError::Cancelled`]; [`ClusterError::RetriesExhausted`]; or any error returned by
    /// `runner` or `controller`.
    pub fn run_adaptive_dag<F, C>(
        &mut self,
        initial_dag: &DagSpec,
        max_rounds: usize,
        cancel: &ClusterCancelToken,
        runner: F,
        mut controller: C,
    ) -> Result<SimAdaptiveDagRunReport, ClusterError>
    where
        F: Fn(
            &DagNode,
            &[BlobDigest],
            &dyn BlobStoreBackend,
        ) -> Result<DagNodeOutput, ClusterError>,
        C: FnMut(&AdaptiveWaveSnapshot<'_>) -> Result<AdaptiveDagAction, ClusterError>,
    {
        if max_rounds == 0 {
            return Err(ClusterError::Protocol {
                message: "adaptive DAG max_rounds must be >= 1".into(),
            });
        }

        let mut state = AdaptiveDagState::new(initial_dag)?;
        let mut receipts: BTreeMap<String, DagNodeReceipt> = BTreeMap::new();
        let mut commit_counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut events: Vec<SimFaultEvent> = Vec::new();
        let mut counters = SimRunCounters::default();
        let mut rounds_executed = 0usize;
        let mut early_exit_reason = None;

        while state.has_pending() {
            if rounds_executed >= max_rounds {
                return Err(ClusterError::Protocol {
                    message: format!("adaptive DAG exceeded max_rounds limit ({max_rounds})"),
                });
            }

            let wave = state.take_ready_wave()?;
            let wave_refs: Vec<&DagNode> = wave.iter().collect();

            self.execute_wave_nodes(
                &wave_refs,
                cancel,
                &runner,
                &mut receipts,
                &mut commit_counts,
                &mut events,
                &mut counters,
            )?;

            let mut completed_wave_nodes: Vec<String> = wave.into_iter().map(|n| n.id).collect();
            completed_wave_nodes.sort();
            state.mark_wave_completed(&completed_wave_nodes);

            let round_idx = rounds_executed;
            rounds_executed += 1;

            let snapshot = AdaptiveWaveSnapshot {
                round: round_idx,
                completed_wave_nodes,
                receipts: &receipts,
                skipped_nodes: state.skipped_set(),
                pending_nodes: state.pending_ids(),
                cas: self.cas.as_ref(),
            };

            match controller(&snapshot)? {
                AdaptiveDagAction::Continue => {}
                AdaptiveDagAction::AppendNodes(new_nodes) => {
                    state.append_nodes(new_nodes)?;
                }
                AdaptiveDagAction::SkipNodes(ids) => {
                    state.skip_nodes(&ids)?;
                }
                AdaptiveDagAction::EarlyExit { reason } => {
                    state.skip_all_pending();
                    early_exit_reason = Some(reason);
                    break;
                }
                AdaptiveDagAction::Complete => {
                    state.skip_all_pending();
                    break;
                }
            }
        }

        let mut lost_outputs = 0usize;
        let mut duplicated_outputs = 0usize;

        for node_id in state.all_nodes().keys() {
            let is_skipped = state.skipped_set().contains(node_id);
            let commits = commit_counts.get(node_id).copied().unwrap_or(0);

            if is_skipped {
                if receipts.contains_key(node_id) || commits > 0 {
                    duplicated_outputs += commits.max(1) as usize;
                }
                continue;
            }

            match receipts.get(node_id) {
                None => lost_outputs += 1,
                Some(receipt) => {
                    if !receipt.output_blobs.iter().all(|d| self.cas.contains(d)) {
                        lost_outputs += 1;
                    }
                }
            }

            if commits > 1 {
                duplicated_outputs += (commits - 1) as usize;
            }
        }

        let adaptive_report = AdaptiveDagReport {
            receipts,
            cache_hits: counters.cache_hits,
            executed_nodes: counters.executed_nodes,
            skipped_nodes: state.skipped_vec(),
            early_exit_reason,
            rounds_executed,
            appended_nodes: state.appended_nodes(),
        };

        let final_clock_ms = self.clock.now_ms();
        let replay_digest = compute_adaptive_replay_digest(
            self.seed,
            &adaptive_report,
            &events,
            counters.total_attempts,
            counters.total_retries,
            counters.duplicate_commits_prevented,
            final_clock_ms,
        );

        Ok(SimAdaptiveDagRunReport {
            seed: self.seed,
            adaptive_report,
            events,
            total_attempts: counters.total_attempts,
            total_retries: counters.total_retries,
            duplicate_commits_prevented: counters.duplicate_commits_prevented,
            lost_outputs,
            duplicated_outputs,
            final_clock_ms,
            replay_digest,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_wave_nodes<F>(
        &mut self,
        wave_nodes: &[&DagNode],
        cancel: &ClusterCancelToken,
        runner: &F,
        receipts: &mut BTreeMap<String, DagNodeReceipt>,
        commit_counts: &mut BTreeMap<String, u32>,
        events: &mut Vec<SimFaultEvent>,
        counters: &mut SimRunCounters,
    ) -> Result<(), ClusterError>
    where
        F: Fn(
            &DagNode,
            &[BlobDigest],
            &dyn BlobStoreBackend,
        ) -> Result<DagNodeOutput, ClusterError>,
    {
        struct PendingNode<'a> {
            node: &'a DagNode,
            effective_policy: ArtifactPolicy,
            policy_digest: BlobDigest,
            resolved_inputs: Vec<BlobDigest>,
            action_key: BlobDigest,
            attempts: u32,
            generation: u64,
            saved_checkpoint: Option<BlobDigest>,
            stale_in_flight: Vec<(String, u64)>,
        }

        if cancel.is_cancelled() {
            events.push(SimFaultEvent {
                at_ms: self.clock.now_ms(),
                kind: SimFaultKind::TaskCancelled,
                worker_id: None,
                node_id: None,
                attempt: 0,
                detail: "DAG cancelled at wave boundary".into(),
            });
            return Err(ClusterError::Cancelled);
        }

        let mut pending: VecDeque<PendingNode<'_>> = VecDeque::with_capacity(wave_nodes.len());

        for &node in wave_nodes {
            let effective_policy = self.policy_engine.effective_policy(&node.policies)?;
            let policy_digest = canonical_policy_digest(&effective_policy);
            let resolved_inputs = resolve_node_inputs(node, receipts);
            let action_key = compute_dag_action_key(
                node.tool_digest,
                &resolved_inputs,
                &node.target_triple,
                policy_digest,
                &node.params,
            );

            if let Some(mut hit) = self
                .receipt_cache
                .get_verified(&action_key, self.cas.as_ref())
            {
                hit.node_id = node.id.clone();
                counters.cache_hits += 1;
                receipts.insert(node.id.clone(), hit);
                *commit_counts.entry(node.id.clone()).or_insert(0) += 1;
                continue;
            }

            pending.push_back(PendingNode {
                node,
                effective_policy,
                policy_digest,
                resolved_inputs,
                action_key,
                attempts: 0,
                generation: 0,
                saved_checkpoint: None,
                stale_in_flight: Vec::new(),
            });
        }

        while let Some(mut item) = pending.pop_front() {
            if cancel.is_cancelled() {
                events.push(SimFaultEvent {
                    at_ms: self.clock.now_ms(),
                    kind: SimFaultKind::TaskCancelled,
                    worker_id: None,
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: "DAG cancelled before chunk dispatch".into(),
                });
                return Err(ClusterError::Cancelled);
            }

            let tick_ms = 1 + self.rng.gen_range_u64(4);
            self.clock.advance_ms(tick_ms);
            self.process_scheduled_recoveries(events);

            self.maybe_inject_clock_skew(events);
            self.maybe_inject_cert_fault(&item.effective_policy, events);

            let worker_idx = match self.select_worker(&item.effective_policy, events) {
                Some(idx) => idx,
                None => {
                    return Err(ClusterError::NoEligibleWorkers {
                        message: format!(
                            "no eligible simulated workers remain for DAG node `{}`",
                            item.node.id
                        ),
                    });
                }
            };

            item.attempts += 1;
            item.generation += 1;
            counters.total_attempts += 1;

            if item.attempts > self.faults.max_retries_per_node.saturating_add(1) {
                return Err(ClusterError::RetriesExhausted {
                    chunk_id: counters.total_attempts as u64,
                    attempts: item.attempts - 1,
                });
            }

            let worker_id = self.workers[worker_idx].spec.node_id.clone();

            // Phase 1: TLS 1.3 mTLS session verification (CRL + Ed25519 + expiry + clock skew).
            if !self.verify_worker_session_and_skew(
                worker_idx,
                &item.node.id,
                item.attempts,
                events,
            ) {
                counters.total_retries += 1;
                events.push(SimFaultEvent {
                    at_ms: self.clock.now_ms(),
                    kind: SimFaultKind::TaskRedistributed,
                    worker_id: Some(worker_id),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: "redistributed after TLS/CRL or clock-skew rejection".into(),
                });
                pending.push_back(item);
                continue;
            }

            // Phase 2: Workstation PauseBarrier / thermal-battery stall injection.
            if self.rng.hit_bps(self.faults.pause_barrier_stall_bps) {
                let now_ms = self.clock.now_ms();
                let stall_ms = self.faults.stall_duration_ms.max(1);
                let w = &mut self.workers[worker_idx];

                let gen_id = w.pause_barrier.request_pause();
                let thermal = if (self.rng.next_u64() & 1) == 0 {
                    ThermalPressure::Serious
                } else {
                    ThermalPressure::Critical
                };
                let snap = PowerThermalSnapshot::battery(Some(32), thermal, now_ms);
                w.power_snapshot = snap;
                w.spec.capabilities = w.spec.capabilities.clone().with_power_thermal(snap);
                let pacing = w.hysteresis.evaluate(snap);
                w.stalled_until_ms = now_ms.saturating_add(stall_ms);
                w.faults_experienced += 1;

                let ckpt = compute_checkpoint_digest(&item.node.id, item.attempts, self.seed);
                item.saved_checkpoint = Some(ckpt);

                events.push(SimFaultEvent {
                    at_ms: now_ms,
                    kind: SimFaultKind::PauseBarrierThermalStall,
                    worker_id: Some(worker_id.clone()),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: format!(
                        "PauseBarrier gen={gen_id} thermal={} pacing={pacing:?} checkpoint={ckpt}",
                        thermal.as_str()
                    ),
                });

                counters.total_retries += 1;
                events.push(SimFaultEvent {
                    at_ms: now_ms,
                    kind: SimFaultKind::TaskRedistributed,
                    worker_id: Some(worker_id),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: "redistributed after PauseBarrier checkpoint yield".into(),
                });
                pending.push_back(item);
                continue;
            }

            // Phase 3: Simulated worker execution + sudden drop mid-flight.
            let start_ms = self.clock.now_ms();
            let exec_latency_ms =
                self.workers[worker_idx].spec.base_latency_ms + self.rng.gen_range_u64(5);
            self.clock.advance_ms(exec_latency_ms);

            if self.rng.hit_bps(self.faults.worker_drop_bps) {
                let drop_ms = self.clock.now_ms();
                let w = &mut self.workers[worker_idx];
                w.online = false;
                w.reconnect_at_ms = drop_ms.saturating_add(self.faults.reconnect_delay_ms.max(1));
                w.faults_experienced += 1;

                // Record stale attempt so when a replacement worker finishes, we also verify
                // late/stale speculative completions are fenced off with zero duplicate commits.
                item.stale_in_flight
                    .push((worker_id.clone(), item.generation));

                events.push(SimFaultEvent {
                    at_ms: drop_ms,
                    kind: SimFaultKind::WorkerDrop,
                    worker_id: Some(worker_id.clone()),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: format!(
                        "sudden worker disconnect; reconnect scheduled at {} ms",
                        w.reconnect_at_ms
                    ),
                });

                counters.total_retries += 1;
                events.push(SimFaultEvent {
                    at_ms: drop_ms,
                    kind: SimFaultKind::TaskRedistributed,
                    worker_id: Some(worker_id),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: "redistributed after sudden worker drop".into(),
                });
                pending.push_back(item);
                continue;
            }

            let output = runner(item.node, &item.resolved_inputs, self.cas.as_ref())?;
            let payload_digest = compute_output_payload_digest(&output);

            let frame = SimTransportFrame {
                node_id: item.node.id.clone(),
                action_key: item.action_key,
                generation: item.generation,
                output_blobs: output.output_blobs.clone(),
                metadata: output.metadata.clone(),
                payload_digest,
            };
            let mut wire_bytes = frame.encode();

            // Phase 4: Virtualized transport partial chunk write / corrupted frame digest.
            if self.rng.hit_bps(self.faults.partial_write_corrupt_bps) {
                let fault_ms = self.clock.now_ms();
                self.workers[worker_idx].faults_experienced += 1;

                let is_partial = (self.rng.next_u64() & 1) == 0;
                let fault_desc = if is_partial {
                    let cut = 1 + self.rng.gen_range_usize(wire_bytes.len().saturating_sub(2));
                    wire_bytes.truncate(cut);
                    format!("partial chunk write truncated to {cut} bytes")
                } else {
                    let body_start = 9usize;
                    let body_span = wire_bytes.len().saturating_sub(body_start + 32).max(1);
                    let flip_idx = body_start + self.rng.gen_range_usize(body_span);
                    wire_bytes[flip_idx] ^= 0x5A;
                    format!("corrupted frame digest at wire byte {flip_idx}")
                };

                let decode_err = SimTransportFrame::decode_verified(&wire_bytes)
                    .expect_err("corrupted or truncated simulated frame must fail verification");

                events.push(SimFaultEvent {
                    at_ms: fault_ms,
                    kind: SimFaultKind::PartialWriteOrDigestCorruption,
                    worker_id: Some(worker_id.clone()),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: format!("{fault_desc} (rejected: {decode_err})"),
                });

                counters.total_retries += 1;
                events.push(SimFaultEvent {
                    at_ms: fault_ms,
                    kind: SimFaultKind::TaskRedistributed,
                    worker_id: Some(worker_id),
                    node_id: Some(item.node.id.clone()),
                    attempt: item.attempts,
                    detail: "redistributed after transport integrity rejection".into(),
                });
                pending.push_back(item);
                continue;
            }

            // Phase 5: Coordinator verifies decoded wire frame and commits strictly once.
            let decoded = SimTransportFrame::decode_verified(&wire_bytes)?;

            if decoded.node_id != item.node.id
                || decoded.action_key != item.action_key
                || decoded.generation != item.generation
                || decoded.payload_digest != payload_digest
            {
                return Err(ClusterError::Protocol {
                    message: format!("simulated frame mismatch for node `{}`", item.node.id),
                });
            }

            if receipts.contains_key(&item.node.id) {
                counters.duplicate_commits_prevented += 1;
                continue;
            }

            // Fence off any stale/speculative earlier attempts from dropped workers.
            for (_stale_worker, stale_gen) in &item.stale_in_flight {
                if *stale_gen < item.generation {
                    counters.duplicate_commits_prevented += 1;
                }
            }

            let elapsed_us = self
                .clock
                .now_ms()
                .saturating_sub(start_ms)
                .saturating_mul(1000);

            let receipt = DagNodeReceipt {
                node_id: item.node.id.clone(),
                action_key: item.action_key,
                tool_digest: item.node.tool_digest,
                resolved_inputs: item.resolved_inputs,
                output_blobs: decoded.output_blobs,
                metadata: decoded.metadata,
                target_triple: item.node.target_triple.clone(),
                policy_digest: item.policy_digest,
                cache_hit: false,
                elapsed_us,
            };

            self.receipt_cache.put(receipt.clone(), self.cas.as_ref())?;
            receipts.insert(item.node.id.clone(), receipt);
            *commit_counts.entry(item.node.id.clone()).or_insert(0) += 1;
            counters.executed_nodes += 1;
            self.workers[worker_idx].completed_chunks += 1;
        }

        Ok(())
    }

    fn process_scheduled_recoveries(&mut self, events: &mut Vec<SimFaultEvent>) {
        let now_ms = self.clock.now_ms();

        for w in &mut self.workers {
            if !w.online && now_ms >= w.reconnect_at_ms {
                w.online = true;
                events.push(SimFaultEvent {
                    at_ms: now_ms,
                    kind: SimFaultKind::WorkerReconnected,
                    worker_id: Some(w.spec.node_id.clone()),
                    node_id: None,
                    attempt: 0,
                    detail: "worker reconnected after simulated drop".into(),
                });
            }

            if w.pause_barrier.is_pause_requested() && now_ms >= w.stalled_until_ms {
                w.pause_barrier.resume();
                let restored = PowerThermalSnapshot::ac_nominal(now_ms);
                w.power_snapshot = restored;
                w.spec.capabilities = w.spec.capabilities.clone().with_power_thermal(restored);
                let _ = w.hysteresis.evaluate(restored);
            }
        }
    }

    fn maybe_inject_clock_skew(&mut self, events: &mut Vec<SimFaultEvent>) {
        if self.workers.is_empty()
            || self.faults.max_clock_skew_ms == 0
            || !self.rng.hit_bps(self.faults.clock_skew_bps)
        {
            return;
        }

        let idx = self.rng.gen_range_usize(self.workers.len());
        if self.workers[idx].permanently_revoked {
            return;
        }

        let worker_id = self.workers[idx].spec.node_id.clone();
        let skew_ms = self.rng.gen_signed_range(self.faults.max_clock_skew_ms);
        self.clock.set_worker_skew_ms(worker_id.clone(), skew_ms);
        self.workers[idx].faults_experienced += 1;

        events.push(SimFaultEvent {
            at_ms: self.clock.now_ms(),
            kind: SimFaultKind::ClockSkewInjected,
            worker_id: Some(worker_id),
            node_id: None,
            attempt: 0,
            detail: format!("injected coordinator<->worker clock skew {skew_ms:+} ms"),
        });
    }

    fn maybe_inject_cert_fault(
        &mut self,
        policy: &ArtifactPolicy,
        _events: &mut Vec<SimFaultEvent>,
    ) {
        if self.workers.is_empty() || !self.rng.hit_bps(self.faults.cert_expiry_or_revoke_bps) {
            return;
        }

        let eligible_live: Vec<usize> = self
            .workers
            .iter()
            .enumerate()
            .filter(|(_, w)| {
                !w.permanently_revoked
                    && !self.crl.is_node_revoked(&w.spec.node_id)
                    && self
                        .policy_engine
                        .authorize_worker(policy, &w.identity.claims)
            })
            .map(|(i, _)| i)
            .collect();

        if eligible_live.is_empty() {
            return;
        }

        let pick = eligible_live[self.rng.gen_range_usize(eligible_live.len())];
        let now_s = self.clock.now_unix_s();
        let mode = self.rng.gen_range_u64(3);

        if mode == 0 {
            // Expire this worker's attested identity relative to the virtual clock.
            let mut expired_claims = self.workers[pick].identity.claims.clone();
            expired_claims.expires_at_s = now_s.saturating_sub(1).max(1);
            self.workers[pick].identity = self.trust_root.attest(expired_claims);
        } else if mode == 1 {
            // Revoke this worker's current serial in the live CertRevocationList (recoverable via rotation).
            self.crl.revoke_serial(&self.workers[pick].cert_serial);
        } else if eligible_live.len() > 1 {
            // Permanently revoke one worker's node_id only while >= 1 other eligible worker survives.
            let node_id = self.workers[pick].spec.node_id.clone();
            self.crl.revoke_node(node_id);
        } else {
            // Fallback to rotatable serial revocation when only one eligible worker remains.
            self.crl.revoke_serial(&self.workers[pick].cert_serial);
        }
    }

    fn is_worker_eligible(&self, w: &SimWorkerState, policy: &ArtifactPolicy) -> bool {
        if w.permanently_revoked {
            return false;
        }
        if !self
            .policy_engine
            .authorize_worker(policy, &w.identity.claims)
        {
            return false;
        }
        if let Some(max_tier) = self.routing.max_cost_tier
            && w.spec.capabilities.cost_tier > max_tier
        {
            return false;
        }
        if self.routing.require_gpu
            && !(w.spec.capabilities.has_metal || w.spec.capabilities.has_hip)
        {
            return false;
        }
        if w.spec.capabilities.vram_bytes < self.routing.min_vram_bytes {
            return false;
        }
        true
    }

    fn select_worker(
        &mut self,
        policy: &ArtifactPolicy,
        events: &mut Vec<SimFaultEvent>,
    ) -> Option<usize> {
        let mut eligible_any = false;
        let mut ready: Vec<usize> = Vec::new();
        let mut earliest_wake_ms: Option<u64> = None;

        for (idx, w) in self.workers.iter().enumerate() {
            if !self.is_worker_eligible(w, policy) {
                continue;
            }

            eligible_any = true;

            if w.online && !w.pause_barrier.is_pause_requested() {
                ready.push(idx);
            } else {
                let offline_wake = if !w.online { w.reconnect_at_ms } else { 0 };
                let stall_wake = if w.pause_barrier.is_pause_requested() {
                    w.stalled_until_ms
                } else {
                    0
                };
                let wake_at = offline_wake.max(stall_wake);
                earliest_wake_ms = Some(match earliest_wake_ms {
                    Some(prev) => prev.min(wake_at),
                    None => wake_at,
                });
            }
        }

        if !eligible_any {
            return None;
        }

        if ready.is_empty() {
            let wake_ms = earliest_wake_ms.unwrap_or_else(|| self.clock.now_ms() + 1);
            self.clock
                .advance_to_ms(wake_ms.max(self.clock.now_ms() + 1));
            self.process_scheduled_recoveries(events);

            for (idx, w) in self.workers.iter().enumerate() {
                if self.is_worker_eligible(w, policy)
                    && w.online
                    && !w.pause_barrier.is_pause_requested()
                {
                    ready.push(idx);
                }
            }
        }

        if ready.is_empty() {
            return None;
        }

        // Rank ready workers by CostTierPolicy + power/thermal snapshot, then HardwareWisdom
        // workload affinity score, then deterministic load balancing with seeded tie-breaking.
        let tie_salt = self.rng.next_u64();
        let affinity = self.routing.workload_affinity;
        ready.sort_by(|&a, &b| {
            let wa = &self.workers[a];
            let wb = &self.workers[b];

            let rank_a = self.routing.cost_tier_policy.peer_routing_rank(
                wa.spec.capabilities.cost_tier,
                wa.power_snapshot,
                JobPriority::Batch,
            );
            let rank_b = self.routing.cost_tier_policy.peer_routing_rank(
                wb.spec.capabilities.cost_tier,
                wb.power_snapshot,
                JobPriority::Batch,
            );
            let aff_a = affinity.score_peer(&wa.spec.capabilities);
            let aff_b = affinity.score_peer(&wb.spec.capabilities);

            let key_a = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ tie_salt;
            let key_b = (b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ tie_salt;

            rank_a
                .cmp(&rank_b)
                .then_with(|| aff_b.cmp(&aff_a))
                .then_with(|| wa.completed_chunks.cmp(&wb.completed_chunks))
                .then_with(|| key_a.cmp(&key_b))
        });

        Some(ready[0])
    }

    fn verify_worker_session_and_skew(
        &mut self,
        worker_idx: usize,
        node_id: &str,
        attempt: u32,
        events: &mut Vec<SimFaultEvent>,
    ) -> bool {
        let now_ms = self.clock.now_ms();
        let coord_unix_s = self.clock.now_unix_s();
        let worker_name = self.workers[worker_idx].spec.node_id.clone();

        if self.crl.is_node_revoked(&worker_name) {
            self.workers[worker_idx].permanently_revoked = true;
            self.workers[worker_idx].faults_experienced += 1;
            events.push(SimFaultEvent {
                at_ms: now_ms,
                kind: SimFaultKind::TlsCertRevoked,
                worker_id: Some(worker_name),
                node_id: Some(node_id.to_owned()),
                attempt,
                detail: "worker node_id permanently revoked in CertRevocationList".into(),
            });
            return false;
        }

        if self
            .crl
            .is_serial_revoked(&self.workers[worker_idx].cert_serial)
        {
            self.workers[worker_idx].faults_experienced += 1;
            events.push(SimFaultEvent {
                at_ms: now_ms,
                kind: SimFaultKind::TlsCertRevoked,
                worker_id: Some(worker_name.clone()),
                node_id: Some(node_id.to_owned()),
                attempt,
                detail: "worker certificate serial revoked in CertRevocationList".into(),
            });

            if self.faults.allow_cert_auto_rotation {
                self.rotate_worker_cert(worker_idx, events);
            }

            return false;
        }

        let worker_unix_s = self.clock.worker_now_unix_s(&worker_name);
        let coord_verify = self
            .trust_root
            .verify(&self.workers[worker_idx].identity, coord_unix_s);

        let issued_at_s = self.workers[worker_idx].identity.claims.issued_at_s;
        let expires_at_s = self.workers[worker_idx].identity.claims.expires_at_s;
        let skewed_cert_invalid = (expires_at_s != 0 && worker_unix_s > expires_at_s)
            || (issued_at_s != 0 && worker_unix_s.saturating_add(60) < issued_at_s);

        if coord_verify.is_err() || skewed_cert_invalid {
            self.workers[worker_idx].faults_experienced += 1;
            events.push(SimFaultEvent {
                at_ms: now_ms,
                kind: SimFaultKind::TlsCertExpired,
                worker_id: Some(worker_name.clone()),
                node_id: Some(node_id.to_owned()),
                attempt,
                detail: format!(
                    "TLS cert validity rejected (coord_s={coord_unix_s}, worker_s={worker_unix_s}, expires_s={expires_at_s})"
                ),
            });

            if skewed_cert_invalid {
                self.clock.set_worker_skew_ms(worker_name, 0);
            }

            if self.faults.allow_cert_auto_rotation {
                self.rotate_worker_cert(worker_idx, events);
            }

            return false;
        }

        let skew_ms = self.clock.worker_skew_ms(&worker_name);
        if skew_ms.unsigned_abs() > self.faults.max_skew_tolerance_ms {
            self.workers[worker_idx].faults_experienced += 1;
            // Re-sync skewed worker after fencing this attempt so it cleanly rejoins the pool.
            self.clock.set_worker_skew_ms(worker_name.clone(), 0);
            events.push(SimFaultEvent {
                at_ms: now_ms,
                kind: SimFaultKind::ClockSkewInjected,
                worker_id: Some(worker_name),
                node_id: Some(node_id.to_owned()),
                attempt,
                detail: format!(
                    "fenced attempt due to clock skew {skew_ms:+} ms exceeding {} ms tolerance; resynced",
                    self.faults.max_skew_tolerance_ms
                ),
            });
            return false;
        }

        true
    }

    fn rotate_worker_cert(&mut self, worker_idx: usize, events: &mut Vec<SimFaultEvent>) {
        let now_s = self.clock.now_unix_s();
        let ttl_s = self.workers[worker_idx].spec.cert_ttl_s.max(3600);

        let mut next_serial = [0u8; 16];
        self.rng.fill_bytes(&mut next_serial);
        next_serial[0] &= 0x7f;
        next_serial[0] |= 0x01;

        let rotated_claims = self.workers[worker_idx]
            .identity
            .claims
            .clone()
            .with_validity(now_s, now_s.saturating_add(ttl_s));

        self.workers[worker_idx].cert_serial = next_serial;
        self.workers[worker_idx].identity = self.trust_root.attest(rotated_claims);

        events.push(SimFaultEvent {
            at_ms: self.clock.now_ms(),
            kind: SimFaultKind::CertRotated,
            worker_id: Some(self.workers[worker_idx].spec.node_id.clone()),
            node_id: None,
            attempt: 0,
            detail: format!(
                "rotated worker certificate valid until unix_s={}",
                now_s + ttl_s
            ),
        });
    }
}

#[derive(Default)]
struct SimRunCounters {
    cache_hits: usize,
    executed_nodes: usize,
    total_attempts: usize,
    total_retries: usize,
    duplicate_commits_prevented: usize,
}

fn resolve_node_inputs(
    node: &DagNode,
    receipts: &BTreeMap<String, DagNodeReceipt>,
) -> Vec<BlobDigest> {
    let mut resolved = node.input_blobs.clone();

    for dep_id in &node.dependencies {
        if let Some(upstream) = receipts.get(dep_id) {
            resolved.extend_from_slice(&upstream.output_blobs);
        }
    }

    resolved
}

fn compute_checkpoint_digest(node_id: &str, attempt: u32, seed: u64) -> BlobDigest {
    let mut h = Sha256::new();
    h.update(b"cauldrun-sim-ckpt-v1:");
    h.update_len_prefixed(node_id.as_bytes());
    h.update(&attempt.to_le_bytes());
    h.update(&seed.to_le_bytes());
    BlobDigest::from_bytes(h.finalize())
}

fn compute_output_payload_digest(output: &DagNodeOutput) -> BlobDigest {
    let mut h = Sha256::new();
    h.update(b"cauldrun-sim-out-v1:");
    h.update(&(output.output_blobs.len() as u32).to_le_bytes());

    for d in &output.output_blobs {
        h.update(d.as_bytes());
    }

    h.update_len_prefixed(&output.metadata);
    BlobDigest::from_bytes(h.finalize())
}

fn compute_replay_digest(
    seed: u64,
    dag_report: &DagExecutionReport,
    events: &[SimFaultEvent],
    total_attempts: usize,
    total_retries: usize,
    duplicate_commits_prevented: usize,
    final_clock_ms: u64,
) -> BlobDigest {
    let mut h = Sha256::new();
    h.update(b"cauldrun-sim-replay-v1:");
    h.update(&seed.to_le_bytes());
    h.update(&(dag_report.cache_hits as u64).to_le_bytes());
    h.update(&(dag_report.executed_nodes as u64).to_le_bytes());
    h.update(&(total_attempts as u64).to_le_bytes());
    h.update(&(total_retries as u64).to_le_bytes());
    h.update(&(duplicate_commits_prevented as u64).to_le_bytes());
    h.update(&final_clock_ms.to_le_bytes());

    h.update(&(dag_report.receipts.len() as u64).to_le_bytes());
    for (id, receipt) in &dag_report.receipts {
        h.update_len_prefixed(id.as_bytes());
        h.update_len_prefixed(&receipt.to_canonical_bytes());
        h.update(&receipt.elapsed_us.to_le_bytes());
        h.update(&[u8::from(receipt.cache_hit)]);
    }

    h.update(&(events.len() as u64).to_le_bytes());
    for ev in events {
        h.update(&ev.at_ms.to_le_bytes());
        h.update(&[ev.kind.code()]);
        h.update_len_prefixed(ev.worker_id.as_deref().unwrap_or("").as_bytes());
        h.update_len_prefixed(ev.node_id.as_deref().unwrap_or("").as_bytes());
        h.update(&ev.attempt.to_le_bytes());
        h.update_len_prefixed(ev.detail.as_bytes());
    }

    BlobDigest::from_bytes(h.finalize())
}

fn compute_adaptive_replay_digest(
    seed: u64,
    adaptive_report: &AdaptiveDagReport,
    events: &[SimFaultEvent],
    total_attempts: usize,
    total_retries: usize,
    duplicate_commits_prevented: usize,
    final_clock_ms: u64,
) -> BlobDigest {
    let mut h = Sha256::new();
    h.update(b"cauldrun-sim-adaptive-replay-v1:");
    h.update(&seed.to_le_bytes());
    h.update(&(adaptive_report.cache_hits as u64).to_le_bytes());
    h.update(&(adaptive_report.executed_nodes as u64).to_le_bytes());
    h.update(&(adaptive_report.rounds_executed as u64).to_le_bytes());
    h.update(&(adaptive_report.appended_nodes as u64).to_le_bytes());
    h.update(&(total_attempts as u64).to_le_bytes());
    h.update(&(total_retries as u64).to_le_bytes());
    h.update(&(duplicate_commits_prevented as u64).to_le_bytes());
    h.update(&final_clock_ms.to_le_bytes());

    h.update(&(adaptive_report.skipped_nodes.len() as u64).to_le_bytes());
    for id in &adaptive_report.skipped_nodes {
        h.update_len_prefixed(id.as_bytes());
    }

    h.update_len_prefixed(
        adaptive_report
            .early_exit_reason
            .as_deref()
            .unwrap_or("")
            .as_bytes(),
    );

    h.update(&(adaptive_report.receipts.len() as u64).to_le_bytes());
    for (id, receipt) in &adaptive_report.receipts {
        h.update_len_prefixed(id.as_bytes());
        h.update_len_prefixed(&receipt.to_canonical_bytes());
        h.update(&receipt.elapsed_us.to_le_bytes());
        h.update(&[u8::from(receipt.cache_hit)]);
    }

    h.update(&(events.len() as u64).to_le_bytes());
    for ev in events {
        h.update(&ev.at_ms.to_le_bytes());
        h.update(&[ev.kind.code()]);
        h.update_len_prefixed(ev.worker_id.as_deref().unwrap_or("").as_bytes());
        h.update_len_prefixed(ev.node_id.as_deref().unwrap_or("").as_bytes());
        h.update(&ev.attempt.to_le_bytes());
        h.update_len_prefixed(ev.detail.as_bytes());
    }

    BlobDigest::from_bytes(h.finalize())
}

fn push_len_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn take_slice<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], ClusterError> {
    let end = pos.checked_add(n).ok_or_else(|| ClusterError::Protocol {
        message: "simulated frame cursor overflow".into(),
    })?;

    if end > bytes.len() {
        return Err(ClusterError::Protocol {
            message: "truncated simulated frame body".into(),
        });
    }

    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

fn take_len_bytes(bytes: &[u8], pos: &mut usize) -> Result<Vec<u8>, ClusterError> {
    let len = u32::from_le_bytes(take_slice(bytes, pos, 4)?.try_into().unwrap()) as usize;
    Ok(take_slice(bytes, pos, len)?.to_vec())
}

fn take_digest(bytes: &[u8], pos: &mut usize) -> Result<BlobDigest, ClusterError> {
    let mut raw = [0u8; 32];
    raw.copy_from_slice(take_slice(bytes, pos, 32)?);
    Ok(BlobDigest::from_bytes(raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RetentionPolicy;

    #[test]
    fn sim_rng_and_clock_are_bit_identical_for_same_seed() {
        let mut a = SimRng::new(0xDEAD_BEEF_CAFE_BABE);
        let mut b = SimRng::new(0xDEAD_BEEF_CAFE_BABE);

        for _ in 0..128 {
            assert_eq!(a.next_u64(), b.next_u64());
        }

        let mut clock = SimClock::new(DEFAULT_SIM_BASE_EPOCH_S);
        clock.advance_ms(12_500);
        clock.set_worker_skew_ms("w0", -3_000);
        clock.set_worker_skew_ms("w1", 5_000);

        assert_eq!(clock.now_ms(), 12_500);
        assert_eq!(clock.worker_now_ms("w0"), 9_500);
        assert_eq!(clock.worker_now_ms("w1"), 17_500);
        assert_eq!(clock.worker_now_unix_s("w0") + 3, clock.now_unix_s());
        assert_eq!(clock.worker_now_unix_s("w1"), clock.now_unix_s() + 5);
    }

    #[test]
    fn sim_cluster_replays_bit_identically_and_supports_cancellation() {
        let workers = vec![
            SimWorkerSpec::personal("sim-w0"),
            SimWorkerSpec::personal("sim-w1"),
            SimWorkerSpec::personal("sim-w2"),
        ];

        let run_once = |seed: u64| {
            let mut cluster = SimCluster::new(seed, workers.clone(), SimFaultProfile::chaos());
            let in_blob = cluster.cas().put_with_retention(
                b"netlist-sim-unit".to_vec(),
                RetentionPolicy::DiskCache { max_ttl: None },
            );
            let tool = BlobDigest::compute(b"tool-sim-unit");

            let dag = DagSpec::new(vec![
                DagNode::new("a", tool).with_inputs(vec![in_blob]),
                DagNode::new("b", tool).with_dependencies(vec!["a".into()]),
            ]);

            cluster
                .execute_dag(&dag, &ClusterCancelToken::none(), |node, inputs, cas| {
                    let mut buf = node.id.as_bytes().to_vec();
                    for d in inputs {
                        buf.extend_from_slice(&cas.get(d)?.unwrap());
                    }
                    let out = BlobDigest::compute(&buf);
                    cas.put_verified(out, buf)?;
                    Ok(DagNodeOutput {
                        output_blobs: vec![out],
                        metadata: Vec::new(),
                    })
                })
                .expect("simulated DAG succeeds")
        };

        let r1 = run_once(42);
        let r2 = run_once(42);

        assert_eq!(r1, r2);
        assert_eq!(r1.lost_outputs, 0);
        assert_eq!(r1.duplicated_outputs, 0);

        let mut cancelled_cluster = SimCluster::new(99, workers, SimFaultProfile::none());
        let cancel = ClusterCancelToken::new();
        cancel.cancel();
        let dag = DagSpec::new(vec![DagNode::new("x", BlobDigest::compute(b"t"))]);

        assert!(matches!(
            cancelled_cluster.execute_dag(&dag, &cancel, |_, _, _| Ok(DagNodeOutput::default())),
            Err(ClusterError::Cancelled)
        ));
    }
}
