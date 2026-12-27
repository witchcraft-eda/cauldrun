//! Machine-wide [`HardwareArbiter`] coordinating [`crate::scheduler::WorkScheduler`],
//! [`crate::sme2::Sme2Governor`], and time-sliced GPU compute queues around live
//! [`InteractiveLease`] tokens.
//!
//! When an interactive host application holds an active [`InteractiveLease`] (default
//! `150 ms` sliding TTL refreshed during low-latency interactive requests):
//! 1. **CPU Super-Core Reservation:** reserves `Super`-tier fast lanes exclusively for
//!    `JobPriority::Interactive` solves while capping `JobPriority::Batch` work to the
//!    remaining `Performance` + `Efficiency` lanes.
//! 2. **SME2 Interactive Permit Reservation:** reserves `>= 1` [`Sme2Governor`] permit
//!    (whenever `max_permits >= 2`) so interactive `SME2` kernels never queue behind batch
//!    sweeps, while preserving the strict machine-wide `K_sme2*` concurrency bound.
//! 3. **Time-Sliced `<= 2.0 ms` Metal Compute Queue:** partitions background `Batch` Metal
//!    compute passes into `<= 2.0 ms` command-buffer slices with brief cooperative pacing
//!    so `120 Hz` (`8.33 ms`) interactive rendering budgets suffer zero GPU starvation.
//!
//! When **no** [`InteractiveLease`] is active (`FullThroughputBatch` mode), the arbiter
//! grants `100%` of CPU lanes, `100%` of `K_sme2*` permits, and unchunked single-encoder
//! Metal command buffers to batch workloads.
#![forbid(unsafe_code)]

use crate::policy::SchedulerPolicy;
use crate::scheduler::{CachePadded, JobPriority};
use crate::shm::ShmArbiter;
use crate::sme2::Sme2Governor;
use crate::thermal::{ThermalState, detect_thermal_state};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

/// Desktop workstation foreground / discrete-GPU contention state reported to [`HardwareArbiter`].
///
/// Enables background batch sweeps on shared developer workstations (e.g. Windows Zen 5 +
/// RX 9070 XT or macOS desktops) to yield discrete GPU compute immediately when interactive 3D
/// or fullscreen UI workloads run.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DesktopGpuYieldState {
    /// Workstation GPU is idle or lightly used; background batch GPU dispatches run at full rate.
    #[default]
    Available,
    /// Interactive foreground 3D/compositor workload is active; background batch GPU dispatches
    /// yield or use tight `<= 1.0 ms` time slices.
    InteractiveForeground,
    /// Fullscreen exclusive / heavy rendering workload is active; background batch discrete GPU
    /// dispatches must yield completely (or stay `<= 500 µs` on shared UMA).
    FullscreenExclusive,
}

impl DesktopGpuYieldState {
    /// Stable lowercase identifier for diagnostics and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::InteractiveForeground => "interactive_foreground",
            Self::FullscreenExclusive => "fullscreen_exclusive",
        }
    }

    /// Return `true` when background batch jobs should yield discrete GPU work.
    #[inline]
    pub const fn is_yielding(self) -> bool {
        !matches!(self, Self::Available)
    }

    #[inline]
    const fn to_u8(self) -> u8 {
        match self {
            Self::Available => 1,
            Self::InteractiveForeground => 2,
            Self::FullscreenExclusive => 3,
        }
    }

    #[inline]
    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Available),
            2 => Some(Self::InteractiveForeground),
            3 => Some(Self::FullscreenExclusive),
            _ => None,
        }
    }
}

const DESKTOP_PROBE_NONE: u8 = 0;
const DESKTOP_PROBE_DEFAULT_OS: u8 = 1;
const DESKTOP_PROBE_CUSTOM: u8 = 2;

static DESKTOP_GPU_YIELD_PROBE_KIND: AtomicU8 = AtomicU8::new(DESKTOP_PROBE_NONE);
static DESKTOP_GPU_YIELD_PROBE: RwLock<Option<fn() -> DesktopGpuYieldState>> = RwLock::new(None);

/// Register an optional OS/host foreground GPU contention probe (for example Windows DXGI/DWM
/// or compositor hooks) queried by [`HardwareArbiter::global`] when no explicit override is active.
pub fn register_desktop_gpu_yield_probe(probe: fn() -> DesktopGpuYieldState) {
    let mut guard = DESKTOP_GPU_YIELD_PROBE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Some(probe);
    let kind = if std::ptr::fn_addr_eq(
        probe,
        crate::idle::default_os_gpu_yield_probe as fn() -> DesktopGpuYieldState,
    ) {
        DESKTOP_PROBE_DEFAULT_OS
    } else {
        DESKTOP_PROBE_CUSTOM
    };
    DESKTOP_GPU_YIELD_PROBE_KIND.store(kind, Ordering::Release);
}

#[inline]
fn probe_desktop_gpu_yield() -> DesktopGpuYieldState {
    match DESKTOP_GPU_YIELD_PROBE_KIND.load(Ordering::Acquire) {
        DESKTOP_PROBE_NONE => DesktopGpuYieldState::Available,
        DESKTOP_PROBE_DEFAULT_OS => crate::idle::default_os_gpu_yield_probe(),
        _ => {
            let guard = DESKTOP_GPU_YIELD_PROBE
                .read()
                .unwrap_or_else(|e| e.into_inner());
            guard.map_or(DesktopGpuYieldState::Available, |f| f())
        }
    }
}

/// Default sliding TTL for an interactive activity lease (`150 ms`).
pub const DEFAULT_INTERACTIVE_LEASE_TTL_MS: u64 = 150;

/// Default maximum Metal GPU command-buffer slice duration for background batch jobs
/// while an [`InteractiveLease`] is active (`2.0 ms` = `2,000 µs`).
pub const DEFAULT_METAL_SLICE_BUDGET_US: u64 = 2_000;

/// Default inter-slice cooperative pacing delay (`150 µs`) between background Metal slices
/// while an [`InteractiveLease`] is active so interactive GPU work takes immediate priority.
pub const DEFAULT_METAL_SLICE_PACE_US: u64 = 150;

/// Operating mode of the machine-wide [`HardwareArbiter`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArbiterMode {
    /// At least one active [`InteractiveLease`] is held: reserve Super cores, `>= 1` SME2 permit,
    /// and time-slice background Metal compute to `<= 2.0 ms`.
    InteractiveReserved,
    /// No active [`InteractiveLease`]: grant `100%` CPU, `K_sme2*` permits, and unchunked Metal
    /// single-encoder dispatches to background batch jobs.
    FullThroughputBatch,
}

impl ArbiterMode {
    /// Return the stable snake-case name used in machine-readable reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InteractiveReserved => "interactive_reserved",
            Self::FullThroughputBatch => "full_throughput_batch",
        }
    }
}

/// Snapshot of one active interactive activity lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteractiveLease {
    /// Identifier used to refresh or release this lease.
    pub client_id: String,
    /// Lifetime in milliseconds after each refresh.
    pub ttl_ms: u64,
    /// Milliseconds left at capture time, rounded up.
    pub remaining_ms: u64,
}

/// Snapshot of [`HardwareArbiter`] state and runtime telemetry counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArbiterStatsSnapshot {
    /// Resource policy selected by the current lease state.
    pub mode: ArbiterMode,
    /// Number of clients with an unexpired lease.
    pub active_interactive_leases: usize,
    /// Milliseconds until the last current lease expires, or zero when idle.
    pub interactive_lease_remaining_ms: u64,
    /// Total lease acquisitions and refreshes.
    pub interactive_lease_pulses: u64,
    /// Fast CPU lanes configured before reservations, including the driver.
    pub total_fast_lanes: usize,
    /// Fast lanes reserved for interactive work.
    pub reserved_super_lanes: usize,
    /// Fast lanes a batch job may use, including its driver.
    pub batch_fast_lane_cap: usize,
    /// Configured efficiency lanes, including workers that have yet to start.
    pub efficiency_lanes: usize,
    /// Maximum concurrent SME2 streams.
    pub sme2_max_permits: usize,
    /// SME2 permits set aside for interactive work.
    pub sme2_reserved_interactive: usize,
    /// Unallocated SME2 permits, including any reserved for interactive work.
    pub sme2_available_permits: usize,
    /// Target duration of a batch Metal slice in microseconds, or zero if uncapped.
    pub metal_slice_budget_us: u64,
    /// Number of time-sliced Metal command buffers recorded.
    pub metal_slices_executed: u64,
    /// Number of Metal submissions recorded without time slicing.
    pub metal_unchunked_dispatches: u64,
    /// Longest recorded Metal slice in microseconds.
    pub metal_slice_max_us: u64,
    /// Batch dispatches subject to a CPU reservation.
    pub batch_lane_caps_applied: u64,
    /// Batch permit attempts that respected an interactive SME2 reservation.
    pub batch_sme2_reservations_enforced: u64,
    /// Current effective thermal pressure state observed by the arbiter.
    pub thermal_state: ThermalState,
    /// Current desktop workstation foreground GPU yield state observed by the arbiter.
    pub desktop_gpu_yield_state: DesktopGpuYieldState,
    /// Count of batch discrete-GPU yield checks that advised yielding to desktop foreground work.
    pub desktop_gpu_yields_enforced: u64,
}

static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_monotonic_ns() -> u64 {
    let base = MONO_EPOCH.get_or_init(Instant::now);
    base.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

#[derive(Clone, Copy, Debug)]
struct LeaseEntry {
    expires_ns: u64,
    ttl_ms: u64,
}

#[derive(Debug)]
enum GovernorBinding {
    Global,
    Local(OnceLock<Weak<Sme2Governor>>),
}

#[derive(Debug)]
enum ShmArbiterBinding {
    Disabled,
    Global,
    Local(Arc<ShmArbiter>),
}

/// Snapshot of [`HardwareArbiter`] `JobPriority::Batch` lane limits captured once per dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchDispatchLimits {
    /// Whether an [`InteractiveLease`] is currently active (locally or on [`ShmArbiter`]).
    pub lease_active: bool,
    /// Number of `Super`-tier fast lanes reserved exclusively for `JobPriority::Interactive`.
    pub reserved_super_lanes: usize,
    /// Maximum `FastPool` lanes permitted for batch work (including the driver).
    pub fast_lane_cap: usize,
    /// Effective `FastPool`-only lane cap when constrained by an interactive lease or thermals.
    pub effective_fast_lane_cap: Option<usize>,
    /// Effective combined (`FastPool + Efficiency`) lane cap when constrained by lease or thermals.
    pub effective_total_lane_cap: Option<usize>,
}

impl BatchDispatchLimits {
    /// Select the effective lane cap matching `fast_cores_only`.
    #[inline]
    pub const fn effective_lane_cap(self, fast_cores_only: bool) -> Option<usize> {
        if fast_cores_only {
            self.effective_fast_lane_cap
        } else {
            self.effective_total_lane_cap
        }
    }
}

#[inline]
fn compute_reserved_super_lanes(policy: &SchedulerPolicy) -> usize {
    if policy.fast_lanes <= 1 {
        return 0;
    }

    policy
        .super_lanes
        .max(1)
        .min(policy.fast_lanes.saturating_sub(1))
}

/// Process-wide (or test-isolated) hardware arbiter unifying CPU `Super`/`Perf`/`Eff`
/// lane reservation, `Sme2Governor` interactive permit reservation, and `<= 2.0 ms`
/// time-sliced `Metal` GPU compute scheduling.
#[derive(Debug)]
pub struct HardwareArbiter {
    policy: SchedulerPolicy,
    reserved_super_cap: usize,
    governor: GovernorBinding,
    shm: ShmArbiterBinding,
    metal_slice_budget_us: AtomicU64,
    metal_slice_pace_us: AtomicU64,
    /// Lock-free fast-path maximum expiry timestamp (nanoseconds since `MONO_EPOCH`).
    /// When `now_monotonic_ns() < max_lease_expiry_ns`, at least one [`InteractiveLease`] is live.
    max_lease_expiry_ns: CachePadded<AtomicU64>,
    /// Cached `Super`-tier reserved lane count maintained atomically across lease transitions.
    reserved_super_lanes: CachePadded<AtomicUsize>,
    active_lease_count: CachePadded<AtomicUsize>,
    leases: Mutex<BTreeMap<String, LeaseEntry>>,
    lease_pulses: CachePadded<AtomicU64>,
    metal_slices_executed: CachePadded<AtomicU64>,
    metal_unchunked_dispatches: CachePadded<AtomicU64>,
    metal_slice_max_us: CachePadded<AtomicU64>,
    batch_lane_caps_applied: CachePadded<AtomicU64>,
    batch_sme2_reservations_enforced: CachePadded<AtomicU64>,
    thermal_override: AtomicU8,
    thermal_throttling_enabled: AtomicBool,
    desktop_gpu_yield_override: AtomicU8,
    desktop_gpu_yield_expiry_ns: CachePadded<AtomicU64>,
    desktop_gpu_yield_probe_enabled: AtomicBool,
    desktop_gpu_yields_enforced: CachePadded<AtomicU64>,
}

static GLOBAL_HARDWARE_ARBITER: OnceLock<HardwareArbiter> = OnceLock::new();
static GLOBAL_HARDWARE_ARBITER_REGISTERED: OnceLock<&'static HardwareArbiter> = OnceLock::new();

impl cauldrun_core::accelerator::DeviceScheduler for HardwareArbiter {
    fn priority(&self) -> JobPriority {
        crate::current_ambient_priority().unwrap_or_default()
    }
    fn slice_budget(&self, priority: JobPriority) -> Option<Duration> {
        self.metal_slice_budget(priority)
    }
    fn record_unchunked(&self) {
        self.record_metal_unchunked()
    }
    fn record_slice(&self, elapsed_us: u64) {
        self.record_metal_slice(elapsed_us)
    }
    fn pace(&self, priority: JobPriority, elapsed: Duration) {
        self.pace_between_metal_slices(priority, elapsed)
    }
    fn in_parallel_scope(&self) -> bool {
        crate::is_in_parallel_scope()
    }
    fn try_yield(&self) -> bool {
        crate::try_yield_one_pending_task()
    }
}

impl HardwareArbiter {
    /// Return the process-wide singleton [`HardwareArbiter`] configured from the host's
    /// empirical [`SchedulerPolicy`].
    #[inline]
    pub fn global() -> &'static Self {
        GLOBAL_HARDWARE_ARBITER_REGISTERED.get_or_init(|| {
            let host = GLOBAL_HARDWARE_ARBITER.get_or_init(|| {
                Self::new_inner(
                    SchedulerPolicy::default_for_host().clone(),
                    GovernorBinding::Global,
                    ShmArbiterBinding::Global,
                    true,
                )
            });
            cauldrun_core::accelerator::register_device_scheduler(host);
            host
        })
    }

    /// Construct an isolated [`HardwareArbiter`] for deterministic unit & stress testing
    /// without touching any process-wide singleton or shared-memory page.
    pub fn with_policy(policy: SchedulerPolicy) -> Self {
        Self::new_inner(
            policy,
            GovernorBinding::Local(OnceLock::new()),
            ShmArbiterBinding::Disabled,
            false,
        )
    }

    /// Construct an isolated [`HardwareArbiter`] bound to a specific [`ShmArbiter`] page for
    /// cross-process polite-yielding coordination or multi-process integration tests.
    pub fn with_policy_and_shm(policy: SchedulerPolicy, shm: Arc<ShmArbiter>) -> Self {
        Self::new_inner(
            policy,
            GovernorBinding::Local(OnceLock::new()),
            ShmArbiterBinding::Local(shm),
            false,
        )
    }

    /// Return the bound [`ShmArbiter`] if cross-process shared-memory coordination is enabled.
    #[inline]
    pub fn shm_arbiter(&self) -> Option<&ShmArbiter> {
        match &self.shm {
            ShmArbiterBinding::Disabled => None,
            ShmArbiterBinding::Global => {
                let global = ShmArbiter::global();
                global.is_enabled().then_some(global)
            }
            ShmArbiterBinding::Local(shm) => shm.is_enabled().then_some(shm.as_ref()),
        }
    }

    pub(crate) fn attach_governor(&self, governor: Weak<Sme2Governor>) {
        if let GovernorBinding::Local(slot) = &self.governor {
            let _ = slot.set(governor);
        }
    }

    fn new_inner(
        policy: SchedulerPolicy,
        governor: GovernorBinding,
        shm: ShmArbiterBinding,
        thermal_throttling_enabled: bool,
    ) -> Self {
        let reserved_super_cap = compute_reserved_super_lanes(&policy);

        Self {
            policy,
            reserved_super_cap,
            governor,
            shm,
            metal_slice_budget_us: AtomicU64::new(DEFAULT_METAL_SLICE_BUDGET_US),
            metal_slice_pace_us: AtomicU64::new(DEFAULT_METAL_SLICE_PACE_US),
            max_lease_expiry_ns: CachePadded::new(AtomicU64::new(0)),
            reserved_super_lanes: CachePadded::new(AtomicUsize::new(0)),
            active_lease_count: CachePadded::new(AtomicUsize::new(0)),
            leases: Mutex::new(BTreeMap::new()),
            lease_pulses: CachePadded::new(AtomicU64::new(0)),
            metal_slices_executed: CachePadded::new(AtomicU64::new(0)),
            metal_unchunked_dispatches: CachePadded::new(AtomicU64::new(0)),
            metal_slice_max_us: CachePadded::new(AtomicU64::new(0)),
            batch_lane_caps_applied: CachePadded::new(AtomicU64::new(0)),
            batch_sme2_reservations_enforced: CachePadded::new(AtomicU64::new(0)),
            thermal_override: AtomicU8::new(0),
            thermal_throttling_enabled: AtomicBool::new(thermal_throttling_enabled),
            desktop_gpu_yield_override: AtomicU8::new(0),
            desktop_gpu_yield_expiry_ns: CachePadded::new(AtomicU64::new(0)),
            desktop_gpu_yield_probe_enabled: AtomicBool::new(thermal_throttling_enabled),
            desktop_gpu_yields_enforced: CachePadded::new(AtomicU64::new(0)),
        }
    }

    /// Explicitly override the desktop workstation GPU yield state (pass `None` to restore
    /// live probe / sliding-TTL behavior).
    #[inline]
    pub fn set_desktop_gpu_yield(&self, state: Option<DesktopGpuYieldState>) {
        let encoded = state.map_or(0, DesktopGpuYieldState::to_u8);
        self.desktop_gpu_yield_override
            .store(encoded, Ordering::Release);

        if state.is_some_and(DesktopGpuYieldState::is_yielding)
            && let Some(shm) = self.shm_arbiter()
        {
            shm.bump_gpu_yield_epoch();
        }
    }

    /// Pulse a sliding-TTL desktop GPU yield window (`InteractiveForeground`) for `ttl`.
    pub fn pulse_desktop_gpu_yield(&self, ttl: Duration) {
        let ttl_dur = if ttl.is_zero() {
            Duration::from_millis(DEFAULT_INTERACTIVE_LEASE_TTL_MS)
        } else {
            ttl
        };
        let expires_ns =
            now_monotonic_ns().saturating_add(ttl_dur.as_nanos().min(u64::MAX as u128) as u64);
        self.desktop_gpu_yield_expiry_ns
            .fetch_max(expires_ns, Ordering::AcqRel);

        if let Some(shm) = self.shm_arbiter() {
            shm.bump_gpu_yield_epoch();
        }
    }

    /// Acquire an RAII [`DesktopGpuYieldGuard`] that holds `state` active until dropped.
    pub fn acquire_desktop_gpu_yield(
        &self,
        state: DesktopGpuYieldState,
    ) -> DesktopGpuYieldGuard<'_> {
        let prev = self
            .desktop_gpu_yield_override
            .swap(state.to_u8(), Ordering::AcqRel);
        DesktopGpuYieldGuard {
            arbiter: self,
            previous_override: prev,
        }
    }

    /// Lock-free query of the current [`DesktopGpuYieldState`].
    #[inline]
    pub fn desktop_gpu_yield_state(&self) -> DesktopGpuYieldState {
        let raw = self.desktop_gpu_yield_override.load(Ordering::Acquire);
        if let Some(overridden) = DesktopGpuYieldState::from_u8(raw) {
            return overridden;
        }

        let expiry = self.desktop_gpu_yield_expiry_ns.load(Ordering::Acquire);
        if expiry != 0 {
            if now_monotonic_ns() < expiry {
                return DesktopGpuYieldState::InteractiveForeground;
            }
            let _ = self.desktop_gpu_yield_expiry_ns.compare_exchange(
                expiry,
                0,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }

        if self.desktop_gpu_yield_probe_enabled.load(Ordering::Acquire) {
            probe_desktop_gpu_yield()
        } else {
            DesktopGpuYieldState::Available
        }
    }

    /// Enable or disable live desktop GPU yield probing on this arbiter.
    #[inline]
    pub fn set_desktop_gpu_yield_probe_enabled(&self, enabled: bool) {
        self.desktop_gpu_yield_probe_enabled
            .store(enabled, Ordering::Release);
    }

    /// Return `true` if live desktop GPU yield probing is enabled on this arbiter.
    #[inline]
    pub fn desktop_gpu_yield_probe_enabled(&self) -> bool {
        self.desktop_gpu_yield_probe_enabled.load(Ordering::Acquire)
    }

    /// Register the built-in OS interactive-idle and discrete-GPU utilization probe
    /// ([`crate::idle::default_os_gpu_yield_probe`]) with [`register_desktop_gpu_yield_probe`].
    pub fn install_os_gpu_yield_probe() {
        register_desktop_gpu_yield_probe(crate::idle::default_os_gpu_yield_probe);
    }

    /// Sample live OS interactive-idle, discrete-GPU busy, RAPL power-limit, and thermal
    /// telemetry using [`crate::idle::DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD`].
    pub fn host_idle_telemetry(&self) -> crate::idle::HostIdleTelemetry {
        crate::idle::sample_host_idle_telemetry(
            crate::idle::DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD,
        )
    }

    /// Return `true` when a background compute worker should yield a shared discrete GPU
    /// (for example a workstation RX 9070 XT) to foreground interactive desktop/3D workloads.
    ///
    /// Always returns `false` for `JobPriority::Interactive`.
    #[inline]
    pub fn should_yield_discrete_gpu(&self, priority: JobPriority) -> bool {
        if priority == JobPriority::Interactive {
            return false;
        }

        let yield_now = self.desktop_gpu_yield_state().is_yielding()
            || matches!(self.thermal_state(), ThermalState::Critical);
        if yield_now {
            self.desktop_gpu_yields_enforced
                .fetch_add(1, Ordering::Relaxed);
        }
        yield_now
    }

    /// Enable or disable live OS thermal-state probing for background batch throttling.
    #[inline]
    pub fn set_thermal_throttling_enabled(&self, enabled: bool) {
        self.thermal_throttling_enabled
            .store(enabled, Ordering::Release);
    }

    /// Return `true` if live OS thermal-state throttling is enabled on this arbiter.
    #[inline]
    pub fn thermal_throttling_enabled(&self) -> bool {
        self.thermal_throttling_enabled.load(Ordering::Acquire)
    }

    /// Override the thermal state observed by this arbiter (useful for deterministic testing or
    /// host-driven power-management hints). Pass `None` to restore live OS probing.
    #[inline]
    pub fn set_thermal_override(&self, state: Option<ThermalState>) {
        let encoded = state.map_or(0, ThermalState::to_u8);
        self.thermal_override.store(encoded, Ordering::Release);
    }

    /// Current effective [`ThermalState`] governing background batch duty-cycle scaling.
    #[inline]
    pub fn thermal_state(&self) -> ThermalState {
        let raw = self.thermal_override.load(Ordering::Acquire);
        if let Some(overridden) = ThermalState::from_u8(raw) {
            return overridden;
        }

        if self.thermal_throttling_enabled.load(Ordering::Acquire) {
            detect_thermal_state()
        } else {
            ThermalState::Nominal
        }
    }

    /// Underlying [`SchedulerPolicy`] bound to this arbiter.
    #[inline]
    pub fn policy(&self) -> &SchedulerPolicy {
        &self.policy
    }

    /// Configure the background Metal compute slice budget while an [`InteractiveLease`] is active.
    /// Values are clamped to `[250 µs, 2,000 µs]` to guarantee `<= 2.0 ms` frame-safe slicing.
    pub fn set_metal_slice_budget(&self, budget: Duration) {
        let us = (budget.as_micros() as u64).clamp(250, DEFAULT_METAL_SLICE_BUDGET_US);
        self.metal_slice_budget_us.store(us, Ordering::Relaxed);
    }

    /// Configure the cooperative inter-slice pacing duration between background Metal slices.
    pub fn set_metal_slice_pace(&self, pace: Duration) {
        let us = (pace.as_micros() as u64).min(1_000);
        self.metal_slice_pace_us.store(us, Ordering::Relaxed);
    }

    /// Pulse (or create/refresh) a sliding [`InteractiveLease`] for `client_id`.
    ///
    /// If `ttl` is zero, [`DEFAULT_INTERACTIVE_LEASE_TTL_MS`] (`150 ms`) is used.
    pub fn pulse_interactive_lease(
        &self,
        client_id: impl Into<String>,
        ttl: Duration,
    ) -> InteractiveLease {
        let client_id = client_id.into();
        let ttl_dur = if ttl.is_zero() {
            Duration::from_millis(DEFAULT_INTERACTIVE_LEASE_TTL_MS)
        } else {
            ttl
        };
        let ttl_ms = ttl_dur.as_millis().clamp(1, u64::MAX as u128) as u64;
        let now = now_monotonic_ns();
        let expires_ns = now.saturating_add(ttl_dur.as_nanos().min(u64::MAX as u128) as u64);

        let mut guard = self
            .leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|_, v| v.expires_ns > now);
        guard.insert(client_id.clone(), LeaseEntry { expires_ns, ttl_ms });
        let max_exp = guard.values().map(|v| v.expires_ns).max().unwrap_or(0);
        let count = guard.len();
        self.max_lease_expiry_ns.swap(max_exp, Ordering::AcqRel);
        self.reserved_super_lanes.store(
            if count > 0 {
                self.reserved_super_cap
            } else {
                0
            },
            Ordering::Release,
        );
        self.active_lease_count.store(count, Ordering::Release);
        self.lease_pulses.fetch_add(1, Ordering::Relaxed);
        if let Some(shm) = self.shm_arbiter() {
            shm.extend_interactive_lease(ttl_dur);
        }
        cauldrun_core::trace::record_instant(
            cauldrun_core::trace::TraceEventKind::InteractiveLeaseStart,
            count as u32,
            ttl_ms,
        );

        InteractiveLease {
            client_id,
            ttl_ms,
            remaining_ms: ttl_ms,
        }
    }

    /// Explicitly release a previously pulsed [`InteractiveLease`] for `client_id`.
    ///
    /// Returns `true` if a live lease for `client_id` was removed. If no other active leases
    /// remain, wakes any parked `Sme2Governor` batch waiters immediately.
    pub fn release_interactive_lease(&self, client_id: &str) -> bool {
        let now = now_monotonic_ns();
        let mut guard = self
            .leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let removed = guard.remove(client_id).is_some();
        guard.retain(|_, v| v.expires_ns > now);
        let max_exp = guard.values().map(|v| v.expires_ns).max().unwrap_or(0);
        let count = guard.len();
        self.max_lease_expiry_ns.swap(max_exp, Ordering::AcqRel);
        self.reserved_super_lanes.store(
            if count > 0 {
                self.reserved_super_cap
            } else {
                0
            },
            Ordering::Release,
        );
        self.active_lease_count.store(count, Ordering::Release);
        drop(guard);

        if removed {
            cauldrun_core::trace::record_instant(
                cauldrun_core::trace::TraceEventKind::InteractiveLeaseEnd,
                count as u32,
                0,
            );
        }

        if count == 0 {
            if let Some(shm) = self.shm_arbiter() {
                shm.clear_interactive_lease();
            }
            self.notify_governor_waiters();
        }
        removed
    }

    fn notify_governor_waiters(&self) {
        match &self.governor {
            GovernorBinding::Global => Sme2Governor::notify_global_if_initialized(),
            GovernorBinding::Local(slot) => {
                if let Some(gov) = slot.get().and_then(Weak::upgrade) {
                    gov.notify_all_waiters();
                }
            }
        }
    }

    #[cold]
    fn clear_expired_fast_path(&self, expired_max_ns: u64, notify_governor: bool) -> bool {
        let cleared = self
            .max_lease_expiry_ns
            .compare_exchange(expired_max_ns, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok();

        if cleared {
            if let Ok(guard) = self.leases.try_lock() {
                if self.max_lease_expiry_ns.load(Ordering::Acquire) == 0 {
                    self.reserved_super_lanes.store(0, Ordering::Release);
                }
                drop(guard);
            }

            if notify_governor {
                self.notify_governor_waiters();
            }
        }

        cleared
    }

    /// Lock-free lease check that clears an expired fast-path timestamp without calling back into
    /// [`Sme2Governor::notify_all_waiters`]. Returns `(is_active, just_cleared_expired_timestamp)`.
    /// Used by [`Sme2Governor`] while holding its turnstile mutex to avoid re-entrant locking.
    #[inline]
    pub(crate) fn is_interactive_lease_active_no_notify(&self) -> (bool, bool) {
        let max_exp = self.max_lease_expiry_ns.load(Ordering::Acquire);
        if max_exp == 0 {
            let remote = self
                .shm_arbiter()
                .is_some_and(ShmArbiter::is_interactive_active);
            return (remote, false);
        }

        if now_monotonic_ns() < max_exp {
            (true, false)
        } else {
            let cleared = self.clear_expired_fast_path(max_exp, false);
            let remote = self
                .shm_arbiter()
                .is_some_and(ShmArbiter::is_interactive_active);
            (remote, cleared)
        }
    }

    /// Acquire an RAII [`InteractiveLeaseGuard`] that pulses an [`InteractiveLease`] immediately
    /// and releases it automatically on `Drop`.
    pub fn acquire_interactive_lease(
        &self,
        client_id: impl Into<String>,
        ttl: Duration,
    ) -> InteractiveLeaseGuard<'_> {
        let cid = client_id.into();
        let ttl = if ttl.is_zero() {
            Duration::from_millis(DEFAULT_INTERACTIVE_LEASE_TTL_MS)
        } else {
            ttl
        };
        self.pulse_interactive_lease(cid.clone(), ttl);
        InteractiveLeaseGuard {
            arbiter: self,
            client_id: cid,
            ttl,
        }
    }

    /// Lock-free check whether any [`InteractiveLease`] is currently active (either locally in
    /// this process or published by a peer host on the per-user `4 KB` [`ShmArbiter`] page).
    #[inline]
    pub fn is_interactive_lease_active(&self) -> bool {
        let max_exp = self.max_lease_expiry_ns.load(Ordering::Acquire);
        if max_exp == 0 {
            return self
                .shm_arbiter()
                .is_some_and(ShmArbiter::is_interactive_active);
        }

        if now_monotonic_ns() < max_exp {
            true
        } else {
            let _ = self.clear_expired_fast_path(max_exp, true);
            self.shm_arbiter()
                .is_some_and(ShmArbiter::is_interactive_active)
        }
    }

    /// Remaining milliseconds on the longest-lived active [`InteractiveLease`] (`0` if unleased).
    #[inline]
    pub fn interactive_lease_remaining_ms(&self) -> u64 {
        let shm_remaining = self
            .shm_arbiter()
            .map_or(0, ShmArbiter::interactive_lease_remaining_ms);

        let max_exp = self.max_lease_expiry_ns.load(Ordering::Acquire);
        if max_exp == 0 {
            return shm_remaining;
        }

        let now = now_monotonic_ns();
        let local_remaining = if now >= max_exp {
            let _ = self.clear_expired_fast_path(max_exp, true);
            0
        } else {
            (max_exp - now).div_ceil(1_000_000)
        };

        local_remaining.max(shm_remaining)
    }

    /// Current operating mode (`InteractiveReserved` vs. `FullThroughputBatch`).
    #[inline]
    pub fn mode(&self) -> ArbiterMode {
        if self.is_interactive_lease_active() {
            ArbiterMode::InteractiveReserved
        } else {
            ArbiterMode::FullThroughputBatch
        }
    }

    /// List all currently active (non-expired) [`InteractiveLease`] tokens.
    pub fn active_interactive_leases(&self) -> Vec<InteractiveLease> {
        let now = now_monotonic_ns();
        let mut guard = self
            .leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|_, v| v.expires_ns > now);
        let max_exp = guard.values().map(|v| v.expires_ns).max().unwrap_or(0);
        let count = guard.len();
        self.max_lease_expiry_ns.swap(max_exp, Ordering::AcqRel);
        self.reserved_super_lanes.store(
            if count > 0 {
                self.reserved_super_cap
            } else {
                0
            },
            Ordering::Release,
        );
        self.active_lease_count.store(count, Ordering::Release);
        guard
            .iter()
            .map(|(cid, entry)| InteractiveLease {
                client_id: cid.clone(),
                ttl_ms: entry.ttl_ms,
                remaining_ms: entry.expires_ns.saturating_sub(now).div_ceil(1_000_000),
            })
            .collect()
    }

    /// Number of `Super`-tier fast lanes reserved exclusively for `JobPriority::Interactive`
    /// given `policy` (`0` when no [`InteractiveLease`] is active).
    #[inline]
    pub fn reserved_super_lanes_for(&self, policy: &SchedulerPolicy) -> usize {
        if policy.fast_lanes == self.policy.fast_lanes
            && policy.super_lanes == self.policy.super_lanes
        {
            return self.reserved_super_lanes();
        }

        if !self.is_interactive_lease_active() {
            return 0;
        }

        compute_reserved_super_lanes(policy)
    }

    /// Number of `Super`-tier fast lanes reserved for `Interactive` under this arbiter's policy.
    ///
    /// Reads the cached [`AtomicUsize`] reservation count directly on the unleased fast path
    /// without invoking monotonic clock syscalls.
    #[inline]
    pub fn reserved_super_lanes(&self) -> usize {
        if self.reserved_super_cap == 0 {
            return 0;
        }

        let cached = self.reserved_super_lanes.load(Ordering::Acquire);
        if cached == 0 {
            return if self
                .shm_arbiter()
                .is_some_and(ShmArbiter::is_interactive_active)
            {
                self.reserved_super_cap
            } else {
                0
            };
        }

        let max_exp = self.max_lease_expiry_ns.load(Ordering::Acquire);
        if max_exp != 0 {
            if now_monotonic_ns() < max_exp {
                return cached;
            }
            let _ = self.clear_expired_fast_path(max_exp, true);
        }

        if self
            .shm_arbiter()
            .is_some_and(ShmArbiter::is_interactive_active)
        {
            self.reserved_super_cap
        } else {
            0
        }
    }

    /// Capture a single consistent [`BatchDispatchLimits`] snapshot (interactive lease state,
    /// `Super`-core reservation, fast-lane cap, and thermal lane caps) for one `Batch` dispatch.
    #[inline]
    pub fn batch_dispatch_limits(&self, policy: &SchedulerPolicy) -> BatchDispatchLimits {
        let lease_active = self.is_interactive_lease_active();
        let reserved_super_lanes = if lease_active {
            compute_reserved_super_lanes(policy)
        } else {
            0
        };
        let fast_lane_cap = policy
            .fast_lanes
            .saturating_sub(reserved_super_lanes)
            .max(1);
        let thermal = self.thermal_state();

        if !lease_active && matches!(thermal, ThermalState::Nominal | ThermalState::Fair) {
            return BatchDispatchLimits {
                lease_active,
                reserved_super_lanes,
                fast_lane_cap,
                effective_fast_lane_cap: None,
                effective_total_lane_cap: None,
            };
        }

        let mut batch_fast = fast_lane_cap;
        let mut eff = if policy.use_ecores_for_coarse_batch {
            policy.efficiency_lanes
        } else {
            0
        };

        match thermal {
            ThermalState::Serious => {
                batch_fast = ((batch_fast * 3) / 4).max(1);
                if eff > 0 {
                    eff = (eff / 2).max(1);
                }
            }
            ThermalState::Critical => {
                batch_fast = (batch_fast / 2).max(1);
                eff = 0;
            }
            ThermalState::Nominal | ThermalState::Fair => {}
        }

        BatchDispatchLimits {
            lease_active,
            reserved_super_lanes,
            fast_lane_cap,
            effective_fast_lane_cap: Some(batch_fast),
            effective_total_lane_cap: Some(batch_fast.saturating_add(eff).max(1)),
        }
    }

    /// Maximum `FastPool` lanes permitted for `JobPriority::Batch` under `policy`.
    #[inline]
    pub fn batch_fast_lane_cap_for(&self, policy: &SchedulerPolicy) -> usize {
        let reserved = self.reserved_super_lanes_for(policy);
        policy.fast_lanes.saturating_sub(reserved).max(1)
    }

    /// Maximum `FastPool` lanes permitted for `JobPriority::Batch` under this arbiter's policy.
    #[inline]
    pub fn batch_fast_lane_cap(&self) -> usize {
        self.batch_fast_lane_cap_for(&self.policy)
    }

    /// Effective lane cap for a `WorkScheduler` job of `priority`, returning `None` when
    /// unconstrained (`Interactive`, or `Batch` in `FullThroughputBatch` mode under normal thermals).
    ///
    /// Under `ThermalState::Serious` or `ThermalState::Critical`, background `JobPriority::Batch`
    /// jobs shed E-core and fast-lane duty cycle while `JobPriority::Interactive` remains 100%
    /// unconstrained.
    #[inline]
    pub fn effective_lane_cap_for(
        &self,
        policy: &SchedulerPolicy,
        priority: JobPriority,
        fast_cores_only: bool,
    ) -> Option<usize> {
        if priority == JobPriority::Interactive {
            return None;
        }

        self.batch_dispatch_limits(policy)
            .effective_lane_cap(fast_cores_only)
    }

    /// Non-notifying variant of [`Self::sme2_reserved_for_limit`] safe to call while holding
    /// [`Sme2Governor`]'s turnstile lock. Returns `(reserved_permits, just_cleared_expired_lease)`.
    #[inline]
    pub(crate) fn sme2_reserved_for_limit_no_notify(&self, max_permits: usize) -> (usize, bool) {
        let (active, cleared) = self.is_interactive_lease_active_no_notify();
        if !active || max_permits < 2 {
            return (0, cleared);
        }
        ((max_permits / 3).max(1).min(max_permits - 1), false)
    }

    /// Number of `SME2` permits reserved exclusively for `JobPriority::Interactive` given a
    /// governor's `max_permits` (`K_sme2*`).
    ///
    /// Returns `>= 1` whenever an [`InteractiveLease`] is active and `max_permits >= 2`, and `0`
    /// when unleased (granting `100%` of `K_sme2*` to batch jobs).
    #[inline]
    pub fn sme2_reserved_for_limit(&self, max_permits: usize) -> usize {
        if !self.is_interactive_lease_active() || max_permits < 2 {
            return 0;
        }
        (max_permits / 3).max(1).min(max_permits - 1)
    }

    /// Number of `SME2` permits reserved exclusively for `Interactive` under this arbiter's policy.
    #[inline]
    pub fn sme2_reserved_for_interactive(&self) -> usize {
        self.sme2_reserved_for_limit(self.policy.max_concurrent_sme2)
    }

    /// Maximum Metal command-buffer slice duration for a compute submission of `priority`.
    ///
    /// - `JobPriority::Interactive` -> `None` (never throttled, single-encoder fast path).
    /// - `JobPriority::Batch` while [`InteractiveLease`] active -> `Some(<= 2.0 ms)`.
    /// - `JobPriority::Batch` under `ThermalState::Serious` / `Critical` -> `Some(<= 1.5 ms)` /
    ///   `Some(<= 750 µs)` even when unleased so sustained background GPU sweeps shed heat safely.
    /// - `JobPriority::Batch` while unleased and thermally nominal/fair -> `None`.
    #[inline]
    pub fn metal_slice_budget(&self, priority: JobPriority) -> Option<Duration> {
        if priority == JobPriority::Interactive {
            return None;
        }

        let configured_us = self
            .metal_slice_budget_us
            .load(Ordering::Relaxed)
            .clamp(250, DEFAULT_METAL_SLICE_BUDGET_US);

        let mut budget_us = self.is_interactive_lease_active().then_some(configured_us);

        match self.thermal_state() {
            ThermalState::Serious => {
                budget_us = Some(budget_us.map_or(1_500, |b| b.min(1_500)));
            }
            ThermalState::Critical => {
                budget_us = Some(budget_us.map_or(750, |b| b.min(750)));
            }
            ThermalState::Nominal | ThermalState::Fair => {}
        }

        match self.desktop_gpu_yield_state() {
            DesktopGpuYieldState::InteractiveForeground => {
                budget_us = Some(budget_us.map_or(1_000, |b| b.min(1_000)));
            }
            DesktopGpuYieldState::FullscreenExclusive => {
                budget_us = Some(budget_us.map_or(500, |b| b.min(500)));
            }
            DesktopGpuYieldState::Available => {}
        }

        budget_us.map(Duration::from_micros)
    }

    /// Recommended cooperative inter-slice pacing duration between background Metal slices.
    #[inline]
    pub fn metal_slice_pace(&self) -> Duration {
        Duration::from_micros(self.metal_slice_pace_us.load(Ordering::Relaxed))
    }

    /// Compute how many homogeneous batch GPU work items (e.g. batched nonlinear trials or
    /// AMG-PCG iterations) should be coalesced into one Metal command buffer for `priority`.
    ///
    /// When unleased or `Interactive`, returns `total_items` (one unchunked command buffer).
    /// When `Batch` and leased, caps each slice to fit comfortably within `<= 2.0 ms`.
    #[inline]
    pub fn metal_batch_stride(
        &self,
        total_items: usize,
        est_us_per_item: f64,
        priority: JobPriority,
    ) -> usize {
        if total_items <= 1 {
            return total_items;
        }
        let Some(budget) = self.metal_slice_budget(priority) else {
            return total_items;
        };
        let target_us = (budget.as_micros() as f64) * 0.75;
        let per_item = est_us_per_item.max(1.0);
        let stride = (target_us / per_item).floor() as usize;
        stride.clamp(1, total_items)
    }

    /// Cooperative inter-slice yield between background Metal slices while leased or thermally
    /// throttled so high-refresh interactive GPU rendering never stalls behind batch compute passes.
    #[inline]
    pub fn pace_between_metal_slices(&self, priority: JobPriority, slice_elapsed: Duration) {
        if priority == JobPriority::Interactive {
            return;
        }

        let thermal_pace_us = match self.thermal_state() {
            ThermalState::Serious => 250,
            ThermalState::Critical => 500,
            ThermalState::Nominal | ThermalState::Fair => 0,
        };
        let desktop_pace_us = match self.desktop_gpu_yield_state() {
            DesktopGpuYieldState::InteractiveForeground => 300,
            DesktopGpuYieldState::FullscreenExclusive => 750,
            DesktopGpuYieldState::Available => 0,
        };
        let extra_pace_us = thermal_pace_us.max(desktop_pace_us);

        if !self.is_interactive_lease_active() && extra_pace_us == 0 {
            return;
        }

        let pace = self
            .metal_slice_pace()
            .max(Duration::from_micros(extra_pace_us));

        if !pace.is_zero() && slice_elapsed >= Duration::from_micros(250) {
            std::thread::sleep(pace);
        } else {
            std::thread::yield_now();
        }
    }

    /// Record that a `WorkScheduler` batch dispatch had its fast-lane budget capped by this arbiter.
    #[inline]
    pub fn record_batch_lane_cap(&self) {
        self.batch_lane_caps_applied.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that a `Batch` SME2 permit attempt respected the interactive permit reservation.
    #[inline]
    pub fn record_batch_sme2_reservation(&self) {
        self.batch_sme2_reservations_enforced
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record execution of one time-sliced background Metal command buffer (duration in microseconds).
    #[inline]
    pub fn record_metal_slice(&self, elapsed_us: u64) {
        self.metal_slices_executed.fetch_add(1, Ordering::Relaxed);
        self.metal_slice_max_us
            .fetch_max(elapsed_us, Ordering::Relaxed);
    }

    /// Record execution of an unchunked single-encoder Metal command buffer.
    #[inline]
    pub fn record_metal_unchunked(&self) {
        self.metal_unchunked_dispatches
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Reset telemetry counters (useful for per-benchmark measurement phases).
    pub fn reset_telemetry(&self) {
        self.metal_slices_executed.store(0, Ordering::Relaxed);
        self.metal_unchunked_dispatches.store(0, Ordering::Relaxed);
        self.metal_slice_max_us.store(0, Ordering::Relaxed);
        self.batch_lane_caps_applied.store(0, Ordering::Relaxed);
        self.batch_sme2_reservations_enforced
            .store(0, Ordering::Relaxed);
        self.desktop_gpu_yields_enforced.store(0, Ordering::Relaxed);
    }

    /// Snapshot current mode, active leases, resource budgets, and telemetry counters.
    pub fn stats(&self) -> ArbiterStatsSnapshot {
        let mode = self.mode();
        let active_leases = if mode == ArbiterMode::InteractiveReserved {
            self.active_interactive_leases().len()
        } else {
            0
        };
        let remaining_ms = self.interactive_lease_remaining_ms();
        let (sme2_max, sme2_avail) = match &self.governor {
            GovernorBinding::Global => {
                let sme2_stats = Sme2Governor::global().stats();
                (sme2_stats.max_permits, sme2_stats.available_permits)
            }
            GovernorBinding::Local(slot) => match slot.get().and_then(Weak::upgrade) {
                Some(gov) => {
                    let sme2_stats = gov.stats();
                    (sme2_stats.max_permits, sme2_stats.available_permits)
                }
                None => (
                    self.policy.max_concurrent_sme2,
                    self.policy.max_concurrent_sme2,
                ),
            },
        };
        ArbiterStatsSnapshot {
            mode,
            active_interactive_leases: active_leases,
            interactive_lease_remaining_ms: remaining_ms,
            interactive_lease_pulses: self.lease_pulses.load(Ordering::Relaxed),
            total_fast_lanes: self.policy.fast_lanes,
            reserved_super_lanes: self.reserved_super_lanes(),
            batch_fast_lane_cap: self.batch_fast_lane_cap(),
            efficiency_lanes: self.policy.efficiency_lanes,
            sme2_max_permits: sme2_max,
            sme2_reserved_interactive: self.sme2_reserved_for_limit(sme2_max),
            sme2_available_permits: sme2_avail,
            metal_slice_budget_us: self
                .metal_slice_budget(JobPriority::Batch)
                .map(|d| d.as_micros() as u64)
                .unwrap_or(0),
            metal_slices_executed: self.metal_slices_executed.load(Ordering::Relaxed),
            metal_unchunked_dispatches: self.metal_unchunked_dispatches.load(Ordering::Relaxed),
            metal_slice_max_us: self.metal_slice_max_us.load(Ordering::Relaxed),
            batch_lane_caps_applied: self.batch_lane_caps_applied.load(Ordering::Relaxed),
            batch_sme2_reservations_enforced: self
                .batch_sme2_reservations_enforced
                .load(Ordering::Relaxed),
            thermal_state: self.thermal_state(),
            desktop_gpu_yield_state: self.desktop_gpu_yield_state(),
            desktop_gpu_yields_enforced: self.desktop_gpu_yields_enforced.load(Ordering::Relaxed),
        }
    }
}

/// RAII handle holding an active [`InteractiveLease`] on a [`HardwareArbiter`].
#[derive(Debug)]
pub struct InteractiveLeaseGuard<'a> {
    arbiter: &'a HardwareArbiter,
    client_id: String,
    ttl: Duration,
}

impl InteractiveLeaseGuard<'_> {
    /// Slide the lease expiration window forward by `self.ttl`.
    #[inline]
    pub fn refresh(&self) -> InteractiveLease {
        self.arbiter
            .pulse_interactive_lease(self.client_id.clone(), self.ttl)
    }

    /// Return the identifier for the lease held by this guard.
    #[inline]
    pub fn client_id(&self) -> &str {
        &self.client_id
    }
}

impl Drop for InteractiveLeaseGuard<'_> {
    fn drop(&mut self) {
        self.arbiter.release_interactive_lease(&self.client_id);
    }
}

/// RAII handle holding an explicit [`DesktopGpuYieldState`] on a [`HardwareArbiter`].
#[derive(Debug)]
pub struct DesktopGpuYieldGuard<'a> {
    arbiter: &'a HardwareArbiter,
    previous_override: u8,
}

impl Drop for DesktopGpuYieldGuard<'_> {
    fn drop(&mut self) {
        self.arbiter
            .desktop_gpu_yield_override
            .store(self.previous_override, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{HardwareTopology, PerfLevel, PerfTierKind};

    fn m6_policy() -> SchedulerPolicy {
        let topo = HardwareTopology::from_levels(
            "Apple M6",
            12,
            vec![
                PerfLevel {
                    index: 0,
                    name: "Super".into(),
                    kind: PerfTierKind::Super,
                    physical_cpus: 2,
                    logical_cpus: 2,
                    cpus_per_l2: 2,
                    l2_cache_bytes: 20 * 1024 * 1024,
                    l1d_cache_bytes: 128 * 1024,
                    l1i_cache_bytes: 192 * 1024,
                },
                PerfLevel {
                    index: 1,
                    name: "Performance".into(),
                    kind: PerfTierKind::Performance,
                    physical_cpus: 4,
                    logical_cpus: 4,
                    cpus_per_l2: 4,
                    l2_cache_bytes: 20 * 1024 * 1024,
                    l1d_cache_bytes: 64 * 1024,
                    l1i_cache_bytes: 128 * 1024,
                },
                PerfLevel {
                    index: 2,
                    name: "Efficiency".into(),
                    kind: PerfTierKind::Efficiency,
                    physical_cpus: 6,
                    logical_cpus: 6,
                    cpus_per_l2: 6,
                    l2_cache_bytes: 8 * 1024 * 1024,
                    l1d_cache_bytes: 96 * 1024,
                    l1i_cache_bytes: 160 * 1024,
                },
            ],
            true,
            true,
            true,
        );
        SchedulerPolicy::from_hardware_base(&topo)
    }

    #[test]
    fn interactive_lease_transitions_between_interactive_reserved_and_full_batch() {
        let arbiter = HardwareArbiter::with_policy(m6_policy());
        assert_eq!(arbiter.mode(), ArbiterMode::FullThroughputBatch);
        assert_eq!(arbiter.reserved_super_lanes(), 0);
        assert_eq!(arbiter.batch_fast_lane_cap(), 6);
        assert_eq!(arbiter.sme2_reserved_for_interactive(), 0);
        assert_eq!(arbiter.metal_slice_budget(JobPriority::Batch), None);
        assert_eq!(
            arbiter.metal_batch_stride(2048, 25.0, JobPriority::Batch),
            2048
        );

        {
            let guard = arbiter.acquire_interactive_lease(
                "interactive-client-1",
                Duration::from_millis(DEFAULT_INTERACTIVE_LEASE_TTL_MS),
            );
            assert!(arbiter.is_interactive_lease_active());
            assert!(arbiter.interactive_lease_remaining_ms() > 0);
            assert_eq!(arbiter.mode(), ArbiterMode::InteractiveReserved);
            assert_eq!(arbiter.reserved_super_lanes(), 2);
            assert_eq!(arbiter.batch_fast_lane_cap(), 4);
            assert_eq!(arbiter.sme2_reserved_for_interactive(), 1);
            assert_eq!(
                arbiter.effective_lane_cap_for(arbiter.policy(), JobPriority::Interactive, true),
                None
            );
            assert_eq!(
                arbiter.effective_lane_cap_for(arbiter.policy(), JobPriority::Batch, true),
                Some(4)
            );
            assert_eq!(
                arbiter.effective_lane_cap_for(arbiter.policy(), JobPriority::Batch, false),
                Some(10)
            );
            assert_eq!(arbiter.metal_slice_budget(JobPriority::Interactive), None);
            assert_eq!(
                arbiter.metal_slice_budget(JobPriority::Batch),
                Some(Duration::from_micros(DEFAULT_METAL_SLICE_BUDGET_US))
            );
            let stride = arbiter.metal_batch_stride(2048, 25.0, JobPriority::Batch);
            assert!(
                stride > 0 && stride <= 60,
                "expected <= 1.5ms stride, got {stride}"
            );
            let refreshed = guard.refresh();
            assert_eq!(refreshed.ttl_ms, 150);
            let st = arbiter.stats();
            assert_eq!(st.active_interactive_leases, 1);
            assert!(st.interactive_lease_remaining_ms > 0);
            assert!(st.interactive_lease_pulses >= 2);
        }

        assert!(!arbiter.is_interactive_lease_active());
        assert_eq!(arbiter.mode(), ArbiterMode::FullThroughputBatch);
        assert_eq!(arbiter.reserved_super_lanes(), 0);
        assert_eq!(arbiter.sme2_reserved_for_interactive(), 0);
        assert_eq!(arbiter.metal_slice_budget(JobPriority::Batch), None);
        assert_eq!(
            arbiter.metal_batch_stride(2048, 25.0, JobPriority::Batch),
            2048
        );
    }

    #[test]
    fn multi_client_leases_and_natural_ttl_expiry() {
        let arbiter = HardwareArbiter::with_policy(m6_policy());
        arbiter.pulse_interactive_lease("client-a", Duration::from_millis(25));
        arbiter.pulse_interactive_lease("client-b", Duration::from_millis(120));
        assert_eq!(arbiter.active_interactive_leases().len(), 2);
        assert!(arbiter.release_interactive_lease("client-a"));
        assert_eq!(arbiter.mode(), ArbiterMode::InteractiveReserved);
        assert_eq!(arbiter.active_interactive_leases().len(), 1);

        assert!(arbiter.release_interactive_lease("client-b"));
        assert_eq!(arbiter.mode(), ArbiterMode::FullThroughputBatch);

        arbiter.pulse_interactive_lease("client-c", Duration::from_millis(25));
        assert_eq!(arbiter.mode(), ArbiterMode::InteractiveReserved);
        assert_ne!(arbiter.max_lease_expiry_ns.load(Ordering::Acquire), 0);
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(arbiter.mode(), ArbiterMode::FullThroughputBatch);
        assert_eq!(
            arbiter.max_lease_expiry_ns.load(Ordering::Acquire),
            0,
            "expired lease fast-path timestamp should reset to 0 lazily"
        );
        assert!(arbiter.active_interactive_leases().is_empty());
    }

    #[test]
    fn natural_ttl_expiry_lazily_wakes_bound_governor_batch_waiter() {
        let mut policy = m6_policy();
        policy.fast_lanes = 2;
        policy.efficiency_lanes = 0;
        policy.max_concurrent_sme2 = 2;
        let sched = crate::WorkScheduler::with_policy(policy);
        let arbiter = sched.arbiter();
        let gov = sched.sme2_governor();

        arbiter.pulse_interactive_lease("ttl-client", Duration::from_millis(20));
        // Hold 1 of 2 permits so `available == 1 == reserved` blocks Batch until lease expires.
        let _held = gov
            .try_acquire_for(JobPriority::Interactive)
            .expect("interactive permit");

        std::thread::scope(|s| {
            let (tx_done, rx_done) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _p = gov.acquire_or_yield_for(JobPriority::Batch);
                tx_done.send(()).unwrap();
            });

            std::thread::sleep(Duration::from_millis(30));

            assert!(!arbiter.is_interactive_lease_active());
            assert_eq!(arbiter.max_lease_expiry_ns.load(Ordering::Acquire), 0);
            rx_done
                .recv_timeout(Duration::from_secs(1))
                .expect("batch waiter should wake once expired lease clears");
        });
    }

    #[test]
    fn cached_reserved_super_lanes_and_batch_dispatch_limits_track_leases_and_thermals() {
        let policy = m6_policy();
        let arbiter = HardwareArbiter::with_policy(policy.clone());

        assert_eq!(arbiter.reserved_super_lanes.load(Ordering::Acquire), 0);
        let unleased = arbiter.batch_dispatch_limits(&policy);
        assert!(!unleased.lease_active);
        assert_eq!(unleased.reserved_super_lanes, 0);
        assert_eq!(unleased.fast_lane_cap, 6);
        assert_eq!(unleased.effective_lane_cap(true), None);
        assert_eq!(unleased.effective_lane_cap(false), None);

        {
            let _guard = arbiter.acquire_interactive_lease("ui-cache", Duration::from_millis(200));

            assert_eq!(arbiter.reserved_super_lanes.load(Ordering::Acquire), 2);
            assert_eq!(arbiter.reserved_super_lanes(), 2);

            let leased = arbiter.batch_dispatch_limits(&policy);
            assert!(leased.lease_active);
            assert_eq!(leased.reserved_super_lanes, 2);
            assert_eq!(leased.fast_lane_cap, 4);
            assert_eq!(leased.effective_lane_cap(true), Some(4));
            assert_eq!(leased.effective_lane_cap(false), Some(10));

            arbiter.set_thermal_override(Some(ThermalState::Critical));
            let leased_crit = arbiter.batch_dispatch_limits(&policy);
            assert!(leased_crit.lease_active);
            assert_eq!(leased_crit.reserved_super_lanes, 2);
            assert_eq!(leased_crit.fast_lane_cap, 4);
            assert_eq!(leased_crit.effective_lane_cap(true), Some(2));
            assert_eq!(leased_crit.effective_lane_cap(false), Some(2));
            arbiter.set_thermal_override(None);
        }

        assert_eq!(arbiter.reserved_super_lanes.load(Ordering::Acquire), 0);
        assert_eq!(arbiter.reserved_super_lanes(), 0);

        // Verify natural TTL expiry also clears the cached `reserved_super_lanes` atomic.
        arbiter.pulse_interactive_lease("ttl-cache", Duration::from_millis(20));
        assert_eq!(arbiter.reserved_super_lanes.load(Ordering::Acquire), 2);
        std::thread::sleep(Duration::from_millis(35));
        assert_eq!(arbiter.reserved_super_lanes(), 0);
        assert_eq!(arbiter.reserved_super_lanes.load(Ordering::Acquire), 0);
    }
}
