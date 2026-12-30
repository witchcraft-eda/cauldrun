#[cfg(doc)]
use super::{PullCoordinator, PullWorker};
use crate::WorkerCapabilities;
use crate::policy::{PowerSource, PowerThermalSnapshot, ThermalPressure};
use cauldrun_core::{JobPriority, MemoryBudget};
use std::sync::Arc;
use std::time::Duration;

/// Cost-tier routing strategy controlling how [`PullCoordinator`] chooses between free owned
/// LAN hardware (`cost_tier = 0`), plugged-in AC vs. battery/thermally throttled peers, and
/// paid burst/cloud workers (`cost_tier > 0`).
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
    /// Power- and thermal-aware routing: evaluates [`PowerThermalSnapshot`] telemetry so
    /// unplugged or thermally throttled laptops automatically shed heavy `Batch` sweeps onto
    /// plugged-in AC, thermally healthy LAN peers with smooth hysteresis and zero dropped tasks
    /// (gracefully falling back to remaining eligible peers if no AC peer is alive).
    PowerThermalAware,
}

impl CostTierPolicy {
    /// Compute a lexicographic scheduling rank `(power_penalty, thermal_penalty, cost_tier)` for
    /// a candidate worker under `priority` (lower sorts earlier / is preferred).
    ///
    /// Under [`Self::PowerThermalAware`] with `JobPriority::Batch`, plugged-in AC thermally
    /// healthy (`Nominal`/`Fair`) LAN peers strictly outrank battery-powered or thermally
    /// throttled peers; `JobPriority::Interactive` always preserves lowest-cost latency ordering.
    #[inline]
    pub const fn peer_routing_rank(
        self,
        cost_tier: u8,
        peer_power: PowerThermalSnapshot,
        priority: JobPriority,
    ) -> (u8, u8, u8) {
        match (self, priority) {
            (Self::PowerThermalAware, JobPriority::Batch) => {
                let thermal_penalty = match peer_power.thermal_pressure {
                    ThermalPressure::Nominal => 0,
                    ThermalPressure::Fair => 0,
                    ThermalPressure::Serious => 2,
                    ThermalPressure::Critical => 4,
                };
                let power_penalty = match peer_power.power_source {
                    PowerSource::AcLine => 0,
                    PowerSource::Unknown => 1,
                    PowerSource::Battery { .. } => 3,
                };

                // Prefer healthy AC peers first (even across minor cost tiers if needed), then
                // lowest cost_tier within the same power/thermal class.
                let class_penalty = power_penalty + thermal_penalty;
                (class_penalty, cost_tier, thermal_penalty)
            }
            _ => (0, cost_tier, 0),
        }
    }

    /// Return `true` when `local_power` indicates heavy local `Batch` work should shed onto
    /// plugged-in AC LAN peers under this policy.
    #[inline]
    pub const fn should_shed_local_batch(self, local_power: PowerThermalSnapshot) -> bool {
        matches!(self, Self::PowerThermalAware) && local_power.is_battery_or_throttled()
    }
}

/// Adaptive straggler speculation and checkpointed preemption recovery policy for
/// [`PullCoordinator::submit_job_with_routing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StragglerPolicy {
    /// Enable speculative backup execution on idle peers when a running chunk lags behind peers.
    pub enabled: bool,
    /// Straggler trigger threshold expressed as a percentage of median completed chunk latency
    /// (e.g. `200` = `2.0×` median latency).
    pub slowdown_factor_x100: u32,
    /// Minimum completed chunk samples before latency-based speculation activates.
    pub min_completed_samples: usize,
    /// Minimum wall-clock age before a running chunk is eligible for latency-based speculation.
    pub min_straggler_age: Duration,
    /// Immediately migrate paused chunks (reported via `ChunkPaused` when a peer yields to
    /// foreground desktop GPU work or `PauseBarrier`) to idle peers, passing any saved checkpoint.
    pub speculate_on_pause: bool,
}

impl Default for StragglerPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl StragglerPolicy {
    /// Construct the default [`StragglerPolicy`] in `const` contexts (latency speculation disabled,
    /// pause-preemption migration enabled).
    #[inline]
    pub const fn new() -> Self {
        Self {
            enabled: false,
            slowdown_factor_x100: 200,
            min_completed_samples: 2,
            min_straggler_age: Duration::from_millis(20),
            speculate_on_pause: true,
        }
    }

    /// Standard adaptive speculation preset (`2.0×` median latency threshold + immediate pause
    /// migration with checkpoint forwarding).
    pub const fn adaptive() -> Self {
        Self {
            enabled: true,
            slowdown_factor_x100: 200,
            min_completed_samples: 2,
            min_straggler_age: Duration::from_millis(20),
            speculate_on_pause: true,
        }
    }
}

/// Hardware workload affinity guiding [`PullCoordinator`] heterogeneous peer selection using
/// each worker's advertised [`WorkerCapabilities`] and calibrated [`crate::PeerHardwareSummary`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkloadAffinity {
    /// Balance multi-chunk throughput across all healthy eligible peers simultaneously.
    #[default]
    Balanced,
    /// Prefer discrete AMD HIP/ROCm GPUs (e.g. `RX 9070 XT` for massive `6σ` Monte Carlo sweeps).
    HipGpu,
    /// Prefer Apple Metal compute GPUs.
    MetalGpu,
    /// Prefer ARM `SME2` matrix-accelerator peers (e.g. Apple Silicon for dense matrix kernels).
    Sme2Matrix,
    /// Prefer x86 `AVX-512` wide-SIMD peers (e.g. AMD Zen 5).
    Avx512Simd,
    /// Prefer peers advertising the highest calibrated STREAM triad memory bandwidth.
    MemoryBandwidth,
    /// Prefer low-latency Unified Memory (`UMA`) / Apple Silicon peers for interactive jobs.
    InteractiveLowLatency,
}

impl WorkloadAffinity {
    /// Score `caps` as `(match_tier, capability_score)` for this affinity (higher is better).
    pub fn score_peer(self, caps: &WorkerCapabilities) -> (u8, u64) {
        let wisdom = caps.hardware_wisdom_summary();
        let simd = wisdom
            .as_ref()
            .map_or(f64::from(caps.cpu_cores) * 10.0, |w| w.simd_peak_gflops);
        let matrix = wisdom.as_ref().map_or(
            if caps.has_sme2 {
                f64::from(caps.cpu_cores) * 40.0
            } else {
                simd
            },
            |w| w.matrix_peak_gflops,
        );
        let triad = wisdom
            .as_ref()
            .map_or(f64::from(caps.cpu_cores) * 5.0, |w| w.stream_triad_gbps);
        let is_uma = wisdom.as_ref().is_some_and(|w| w.gpu_is_uma);
        let has_hip = caps.has_hip || wisdom.as_ref().is_some_and(|w| w.has_hip);
        let has_metal = caps.has_metal || wisdom.as_ref().is_some_and(|w| w.has_metal);
        let has_sme2 = caps.has_sme2 || wisdom.as_ref().is_some_and(|w| w.has_sme2);
        let has_avx512 = caps.has_avx512 || wisdom.as_ref().is_some_and(|w| w.has_avx512);
        let vram_gib = caps.vram_bytes / (1024 * 1024 * 1024);

        match self {
            Self::Balanced => {
                let composite =
                    (simd + matrix * 0.5 + triad * 2.0 + (vram_gib as f64) * 50.0).max(0.0);
                (1, scale_score(composite))
            }
            Self::HipGpu => {
                let tier = if has_hip {
                    2
                } else if has_metal {
                    1
                } else {
                    0
                };
                let score = vram_gib
                    .saturating_mul(10_000)
                    .saturating_add(scale_score(simd * 0.1 + triad * 0.1));
                (tier, score)
            }
            Self::MetalGpu => {
                let tier = if has_metal {
                    2
                } else if has_hip {
                    1
                } else {
                    0
                };
                let uma_bonus: u64 = if is_uma { 50_000 } else { 0 };
                let score = uma_bonus
                    .saturating_add(vram_gib.saturating_mul(10_000))
                    .saturating_add(scale_score(triad));
                (tier, score)
            }
            Self::Sme2Matrix => {
                let tier = if has_sme2 {
                    2
                } else if has_avx512 {
                    1
                } else {
                    0
                };
                let score = scale_score(matrix).saturating_add(scale_score(triad * 0.1));
                (tier, score)
            }
            Self::Avx512Simd => {
                let tier = if has_avx512 {
                    2
                } else if has_sme2 {
                    1
                } else {
                    0
                };
                let score = scale_score(simd).saturating_add(u64::from(caps.cpu_cores) * 1_000);
                (tier, score)
            }
            Self::MemoryBandwidth => {
                let tier = if wisdom.is_some() { 2 } else { 1 };
                (tier, scale_score(triad))
            }
            Self::InteractiveLowLatency => {
                let tier = if is_uma {
                    2
                } else if has_metal || has_sme2 {
                    1
                } else {
                    0
                };
                let sme2_bonus: u64 = if has_sme2 { 100_000 } else { 0 };
                let score = sme2_bonus
                    .saturating_add(scale_score(triad))
                    .saturating_add(scale_score(matrix * 0.1));
                (tier, score)
            }
        }
    }

    /// Return `true` when `candidate` is strictly preferred over `other` for claiming fresh work
    /// under this affinity (allowing standby peers to fail over seamlessly if the preferred peer
    /// disconnects, yields, or is thermally/battery throttled).
    #[inline]
    pub const fn strictly_prefers(self, candidate: (u8, u64), other: (u8, u64)) -> bool {
        match self {
            Self::Balanced => false,
            Self::MemoryBandwidth => {
                candidate.0 > other.0
                    || (candidate.0 == other.0 && candidate.1 > other.1.saturating_mul(125) / 100)
            }
            Self::HipGpu
            | Self::MetalGpu
            | Self::Sme2Matrix
            | Self::Avx512Simd
            | Self::InteractiveLowLatency => candidate.0 > other.0,
        }
    }
}

#[inline]
fn scale_score(val: f64) -> u64 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }

    let scaled = val * 100.0;
    if scaled >= (u64::MAX as f64) {
        u64::MAX
    } else {
        scaled as u64
    }
}

/// Heterogeneous hardware, cost-tier, workload-affinity, and straggler-recovery routing
/// preferences passed to [`PullCoordinator::submit_job_with_routing`].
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
    /// Adaptive straggler speculation & checkpointed preemption recovery policy.
    pub straggler_policy: StragglerPolicy,
    /// Hardware workload affinity used to score and select heterogeneous peers.
    pub workload_affinity: WorkloadAffinity,
}

impl ClusterRoutingOptions {
    /// Construct the default [`ClusterRoutingOptions`] in `const` contexts.
    #[inline]
    pub const fn new() -> Self {
        Self {
            cost_tier_policy: CostTierPolicy::PreferLowestCost,
            max_cost_tier: None,
            require_gpu: false,
            min_vram_bytes: 0,
            straggler_policy: StragglerPolicy::new(),
            workload_affinity: WorkloadAffinity::Balanced,
        }
    }

    /// Override [`Self::workload_affinity`] for heterogeneous peer routing.
    #[must_use]
    pub const fn with_affinity(mut self, affinity: WorkloadAffinity) -> Self {
        self.workload_affinity = affinity;
        self
    }

    /// Override [`Self::cost_tier_policy`].
    #[must_use]
    pub const fn with_cost_tier_policy(mut self, policy: CostTierPolicy) -> Self {
        self.cost_tier_policy = policy;
        self
    }

    /// Override [`Self::straggler_policy`].
    #[must_use]
    pub const fn with_straggler_policy(mut self, policy: StragglerPolicy) -> Self {
        self.straggler_policy = policy;
        self
    }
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
