#[cfg(doc)]
use super::{PullCoordinator, PullWorker};
#[cfg(doc)]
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
        Self {
            enabled: false,
            slowdown_factor_x100: 200,
            min_completed_samples: 2,
            min_straggler_age: Duration::from_millis(20),
            speculate_on_pause: true,
        }
    }
}

impl StragglerPolicy {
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

/// Heterogeneous hardware, cost-tier, and straggler-recovery routing preferences passed to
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
    /// Adaptive straggler speculation & checkpointed preemption recovery policy.
    pub straggler_policy: StragglerPolicy,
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
