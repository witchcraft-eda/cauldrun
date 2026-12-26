//! Optional host-to-device scheduling coordination and Apple Metal environment / UMA probes.
//!
//! Standalone device drivers run without time-slicing by default until a host coordinator
//! (such as `cauldrun-scheduler`'s `HardwareArbiter`) registers a [`DeviceScheduler`].
#![forbid(unsafe_code)]

use core::time::Duration;
#[cfg(feature = "std")]
use std::sync::OnceLock;

/// Scheduling lane priority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JobPriority {
    /// Lane 0: Low-latency interactive requests (`< 15 ms` SLA).
    /// Checked first before every task pop; never routed to Efficiency cores.
    Interactive,
    /// Lane 1: Background throughput sweeps and batch workloads.
    /// Dynamically stolen across lanes; may enlist `ThroughputPool` E-cores when policy allows.
    #[default]
    Batch,
}

#[cfg(feature = "std")]
#[inline]
fn env_flag_truthy(key: &str) -> bool {
    std::env::var(key)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Returns `true` when `CAULDRUN_DISABLE_METAL` explicitly disables Apple Metal GPU execution.
#[cfg(feature = "std")]
#[inline]
pub fn metal_disabled_by_env() -> bool {
    env_flag_truthy("CAULDRUN_DISABLE_METAL")
}

/// Returns `true` when `CAULDRUN_DISABLE_HIP` explicitly disables AMD HIP GPU execution.
#[cfg(feature = "std")]
#[inline]
pub fn hip_disabled_by_env() -> bool {
    env_flag_truthy("CAULDRUN_DISABLE_HIP")
}

/// Returns `true` when `CAULDRUN_ISOLATED` explicitly opts out of cross-process `ShmArbiter`
/// polite-yielding coordination (for hermetic CI, benchmarks, or isolated test runs).
#[cfg(feature = "std")]
#[inline]
pub fn isolated_by_env() -> bool {
    env_flag_truthy("CAULDRUN_ISOLATED")
}

#[cfg(feature = "std")]
static METAL_UMA_PROBE: OnceLock<fn() -> bool> = OnceLock::new();

/// Register an optional runtime probe returning `true` when a Unified-Memory Metal GPU
/// device is active on the current host. First registration wins.
#[cfg(feature = "std")]
pub fn register_metal_uma_probe(probe: fn() -> bool) {
    let _ = METAL_UMA_PROBE.set(probe);
}

/// Query whether a Unified-Memory GPU is available (defaults to `true` unless a registered
/// runtime probe vetoes offload after device discovery).
#[cfg(feature = "std")]
#[inline]
pub fn unified_memory_available() -> bool {
    METAL_UMA_PROBE.get().is_none_or(|probe| probe())
}

/// Host scheduling capabilities consumed by device backends (such as `cauldrun-metal`).
pub trait DeviceScheduler: Sync {
    /// Priority assigned to the calling thread.
    fn priority(&self) -> JobPriority {
        JobPriority::Batch
    }

    /// Optional per-command-buffer time-slice budget for `priority`.
    fn slice_budget(&self, _priority: JobPriority) -> Option<Duration> {
        None
    }

    /// Account for an unpartitioned device submission.
    fn record_unchunked(&self) {}

    /// Account for one time-sliced device partition completing in `elapsed_us` microseconds.
    fn record_slice(&self, _elapsed_us: u64) {}

    /// Optional inter-slice pacing after a device slice finishes in `elapsed`.
    fn pace(&self, _priority: JobPriority, _elapsed: Duration) {}

    /// Whether a waiting worker thread may cooperatively assist its host CPU pool.
    fn in_parallel_scope(&self) -> bool {
        false
    }

    /// Attempt one unit of host pool work while waiting on the device.
    fn try_yield(&self) -> bool {
        false
    }
}

#[cfg(feature = "std")]
struct Unscheduled;

#[cfg(feature = "std")]
impl DeviceScheduler for Unscheduled {}

#[cfg(feature = "std")]
static HOST: OnceLock<&'static dyn DeviceScheduler> = OnceLock::new();

/// Install the host's default [`DeviceScheduler`] coordinator on first registration.
#[cfg(feature = "std")]
#[inline]
pub fn register_device_scheduler(host: &'static dyn DeviceScheduler) {
    if HOST.get().is_none() {
        let _ = HOST.set(host);
    }
}

/// Return the process-wide [`DeviceScheduler`] (defaults to an unthrottled no-op coordinator).
#[cfg(feature = "std")]
#[inline]
pub fn device_scheduler() -> &'static dyn DeviceScheduler {
    HOST.get().copied().unwrap_or(&Unscheduled)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn default_device_scheduler_is_unthrottled_batch() {
        let sched = device_scheduler();

        assert_eq!(sched.priority(), JobPriority::Batch);
        assert_eq!(sched.slice_budget(JobPriority::Batch), None);
        assert!(!sched.in_parallel_scope());
        assert!(!sched.try_yield());
    }
}
