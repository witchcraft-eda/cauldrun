//! Benchmark-calibrated [`SchedulerPolicy`] derived from [`HardwareTopology`]
//! and empirical Apple Silicon `SME2` / core-tier contention measurements.
//!
//! Supported environment overrides (`CAULDRUN_*` only):
//! - `CAULDRUN_SME2_UNITS`: override `max_concurrent_sme2` (`>= 1`)
//! - `CAULDRUN_FAST_LANES`: override `fast_lanes` (`>= 1`)
//! - `CAULDRUN_ECORE_BATCH`: `0` / `false` disables E-core batch assistance, `1` / `true` enables it
//! - `CAULDRUN_PIN_DOMAINS`: `0` / `false` disables Linux domain pinning, `1` / `true` enables it
#![deny(unsafe_op_in_unsafe_fn)]

use crate::topology::HardwareTopology;
use cauldrun_core::CoprocessorThresholds;
use std::fmt;
use std::sync::OnceLock;

/// Data-driven scheduling, work-queue, locality, and `SME2` governance thresholds.
///
/// Every threshold is seeded from empirical hardware calibration rather than
/// unmeasured constants, and can be overridden via `CAULDRUN_*` environment variables
/// or constructed explicitly for deterministic tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerPolicy {
    /// Low-latency `FastPool` lane count (`Super + Performance` cores on Apple Silicon).
    pub fast_lanes: usize,
    /// Number of `Super` (tier-0) lanes available for ultra-tight micro-barriers.
    pub super_lanes: usize,
    /// Number of background `ThroughputPool` (`Efficiency`) lanes.
    pub efficiency_lanes: usize,
    /// Whether `Efficiency` cores join coarse `Lane 1 Batch` work items (`1` item at a time).
    pub use_ecores_for_coarse_batch: bool,
    /// Minimum expected per-task duration (microseconds) before waking `Efficiency` cores.
    pub ecore_min_task_us: u64,
    /// Minimum batch item count before waking `Efficiency` cores for coarse batch sweeps.
    pub ecore_min_batch_items: usize,
    /// Maximum concurrent threads permitted inside hardware `SME2` (`smstart`) kernels (`K_sme2*`).
    pub max_concurrent_sme2: usize,
    /// Minimum floating-point operations before splitting a single intra-op kernel across lanes.
    pub intra_min_flops: usize,
    /// Maximum lanes used to parallelize a single intra-op kernel (`<= max_concurrent_sme2` when SME2 active).
    pub max_intra_lanes: usize,
    /// Largest square-equivalent dimension `N` where immediate per-core vector SIMD spillover beats
    /// waiting for a shared `SME2` permit.
    pub vector_spillover_max_dim: usize,
    /// Equivalent `N^3` operation cutoff for asymmetric `SME2 -> vector SIMD` spillover on rectangular tiles.
    pub vector_spillover_max_flops: usize,
    /// Initial per-worker 128-byte-aligned `MemBuffer` scratch arena capacity in bytes.
    pub worker_arena_bytes: usize,
    /// Minimum homogeneous work-item count before dispatching a fine-grained parallel loop.
    pub min_parallel_items: usize,
    /// Minimum estimated block work before parallelizing independent coarse blocks.
    pub min_parallel_block_work: usize,
    /// Per-locality-domain fast lane counts (e.g. per NUMA node / CCD / L2 cluster).
    /// When empty or mismatched with `fast_lanes`, the scheduler treats all fast lanes as 1 domain.
    pub fast_domain_lanes: Vec<usize>,
    /// Zero-based NUMA node ID for each entry in `fast_domain_lanes`.
    pub fast_domain_numa_nodes: Vec<usize>,
    /// OS logical CPU IDs per fast locality domain (used for Linux domain pinning before first-touch).
    pub fast_domain_os_cpus: Vec<Vec<usize>>,
    /// Soft-pin workers to their assigned NUMA/LLC domain cpumask on multi-domain Linux hosts.
    pub pin_workers_to_domains: bool,
}

static HOST_POLICY: OnceLock<SchedulerPolicy> = OnceLock::new();

impl SchedulerPolicy {
    /// Domain-neutral coprocessor thresholds shared by scheduler workers and standalone execution.
    #[inline]
    pub fn coprocessor_thresholds(&self) -> CoprocessorThresholds {
        CoprocessorThresholds {
            max_intra_lanes: self.max_intra_lanes.max(1),
            intra_min_flops: self.intra_min_flops,
            vector_spillover_max_flops: self.vector_spillover_max_flops,
        }
    }

    /// Return the host per-domain L3 / last-level cache capacity in bytes (`0` when absent).
    #[inline]
    pub fn l3_cache_bytes(&self) -> usize {
        HardwareTopology::host_l3_cache_bytes()
    }

    /// Lazily initialized host [`SchedulerPolicy`] derived from [`HardwareTopology::detect`].
    #[inline]
    pub fn default_for_host() -> &'static Self {
        HOST_POLICY.get_or_init(|| Self::from_hardware(HardwareTopology::detect()))
    }

    /// Derive a [`SchedulerPolicy`] from the supplied [`HardwareTopology`], applying
    /// `CAULDRUN_SME2_UNITS`, `CAULDRUN_FAST_LANES`, `CAULDRUN_ECORE_BATCH`, and
    /// `CAULDRUN_PIN_DOMAINS` environment overrides.
    pub fn from_hardware(topo: &HardwareTopology) -> Self {
        let mut policy = Self::from_hardware_base(topo);
        policy.apply_env_overrides();
        policy
    }

    /// Pure deterministic derivation from [`HardwareTopology`] without reading environment variables.
    ///
    /// Thresholds are derived strictly from empirical hardware characterization on
    /// Apple Silicon (`Super + Performance + Efficiency + SME2`) and multi-domain Linux servers.
    pub fn from_hardware_base(topo: &HardwareTopology) -> Self {
        let fast_lanes = topo.fast_cores.max(1);
        let super_lanes = if topo.super_cores > 0 {
            topo.super_cores
        } else {
            fast_lanes
        };
        let efficiency_lanes = topo.efficiency_cores;

        let (max_concurrent_sme2, intra_min_flops, max_intra_lanes, vector_spillover_max_dim): (
            usize,
            usize,
            usize,
            usize,
        ) = if topo.supports_sme_f64() {
            let k_sme2 = (fast_lanes / 2).clamp(1, 4).min(fast_lanes);
            let max_intra = 2.min(k_sme2);
            (k_sme2, 8_388_608, max_intra, 256)
        } else {
            (fast_lanes, 262_144, fast_lanes.min(4), 0)
        };

        let vector_spillover_max_flops = vector_spillover_max_dim
            .saturating_mul(vector_spillover_max_dim)
            .saturating_mul(vector_spillover_max_dim);

        let mut fast_domain_lanes = Vec::new();
        let mut fast_domain_numa_nodes = Vec::new();
        let mut fast_domain_os_cpus = Vec::new();

        for dom in topo.fast_domains() {
            if dom.physical_cpus > 0 {
                fast_domain_lanes.push(dom.physical_cpus);
                fast_domain_numa_nodes.push(dom.numa_node);
                fast_domain_os_cpus.push(dom.os_cpu_ids.clone());
            }
        }

        if fast_domain_lanes.is_empty() {
            fast_domain_lanes.push(fast_lanes);
            fast_domain_numa_nodes.push(0);
            fast_domain_os_cpus.push(Vec::new());
        }

        let pin_workers_to_domains =
            fast_domain_lanes.len() > 1 && fast_domain_os_cpus.iter().any(|cpus| !cpus.is_empty());

        Self {
            fast_lanes,
            super_lanes,
            efficiency_lanes,
            use_ecores_for_coarse_batch: efficiency_lanes > 0,
            ecore_min_task_us: 200,
            ecore_min_batch_items: fast_lanes.saturating_mul(2).max(8),
            max_concurrent_sme2: max_concurrent_sme2.max(1),
            intra_min_flops,
            max_intra_lanes: max_intra_lanes.max(1),
            vector_spillover_max_dim,
            vector_spillover_max_flops,
            worker_arena_bytes: 4 * 1024 * 1024,
            min_parallel_items: 64,
            min_parallel_block_work: 16_384,
            fast_domain_lanes,
            fast_domain_numa_nodes,
            fast_domain_os_cpus,
            pin_workers_to_domains,
        }
    }

    /// Apply supported environment overrides (`CAULDRUN_FAST_LANES`, `CAULDRUN_SME2_UNITS`,
    /// `CAULDRUN_ECORE_BATCH`, and `CAULDRUN_PIN_DOMAINS`).
    pub fn apply_env_overrides(&mut self) {
        if let Some(parsed) = env_usize("CAULDRUN_FAST_LANES") {
            self.fast_lanes = parsed.max(1);
            self.super_lanes = self.super_lanes.min(self.fast_lanes).max(1);
            self.max_intra_lanes = self.max_intra_lanes.min(self.fast_lanes).max(1);
        }

        if let Some(parsed) = env_usize("CAULDRUN_SME2_UNITS") {
            self.max_concurrent_sme2 = parsed.max(1);
            self.max_intra_lanes = self.max_intra_lanes.min(self.max_concurrent_sme2).max(1);
        }

        if let Some(enabled) = env_bool("CAULDRUN_ECORE_BATCH") {
            self.use_ecores_for_coarse_batch = enabled && self.efficiency_lanes > 0;
        }

        if let Some(pin) = env_bool("CAULDRUN_PIN_DOMAINS") {
            self.pin_workers_to_domains = pin;
        }
    }

    /// Configure explicit multi-domain / NUMA fast-lane partitions (useful for deterministic
    /// server-topology tests and manual pinning).
    #[must_use]
    pub fn with_fast_domains(
        mut self,
        domain_lanes: Vec<usize>,
        domain_numa_nodes: Vec<usize>,
    ) -> Self {
        let total: usize = domain_lanes.iter().copied().sum::<usize>().max(1);
        self.fast_lanes = total;
        self.super_lanes = self.super_lanes.min(total).max(1);
        self.fast_domain_lanes = domain_lanes;
        self.fast_domain_numa_nodes = domain_numa_nodes;
        self.fast_domain_os_cpus = vec![Vec::new(); self.fast_domain_lanes.len()];
        self
    }

    /// True if a coarse batch job with `items` items and estimated `est_task_us` per item
    /// should enlist the `Efficiency` throughput pool in addition to `FastPool`.
    #[inline]
    pub fn should_use_ecores(&self, items: usize, est_task_us: u64) -> bool {
        self.use_ecores_for_coarse_batch
            && self.efficiency_lanes > 0
            && items >= self.ecore_min_batch_items
            && est_task_us >= self.ecore_min_task_us
    }

    /// Human-readable one-line summary for diagnostics.
    pub fn summary_line(&self) -> String {
        format!(
            "fast_lanes={}, super_lanes={}, eff_lanes={} (batch_ecores={}, min_items={}, min_us={}), K_sme2={}, intra_min_flops={}, max_intra_lanes={}, vec_spill_max_dim={}, min_par_items={}, min_par_block_work={}",
            self.fast_lanes,
            self.super_lanes,
            self.efficiency_lanes,
            self.use_ecores_for_coarse_batch,
            self.ecore_min_batch_items,
            self.ecore_min_task_us,
            self.max_concurrent_sme2,
            self.intra_min_flops,
            self.max_intra_lanes,
            self.vector_spillover_max_dim,
            self.min_parallel_items,
            self.min_parallel_block_work,
        )
    }
}

#[inline]
fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.trim().parse().ok()
}

#[inline]
fn env_bool(key: &str) -> Option<bool> {
    let val = std::env::var(key).ok()?;
    match val.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

impl fmt::Display for SchedulerPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary_line())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{PerfLevel, PerfTierKind};

    #[test]
    fn policy_derives_consistent_bounds_from_topology() {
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

        let p = SchedulerPolicy::from_hardware_base(&topo);

        assert_eq!(p.fast_lanes, 6);
        assert_eq!(p.super_lanes, 2);
        assert_eq!(p.efficiency_lanes, 6);
        assert!(p.max_concurrent_sme2 >= 1 && p.max_concurrent_sme2 <= p.fast_lanes);
        assert!(p.max_intra_lanes >= 1 && p.max_intra_lanes <= p.fast_lanes);
        assert_eq!(
            p.vector_spillover_max_flops,
            p.vector_spillover_max_dim * p.vector_spillover_max_dim * p.vector_spillover_max_dim
        );
        assert!(!p.should_use_ecores(4, 100));
        assert!(p.should_use_ecores(45, 5_000));
    }

    #[test]
    fn cauldrun_env_overrides_apply_and_ignore_legacy_names() {
        if std::env::var("CAULDRUN_POLICY_ENV_CHILD").as_deref() == Ok("1") {
            let topo = HardwareTopology::from_levels(
                "Test Silicon",
                8,
                vec![
                    PerfLevel {
                        index: 0,
                        name: "Performance".into(),
                        kind: PerfTierKind::Performance,
                        physical_cpus: 4,
                        logical_cpus: 4,
                        cpus_per_l2: 4,
                        l2_cache_bytes: 16 * 1024 * 1024,
                        l1d_cache_bytes: 128 * 1024,
                        l1i_cache_bytes: 192 * 1024,
                    },
                    PerfLevel {
                        index: 1,
                        name: "Efficiency".into(),
                        kind: PerfTierKind::Efficiency,
                        physical_cpus: 4,
                        logical_cpus: 4,
                        cpus_per_l2: 4,
                        l2_cache_bytes: 4 * 1024 * 1024,
                        l1d_cache_bytes: 64 * 1024,
                        l1i_cache_bytes: 128 * 1024,
                    },
                ],
                true,
                true,
                true,
            );

            let p = SchedulerPolicy::from_hardware(&topo);

            assert_eq!(p.fast_lanes, 5);
            assert_eq!(p.max_concurrent_sme2, 3);
            assert!(!p.use_ecores_for_coarse_batch);
            return;
        }

        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(exe)
            .env("CAULDRUN_POLICY_ENV_CHILD", "1")
            .env("CAULDRUN_FAST_LANES", "5")
            .env("GEMMSTONE_FAST_LANES", "2")
            .env("EDA_FAST_LANES", "2")
            .env("CAULDRUN_SME2_UNITS", "3")
            .env("GEMMSTONE_SME2_UNITS", "1")
            .env("CAULDRUN_ECORE_BATCH", "0")
            .env("GEMMSTONE_ECORE_BATCH", "1")
            .args([
                "--exact",
                "policy::tests::cauldrun_env_overrides_apply_and_ignore_legacy_names",
            ])
            .status()
            .expect("spawn child test");

        assert!(status.success(), "CAULDRUN_* policy env override failed");
    }
}
