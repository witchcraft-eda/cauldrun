//! Multi-tier CPU hardware topology and OS QoS discovery across macOS, Linux, and Windows.
//!
//! - **macOS:** Queries all `0..hw.nperflevels` performance tiers (1/2/3-tier Apple Silicon),
//!   L1/L2 cache topology, ARM `SME`/`SME2`/`SME_F64F64`, and `pthread_set_qos_class_self_np`.
//! - **Linux:** Parses `/sys/devices/system/cpu` + `/sys/devices/system/node` + Intel hybrid
//!   `/sys/devices/cpu_core` / `cpu_atom` & `topology/core_type` + ARM `cpu_capacity`, honors
//!   cgroup/container `sched_getaffinity` masks in both probing and pinning, and probes Linux
//!   `aarch64` `SVE`/`SME`/`SME2`/`SME_F64F64` via `getauxval(AT_HWCAP / AT_HWCAP2)`.
//! - **Windows:** Queries `GetLogicalProcessorInformationEx` (`RelationProcessorCore` efficiency
//!   classes, `RelationCache`, `RelationNumaNode`) and applies `SetThreadPriority` +
//!   `ThreadPowerThrottling` (EcoQoS) for P/E steering.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::sync::OnceLock;

mod affinity;
#[cfg(any(all(target_os = "linux", not(miri)), test))]
mod detect_linux;
#[cfg(all(target_os = "macos", not(miri)))]
mod detect_macos;
#[cfg(any(all(target_os = "windows", not(miri)), test))]
mod detect_windows;

#[cfg(test)]
mod tests;

pub use affinity::{
    ThreadQos, current_thread_allowed_cpus, pin_current_thread_to_cpus, set_current_thread_qos,
};

/// Performance tier classification for a CPU cluster.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PerfTierKind {
    /// Highest-IPC / highest-clock tier (e.g. Apple M6 `Super` cores, `perflevel0`).
    Super,
    /// Full-performance P-core tier (e.g. `Performance` cores).
    Performance,
    /// Power-efficient E-core tier (e.g. `Efficiency` cores).
    Efficiency,
    /// Unclassified homogeneous or unknown tier (treated as fast when sole tier).
    Unknown,
}

impl PerfTierKind {
    /// Classify a macOS `hw.perflevel{i}.name` string given the level index and total count.
    pub fn classify(name: &str, index: usize, total_levels: usize) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("super") || lower.contains("prime") || lower.contains("ultra") {
            return Self::Super;
        }
        if lower.contains("perf") || lower.contains("big") {
            return Self::Performance;
        }
        if lower.contains("eff") || lower.contains("little") || lower.contains("low") {
            return Self::Efficiency;
        }
        match total_levels {
            0 | 1 => Self::Performance,
            2 => {
                if index == 0 {
                    Self::Performance
                } else {
                    Self::Efficiency
                }
            }
            _ => {
                if index == 0 {
                    Self::Super
                } else if index + 1 == total_levels {
                    Self::Efficiency
                } else {
                    Self::Performance
                }
            }
        }
    }

    /// True if this tier belongs to the low-latency `FastPool` (`Super` or `Performance`).
    #[inline]
    pub const fn is_fast(self) -> bool {
        matches!(self, Self::Super | Self::Performance | Self::Unknown)
    }
}

/// Hardware cache/NUMA locality domain (e.g. a Linux LLC/CCD slice inside a NUMA node,
/// or an Apple Silicon L2 cluster within a performance tier).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalityDomain {
    /// Dense zero-based locality domain index (`0..domains.len()`).
    pub id: usize,
    /// Zero-based NUMA node ID (`0` on UMA / Apple Silicon).
    pub numa_node: usize,
    /// Zero-based last-level cache / cluster group ID within the machine.
    pub cache_group: usize,
    /// Performance tier of the cores in this domain.
    pub tier: PerfTierKind,
    /// Number of physical cores in this domain.
    pub physical_cpus: usize,
    /// OS logical CPU IDs belonging to this domain (empty when synthesized/unknown).
    pub os_cpu_ids: Vec<usize>,
}

/// Hardware description of one performance level (`hw.perflevel{index}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerfLevel {
    /// Zero-based performance level index.
    pub index: usize,
    /// Platform name for this level, or a fallback label.
    pub name: String,
    /// Tier used for worker placement and lane sizing.
    pub kind: PerfTierKind,
    /// Physical cores in this level.
    pub physical_cpus: usize,
    /// Logical processors in this level, including hardware threads.
    pub logical_cpus: usize,
    /// Processors sharing a second-level cache.
    pub cpus_per_l2: usize,
    /// Size of one second-level cache in bytes.
    pub l2_cache_bytes: usize,
    /// First-level data cache capacity in bytes.
    pub l1d_cache_bytes: usize,
    /// First-level instruction cache capacity in bytes.
    pub l1i_cache_bytes: usize,
}

/// Detected CPU performance-tier, cache, NUMA locality, and ARM SME2 topology for the host silicon.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareTopology {
    /// Processor model or fallback platform description.
    pub cpu_brand: String,
    /// Total logical processor count used for topology reporting.
    pub total_cpus: usize,
    /// Total physical core count across all tiers (excluding SMT sibling threads).
    pub physical_cores: usize,
    /// Number of NUMA memory nodes (`1` on UMA / Apple Silicon).
    pub numa_nodes: usize,
    /// Number of distinct LLC / L2 cache locality domains (`>= 1`).
    pub cache_domains: usize,
    /// Per-tier counts and cache capacities in platform order.
    pub perf_levels: Vec<PerfLevel>,
    /// Hardware cache/NUMA locality domains ordered fast-tiers-first, then `(numa_node, cache_group)`.
    pub domains: Vec<LocalityDomain>,
    /// Physical processors in the highest-performance Super tier.
    pub super_cores: usize,
    /// Physical processors in the Performance tier, including unclassified processors.
    pub performance_cores: usize,
    /// Total low-latency physical cores (`super_cores + performance_cores`, always `>= 1`).
    pub fast_cores: usize,
    /// Physical processors eligible for background throughput work.
    pub efficiency_cores: usize,
    /// Whether the platform reports the Arm Scalable Vector Extension (`SVE`).
    pub has_sve: bool,
    /// Whether the platform reports the Arm Scalable Matrix Extension.
    pub has_sme: bool,
    /// Whether the platform reports the second-generation Arm SME extension.
    pub has_sme2: bool,
    /// Whether the platform reports double-precision SME outer products.
    pub has_sme_f64: bool,
}

static HOST_TOPOLOGY: OnceLock<HardwareTopology> = OnceLock::new();
static HOST_L3_CACHE_BYTES: OnceLock<usize> = OnceLock::new();

impl HardwareTopology {
    /// Return the lazily cached host [`HardwareTopology`].
    #[inline]
    pub fn detect() -> &'static Self {
        HOST_TOPOLOGY.get_or_init(Self::probe)
    }

    /// Return the lazily cached host per-domain L3 / last-level cache capacity in bytes
    /// (for example `96 MiB` = `100_663_296` bytes on AMD Ryzen 7 9800X3D), or `0` if the
    /// platform does not expose an L3 cache (such as Apple Silicon UMA tiers with L2 only).
    #[inline]
    pub fn host_l3_cache_bytes() -> usize {
        *HOST_L3_CACHE_BYTES.get_or_init(probe_host_l3_cache_bytes)
    }

    /// Return the detected per-domain L3 / last-level cache capacity in bytes
    /// (for example `96 MiB` on 3D V-Cache Zen 5 vs `32 MiB` on standard Zen 5, or `0` on
    /// platforms without a reported L3 cache such as Apple Silicon UMA).
    ///
    /// Downstream numerical kernels can use this directly to auto-tune L3 cache blocking.
    #[inline]
    pub fn l3_cache_bytes(&self) -> usize {
        Self::host_l3_cache_bytes()
    }

    /// Perform a fresh hardware topology probe (bypassing the global cache).
    pub fn probe() -> Self {
        #[cfg(all(target_os = "macos", not(miri)))]
        {
            if let Some(topo) = detect_macos::probe_macos() {
                return topo;
            }
        }
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            if let Some(topo) = detect_linux::probe_linux() {
                return topo;
            }
        }
        #[cfg(all(target_os = "windows", not(miri)))]
        {
            if let Some(topo) = detect_windows::probe_windows() {
                return topo;
            }
        }
        probe_fallback()
    }

    /// Build a [`HardwareTopology`] from explicit performance levels (synthesizing cache domains
    /// from `cpus_per_l2` on single-NUMA profiles; useful for testing 1/2/3-tier silicon).
    pub fn from_levels(
        cpu_brand: impl Into<String>,
        total_cpus: usize,
        perf_levels: Vec<PerfLevel>,
        has_sme: bool,
        has_sme2: bool,
        has_sme_f64: bool,
    ) -> Self {
        let mut domains = Vec::new();
        let mut cache_group = 0usize;

        for lvl in &perf_levels {
            let phys = if lvl.physical_cpus > 0 {
                lvl.physical_cpus
            } else {
                lvl.logical_cpus
            };

            if phys == 0 {
                continue;
            }

            let cluster_size = if lvl.cpus_per_l2 >= 2 && lvl.cpus_per_l2 < phys {
                lvl.cpus_per_l2
            } else {
                phys
            };

            let mut rem = phys;
            while rem > 0 {
                let take = rem.min(cluster_size);
                domains.push(LocalityDomain {
                    id: domains.len(),
                    numa_node: 0,
                    cache_group,
                    tier: lvl.kind,
                    physical_cpus: take,
                    os_cpu_ids: Vec::new(),
                });
                cache_group += 1;
                rem -= take;
            }
        }

        Self::from_levels_with_domains(
            cpu_brand,
            total_cpus,
            perf_levels,
            domains,
            has_sme,
            has_sme2,
            has_sme_f64,
        )
    }

    /// Build a [`HardwareTopology`] with explicit NUMA/LLC [`LocalityDomain`] descriptors.
    pub fn from_levels_with_domains(
        cpu_brand: impl Into<String>,
        total_cpus: usize,
        perf_levels: Vec<PerfLevel>,
        mut domains: Vec<LocalityDomain>,
        has_sme: bool,
        has_sme2: bool,
        has_sme_f64: bool,
    ) -> Self {
        let mut super_cores = 0usize;
        let mut performance_cores = 0usize;
        let mut efficiency_cores = 0usize;
        let mut logical_sum = 0usize;

        for lvl in &perf_levels {
            let phys = if lvl.physical_cpus > 0 {
                lvl.physical_cpus
            } else {
                lvl.logical_cpus
            };
            let logical = lvl.logical_cpus.max(phys);
            logical_sum = logical_sum.saturating_add(logical);

            match lvl.kind {
                PerfTierKind::Super => super_cores = super_cores.saturating_add(phys),
                PerfTierKind::Performance | PerfTierKind::Unknown => {
                    performance_cores = performance_cores.saturating_add(phys);
                }
                PerfTierKind::Efficiency => {
                    efficiency_cores = efficiency_cores.saturating_add(phys);
                }
            }
        }

        let total = total_cpus.max(logical_sum).max(1);
        let fast_cores = if super_cores + performance_cores > 0 {
            super_cores + performance_cores
        } else {
            total
        };
        let physical_cores = (super_cores + performance_cores + efficiency_cores).max(1);

        if domains.is_empty() {
            domains.push(LocalityDomain {
                id: 0,
                numa_node: 0,
                cache_group: 0,
                tier: PerfTierKind::Performance,
                physical_cpus: fast_cores,
                os_cpu_ids: Vec::new(),
            });
        } else {
            for (idx, dom) in domains.iter_mut().enumerate() {
                dom.id = idx;
            }
        }

        let mut numa_ids: Vec<usize> = domains.iter().map(|d| d.numa_node).collect();
        numa_ids.sort_unstable();
        numa_ids.dedup();
        let numa_nodes = numa_ids.len().max(1);

        let mut cache_ids: Vec<(usize, usize)> = domains
            .iter()
            .map(|d| (d.numa_node, d.cache_group))
            .collect();
        cache_ids.sort_unstable();
        cache_ids.dedup();
        let cache_domains = cache_ids.len().max(1);

        Self {
            cpu_brand: cpu_brand.into(),
            total_cpus: total,
            physical_cores,
            numa_nodes,
            cache_domains,
            perf_levels,
            domains,
            super_cores,
            performance_cores,
            fast_cores,
            efficiency_cores,
            has_sve: false,
            has_sme,
            has_sme2,
            has_sme_f64,
        }
    }

    /// Return this topology with `has_sve` set explicitly (e.g. from Linux `AT_HWCAP`).
    #[inline]
    pub fn with_sve(mut self, has_sve: bool) -> Self {
        self.has_sve = has_sve;
        self
    }

    /// Iterate over fast-tier (`Super` / `Performance` / `Unknown`) locality domains.
    #[inline]
    pub fn fast_domains(&self) -> impl Iterator<Item = &LocalityDomain> {
        self.domains.iter().filter(|d| d.tier.is_fast())
    }

    /// True when the host exposes multiple NUMA nodes or multiple fast-tier cache domains.
    #[inline]
    pub fn is_multi_domain(&self) -> bool {
        self.numa_nodes > 1 || self.fast_domains().count() > 1
    }

    /// Total logical CPUs across fast tiers (including SMT siblings when present).
    pub fn fast_logical_cpus(&self) -> usize {
        let sum: usize = self
            .perf_levels
            .iter()
            .filter(|l| l.kind.is_fast())
            .map(|l| l.logical_cpus.max(l.physical_cpus))
            .sum();
        sum.max(self.fast_cores)
    }

    /// Maximum L2 cache size across fast (`Super` / `Performance`) tiers, in bytes.
    pub fn fast_l2_bytes(&self) -> usize {
        self.perf_levels
            .iter()
            .filter(|l| l.kind.is_fast())
            .map(|l| l.l2_cache_bytes)
            .max()
            .unwrap_or(0)
    }

    /// L2 cache size of the `Efficiency` tier, in bytes (0 if absent/unknown).
    pub fn efficiency_l2_bytes(&self) -> usize {
        self.perf_levels
            .iter()
            .filter(|l| l.kind == PerfTierKind::Efficiency)
            .map(|l| l.l2_cache_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Number of detected performance levels (`0..hw.nperflevels`).
    #[inline]
    pub fn num_perf_levels(&self) -> usize {
        self.perf_levels.len()
    }

    /// True if the silicon supports heterogeneous performance tiers (`fast` + `efficiency`).
    #[inline]
    pub fn is_heterogeneous(&self) -> bool {
        self.efficiency_cores > 0 && self.fast_cores > 0
    }

    /// True if hardware supports 64-bit `SME` / `SME2` matrix outer products.
    #[inline]
    pub fn supports_sme_f64(&self) -> bool {
        self.has_sme && self.has_sme_f64
    }

    /// Concise single-line human summary for diagnostics and benchmark logs.
    pub fn summary_line(&self) -> String {
        let tiers: Vec<String> = self
            .perf_levels
            .iter()
            .map(|l| {
                let l2_mb = l.l2_cache_bytes as f64 / (1024.0 * 1024.0);
                if l.l2_cache_bytes > 0 {
                    format!("{} {} (L2 {:.0} MB)", l.physical_cpus, l.name, l2_mb)
                } else {
                    format!("{} {}", l.physical_cpus, l.name)
                }
            })
            .collect();
        format!(
            "{}: {} CPUs ({} physical) [{}], fast={}, eff={}, numa={}, domains={}, SME={}, SME2={}, SME_F64={}",
            self.cpu_brand,
            self.total_cpus,
            self.physical_cores,
            tiers.join(" + "),
            self.fast_cores,
            self.efficiency_cores,
            self.numa_nodes,
            self.cache_domains,
            usize::from(self.has_sme),
            usize::from(self.has_sme2),
            usize::from(self.has_sme_f64),
        )
    }
}

impl fmt::Display for HardwareTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary_line())
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    not(miri)
))]
fn read_x86_brand_string() -> Option<String> {
    use std::arch::x86_64::__cpuid;

    // `__cpuid` is always available on x86_64; extended leaves 0x8000_0002..=0x8000_0004
    // encode the 48-byte ASCII processor brand string when `max_ext >= 0x8000_0004`.
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0004 {
        return None;
    }
    let mut raw = [0u8; 48];
    for (idx, leaf) in [0x8000_0002u32, 0x8000_0003u32, 0x8000_0004u32]
        .into_iter()
        .enumerate()
    {
        let r = __cpuid(leaf);
        let base = idx * 16;
        raw[base..base + 4].copy_from_slice(&r.eax.to_le_bytes());
        raw[base + 4..base + 8].copy_from_slice(&r.ebx.to_le_bytes());
        raw[base + 8..base + 12].copy_from_slice(&r.ecx.to_le_bytes());
        raw[base + 12..base + 16].copy_from_slice(&r.edx.to_le_bytes());
    }
    let nul_pos = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let s = String::from_utf8_lossy(&raw[..nul_pos]).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    not(target_arch = "x86_64"),
    not(miri)
))]
fn read_x86_brand_string() -> Option<String> {
    None
}

fn probe_host_l3_cache_bytes() -> usize {
    #[cfg(all(target_os = "windows", not(miri)))]
    {
        if let Some((_, l3)) = detect_windows::probe_windows_with_l3() {
            return l3;
        }
    }
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        if let Some(l3) = detect_linux::probe_linux_l3_cache_bytes(std::path::Path::new(
            "/sys/devices/system/cpu",
        )) {
            return l3;
        }
    }
    0
}

fn probe_fallback() -> HardwareTopology {
    let total = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let level = PerfLevel {
        index: 0,
        name: "Performance".to_string(),
        kind: PerfTierKind::Performance,
        physical_cpus: total,
        logical_cpus: total,
        cpus_per_l2: total,
        l2_cache_bytes: 0,
        l1d_cache_bytes: 0,
        l1i_cache_bytes: 0,
    };
    HardwareTopology::from_levels("Generic CPU", total, vec![level], false, false, false)
}
