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

/// Thread Quality-of-Service class hint for worker threads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadQos {
    /// Interactive low-latency foreground UI solve (`QOS_CLASS_USER_INTERACTIVE`).
    UserInteractive,
    /// High-priority compute fast pool (`QOS_CLASS_USER_INITIATED` -> Super/Performance cores).
    UserInitiated,
    /// Default system priority (`QOS_CLASS_DEFAULT`).
    Default,
    /// Background batch throughput pool (`QOS_CLASS_UTILITY` -> Efficiency cores).
    Utility,
    /// Lowest-priority background work (`QOS_CLASS_BACKGROUND`).
    Background,
}

/// Apply an OS-native thread QoS hint to the calling thread.
///
/// - On **macOS**, calls `pthread_set_qos_class_self_np` so Apple's XNU scheduler steers
///   `UserInitiated` workers onto `Super + Performance` clusters and `Utility` workers onto
///   `Efficiency` cores.
/// - On **Windows**, sets `SetThreadPriority` and `SetThreadInformation(ThreadPowerThrottling)`
///   (EcoQoS) so Windows 11 hybrid CPUs steer `Utility`/`Background` threads onto E-cores and
///   keep `UserInteractive`/`UserInitiated` threads on P-cores.
/// - No-op on other targets or under Miri.
pub fn set_current_thread_qos(qos: ThreadQos) {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        // Verified against MacOSX.sdk/usr/include/sys/qos.h
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        const QOS_CLASS_USER_INITIATED: u32 = 0x19;
        const QOS_CLASS_DEFAULT: u32 = 0x15;
        const QOS_CLASS_UTILITY: u32 = 0x11;
        const QOS_CLASS_BACKGROUND: u32 = 0x09;

        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                qos_class: u32,
                relative_priority: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        let raw = match qos {
            ThreadQos::UserInteractive => QOS_CLASS_USER_INTERACTIVE,
            ThreadQos::UserInitiated => QOS_CLASS_USER_INITIATED,
            ThreadQos::Default => QOS_CLASS_DEFAULT,
            ThreadQos::Utility => QOS_CLASS_UTILITY,
            ThreadQos::Background => QOS_CLASS_BACKGROUND,
        };
        // SAFETY: POSIX/Darwin thread-self QoS hint with validated enum value and 0 relative priority.
        unsafe {
            let _ = pthread_set_qos_class_self_np(raw, 0);
        }
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        #[repr(C)]
        struct ThreadPowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }

        const THREAD_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
        const THREAD_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
        const THREAD_INFORMATION_CLASS_POWER_THROTTLING: u32 = 4;

        const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
        const THREAD_PRIORITY_NORMAL: i32 = 0;
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        const THREAD_PRIORITY_LOWEST: i32 = -2;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
            fn SetThreadInformation(
                thread: *mut std::ffi::c_void,
                info_class: u32,
                info: *const std::ffi::c_void,
                info_size: u32,
            ) -> i32;
        }

        let (prio, control_mask, state_mask) = match qos {
            ThreadQos::UserInteractive => (
                THREAD_PRIORITY_ABOVE_NORMAL,
                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                0,
            ),
            ThreadQos::UserInitiated => (
                THREAD_PRIORITY_NORMAL,
                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                0,
            ),
            ThreadQos::Default => (THREAD_PRIORITY_NORMAL, 0, 0),
            ThreadQos::Utility => (
                THREAD_PRIORITY_BELOW_NORMAL,
                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            ),
            ThreadQos::Background => (
                THREAD_PRIORITY_LOWEST,
                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            ),
        };

        let throttling = ThreadPowerThrottlingState {
            version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            control_mask,
            state_mask,
        };

        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for the calling thread, and
        // `throttling` matches `THREAD_POWER_THROTTLING_STATE` with exact `size_of` byte length.
        unsafe {
            let thread = GetCurrentThread();
            let _ = SetThreadPriority(thread, prio);
            let _ = SetThreadInformation(
                thread,
                THREAD_INFORMATION_CLASS_POWER_THROTTLING,
                (&raw const throttling).cast(),
                std::mem::size_of::<ThreadPowerThrottlingState>() as u32,
            );
        }
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "windows", not(miri))
    )))]
    {
        let _ = qos;
    }
}

/// Intersect requested domain OS CPU IDs with the current thread's allowed cpuset/cgroup mask,
/// returning a sorted, deduplicated list that never violates container CPU constraints.
#[cfg_attr(not(any(all(target_os = "linux", not(miri)), test)), allow(dead_code))]
fn intersect_allowed_cpus(requested: &[usize], allowed: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = requested
        .iter()
        .copied()
        .filter(|cpu| allowed.contains(cpu))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Query the logical OS CPU IDs the calling thread is currently permitted to run on.
///
/// - On **Linux**, queries `sched_getaffinity(0, ...)`.
/// - On **Windows**, queries `GetThreadGroupAffinity(GetCurrentThread(), ...)` and returns
///   `group * (usize::BITS) + bit` logical CPU IDs matching [`LocalityDomain::os_cpu_ids`].
/// - Returns `None` on macOS, Miri, or unsupported platforms.
pub fn current_thread_allowed_cpus() -> Option<Vec<usize>> {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        current_linux_allowed_cpus()
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        current_windows_allowed_cpus()
    }

    #[cfg(not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri))
    )))]
    {
        None
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
#[repr(C)]
struct WinGroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[cfg(all(target_os = "windows", not(miri)))]
fn current_windows_allowed_cpus() -> Option<Vec<usize>> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn GetThreadGroupAffinity(
            h_thread: *mut std::ffi::c_void,
            group_affinity: *mut WinGroupAffinity,
        ) -> i32;
    }

    let mut ga = WinGroupAffinity {
        mask: 0,
        group: 0,
        reserved: [0; 3],
    };
    // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle and `ga` matches `GROUP_AFFINITY`.
    let ok = unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut ga) };
    if ok == 0 || ga.mask == 0 {
        return None;
    }

    let group_bits = usize::BITS as usize;
    let base = (ga.group as usize).saturating_mul(group_bits);
    let mut cpus = Vec::new();
    let mut bits = ga.mask;
    while bits != 0 {
        let bit = bits.trailing_zeros() as usize;
        cpus.push(base + bit);
        bits &= bits - 1;
    }
    Some(cpus)
}

/// Pin the calling thread to the provided OS logical CPU IDs (typically one NUMA/LLC
/// locality domain so the OS keeps thread migration within local L3 cache and local DRAM).
///
/// - On **Linux**, intersects `os_cpu_ids` with the thread's current `sched_getaffinity` mask so
///   restricted cgroup / container cpuset masks are respected, then applies `sched_setaffinity`.
/// - On **Windows**, groups `os_cpu_ids` by Win32 processor group (`cpu_id / usize::BITS`),
///   respects `GetProcessAffinityMask` in Group 0, and applies `SetThreadGroupAffinity`.
/// - Returns `true` if affinity was applied. No-op (`false`) on macOS or Miri.
pub fn pin_current_thread_to_cpus(os_cpu_ids: &[usize]) -> bool {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        if os_cpu_ids.is_empty() {
            return false;
        }

        let effective: Vec<usize> = if let Some(allowed) = current_linux_allowed_cpus() {
            intersect_allowed_cpus(os_cpu_ids, &allowed)
        } else {
            let mut copy = os_cpu_ids.to_vec();
            copy.sort_unstable();
            copy.dedup();
            copy
        };

        if effective.is_empty() {
            return false;
        }

        let max_cpu = effective.iter().copied().max().unwrap_or(0);
        let word_bits = usize::BITS as usize;
        let words = ((max_cpu / word_bits) + 1).max(16);
        let mut mask = vec![0usize; words];

        for &cpu in &effective {
            mask[cpu / word_bits] |= 1usize << (cpu % word_bits);
        }

        unsafe extern "C" {
            fn sched_setaffinity(
                pid: std::ffi::c_int,
                cpusetsize: usize,
                mask: *const usize,
            ) -> std::ffi::c_int;
        }

        let bytes = mask.len() * std::mem::size_of::<usize>();

        // SAFETY: `pid == 0` targets the calling thread and `mask` holds `bytes` valid bytes.
        let rc = unsafe { sched_setaffinity(0, bytes, mask.as_ptr()) };
        rc == 0
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        if os_cpu_ids.is_empty() {
            return false;
        }

        let group_bits = usize::BITS as usize;
        let mut group_masks: std::collections::BTreeMap<u16, usize> =
            std::collections::BTreeMap::new();
        for &cpu in os_cpu_ids {
            let Ok(group) = u16::try_from(cpu / group_bits) else {
                continue;
            };
            let bit = cpu % group_bits;
            *group_masks.entry(group).or_insert(0) |= 1usize << bit;
        }

        // Select the processor group covering the largest number of requested logical CPUs
        // (lowest group index on ties); every LLC/CCD domain resides within one group.
        let Some((target_group, mut mask)) = group_masks
            .into_iter()
            .filter(|&(_, m)| m != 0)
            .max_by(|(ga, ma), (gb, mb)| ma.count_ones().cmp(&mb.count_ones()).then(gb.cmp(ga)))
        else {
            return false;
        };

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn GetProcessAffinityMask(
                h_process: *mut std::ffi::c_void,
                lp_process_affinity_mask: *mut usize,
                lp_system_affinity_mask: *mut usize,
            ) -> i32;
            fn SetThreadGroupAffinity(
                h_thread: *mut std::ffi::c_void,
                group_affinity: *const WinGroupAffinity,
                previous_group_affinity: *mut WinGroupAffinity,
            ) -> i32;
        }

        // Respect process-level affinity mask restrictions on Group 0.
        if target_group == 0 {
            let mut proc_mask: usize = 0;
            let mut sys_mask: usize = 0;
            // SAFETY: Valid pseudo-handle and writable out-pointers.
            let got = unsafe {
                GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask)
            };
            if got != 0 && proc_mask != 0 {
                mask &= proc_mask;
            }
        }

        if mask == 0 {
            return false;
        }

        let ga = WinGroupAffinity {
            mask,
            group: target_group,
            reserved: [0; 3],
        };
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle and `ga` matches `GROUP_AFFINITY`.
        let rc = unsafe { SetThreadGroupAffinity(GetCurrentThread(), &ga, std::ptr::null_mut()) };
        rc != 0
    }

    #[cfg(not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri))
    )))]
    {
        let _ = os_cpu_ids;
        false
    }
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
            if let Some(topo) = probe_macos() {
                return topo;
            }
        }
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            if let Some(topo) = probe_linux() {
                return topo;
            }
        }
        #[cfg(all(target_os = "windows", not(miri)))]
        {
            if let Some(topo) = probe_windows() {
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
        if let Some((_, l3)) = probe_windows_with_l3() {
            return l3;
        }
    }
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        if let Some(l3) =
            probe_linux_l3_cache_bytes(std::path::Path::new("/sys/devices/system/cpu"))
        {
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

#[cfg(all(target_os = "macos", not(miri)))]
fn probe_macos() -> Option<HardwareTopology> {
    use std::ffi::CString;

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }

    fn sysctl_u64(name: &str) -> Option<u64> {
        let cname = CString::new(name).ok()?;
        let mut val64 = 0u64;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: NUL-terminated sysctl key, valid writable stack buffer, read-only query.
        let rc = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                (&mut val64 as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            if len == 8 {
                return Some(val64);
            }
            if len == 4 {
                // On little-endian arm64/x86_64 macOS, a 4-byte u32 sysctl writes into the low 4 bytes.
                return Some(val64 as u32 as u64);
            }
        }
        // Retry explicitly as u32 in case kernel enforces exact buffer size.
        let mut val32 = 0u32;
        let mut len32 = std::mem::size_of::<u32>();
        // SAFETY: NUL-terminated sysctl key, valid writable stack buffer, read-only query.
        let rc32 = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                (&mut val32 as *mut u32).cast(),
                &mut len32,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc32 == 0 && len32 == 4 {
            Some(val32 as u64)
        } else {
            None
        }
    }

    fn sysctl_string(name: &str) -> Option<String> {
        let cname = CString::new(name).ok()?;
        let mut len = 0usize;
        // SAFETY: read-only size query for NUL-terminated sysctl name.
        if unsafe {
            sysctlbyname(
                cname.as_ptr(),
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } != 0
            || len == 0
        {
            return None;
        }
        let mut buf = vec![0u8; len];
        // SAFETY: `buf` has exact queried capacity `len`, read-only sysctl fill.
        if unsafe {
            sysctlbyname(
                cname.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } != 0
        {
            return None;
        }
        buf.truncate(len);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        let s = String::from_utf8_lossy(&buf).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    let brand = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into());
    let total_cpus = sysctl_u64("hw.ncpu")
        .or_else(|| sysctl_u64("hw.logicalcpu"))
        .map(|v| v as usize)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        });
    let nlevels = sysctl_u64("hw.nperflevels").unwrap_or(0) as usize;

    let mut levels = Vec::with_capacity(nlevels.max(1));
    if nlevels > 0 {
        for i in 0..nlevels {
            let prefix = format!("hw.perflevel{i}");
            let physical = sysctl_u64(&format!("{prefix}.physicalcpu")).unwrap_or(0) as usize;
            let logical = sysctl_u64(&format!("{prefix}.logicalcpu"))
                .map(|v| v as usize)
                .unwrap_or(physical);
            if physical == 0 && logical == 0 {
                continue;
            }
            let raw_name = sysctl_string(&format!("{prefix}.name")).unwrap_or_else(|| {
                match PerfTierKind::classify("", i, nlevels) {
                    PerfTierKind::Super => "Super".into(),
                    PerfTierKind::Performance => "Performance".into(),
                    PerfTierKind::Efficiency => "Efficiency".into(),
                    PerfTierKind::Unknown => format!("Level{i}"),
                }
            });
            let kind = PerfTierKind::classify(&raw_name, i, nlevels);
            let cpus_per_l2 = sysctl_u64(&format!("{prefix}.cpusperl2")).unwrap_or(0) as usize;
            let l2_cache_bytes = sysctl_u64(&format!("{prefix}.l2cachesize")).unwrap_or(0) as usize;
            let l1d_cache_bytes =
                sysctl_u64(&format!("{prefix}.l1dcachesize")).unwrap_or(0) as usize;
            let l1i_cache_bytes =
                sysctl_u64(&format!("{prefix}.l1icachesize")).unwrap_or(0) as usize;
            levels.push(PerfLevel {
                index: i,
                name: raw_name,
                kind,
                physical_cpus: physical.max(logical),
                logical_cpus: logical.max(physical),
                cpus_per_l2,
                l2_cache_bytes,
                l1d_cache_bytes,
                l1i_cache_bytes,
            });
        }
    }

    if levels.is_empty() {
        let physical = sysctl_u64("hw.physicalcpu")
            .map(|v| v as usize)
            .unwrap_or(total_cpus);
        let l2 = sysctl_u64("hw.l2cachesize").unwrap_or(0) as usize;
        let l1d = sysctl_u64("hw.l1dcachesize").unwrap_or(0) as usize;
        let l1i = sysctl_u64("hw.l1icachesize").unwrap_or(0) as usize;
        levels.push(PerfLevel {
            index: 0,
            name: "Performance".into(),
            kind: PerfTierKind::Performance,
            physical_cpus: physical.max(1),
            logical_cpus: total_cpus.max(1),
            cpus_per_l2: physical.max(1),
            l2_cache_bytes: l2,
            l1d_cache_bytes: l1d,
            l1i_cache_bytes: l1i,
        });
    }

    let has_sme = sysctl_u64("hw.optional.arm.FEAT_SME").unwrap_or(0) == 1;
    let has_sme2 = sysctl_u64("hw.optional.arm.FEAT_SME2").unwrap_or(0) == 1;
    let has_sme_f64 = sysctl_u64("hw.optional.arm.FEAT_SME_F64F64").unwrap_or(0) == 1;

    Some(HardwareTopology::from_levels(
        brand,
        total_cpus,
        levels,
        has_sme,
        has_sme2,
        has_sme_f64,
    ))
}

#[cfg(test)]
fn cap_linux_capacity_buckets(
    cap_buckets: &std::collections::BTreeMap<u32, usize>,
    max_cpus: usize,
) -> (usize, Vec<PerfLevel>) {
    let mut remaining = max_cpus.max(1);
    let mut ordered = Vec::new();
    for (&cap, &count) in cap_buckets.iter().rev() {
        if remaining == 0 {
            break;
        }
        let take = count.min(remaining);
        if take > 0 {
            ordered.push((cap, take));
            remaining -= take;
        }
    }
    let nlevels = ordered.len();
    let mut total = 0usize;
    let mut levels = Vec::with_capacity(nlevels);
    for (idx, (_cap, count)) in ordered.into_iter().enumerate() {
        total += count;
        let kind = PerfTierKind::classify("", idx, nlevels);
        let name = match kind {
            PerfTierKind::Super => "Super",
            PerfTierKind::Performance => "Performance",
            PerfTierKind::Efficiency => "Efficiency",
            PerfTierKind::Unknown => "Performance",
        };
        levels.push(PerfLevel {
            index: idx,
            name: name.to_string(),
            kind,
            physical_cpus: count,
            logical_cpus: count,
            cpus_per_l2: count,
            l2_cache_bytes: 0,
            l1d_cache_bytes: 0,
            l1i_cache_bytes: 0,
        });
    }
    (total, levels)
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn parse_linux_cpu_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();

    for part in spec.trim().split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }

        if let Some((lo_s, hi_s)) = token.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<usize>(), hi_s.trim().parse::<usize>())
                && lo <= hi
            {
                out.extend(lo..=hi);
            }
        } else if let Ok(cpu) = token.parse::<usize>() {
            out.push(cpu);
        }
    }

    out.sort_unstable();
    out.dedup();
    out
}

/// Decoded Linux AArch64 auxiliary-vector (`AT_HWCAP` / `AT_HWCAP2`) vector/matrix capabilities.
#[cfg_attr(not(any(all(target_os = "linux", not(miri)), test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LinuxArm64Caps {
    has_sve: bool,
    has_sme: bool,
    has_sme2: bool,
    has_sme_f64: bool,
}

/// Decode Linux AArch64 `AT_HWCAP` / `AT_HWCAP2` bitfields per Linux UAPI
/// `arch/arm64/include/uapi/asm/hwcap.h`.
#[cfg_attr(
    not(any(all(target_os = "linux", target_arch = "aarch64", not(miri)), test)),
    allow(dead_code)
)]
const fn parse_linux_arm64_hwcaps(hwcap: u64, hwcap2: u64) -> LinuxArm64Caps {
    const HWCAP_SVE: u64 = 1 << 22;
    const HWCAP2_SME: u64 = 1 << 23;
    const HWCAP2_SME_F64F64: u64 = 1 << 25;
    const HWCAP2_SME2: u64 = 1 << 37;

    LinuxArm64Caps {
        has_sve: (hwcap & HWCAP_SVE) != 0,
        has_sme: (hwcap2 & HWCAP2_SME) != 0,
        has_sme2: (hwcap2 & HWCAP2_SME2) != 0,
        has_sme_f64: (hwcap2 & HWCAP2_SME_F64F64) != 0,
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64", not(miri)))]
fn probe_linux_arm64_caps() -> LinuxArm64Caps {
    const AT_HWCAP: std::ffi::c_ulong = 16;
    const AT_HWCAP2: std::ffi::c_ulong = 26;

    unsafe extern "C" {
        fn getauxval(type_: std::ffi::c_ulong) -> std::ffi::c_ulong;
    }

    // SAFETY: `getauxval` is a read-only auxiliary-vector query returning 0 if a tag is absent.
    let hwcap = unsafe { getauxval(AT_HWCAP) } as u64;
    let hwcap2 = unsafe { getauxval(AT_HWCAP2) } as u64;
    parse_linux_arm64_hwcaps(hwcap, hwcap2)
}

#[cfg(all(target_os = "linux", not(target_arch = "aarch64"), not(miri)))]
fn probe_linux_arm64_caps() -> LinuxArm64Caps {
    LinuxArm64Caps::default()
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn parse_linux_size_bytes(spec: &str) -> usize {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return 0;
    }

    let (num_str, mult) = if let Some(s) = trimmed.strip_suffix(['K', 'k']) {
        (s, 1024usize)
    } else if let Some(s) = trimmed.strip_suffix(['M', 'm']) {
        (s, 1024 * 1024)
    } else if let Some(s) = trimmed.strip_suffix(['G', 'g']) {
        (s, 1024 * 1024 * 1024)
    } else {
        (trimmed, 1usize)
    };

    num_str
        .trim()
        .parse::<usize>()
        .ok()
        .map_or(0, |n| n.saturating_mul(mult))
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn parse_linux_core_type(spec: &str) -> Option<u32> {
    let lower = spec.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }

    if lower.contains("core") || lower == "64" || lower == "0x40" {
        return Some(1024);
    }

    if lower.contains("atom") || lower == "32" || lower == "0x20" {
        return Some(512);
    }

    None
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
struct LinuxCacheInfo {
    llc_key: Vec<usize>,
    l1d_bytes: usize,
    l1i_bytes: usize,
    l2_bytes: usize,
    l3_bytes: usize,
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn read_linux_cache_info(cpu_dir: &std::path::Path, fallback_cpu: usize) -> LinuxCacheInfo {
    use std::fs;

    let mut info = LinuxCacheInfo {
        llc_key: vec![fallback_cpu],
        l1d_bytes: 0,
        l1i_bytes: 0,
        l2_bytes: 0,
        l3_bytes: 0,
    };

    let cache_dir = cpu_dir.join("cache");
    let Ok(entries) = fs::read_dir(&cache_dir) else {
        return info;
    };

    let mut best_level = 0u32;

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        if !name.starts_with("index") {
            continue;
        }

        let level = fs::read_to_string(entry.path().join("level"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);

        let cache_type = fs::read_to_string(entry.path().join("type"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();

        let size_bytes = fs::read_to_string(entry.path().join("size"))
            .ok()
            .map_or(0, |s| parse_linux_size_bytes(&s));

        match (level, cache_type.as_str()) {
            (1, "data") => info.l1d_bytes = info.l1d_bytes.max(size_bytes),
            (1, "instruction") => info.l1i_bytes = info.l1i_bytes.max(size_bytes),
            (2, "unified" | "data") => info.l2_bytes = info.l2_bytes.max(size_bytes),
            (3, "unified" | "data") => info.l3_bytes = info.l3_bytes.max(size_bytes),
            _ => {}
        }

        if cache_type == "instruction" {
            continue;
        }

        let Ok(shared) = fs::read_to_string(entry.path().join("shared_cpu_list")) else {
            continue;
        };

        let parsed = parse_linux_cpu_list(&shared);
        if !parsed.is_empty() && level >= best_level {
            best_level = level;
            info.llc_key = parsed;
        }
    }

    info
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn probe_linux_l3_cache_bytes(cpu_root: &std::path::Path) -> Option<usize> {
    let entries = std::fs::read_dir(cpu_root).ok()?;
    let mut max_l3 = 0usize;
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        let Some(suffix) = name.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(cpu_id) = suffix.parse::<usize>() else {
            continue;
        };
        let cache = read_linux_cache_info(&entry.path(), cpu_id);
        max_l3 = max_l3.max(cache.l3_bytes);
    }
    Some(max_l3)
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn probe_linux_from_dirs(
    cpu_root: &std::path::Path,
    node_root: Option<&std::path::Path>,
    devices_root: Option<&std::path::Path>,
    allowed_cpus: Option<&[usize]>,
    available_cap: Option<usize>,
    arm_caps: LinuxArm64Caps,
) -> Option<HardwareTopology> {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;

    let allowed_set: Option<BTreeSet<usize>> =
        allowed_cpus.map(|list| list.iter().copied().collect());

    let mut cpu_to_numa: BTreeMap<usize, usize> = BTreeMap::new();
    if let Some(nroot) = node_root
        && let Ok(node_entries) = fs::read_dir(nroot)
    {
        for entry in node_entries.flatten() {
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else { continue };
            let Some(suffix) = name.strip_prefix("node") else {
                continue;
            };
            let Ok(node_id) = suffix.parse::<usize>() else {
                continue;
            };

            if let Ok(cpulist) = fs::read_to_string(entry.path().join("cpulist")) {
                for cpu in parse_linux_cpu_list(&cpulist) {
                    cpu_to_numa.insert(cpu, node_id);
                }
            }
        }
    }

    // Intel hybrid Linux x86_64 PMU lists: `/sys/devices/cpu_core/cpus` (P) and `cpu_atom/cpus` (E).
    let mut intel_p_cpus: BTreeSet<usize> = BTreeSet::new();
    let mut intel_e_cpus: BTreeSet<usize> = BTreeSet::new();
    if let Some(droot) = devices_root {
        if let Ok(s) = fs::read_to_string(droot.join("cpu_core/cpus")) {
            intel_p_cpus.extend(parse_linux_cpu_list(&s));
        }
        if let Ok(s) = fs::read_to_string(droot.join("cpu_atom/cpus")) {
            intel_e_cpus.extend(parse_linux_cpu_list(&s));
        }
    }

    struct CpuRecord {
        cpu_id: usize,
        core_key: (usize, usize),
        numa_node: usize,
        cache_key: Vec<usize>,
        l1d_bytes: usize,
        l1i_bytes: usize,
        l2_bytes: usize,
        explicit_cap: Option<u32>,
        hybrid_cap: Option<u32>,
        effective_cap: u32,
    }

    let entries = fs::read_dir(cpu_root).ok()?;
    let mut records = Vec::new();

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        let Some(suffix) = name.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(cpu_id) = suffix.parse::<usize>() else {
            continue;
        };

        if let Some(ref allowed) = allowed_set
            && !allowed.contains(&cpu_id)
        {
            continue;
        }

        let online_path = entry.path().join("online");
        if let Ok(online) = fs::read_to_string(online_path)
            && online.trim() == "0"
        {
            continue;
        }

        let explicit_cap = fs::read_to_string(entry.path().join("cpu_capacity"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());

        let topo_dir = entry.path().join("topology");
        let core_type_cap = fs::read_to_string(topo_dir.join("core_type"))
            .ok()
            .and_then(|s| parse_linux_core_type(&s));

        let hybrid_cap = core_type_cap.or_else(|| {
            if intel_p_cpus.contains(&cpu_id) {
                Some(1024)
            } else if intel_e_cpus.contains(&cpu_id) {
                Some(512)
            } else {
                None
            }
        });

        let core_key =
            if let Ok(siblings) = fs::read_to_string(topo_dir.join("thread_siblings_list")) {
                let parsed = parse_linux_cpu_list(&siblings);
                let primary = parsed.first().copied().unwrap_or(cpu_id);
                (0, primary)
            } else {
                let pkg = fs::read_to_string(topo_dir.join("physical_package_id"))
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let cid = fs::read_to_string(topo_dir.join("core_id"))
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(cpu_id);
                (pkg, cid)
            };

        let numa_node = cpu_to_numa.get(&cpu_id).copied().unwrap_or(0);
        let cache = read_linux_cache_info(&entry.path(), cpu_id);

        records.push(CpuRecord {
            cpu_id,
            core_key,
            numa_node,
            cache_key: cache.llc_key,
            l1d_bytes: cache.l1d_bytes,
            l1i_bytes: cache.l1i_bytes,
            l2_bytes: cache.l2_bytes,
            explicit_cap,
            hybrid_cap,
            effective_cap: 1024,
        });
    }

    if records.is_empty() {
        return None;
    }

    // Prefer `cpu_capacity` when it actually differentiates tiers (ARM big.LITTLE / 3-tier);
    // otherwise fall back to Intel hybrid `core_type` / `cpu_core` / `cpu_atom` classification.
    let explicit_distinct: BTreeSet<u32> = records.iter().filter_map(|r| r.explicit_cap).collect();
    let use_explicit_cap = explicit_distinct.len() > 1;

    for r in &mut records {
        r.effective_cap = if use_explicit_cap {
            r.explicit_cap.unwrap_or(1024)
        } else {
            r.hybrid_cap.or(r.explicit_cap).unwrap_or(1024)
        };
    }

    records.sort_by_key(|r| (std::cmp::Reverse(r.effective_cap), r.numa_node, r.cpu_id));

    let online_logical = records.len();
    let max_logical = available_cap.map_or(online_logical, |cap| online_logical.min(cap.max(1)));
    records.truncate(max_logical);

    // Group logical CPUs, distinct physical cores, and cache capacities by effective tier.
    type TierAccum = (BTreeSet<(usize, usize)>, usize, usize, usize, usize);
    let mut cap_tiers: BTreeMap<u32, TierAccum> = BTreeMap::new();

    for r in &records {
        let entry = cap_tiers.entry(r.effective_cap).or_default();
        entry.0.insert(r.core_key);
        entry.1 += 1;
        entry.2 = entry.2.max(r.l2_bytes);
        entry.3 = entry.3.max(r.l1d_bytes);
        entry.4 = entry.4.max(r.l1i_bytes);
    }

    let nlevels = cap_tiers.len();
    let mut cap_to_kind: BTreeMap<u32, PerfTierKind> = BTreeMap::new();
    let mut levels = Vec::with_capacity(nlevels);
    let mut total_logical = 0usize;

    for (idx, (&cap, (phys_set, logical_count, l2_bytes, l1d_bytes, l1i_bytes))) in
        cap_tiers.iter().rev().enumerate()
    {
        let kind = PerfTierKind::classify("", idx, nlevels);
        cap_to_kind.insert(cap, kind);
        total_logical += *logical_count;

        let name = match kind {
            PerfTierKind::Super => "Super",
            PerfTierKind::Performance => "Performance",
            PerfTierKind::Efficiency => "Efficiency",
            PerfTierKind::Unknown => "Performance",
        };

        levels.push(PerfLevel {
            index: idx,
            name: name.to_string(),
            kind,
            physical_cpus: phys_set.len().max(1),
            logical_cpus: *logical_count,
            cpus_per_l2: phys_set.len().max(1),
            l2_cache_bytes: *l2_bytes,
            l1d_cache_bytes: *l1d_bytes,
            l1i_cache_bytes: *l1i_bytes,
        });
    }

    // Build locality domains keyed by (is_eff, numa_node, cache_key, tier).
    // When no L3/cache sysfs files exist (cache_key is singleton [cpu_id]), collapse all CPUs
    // sharing the same (numa_node, tier) into one domain per NUMA node rather than 1-CPU domains.
    let has_shared_cache_info = records.iter().any(|r| r.cache_key.len() > 1);

    type DomainGroupKey = (bool, usize, Vec<usize>, u8);
    type DomainGroupVal = (PerfTierKind, BTreeSet<(usize, usize)>, Vec<usize>);
    let mut domain_groups: BTreeMap<DomainGroupKey, DomainGroupVal> = BTreeMap::new();

    for r in &records {
        let tier = cap_to_kind[&r.effective_cap];
        let tier_ord = match tier {
            PerfTierKind::Super => 0,
            PerfTierKind::Performance | PerfTierKind::Unknown => 1,
            PerfTierKind::Efficiency => 2,
        };
        let cache_key = if has_shared_cache_info {
            r.cache_key.clone()
        } else {
            Vec::new()
        };

        let key = (!tier.is_fast(), r.numa_node, cache_key, tier_ord);
        let entry = domain_groups
            .entry(key)
            .or_insert_with(|| (tier, BTreeSet::new(), Vec::new()));
        entry.1.insert(r.core_key);
        entry.2.push(r.cpu_id);
    }

    let mut domains = Vec::with_capacity(domain_groups.len());
    for (idx, ((_, numa_node, _, _), (tier, phys_set, mut os_cpus))) in
        domain_groups.into_iter().enumerate()
    {
        os_cpus.sort_unstable();
        os_cpus.dedup();
        domains.push(LocalityDomain {
            id: idx,
            numa_node,
            cache_group: idx,
            tier,
            physical_cpus: phys_set.len().max(1),
            os_cpu_ids: os_cpus,
        });
    }

    Some(
        HardwareTopology::from_levels_with_domains(
            "Linux CPU",
            total_logical,
            levels,
            domains,
            arm_caps.has_sme,
            arm_caps.has_sme2,
            arm_caps.has_sme_f64,
        )
        .with_sve(arm_caps.has_sve),
    )
}

#[cfg(all(test, not(miri)))]
fn probe_linux_from_dir(
    cpu_root: &std::path::Path,
    available_cap: Option<usize>,
) -> Option<HardwareTopology> {
    probe_linux_from_dirs(
        cpu_root,
        None,
        None,
        None,
        available_cap,
        LinuxArm64Caps::default(),
    )
}

#[cfg(all(target_os = "linux", not(miri)))]
fn current_linux_allowed_cpus() -> Option<Vec<usize>> {
    unsafe extern "C" {
        fn sched_getaffinity(
            pid: std::ffi::c_int,
            cpusetsize: usize,
            mask: *mut usize,
        ) -> std::ffi::c_int;
    }

    // Support up to 2048 logical CPUs without external libc crates.
    let word_bits = usize::BITS as usize;
    let words = (2048usize / word_bits).max(16);
    let mut mask = vec![0usize; words];
    let bytes = mask.len() * std::mem::size_of::<usize>();

    // SAFETY: `pid == 0` queries the calling thread into valid writable `mask`.
    let rc = unsafe { sched_getaffinity(0, bytes, mask.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }

    let mut allowed = Vec::new();
    for (w_idx, &word) in mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            allowed.push(w_idx * word_bits + bit);
            bits &= bits - 1;
        }
    }

    if allowed.is_empty() {
        None
    } else {
        Some(allowed)
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn read_linux_cpu_brand() -> Option<String> {
    if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some((key, val)) = line.split_once(':') {
                let k = key.trim();
                if k.eq_ignore_ascii_case("model name") || k.eq_ignore_ascii_case("Hardware") {
                    let v = val.trim();
                    if !v.is_empty() {
                        return Some(v.to_string());
                    }
                }
            }
        }
    }
    read_x86_brand_string()
}

#[cfg(all(target_os = "linux", not(miri)))]
fn probe_linux() -> Option<HardwareTopology> {
    let available = std::thread::available_parallelism().ok().map(usize::from);
    let allowed = current_linux_allowed_cpus();
    let node_root = std::path::Path::new("/sys/devices/system/node");
    let node_opt = node_root.exists().then_some(node_root);
    let devices_root = std::path::Path::new("/sys/devices");
    let devices_opt = devices_root.exists().then_some(devices_root);
    let arm_caps = probe_linux_arm64_caps();

    let mut topo = probe_linux_from_dirs(
        std::path::Path::new("/sys/devices/system/cpu"),
        node_opt,
        devices_opt,
        allowed.as_deref(),
        available,
        arm_caps,
    )?;
    if let Some(brand) = read_linux_cpu_brand() {
        topo.cpu_brand = brand;
    }
    Some(topo)
}

/// Parse a raw Windows `GetLogicalProcessorInformationEx(RelationAll, ...)` byte buffer into
/// [`HardwareTopology`], handling `RelationProcessorCore` (with `EfficiencyClass`),
/// `RelationNumaNode` / `RelationNumaNodeEx`, and `RelationCache` across processor groups.
///
/// `ptr_width` is `size_of::<usize>()` (`8` on 64-bit Windows, `4` on 32-bit Windows).
#[cfg(test)]
fn parse_windows_lpi_ex_bytes(buf: &[u8], ptr_width: usize) -> Option<HardwareTopology> {
    parse_windows_lpi_ex_with_l3(buf, ptr_width).map(|(topo, _)| topo)
}

#[cfg_attr(
    not(any(all(target_os = "windows", not(miri)), test)),
    allow(dead_code)
)]
fn parse_windows_lpi_ex_with_l3(buf: &[u8], ptr_width: usize) -> Option<(HardwareTopology, usize)> {
    use std::collections::{BTreeMap, BTreeSet};

    const RELATION_PROCESSOR_CORE: u32 = 0;
    const RELATION_NUMA_NODE: u32 = 1;
    const RELATION_CACHE: u32 = 2;
    const RELATION_NUMA_NODE_EX: u32 = 6;

    const CACHE_UNIFIED: u32 = 0;
    const CACHE_INSTRUCTION: u32 = 1;
    const CACHE_DATA: u32 = 2;

    if ptr_width != 4 && ptr_width != 8 {
        return None;
    }

    let ga_size = ptr_width + 8;
    let group_bits = ptr_width * 8;

    let read_u16 = |slice: &[u8], off: usize| -> Option<u16> {
        let bytes: [u8; 2] = slice.get(off..off + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(bytes))
    };
    let read_u32 = |slice: &[u8], off: usize| -> Option<u32> {
        let bytes: [u8; 4] = slice.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let read_mask = |slice: &[u8], off: usize| -> Option<u64> {
        if ptr_width == 8 {
            let bytes: [u8; 8] = slice.get(off..off + 8)?.try_into().ok()?;
            Some(u64::from_le_bytes(bytes))
        } else {
            let bytes: [u8; 4] = slice.get(off..off + 4)?.try_into().ok()?;
            Some(u32::from_le_bytes(bytes) as u64)
        }
    };

    let decode_group_masks = |rec: &[u8], base_off: usize, count: usize| -> Vec<usize> {
        let mut cpus = Vec::new();
        for g_idx in 0..count {
            let off = base_off + g_idx * ga_size;
            let Some(mut mask) = read_mask(rec, off) else {
                break;
            };
            let Some(group) = read_u16(rec, off + ptr_width) else {
                break;
            };
            let base_cpu = (group as usize).saturating_mul(group_bits);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                cpus.push(base_cpu + bit);
                mask &= mask - 1;
            }
        }
        cpus.sort_unstable();
        cpus.dedup();
        cpus
    };

    struct WinCore {
        core_id: usize,
        efficiency_class: u8,
        cpus: Vec<usize>,
    }

    let mut cores: Vec<WinCore> = Vec::new();
    let mut cpu_to_numa: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cpu_l1d: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cpu_l1i: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cpu_l2: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cpu_llc: BTreeMap<usize, (u8, Vec<usize>)> = BTreeMap::new();
    let mut max_l3_bytes: usize = 0;

    let mut offset = 0usize;
    while offset + 8 <= buf.len() {
        let rel = read_u32(buf, offset)?;
        let size = read_u32(buf, offset + 4)? as usize;
        if size < 8 || offset.saturating_add(size) > buf.len() {
            break;
        }
        let rec = &buf[offset..offset + size];
        offset += size;

        match rel {
            RELATION_PROCESSOR_CORE => {
                if rec.len() < 32 + ga_size {
                    continue;
                }
                let efficiency_class = rec[9];
                let group_count = (read_u16(rec, 30).unwrap_or(1) as usize).max(1);
                let cpus = decode_group_masks(rec, 32, group_count);
                if !cpus.is_empty() {
                    let core_id = cores.len();
                    cores.push(WinCore {
                        core_id,
                        efficiency_class,
                        cpus,
                    });
                }
            }
            RELATION_NUMA_NODE | RELATION_NUMA_NODE_EX => {
                if rec.len() < 32 + ga_size {
                    continue;
                }
                let node_num = read_u32(rec, 8).unwrap_or(0) as usize;
                let group_count = (read_u16(rec, 30).unwrap_or(1) as usize).max(1);
                for cpu in decode_group_masks(rec, 32, group_count) {
                    cpu_to_numa.insert(cpu, node_num);
                }
            }
            RELATION_CACHE => {
                if rec.len() < 40 + ga_size {
                    continue;
                }
                let level = rec[8];
                let cache_size = read_u32(rec, 12).unwrap_or(0) as usize;
                let cache_type = read_u32(rec, 16).unwrap_or(0);
                let group_count = (read_u16(rec, 38).unwrap_or(1) as usize).max(1);
                let cpus = decode_group_masks(rec, 40, group_count);

                for &cpu in &cpus {
                    match (level, cache_type) {
                        (1, CACHE_DATA) => {
                            let e = cpu_l1d.entry(cpu).or_insert(0);
                            *e = (*e).max(cache_size);
                        }
                        (1, CACHE_INSTRUCTION) => {
                            let e = cpu_l1i.entry(cpu).or_insert(0);
                            *e = (*e).max(cache_size);
                        }
                        (2, CACHE_UNIFIED | CACHE_DATA) => {
                            let e = cpu_l2.entry(cpu).or_insert(0);
                            *e = (*e).max(cache_size);
                        }
                        (3, CACHE_UNIFIED | CACHE_DATA) => {
                            max_l3_bytes = max_l3_bytes.max(cache_size);
                        }
                        _ => {}
                    }

                    if matches!(cache_type, CACHE_UNIFIED | CACHE_DATA) {
                        let update = cpu_llc
                            .get(&cpu)
                            .is_none_or(|(prev_lvl, _)| level >= *prev_lvl);
                        if update {
                            cpu_llc.insert(cpu, (level, cpus.clone()));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if cores.is_empty() {
        return None;
    }

    // Group physical cores & logical CPUs by Windows `EfficiencyClass` (higher = faster).
    type WinTierAccum = (usize, usize, usize, usize, usize);
    let mut tiers: BTreeMap<u8, WinTierAccum> = BTreeMap::new();
    let mut total_logical = 0usize;

    for core in &cores {
        let entry = tiers.entry(core.efficiency_class).or_default();
        entry.0 += 1;
        entry.1 += core.cpus.len();
        total_logical += core.cpus.len();

        for &cpu in &core.cpus {
            entry.2 = entry.2.max(cpu_l2.get(&cpu).copied().unwrap_or(0));
            entry.3 = entry.3.max(cpu_l1d.get(&cpu).copied().unwrap_or(0));
            entry.4 = entry.4.max(cpu_l1i.get(&cpu).copied().unwrap_or(0));
        }
    }

    let nlevels = tiers.len();
    let mut eff_to_kind: BTreeMap<u8, PerfTierKind> = BTreeMap::new();
    let mut levels = Vec::with_capacity(nlevels);

    for (idx, (&eff, &(phys, logical, l2_bytes, l1d_bytes, l1i_bytes))) in
        tiers.iter().rev().enumerate()
    {
        let kind = PerfTierKind::classify("", idx, nlevels);
        eff_to_kind.insert(eff, kind);
        let name = match kind {
            PerfTierKind::Super => "Super",
            PerfTierKind::Performance => "Performance",
            PerfTierKind::Efficiency => "Efficiency",
            PerfTierKind::Unknown => "Performance",
        };

        levels.push(PerfLevel {
            index: idx,
            name: name.to_string(),
            kind,
            physical_cpus: phys.max(1),
            logical_cpus: logical.max(phys),
            cpus_per_l2: phys.max(1),
            l2_cache_bytes: l2_bytes,
            l1d_cache_bytes: l1d_bytes,
            l1i_cache_bytes: l1i_bytes,
        });
    }

    let has_shared_llc = cpu_llc.values().any(|(_, list)| list.len() > 1);
    type WinDomainKey = (bool, usize, Vec<usize>, u8);
    type WinDomainVal = (PerfTierKind, BTreeSet<usize>, Vec<usize>);
    let mut domain_groups: BTreeMap<WinDomainKey, WinDomainVal> = BTreeMap::new();

    for core in &cores {
        let tier = eff_to_kind[&core.efficiency_class];
        let tier_ord = match tier {
            PerfTierKind::Super => 0,
            PerfTierKind::Performance | PerfTierKind::Unknown => 1,
            PerfTierKind::Efficiency => 2,
        };
        let first_cpu = core.cpus[0];
        let numa_node = cpu_to_numa.get(&first_cpu).copied().unwrap_or(0);
        let llc_key = if has_shared_llc {
            cpu_llc
                .get(&first_cpu)
                .map(|(_, list)| list.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let key = (!tier.is_fast(), numa_node, llc_key, tier_ord);
        let entry = domain_groups
            .entry(key)
            .or_insert_with(|| (tier, BTreeSet::new(), Vec::new()));
        entry.1.insert(core.core_id);
        entry.2.extend_from_slice(&core.cpus);
    }

    let mut domains = Vec::with_capacity(domain_groups.len());
    for (idx, ((_, numa_node, _, _), (tier, phys_set, mut os_cpus))) in
        domain_groups.into_iter().enumerate()
    {
        os_cpus.sort_unstable();
        os_cpus.dedup();
        domains.push(LocalityDomain {
            id: idx,
            numa_node,
            cache_group: idx,
            tier,
            physical_cpus: phys_set.len().max(1),
            os_cpu_ids: os_cpus,
        });
    }

    Some((
        HardwareTopology::from_levels_with_domains(
            "Windows CPU",
            total_logical,
            levels,
            domains,
            false,
            false,
            false,
        ),
        max_l3_bytes,
    ))
}

#[cfg(all(target_os = "windows", not(miri)))]
fn probe_windows_with_l3() -> Option<(HardwareTopology, usize)> {
    const RELATION_ALL: u32 = 0xffff;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }

    let mut len: u32 = 0;
    // SAFETY: Null buffer query requests the required byte length in `len`.
    unsafe {
        let _ = GetLogicalProcessorInformationEx(RELATION_ALL, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return None;
    }

    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` has exact byte capacity `len` for `GetLogicalProcessorInformationEx`.
    let rc = unsafe { GetLogicalProcessorInformationEx(RELATION_ALL, buf.as_mut_ptr(), &mut len) };
    if rc == 0 {
        return None;
    }

    let (mut topo, l3) = parse_windows_lpi_ex_with_l3(
        &buf[..(len as usize).min(buf.len())],
        std::mem::size_of::<usize>(),
    )?;
    if let Some(brand) = read_x86_brand_string() {
        topo.cpu_brand = brand;
    }
    Some((topo, l3))
}

#[cfg(all(target_os = "windows", not(miri)))]
fn probe_windows() -> Option<HardwareTopology> {
    probe_windows_with_l3().map(|(topo, _)| topo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_apple_m6_profile_sums_super_and_performance_for_fast_cores() {
        let levels = vec![
            PerfLevel {
                index: 0,
                name: "Super".into(),
                kind: PerfTierKind::classify("Super", 0, 3),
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
                kind: PerfTierKind::classify("Performance", 1, 3),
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
                kind: PerfTierKind::classify("Efficiency", 2, 3),
                physical_cpus: 6,
                logical_cpus: 6,
                cpus_per_l2: 6,
                l2_cache_bytes: 8 * 1024 * 1024,
                l1d_cache_bytes: 96 * 1024,
                l1i_cache_bytes: 160 * 1024,
            },
        ];
        let topo = HardwareTopology::from_levels("Apple M6", 12, levels, true, true, true);
        assert_eq!(topo.super_cores, 2);
        assert_eq!(topo.performance_cores, 4);
        assert_eq!(topo.fast_cores, 6);
        assert_eq!(topo.efficiency_cores, 6);
        assert_eq!(topo.total_cpus, 12);
        assert!(topo.is_heterogeneous());
        assert!(topo.supports_sme_f64());
        assert_eq!(topo.fast_l2_bytes(), 20 * 1024 * 1024);
        assert_eq!(topo.efficiency_l2_bytes(), 8 * 1024 * 1024);
    }

    #[test]
    fn two_tier_and_homogeneous_profiles_classify_cleanly() {
        let two_tier = HardwareTopology::from_levels(
            "Apple M4",
            10,
            vec![
                PerfLevel {
                    index: 0,
                    name: "Performance".into(),
                    kind: PerfTierKind::classify("Performance", 0, 2),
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
                    kind: PerfTierKind::classify("Efficiency", 1, 2),
                    physical_cpus: 6,
                    logical_cpus: 6,
                    cpus_per_l2: 6,
                    l2_cache_bytes: 4 * 1024 * 1024,
                    l1d_cache_bytes: 64 * 1024,
                    l1i_cache_bytes: 128 * 1024,
                },
            ],
            true,
            true,
            true,
        );
        assert_eq!(two_tier.super_cores, 0);
        assert_eq!(two_tier.performance_cores, 4);
        assert_eq!(two_tier.fast_cores, 4);
        assert_eq!(two_tier.efficiency_cores, 6);

        let one_tier = HardwareTopology::from_levels(
            "Homogeneous x86",
            8,
            vec![PerfLevel {
                index: 0,
                name: "Core".into(),
                kind: PerfTierKind::classify("Core", 0, 1),
                physical_cpus: 8,
                logical_cpus: 8,
                cpus_per_l2: 1,
                l2_cache_bytes: 1024 * 1024,
                l1d_cache_bytes: 32 * 1024,
                l1i_cache_bytes: 32 * 1024,
            }],
            false,
            false,
            false,
        );
        assert_eq!(one_tier.fast_cores, 8);
        assert_eq!(one_tier.efficiency_cores, 0);
        assert!(!one_tier.is_heterogeneous());
    }

    #[test]
    fn detect_host_topology_is_consistent_with_recommended_lanes() {
        let topo = HardwareTopology::detect();
        assert!(topo.total_cpus >= 1);
        assert!(topo.fast_cores >= 1);
        assert!(topo.fast_cores <= topo.total_cpus);
        assert_eq!(crate::recommended_performance_lanes(), topo.fast_cores);
        assert_eq!(
            topo.l3_cache_bytes(),
            HardwareTopology::host_l3_cache_bytes()
        );
        assert_eq!(
            crate::WorkScheduler::global().l3_cache_bytes(),
            topo.l3_cache_bytes()
        );
        assert_eq!(
            crate::SchedulerPolicy::default_for_host().l3_cache_bytes(),
            topo.l3_cache_bytes()
        );
        assert!(!topo.summary_line().is_empty());
    }

    #[test]
    fn linux_capacity_capping_respects_container_limit() {
        use std::collections::BTreeMap;

        let mut host = BTreeMap::new();
        host.insert(1024u32, 64usize);
        host.insert(512u32, 64usize);

        let (total2, levels2) = cap_linux_capacity_buckets(&host, 2);
        let topo2 = HardwareTopology::from_levels("Linux", total2, levels2, false, false, false);
        assert_eq!(topo2.total_cpus, 2);
        assert_eq!(topo2.fast_cores, 2);
        assert_eq!(topo2.efficiency_cores, 0);

        let mut heterog = BTreeMap::new();
        heterog.insert(1024u32, 4usize);
        heterog.insert(512u32, 8usize);
        let (total6, levels6) = cap_linux_capacity_buckets(&heterog, 6);
        let topo6 = HardwareTopology::from_levels("Linux", total6, levels6, false, false, false);
        assert_eq!(topo6.total_cpus, 6);
        assert_eq!(topo6.fast_cores, 4);
        assert_eq!(topo6.efficiency_cores, 2);
    }

    #[cfg(not(miri))]
    #[test]
    fn probe_linux_from_dir_skips_offline_cpus_and_caps_by_available() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cauldrun_linux_topo_{}_{}",
            std::process::id(),
            stamp
        ));
        fs::create_dir_all(&root).unwrap();

        let make_cpu = |idx: usize, online: Option<&str>, cap: &str| {
            let dir = root.join(format!("cpu{idx}"));
            fs::create_dir_all(&dir).unwrap();
            if let Some(val) = online {
                fs::write(dir.join("online"), val).unwrap();
            }
            fs::write(dir.join("cpu_capacity"), cap).unwrap();
        };

        make_cpu(0, None, "1024\n");
        make_cpu(1, Some("1\n"), "1024\n");
        make_cpu(2, Some("0\n"), "1024\n"); // offline -> must be skipped
        make_cpu(3, Some("1\n"), "512\n");
        make_cpu(4, Some("1\n"), "512\n");
        fs::create_dir_all(root.join("cpufreq")).unwrap();

        let uncapped = probe_linux_from_dir(&root, None).expect("uncapped linux probe");
        assert_eq!(uncapped.total_cpus, 4);
        assert_eq!(uncapped.fast_cores, 2);
        assert_eq!(uncapped.efficiency_cores, 2);

        let capped = probe_linux_from_dir(&root, Some(2)).expect("capped linux probe");
        assert_eq!(capped.total_cpus, 2);
        assert_eq!(capped.fast_cores, 2);
        assert_eq!(capped.efficiency_cores, 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(not(miri))]
    #[test]
    fn probe_linux_detects_numa_nodes_llc_domains_smt_and_cpuset_filter() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "cauldrun_linux_numa_{}_{}",
            std::process::id(),
            stamp
        ));
        let cpu_root = base.join("cpu");
        let node_root = base.join("node");
        fs::create_dir_all(&cpu_root).unwrap();
        fs::create_dir_all(&node_root).unwrap();

        // Simulate a 2-socket, 4-CCD, 8-physical-core / 16-SMT-thread server:
        // Node 0: CCD0 physical cores {0,1} (SMT pairs 0,8 and 1,9), CCD1 {2,3} (pairs 2,10 and 3,11)
        // Node 1: CCD2 physical cores {4,5} (SMT pairs 4,12 and 5,13), CCD3 {6,7} (pairs 6,14 and 7,15)
        fs::create_dir_all(node_root.join("node0")).unwrap();
        fs::create_dir_all(node_root.join("node1")).unwrap();
        fs::write(node_root.join("node0/cpulist"), "0-3,8-11\n").unwrap();
        fs::write(node_root.join("node1/cpulist"), "4-7,12-15\n").unwrap();

        let ccds = [
            ("0-1,8-9", &[0usize, 1, 8, 9][..]),
            ("2-3,10-11", &[2, 3, 10, 11][..]),
            ("4-5,12-13", &[4, 5, 12, 13][..]),
            ("6-7,14-15", &[6, 7, 14, 15][..]),
        ];

        for (shared_list, cpus) in ccds {
            for &cpu in cpus {
                let cdir = cpu_root.join(format!("cpu{cpu}"));
                let tdir = cdir.join("topology");
                let l3dir = cdir.join("cache/index3");
                fs::create_dir_all(&tdir).unwrap();
                fs::create_dir_all(&l3dir).unwrap();

                let primary = cpu % 8;
                let sib = primary + 8;
                fs::write(
                    tdir.join("thread_siblings_list"),
                    format!("{primary},{sib}\n"),
                )
                .unwrap();
                fs::write(l3dir.join("level"), "3\n").unwrap();
                fs::write(l3dir.join("type"), "Unified\n").unwrap();
                fs::write(l3dir.join("shared_cpu_list"), format!("{shared_list}\n")).unwrap();
            }
        }

        let topo = probe_linux_from_dirs(
            &cpu_root,
            Some(&node_root),
            None,
            None,
            None,
            LinuxArm64Caps::default(),
        )
        .expect("multi-NUMA linux probe");

        assert_eq!(topo.total_cpus, 16);
        assert_eq!(topo.physical_cores, 8);
        assert_eq!(
            topo.fast_cores, 8,
            "fast_cores must count physical cores, not SMT threads"
        );
        assert_eq!(topo.fast_logical_cpus(), 16);
        assert_eq!(topo.numa_nodes, 2);
        assert_eq!(topo.cache_domains, 4);
        assert!(topo.is_multi_domain());
        assert_eq!(topo.domains.len(), 4);
        assert_eq!(topo.domains[0].numa_node, 0);
        assert_eq!(topo.domains[1].numa_node, 0);
        assert_eq!(topo.domains[2].numa_node, 1);
        assert_eq!(topo.domains[3].numa_node, 1);
        assert!(topo.domains.iter().all(|d| d.physical_cpus == 2));

        // Verify cpuset / taskset affinity filtering restricts probe strictly to allowed CPUs.
        let filtered = probe_linux_from_dirs(
            &cpu_root,
            Some(&node_root),
            None,
            Some(&[0, 1, 8, 9]),
            None,
            LinuxArm64Caps::default(),
        )
        .expect("filtered probe");

        assert_eq!(filtered.total_cpus, 4);
        assert_eq!(filtered.physical_cores, 2);
        assert_eq!(filtered.fast_cores, 2);
        assert_eq!(filtered.numa_nodes, 1);
        assert_eq!(filtered.cache_domains, 1);

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(not(miri))]
    #[test]
    fn probe_linux_detects_intel_hybrid_pmu_core_type_and_caches() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "cauldrun_linux_intel_hybrid_{}_{}",
            std::process::id(),
            stamp
        ));
        let cpu_root = base.join("system/cpu");
        let devices_root = base.join("devices");
        fs::create_dir_all(&cpu_root).unwrap();
        fs::create_dir_all(devices_root.join("cpu_core")).unwrap();
        fs::create_dir_all(devices_root.join("cpu_atom")).unwrap();

        // Simulate Intel 4P (SMT: 0-7) + 4E (8-11) hybrid desktop CPU with PMU lists & caches.
        fs::write(devices_root.join("cpu_core/cpus"), "0-7\n").unwrap();
        fs::write(devices_root.join("cpu_atom/cpus"), "8-11\n").unwrap();

        for p_core in 0..4usize {
            let t0 = p_core * 2;
            let t1 = t0 + 1;
            for cpu in [t0, t1] {
                let cdir = cpu_root.join(format!("cpu{cpu}"));
                let tdir = cdir.join("topology");
                let l1d = cdir.join("cache/index0");
                let l2 = cdir.join("cache/index2");
                let l3 = cdir.join("cache/index3");
                fs::create_dir_all(&tdir).unwrap();
                fs::create_dir_all(&l1d).unwrap();
                fs::create_dir_all(&l2).unwrap();
                fs::create_dir_all(&l3).unwrap();

                fs::write(tdir.join("thread_siblings_list"), format!("{t0},{t1}\n")).unwrap();
                fs::write(l1d.join("level"), "1\n").unwrap();
                fs::write(l1d.join("type"), "Data\n").unwrap();
                fs::write(l1d.join("size"), "48K\n").unwrap();
                fs::write(l2.join("level"), "2\n").unwrap();
                fs::write(l2.join("type"), "Unified\n").unwrap();
                fs::write(l2.join("size"), "2048K\n").unwrap();
                fs::write(l3.join("level"), "3\n").unwrap();
                fs::write(l3.join("type"), "Unified\n").unwrap();
                fs::write(l3.join("shared_cpu_list"), "0-11\n").unwrap();
            }
        }

        for cpu in 8..12usize {
            let cdir = cpu_root.join(format!("cpu{cpu}"));
            let tdir = cdir.join("topology");
            let l2 = cdir.join("cache/index2");
            let l3 = cdir.join("cache/index3");
            fs::create_dir_all(&tdir).unwrap();
            fs::create_dir_all(&l2).unwrap();
            fs::create_dir_all(&l3).unwrap();

            fs::write(tdir.join("thread_siblings_list"), format!("{cpu}\n")).unwrap();
            fs::write(tdir.join("core_type"), "atom\n").unwrap();
            fs::write(l2.join("level"), "2\n").unwrap();
            fs::write(l2.join("type"), "Unified\n").unwrap();
            fs::write(l2.join("size"), "4M\n").unwrap();
            fs::write(l3.join("level"), "3\n").unwrap();
            fs::write(l3.join("type"), "Unified\n").unwrap();
            fs::write(l3.join("shared_cpu_list"), "0-11\n").unwrap();
        }

        let topo = probe_linux_from_dirs(
            &cpu_root,
            None,
            Some(&devices_root),
            None,
            None,
            LinuxArm64Caps::default(),
        )
        .expect("intel hybrid linux probe");

        assert_eq!(topo.total_cpus, 12);
        assert_eq!(topo.physical_cores, 8);
        assert_eq!(topo.fast_cores, 4);
        assert_eq!(topo.fast_logical_cpus(), 8);
        assert_eq!(topo.efficiency_cores, 4);
        assert!(topo.is_heterogeneous());
        assert_eq!(topo.fast_l2_bytes(), 2 * 1024 * 1024);
        assert_eq!(topo.efficiency_l2_bytes(), 4 * 1024 * 1024);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn linux_arm64_hwcaps_and_cgroup_cpuset_intersection_decode_accurately() {
        let none = parse_linux_arm64_hwcaps(0, 0);
        assert!(!none.has_sve && !none.has_sme && !none.has_sme2 && !none.has_sme_f64);

        let sve_only = parse_linux_arm64_hwcaps(1 << 22, 0);
        assert!(sve_only.has_sve);
        assert!(!sve_only.has_sme);

        let full_sme2 = parse_linux_arm64_hwcaps(1 << 22, (1 << 23) | (1 << 25) | (1 << 37));
        assert!(full_sme2.has_sve);
        assert!(full_sme2.has_sme);
        assert!(full_sme2.has_sme2);
        assert!(full_sme2.has_sme_f64);

        // Unrelated bit 26 (`HWCAP2_SME_I8I32`) must NOT falsely trigger `has_sme_f64`.
        let i8_only = parse_linux_arm64_hwcaps(0, (1 << 23) | (1 << 26));
        assert!(i8_only.has_sme);
        assert!(!i8_only.has_sme_f64);

        // Cgroup cpuset intersection keeps only allowed CPUs and returns empty on disjoint masks.
        assert_eq!(
            intersect_allowed_cpus(&[0, 1, 2, 3], &[2, 3, 4, 5]),
            vec![2, 3]
        );
        assert!(intersect_allowed_cpus(&[0, 1], &[4, 5]).is_empty());
    }

    #[test]
    fn windows_lpi_ex_parser_handles_hybrid_cores_caches_and_multigroup_numa() {
        fn push_ga_64(out: &mut Vec<u8>, mask: u64, group: u16) {
            out.extend_from_slice(&mask.to_le_bytes());
            out.extend_from_slice(&group.to_le_bytes());
            out.extend_from_slice(&[0u8; 6]);
        }

        fn push_core(out: &mut Vec<u8>, eff_class: u8, mask: u64, group: u16) {
            let size: u32 = 32 + 16;
            out.extend_from_slice(&0u32.to_le_bytes()); // RelationProcessorCore
            out.extend_from_slice(&size.to_le_bytes());
            out.push(if mask.count_ones() > 1 { 1 } else { 0 }); // Flags
            out.push(eff_class);
            out.extend_from_slice(&[0u8; 20]);
            out.extend_from_slice(&1u16.to_le_bytes()); // GroupCount = 1
            push_ga_64(out, mask, group);
        }

        fn push_numa(out: &mut Vec<u8>, node: u32, mask: u64, group: u16) {
            let size: u32 = 32 + 16;
            out.extend_from_slice(&1u32.to_le_bytes()); // RelationNumaNode
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&node.to_le_bytes());
            out.extend_from_slice(&[0u8; 18]);
            out.extend_from_slice(&1u16.to_le_bytes()); // GroupCount = 1
            push_ga_64(out, mask, group);
        }

        fn push_cache(
            out: &mut Vec<u8>,
            level: u8,
            cache_size: u32,
            cache_type: u32,
            mask: u64,
            group: u16,
        ) {
            let size: u32 = 40 + 16;
            out.extend_from_slice(&2u32.to_le_bytes()); // RelationCache
            out.extend_from_slice(&size.to_le_bytes());
            out.push(level);
            out.push(8); // associativity
            out.extend_from_slice(&64u16.to_le_bytes()); // line size
            out.extend_from_slice(&cache_size.to_le_bytes());
            out.extend_from_slice(&cache_type.to_le_bytes());
            out.extend_from_slice(&[0u8; 18]);
            out.extend_from_slice(&1u16.to_le_bytes()); // GroupCount = 1
            push_ga_64(out, mask, group);
        }

        // 1. Windows 11 Intel hybrid 4P (SMT: bits 0..8, eff=1) + 4E (bits 8..12, eff=0).
        let mut hybrid_buf = Vec::new();
        for p in 0..4u32 {
            let mask = 0b11u64 << (p * 2);
            push_core(&mut hybrid_buf, 1, mask, 0);
            push_cache(&mut hybrid_buf, 2, 2 * 1024 * 1024, 0, mask, 0);
        }
        for e in 0..4u32 {
            let mask = 1u64 << (8 + e);
            push_core(&mut hybrid_buf, 0, mask, 0);
        }
        push_cache(&mut hybrid_buf, 2, 4 * 1024 * 1024, 0, 0b1111 << 8, 0);
        push_cache(&mut hybrid_buf, 3, 36 * 1024 * 1024, 0, 0x0fff, 0);
        push_numa(&mut hybrid_buf, 0, 0x0fff, 0);

        let hybrid = parse_windows_lpi_ex_bytes(&hybrid_buf, 8).expect("windows hybrid");
        assert_eq!(hybrid.total_cpus, 12);
        assert_eq!(hybrid.physical_cores, 8);
        assert_eq!(hybrid.fast_cores, 4);
        assert_eq!(hybrid.fast_logical_cpus(), 8);
        assert_eq!(hybrid.efficiency_cores, 4);
        assert!(hybrid.is_heterogeneous());
        assert_eq!(hybrid.fast_l2_bytes(), 2 * 1024 * 1024);
        assert_eq!(hybrid.efficiency_l2_bytes(), 4 * 1024 * 1024);

        // 2. Multi-group 2-NUMA Windows server (Group 0 Node 0 + Group 1 Node 1, 2 CCDs each).
        let mut numa_buf = Vec::new();
        for g in 0..2u16 {
            push_numa(&mut numa_buf, u32::from(g), 0x00ff, g);
            for c in 0..4u32 {
                let mask = 0b11u64 << (c * 2);
                push_core(&mut numa_buf, 0, mask, g);
            }
            push_cache(&mut numa_buf, 3, 32 * 1024 * 1024, 0, 0x000f, g);
            push_cache(&mut numa_buf, 3, 32 * 1024 * 1024, 0, 0x00f0, g);
        }

        let numa = parse_windows_lpi_ex_bytes(&numa_buf, 8).expect("windows multi-group numa");
        assert_eq!(numa.total_cpus, 16);
        assert_eq!(numa.physical_cores, 8);
        assert_eq!(numa.fast_cores, 8);
        assert_eq!(numa.numa_nodes, 2);
        assert_eq!(numa.cache_domains, 4);
        assert!(numa.is_multi_domain());
        assert_eq!(numa.domains[2].numa_node, 1);
        assert!(
            numa.domains[2].os_cpu_ids.iter().all(|&id| id >= 64),
            "Group 1 CPUs must map to logical IDs >= 64"
        );

        // 3. Synthetic AMD Ryzen 7 9800X3D (Zen 5: 8C/16T, 1 MiB L2/core, 96 MiB L3/CCD).
        let mut zen5_buf = Vec::new();
        for c in 0..8u32 {
            let mask = 0b11u64 << (c * 2);
            push_core(&mut zen5_buf, 0, mask, 0);
            push_cache(&mut zen5_buf, 1, 48 * 1024, 2, mask, 0);
            push_cache(&mut zen5_buf, 1, 32 * 1024, 1, mask, 0);
            push_cache(&mut zen5_buf, 2, 1024 * 1024, 0, mask, 0);
        }
        push_cache(&mut zen5_buf, 3, 96 * 1024 * 1024, 0, 0xffff, 0);
        push_numa(&mut zen5_buf, 0, 0xffff, 0);

        let (zen5, l3_bytes) =
            parse_windows_lpi_ex_with_l3(&zen5_buf, 8).expect("windows zen5 9800x3d");
        assert_eq!(zen5.total_cpus, 16);
        assert_eq!(zen5.physical_cores, 8);
        assert_eq!(zen5.fast_cores, 8);
        assert_eq!(zen5.numa_nodes, 1);
        assert_eq!(zen5.cache_domains, 1);
        assert_eq!(zen5.fast_l2_bytes(), 1024 * 1024);
        assert_eq!(l3_bytes, 96 * 1024 * 1024);
        assert_eq!(zen5.domains[0].os_cpu_ids, (0..16).collect::<Vec<_>>());
    }

    #[cfg(not(miri))]
    #[test]
    fn linux_zen5_sysfs_probe_extracts_96mib_l3_and_single_ccd_domain() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cpu_root = std::env::temp_dir().join(format!(
            "cauldrun_zen5_linux_{}_{}",
            std::process::id(),
            stamp
        ));
        fs::create_dir_all(&cpu_root).unwrap();

        for core in 0..8usize {
            let t0 = core * 2;
            let t1 = t0 + 1;
            for cpu in [t0, t1] {
                let cdir = cpu_root.join(format!("cpu{cpu}"));
                let tdir = cdir.join("topology");
                let l1d = cdir.join("cache/index0");
                let l1i = cdir.join("cache/index1");
                let l2 = cdir.join("cache/index2");
                let l3 = cdir.join("cache/index3");
                fs::create_dir_all(&tdir).unwrap();
                fs::create_dir_all(&l1d).unwrap();
                fs::create_dir_all(&l1i).unwrap();
                fs::create_dir_all(&l2).unwrap();
                fs::create_dir_all(&l3).unwrap();

                fs::write(tdir.join("thread_siblings_list"), format!("{t0}-{t1}\n")).unwrap();
                fs::write(l1d.join("level"), "1\n").unwrap();
                fs::write(l1d.join("type"), "Data\n").unwrap();
                fs::write(l1d.join("size"), "48K\n").unwrap();
                fs::write(l1i.join("level"), "1\n").unwrap();
                fs::write(l1i.join("type"), "Instruction\n").unwrap();
                fs::write(l1i.join("size"), "32K\n").unwrap();
                fs::write(l2.join("level"), "2\n").unwrap();
                fs::write(l2.join("type"), "Unified\n").unwrap();
                fs::write(l2.join("size"), "1024K\n").unwrap();
                fs::write(l3.join("level"), "3\n").unwrap();
                fs::write(l3.join("type"), "Unified\n").unwrap();
                fs::write(l3.join("size"), "98304K\n").unwrap();
                fs::write(l3.join("shared_cpu_list"), "0-15\n").unwrap();
            }
        }

        let topo = probe_linux_from_dir(&cpu_root, None).expect("zen5 linux sysfs");
        let l3 = probe_linux_l3_cache_bytes(&cpu_root).expect("zen5 l3 bytes");
        assert_eq!(topo.total_cpus, 16);
        assert_eq!(topo.physical_cores, 8);
        assert_eq!(topo.fast_cores, 8);
        assert_eq!(topo.cache_domains, 1);
        assert_eq!(topo.fast_l2_bytes(), 1024 * 1024);
        assert_eq!(l3, 96 * 1024 * 1024);
        assert_eq!(topo.domains[0].os_cpu_ids, (0..16).collect::<Vec<_>>());

        let _ = fs::remove_dir_all(&cpu_root);
    }

    #[cfg(not(miri))]
    #[test]
    fn live_host_topology_l3_qos_and_affinity_pinning() {
        let topo = HardwareTopology::detect();
        let l3 = HardwareTopology::host_l3_cache_bytes();

        assert!(!topo.cpu_brand.is_empty());
        assert!(topo.total_cpus >= topo.physical_cores);
        assert!(topo.physical_cores >= 1);
        assert!(!topo.domains.is_empty());

        eprintln!(
            "[topology] {} | L3={:.1} MiB | domain0_cpus={:?}",
            topo.summary_line(),
            l3 as f64 / (1024.0 * 1024.0),
            topo.domains[0].os_cpu_ids
        );

        if topo.cpu_brand.contains("9800X3D") {
            assert_eq!(topo.total_cpus, 16);
            assert_eq!(topo.physical_cores, 8);
            assert_eq!(topo.fast_cores, 8);
            assert_eq!(topo.efficiency_cores, 0);
            assert_eq!(topo.numa_nodes, 1);
            assert_eq!(topo.cache_domains, 1);
            assert_eq!(topo.fast_l2_bytes(), 1024 * 1024);
            assert_eq!(l3, 96 * 1024 * 1024);
            assert_eq!(topo.domains[0].physical_cpus, 8);
            assert_eq!(topo.domains[0].os_cpu_ids.len(), 16);
        }

        // Exercise QoS (including Windows EcoQoS) and domain affinity pinning on a worker thread
        // so the test runner thread's own priority/affinity stays unmodified.
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        let dom_cpus = topo.domains[0].os_cpu_ids.clone();
        std::thread::spawn(move || {
            for qos in [
                ThreadQos::UserInteractive,
                ThreadQos::UserInitiated,
                ThreadQos::Default,
                ThreadQos::Utility,
                ThreadQos::Background,
            ] {
                set_current_thread_qos(qos);
            }
            set_current_thread_qos(ThreadQos::UserInitiated);

            #[cfg(any(target_os = "windows", target_os = "linux"))]
            if !dom_cpus.is_empty() {
                assert!(
                    pin_current_thread_to_cpus(&dom_cpus),
                    "domain affinity pinning must succeed on live Windows/Linux"
                );
                let after_dom = current_thread_allowed_cpus().expect("current_thread_allowed_cpus");
                assert!(!after_dom.is_empty());

                // Pin strictly to the first SMT core pair (up to 2 CPUs) and verify OS applied it.
                let subset: Vec<usize> = dom_cpus.iter().copied().take(2).collect();
                assert!(
                    pin_current_thread_to_cpus(&subset),
                    "subset affinity pinning must succeed"
                );
                let after_sub =
                    current_thread_allowed_cpus().expect("current_thread_allowed_cpus subset");
                assert_eq!(after_sub, subset);
            }
        })
        .join()
        .expect("topology worker thread must not panic");
    }
}
