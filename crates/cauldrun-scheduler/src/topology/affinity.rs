//! OS-native thread Quality-of-Service hints and CPU affinity pinning across macOS, Linux, and Windows.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(doc)]
use super::LocalityDomain;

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
pub(super) fn intersect_allowed_cpus(requested: &[usize], allowed: &[usize]) -> Vec<usize> {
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
        super::detect_linux::current_linux_allowed_cpus()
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

        let effective: Vec<usize> =
            if let Some(allowed) = super::detect_linux::current_linux_allowed_cpus() {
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
