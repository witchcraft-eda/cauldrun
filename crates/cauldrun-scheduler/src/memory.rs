//! OS available-memory probes for constructing system-aware [`cauldrun_core::MemoryBudget`]
//! ceilings across macOS (Mach `host_statistics64`), Linux (`/proc/meminfo`), and Windows
//! (`GlobalMemoryStatusEx`).
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_core::MemoryBudget;

/// Parse available system memory in bytes from Linux `/proc/meminfo` text.
///
/// Prefers the kernel-computed `MemAvailable` line and falls back to `MemFree + Buffers + Cached`
/// on older kernels. Pure Rust and testable on every platform (including Miri).
pub fn parse_linux_meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    let mut mem_available_kib: Option<u64> = None;
    let mut mem_free_kib: u64 = 0;
    let mut buffers_kib: u64 = 0;
    let mut cached_kib: u64 = 0;
    let mut saw_fallback = false;

    for line in meminfo.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };

        let val_kib = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok());
        let Some(kib) = val_kib else {
            continue;
        };

        match key.trim() {
            "MemAvailable" => mem_available_kib = Some(kib),
            "MemFree" => {
                mem_free_kib = kib;
                saw_fallback = true;
            }
            "Buffers" => {
                buffers_kib = kib;
                saw_fallback = true;
            }
            "Cached" => {
                cached_kib = kib;
                saw_fallback = true;
            }
            _ => {}
        }
    }

    if let Some(kib) = mem_available_kib {
        return Some(kib.saturating_mul(1024));
    }

    if saw_fallback {
        let sum_kib = mem_free_kib
            .saturating_add(buffers_kib)
            .saturating_add(cached_kib);
        return Some(sum_kib.saturating_mul(1024));
    }

    None
}

/// Probe currently available physical system memory in bytes (`None` under Miri or unsupported OS).
pub fn available_system_memory_bytes() -> Option<u64> {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        macos_available_memory_bytes()
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_linux_meminfo_available_bytes(&text)
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        windows_available_memory_bytes()
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    )))]
    {
        None
    }
}

/// Construct a [`MemoryBudget`] sized to `fraction` (`clamped to [0.05, 0.95]`) of currently
/// available OS memory, falling back to `fallback_bytes` when OS probing is unavailable.
pub fn system_memory_budget(fraction: f64, fallback_bytes: u64) -> MemoryBudget {
    let clamped = if fraction.is_finite() {
        fraction.clamp(0.05, 0.95)
    } else {
        0.5
    };

    let limit = available_system_memory_bytes()
        .map(|avail| ((avail as f64) * clamped) as u64)
        .filter(|&bytes| bytes > 0)
        .unwrap_or(fallback_bytes);

    MemoryBudget::new(limit)
}

#[cfg(all(target_os = "macos", not(miri)))]
fn macos_available_memory_bytes() -> Option<u64> {
    const HOST_VM_INFO64: i32 = 4;
    const HOST_VM_INFO64_REV1_COUNT: u32 = 38;

    #[repr(C)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    const _: () = assert!(
        std::mem::size_of::<VmStatistics64Rev1>() == (HOST_VM_INFO64_REV1_COUNT as usize) * 4
    );

    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info_out: *mut u32,
            host_info_out_cnt: *mut u32,
        ) -> i32;
    }

    let mut page_size: usize = 0;
    let mut stats = std::mem::MaybeUninit::<VmStatistics64Rev1>::zeroed();
    let mut count = HOST_VM_INFO64_REV1_COUNT;

    // SAFETY: `mach_host_self` returns the Mach host name port; `page_size` and `stats` are
    // properly aligned stack buffers with exact `HOST_VM_INFO64_REV1_COUNT` size (`38 * 4 B`).
    let (kr_page, kr_vm) = unsafe {
        let host = mach_host_self();
        let kp = host_page_size(host, &raw mut page_size);
        let kv = host_statistics64(
            host,
            HOST_VM_INFO64,
            stats.as_mut_ptr().cast::<u32>(),
            &raw mut count,
        );
        (kp, kv)
    };

    if kr_page != 0 || kr_vm != 0 || page_size == 0 {
        return None;
    }

    // SAFETY: `host_statistics64` returned `KERN_SUCCESS` (0) and filled the struct prefix.
    let stats = unsafe { stats.assume_init() };
    let avail_pages = u64::from(stats.free_count)
        .saturating_add(u64::from(stats.inactive_count))
        .saturating_add(u64::from(stats.purgeable_count));

    Some(avail_pages.saturating_mul(page_size as u64))
}

#[cfg(all(target_os = "windows", not(miri)))]
fn windows_available_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    // SAFETY: `status.dw_length` equals `size_of::<MemoryStatusEx>()`.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok != 0 && status.ull_avail_phys > 0 {
        Some(status.ull_avail_phys)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_linux_meminfo_handles_memavailable_and_legacy_fallback() {
        let modern = "\
MemTotal:       65536000 kB
MemFree:         8192000 kB
MemAvailable:   32768000 kB
Buffers:         1048576 kB
Cached:         16384000 kB
";
        assert_eq!(
            parse_linux_meminfo_available_bytes(modern),
            Some(32_768_000 * 1024)
        );

        let legacy = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
Buffers:          512000 kB
Cached:          4096000 kB
";
        assert_eq!(
            parse_linux_meminfo_available_bytes(legacy),
            Some((2_048_000 + 512_000 + 4_096_000) * 1024)
        );

        assert_eq!(parse_linux_meminfo_available_bytes(""), None);
    }

    #[cfg(all(
        any(target_os = "macos", target_os = "linux", target_os = "windows"),
        not(miri)
    ))]
    #[test]
    fn available_system_memory_probe_returns_nonzero_bytes_on_host() {
        let avail = available_system_memory_bytes().expect("host OS memory probe");
        assert!(avail >= 64 * 1024 * 1024, "unexpectedly tiny avail={avail}");
    }
}
