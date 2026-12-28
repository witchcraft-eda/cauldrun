//! Real OS interactive user-idle, discrete-GPU utilization, and RAPL power-cap probes feeding
//! [`crate::HardwareArbiter`] and polite background workstation scheduling.
//!
//! - **macOS:** `CoreGraphics` `CGEventSourceSecondsSinceLastEventType` for live keyboard/pointer
//!   idle time combined with `NSProcessInfo` [`ThermalState`].
//! - **Windows:** `user32.dll` `GetLastInputInfo` + `kernel32.dll` `GetTickCount64` for live
//!   interactive user idle time, live dynamic-FFI `dxgi.dll` (`IDXGIFactory1` / `IDXGIAdapter3`
//!   hardware LUID & local VRAM budget) + `pdh.dll` (`\GPU Engine(*engtype_3D*)\Utilization
//!   Percentage`) 3D-engine utilization polling, and `shell32.dll` `SHQueryUserNotificationState`
//!   for Direct3D fullscreen-exclusive detection.
//! - **Linux:** `/sys/class/drm/card*/device/gpu_busy_percent` (AMD `amdgpu` / DRM sysfs) and
//!   `/sys/class/powercap/intel-rapl*` power-limit telemetry.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::arbiter::DesktopGpuYieldState;
use crate::scheduler::CachePadded;
use crate::thermal::{ThermalState, detect_thermal_state};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// Default foreground interactive user-activity window (`15 s`): when OS input idle time is
/// below this threshold on a shared workstation, polite background batch GPU jobs yield cleanly.
pub const DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD: Duration = Duration::from_secs(15);

/// Default monotonic TTL cache window (`75 ms`, within the `50–100 ms` responsiveness band) for
/// [`default_os_gpu_yield_probe`], avoiding per-slice DXGI / PDH / DRM sysfs round-trips while
/// keeping hot-path reads lock-free (`< 5 ns`, zero heap allocations).
pub const DEFAULT_OS_GPU_YIELD_CACHE_TTL_MS: u64 = 75;

/// Combined host interactive-idle, discrete-GPU busy, RAPL power-limit, and thermal snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostIdleTelemetry {
    /// Elapsed time since the last OS keyboard/mouse/HID input event (`None` on headless hosts
    /// or targets without an interactive window server).
    pub user_idle: Option<Duration>,
    /// Peak discrete/integrated GPU busy percentage (`0..=100`) reported by OS DRM/GPU telemetry.
    pub gpu_busy_percent: Option<u8>,
    /// CPU package RAPL power limit in microwatts (`None` when unavailable).
    pub rapl_power_limit_uw: Option<u64>,
    /// Current host [`ThermalState`].
    pub thermal: ThermalState,
    /// Resulting polite workstation [`DesktopGpuYieldState`] classification.
    pub recommended_gpu_yield: DesktopGpuYieldState,
}

/// Pure-Rust parser for Linux `/sys/class/drm/card*/device/gpu_busy_percent` (`0..=100`).
pub fn parse_linux_gpu_busy_percent(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    let value = trimmed.parse::<u16>().ok()?;
    Some(value.min(100) as u8)
}

/// Pure-Rust parser for Linux `/sys/class/powercap/intel-rapl*/constraint_*_power_limit_uw`
/// (microwatts).
pub fn parse_linux_rapl_uw(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok()
}

/// Pure-Rust parser for Windows PDH / DXGI 3D-engine utilization counter text (`0.0..=100.0`).
pub fn parse_windows_gpu_engine_busy_pct(raw: &str) -> Option<u8> {
    let trimmed = raw.trim().trim_end_matches('%').trim();
    let val = trimmed.parse::<f64>().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }

    Some((val + 0.5).clamp(0.0, 100.0) as u8)
}

/// Extract `(luid_high, luid_low)` from a Windows PDH `\GPU Engine(...)` instance name such as
/// `pid_10912_luid_0x00000000_0x0001814C_phys_0_eng_0_engtype_3D`.
#[cfg_attr(
    not(any(all(target_os = "windows", not(miri)), test)),
    allow(dead_code)
)]
fn parse_windows_gpu_engine_luid(instance_name: &str) -> Option<(i32, u32)> {
    let lower = instance_name.to_ascii_lowercase();
    let after_luid = lower.split("luid_").nth(1)?;
    let mut parts = after_luid.split('_');
    let hi_str = parts.next()?.strip_prefix("0x")?;
    let lo_str = parts.next()?.strip_prefix("0x")?;
    let hi = u32::from_str_radix(hi_str, 16).ok()? as i32;
    let lo = u32::from_str_radix(lo_str, 16).ok()?;
    Some((hi, lo))
}

/// Extract the `(luid_high, luid_low, phys, eng)` engine identity from a Windows PDH
/// `\GPU Engine(...)` `engtype_3D` instance name so per-PID utilization rows sum cleanly per
/// physical 3D engine without double-counting across unrelated engines.
#[cfg_attr(
    not(any(all(target_os = "windows", not(miri)), test)),
    allow(dead_code)
)]
fn parse_windows_3d_engine_key(instance_name: &str) -> Option<(i32, u32, u32, u32)> {
    let lower = instance_name.to_ascii_lowercase();
    if !lower.contains("engtype_3d") {
        return None;
    }
    let (hi, lo) = parse_windows_gpu_engine_luid(&lower)?;
    let after_phys = lower.split("_phys_").nth(1)?;
    let phys = after_phys.split('_').next()?.parse::<u32>().ok()?;
    let after_eng = lower.split("_eng_").nth(1)?;
    let eng = after_eng.split('_').next()?.parse::<u32>().ok()?;
    Some((hi, lo, phys, eng))
}

/// Aggregate raw Windows PDH `\GPU Engine(*engtype_3D*)\Utilization Percentage` instance samples
/// into a peak hardware 3D-engine utilization percentage (`0..=100`).
///
/// When `hardware_luids` is `Some` and non-empty (from DXGI hardware adapter enumeration),
/// software renderers (such as Microsoft Basic Render Driver) are filtered out.
#[cfg_attr(
    not(any(all(target_os = "windows", not(miri)), test)),
    allow(dead_code)
)]
fn aggregate_windows_gpu_engine_3d_samples(
    samples: &[(&str, f64)],
    hardware_luids: Option<&[(i32, u32)]>,
) -> Option<u8> {
    let filter_luids = hardware_luids.filter(|l| !l.is_empty());
    let mut per_engine: std::collections::BTreeMap<(i32, u32, u32, u32), f64> =
        std::collections::BTreeMap::new();
    let mut matched_any = false;

    for &(name, val) in samples {
        if !val.is_finite() || val < 0.0 {
            continue;
        }
        let Some(key) = parse_windows_3d_engine_key(name) else {
            continue;
        };
        if let Some(allowed) = filter_luids
            && !allowed.contains(&(key.0, key.1))
        {
            continue;
        }
        matched_any = true;
        let acc = per_engine.entry(key).or_insert(0.0);
        *acc = (*acc + val).min(100.0);
    }

    if !matched_any {
        return None;
    }

    let peak = per_engine
        .values()
        .copied()
        .fold(0.0_f64, f64::max)
        .clamp(0.0, 100.0);
    Some((peak + 0.5).clamp(0.0, 100.0) as u8)
}

/// Classify host GPU busy percentage, interactive user idle duration, and [`ThermalState`] into
/// a polite [`DesktopGpuYieldState`].
#[inline]
pub fn classify_gpu_yield_state(
    gpu_busy_percent: Option<u8>,
    user_idle: Option<Duration>,
    active_idle_threshold: Duration,
    thermal: ThermalState,
) -> DesktopGpuYieldState {
    if matches!(thermal, ThermalState::Critical) {
        return DesktopGpuYieldState::FullscreenExclusive;
    }

    if let Some(busy) = gpu_busy_percent {
        if busy >= 80 {
            return DesktopGpuYieldState::FullscreenExclusive;
        }
        if busy >= 35 {
            return DesktopGpuYieldState::InteractiveForeground;
        }
    }

    if !active_idle_threshold.is_zero()
        && let Some(idle) = user_idle
        && idle < active_idle_threshold
    {
        return DesktopGpuYieldState::InteractiveForeground;
    }

    DesktopGpuYieldState::Available
}

/// Query elapsed time since the last interactive OS keyboard/pointer input event.
///
/// - **macOS:** queries `CoreGraphics::CGEventSourceSecondsSinceLastEventType`.
/// - **Windows:** queries `user32::GetLastInputInfo` against `kernel32::GetTickCount64`.
/// - **Linux / Miri / headless targets:** returns `None`.
pub fn system_idle_duration() -> Option<Duration> {
    #[cfg(miri)]
    {
        None
    }

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        sample_macos_idle_duration()
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        sample_windows_idle_duration()
    }

    #[cfg(all(not(target_os = "macos"), not(target_os = "windows"), not(miri)))]
    {
        None
    }
}

/// Query peak GPU busy percentage (`0..=100`) from host OS GPU telemetry when exposed.
///
/// - **Linux:** scans `/sys/class/drm/card*/device/gpu_busy_percent` (AMD `amdgpu` / DRM).
/// - **Windows:** queries live DXGI hardware adapter LUIDs (`dxgi.dll`) paired with Windows PDH
///   `\GPU Engine(*engtype_3D*)\Utilization Percentage` (`pdh.dll`) across hardware 3D engines.
/// - **Other targets / Miri:** returns `None`.
pub fn detect_gpu_busy_percent() -> Option<u8> {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        sample_linux_gpu_busy_percent()
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        sample_windows_gpu_busy_percent()
    }

    #[cfg(not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri))
    )))]
    {
        None
    }
}

/// Query package RAPL power limit in microwatts on Linux (`/sys/class/powercap/intel-rapl:0`).
pub fn detect_linux_rapl_power_limit_uw() -> Option<u64> {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let raw =
            std::fs::read_to_string("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw")
                .ok()?;
        parse_linux_rapl_uw(&raw)
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        None
    }
}

/// Sample a full [`HostIdleTelemetry`] snapshot using live OS probes and `active_idle_threshold`.
pub fn sample_host_idle_telemetry(active_idle_threshold: Duration) -> HostIdleTelemetry {
    let user_idle = system_idle_duration();
    let gpu_busy_percent = detect_gpu_busy_percent();
    let rapl_power_limit_uw = detect_linux_rapl_power_limit_uw();
    let thermal = detect_thermal_state();
    let base_yield =
        classify_gpu_yield_state(gpu_busy_percent, user_idle, active_idle_threshold, thermal);

    #[cfg(all(target_os = "windows", not(miri)))]
    let recommended_gpu_yield =
        merge_windows_foreground_yield_state(base_yield, sample_windows_dxgi_and_d3d_yield());

    #[cfg(not(all(target_os = "windows", not(miri))))]
    let recommended_gpu_yield = base_yield;

    HostIdleTelemetry {
        user_idle,
        gpu_busy_percent,
        rapl_power_limit_uw,
        thermal,
        recommended_gpu_yield,
    }
}

/// Detect the current polite workstation [`DesktopGpuYieldState`] directly from OS idle, GPU
/// busy percentage, and thermal probes.
pub fn detect_host_gpu_yield_state(active_idle_threshold: Duration) -> DesktopGpuYieldState {
    sample_host_idle_telemetry(active_idle_threshold).recommended_gpu_yield
}

const YIELD_CACHE_STATE_AVAILABLE: u64 = 1;
const YIELD_CACHE_STATE_INTERACTIVE: u64 = 2;
const YIELD_CACHE_STATE_FULLSCREEN: u64 = 3;
const YIELD_CACHE_STATE_MASK: u64 = 0b11;
const YIELD_CACHE_TS_MASK: u64 = (1u64 << 62) - 1;

#[inline]
const fn encode_cached_yield_state(state: DesktopGpuYieldState) -> u64 {
    match state {
        DesktopGpuYieldState::Available => YIELD_CACHE_STATE_AVAILABLE,
        DesktopGpuYieldState::InteractiveForeground => YIELD_CACHE_STATE_INTERACTIVE,
        DesktopGpuYieldState::FullscreenExclusive => YIELD_CACHE_STATE_FULLSCREEN,
    }
}

#[inline]
const fn decode_cached_yield_state(bits: u64) -> Option<DesktopGpuYieldState> {
    match bits {
        YIELD_CACHE_STATE_AVAILABLE => Some(DesktopGpuYieldState::Available),
        YIELD_CACHE_STATE_INTERACTIVE => Some(DesktopGpuYieldState::InteractiveForeground),
        YIELD_CACHE_STATE_FULLSCREEN => Some(DesktopGpuYieldState::FullscreenExclusive),
        _ => None,
    }
}

/// Lock-free monotonic TTL cache packing `(ts_ms << 2) | state_bits` into a single `AtomicU64`
/// with a single-flight `AtomicBool` refresh guard so concurrent threads never stampede DXGI/PDH
/// or OS sysfs probes when a TTL window expires.
struct GpuYieldTtlCache {
    packed: CachePadded<AtomicU64>,
    refreshing: CachePadded<AtomicBool>,
    ttl_ms: u64,
}

impl GpuYieldTtlCache {
    const fn new(ttl_ms: u64) -> Self {
        Self {
            packed: CachePadded::new(AtomicU64::new(0)),
            refreshing: CachePadded::new(AtomicBool::new(false)),
            ttl_ms,
        }
    }

    #[inline]
    fn get_or_refresh<FNow, FProbe>(
        &self,
        now_ms: u64,
        now_after: FNow,
        probe: FProbe,
    ) -> DesktopGpuYieldState
    where
        FNow: FnOnce() -> u64,
        FProbe: FnOnce() -> DesktopGpuYieldState,
    {
        let packed = self.packed.load(Ordering::Acquire);
        if let Some(cached) = decode_cached_yield_state(packed & YIELD_CACHE_STATE_MASK) {
            let cached_ms = packed >> 2;
            let cur_ms = now_ms & YIELD_CACHE_TS_MASK;
            if cur_ms.saturating_sub(cached_ms) < self.ttl_ms {
                return cached;
            }
        }
        self.refresh_slow(now_ms, now_after, probe)
    }

    #[cold]
    #[inline(never)]
    fn refresh_slow<FNow, FProbe>(
        &self,
        now_ms: u64,
        now_after: FNow,
        probe: FProbe,
    ) -> DesktopGpuYieldState
    where
        FNow: FnOnce() -> u64,
        FProbe: FnOnce() -> DesktopGpuYieldState,
    {
        if self
            .refreshing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let packed = self.packed.load(Ordering::Acquire);
            return decode_cached_yield_state(packed & YIELD_CACHE_STATE_MASK)
                .unwrap_or(DesktopGpuYieldState::Available);
        }

        struct RefreshGuard<'a>(&'a AtomicBool);
        impl Drop for RefreshGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = RefreshGuard(&self.refreshing);

        // Re-check after winning the single-flight guard in case a peer just finished publishing.
        let packed = self.packed.load(Ordering::Acquire);
        if let Some(cached) = decode_cached_yield_state(packed & YIELD_CACHE_STATE_MASK) {
            let cached_ms = packed >> 2;
            let cur_ms = now_ms & YIELD_CACHE_TS_MASK;
            if cur_ms.saturating_sub(cached_ms) < self.ttl_ms {
                return cached;
            }
        }

        let sampled = probe();
        let done_ms = now_after() & YIELD_CACHE_TS_MASK;
        let new_packed = (done_ms << 2) | encode_cached_yield_state(sampled);
        self.packed.store(new_packed, Ordering::Release);
        sampled
    }

    #[inline]
    fn invalidate(&self) {
        self.packed.store(0, Ordering::Release);
    }
}

static OS_GPU_YIELD_CACHE: GpuYieldTtlCache =
    GpuYieldTtlCache::new(DEFAULT_OS_GPU_YIELD_CACHE_TTL_MS);

#[cfg(all(target_os = "windows", not(miri)))]
#[inline]
fn windows_tick_count_ms() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetTickCount64() -> u64;
    }
    // SAFETY: `GetTickCount64` takes no pointers and reads monotonic milliseconds from
    // `KUSER_SHARED_DATA` without blocking or allocating.
    unsafe { GetTickCount64() }
}

#[inline]
fn monotonic_coarse_ms() -> u64 {
    #[cfg(all(target_os = "windows", not(miri)))]
    {
        windows_tick_count_ms()
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    {
        use std::ffi::{c_int, c_long};

        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: c_long,
        }

        const CLOCK_MONOTONIC_COARSE: c_int = 6;

        unsafe extern "C" {
            fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
        }

        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid aligned stack buffer for `clock_gettime(CLOCK_MONOTONIC_COARSE)`.
        if unsafe { clock_gettime(CLOCK_MONOTONIC_COARSE, &mut ts) } == 0 {
            let secs = u64::try_from(ts.tv_sec).unwrap_or(0);
            let nsecs = u64::try_from(ts.tv_nsec).unwrap_or(0);
            return secs.saturating_mul(1_000).saturating_add(nsecs / 1_000_000);
        }
        0
    }

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        // `CLOCK_UPTIME_RAW_APPROX` (`9` in macOS `<time.h>`) reads the XNU commpage cached
        // monotonic uptime in ~2–3 ns without a `cntvct_el0` serializing stall or `u128` division.
        const CLOCK_UPTIME_RAW_APPROX: std::ffi::c_int = 9;

        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock_id: std::ffi::c_int) -> u64;
        }

        // SAFETY: `clock_gettime_nsec_np` takes a scalar clock ID and returns monotonic nanoseconds.
        unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW_APPROX) / 1_000_000 }
    }

    #[cfg(not(any(
        all(target_os = "windows", not(miri)),
        all(target_os = "linux", target_pointer_width = "64", not(miri)),
        all(target_os = "macos", not(miri))
    )))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;

        static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();
        MONO_EPOCH
            .get_or_init(Instant::now)
            .elapsed()
            .as_millis()
            .min(u64::MAX as u128) as u64
    }
}

/// Clear the monotonic TTL cache backing [`default_os_gpu_yield_probe`] so the next call executes
/// a fresh OS probe immediately.
#[inline]
pub fn invalidate_os_gpu_yield_cache() {
    OS_GPU_YIELD_CACHE.invalidate();
}

/// Default zero-argument OS probe compatible with [`crate::register_desktop_gpu_yield_probe`].
///
/// Caches the live OS result behind a lock-free [`DEFAULT_OS_GPU_YIELD_CACHE_TTL_MS`] (`75 ms`)
/// monotonic TTL atomic timestamp with single-flight refresh protection so hot-path scheduler and
/// arbiter queries read cached state in `< 5 ns` with zero heap allocations and never stampede
/// Windows DXGI/PDH or Linux DRM sysfs.
#[inline]
pub fn default_os_gpu_yield_probe() -> DesktopGpuYieldState {
    OS_GPU_YIELD_CACHE.get_or_refresh(monotonic_coarse_ms(), monotonic_coarse_ms, || {
        detect_host_gpu_yield_state(DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD)
    })
}

#[cfg(all(target_os = "macos", not(miri)))]
fn sample_macos_idle_duration() -> Option<Duration> {
    const CG_EVENT_SOURCE_STATE_COMBINED_SESSION: i32 = 0;
    const CG_ANY_INPUT_EVENT_TYPE: u32 = u32::MAX;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventSourceSecondsSinceLastEventType(source_state: i32, event_type: u32) -> f64;
    }

    // SAFETY: `CGEventSourceSecondsSinceLastEventType` is a pure read-only CoreGraphics query
    // accepting plain scalar arguments and returning a double.
    let secs = unsafe {
        CGEventSourceSecondsSinceLastEventType(
            CG_EVENT_SOURCE_STATE_COMBINED_SESSION,
            CG_ANY_INPUT_EVENT_TYPE,
        )
    };

    if secs.is_finite() && secs >= 0.0 {
        Some(Duration::from_secs_f64(secs.min(1e9)))
    } else {
        None
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
fn sample_windows_idle_duration() -> Option<Duration> {
    #[repr(C)]
    struct LastInputInfo {
        cb_size: u32,
        dw_time: u32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetLastInputInfo(plii: *mut LastInputInfo) -> i32;
    }

    let mut info = LastInputInfo {
        cb_size: std::mem::size_of::<LastInputInfo>() as u32,
        dw_time: 0,
    };

    // SAFETY: `info` is validly initialized with `cb_size = size_of::<LastInputInfo>()`.
    let ok = unsafe { GetLastInputInfo(&mut info) };
    if ok == 0 {
        return None;
    }

    let now_ms = windows_tick_count_ms() as u32;
    let elapsed_ms = now_ms.wrapping_sub(info.dw_time);
    Some(Duration::from_millis(u64::from(elapsed_ms)))
}

#[cfg(all(target_os = "windows", not(miri)))]
fn merge_windows_foreground_yield_state(
    base: DesktopGpuYieldState,
    extra: DesktopGpuYieldState,
) -> DesktopGpuYieldState {
    match (base, extra) {
        (DesktopGpuYieldState::FullscreenExclusive, _)
        | (_, DesktopGpuYieldState::FullscreenExclusive) => {
            DesktopGpuYieldState::FullscreenExclusive
        }
        (DesktopGpuYieldState::InteractiveForeground, _)
        | (_, DesktopGpuYieldState::InteractiveForeground) => {
            DesktopGpuYieldState::InteractiveForeground
        }
        _ => DesktopGpuYieldState::Available,
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
mod win_gpu_probe {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
    }

    fn load_system_dll(name: &str) -> Option<*mut c_void> {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 DLL name; handle stays resident for
        // the lifetime of the process inside `OnceLock` tables.
        let h = unsafe { LoadLibraryW(wide.as_ptr()) };
        if h.is_null() { None } else { Some(h) }
    }

    unsafe fn get_proc(module: *mut c_void, symbol: &[u8]) -> Option<*const c_void> {
        debug_assert!(symbol.last() == Some(&0));
        // SAFETY: `module` is a valid loaded `HMODULE` and `symbol` is NUL-terminated ASCII.
        let p = unsafe { GetProcAddress(module, symbol.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }

    // ---- Dynamic DXGI (`dxgi.dll`) hardware adapter & local VRAM budget probe ----

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // `IID_IDXGIFactory1` = `{770aae78-f26f-4dba-a829-253c83d1b387}` (verified against Windows SDK `dxgi.h`)
    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    // `IID_IDXGIAdapter3` = `{645967A4-1392-4310-A798-8053CE3E93FD}` (verified against Windows SDK `dxgi1_4.h`)
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid_low: u32,
        adapter_luid_high: i32,
        flags: u32,
    }

    #[repr(C)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    struct ComObject(*mut c_void);

    impl ComObject {
        #[inline]
        unsafe fn vtbl(&self) -> *const *const c_void {
            // SAFETY: COM interface pointers point to an object whose first word is its vtable.
            unsafe { *(self.0.cast::<*const *const c_void>()) }
        }
    }

    impl Drop for ComObject {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `IUnknown::Release` is always COM vtable slot 2.
                unsafe {
                    let vtbl = self.vtbl();
                    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*vtbl.add(2));
                    let _ = release(self.0);
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) struct DxgiHardwareAdapterSample {
        pub(super) luid_high: i32,
        pub(super) luid_low: u32,
        pub(super) dedicated_vram_bytes: u64,
        pub(super) budget_bytes: u64,
        pub(super) current_usage_bytes: u64,
    }

    type CreateDxgiFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;

    fn create_dxgi_factory1_fn() -> Option<CreateDxgiFactory1Fn> {
        static FN: OnceLock<Option<CreateDxgiFactory1Fn>> = OnceLock::new();
        *FN.get_or_init(|| {
            let lib = load_system_dll("dxgi.dll")?;
            // SAFETY: Exact C ABI signature of `CreateDXGIFactory1` in `dxgi.h`.
            let sym = unsafe { get_proc(lib, b"CreateDXGIFactory1\0") }?;
            Some(unsafe { std::mem::transmute::<*const c_void, CreateDxgiFactory1Fn>(sym) })
        })
    }

    pub(super) fn probe_dxgi_hardware_adapters() -> Vec<DxgiHardwareAdapterSample> {
        let Some(create_factory) = create_dxgi_factory1_fn() else {
            return Vec::new();
        };

        let mut raw_factory: *mut c_void = ptr::null_mut();
        // SAFETY: Valid `IID_IDXGIFactory1` and writable out-pointer.
        let hr = unsafe { create_factory(&IID_IDXGIFACTORY1, &mut raw_factory) };
        if hr < 0 || raw_factory.is_null() {
            return Vec::new();
        }
        let factory = ComObject(raw_factory);
        let mut adapters = Vec::new();

        for idx in 0..16u32 {
            let mut raw_adapter: *mut c_void = ptr::null_mut();
            // SAFETY: `IDXGIFactory1::EnumAdapters1` is COM vtable slot 12 (verified against `dxgi.h`).
            let enum_hr = unsafe {
                let vtbl = factory.vtbl();
                let enum_fn: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                    std::mem::transmute(*vtbl.add(12));
                enum_fn(factory.0, idx, &mut raw_adapter)
            };
            if enum_hr < 0 || raw_adapter.is_null() {
                break;
            }
            let adapter = ComObject(raw_adapter);

            // SAFETY: `DxgiAdapterDesc1` is plain zeroable POD matching `DXGI_ADAPTER_DESC1`.
            let mut desc: DxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
            // SAFETY: `IDXGIAdapter1::GetDesc1` is COM vtable slot 10 (verified against `dxgi.h`).
            let desc_hr = unsafe {
                let vtbl = adapter.vtbl();
                let get_desc1: unsafe extern "system" fn(
                    *mut c_void,
                    *mut DxgiAdapterDesc1,
                ) -> i32 = std::mem::transmute(*vtbl.add(10));
                get_desc1(adapter.0, &mut desc)
            };
            if desc_hr < 0 || (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 {
                continue;
            }

            let mut budget_bytes = 0u64;
            let mut current_usage_bytes = 0u64;
            let mut raw_adapter3: *mut c_void = ptr::null_mut();
            // SAFETY: `IUnknown::QueryInterface` is COM vtable slot 0.
            let qi_hr = unsafe {
                let vtbl = adapter.vtbl();
                let qi: unsafe extern "system" fn(
                    *mut c_void,
                    *const Guid,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(*vtbl.add(0));
                qi(adapter.0, &IID_IDXGIADAPTER3, &mut raw_adapter3)
            };
            if qi_hr >= 0 && !raw_adapter3.is_null() {
                let adapter3 = ComObject(raw_adapter3);
                let mut mem_info = DxgiQueryVideoMemoryInfo {
                    budget: 0,
                    current_usage: 0,
                    available_for_reservation: 0,
                    current_reservation: 0,
                };
                // SAFETY: `IDXGIAdapter3::QueryVideoMemoryInfo` is COM vtable slot 14
                // (verified against `dxgi1_4.h`).
                let qm_hr = unsafe {
                    let vtbl = adapter3.vtbl();
                    let query_vmem: unsafe extern "system" fn(
                        *mut c_void,
                        u32,
                        u32,
                        *mut DxgiQueryVideoMemoryInfo,
                    ) -> i32 = std::mem::transmute(*vtbl.add(14));
                    query_vmem(
                        adapter3.0,
                        0,
                        DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                        &mut mem_info,
                    )
                };
                if qm_hr >= 0 {
                    budget_bytes = mem_info.budget;
                    current_usage_bytes = mem_info.current_usage;
                }
            }

            adapters.push(DxgiHardwareAdapterSample {
                luid_high: desc.adapter_luid_high,
                luid_low: desc.adapter_luid_low,
                dedicated_vram_bytes: desc.dedicated_video_memory as u64,
                budget_bytes,
                current_usage_bytes,
            });
        }

        adapters
    }

    fn cached_dxgi_hardware_luids() -> &'static [(i32, u32)] {
        static LUIDS: OnceLock<Vec<(i32, u32)>> = OnceLock::new();
        LUIDS.get_or_init(|| {
            probe_dxgi_hardware_adapters()
                .into_iter()
                .map(|a| (a.luid_high, a.luid_low))
                .collect()
        })
    }

    // ---- Dynamic `shell32.dll` `SHQueryUserNotificationState` fullscreen D3D probe ----

    type ShQueryUserNotificationStateFn = unsafe extern "system" fn(*mut i32) -> i32;

    fn sh_query_user_notification_state() -> Option<i32> {
        static FN: OnceLock<Option<ShQueryUserNotificationStateFn>> = OnceLock::new();
        let query_fn = (*FN.get_or_init(|| {
            let lib = load_system_dll("shell32.dll")?;
            // SAFETY: Exact C ABI signature of `SHQueryUserNotificationState` in `shellapi.h`.
            let sym = unsafe { get_proc(lib, b"SHQueryUserNotificationState\0") }?;
            Some(unsafe {
                std::mem::transmute::<*const c_void, ShQueryUserNotificationStateFn>(sym)
            })
        }))?;

        let mut state: i32 = 0;
        // SAFETY: Valid writable out-pointer.
        let hr = unsafe { query_fn(&mut state) };
        if hr >= 0 { Some(state) } else { None }
    }

    pub(super) fn probe_dxgi_and_d3d_yield_state() -> DesktopGpuYieldState {
        // `QUNS_RUNNING_D3D_FULL_SCREEN = 3`, `QUNS_PRESENTATION_MODE = 4`.
        if let Some(quns) = sh_query_user_notification_state() {
            if quns == 3 {
                return DesktopGpuYieldState::FullscreenExclusive;
            }
            if quns == 4 {
                return DesktopGpuYieldState::InteractiveForeground;
            }
        }

        // Check DXGI local VRAM oversubscription on hardware discrete GPUs (`>= 90%` of budget).
        for adapter in probe_dxgi_hardware_adapters() {
            if adapter.budget_bytes > 0 && adapter.dedicated_vram_bytes >= 512 * 1024 * 1024 {
                let pct = adapter
                    .current_usage_bytes
                    .saturating_mul(100)
                    .checked_div(adapter.budget_bytes)
                    .unwrap_or(0);
                if pct >= 90 {
                    return DesktopGpuYieldState::FullscreenExclusive;
                }
            }
        }

        DesktopGpuYieldState::Available
    }

    // ---- Dynamic PDH (`pdh.dll`) `\GPU Engine(*engtype_3D*)\Utilization Percentage` probe ----

    const PDH_ERROR_SUCCESS: i32 = 0;
    const PDH_MORE_DATA: i32 = 0x8000_07D2u32 as i32;
    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_CSTATUS_VALID_DATA: u32 = 0x0000_0000;
    const PDH_CSTATUS_NEW_DATA: u32 = 0x0000_0001;

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        double_value: f64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *const u16,
        fmt_value: PdhFmtCounterValue,
    }

    type PdhOpenQueryWFn = unsafe extern "system" fn(*const u16, usize, *mut *mut c_void) -> i32;
    type PdhAddEnglishCounterWFn =
        unsafe extern "system" fn(*mut c_void, *const u16, usize, *mut *mut c_void) -> i32;
    type PdhCollectQueryDataFn = unsafe extern "system" fn(*mut c_void) -> i32;
    type PdhGetFormattedCounterArrayWFn = unsafe extern "system" fn(
        *mut c_void,
        u32,
        *mut u32,
        *mut u32,
        *mut PdhFmtCounterValueItemW,
    ) -> i32;
    type PdhCloseQueryFn = unsafe extern "system" fn(*mut c_void) -> i32;

    struct PdhSymbols {
        open_query: PdhOpenQueryWFn,
        add_english_counter: PdhAddEnglishCounterWFn,
        collect_query_data: PdhCollectQueryDataFn,
        get_formatted_counter_array: PdhGetFormattedCounterArrayWFn,
        close_query: PdhCloseQueryFn,
    }

    // SAFETY: All fields are immutable process-wide DLL function pointers backed by `pdh.dll`.
    unsafe impl Send for PdhSymbols {}
    unsafe impl Sync for PdhSymbols {}

    impl PdhSymbols {
        fn load() -> Option<&'static Self> {
            static SYMS: OnceLock<Option<PdhSymbols>> = OnceLock::new();
            SYMS.get_or_init(|| {
                let lib = load_system_dll("pdh.dll")?;
                // SAFETY: Exact C ABI signatures verified against Windows SDK `Pdh.h`.
                unsafe {
                    Some(PdhSymbols {
                        open_query: std::mem::transmute::<*const c_void, PdhOpenQueryWFn>(
                            get_proc(lib, b"PdhOpenQueryW\0")?,
                        ),
                        add_english_counter: std::mem::transmute::<
                            *const c_void,
                            PdhAddEnglishCounterWFn,
                        >(get_proc(
                            lib,
                            b"PdhAddEnglishCounterW\0",
                        )?),
                        collect_query_data: std::mem::transmute::<
                            *const c_void,
                            PdhCollectQueryDataFn,
                        >(get_proc(
                            lib,
                            b"PdhCollectQueryData\0",
                        )?),
                        get_formatted_counter_array: std::mem::transmute::<
                            *const c_void,
                            PdhGetFormattedCounterArrayWFn,
                        >(get_proc(
                            lib,
                            b"PdhGetFormattedCounterArrayW\0",
                        )?),
                        close_query: std::mem::transmute::<*const c_void, PdhCloseQueryFn>(
                            get_proc(lib, b"PdhCloseQuery\0")?,
                        ),
                    })
                }
            })
            .as_ref()
        }
    }

    struct WindowsPdhGpu3dSampler {
        syms: &'static PdhSymbols,
        query: *mut c_void,
        counter: *mut c_void,
        scratch: Vec<u8>,
        last_collect: Instant,
        last_sample: Option<u8>,
    }

    // SAFETY: Access is serialized inside a `Mutex<Option<WindowsPdhGpu3dSampler>>`.
    unsafe impl Send for WindowsPdhGpu3dSampler {}

    impl Drop for WindowsPdhGpu3dSampler {
        fn drop(&mut self) {
            if !self.query.is_null() {
                // SAFETY: `self.query` came from `PdhOpenQueryW` and is owned uniquely here.
                unsafe {
                    let _ = (self.syms.close_query)(self.query);
                }
            }
        }
    }

    impl WindowsPdhGpu3dSampler {
        fn open() -> Option<Self> {
            let syms = PdhSymbols::load()?;
            let mut query: *mut c_void = ptr::null_mut();
            // SAFETY: Valid out-pointer for real-time PDH query.
            if unsafe { (syms.open_query)(ptr::null(), 0, &mut query) } != PDH_ERROR_SUCCESS
                || query.is_null()
            {
                return None;
            }

            let counter_path: Vec<u16> = "\\GPU Engine(*engtype_3D*)\\Utilization Percentage"
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let mut counter: *mut c_void = ptr::null_mut();
            // SAFETY: Valid open `query` and NUL-terminated UTF-16 English counter path.
            let add_rc = unsafe {
                (syms.add_english_counter)(query, counter_path.as_ptr(), 0, &mut counter)
            };
            if add_rc != PDH_ERROR_SUCCESS || counter.is_null() {
                // SAFETY: Clean up `query` on failure.
                unsafe {
                    let _ = (syms.close_query)(query);
                }
                return None;
            }

            // Collect baseline tick so the next sample can compute a rate delta.
            // SAFETY: Valid open `query`.
            let _ = unsafe { (syms.collect_query_data)(query) };

            Some(Self {
                syms,
                query,
                counter,
                scratch: Vec::with_capacity(16 * 1024),
                last_collect: Instant::now(),
                last_sample: None,
            })
        }

        fn sample_busy_percent(&mut self) -> Option<u8> {
            let elapsed = self.last_collect.elapsed();
            if let Some(cached) = self.last_sample
                && elapsed < Duration::from_millis(100)
            {
                return Some(cached);
            }

            // PDH rate counters require two distinct ticks separated in time. On the initial cold
            // sample right after opening the query, wait briefly so we return a live measurement.
            if self.last_sample.is_none() && elapsed < Duration::from_millis(20) {
                std::thread::sleep(Duration::from_millis(25));
            }

            // SAFETY: `self.query` is a valid open `PDH_HQUERY`.
            if unsafe { (self.syms.collect_query_data)(self.query) } != PDH_ERROR_SUCCESS {
                return self.last_sample;
            }
            self.last_collect = Instant::now();

            let mut buf_size: u32 = 0;
            let mut item_count: u32 = 0;
            // SAFETY: Null buffer query returns required `buf_size` and `item_count`.
            let rc = unsafe {
                (self.syms.get_formatted_counter_array)(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut buf_size,
                    &mut item_count,
                    ptr::null_mut(),
                )
            };
            if rc != PDH_MORE_DATA || buf_size == 0 || item_count == 0 {
                return self.last_sample;
            }

            let needed = (buf_size as usize).saturating_add(16);
            if self.scratch.len() < needed {
                self.scratch.resize(needed, 0);
            }
            let align = std::mem::align_of::<PdhFmtCounterValueItemW>();
            let base_ptr = self.scratch.as_mut_ptr();
            let align_off = base_ptr.align_offset(align);
            if align_off.saturating_add(buf_size as usize) > self.scratch.len() {
                self.scratch
                    .resize(align_off + buf_size as usize + align, 0);
            }
            let aligned_ptr =
                // SAFETY: `scratch` has been resized to accommodate `align_off + buf_size`.
                unsafe { self.scratch.as_mut_ptr().add(self.scratch.as_mut_ptr().align_offset(align)) };

            let mut actual_bytes = buf_size;
            let mut actual_count: u32 = 0;
            // SAFETY: `aligned_ptr` is properly aligned for `PdhFmtCounterValueItemW` and holds
            // `actual_bytes` writable bytes.
            let rc2 = unsafe {
                (self.syms.get_formatted_counter_array)(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut actual_bytes,
                    &mut actual_count,
                    aligned_ptr.cast::<PdhFmtCounterValueItemW>(),
                )
            };
            if rc2 != PDH_ERROR_SUCCESS || actual_count == 0 {
                return self.last_sample;
            }

            let max_items =
                (actual_bytes as usize) / std::mem::size_of::<PdhFmtCounterValueItemW>();
            let count = (actual_count as usize).min(max_items);
            // SAFETY: `PdhGetFormattedCounterArrayW` populated `count` contiguous items starting at
            // `aligned_ptr` with valid NUL-terminated UTF-16 `sz_name` pointers pointing inside the
            // same buffer.
            let items = unsafe {
                std::slice::from_raw_parts(aligned_ptr.cast::<PdhFmtCounterValueItemW>(), count)
            };

            let mut parsed: Vec<(String, f64)> = Vec::with_capacity(count);
            for item in items {
                let status = item.fmt_value.c_status;
                if (status != PDH_CSTATUS_VALID_DATA && status != PDH_CSTATUS_NEW_DATA)
                    || item.sz_name.is_null()
                {
                    continue;
                }
                // SAFETY: `sz_name` is a NUL-terminated UTF-16 string owned by `self.scratch`.
                let name = unsafe {
                    let mut len = 0usize;
                    while *item.sz_name.add(len) != 0 && len < 512 {
                        len += 1;
                    }
                    String::from_utf16_lossy(std::slice::from_raw_parts(item.sz_name, len))
                };
                parsed.push((name, item.fmt_value.double_value));
            }

            let borrowed: Vec<(&str, f64)> = parsed.iter().map(|(s, v)| (s.as_str(), *v)).collect();
            let hw_luids = cached_dxgi_hardware_luids();
            let pct = aggregate_windows_gpu_engine_3d_samples(
                &borrowed,
                (!hw_luids.is_empty()).then_some(hw_luids),
            );
            if pct.is_some() {
                self.last_sample = pct;
            }
            pct.or(self.last_sample)
        }
    }

    pub(super) fn sample_pdh_gpu_3d_busy_percent() -> Option<u8> {
        static SAMPLER: OnceLock<Mutex<Option<WindowsPdhGpu3dSampler>>> = OnceLock::new();
        let mu = SAMPLER.get_or_init(|| Mutex::new(WindowsPdhGpu3dSampler::open()));
        let mut guard = mu.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut()?.sample_busy_percent()
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
fn sample_windows_gpu_busy_percent() -> Option<u8> {
    win_gpu_probe::sample_pdh_gpu_3d_busy_percent()
}

#[cfg(all(target_os = "windows", not(miri)))]
fn sample_windows_dxgi_and_d3d_yield() -> DesktopGpuYieldState {
    win_gpu_probe::probe_dxgi_and_d3d_yield_state()
}

#[cfg(all(target_os = "linux", not(miri)))]
fn sample_linux_gpu_busy_percent() -> Option<u8> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut peak: Option<u8> = None;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }

        let busy_path = entry.path().join("device").join("gpu_busy_percent");
        if let Ok(raw) = std::fs::read_to_string(busy_path)
            && let Some(pct) = parse_linux_gpu_busy_percent(&raw)
        {
            peak = Some(peak.map_or(pct, |cur| cur.max(pct)));
        }
    }

    peak
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_and_windows_telemetry_parsers_handle_valid_and_malformed_inputs() {
        assert_eq!(parse_linux_gpu_busy_percent("42\n"), Some(42));
        assert_eq!(parse_linux_gpu_busy_percent("120"), Some(100));
        assert_eq!(parse_linux_gpu_busy_percent("abc"), None);

        assert_eq!(parse_linux_rapl_uw("170000000\n"), Some(170_000_000));
        assert_eq!(parse_linux_rapl_uw(""), None);

        assert_eq!(parse_windows_gpu_engine_busy_pct("87.6%"), Some(88));
        assert_eq!(parse_windows_gpu_engine_busy_pct("0.0"), Some(0));
        assert_eq!(parse_windows_gpu_engine_busy_pct("-1.0"), None);
    }

    #[test]
    fn classify_gpu_yield_state_prioritizes_thermals_gpu_busy_and_user_activity() {
        let thr = Duration::from_secs(15);

        assert_eq!(
            classify_gpu_yield_state(
                Some(5),
                Some(Duration::from_secs(60)),
                thr,
                ThermalState::Nominal
            ),
            DesktopGpuYieldState::Available
        );

        assert_eq!(
            classify_gpu_yield_state(
                Some(40),
                Some(Duration::from_secs(60)),
                thr,
                ThermalState::Nominal
            ),
            DesktopGpuYieldState::InteractiveForeground
        );

        assert_eq!(
            classify_gpu_yield_state(
                Some(85),
                Some(Duration::from_secs(60)),
                thr,
                ThermalState::Nominal
            ),
            DesktopGpuYieldState::FullscreenExclusive
        );

        assert_eq!(
            classify_gpu_yield_state(
                Some(0),
                Some(Duration::from_secs(2)),
                thr,
                ThermalState::Nominal
            ),
            DesktopGpuYieldState::InteractiveForeground
        );

        assert_eq!(
            classify_gpu_yield_state(
                Some(0),
                Some(Duration::from_secs(300)),
                thr,
                ThermalState::Critical
            ),
            DesktopGpuYieldState::FullscreenExclusive
        );
    }

    #[test]
    fn windows_pdh_3d_engine_parser_and_dxgi_luid_aggregator_work_cross_platform() {
        assert_eq!(
            parse_windows_gpu_engine_luid(
                "pid_10912_luid_0x00000000_0x0001814C_phys_0_eng_0_engtype_3D"
            ),
            Some((0, 0x0001_814C))
        );
        assert_eq!(parse_windows_gpu_engine_luid("malformed_instance"), None);

        let rx9070_luid = (0i32, 0x0001_814Cu32);
        let sw_warp_luid = (0i32, 0x0000_0001u32);
        let samples = [
            // Two processes sharing RX 9070 XT 3D engine 0 -> sums to 62.4% (rounds to 62).
            (
                "pid_1001_luid_0x00000000_0x0001814C_phys_0_eng_0_engtype_3D",
                22.1,
            ),
            (
                "pid_1002_luid_0x00000000_0x0001814C_phys_0_eng_0_engtype_3D",
                40.3,
            ),
            // Compute / Copy engine must be ignored for foreground-3D yield.
            (
                "pid_2000_luid_0x00000000_0x0001814C_phys_0_eng_1_engtype_Compute",
                99.0,
            ),
            // Software WARP adapter at 95% must be filtered out when hardware LUIDs are supplied.
            (
                "pid_3000_luid_0x00000000_0x00000001_phys_0_eng_0_engtype_3D",
                95.0,
            ),
        ];

        assert_eq!(
            aggregate_windows_gpu_engine_3d_samples(&samples, Some(&[rx9070_luid])),
            Some(62)
        );
        assert_eq!(
            aggregate_windows_gpu_engine_3d_samples(&samples, None),
            Some(95)
        );
        assert_eq!(
            aggregate_windows_gpu_engine_3d_samples(&[], Some(&[sw_warp_luid])),
            None
        );
    }

    #[test]
    fn live_host_idle_telemetry_probe_runs_without_panicking() {
        let telemetry = sample_host_idle_telemetry(DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD);
        assert!(matches!(
            telemetry.recommended_gpu_yield,
            DesktopGpuYieldState::Available
                | DesktopGpuYieldState::InteractiveForeground
                | DesktopGpuYieldState::FullscreenExclusive
        ));

        #[cfg(all(target_os = "windows", not(miri)))]
        {
            assert!(
                telemetry.user_idle.is_some(),
                "Windows GetLastInputInfo should report live user idle duration"
            );
            let adapters = win_gpu_probe::probe_dxgi_hardware_adapters();
            assert!(
                !adapters.is_empty(),
                "Windows DXGI should enumerate at least one hardware GPU adapter"
            );
            assert!(
                adapters.iter().any(|a| a.dedicated_vram_bytes > 0),
                "Windows DXGI should report dedicated VRAM for discrete RX 9070 XT"
            );
            if let Some(pct) = telemetry.gpu_busy_percent {
                assert!(pct <= 100);
            }
            assert!(
                telemetry.gpu_busy_percent.is_some(),
                "Windows PDH GPU Engine 3D probe should return live utilization percentage"
            );
        }
    }

    #[test]
    fn ttl_cache_serves_within_window_refreshes_on_expiry_and_prevents_stampede() {
        use std::sync::atomic::AtomicUsize;

        let cache = GpuYieldTtlCache::new(75);
        let calls = AtomicUsize::new(0);

        // Cold miss at t = 1000 ms populates cache.
        let s0 = cache.get_or_refresh(
            1_000,
            || 1_000,
            || {
                calls.fetch_add(1, Ordering::Relaxed);
                DesktopGpuYieldState::InteractiveForeground
            },
        );
        assert_eq!(s0, DesktopGpuYieldState::InteractiveForeground);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Hits throughout [1000, 1074] ms must NOT invoke probe.
        for t in [1_000u64, 1_025, 1_074] {
            let s = cache.get_or_refresh(
                t,
                || t,
                || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    DesktopGpuYieldState::FullscreenExclusive
                },
            );
            assert_eq!(s, DesktopGpuYieldState::InteractiveForeground);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Expiry at t = 1075 ms triggers a single refresh and updates cached state.
        let s1 = cache.get_or_refresh(
            1_075,
            || 1_076,
            || {
                calls.fetch_add(1, Ordering::Relaxed);
                DesktopGpuYieldState::FullscreenExclusive
            },
        );
        assert_eq!(s1, DesktopGpuYieldState::FullscreenExclusive);
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        // Multi-threaded stampede check: 16 threads hit an expired cache simultaneously while the
        // winning probe sleeps briefly; exactly ONE thread must probe while peers return the
        // previous cached state immediately without blocking.
        let stampede_calls = AtomicUsize::new(0);
        let barrier = std::sync::Barrier::new(16);
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    barrier.wait();
                    let st = cache.get_or_refresh(
                        2_000,
                        || 2_015,
                        || {
                            stampede_calls.fetch_add(1, Ordering::AcqRel);
                            std::thread::sleep(Duration::from_millis(15));
                            DesktopGpuYieldState::Available
                        },
                    );
                    assert!(matches!(
                        st,
                        DesktopGpuYieldState::FullscreenExclusive | DesktopGpuYieldState::Available
                    ));
                });
            }
        });
        assert_eq!(
            stampede_calls.load(Ordering::Acquire),
            1,
            "single-flight TTL guard must prevent concurrent DXGI/PDH stampede"
        );
        // Post-refresh hit returns the newly published `Available` state.
        assert_eq!(
            cache.get_or_refresh(
                2_020,
                || 2_020,
                || {
                    stampede_calls.fetch_add(1, Ordering::AcqRel);
                    DesktopGpuYieldState::FullscreenExclusive
                },
            ),
            DesktopGpuYieldState::Available
        );
        assert_eq!(stampede_calls.load(Ordering::Acquire), 1);
    }
}
