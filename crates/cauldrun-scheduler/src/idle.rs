//! Real OS interactive user-idle, discrete-GPU utilization, and RAPL power-cap probes feeding
//! [`crate::HardwareArbiter`] and polite background workstation scheduling.
//!
//! - **macOS:** `CoreGraphics` `CGEventSourceSecondsSinceLastEventType` for live keyboard/pointer
//!   idle time combined with `NSProcessInfo` [`ThermalState`].
//! - **Windows:** `user32.dll` `GetLastInputInfo` + `kernel32.dll` `GetTickCount64` for live
//!   interactive user idle time, plus pure-Rust 3D-engine GPU utilization parsers ready for
//!   live DXGI/PDH polling on Windows GPU workstations.
//! - **Linux:** `/sys/class/drm/card*/device/gpu_busy_percent` (AMD `amdgpu` / DRM sysfs) and
//!   `/sys/class/powercap/intel-rapl*` power-limit telemetry.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::arbiter::DesktopGpuYieldState;
use crate::thermal::{ThermalState, detect_thermal_state};
use std::time::Duration;

/// Default foreground interactive user-activity window (`15 s`): when OS input idle time is
/// below this threshold on a shared workstation, polite background batch GPU jobs yield cleanly.
pub const DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD: Duration = Duration::from_secs(15);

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
/// - **Other targets / Miri:** returns `None`.
pub fn detect_gpu_busy_percent() -> Option<u8> {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        sample_linux_gpu_busy_percent()
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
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
    let recommended_gpu_yield =
        classify_gpu_yield_state(gpu_busy_percent, user_idle, active_idle_threshold, thermal);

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

/// Default zero-argument OS probe compatible with [`crate::register_desktop_gpu_yield_probe`].
pub fn default_os_gpu_yield_probe() -> DesktopGpuYieldState {
    detect_host_gpu_yield_state(DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD)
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

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetTickCount64() -> u64;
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

    // SAFETY: `GetTickCount64` takes no pointers and returns monotonic milliseconds since boot.
    let now_ms = unsafe { GetTickCount64() } as u32;
    let elapsed_ms = now_ms.wrapping_sub(info.dw_time);
    Some(Duration::from_millis(u64::from(elapsed_ms)))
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
    fn live_host_idle_telemetry_probe_runs_without_panicking() {
        let telemetry = sample_host_idle_telemetry(DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD);
        assert!(matches!(
            telemetry.recommended_gpu_yield,
            DesktopGpuYieldState::Available
                | DesktopGpuYieldState::InteractiveForeground
                | DesktopGpuYieldState::FullscreenExclusive
        ));
    }
}
