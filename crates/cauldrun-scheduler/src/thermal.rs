//! Host thermal-pressure classification ([`ThermalState`]) across macOS
//! (`NSProcessInfo.processInfo.thermalState`) and Linux (`/sys/class/thermal/thermal_zone*/temp`).
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(miri))]
use crate::scheduler::CachePadded;
#[cfg(not(miri))]
use std::sync::OnceLock;
#[cfg(not(miri))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(miri))]
use std::time::Instant;

/// System thermal pressure level matching `NSProcessInfoThermalState` and Linux thermal zones.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThermalState {
    /// Normal operating temperature; full throughput across all cores and GPUs.
    #[default]
    Nominal,
    /// Slightly elevated temperature; full compute throughput remains safe.
    Fair,
    /// High sustained temperature; background `Batch` work should reduce E-core / GPU duty cycle.
    Serious,
    /// Severe thermal throttling; background `Batch` work should aggressively shed load while
    /// preserving full latency for `JobPriority::Interactive` work.
    Critical,
}

impl ThermalState {
    /// Stable lowercase identifier for telemetry and diagnostics.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }

    #[inline]
    pub(crate) const fn to_u8(self) -> u8 {
        match self {
            Self::Nominal => 1,
            Self::Fair => 2,
            Self::Serious => 3,
            Self::Critical => 4,
        }
    }

    #[inline]
    pub(crate) const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Nominal),
            2 => Some(Self::Fair),
            3 => Some(Self::Serious),
            4 => Some(Self::Critical),
            _ => None,
        }
    }
}

/// Classify a Linux sysfs thermal-zone temperature in millidegrees Celsius into [`ThermalState`].
#[inline]
pub const fn parse_linux_thermal_millic(temp_millic: i64) -> ThermalState {
    if temp_millic >= 95_000 {
        ThermalState::Critical
    } else if temp_millic >= 85_000 {
        ThermalState::Serious
    } else if temp_millic >= 70_000 {
        ThermalState::Fair
    } else {
        ThermalState::Nominal
    }
}

#[cfg(not(miri))]
const THERMAL_CACHE_TTL_NS: u64 = 250_000_000; // 250 ms
#[cfg(not(miri))]
const THERMAL_STATE_MASK: u64 = 0b111;
#[cfg(not(miri))]
const THERMAL_TS_SHIFT: u32 = 3;
#[cfg(not(miri))]
const THERMAL_MAX_TS: u64 = (1u64 << (64 - THERMAL_TS_SHIFT)) - 1;

#[cfg(not(miri))]
static THERMAL_EPOCH: OnceLock<Instant> = OnceLock::new();
/// Packed cache-line-isolated `(timestamp_ns << 3) | state_u8` (`0` = uninitialized).
#[cfg(not(miri))]
static CACHED_THERMAL: CachePadded<AtomicU64> = CachePadded::new(AtomicU64::new(0));

/// Query the host's current [`ThermalState`] (cached for `250 ms` for lock-free hot-path reads).
///
/// - **macOS:** queries `NSProcessInfo.processInfo.thermalState` via Objective-C runtime FFI
///   with pre-call `respondsToSelector:` validation.
/// - **Linux:** reads the peak millidegree temperature across `/sys/class/thermal/thermal_zone*/temp`.
/// - **Other targets / Miri:** returns [`ThermalState::Nominal`].
pub fn detect_thermal_state() -> ThermalState {
    #[cfg(miri)]
    {
        ThermalState::Nominal
    }

    #[cfg(not(miri))]
    {
        let base = THERMAL_EPOCH.get_or_init(Instant::now);
        let now_ns = base.elapsed().as_nanos().min(THERMAL_MAX_TS as u128) as u64;
        let cached = CACHED_THERMAL.load(Ordering::Acquire);
        let last_ns = cached >> THERMAL_TS_SHIFT;

        if last_ns != 0 && now_ns.saturating_sub(last_ns) < THERMAL_CACHE_TTL_NS {
            return ThermalState::from_u8((cached & THERMAL_STATE_MASK) as u8)
                .unwrap_or(ThermalState::Nominal);
        }

        let sampled = sample_os_thermal_state();
        let packed = (now_ns.max(1) << THERMAL_TS_SHIFT) | u64::from(sampled.to_u8());
        CACHED_THERMAL.store(packed, Ordering::Release);
        sampled
    }
}

#[cfg(all(target_os = "macos", not(miri)))]
fn sample_os_thermal_state() -> ThermalState {
    use std::ffi::{c_char, c_void};

    type ObjcId = *mut c_void;
    type ObjcSel = *mut c_void;

    #[link(name = "Foundation", kind = "framework")]
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> ObjcId;
        fn sel_registerName(name: *const c_char) -> ObjcSel;
        fn objc_msgSend();
    }

    // SAFETY: `NSProcessInfo` is a standard Foundation class; every selector is checked with
    // `respondsToSelector:` before invoking `thermalState`, eliminating `NSException` unwinds.
    unsafe {
        let cls = objc_getClass(c"NSProcessInfo".as_ptr());
        if cls.is_null() {
            return ThermalState::Nominal;
        }

        let sel_process_info = sel_registerName(c"processInfo".as_ptr());
        let sel_responds = sel_registerName(c"respondsToSelector:".as_ptr());
        let sel_thermal = sel_registerName(c"thermalState".as_ptr());

        let msg_get_id: unsafe extern "C" fn(ObjcId, ObjcSel) -> ObjcId =
            std::mem::transmute(objc_msgSend as *const ());
        let msg_responds: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcSel) -> bool =
            std::mem::transmute(objc_msgSend as *const ());
        let msg_thermal: unsafe extern "C" fn(ObjcId, ObjcSel) -> isize =
            std::mem::transmute(objc_msgSend as *const ());

        let info = msg_get_id(cls, sel_process_info);
        if info.is_null() || !msg_responds(info, sel_responds, sel_thermal) {
            return ThermalState::Nominal;
        }

        match msg_thermal(info, sel_thermal) {
            0 => ThermalState::Nominal,
            1 => ThermalState::Fair,
            2 => ThermalState::Serious,
            3.. => ThermalState::Critical,
            _ => ThermalState::Nominal,
        }
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn sample_os_thermal_state() -> ThermalState {
    let Ok(entries) = std::fs::read_dir("/sys/class/thermal") else {
        return ThermalState::Nominal;
    };

    let mut max_millic: Option<i64> = None;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("thermal_zone") {
            continue;
        }

        let temp_path = entry.path().join("temp");
        if let Ok(raw) = std::fs::read_to_string(temp_path)
            && let Ok(millic) = raw.trim().parse::<i64>()
        {
            max_millic = Some(max_millic.map_or(millic, |cur| cur.max(millic)));
        }
    }

    max_millic.map_or(ThermalState::Nominal, parse_linux_thermal_millic)
}

#[cfg(all(not(target_os = "macos"), not(target_os = "linux"), not(miri)))]
fn sample_os_thermal_state() -> ThermalState {
    ThermalState::Nominal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_thermal_thresholds_classify_monotonically() {
        assert_eq!(parse_linux_thermal_millic(45_000), ThermalState::Nominal);
        assert_eq!(parse_linux_thermal_millic(69_999), ThermalState::Nominal);
        assert_eq!(parse_linux_thermal_millic(70_000), ThermalState::Fair);
        assert_eq!(parse_linux_thermal_millic(84_999), ThermalState::Fair);
        assert_eq!(parse_linux_thermal_millic(85_000), ThermalState::Serious);
        assert_eq!(parse_linux_thermal_millic(94_999), ThermalState::Serious);
        assert_eq!(parse_linux_thermal_millic(95_000), ThermalState::Critical);
        assert_eq!(parse_linux_thermal_millic(105_000), ThermalState::Critical);
    }

    #[test]
    fn detect_thermal_state_returns_valid_variant_and_as_str() {
        let state = detect_thermal_state();
        assert!(matches!(
            state.as_str(),
            "nominal" | "fair" | "serious" | "critical"
        ));
    }
}
