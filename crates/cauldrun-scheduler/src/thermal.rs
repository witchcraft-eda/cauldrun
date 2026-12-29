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

/// Host power-source classification across macOS (`IOKit` power sources) and Linux
/// (`/sys/class/power_supply/*`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HostPowerSource {
    /// Powered by external AC/wall mains adapter.
    AcLine,
    /// Running on battery with optional state-of-charge percentage (`0..=100`).
    Battery {
        /// Remaining battery charge percentage (`0..=100`), when reported by the OS.
        percent: Option<u8>,
    },
    /// Power source could not be determined on this target or environment.
    #[default]
    Unknown,
}

impl HostPowerSource {
    #[inline]
    pub(crate) const fn encode_u16(self) -> u16 {
        match self {
            Self::Unknown => 1,
            Self::AcLine => 2,
            Self::Battery { percent: None } => 3,
            Self::Battery { percent: Some(p) } => 4 | ((p as u16) << 8),
        }
    }

    #[inline]
    pub(crate) const fn decode_u16(raw: u16) -> Option<Self> {
        match raw & 0xff {
            1 => Some(Self::Unknown),
            2 => Some(Self::AcLine),
            3 => Some(Self::Battery { percent: None }),
            4 => {
                let p = (raw >> 8) as u8;
                Some(Self::Battery {
                    percent: Some(if p > 100 { 100 } else { p }),
                })
            }
            _ => None,
        }
    }
}

/// Pure-Rust classifier for Linux `/sys/class/power_supply` readings.
#[inline]
pub fn parse_linux_power_supply(
    mains_online: Option<bool>,
    battery_status: Option<&str>,
    battery_capacity: Option<u8>,
) -> HostPowerSource {
    if mains_online == Some(true) {
        return HostPowerSource::AcLine;
    }

    if let Some(status) = battery_status {
        let trimmed = status.trim();
        if trimmed.eq_ignore_ascii_case("charging")
            || trimmed.eq_ignore_ascii_case("full")
            || trimmed.eq_ignore_ascii_case("not charging")
        {
            return HostPowerSource::AcLine;
        }
        if trimmed.eq_ignore_ascii_case("discharging") {
            return HostPowerSource::Battery {
                percent: battery_capacity.map(|p| p.min(100)),
            };
        }
    }

    if mains_online == Some(false) {
        return HostPowerSource::Battery {
            percent: battery_capacity.map(|p| p.min(100)),
        };
    }

    HostPowerSource::Unknown
}

#[cfg(not(miri))]
const POWER_STATE_MASK: u64 = 0xffff;
#[cfg(not(miri))]
const POWER_TS_SHIFT: u32 = 16;
#[cfg(not(miri))]
const POWER_MAX_TS: u64 = (1u64 << (64 - POWER_TS_SHIFT)) - 1;
#[cfg(not(miri))]
static CACHED_POWER: CachePadded<AtomicU64> = CachePadded::new(AtomicU64::new(0));

/// Query the host's current [`HostPowerSource`] (`AC` vs `Battery` with optional percentage),
/// cached for `250 ms` for lock-free hot-path reads with zero subprocess spawning.
///
/// - **macOS:** queries `IOKit` (`IOPSCopyPowerSourcesInfo` / `IOPSGetProvidingPowerSourceType` /
///   `IOPSGetPowerSourceDescription`) directly in-process.
/// - **Linux:** reads `/sys/class/power_supply/*` (`type`, `online`, `status`, `capacity`).
/// - **Other targets / Miri:** returns [`HostPowerSource::Unknown`].
pub fn detect_power_source() -> HostPowerSource {
    #[cfg(miri)]
    {
        HostPowerSource::Unknown
    }

    #[cfg(not(miri))]
    {
        let base = THERMAL_EPOCH.get_or_init(Instant::now);
        let now_ms = base.elapsed().as_millis().min(POWER_MAX_TS as u128) as u64;
        let cached = CACHED_POWER.load(Ordering::Acquire);
        let last_ms = cached >> POWER_TS_SHIFT;

        if last_ms != 0 && now_ms.saturating_sub(last_ms) < 250 {
            return HostPowerSource::decode_u16((cached & POWER_STATE_MASK) as u16)
                .unwrap_or(HostPowerSource::Unknown);
        }

        let sampled = sample_os_power_source();
        let packed = (now_ms.max(1) << POWER_TS_SHIFT) | u64::from(sampled.encode_u16());
        CACHED_POWER.store(packed, Ordering::Release);
        sampled
    }
}

#[cfg(all(target_os = "macos", not(miri)))]
fn sample_os_power_source() -> HostPowerSource {
    use std::ffi::{c_char, c_void};

    type CfTypeRef = *const c_void;
    type CfArrayRef = *const c_void;
    type CfDictionaryRef = *const c_void;
    type CfStringRef = *const c_void;
    type CfNumberRef = *const c_void;

    const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const CF_NUMBER_SINT64_TYPE: isize = 4;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> CfTypeRef;
        fn IOPSGetProvidingPowerSourceType(snapshot: CfTypeRef) -> CfStringRef;
        fn IOPSCopyPowerSourcesList(blob: CfTypeRef) -> CfArrayRef;
        fn IOPSGetPowerSourceDescription(blob: CfTypeRef, ps: CfTypeRef) -> CfDictionaryRef;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: CfTypeRef);
        fn CFArrayGetCount(the_array: CfArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(the_array: CfArrayRef, idx: isize) -> CfTypeRef;
        fn CFDictionaryGetValue(the_dict: CfDictionaryRef, key: CfTypeRef) -> CfTypeRef;
        fn CFStringCreateWithCString(
            alloc: CfTypeRef,
            c_str: *const c_char,
            encoding: u32,
        ) -> CfStringRef;
        fn CFStringCompare(s1: CfStringRef, s2: CfStringRef, compare_options: usize) -> isize;
        fn CFNumberGetValue(number: CfNumberRef, the_type: isize, value_ptr: *mut c_void) -> bool;
    }

    struct CfOwned(CfTypeRef);

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Every `CfOwned` wraps a non-null CoreFoundation object returned by a
                // `Copy`/`Create` function and releases it exactly once on drop.
                unsafe { CFRelease(self.0) };
            }
        }
    }

    // SAFETY: Standard read-only IOKit/CoreFoundation power-source queries with null checks and
    // RAII `CfOwned` release guards for every owned CoreFoundation handle.
    unsafe {
        let blob_raw = IOPSCopyPowerSourcesInfo();
        if blob_raw.is_null() {
            return HostPowerSource::Unknown;
        }
        let blob = CfOwned(blob_raw);

        let provider = IOPSGetProvidingPowerSourceType(blob.0);
        if provider.is_null() {
            return HostPowerSource::Unknown;
        }

        let ac_str = CfOwned(CFStringCreateWithCString(
            std::ptr::null(),
            c"AC Power".as_ptr(),
            CF_STRING_ENCODING_UTF8,
        ));
        if !ac_str.0.is_null() && CFStringCompare(provider, ac_str.0, 0) == 0 {
            return HostPowerSource::AcLine;
        }

        let bat_str = CfOwned(CFStringCreateWithCString(
            std::ptr::null(),
            c"Battery Power".as_ptr(),
            CF_STRING_ENCODING_UTF8,
        ));
        if bat_str.0.is_null() || CFStringCompare(provider, bat_str.0, 0) != 0 {
            return HostPowerSource::Unknown;
        }

        let list_raw = IOPSCopyPowerSourcesList(blob.0);
        if list_raw.is_null() {
            return HostPowerSource::Battery { percent: None };
        }
        let list = CfOwned(list_raw);
        let count = CFArrayGetCount(list.0);

        let cur_key = CfOwned(CFStringCreateWithCString(
            std::ptr::null(),
            c"Current Capacity".as_ptr(),
            CF_STRING_ENCODING_UTF8,
        ));
        let max_key = CfOwned(CFStringCreateWithCString(
            std::ptr::null(),
            c"Max Capacity".as_ptr(),
            CF_STRING_ENCODING_UTF8,
        ));

        let mut percent = None;
        if !cur_key.0.is_null() && !max_key.0.is_null() {
            for idx in 0..count {
                let ps = CFArrayGetValueAtIndex(list.0, idx);
                if ps.is_null() {
                    continue;
                }
                let desc = IOPSGetPowerSourceDescription(blob.0, ps);
                if desc.is_null() {
                    continue;
                }

                let cur_num = CFDictionaryGetValue(desc, cur_key.0);
                let max_num = CFDictionaryGetValue(desc, max_key.0);
                if cur_num.is_null() || max_num.is_null() {
                    continue;
                }

                let mut cur_val: i64 = 0;
                let mut max_val: i64 = 0;
                let ok_cur = CFNumberGetValue(
                    cur_num,
                    CF_NUMBER_SINT64_TYPE,
                    (&mut cur_val as *mut i64).cast(),
                );
                let ok_max = CFNumberGetValue(
                    max_num,
                    CF_NUMBER_SINT64_TYPE,
                    (&mut max_val as *mut i64).cast(),
                );

                if ok_cur && ok_max && max_val > 0 && cur_val >= 0 {
                    let pct = ((cur_val.saturating_mul(100)) / max_val).clamp(0, 100) as u8;
                    percent = Some(pct);
                    break;
                }
            }
        }

        HostPowerSource::Battery { percent }
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn sample_os_power_source() -> HostPowerSource {
    let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") else {
        return HostPowerSource::Unknown;
    };

    let mut mains_online: Option<bool> = None;
    let mut battery_status: Option<String> = None;
    let mut battery_capacity: Option<u8> = None;

    for entry in entries.flatten() {
        let dir = entry.path();
        let Ok(kind) = std::fs::read_to_string(dir.join("type")) else {
            continue;
        };

        match kind.trim() {
            "Mains" => {
                if let Ok(raw) = std::fs::read_to_string(dir.join("online")) {
                    let is_online = raw.trim() == "1";
                    mains_online = Some(mains_online.unwrap_or(false) || is_online);
                }
            }
            "Battery" => {
                if let Ok(status) = std::fs::read_to_string(dir.join("status")) {
                    battery_status = Some(status);
                }
                if let Ok(cap) = std::fs::read_to_string(dir.join("capacity"))
                    && let Ok(pct) = cap.trim().parse::<u8>()
                {
                    battery_capacity = Some(pct.min(100));
                }
            }
            _ => {}
        }
    }

    parse_linux_power_supply(mains_online, battery_status.as_deref(), battery_capacity)
}

#[cfg(all(not(target_os = "macos"), not(target_os = "linux"), not(miri)))]
fn sample_os_power_source() -> HostPowerSource {
    HostPowerSource::Unknown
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

    #[test]
    fn linux_power_supply_classifier_and_live_probe_behave_consistently() {
        assert_eq!(
            parse_linux_power_supply(Some(true), Some("Charging"), Some(80)),
            HostPowerSource::AcLine
        );
        assert_eq!(
            parse_linux_power_supply(Some(false), Some("Discharging"), Some(42)),
            HostPowerSource::Battery { percent: Some(42) }
        );
        assert_eq!(
            parse_linux_power_supply(None, Some("Discharging"), None),
            HostPowerSource::Battery { percent: None }
        );
        assert_eq!(
            parse_linux_power_supply(None, None, None),
            HostPowerSource::Unknown
        );

        let live = detect_power_source();
        assert!(matches!(
            live,
            HostPowerSource::AcLine | HostPowerSource::Battery { .. } | HostPowerSource::Unknown
        ));
    }
}
