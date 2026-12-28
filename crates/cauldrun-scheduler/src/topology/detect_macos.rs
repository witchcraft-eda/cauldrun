//! macOS `sysctlbyname` multi-tier Apple Silicon and SME/SME2 hardware topology probing.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{HardwareTopology, PerfLevel, PerfTierKind};

pub(super) fn probe_macos() -> Option<HardwareTopology> {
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
