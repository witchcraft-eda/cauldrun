//! Linux `sysfs` CPU/cache/NUMA, Intel hybrid PMU, cgroup cpuset, and `aarch64` hwcap probing.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
use super::{HardwareTopology, LocalityDomain};
use super::{PerfLevel, PerfTierKind};

#[cfg(test)]
pub(super) fn cap_linux_capacity_buckets(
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
pub(super) struct LinuxArm64Caps {
    pub(super) has_sve: bool,
    pub(super) has_sme: bool,
    pub(super) has_sme2: bool,
    pub(super) has_sme_f64: bool,
}

/// Decode Linux AArch64 `AT_HWCAP` / `AT_HWCAP2` bitfields per Linux UAPI
/// `arch/arm64/include/uapi/asm/hwcap.h`.
#[cfg_attr(
    not(any(all(target_os = "linux", target_arch = "aarch64", not(miri)), test)),
    allow(dead_code)
)]
pub(super) const fn parse_linux_arm64_hwcaps(hwcap: u64, hwcap2: u64) -> LinuxArm64Caps {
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
pub(super) fn probe_linux_l3_cache_bytes(cpu_root: &std::path::Path) -> Option<usize> {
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
pub(super) fn probe_linux_from_dirs(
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
pub(super) fn probe_linux_from_dir(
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
pub(super) fn current_linux_allowed_cpus() -> Option<Vec<usize>> {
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
    super::read_x86_brand_string()
}

#[cfg(all(target_os = "linux", not(miri)))]
pub(super) fn probe_linux() -> Option<HardwareTopology> {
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
