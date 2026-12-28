//! Windows `GetLogicalProcessorInformationEx` hybrid core, cache, and multi-group NUMA probing.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{HardwareTopology, LocalityDomain, PerfLevel, PerfTierKind};

/// Parse a raw Windows `GetLogicalProcessorInformationEx(RelationAll, ...)` byte buffer into
/// [`HardwareTopology`], handling `RelationProcessorCore` (with `EfficiencyClass`),
/// `RelationNumaNode` / `RelationNumaNodeEx`, and `RelationCache` across processor groups.
///
/// `ptr_width` is `size_of::<usize>()` (`8` on 64-bit Windows, `4` on 32-bit Windows).
#[cfg(test)]
pub(super) fn parse_windows_lpi_ex_bytes(buf: &[u8], ptr_width: usize) -> Option<HardwareTopology> {
    parse_windows_lpi_ex_with_l3(buf, ptr_width).map(|(topo, _)| topo)
}

#[cfg_attr(
    not(any(all(target_os = "windows", not(miri)), test)),
    allow(dead_code)
)]
pub(super) fn parse_windows_lpi_ex_with_l3(
    buf: &[u8],
    ptr_width: usize,
) -> Option<(HardwareTopology, usize)> {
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
pub(super) fn probe_windows_with_l3() -> Option<(HardwareTopology, usize)> {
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
    if let Some(brand) = super::read_x86_brand_string() {
        topo.cpu_brand = brand;
    }
    Some((topo, l3))
}

#[cfg(all(target_os = "windows", not(miri)))]
pub(super) fn probe_windows() -> Option<HardwareTopology> {
    probe_windows_with_l3().map(|(topo, _)| topo)
}
