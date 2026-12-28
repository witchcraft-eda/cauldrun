use super::affinity::intersect_allowed_cpus;
use super::detect_linux::{LinuxArm64Caps, cap_linux_capacity_buckets, parse_linux_arm64_hwcaps};
#[cfg(not(miri))]
use super::detect_linux::{
    probe_linux_from_dir, probe_linux_from_dirs, probe_linux_l3_cache_bytes,
};
use super::detect_windows::{parse_windows_lpi_ex_bytes, parse_windows_lpi_ex_with_l3};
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
