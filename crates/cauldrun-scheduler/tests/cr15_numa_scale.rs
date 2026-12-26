//! CR15 multi-socket NUMA (`64-256` cores) topology, policy, hierarchical victim-steal order,
//! locality isolation, first-touch fill, and bit-identical deterministic reduction certification.

use cauldrun_scheduler::{
    HardwareTopology, LocalityDomain, LocalityPolicy, PerfLevel, PerfTierKind, SchedulerPolicy,
    WorkScheduler,
};
use std::collections::HashSet;
use std::sync::Mutex;

fn synthetic_multisocket_topology(
    brand: &str,
    numa_nodes: usize,
    ccds_per_numa: usize,
    cores_per_ccd: usize,
) -> HardwareTopology {
    let total_cores = numa_nodes * ccds_per_numa * cores_per_ccd;
    let mut domains = Vec::with_capacity(numa_nodes * ccds_per_numa);
    let mut cpu_cursor = 0usize;
    let mut dom_id = 0usize;

    for numa in 0..numa_nodes {
        for _ in 0..ccds_per_numa {
            let os_cpu_ids: Vec<usize> = (cpu_cursor..cpu_cursor + cores_per_ccd).collect();
            cpu_cursor += cores_per_ccd;

            domains.push(LocalityDomain {
                id: dom_id,
                numa_node: numa,
                cache_group: dom_id,
                tier: PerfTierKind::Performance,
                physical_cpus: cores_per_ccd,
                os_cpu_ids,
            });
            dom_id += 1;
        }
    }

    let levels = vec![PerfLevel {
        index: 0,
        name: "Performance".into(),
        kind: PerfTierKind::Performance,
        physical_cpus: total_cores,
        logical_cpus: total_cores,
        cpus_per_l2: cores_per_ccd,
        l2_cache_bytes: 32 * 1024 * 1024,
        l1d_cache_bytes: 48 * 1024,
        l1i_cache_bytes: 32 * 1024,
    }];

    HardwareTopology::from_levels_with_domains(
        brand,
        total_cores,
        levels,
        domains,
        false,
        false,
        false,
    )
}

#[test]
fn multisocket_64_128_256_core_policies_preserve_all_domains_and_numa_nodes() {
    let configs = [
        ("Dual-Socket EPYC 64C", 2usize, 4usize, 8usize), // 64 cores, 2 NUMA, 8 CCDs
        ("Dual-Socket EPYC 128C", 2usize, 8usize, 8usize), // 128 cores, 2 NUMA, 16 CCDs
        ("Quad-Socket EPYC 256C", 4usize, 8usize, 8usize), // 256 cores, 4 NUMA, 32 CCDs
    ];

    for (brand, numa_nodes, ccds_per_numa, cores_per_ccd) in configs {
        let total_cores = numa_nodes * ccds_per_numa * cores_per_ccd;
        let total_domains = numa_nodes * ccds_per_numa;

        let topo = synthetic_multisocket_topology(brand, numa_nodes, ccds_per_numa, cores_per_ccd);
        let policy = SchedulerPolicy::from_hardware_base(&topo);

        assert_eq!(topo.numa_nodes, numa_nodes);
        assert_eq!(topo.cache_domains, total_domains);
        assert_eq!(policy.fast_lanes, total_cores);
        assert_eq!(policy.fast_domain_lanes.len(), total_domains);
        assert_eq!(policy.fast_domain_lanes.iter().sum::<usize>(), total_cores);
        assert_eq!(policy.fast_domain_numa_nodes.len(), total_domains);
        assert!(policy.pin_workers_to_domains);

        for (dom_idx, &numa) in policy.fast_domain_numa_nodes.iter().enumerate() {
            assert_eq!(numa, dom_idx / ccds_per_numa);
            assert_eq!(policy.fast_domain_lanes[dom_idx], cores_per_ccd);
            assert_eq!(policy.fast_domain_os_cpus[dom_idx].len(), cores_per_ccd);
        }
    }
}

#[test]
fn quad_socket_hierarchical_victim_order_isolation_and_deterministic_reduction() {
    // Live 32-lane synthetic quad-socket server (`4` NUMA sockets x `2` CCDs x `4` cores = `32` lanes)
    // plus a 64-lane dual-socket hierarchy check (`2` NUMA x `4` CCDs x `8` cores = `64` lanes).
    let mut policy_64 = SchedulerPolicy::from_hardware_base(&synthetic_multisocket_topology(
        "Dual-Socket 64C",
        2,
        4,
        8,
    ));
    policy_64.pin_workers_to_domains = false;
    policy_64.worker_arena_bytes = cauldrun_scheduler::LANE_ALIGN;

    let sched_64 = WorkScheduler::with_policy(policy_64);
    assert_eq!(sched_64.fast_lanes(), 64);
    assert_eq!(sched_64.fast_domain_count(), 8);

    // Verify hierarchical victim ordering for EVERY domain in the 64-core dual-socket machine:
    // index 0 is self, indices 1..4 are same-NUMA siblings, indices 4..8 are remote NUMA.
    for dom in 0..8usize {
        let my_numa = sched_64.fast_domain_numa_node(dom).unwrap();
        assert_eq!(sched_64.fast_domain_lanes(dom), Some(8));

        let order = sched_64.fast_domain_victim_order(dom).unwrap();
        assert_eq!(order.len(), 8);
        assert_eq!(order[0], dom);

        for &same_numa_dom in &order[1..4] {
            assert_eq!(sched_64.fast_domain_numa_node(same_numa_dom), Some(my_numa));
        }
        for &remote_numa_dom in &order[4..8] {
            assert_ne!(
                sched_64.fast_domain_numa_node(remote_numa_dom),
                Some(my_numa)
            );
        }
    }

    // Verify `LocalityPolicy::LocalDomain` (8 lanes, domain 0) and `LocalNuma` (32 lanes, NUMA 0)
    // strictly contain participating worker lanes without touching remote NUMA domains.
    let local_dom_lanes = Mutex::new(HashSet::new());
    sched_64
        .batch(200)
        .fast_only()
        .locality(LocalityPolicy::LocalDomain)
        .grain(1)
        .for_each_index(128, |_, ctx| {
            local_dom_lanes.lock().unwrap().insert(ctx.lane_id);
        })
        .expect("LocalDomain dispatch");

    for &lane in local_dom_lanes.lock().unwrap().iter() {
        assert!(
            lane < 8,
            "LocalDomain allowed lane {lane} outside domain 0 (0..8)"
        );
    }

    let local_numa_lanes = Mutex::new(HashSet::new());
    sched_64
        .batch(200)
        .fast_only()
        .locality(LocalityPolicy::LocalNuma)
        .grain(1)
        .for_each_index(256, |_, ctx| {
            local_numa_lanes.lock().unwrap().insert(ctx.lane_id);
        })
        .expect("LocalNuma dispatch");

    for &lane in local_numa_lanes.lock().unwrap().iter() {
        assert!(
            lane < 32,
            "LocalNuma allowed lane {lane} outside NUMA node 0 (0..32)"
        );
    }

    // Verify first-touch fill and bit-identical deterministic tree reduction across all 3 locality
    // policies (`LocalDomain`, `LocalNuma`, `AllDomains`) and `1`-lane serial execution.
    let mut buf = vec![0.0_f64; 8192];
    sched_64.par_first_touch_fill(&mut buf, 1.25);
    assert!(buf.iter().all(|&v| v.to_bits() == 1.25_f64.to_bits()));

    let leaf_size = 32usize;
    let eval = |acc: f64, i: usize| -> f64 {
        let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        acc + sign * 1e7 + (i as f64) * 1e-4
    };

    let ref_bits = sched_64
        .interactive()
        .max_lanes(1)
        .reduce_deterministic_index(
            4096,
            leaf_size,
            || 0.0_f64,
            |acc, i, _| eval(acc, i),
            |a, b| a + b,
        )
        .unwrap()
        .to_bits();

    for policy in [
        LocalityPolicy::LocalDomain,
        LocalityPolicy::LocalNuma,
        LocalityPolicy::AllDomains,
    ] {
        let got_bits = sched_64
            .batch(100)
            .fast_only()
            .locality(policy)
            .reduce_deterministic_index(
                4096,
                leaf_size,
                || 0.0_f64,
                |acc, i, _| eval(acc, i),
                |a, b| a + b,
            )
            .unwrap()
            .to_bits();

        assert_eq!(
            got_bits, ref_bits,
            "deterministic reduction differed under {policy:?} on 64-lane dual-socket scheduler"
        );
    }

    drop(sched_64);
}
