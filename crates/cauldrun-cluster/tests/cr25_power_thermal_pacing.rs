//! CR25 end-to-end tests covering:
//! 1. Live `OsPowerThermalProbe` reading and deterministic `SimulatedPowerThermalProbe`
//! 2. `PowerThermalHysteresis` anti-flapping smoothing and critical immediate shedding
//! 3. `CostTierPolicy::PowerThermalAware` integrated with TLS 1.3 mTLS `PullCoordinator` +
//!    `PullWorker`: unplugged or thermally throttled laptops automatically shed 100% of heavy
//!    `Batch` sweeps onto plugged-in AC LAN peers, fall back with zero dropped tasks if AC peers
//!    disconnect, and never stall `JobPriority::Interactive` work.

use cauldrun_cluster::{
    AttestedClaims, BlobStore, ChunkSpec, ClusterCancelToken, ClusterJob, ClusterRoutingOptions,
    CostTierPolicy, FleetPacingMode, OsPowerThermalProbe, PoliteWorkstationConfig, PowerSource,
    PowerThermalHysteresis, PowerThermalHysteresisConfig, PowerThermalProbe, PowerThermalSnapshot,
    PullCoordinator, PullWorker, SimulatedPowerThermalProbe, ThermalPressure, TrustRoot,
    WorkerCapabilities,
};
use cauldrun_core::JobPriority;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().expect("valid loopback addr")
}

#[test]
fn os_power_thermal_probe_and_cost_tier_ranking_behave_deterministically() {
    let os_probe = OsPowerThermalProbe::new();
    let snap = os_probe.sample();

    assert!(matches!(
        snap.power_source,
        PowerSource::AcLine | PowerSource::Battery { .. } | PowerSource::Unknown
    ));
    assert!(matches!(
        snap.thermal_pressure,
        ThermalPressure::Nominal
            | ThermalPressure::Fair
            | ThermalPressure::Serious
            | ThermalPressure::Critical
    ));

    eprintln!(
        "[CR25 OsPowerThermalProbe] power={:?} thermal={:?}",
        snap.power_source, snap.thermal_pressure
    );

    let ac_nom = PowerThermalSnapshot::ac_nominal(0);
    let bat_nom = PowerThermalSnapshot::battery(Some(60), ThermalPressure::Nominal, 0);
    let ac_hot = PowerThermalSnapshot {
        power_source: PowerSource::AcLine,
        thermal_pressure: ThermalPressure::Serious,
        sampled_at_ms: 0,
    };

    let policy = CostTierPolicy::PowerThermalAware;
    let rank_ac = policy.peer_routing_rank(0, ac_nom, JobPriority::Batch);
    let rank_hot = policy.peer_routing_rank(0, ac_hot, JobPriority::Batch);
    let rank_bat = policy.peer_routing_rank(0, bat_nom, JobPriority::Batch);

    assert!(rank_ac < rank_hot);
    assert!(rank_hot < rank_bat);
    assert!(policy.should_shed_local_batch(bat_nom));
    assert!(policy.should_shed_local_batch(ac_hot));
    assert!(!policy.should_shed_local_batch(ac_nom));

    // Smooth hysteresis check.
    let mut hyst = PowerThermalHysteresis::new(PowerThermalHysteresisConfig {
        enter_hold_ms: 2_000,
        exit_hold_ms: 4_000,
        ..Default::default()
    });
    assert_eq!(hyst.evaluate(ac_nom), FleetPacingMode::Normal);
    assert_eq!(
        hyst.evaluate(PowerThermalSnapshot::battery(
            Some(55),
            ThermalPressure::Nominal,
            1_000
        )),
        FleetPacingMode::Normal
    );
    assert_eq!(
        hyst.evaluate(PowerThermalSnapshot::battery(
            Some(54),
            ThermalPressure::Nominal,
            3_100
        )),
        FleetPacingMode::ShedBatchToAcPeers
    );
    assert_eq!(
        hyst.evaluate(PowerThermalSnapshot::ac_nominal(5_000)),
        FleetPacingMode::ShedBatchToAcPeers
    );
    assert_eq!(
        hyst.evaluate(PowerThermalSnapshot::ac_nominal(9_500)),
        FleetPacingMode::Normal
    );
}

#[test]
fn pull_coordinator_sheds_batch_sweeps_from_unplugged_laptop_to_ac_lan_peer_with_zero_drops() {
    let root = TrustRoot::derive(b"cr25-power-thermal-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");

    let sim_probe = Arc::new(SimulatedPowerThermalProbe::new(
        PowerThermalSnapshot::ac_nominal(0),
    ));
    coord.set_power_thermal_probe(Arc::clone(&sim_probe) as Arc<dyn PowerThermalProbe>);
    coord.set_power_thermal_hysteresis(PowerThermalHysteresisConfig {
        enter_hold_ms: 1_000,
        exit_hold_ms: 2_000,
        ..Default::default()
    });
    coord.set_local_node_id(Some("laptop-local".into()));

    let laptop_hits = Arc::new(AtomicUsize::new(0));
    let ac_lan_hits = Arc::new(AtomicUsize::new(0));

    let laptop_cert = root
        .issue_worker_cert(AttestedClaims::personal("laptop-local"))
        .expect("issue laptop cert");
    let ac_cert = root
        .issue_worker_cert(AttestedClaims::personal("desk-ac-lan"))
        .expect("issue ac peer cert");

    let lh = Arc::clone(&laptop_hits);
    let _w_laptop = PullWorker::connect(
        coord.local_addr(),
        laptop_cert,
        WorkerCapabilities::detect_local("laptop-local")
            .with_cost_tier(0)
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0)),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |_ctx, payload| {
            lh.fetch_add(1, Ordering::Relaxed);
            Ok(payload.to_vec())
        },
    )
    .expect("connect laptop worker");

    let ah = Arc::clone(&ac_lan_hits);
    let w_ac = PullWorker::connect(
        coord.local_addr(),
        ac_cert,
        WorkerCapabilities::detect_local("desk-ac-lan")
            .with_cost_tier(0)
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0)),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |_ctx, payload| {
            ah.fetch_add(1, Ordering::Relaxed);
            Ok(payload.to_vec())
        },
    )
    .expect("connect AC LAN peer worker");

    assert!(coord.wait_for_workers(2, Duration::from_secs(2)));

    let routing = ClusterRoutingOptions {
        cost_tier_policy: CostTierPolicy::PowerThermalAware,
        ..Default::default()
    };

    // Transition laptop onto unplugged Battery power and advance past hysteresis enter_hold_ms.
    sim_probe.set_power_source(PowerSource::Battery { percent: Some(48) }, 500);
    let (_, mode_before) = coord.sample_power_thermal();
    assert_eq!(mode_before, FleetPacingMode::Normal);

    sim_probe.advance_ms(1_500);
    let (_, mode_after) = coord.sample_power_thermal();
    assert_eq!(mode_after, FleetPacingMode::ShedBatchToAcPeers);

    // 1. Heavy Batch sweep MUST shed 100% onto the plugged-in AC LAN peer!
    let mut batch_job = ClusterJob::new(
        25,
        (0..12u64)
            .map(|id| ChunkSpec::new(id, id.to_le_bytes().to_vec()))
            .collect(),
    );
    batch_job.priority = JobPriority::Batch;

    let rep = coord
        .submit_job_with_routing(
            &batch_job,
            &[],
            &routing,
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("shed batch job completes on AC peer");

    assert_eq!(rep.results.len(), 12);
    assert_eq!(
        ac_lan_hits.load(Ordering::Relaxed),
        12,
        "AC LAN peer must absorb 100% of shed batch chunks"
    );
    assert_eq!(
        laptop_hits.load(Ordering::Relaxed),
        0,
        "unplugged battery laptop must execute 0 shed batch chunks while AC peer is alive"
    );

    // 2. Shut down the AC LAN peer: next Batch sweep must still complete on the laptop with
    //    ZERO dropped tasks!
    w_ac.shutdown();
    std::thread::sleep(Duration::from_millis(50));

    let rep_fallback = coord
        .submit_job_with_routing(
            &batch_job,
            &[],
            &routing,
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("fallback batch job completes with zero dropped tasks");

    assert_eq!(rep_fallback.results.len(), 12);
    assert_eq!(laptop_hits.load(Ordering::Relaxed), 12);

    // 3. Interactive job runs immediately on remaining laptop without being stalled.
    let mut interactive_job = ClusterJob::new(
        26,
        (0..4u64)
            .map(|id| ChunkSpec::new(id, id.to_le_bytes().to_vec()))
            .collect(),
    );
    interactive_job.priority = JobPriority::Interactive;

    let rep_int = coord
        .submit_job_with_routing(
            &interactive_job,
            &[],
            &routing,
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("interactive job completes");
    assert_eq!(rep_int.results.len(), 4);
    assert_eq!(laptop_hits.load(Ordering::Relaxed), 16);
}
