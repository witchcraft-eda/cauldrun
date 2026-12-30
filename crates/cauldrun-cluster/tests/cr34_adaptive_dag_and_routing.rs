//! CR34 end-to-end integration tests covering:
//! 1. Conditional early-exit screening DAG (`SYS05b` worst-corner pattern) with `EarlyExit` and
//!    selective `SkipNodes`, verifying downstream heavy signoff waves never execute and replays
//!    hit `TaskReceiptCache` with zero recomputation.
//! 2. Dynamic `Ask/Tell` BO / `6σ` adaptive DAG appending new candidate nodes across 4 adaptive
//!    rounds locally, over live loopback TLS 1.3 mTLS (`execute_adaptive_pull`), and across 200
//!    fault-injected `SimCluster` seeds with `0` lost/duplicated outputs and bit-identical replay.
//! 3. Live loopback TLS 1.3 mTLS streaming `ChunkProgress` + thin-client binary payload delivery
//!    (5 ordered frames `sequence = 0..5`, `is_final = true` on last) and `ExecutionContext`
//!    short-timeout / cancellation propagation (`< 50 ms`) to slow remote chunks.
//! 4. `HardwareWisdom`-aware heterogeneous peer routing over live loopback TLS 1.3 mTLS peers
//!    (simulated Apple Silicon Mac `SME2` + Metal UMA peer vs Zen 5 `AVX-512` + RX 9070 XT HIP
//!    peer), thermal/battery load redirection, and combined multi-chunk heterogeneous throughput
//!    achieving `>= 85%` of ideal combined peer capacity.

use cauldrun_cluster::{
    AdaptiveDagAction, AttestedClaims, BlobDigest, BlobStore, BlobStoreBackend, ChunkProgress,
    ChunkSpec, ClusterCancelToken, ClusterClient, ClusterError, ClusterJob, ClusterRoutingOptions,
    ClusterWorker, CostTierPolicy, DagBranchDecision, DagExecutor, DagNode, DagNodeOutput, DagSpec,
    FleetPacingMode, JobLimits, LocalCas, PoliteWorkstationConfig, PowerThermalHysteresisConfig,
    PowerThermalProbe, PowerThermalSnapshot, PullCoordinator, PullWorker, RetentionPolicy,
    SimAdaptiveDagRunReport, SimCluster, SimFaultKind, SimFaultProfile, SimWorkerSpec,
    SimulatedPowerThermalProbe, TaskReceiptCache, ThermalPressure, TrustRoot, WorkerCapabilities,
    WorkloadAffinity,
};
use cauldrun_core::{
    HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, JobPriority, MemoryBudget,
    WisdomStr,
};
use cauldrun_scheduler::{CancelToken, ExecutionContext};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().expect("valid loopback address")
}

fn precise_simulated_work(target: Duration) {
    let deadline = Instant::now() + target;

    while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
        if rem > Duration::from_millis(5) {
            thread::sleep(Duration::from_millis(1));
        } else {
            std::hint::spin_loop();
        }
    }
}

fn mock_apple_silicon_wisdom() -> HardwareWisdom {
    HardwareWisdom {
        fingerprint: HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("aarch64"),
            cpu_cores: 16,
            fast_cores: 12,
            l1d_bytes: 131_072,
            l2_bytes: 33_554_432,
            l3_slc_bytes: 67_108_864,
            has_sme2: true,
            has_avx512: false,
            gpu_name: WisdomStr::from_str_truncating("Apple M6 Max"),
            gpu_is_uma: true,
        },
        stream_triad_gbps: 540.0,
        l2_bandwidth_gbps: 1_280.0,
        slc_bandwidth_gbps: 720.0,
        l2_knee_bytes: 33_554_432,
        slc_knee_bytes: 67_108_864,
        scalar_gflops: 48.0,
        simd_peak_gflops: 260.0,
        matrix_peak_gflops: 1_400.0,
        dispatch_overhead_ns: 640,
        calibration_elapsed_ms: 95,
        par_min_grain_ns: 2_800,
        det_reduce_leaf_len: 1024,
        gpu_crossover_flops: 3_200_000,
        gpu_crossover_bytes: 2_400_000,
        sparse_direct_to_supernodal_nnz: 16_384,
        cpu_gpu_split_ratio: 0.40,
        sustained_thermal_concurrency: 12,
    }
}

fn mock_zen5_rx9070xt_wisdom() -> HardwareWisdom {
    HardwareWisdom {
        fingerprint: HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("x86_64"),
            cpu_cores: 32,
            fast_cores: 32,
            l1d_bytes: 49_152,
            l2_bytes: 1_048_576,
            l3_slc_bytes: 67_108_864,
            has_sme2: false,
            has_avx512: true,
            gpu_name: WisdomStr::from_str_truncating("AMD Radeon RX 9070 XT"),
            gpu_is_uma: false,
        },
        stream_triad_gbps: 110.0,
        l2_bandwidth_gbps: 960.0,
        slc_bandwidth_gbps: 420.0,
        l2_knee_bytes: 1_048_576,
        slc_knee_bytes: 67_108_864,
        scalar_gflops: 56.0,
        simd_peak_gflops: 920.0,
        matrix_peak_gflops: 460.0,
        dispatch_overhead_ns: 1_150,
        calibration_elapsed_ms: 108,
        par_min_grain_ns: 4_100,
        det_reduce_leaf_len: 1024,
        gpu_crossover_flops: 6_400_000,
        gpu_crossover_bytes: 8_388_608,
        sparse_direct_to_supernodal_nnz: 24_576,
        cpu_gpu_split_ratio: 0.20,
        sustained_thermal_concurrency: 16,
    }
}

#[test]
fn conditional_early_exit_and_skip_nodes_prune_heavy_signoff_and_memoize_replay() {
    let cas = Arc::new(LocalCas::in_memory());
    let cache = Arc::new(TaskReceiptCache::new());
    let exec = DagExecutor::new(cas.clone(), Arc::clone(&cache));

    let spice_tool = BlobDigest::compute(b"ginger-spice-v0.6");
    let signoff_tool = BlobDigest::compute(b"maestro-signoff-v0.3");
    let netlist = cas.put_with_retention(
        b"M1 out in 0 0 nfet L=14n W=1u; R1 out vdd 4k".to_vec(),
        RetentionPolicy::DiskCache { max_ttl: None },
    );

    // SYS05b worst-corner screening DAG:
    // Wave 0: `screen_ss_125c`, `screen_ff_m40c`
    // Wave 1 (heavy): `mc_6sigma_0`, `mc_6sigma_1`, `pv_drc_full`
    // Wave 2 (final): `signoff_report`
    let dag = DagSpec::new(vec![
        DagNode::new("screen_ss_125c", spice_tool)
            .with_inputs(vec![netlist])
            .with_params(b"gain_db=42.0".to_vec()),
        DagNode::new("screen_ff_m40c", spice_tool)
            .with_inputs(vec![netlist])
            .with_params(b"gain_db=68.5".to_vec()),
        DagNode::new("mc_6sigma_0", signoff_tool)
            .with_dependencies(vec!["screen_ss_125c".into()])
            .with_params(b"samples=50000".to_vec()),
        DagNode::new("mc_6sigma_1", signoff_tool)
            .with_dependencies(vec!["screen_ss_125c".into(), "screen_ff_m40c".into()])
            .with_params(b"samples=50000".to_vec()),
        DagNode::new("pv_drc_full", signoff_tool)
            .with_dependencies(vec!["screen_ff_m40c".into()])
            .with_params(b"deck=signoff_2nm".to_vec()),
        DagNode::new("signoff_report", signoff_tool)
            .with_dependencies(vec![
                "mc_6sigma_0".into(),
                "mc_6sigma_1".into(),
                "pv_drc_full".into(),
            ])
            .with_params(b"summary=sys05b".to_vec()),
    ]);

    let executed_ids: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let runner = |node: &DagNode, inputs: &[BlobDigest], store: &dyn BlobStoreBackend| {
        executed_ids.lock().unwrap().push(node.id.clone());

        let mut payload = Vec::new();
        payload.extend_from_slice(node.id.as_bytes());
        payload.push(b':');
        payload.extend_from_slice(&node.params);
        for d in inputs {
            let b = store.get(d)?.expect("input present in CAS");
            payload.extend_from_slice(&b);
        }

        let digest = BlobDigest::compute(&payload);
        store.put_verified(digest, payload)?;

        Ok(DagNodeOutput {
            output_blobs: vec![digest],
            metadata: node.params.clone(),
        })
    };

    // 1. Cold run: `screen_ss_125c` fails 60 dB gain spec -> trips EarlyExit immediately!
    let report = exec
        .execute_local_conditional(&dag, &ClusterCancelToken::none(), runner, |snap| {
            if let Some(rec) = snap.receipt("screen_ss_125c")
                && rec.metadata == b"gain_db=42.0"
            {
                return Ok(DagBranchDecision::EarlyExit {
                    reason: "SYS05b worst-corner SS 125C gain 42.0 dB < 60.0 dB spec".into(),
                });
            }
            Ok(DagBranchDecision::Continue)
        })
        .expect("conditional early-exit DAG succeeds");

    assert_eq!(report.rounds_executed, 1);
    assert_eq!(report.executed_nodes, 2);
    assert_eq!(report.cache_hits, 0);
    assert_eq!(
        report.early_exit_reason.as_deref(),
        Some("SYS05b worst-corner SS 125C gain 42.0 dB < 60.0 dB spec")
    );
    assert_eq!(
        report.skipped_nodes,
        vec![
            "mc_6sigma_0",
            "mc_6sigma_1",
            "pv_drc_full",
            "signoff_report"
        ]
    );
    assert!(!report.receipts.contains_key("mc_6sigma_0"));
    assert!(!report.receipts.contains_key("signoff_report"));
    assert_eq!(executed_ids.lock().unwrap().len(), 2);

    // 2. Replay identical DAG: screening wave hits 100% TaskReceiptCache (0 runner calls) and
    //    still trips EarlyExit without executing heavy signoff!
    let replay = exec
        .execute_local_conditional(
            &dag,
            &ClusterCancelToken::none(),
            |node, _, _| panic!("cached replay must not execute node `{}`", node.id),
            |snap| {
                let blob = snap
                    .read_node_output("screen_ss_125c", 0)?
                    .expect("cached screening output blob exists in CAS");
                assert!(blob.starts_with(b"screen_ss_125c:gain_db=42.0"));

                Ok(DagBranchDecision::EarlyExit {
                    reason: "SYS05b cached worst-corner screening failure".into(),
                })
            },
        )
        .expect("cached conditional replay succeeds");

    assert_eq!(replay.executed_nodes, 0);
    assert_eq!(replay.cache_hits, 2);
    assert_eq!(replay.rounds_executed, 1);
    assert_eq!(replay.skipped_nodes, report.skipped_nodes);
    assert_eq!(
        replay.early_exit_reason.as_deref(),
        Some("SYS05b cached worst-corner screening failure")
    );

    // 3. Selective `SkipNodes`: prune ONLY `mc_6sigma_0` and `mc_6sigma_1` (which transitively
    //    prunes `signoff_report`) while allowing independent `pv_drc_full` to execute cleanly!
    let selective = exec
        .execute_local_conditional(&dag, &ClusterCancelToken::none(), runner, |snap| {
            if snap.round == 0 {
                return Ok(DagBranchDecision::SkipNodes(vec![
                    "mc_6sigma_0".into(),
                    "mc_6sigma_1".into(),
                ]));
            }
            Ok(DagBranchDecision::Continue)
        })
        .expect("selective SkipNodes DAG succeeds");

    assert_eq!(selective.early_exit_reason, None);
    assert_eq!(selective.rounds_executed, 2);
    assert_eq!(selective.cache_hits, 2);
    assert_eq!(selective.executed_nodes, 1);
    assert!(selective.receipts.contains_key("pv_drc_full"));
    assert_eq!(
        selective.skipped_nodes,
        vec!["mc_6sigma_0", "mc_6sigma_1", "signoff_report"]
    );
}

fn evaluate_bo_objective(x_milli: i64) -> i64 {
    // Convex synthetic FOM maximized at x_milli = 750 (yields FOM = 10_000_000).
    let diff = x_milli - 750;
    10_000_000 - diff * diff
}

fn bo_node_runner(
    node: &DagNode,
    inputs: &[BlobDigest],
    store: &dyn BlobStoreBackend,
) -> Result<DagNodeOutput, ClusterError> {
    let x_milli = i64::from_le_bytes(node.params.as_slice().try_into().map_err(|_| {
        ClusterError::Protocol {
            message: format!("invalid i64 candidate param in `{}`", node.id),
        }
    })?);

    // Ensure every upstream dependency output blob is present and readable in CAS.
    for d in inputs {
        let _ = store.get(d)?.ok_or_else(|| ClusterError::Protocol {
            message: format!("missing upstream blob {d} for `{}`", node.id),
        })?;
    }

    let score = evaluate_bo_objective(x_milli);
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&x_milli.to_le_bytes());
    out.extend_from_slice(&score.to_le_bytes());

    let digest = BlobDigest::compute(&out);
    store.put_verified(digest, out.clone())?;

    Ok(DagNodeOutput {
        output_blobs: vec![digest],
        metadata: out,
    })
}

fn make_bo_controller(
    tool: BlobDigest,
    total_rounds: usize,
) -> impl FnMut(&cauldrun_cluster::AdaptiveWaveSnapshot<'_>) -> Result<AdaptiveDagAction, ClusterError>
{
    let step_sizes = [160i64, 80, 30];

    move |snap| {
        // Inspect all completed wave outputs from CAS to pick the incumbent best candidate.
        let mut best_id = String::new();
        let mut best_x = 0i64;
        let mut best_score = i64::MIN;

        for node_id in &snap.completed_wave_nodes {
            let raw = snap
                .read_node_output(node_id, 0)?
                .ok_or_else(|| ClusterError::Protocol {
                    message: format!("missing CAS output for completed BO node `{node_id}`"),
                })?;

            let x = i64::from_le_bytes(raw[0..8].try_into().unwrap());
            let score = i64::from_le_bytes(raw[8..16].try_into().unwrap());
            if score > best_score {
                best_score = score;
                best_x = x;
                best_id = node_id.clone();
            }
        }

        if snap.round + 1 >= total_rounds {
            return Ok(AdaptiveDagAction::Complete);
        }

        let delta = step_sizes[snap.round.min(step_sizes.len() - 1)];
        let next_round = snap.round + 1;
        let cand_lo = DagNode::new(format!("bo_r{next_round}_lo"), tool)
            .with_dependencies(vec![best_id.clone()])
            .with_params((best_x - delta).to_le_bytes().to_vec());
        let cand_hi = DagNode::new(format!("bo_r{next_round}_hi"), tool)
            .with_dependencies(vec![best_id])
            .with_params((best_x + delta).to_le_bytes().to_vec());

        Ok(AdaptiveDagAction::AppendNodes(vec![cand_lo, cand_hi]))
    }
}

#[test]
fn dynamic_ask_tell_bo_dag_converges_locally_over_mtls_and_across_200_simcluster_seeds() {
    let tool = BlobDigest::compute(b"minimancer-bo-6sigma-v0.4");
    let build_initial = || {
        DagSpec::new(vec![
            DagNode::new("bo_r0_a", tool).with_params(450i64.to_le_bytes().to_vec()),
            DagNode::new("bo_r0_b", tool).with_params(600i64.to_le_bytes().to_vec()),
            DagNode::new("bo_r0_c", tool).with_params(1100i64.to_le_bytes().to_vec()),
        ])
    };

    // 1. Local 4-round Ask/Tell BO adaptive execution (3 seed nodes + 3 * 2 = 6 appended = 9 nodes).
    let cas = Arc::new(LocalCas::in_memory());
    let cache = Arc::new(TaskReceiptCache::new());
    let exec = DagExecutor::new(cas.clone(), Arc::clone(&cache));

    let local_rep = exec
        .execute_adaptive_local(
            &build_initial(),
            4,
            &ClusterCancelToken::none(),
            bo_node_runner,
            make_bo_controller(tool, 4),
        )
        .expect("local 4-round Ask/Tell BO DAG succeeds");

    assert_eq!(local_rep.rounds_executed, 4);
    assert_eq!(local_rep.appended_nodes, 6);
    assert_eq!(local_rep.executed_nodes, 9);
    assert_eq!(local_rep.cache_hits, 0);
    assert!(local_rep.skipped_nodes.is_empty());
    assert_eq!(local_rep.early_exit_reason, None);

    // Check that BO narrowed from initial best x=600 -> 760 -> 760-80=680 vs 840 -> 760+/-30 -> closer to 750!
    let mut best_local_score = i64::MIN;
    for receipt in local_rep.receipts.values() {
        let bytes = cas
            .get_plain(&receipt.output_blobs[0])
            .expect("BO output in CAS");
        let score = i64::from_le_bytes(bytes[8..16].try_into().unwrap());
        best_local_score = best_local_score.max(score);
    }
    assert!(
        best_local_score > evaluate_bo_objective(600),
        "adaptive BO must improve over initial wave best score"
    );

    // Warm replay of the exact same 4-round Ask/Tell controller hits 9/9 cache skips!
    let local_warm = exec
        .execute_adaptive_local(
            &build_initial(),
            4,
            &ClusterCancelToken::none(),
            |node, _, _| panic!("warm adaptive BO replay must not re-run `{}`", node.id),
            make_bo_controller(tool, 4),
        )
        .expect("warm adaptive BO replay succeeds");
    assert_eq!(local_warm.cache_hits, 9);
    assert_eq!(local_warm.executed_nodes, 0);
    assert_eq!(local_warm.rounds_executed, 4);
    assert_eq!(local_warm.appended_nodes, 6);

    // 2. Live loopback TLS 1.3 mTLS `execute_adaptive_pull` verification.
    let root = TrustRoot::derive(b"cr34-adaptive-pull-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");
    let pull_worker = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("bo-mtls-worker"))
            .expect("issue cert"),
        WorkerCapabilities::detect_local("bo-mtls-worker"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |ctx, payload| {
            for d in ctx.blob_digests() {
                let _ = ctx.blob(d).ok_or("missing upstream blob")?;
            }
            let x_milli = i64::from_le_bytes(payload.try_into().map_err(|_| "bad payload")?);
            let score = evaluate_bo_objective(x_milli);
            let mut out = Vec::with_capacity(16);
            out.extend_from_slice(&x_milli.to_le_bytes());
            out.extend_from_slice(&score.to_le_bytes());
            Ok(out)
        },
    )
    .expect("connect mTLS pull worker");
    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));

    let pull_cas = Arc::new(LocalCas::in_memory());
    let pull_exec = DagExecutor::new(pull_cas, Arc::new(TaskReceiptCache::new()));
    let pull_rep = pull_exec
        .execute_adaptive_pull(
            &build_initial(),
            &coord,
            &ClusterRoutingOptions::default(),
            4,
            &ClusterCancelToken::none(),
            make_bo_controller(tool, 4),
        )
        .expect("live mTLS execute_adaptive_pull succeeds");

    assert_eq!(pull_rep.rounds_executed, 4);
    assert_eq!(pull_rep.appended_nodes, 6);
    assert_eq!(pull_rep.executed_nodes, 9);

    let local_outputs: BTreeMap<String, Vec<BlobDigest>> = local_rep
        .receipts
        .iter()
        .map(|(k, r)| (k.clone(), r.output_blobs.clone()))
        .collect();
    let pull_outputs: BTreeMap<String, Vec<BlobDigest>> = pull_rep
        .receipts
        .iter()
        .map(|(k, r)| (k.clone(), r.output_blobs.clone()))
        .collect();
    assert_eq!(pull_outputs, local_outputs);

    pull_worker.shutdown();
    coord.shutdown();

    // 3. 200 fault-injected `SimCluster::run_adaptive_dag` seeds: 0 lost/duplicated outputs,
    //    identical outputs to local baseline, and bit-identical replay!
    let shared_root = TrustRoot::derive(b"cr34-sim-200-seeds-ca");
    let sim_workers = vec![
        SimWorkerSpec::personal("sim-mac-ac")
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
            .with_base_latency_ms(6),
        SimWorkerSpec::personal("sim-zen5-ac")
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
            .with_base_latency_ms(5),
        SimWorkerSpec::personal("sim-laptop-bat")
            .with_power_thermal(PowerThermalSnapshot::battery(
                Some(55),
                ThermalPressure::Fair,
                0,
            ))
            .with_base_latency_ms(9),
        SimWorkerSpec::personal("sim-skew-peer")
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
            .with_base_latency_ms(7)
            .with_clock_skew_ms(300),
    ];
    let chaos = SimFaultProfile::chaos();

    let mut fault_totals: BTreeMap<SimFaultKind, usize> = BTreeMap::new();
    let mut total_attempts = 0usize;
    let mut total_retries = 0usize;
    let mut saved_replays: Vec<(u64, SimAdaptiveDagRunReport)> = Vec::new();
    let t0 = Instant::now();

    for idx in 0..200u64 {
        let seed = 0xC340_0000_0000_0001u64.wrapping_add(idx.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut cluster =
            SimCluster::with_trust_root(seed, shared_root.clone(), sim_workers.clone(), chaos);

        let sim_rep = cluster
            .run_adaptive_dag(
                &build_initial(),
                4,
                &ClusterCancelToken::none(),
                bo_node_runner,
                make_bo_controller(tool, 4),
            )
            .unwrap_or_else(|err| panic!("adaptive sim seed {seed:#018x} failed: {err}"));

        assert_eq!(sim_rep.lost_outputs, 0, "lost outputs on seed {seed:#018x}");
        assert_eq!(
            sim_rep.duplicated_outputs, 0,
            "duplicated outputs on seed {seed:#018x}"
        );
        assert_eq!(sim_rep.adaptive_report.rounds_executed, 4);
        assert_eq!(sim_rep.adaptive_report.appended_nodes, 6);
        assert_eq!(sim_rep.adaptive_report.executed_nodes, 9);
        assert_eq!(sim_rep.adaptive_report.cache_hits, 0);

        let sim_outputs: BTreeMap<String, Vec<BlobDigest>> = sim_rep
            .adaptive_report
            .receipts
            .iter()
            .map(|(k, r)| (k.clone(), r.output_blobs.clone()))
            .collect();
        assert_eq!(
            sim_outputs, local_outputs,
            "adaptive sim seed {seed:#018x} diverged from canonical BO outputs"
        );

        total_attempts += sim_rep.total_attempts;
        total_retries += sim_rep.total_retries;
        for ev in &sim_rep.events {
            *fault_totals.entry(ev.kind).or_insert(0) += 1;
        }

        if idx % 10 == 0 {
            saved_replays.push((seed, sim_rep));
        }
    }

    for required_kind in [
        SimFaultKind::WorkerDrop,
        SimFaultKind::PauseBarrierThermalStall,
        SimFaultKind::PartialWriteOrDigestCorruption,
        SimFaultKind::TlsCertExpired,
        SimFaultKind::TlsCertRevoked,
        SimFaultKind::ClockSkewInjected,
    ] {
        assert!(
            fault_totals.get(&required_kind).copied().unwrap_or(0) > 0,
            "expected fault class {required_kind:?} across 200 adaptive SimCluster seeds"
        );
    }

    // Verify bit-identical replay across all 20 saved seeds!
    for (seed, original) in &saved_replays {
        let mut cluster =
            SimCluster::with_trust_root(*seed, shared_root.clone(), sim_workers.clone(), chaos);
        let replayed = cluster
            .run_adaptive_dag(
                &build_initial(),
                4,
                &ClusterCancelToken::none(),
                bo_node_runner,
                make_bo_controller(tool, 4),
            )
            .expect("adaptive replay succeeds");

        assert_eq!(replayed.replay_digest, original.replay_digest);
        assert_eq!(&replayed, original);
    }

    // Also verify conditional EarlyExit inside fault-injected `SimCluster::run_adaptive_dag`.
    let mut exit_cluster = SimCluster::with_trust_root(
        0xC340_EA21_E817,
        shared_root,
        sim_workers,
        SimFaultProfile::chaos(),
    );
    let screening_dag = DagSpec::new(vec![
        DagNode::new("screen_0", tool).with_params(450i64.to_le_bytes().to_vec()),
        DagNode::new("heavy_signoff", tool)
            .with_dependencies(vec!["screen_0".into()])
            .with_params(750i64.to_le_bytes().to_vec()),
    ]);
    let sim_exit = exit_cluster
        .run_adaptive_dag(
            &screening_dag,
            4,
            &ClusterCancelToken::none(),
            bo_node_runner,
            |_| {
                Ok(AdaptiveDagAction::EarlyExit {
                    reason: "sim-screen-failed".into(),
                })
            },
        )
        .expect("sim early exit succeeds");

    assert_eq!(sim_exit.lost_outputs, 0);
    assert_eq!(sim_exit.duplicated_outputs, 0);
    assert_eq!(sim_exit.adaptive_report.executed_nodes, 1);
    assert_eq!(
        sim_exit.adaptive_report.skipped_nodes,
        vec!["heavy_signoff"]
    );
    assert_eq!(
        sim_exit.adaptive_report.early_exit_reason.as_deref(),
        Some("sim-screen-failed")
    );

    println!(
        "[CR34 SimAdaptiveDAG] 200 seeds (4 BO rounds, 9 nodes/seed) completed in {:.2} s | attempts={} retries={} lost=0 duplicated=0 | replayed_verified={} | faults={:?}",
        t0.elapsed().as_secs_f64(),
        total_attempts,
        total_retries,
        saved_replays.len(),
        fault_totals
    );
}

#[test]
fn live_mtls_streaming_chunk_progress_and_execution_context_cancellation() {
    let root = TrustRoot::derive(b"cr34-streaming-progress-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");

    let slow_started = Arc::new(AtomicBool::new(false));
    let worker_observed_cancel = Arc::new(AtomicBool::new(false));

    let slow_started_cb = Arc::clone(&slow_started);
    let worker_cancel_cb = Arc::clone(&worker_observed_cancel);

    let worker = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("thin-client-peer"))
            .expect("issue cert"),
        WorkerCapabilities::detect_local("thin-client-peer"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |ctx, payload| {
            if payload == b"stream-5" {
                for seq in 0..5u64 {
                    let frac = (seq + 1) as f32 / 5.0;
                    let is_final = seq == 4;
                    let mut frame_bytes = Vec::with_capacity(24);
                    frame_bytes.extend_from_slice(b"WAVE");
                    frame_bytes.extend_from_slice(&seq.to_le_bytes());
                    frame_bytes.extend_from_slice(&(seq * 1_024 + 7).to_le_bytes());

                    let sent = ctx.report_stream_frame(frac, seq, frame_bytes, is_final);
                    assert!(sent, "report_stream_frame must succeed for seq {seq}");
                    thread::sleep(Duration::from_millis(6));
                }

                return Ok(b"stream-done".to_vec());
            }

            if payload == b"slow-cancel" {
                slow_started_cb.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    if ctx.is_cancelled() {
                        worker_cancel_cb.store(true, Ordering::Release);
                        return Err("cancelled via ExecutionContext".into());
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                return Ok(b"too-late".to_vec());
            }

            Ok(payload.to_vec())
        },
    )
    .expect("connect mTLS streaming worker");
    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));

    // 1. Live loopback mTLS streaming ChunkProgress delivery: 5 ordered binary frames
    //    (sequence = 0..5, is_final = true on last) verified intact at the coordinator.
    let stream_job = ClusterJob::new(34, vec![ChunkSpec::new(0, b"stream-5".to_vec())]);
    let observed_frames: Mutex<Vec<ChunkProgress>> = Mutex::new(Vec::new());

    let stream_rep = coord
        .submit_job_with_policy_and_progress(
            &stream_job,
            &[],
            &ClusterCancelToken::none(),
            |progress| {
                observed_frames.lock().unwrap().push(progress);
            },
        )
        .expect("streaming mTLS job succeeds");

    assert_eq!(stream_rep.results.len(), 1);
    assert_eq!(stream_rep.results[0].payload, b"stream-done");

    let all_updates = observed_frames.into_inner().unwrap();
    let payload_frames: Vec<&ChunkProgress> = all_updates
        .iter()
        .filter(|p| !p.payload.is_empty())
        .collect();
    assert_eq!(
        payload_frames.len(),
        5,
        "expected exactly 5 streamed binary frames, got {all_updates:?}"
    );

    for (idx, frame) in payload_frames.iter().enumerate() {
        let seq = idx as u64;
        assert_eq!(frame.chunk_id, 0);
        assert_eq!(frame.sequence, seq);
        assert_eq!(frame.is_final, idx == 4);
        assert!((frame.fraction - ((seq + 1) as f32 / 5.0)).abs() < 1e-6);

        let mut expected_payload = Vec::with_capacity(24);
        expected_payload.extend_from_slice(b"WAVE");
        expected_payload.extend_from_slice(&seq.to_le_bytes());
        expected_payload.extend_from_slice(&(seq * 1_024 + 7).to_le_bytes());
        assert_eq!(frame.payload, expected_payload);

        // Verify standalone thin-client wire roundtrip on every frame.
        let wire = frame.to_wire_bytes().expect("encode thin-client frame");
        let decoded = ChunkProgress::from_wire_bytes(&wire).expect("decode thin-client frame");
        assert_eq!(&decoded, *frame);
    }

    // Final completion notification marks completed_chunks == 1 with monotonic sequence == 5.
    let completion_frame = all_updates.last().expect("completion frame emitted");
    assert_eq!(completion_frame.completed_chunks, 1);
    assert_eq!(completion_frame.total_chunks, 1);
    assert_eq!(completion_frame.sequence, 5);
    assert!(completion_frame.is_final);

    // 2. ExecutionContext short timeout + MemoryBudget bridge -> cancels slow remote chunk cleanly!
    let budget = Arc::new(MemoryBudget::new(64 * 1024 * 1024));
    let timeout = Duration::from_millis(80);
    let exec_ctx = ExecutionContext::interactive()
        .with_memory_budget(Arc::clone(&budget))
        .with_timeout(timeout);

    let limits = JobLimits::from_execution_context(&exec_ctx, Duration::from_secs(30), 2);
    assert_eq!(limits.max_memory_bytes, 64 * 1024 * 1024);
    assert!(limits.chunk_timeout <= timeout);
    assert_eq!(limits.max_retries, 2);

    let linked_cancel = ClusterCancelToken::from_execution_context(&exec_ctx);
    let slow_job = ClusterJob::new(35, vec![ChunkSpec::new(0, b"slow-cancel".to_vec())])
        .with_priority(JobPriority::Interactive)
        .with_limits(limits);

    let t_submit = Instant::now();
    let cancel_err = coord
        .submit_job_with_policy(&slow_job, &[], &linked_cancel)
        .expect_err("short ExecutionContext timeout must cancel slow remote chunk");
    let total_elapsed = t_submit.elapsed();

    assert!(
        matches!(cancel_err, ClusterError::Cancelled),
        "expected ClusterError::Cancelled, got {cancel_err:?}"
    );
    assert!(
        slow_started.load(Ordering::Acquire),
        "remote worker must have started executing before timeout cancellation"
    );

    let post_deadline_overshoot = total_elapsed.saturating_sub(timeout);
    assert!(
        post_deadline_overshoot < Duration::from_millis(50),
        "ExecutionContext deadline cancellation overshoot was {post_deadline_overshoot:?} (total {total_elapsed:?}), expected < 50 ms"
    );

    let wait_worker = Instant::now() + Duration::from_millis(50);
    while !worker_observed_cancel.load(Ordering::Acquire) && Instant::now() < wait_worker {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(
        worker_observed_cancel.load(Ordering::Acquire),
        "remote mTLS worker must observe cancellation promptly"
    );

    // 3. Explicit CancelToken inside ExecutionContext also propagates `< 50 ms` over ClusterClient.
    let tcp_worker = ClusterWorker::bind(
        loopback(),
        WorkerCapabilities::detect_local("tcp-stream-worker"),
        Arc::new(BlobStore::in_memory()),
        |ctx, payload| {
            if payload == b"tcp-stream" {
                assert!(ctx.report_stream_frame(0.5, 0, b"tcp-frame-0".to_vec(), false));
                assert!(ctx.report_stream_frame(1.0, 1, b"tcp-frame-1".to_vec(), true));
                return Ok(b"tcp-ok".to_vec());
            }

            let limit = Instant::now() + Duration::from_secs(5);
            while Instant::now() < limit {
                if ctx.is_cancelled() {
                    return Err("tcp cancelled".into());
                }
                thread::sleep(Duration::from_millis(1));
            }
            Ok(vec![])
        },
    )
    .expect("bind TCP worker");

    let tcp_client = ClusterClient::connect(&[tcp_worker.local_addr()]).expect("connect TCP");
    let tcp_frames: Mutex<Vec<ChunkProgress>> = Mutex::new(Vec::new());
    let tcp_rep = tcp_client
        .submit_job_with_progress(
            &ClusterJob::new(36, vec![ChunkSpec::new(0, b"tcp-stream".to_vec())]),
            &ClusterCancelToken::none(),
            |p| tcp_frames.lock().unwrap().push(p),
        )
        .expect("TCP streaming job succeeds");
    assert_eq!(tcp_rep.results[0].payload, b"tcp-ok");
    let tcp_payloads: Vec<Vec<u8>> = tcp_frames
        .into_inner()
        .unwrap()
        .into_iter()
        .filter(|p| !p.payload.is_empty())
        .map(|p| p.payload)
        .collect();
    assert_eq!(
        tcp_payloads,
        vec![b"tcp-frame-0".to_vec(), b"tcp-frame-1".to_vec()]
    );

    let root_cancel = CancelToken::new();
    let cancel_ctx = ExecutionContext::interactive().with_cancel(root_cancel.clone());
    let bridge_token = ClusterCancelToken::from_execution_context(&cancel_ctx);

    let cancel_fire_at = Arc::new(Mutex::new(None));
    let cancel_fire_w = Arc::clone(&cancel_fire_at);
    let trigger = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        *cancel_fire_w.lock().unwrap() = Some(Instant::now());
        root_cancel.cancel();
    });

    let tcp_err = tcp_client
        .submit_job(
            &ClusterJob::new(37, vec![ChunkSpec::new(0, b"wait".to_vec())]),
            &bridge_token,
        )
        .expect_err("explicit ExecutionContext cancel must cancel remote job");
    let cancel_done_at = Instant::now();
    trigger.join().unwrap();

    assert!(matches!(tcp_err, ClusterError::Cancelled));
    let cancel_latency = cancel_done_at
        .saturating_duration_since(cancel_fire_at.lock().unwrap().expect("cancel fired"));
    assert!(
        cancel_latency < Duration::from_millis(50),
        "explicit ExecutionContext remote cancel took {cancel_latency:?}, expected < 50 ms"
    );

    println!(
        "[CR34 Streaming + ExecCtx] 5/5 mTLS binary frames delivered in order | ExecutionContext timeout overshoot={:.2} ms | explicit cancel={:.2} ms",
        post_deadline_overshoot.as_secs_f64() * 1_000.0,
        cancel_latency.as_secs_f64() * 1_000.0
    );

    tcp_worker.shutdown();
    worker.shutdown();
    coord.shutdown();
}

#[test]
fn hardware_wisdom_heterogeneous_routing_thermal_shift_and_combined_throughput() {
    let root = TrustRoot::derive(b"cr34-heterogeneous-routing-root");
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
    coord.set_local_node_id(Some("mac-m6-uma".into()));

    let mac_wisdom = mock_apple_silicon_wisdom();
    let zen5_wisdom = mock_zen5_rx9070xt_wisdom();

    let mac_caps = WorkerCapabilities::detect_local("mac-m6-uma")
        .with_cost_tier(0)
        .with_vram_bytes(64 << 30)
        .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
        .with_hardware_wisdom(&mac_wisdom);

    let zen5_caps = WorkerCapabilities::detect_local("zen5-rx9070xt")
        .with_cost_tier(0)
        .with_vram_bytes(16 << 30)
        .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
        .with_hardware_wisdom(&zen5_wisdom);

    let mac_hits = Arc::new(AtomicUsize::new(0));
    let zen5_hits = Arc::new(AtomicUsize::new(0));

    let mac_service_time = Duration::from_millis(24);
    let zen5_service_time = Duration::from_millis(12);

    let mh = Arc::clone(&mac_hits);
    let w_mac = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("mac-m6-uma"))
            .expect("issue mac cert"),
        mac_caps,
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |_ctx, payload| {
            mh.fetch_add(1, Ordering::Relaxed);
            if payload == b"bench" {
                precise_simulated_work(mac_service_time);
            }
            Ok(b"mac-m6-uma".to_vec())
        },
    )
    .expect("connect Mac peer");

    let zh = Arc::clone(&zen5_hits);
    let w_zen5 = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("zen5-rx9070xt"))
            .expect("issue zen5 cert"),
        zen5_caps,
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |_ctx, payload| {
            zh.fetch_add(1, Ordering::Relaxed);
            if payload == b"bench" {
                precise_simulated_work(zen5_service_time);
            }
            Ok(b"zen5-rx9070xt".to_vec())
        },
    )
    .expect("connect Zen5 + RX 9070 XT peer");

    assert!(coord.wait_for_workers(2, Duration::from_secs(2)));

    // Verify HardwareWisdom summaries survived live TLS 1.3 mTLS wire handshake intact.
    let connected = coord.connected_workers();
    let mac_wire_summary = connected
        .iter()
        .find(|(id, _)| id == "mac-m6-uma")
        .and_then(|(_, caps)| caps.hardware_wisdom_summary())
        .expect("mac HardwareWisdom summary advertised over mTLS");
    assert!(mac_wire_summary.has_sme2);
    assert!(mac_wire_summary.has_metal);
    assert!(mac_wire_summary.gpu_is_uma);
    assert!(!mac_wire_summary.has_hip);
    assert_eq!(mac_wire_summary.gpu_name, "Apple M6 Max");
    assert_eq!(mac_wire_summary.stream_triad_gbps, 540.0);

    let zen5_wire_summary = connected
        .iter()
        .find(|(id, _)| id == "zen5-rx9070xt")
        .and_then(|(_, caps)| caps.hardware_wisdom_summary())
        .expect("zen5 HardwareWisdom summary advertised over mTLS");
    assert!(zen5_wire_summary.has_hip);
    assert!(zen5_wire_summary.has_avx512);
    assert!(!zen5_wire_summary.gpu_is_uma);
    assert!(!zen5_wire_summary.has_metal);
    assert_eq!(zen5_wire_summary.gpu_name, "AMD Radeon RX 9070 XT");
    assert_eq!(zen5_wire_summary.simd_peak_gflops, 920.0);

    let make_job = |seed: u64, count: u64, priority: JobPriority, tag: &[u8]| {
        ClusterJob::new(
            seed,
            (0..count)
                .map(|id| ChunkSpec::new(id, tag.to_vec()))
                .collect(),
        )
        .with_priority(priority)
    };

    // 1. HipGpu 6σ MC routes 100% to Zen 5 + RX 9070 XT peer!
    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);
    let hip_rep = coord
        .submit_job_with_routing(
            &make_job(101, 10, JobPriority::Batch, b"mc-6sigma"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::HipGpu),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("HipGpu routing succeeds");
    assert_eq!(hip_rep.results.len(), 10);
    assert_eq!(zen5_hits.load(Ordering::SeqCst), 10);
    assert_eq!(mac_hits.load(Ordering::SeqCst), 0);

    // 2. Sme2Matrix routes 100% to Apple Silicon Mac peer!
    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);
    let sme2_rep = coord
        .submit_job_with_routing(
            &make_job(102, 10, JobPriority::Batch, b"dense-lu"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::Sme2Matrix),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("Sme2Matrix routing succeeds");
    assert_eq!(sme2_rep.results.len(), 10);
    assert_eq!(mac_hits.load(Ordering::SeqCst), 10);
    assert_eq!(zen5_hits.load(Ordering::SeqCst), 0);

    // 3. InteractiveLowLatency routes 100% to Apple Silicon UMA Mac peer!
    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);
    let interactive_rep = coord
        .submit_job_with_routing(
            &make_job(103, 8, JobPriority::Interactive, b"ui-probe"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::InteractiveLowLatency),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("InteractiveLowLatency routing succeeds");
    assert_eq!(interactive_rep.results.len(), 8);
    assert_eq!(mac_hits.load(Ordering::SeqCst), 8);
    assert_eq!(zen5_hits.load(Ordering::SeqCst), 0);

    // 4. MemoryBandwidth routes 100% to highest `stream_triad_gbps` peer (Mac: 540 vs 110 GB/s)!
    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);
    let bw_rep = coord
        .submit_job_with_routing(
            &make_job(104, 8, JobPriority::Batch, b"spmv"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::MemoryBandwidth),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("MemoryBandwidth routing succeeds");
    assert_eq!(bw_rep.results.len(), 8);
    assert_eq!(mac_hits.load(Ordering::SeqCst), 8);
    assert_eq!(zen5_hits.load(Ordering::SeqCst), 0);

    // 5. Avx512Simd routes 100% to Zen 5 peer!
    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);
    let avx_rep = coord
        .submit_job_with_routing(
            &make_job(105, 8, JobPriority::Batch, b"avx512-eval"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::Avx512Simd),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("Avx512Simd routing succeeds");
    assert_eq!(avx_rep.results.len(), 8);
    assert_eq!(zen5_hits.load(Ordering::SeqCst), 8);
    assert_eq!(mac_hits.load(Ordering::SeqCst), 0);

    // 6. Thermal / battery shift on Mac (`PowerThermalHysteresis` -> `ShedBatchToAcPeers`)
    //    redirects Batch `Sme2Matrix` load 100% onto plugged-in AC Zen 5 peer with zero drops!
    sim_probe.set_snapshot(PowerThermalSnapshot::battery(
        Some(35),
        ThermalPressure::Serious,
        100,
    ));
    let _ = coord.sample_power_thermal();
    sim_probe.advance_ms(1_500);
    let (_, pacing_mode) = coord.sample_power_thermal();
    assert_eq!(pacing_mode, FleetPacingMode::ShedBatchToAcPeers);

    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);
    let shifted_rep = coord
        .submit_job_with_routing(
            &make_job(106, 10, JobPriority::Batch, b"thermal-shift"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::Sme2Matrix),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("thermal-shifted batch routing succeeds");
    assert_eq!(shifted_rep.results.len(), 10);
    assert_eq!(
        mac_hits.load(Ordering::SeqCst),
        0,
        "thermally throttled battery Mac must shed Batch load"
    );
    assert_eq!(
        zen5_hits.load(Ordering::SeqCst),
        10,
        "plugged-in AC Zen 5 peer must absorb 100% of thermally shifted Batch load"
    );

    // Recover Mac back to AC + Nominal across hysteresis exit window.
    sim_probe.set_snapshot(PowerThermalSnapshot::ac_nominal(5_000));
    let _ = coord.sample_power_thermal();
    sim_probe.advance_ms(2_500);
    let (_, recovered_mode) = coord.sample_power_thermal();
    assert_eq!(recovered_mode, FleetPacingMode::Normal);

    // 7. Combined heterogeneous multi-chunk throughput (`WorkloadAffinity::Balanced`):
    //    Mac (24 ms/chunk = 41.67 chunks/s) + Zen 5 (12 ms/chunk = 83.33 chunks/s)
    //    -> ideal combined capacity = 125.0 chunks/s!
    //    Assert achieved throughput >= 85% of ideal combined peer capacity!
    let bench_chunks = 36u64;
    mac_hits.store(0, Ordering::SeqCst);
    zen5_hits.store(0, Ordering::SeqCst);

    let bench_start = Instant::now();
    let bench_rep = coord
        .submit_job_with_routing(
            &make_job(107, bench_chunks, JobPriority::Batch, b"bench"),
            &[],
            &ClusterRoutingOptions::default()
                .with_cost_tier_policy(CostTierPolicy::PowerThermalAware)
                .with_affinity(WorkloadAffinity::Balanced),
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("balanced heterogeneous sweep succeeds");
    let bench_elapsed = bench_start.elapsed();

    assert_eq!(bench_rep.results.len(), bench_chunks as usize);
    let mac_completed = mac_hits.load(Ordering::SeqCst);
    let zen5_completed = zen5_hits.load(Ordering::SeqCst);
    assert_eq!(mac_completed + zen5_completed, bench_chunks as usize);
    assert!(
        mac_completed >= 8 && zen5_completed >= 18,
        "expected both heterogeneous peers to contribute proportionally (mac={mac_completed}, zen5={zen5_completed})"
    );

    let ideal_combined_cps =
        (1.0 / mac_service_time.as_secs_f64()) + (1.0 / zen5_service_time.as_secs_f64());
    let actual_cps = (bench_chunks as f64) / bench_elapsed.as_secs_f64();
    let efficiency_pct = (actual_cps / ideal_combined_cps) * 100.0;

    println!(
        "[CR34 Heterogeneous Routing] Balanced {bench_chunks} chunks in {:.2} ms (mac={mac_completed}, zen5={zen5_completed}) | throughput={actual_cps:.1} chunks/s vs ideal={ideal_combined_cps:.1} chunks/s | efficiency={efficiency_pct:.1}%",
        bench_elapsed.as_secs_f64() * 1_000.0
    );

    assert!(
        efficiency_pct >= 85.0,
        "expected combined heterogeneous throughput >= 85% of ideal capacity, measured {efficiency_pct:.1}%"
    );

    w_mac.shutdown();
    w_zen5.shutdown();
    coord.shutdown();
}
