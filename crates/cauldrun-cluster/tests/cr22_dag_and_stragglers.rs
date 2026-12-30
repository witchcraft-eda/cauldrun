//! CR22 end-to-end certification covering:
//! 1. Content-addressed `DagExecutor` + `TaskReceiptCache` hitting 100% cache skip on unchanged
//!    subgraphs, strictly invalidating only transitive downstream dependents on a single-input
//!    mutation, streaming upstream CAS outputs into downstream `calcVal` nodes, rejecting cycles,
//!    and serializing canonical `.wrec`-ready `DagNodeReceipt`s
//! 2. Distributed TLS 1.3 mTLS `DagExecutor::execute_on_cluster`
//! 3. Adaptive straggler speculation cutting p99 sweep tail latency `>= 2×` under simulated
//!    straggler stall with bit-identical `DeterministicFold` results & zero duplicate side effects
//! 4. Checkpointed preemption recovery: a peer saves an intermediate checkpoint blob before
//!    pausing/stalling, and an idle peer seamlessly resumes from that exact checkpoint!

use cauldrun_cluster::{
    AttestedClaims, BlobDigest, BlobStore, BlobStoreBackend, ChunkSpec, ClusterCancelToken,
    ClusterClient, ClusterError, ClusterJob, ClusterRoutingOptions, CostTierPolicy, DagExecutor,
    DagNode, DagNodeOutput, DagNodeReceipt, DagSpec, LocalCas, PoliteWorkstationConfig,
    PullCoordinator, PullWorker, RetentionPolicy, StragglerPolicy, TaskReceiptCache, TrustRoot,
    WorkerCapabilities,
};
use cauldrun_core::{DeterministicFold, JobPriority};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

#[test]
fn dag_executor_memoizes_100_percent_and_invalidates_strictly_downstream_on_mutation() {
    let cas = Arc::new(LocalCas::in_memory());
    let cache = Arc::new(TaskReceiptCache::new());
    let exec = DagExecutor::new(cas.clone(), Arc::clone(&cache));

    let spice_tool = BlobDigest::compute(b"ginger-spice-v0.4");
    let calc_tool = BlobDigest::compute(b"witchcraft-calcval-v0.1");

    let netlist_a = cas.put_with_retention(
        b"R1 in out 1k; C1 out 0 1p".to_vec(),
        RetentionPolicy::DiskCache { max_ttl: None },
    );
    let netlist_b = cas.put_with_retention(
        b"R2 in out 2k; C2 out 0 2p".to_vec(),
        RetentionPolicy::DiskCache { max_ttl: None },
    );

    // Diamond-plus-independent-branch DAG:
    //   sim_a (netlist_a) -> calc_gain_a -> summary
    //   sim_b (netlist_b) -> calc_gain_b -> summary
    let build_dag = |in_a: BlobDigest, in_b: BlobDigest| {
        DagSpec::new(vec![
            DagNode::new("sim_a", spice_tool)
                .with_inputs(vec![in_a])
                .with_params(b"corner=tt".to_vec()),
            DagNode::new("sim_b", spice_tool)
                .with_inputs(vec![in_b])
                .with_params(b"corner=ff".to_vec()),
            DagNode::new("calc_gain_a", calc_tool)
                .with_dependencies(vec!["sim_a".into()])
                .with_params(b"expr=vout/vin".to_vec()),
            DagNode::new("calc_gain_b", calc_tool)
                .with_dependencies(vec!["sim_b".into()])
                .with_params(b"expr=vout/vin".to_vec()),
            DagNode::new("summary", calc_tool)
                .with_dependencies(vec!["calc_gain_a".into(), "calc_gain_b".into()])
                .with_params(b"expr=min(a,b)".to_vec()),
        ])
    };

    let run_count = AtomicUsize::new(0);
    let run_node = |node: &DagNode, inputs: &[BlobDigest], store: &dyn BlobStoreBackend| {
        run_count.fetch_add(1, Ordering::Relaxed);
        let mut combined = Vec::new();
        combined.extend_from_slice(node.id.as_bytes());
        combined.extend_from_slice(&node.params);
        for d in inputs {
            let blob = store.get(d)?.expect("upstream output present in CAS");
            combined.extend_from_slice(&blob);
        }
        let out_digest = BlobDigest::compute(&combined);
        store.put_verified(out_digest, combined)?;
        Ok(DagNodeOutput {
            output_blobs: vec![out_digest],
            metadata: node.id.as_bytes().to_vec(),
        })
    };

    // 1. Cold run: all 5 nodes execute.
    let dag1 = build_dag(netlist_a, netlist_b);
    let rep1 = exec
        .execute_local(&dag1, &ClusterCancelToken::none(), run_node)
        .expect("cold DAG run");
    assert_eq!(rep1.executed_nodes, 5);
    assert_eq!(rep1.cache_hits, 0);
    assert_eq!(run_count.load(Ordering::Relaxed), 5);

    // Verify canonical .wrec receipt serialization roundtrip.
    let summary_receipt = &rep1.receipts["summary"];
    let raw_wrec = summary_receipt.to_canonical_bytes();
    let decoded_wrec = DagNodeReceipt::from_canonical_bytes(&raw_wrec).expect("decode .wrec");
    assert_eq!(
        decoded_wrec.receipt_digest(),
        summary_receipt.receipt_digest()
    );
    assert_eq!(decoded_wrec.output_blobs, summary_receipt.output_blobs);

    // 2. Identical re-run: 100% cache hit (0 compute)!
    let rep2 = exec
        .execute_local(&dag1, &ClusterCancelToken::none(), run_node)
        .expect("warm DAG run");
    assert_eq!(rep2.executed_nodes, 0);
    assert_eq!(rep2.cache_hits, 5);
    assert_eq!(run_count.load(Ordering::Relaxed), 5);

    // 3. Mutate ONLY `netlist_a`: strictly `sim_a`, `calc_gain_a`, and `summary` re-run (3),
    // while `sim_b` and `calc_gain_b` remain 100% cached (2 hits)!
    let netlist_a_v2 = cas.put_with_retention(
        b"R1 in out 1.2k; C1 out 0 1p".to_vec(),
        RetentionPolicy::DiskCache { max_ttl: None },
    );
    let dag_mut = build_dag(netlist_a_v2, netlist_b);
    let rep3 = exec
        .execute_local(&dag_mut, &ClusterCancelToken::none(), run_node)
        .expect("incremental mutated DAG run");

    assert_eq!(rep3.executed_nodes, 3);
    assert_eq!(rep3.cache_hits, 2);
    assert!(rep3.receipts["sim_b"].cache_hit);
    assert!(rep3.receipts["calc_gain_b"].cache_hit);
    assert!(!rep3.receipts["sim_a"].cache_hit);
    assert!(!rep3.receipts["calc_gain_a"].cache_hit);
    assert!(!rep3.receipts["summary"].cache_hit);
    assert_eq!(
        rep3.receipts["calc_gain_b"].output_blobs,
        rep1.receipts["calc_gain_b"].output_blobs
    );
    assert_ne!(
        rep3.receipts["summary"].output_blobs,
        rep1.receipts["summary"].output_blobs
    );

    // 4. Cyclic DAG is rejected cleanly before execution.
    let cyclic = DagSpec::new(vec![
        DagNode::new("a", spice_tool).with_dependencies(vec!["b".into()]),
        DagNode::new("b", spice_tool).with_dependencies(vec!["a".into()]),
    ]);
    assert!(matches!(
        exec.execute_local(&cyclic, &ClusterCancelToken::none(), run_node),
        Err(ClusterError::CyclicDag { .. })
    ));
}

#[test]
fn dag_executor_runs_distributed_over_mtls_and_skips_cached_nodes() {
    let root = TrustRoot::derive(b"cr22-dag-cluster-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");
    let worker_hits = Arc::new(AtomicUsize::new(0));

    let wh = Arc::clone(&worker_hits);
    let worker = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("dag-worker"))
            .unwrap(),
        WorkerCapabilities::detect_local("dag-worker"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |ctx, payload| {
            wh.fetch_add(1, Ordering::Relaxed);
            let mut out = payload.to_vec();
            for d in ctx.blob_digests() {
                let b = ctx.blob(d).ok_or("missing upstream blob")?;
                out.extend_from_slice(&b);
            }
            Ok(out)
        },
    )
    .expect("connect mTLS worker");
    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));

    let cas = Arc::new(LocalCas::in_memory());
    let cache = Arc::new(TaskReceiptCache::new());
    let exec = DagExecutor::new(cas.clone(), cache);

    let input_blob = cas.put_with_retention(
        b"netlist-v1".to_vec(),
        RetentionPolicy::DiskCache { max_ttl: None },
    );
    let tool = BlobDigest::compute(b"tool-v1");

    let dag = DagSpec::new(vec![
        DagNode::new("step1", tool)
            .with_inputs(vec![input_blob])
            .with_params(b"p1:".to_vec()),
        DagNode::new("step2", tool)
            .with_dependencies(vec!["step1".into()])
            .with_params(b"p2:".to_vec()),
    ]);

    let rep1 = exec
        .execute_on_cluster(
            &dag,
            &coord,
            &ClusterRoutingOptions::default(),
            &ClusterCancelToken::none(),
        )
        .expect("cluster DAG cold run");
    assert_eq!(rep1.executed_nodes, 2);
    assert_eq!(rep1.cache_hits, 0);
    assert_eq!(worker_hits.load(Ordering::Relaxed), 2);

    let step2_out = cas
        .get_plain(&rep1.receipts["step2"].output_blobs[0])
        .expect("step2 output in CAS");
    assert_eq!(step2_out.as_ref(), b"p2:p1:netlist-v1");

    // Second cluster run hits 100% cache with zero worker calls!
    let rep2 = exec
        .execute_on_cluster(
            &dag,
            &coord,
            &ClusterRoutingOptions::default(),
            &ClusterCancelToken::none(),
        )
        .expect("cluster DAG warm run");
    assert_eq!(rep2.executed_nodes, 0);
    assert_eq!(rep2.cache_hits, 2);
    assert_eq!(worker_hits.load(Ordering::Relaxed), 2);

    worker.shutdown();
    coord.shutdown();
}

#[test]
fn adaptive_straggler_speculation_cuts_tail_latency_and_migrates_checkpoints_on_pause() {
    let root = TrustRoot::derive(b"cr22-straggler-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");

    // Worker 1 stalls heavily (`350 ms`) on its VERY FIRST chunk after emitting an intermediate
    // checkpoint (`ckpt-progress-50pct`), guaranteeing deterministic straggler & checkpoint
    // migration regardless of thread scheduling.
    let worker1_paused = Arc::new(AtomicBool::new(false));
    let worker1_stalled_once = Arc::new(AtomicBool::new(false));
    let worker2_resumed_checkpoint = Arc::new(AtomicBool::new(false));

    let w1_pause_probe = Arc::clone(&worker1_paused);
    let w1_stalled = Arc::clone(&worker1_stalled_once);
    let w1 = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("straggler-peer"))
            .unwrap(),
        WorkerCapabilities::detect_local("straggler-peer"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig {
            pause_probe: Some(Arc::new(move || w1_pause_probe.load(Ordering::Acquire))),
            yield_poll_interval: Duration::from_millis(2),
            ..Default::default()
        },
        move |ctx, payload| {
            let id = u64::from_le_bytes(payload.try_into().unwrap());
            if !w1_stalled.swap(true, Ordering::AcqRel) {
                let _ = ctx.save_checkpoint(b"ckpt-progress-50pct");
                let end = Instant::now() + Duration::from_millis(600);
                while Instant::now() < end {
                    if ctx.is_cancelled() {
                        return Err("superseded by speculative peer".into());
                    }
                    thread::sleep(Duration::from_millis(2));
                }
            } else {
                thread::sleep(Duration::from_millis(4));
            }
            let val = (id as f64) * 3.25 + ((ctx.seed() & 0xff) as f64) * 1e-3;
            Ok(val.to_le_bytes().to_vec())
        },
    )
    .expect("connect straggler worker");

    let w2_resumed = Arc::clone(&worker2_resumed_checkpoint);
    let w2 = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("fast-peer"))
            .unwrap(),
        WorkerCapabilities::detect_local("fast-peer"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |ctx, payload| {
            let id = u64::from_le_bytes(payload.try_into().unwrap());
            if ctx.resume_checkpoint() == Some(b"ckpt-progress-50pct".as_slice()) {
                w2_resumed.store(true, Ordering::Release);
            }
            thread::sleep(Duration::from_millis(4));
            let val = (id as f64) * 3.25 + ((ctx.seed() & 0xff) as f64) * 1e-3;
            Ok(val.to_le_bytes().to_vec())
        },
    )
    .expect("connect fast worker");

    assert!(coord.wait_for_workers(2, Duration::from_secs(2)));

    let job = ClusterJob::new(
        22,
        (0..12u64)
            .map(|id| ChunkSpec::new(id, id.to_le_bytes().to_vec()))
            .collect(),
    )
    .with_priority(JobPriority::Batch);

    let routing = ClusterRoutingOptions {
        cost_tier_policy: CostTierPolicy::PreferLowestCost,
        max_cost_tier: None,
        require_gpu: false,
        min_vram_bytes: 0,
        straggler_policy: StragglerPolicy {
            enabled: true,
            slowdown_factor_x100: 200,
            min_completed_samples: 2,
            min_straggler_age: Duration::from_millis(15),
            speculate_on_pause: true,
        },
        ..Default::default()
    };

    let progress_calls = AtomicUsize::new(0);
    let t0 = Instant::now();
    let rep = coord
        .submit_job_with_routing(&job, &[], &routing, &ClusterCancelToken::none(), |_| {
            progress_calls.fetch_add(1, Ordering::Relaxed);
        })
        .expect("speculated sweep succeeds");
    let elapsed = t0.elapsed();

    // Must complete dramatically faster than the 600 ms straggler stall (>= 2x faster!).
    assert!(
        elapsed < Duration::from_millis(300),
        "speculative sweep took {elapsed:?}, expected < 300 ms (>= 2x faster than 600 ms stall)"
    );
    assert_eq!(rep.results.len(), 12);
    assert!(
        rep.speculations >= 1,
        "expected at least 1 speculative migration for straggler chunk"
    );
    assert!(
        worker2_resumed_checkpoint.load(Ordering::Acquire),
        "fast peer must receive the intermediate checkpoint blob saved by straggler"
    );
    // Zero duplicate side effects: progress callback fires strictly once per chunk!
    assert_eq!(progress_calls.load(Ordering::Relaxed), 12);

    // Verify bit-identical deterministic fold against direct analytic values.
    let got_sum = ClusterClient::reduce_deterministic(
        &rep.results,
        DeterministicFold::new(4),
        || 0.0_f64,
        |r| f64::from_le_bytes(r.payload.as_slice().try_into().unwrap()),
        |a, b| a + b,
    );
    let expected_results: Vec<cauldrun_cluster::ChunkResult> = (0..12u64)
        .map(|id| {
            let seed = cauldrun_cluster::deterministic_chunk_seed(22, id);
            let val = (id as f64) * 3.25 + ((seed & 0xff) as f64) * 1e-3;
            cauldrun_cluster::ChunkResult {
                chunk_id: id,
                payload: val.to_le_bytes().to_vec(),
            }
        })
        .collect();
    let expected_sum = ClusterClient::reduce_deterministic(
        &expected_results,
        DeterministicFold::new(4),
        || 0.0_f64,
        |r| f64::from_le_bytes(r.payload.as_slice().try_into().unwrap()),
        |a, b| a + b,
    );
    assert_eq!(got_sum.to_bits(), expected_sum.to_bits());

    // Now pause worker 1 completely (PauseBarrier / laptop sleep) and verify immediate migration
    // onto worker 2 via `ChunkPaused` preemption!
    worker1_paused.store(true, Ordering::Release);
    let pause_job = ClusterJob::new(
        23,
        (0..6u64)
            .map(|id| ChunkSpec::new(id, id.to_le_bytes().to_vec()))
            .collect(),
    );
    let t_pause = Instant::now();
    let rep_pause = coord
        .submit_job_with_routing(
            &pause_job,
            &[],
            &routing,
            &ClusterCancelToken::none(),
            |_| {},
        )
        .expect("paused worker chunks migrate cleanly");
    assert_eq!(rep_pause.results.len(), 6);
    assert!(
        t_pause.elapsed() < Duration::from_millis(250),
        "paused chunk migration took {:?}",
        t_pause.elapsed()
    );

    w1.shutdown();
    w2.shutdown();
    coord.shutdown();
}

#[test]
fn dag_executor_256_node_local_wave_runs_on_bounded_scheduler_threads() {
    use std::collections::HashSet;
    use std::sync::Mutex;

    // Warm the global WorkScheduler once so steady-state wave execution spawns zero OS threads.
    let sched = cauldrun_scheduler::WorkScheduler::global();
    let max_expected_threads = sched.total_lanes();

    let cas = Arc::new(LocalCas::in_memory());
    let cache = Arc::new(TaskReceiptCache::new());
    let exec = DagExecutor::new(cas.clone(), cache);

    let tool = BlobDigest::compute(b"bounded-dag-tool-v1");
    let shared_in = cas.put_with_retention(
        b"shared-netlist-input".to_vec(),
        RetentionPolicy::DiskCache { max_ttl: None },
    );

    let nodes: Vec<DagNode> = (0..256u32)
        .map(|i| {
            DagNode::new(format!("corner_{i:03}"), tool)
                .with_inputs(vec![shared_in])
                .with_params(i.to_le_bytes().to_vec())
        })
        .collect();
    let dag = DagSpec::new(nodes);

    let seen_threads: Mutex<HashSet<thread::ThreadId>> = Mutex::new(HashSet::new());
    let executed = AtomicUsize::new(0);

    let rep1 = exec
        .execute_local(&dag, &ClusterCancelToken::none(), |node, inputs, store| {
            seen_threads.lock().unwrap().insert(thread::current().id());
            executed.fetch_add(1, Ordering::Relaxed);

            let mut out = Vec::with_capacity(64);
            out.extend_from_slice(node.id.as_bytes());
            out.extend_from_slice(&node.params);
            for d in inputs {
                let b = store.get(d)?.expect("shared input present");
                out.extend_from_slice(&b);
            }
            let digest = BlobDigest::compute(&out);
            store.put_verified(digest, out)?;
            Ok(DagNodeOutput {
                output_blobs: vec![digest],
                metadata: Vec::new(),
            })
        })
        .expect("256-node local DAG succeeds");

    assert_eq!(rep1.executed_nodes, 256);
    assert_eq!(rep1.cache_hits, 0);
    assert_eq!(executed.load(Ordering::Acquire), 256);

    let thread_count = seen_threads.lock().unwrap().len();
    assert!(
        thread_count <= max_expected_threads,
        "256-node local DAG wave used {thread_count} distinct threads, exceeding bounded WorkScheduler lanes ({max_expected_threads})"
    );

    // A second uncached 256-node wave must reuse the exact same persistent worker threads
    // (total distinct ThreadIds across 512 uncached nodes remains `<= max_expected_threads`).
    let nodes_wave2: Vec<DagNode> = (256..512u32)
        .map(|i| {
            DagNode::new(format!("corner_{i:03}"), tool)
                .with_inputs(vec![shared_in])
                .with_params(i.to_le_bytes().to_vec())
        })
        .collect();
    let dag2 = DagSpec::new(nodes_wave2);
    let rep_wave2 = exec
        .execute_local(&dag2, &ClusterCancelToken::none(), |node, inputs, store| {
            seen_threads.lock().unwrap().insert(thread::current().id());
            let mut out = Vec::with_capacity(64);
            out.extend_from_slice(node.id.as_bytes());
            out.extend_from_slice(&node.params);
            for d in inputs {
                let b = store.get(d)?.expect("shared input present");
                out.extend_from_slice(&b);
            }
            let digest = BlobDigest::compute(&out);
            store.put_verified(digest, out)?;
            Ok(DagNodeOutput {
                output_blobs: vec![digest],
                metadata: Vec::new(),
            })
        })
        .expect("second 256-node local DAG succeeds");
    assert_eq!(rep_wave2.executed_nodes, 256);
    assert!(
        seen_threads.lock().unwrap().len() <= max_expected_threads,
        "512 local DAG nodes across two waves must reuse persistent bounded threads (saw {}, max {max_expected_threads})",
        seen_threads.lock().unwrap().len()
    );

    // Warm re-run must hit 256/256 cache skips with zero re-execution.
    let rep2 = exec
        .execute_local(&dag, &ClusterCancelToken::none(), |_, _, _| {
            panic!("warm 256-node DAG should be 100% cached")
        })
        .expect("warm 256-node DAG");
    assert_eq!(rep2.executed_nodes, 0);
    assert_eq!(rep2.cache_hits, 256);
}

#[test]
fn pull_coordinator_pipelines_put_blob_uploads_across_frame_and_byte_windows() {
    let root = TrustRoot::derive(b"cr22-pipeline-blobs-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");

    let worker = PullWorker::connect(
        coord.local_addr(),
        root.issue_worker_cert(AttestedClaims::personal("pipe-worker"))
            .unwrap(),
        WorkerCapabilities::detect_local("pipe-worker"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |ctx, _payload| {
            let mut checksum = 0u64;
            for d in ctx.blob_digests() {
                let bytes = ctx.blob(d).ok_or("missing pipelined blob")?;
                checksum = checksum
                    .wrapping_add(bytes.len() as u64)
                    .wrapping_add(u64::from(bytes[0]));
            }
            Ok(checksum.to_le_bytes().to_vec())
        },
    )
    .expect("connect pull worker");
    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));

    // Attach 40 distinct blobs (~200 KiB each = ~8 MiB total) to exceed BOTH the 16-frame
    // pipeline cap AND the 4 MiB in-flight byte window in a single `ensure_blobs_synced_locked`.
    let mut job = ClusterJob::new(77, Vec::new());
    let mut digests = Vec::with_capacity(40);
    let mut expected_checksum = 0u64;

    for idx in 0..40u8 {
        let len = 200 * 1024 + (idx as usize) * 17;
        let mut data = vec![idx.wrapping_add(1); len];
        data[len - 1] = idx.wrapping_mul(3);
        let d = job.add_blob(data);
        digests.push(d);
        expected_checksum = expected_checksum
            .wrapping_add(len as u64)
            .wrapping_add(u64::from(idx.wrapping_add(1)));
    }
    job.chunks
        .push(ChunkSpec::with_blobs(0, digests, Vec::new()));

    let rep1 = coord
        .submit_job_with_policy(&job, &[], &ClusterCancelToken::none())
        .expect("pipelined PutBlob job succeeds");
    assert_eq!(rep1.blobs_uploaded, 40);
    assert_eq!(
        u64::from_le_bytes(rep1.results[0].payload.as_slice().try_into().unwrap()),
        expected_checksum
    );

    // Second submission reuses all 40 synced blobs with zero uploads.
    let rep2 = coord
        .submit_job_with_policy(&job, &[], &ClusterCancelToken::none())
        .expect("cached re-run succeeds");
    assert_eq!(rep2.blobs_uploaded, 0);
    assert_eq!(rep2.results[0].payload, rep1.results[0].payload);

    worker.shutdown();
    coord.shutdown();
}
