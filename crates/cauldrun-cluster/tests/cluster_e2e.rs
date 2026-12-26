//! End-to-end loopback and multi-worker tests for `cauldrun-cluster` (CR13 exit gate):
//! - Capability advertisement handshake
//! - SHA-256 content-addressed blob deduplication across 32 chunks and across client reconnects
//! - Remote `ClusterCancelToken` out-of-band preemption (`< 50 ms`)
//! - Automatic worker-drop retry onto surviving workers
//! - Bit-identical `DeterministicFold` reduction across 1 worker, 2 workers, and drop+retry runs

use cauldrun_cluster::{
    BlobDigest, BlobStore, ChunkSpec, ClusterCancelToken, ClusterClient, ClusterError, ClusterJob,
    ClusterWorker, JobLimits, WorkerCapabilities,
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

fn eval_corner_f64(chunk_id: u64, seed: u64, shared_blob: &[u8]) -> f64 {
    let idx = (chunk_id as usize) % shared_blob.len().max(1);
    let b = f64::from(shared_blob[idx]) * 1e-3;
    let sign = if chunk_id.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    1e6 * sign + ((seed & 0xffff) as f64) * 1e-6 + b
}

#[test]
fn sha256_blob_deduplication_transfers_shared_pdk_once_per_worker() {
    let worker_store = Arc::new(BlobStore::in_memory());
    let shared_pdk: Vec<u8> = (0..256 * 1024).map(|i| (i * 31 + 7) as u8).collect();
    let expected_digest = BlobDigest::compute(&shared_pdk);

    let worker = ClusterWorker::bind(
        loopback(),
        WorkerCapabilities::detect_local("workstation-a")
            .with_label("metal")
            .with_label("sme2"),
        Arc::clone(&worker_store),
        move |ctx, payload| {
            let digest = ctx.blob_digests()[0];
            let blob = ctx.blob(&digest).ok_or_else(|| "missing blob".to_owned())?;
            let corner_id = u64::from_le_bytes(payload.try_into().unwrap());
            let val = eval_corner_f64(corner_id, ctx.seed(), &blob);
            Ok(val.to_le_bytes().to_vec())
        },
    )
    .expect("bind worker");

    let client = ClusterClient::connect(&[worker.local_addr()]).expect("connect client");
    let caps = client.worker_capabilities();
    assert_eq!(caps.len(), 1);
    assert_eq!(caps[0].hostname, "workstation-a");
    assert_eq!(caps[0].labels, vec!["metal", "sme2"]);

    let mut job = ClusterJob::new(
        777,
        (0..32u64)
            .map(|id| ChunkSpec::with_blobs(id, vec![expected_digest], id.to_le_bytes().to_vec()))
            .collect(),
    )
    .with_priority(JobPriority::Batch);
    let digest = job.add_blob(shared_pdk.clone());
    assert_eq!(digest, expected_digest);

    let progress_count = AtomicUsize::new(0);
    let report = client
        .submit_job_with_progress(&job, &ClusterCancelToken::none(), |_| {
            progress_count.fetch_add(1, Ordering::Relaxed);
        })
        .expect("submit 32-chunk job");

    assert_eq!(report.results.len(), 32);
    assert_eq!(progress_count.load(Ordering::Relaxed), 32);
    assert_eq!(report.blobs_uploaded, 1);

    let stats_after_first = worker_store.stats();
    assert_eq!(stats_after_first.blobs_stored, 1);
    assert_eq!(stats_after_first.put_calls, 1);
    assert_eq!(stats_after_first.bytes_received as usize, shared_pdk.len());

    // A brand-new client connecting to the same worker skips transferring the blob completely.
    let client2 = ClusterClient::connect(&[worker.local_addr()]).expect("connect second client");
    let report2 = client2
        .submit_job(&job, &ClusterCancelToken::none())
        .expect("second job");

    assert_eq!(report2.blobs_uploaded, 0);
    assert_eq!(worker_store.stats().put_calls, 1);
    assert!(worker_store.stats().dedup_hits >= 1);

    worker.shutdown();
}

#[test]
fn remote_cancel_token_preempts_in_flight_worker_under_50ms() {
    let started = Arc::new(AtomicBool::new(false));
    let worker_observed_cancel = Arc::new(AtomicBool::new(false));

    let started_cb = Arc::clone(&started);
    let observed_cb = Arc::clone(&worker_observed_cancel);

    let worker = ClusterWorker::bind(
        loopback(),
        WorkerCapabilities::detect_local("cancel-worker"),
        Arc::new(BlobStore::in_memory()),
        move |ctx, _payload| {
            started_cb.store(true, Ordering::Release);

            let limit = Instant::now() + Duration::from_secs(5);
            while Instant::now() < limit {
                if ctx.is_cancelled() {
                    observed_cb.store(true, Ordering::Release);
                    return Err("preempted".into());
                }
                thread::sleep(Duration::from_millis(1));
            }

            Ok(vec![1])
        },
    )
    .expect("bind worker");

    let client = ClusterClient::connect(&[worker.local_addr()]).expect("connect");
    let cancel = ClusterCancelToken::new();
    let job = ClusterJob::new(1, vec![ChunkSpec::new(0, Vec::new())])
        .with_priority(JobPriority::Interactive);

    let cancel_trigger = cancel.clone();
    let started_wait = Arc::clone(&started);
    let cancel_time = Arc::new(std::sync::Mutex::new(None));
    let cancel_time_w = Arc::clone(&cancel_time);

    let trigger_thread = thread::spawn(move || {
        while !started_wait.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(1));
        }

        *cancel_time_w.lock().unwrap() = Some(Instant::now());
        cancel_trigger.cancel();
    });

    let err = client
        .submit_job(&job, &cancel)
        .expect_err("cancelled job must return Err");
    let finished_at = Instant::now();
    trigger_thread.join().unwrap();

    assert!(matches!(err, ClusterError::Cancelled));

    let t_cancel = cancel_time.lock().unwrap().expect("cancel fired");
    let latency = finished_at.saturating_duration_since(t_cancel);
    assert!(
        latency < Duration::from_millis(50),
        "remote cancellation took {latency:?}, expected < 50 ms"
    );

    // Give the worker handler a brief moment to record cancellation cleanly.
    let wait_until = Instant::now() + Duration::from_millis(50);
    while !worker_observed_cancel.load(Ordering::Acquire) && Instant::now() < wait_until {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(worker_observed_cancel.load(Ordering::Acquire));

    worker.shutdown();
}

#[test]
fn worker_drop_retries_cleanly_and_produces_bit_identical_deterministic_reduction() {
    let shared_blob: Vec<u8> = (0..16_384).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
    let digest = BlobDigest::compute(&shared_blob);
    let total_chunks = 64u64;

    let mut job = ClusterJob::new(
        2026,
        (0..total_chunks)
            .map(|id| ChunkSpec::with_blobs(id, vec![digest], id.to_le_bytes().to_vec()))
            .collect(),
    )
    .with_limits(JobLimits {
        max_memory_bytes: 64 * 1024 * 1024,
        chunk_timeout: Duration::from_secs(5),
        max_retries: 3,
    });
    job.add_blob(shared_blob);

    let make_worker = |name: &str| {
        ClusterWorker::bind(
            loopback(),
            WorkerCapabilities::detect_local(name),
            Arc::new(BlobStore::in_memory()),
            |ctx, payload| {
                let d = ctx.blob_digests()[0];
                let blob = ctx.blob(&d).ok_or_else(|| "missing blob".to_owned())?;
                let id = u64::from_le_bytes(payload.try_into().unwrap());
                let val = eval_corner_f64(id, ctx.seed(), &blob);
                Ok(val.to_le_bytes().to_vec())
            },
        )
        .expect("bind healthy worker")
    };

    // 1. Single-worker baseline.
    let w_single = make_worker("single");
    let c_single = ClusterClient::connect(&[w_single.local_addr()]).unwrap();
    let rep_single = c_single
        .submit_job(&job, &ClusterCancelToken::none())
        .unwrap();
    let fold = DeterministicFold::new(8);
    let reduce = |res: &[cauldrun_cluster::ChunkResult]| {
        ClusterClient::reduce_deterministic(
            res,
            fold,
            || 0.0_f64,
            |r| f64::from_le_bytes(r.payload.as_slice().try_into().unwrap()),
            |a, b| a + b,
        )
    };
    let baseline_bits = reduce(&rep_single.results).to_bits();
    w_single.shutdown();

    // 2. Two healthy workers.
    let w1 = make_worker("pair-1");
    let w2 = make_worker("pair-2");
    let c_pair = ClusterClient::connect(&[w1.local_addr(), w2.local_addr()]).unwrap();
    let rep_pair = c_pair
        .submit_job(&job, &ClusterCancelToken::none())
        .unwrap();
    assert_eq!(reduce(&rep_pair.results).to_bits(), baseline_bits);
    w1.shutdown();
    w2.shutdown();

    // 3. Simulated abrupt worker drop mid-job: a flaky TCP listener accepts handshake + 1 chunk
    // then immediately closes the socket, while a healthy surviving worker completes all chunks.
    let w_survivor = make_worker("survivor");
    let flaky_listener = std::net::TcpListener::bind(loopback()).unwrap();
    let flaky_addr = flaky_listener.local_addr().unwrap();

    let flaky_thread = thread::spawn(move || {
        use std::io::{Read, Write};
        if let Ok((mut stream, _)) = flaky_listener.accept() {
            // Read Hello frame.
            let mut len_buf = [0u8; 4];
            if stream.read_exact(&mut len_buf).is_ok() {
                let len = u32::from_le_bytes(len_buf) as usize;
                let mut tmp = vec![0u8; len];
                let _ = stream.read_exact(&mut tmp);

                // Minimal HelloAck frame for "flaky":
                // tag=2, hostname="flaky", os="linux", arch="x86_64", cpu_cores=2,
                // ram=0, vram=0, cost_tier=0, flags=0, labels=0.
                let mut body = Vec::new();
                body.push(2u8);
                body.extend_from_slice(&5u32.to_le_bytes());
                body.extend_from_slice(b"flaky");
                body.extend_from_slice(&5u32.to_le_bytes());
                body.extend_from_slice(b"linux");
                body.extend_from_slice(&6u32.to_le_bytes());
                body.extend_from_slice(b"x86_64");
                body.extend_from_slice(&2u32.to_le_bytes());
                body.extend_from_slice(&0u64.to_le_bytes());
                body.extend_from_slice(&0u64.to_le_bytes());
                body.push(0u8);
                body.push(0u8);
                body.extend_from_slice(&0u32.to_le_bytes());
                let frame_len = (body.len() as u32).to_le_bytes();
                let _ = stream.write_all(&frame_len);
                let _ = stream.write_all(&body);
                let _ = stream.flush();

                // Read first request (CheckBlobs or RunChunk) then abruptly drop socket!
                let _ = stream.read_exact(&mut len_buf);
            }
        }
    });

    let c_drop = ClusterClient::connect(&[flaky_addr, w_survivor.local_addr()]).unwrap();
    let rep_drop = c_drop
        .submit_job(&job, &ClusterCancelToken::none())
        .expect("surviving worker must recover dropped chunks");
    flaky_thread.join().unwrap();

    assert_eq!(rep_drop.results.len(), total_chunks as usize);
    assert!(
        rep_drop.retries >= 1,
        "expected at least one automatic retry"
    );
    assert_eq!(c_drop.live_worker_count(), 1);
    assert_eq!(reduce(&rep_drop.results).to_bits(), baseline_bits);

    w_survivor.shutdown();
}
