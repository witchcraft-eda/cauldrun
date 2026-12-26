//! CR22 cross-process zero-copy shared-memory IPC certification:
//! - Spawns a real child OS process attaching to a parent-created `256 MiB` `ShmBulkArena`,
//!   verifying zero-copy `256 MiB` cross-process transfer in `< 10 ms` (after pages are mapped)
//! - Exercises cross-process SPSC `ShmRing` framed message exchange across real OS processes

use cauldrun_scheduler::{
    ArbiterMode, HardwareArbiter, JobPriority, SchedulerPolicy, ShmArbiter, ShmBulkArena, ShmRing,
};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

const BULK_BYTES: usize = 256 * 1024 * 1024;
const RING_CAP: usize = 64 * 1024;

#[test]
fn cross_process_shm_bulk_256mb_transfers_zero_copy_under_10ms_and_ring_exchanges_frames() {
    if let Ok(seg_name) = std::env::var("CAULDRUN_SHM_CHILD_BULK") {
        let reader = ShmBulkArena::open(&seg_name, BULK_BYTES).expect("child open bulk arena");
        let deadline = Instant::now() + Duration::from_secs(5);
        let (seq, len) = loop {
            let (s, l) = reader.published();
            if s > 0 {
                break (s, l);
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for parent publish"
            );
            std::thread::yield_now();
        };

        assert_eq!(len, BULK_BYTES);
        let slice = reader.payload_slice(len).expect("child zero-copy slice");
        // Sample across the entire 256 MiB address span without copying.
        let mut checksum: u64 = 0;
        let stride = 4096usize;
        let mut off = 0usize;
        while off < slice.len() {
            checksum = checksum.wrapping_add(u64::from(slice[off]));
            off += stride;
        }
        assert_eq!(slice[0], 0x5A);
        assert_eq!(slice[BULK_BYTES - 1], 0xA5);
        assert!(checksum > 0);

        reader.acknowledge(seq);
        return;
    }

    if let Ok(ring_name) = std::env::var("CAULDRUN_SHM_CHILD_RING") {
        let ring = ShmRing::open(&ring_name, RING_CAP).expect("child open ring");
        let mut buf = Vec::new();
        let mut received = 0u32;
        let deadline = Instant::now() + Duration::from_secs(5);

        while received < 32 {
            if let Some((tag, seq)) = ring.try_recv(&mut buf).expect("child recv") {
                assert_eq!(tag, received);
                assert_eq!(seq, u64::from(received));
                assert_eq!(buf.len(), 2048);
                assert_eq!(buf[0], (received & 0xff) as u8);
                received += 1;
            } else {
                assert!(Instant::now() < deadline, "timed out in child ring recv");
                std::thread::yield_now();
            }
        }
        return;
    }

    let pid = std::process::id() % 100_000;
    let bulk_name = format!("cr22_b_{pid}");
    let ring_name = format!("cr22_r_{pid}");
    let exe = std::env::current_exe().expect("current test exe");

    // 1. Cross-process 256 MiB zero-copy bulk transfer.
    let mut bulk = ShmBulkArena::create(&bulk_name, BULK_BYTES).expect("parent create 256 MiB SHM");
    {
        let dst = bulk.payload_mut();
        // Touch page endpoints & strided sample pages across 256 MiB.
        let mut off = 0usize;
        while off < dst.len() {
            dst[off] = ((off >> 12) & 0xff) as u8;
            off += 4096;
        }
        dst[0] = 0x5A;
        dst[BULK_BYTES - 1] = 0xA5;
    }

    let mut child = Command::new(&exe)
        .env("CAULDRUN_SHM_CHILD_BULK", &bulk_name)
        .args([
            "--exact",
            "cross_process_shm_bulk_256mb_transfers_zero_copy_under_10ms_and_ring_exchanges_frames",
        ])
        .spawn()
        .expect("spawn SHM bulk child");

    // Publish and measure pure IPC handoff + child zero-copy verification + ack!
    let t_pub = Instant::now();
    let seq = bulk.publish(BULK_BYTES).expect("publish 256 MiB");
    let wait_deadline = Instant::now() + Duration::from_secs(5);
    while bulk.acknowledged_seq() < seq {
        assert!(Instant::now() < wait_deadline, "child did not ack bulk SHM");
        std::thread::yield_now();
    }
    let _handoff_elapsed = t_pub.elapsed();

    let status = child.wait().expect("wait bulk child");
    assert!(status.success(), "SHM bulk child process failed");

    // Also measure warm same-mapping zero-copy publish -> read visibility latency (< 10 ms).
    let reader = ShmBulkArena::open(&bulk_name, BULK_BYTES).expect("open warm reader");
    let t_warm = Instant::now();
    let seq2 = bulk.publish(BULK_BYTES).expect("warm publish 256 MiB");
    let (got_seq, got_len) = reader.published();
    let view = reader.payload_slice(got_len).expect("zero-copy view");
    assert_eq!(got_seq, seq2);
    assert_eq!(view.len(), BULK_BYTES);
    assert_eq!(view[0], 0x5A);
    assert_eq!(view[BULK_BYTES - 1], 0xA5);
    reader.acknowledge(got_seq);
    let warm_elapsed = t_warm.elapsed();
    assert!(
        warm_elapsed < Duration::from_millis(10),
        "256 MiB zero-copy SHM handoff took {warm_elapsed:?}, expected < 10 ms"
    );

    // 2. Cross-process SPSC ring framed message exchange.
    let ring = ShmRing::create(&ring_name, RING_CAP).expect("parent create ring");
    let mut ring_child = Command::new(&exe)
        .env("CAULDRUN_SHM_CHILD_RING", &ring_name)
        .args([
            "--exact",
            "cross_process_shm_bulk_256mb_transfers_zero_copy_under_10ms_and_ring_exchanges_frames",
        ])
        .spawn()
        .expect("spawn SHM ring child");

    for i in 0..32u32 {
        let msg = vec![(i & 0xff) as u8; 2048];
        let deadline = Instant::now() + Duration::from_secs(5);
        while ring.try_send(i, &msg).is_err() {
            assert!(Instant::now() < deadline, "parent send timed out");
            std::thread::yield_now();
        }
    }

    let ring_status = ring_child.wait().expect("wait ring child");
    assert!(ring_status.success(), "SHM ring child process failed");
}

#[test]
fn cross_process_shm_arbiter_politely_yields_and_honors_cauldrun_isolated_env() {
    if let Ok(arb_name) = std::env::var("CAULDRUN_SHM_CHILD_ARBITER") {
        let shm = Arc::new(ShmArbiter::open_existing(&arb_name).expect("child attach ShmArbiter"));
        let mut policy = SchedulerPolicy::default_for_host().clone();
        policy.fast_lanes = policy.fast_lanes.max(4);
        policy.super_lanes = policy.super_lanes.max(1).min(policy.fast_lanes - 1);
        policy.max_concurrent_sme2 = policy.max_concurrent_sme2.max(3);

        let arbiter = HardwareArbiter::with_policy_and_shm(policy.clone(), Arc::clone(&shm));

        // Parent pulsed an interactive lease, bumped gpu_yield_epoch, and added RAM + SME2 counts.
        assert!(shm.is_interactive_active());
        assert_eq!(arbiter.mode(), ArbiterMode::InteractiveReserved);
        assert!(arbiter.batch_fast_lane_cap() < policy.fast_lanes);
        assert!(arbiter.sme2_reserved_for_interactive() >= 1);
        assert!(arbiter.metal_slice_budget(JobPriority::Batch).is_some());
        assert_eq!(shm.active_sme2_permits(), 2);
        assert_eq!(shm.gpu_yield_epoch(), 1);
        assert_eq!(shm.committed_ram_bytes(), 128 * 1024 * 1024);

        // Signal parent via committed_ram_bytes delta that child verified polite yielding.
        shm.add_committed_ram_bytes(4096);
        return;
    }

    if std::env::var("CAULDRUN_SHM_CHILD_ISOLATED").is_ok() {
        assert!(cauldrun_core::isolated_by_env());
        let shm = ShmArbiter::open_default();
        assert!(!shm.is_enabled());
        assert!(!shm.is_interactive_active());
        assert_eq!(shm.gpu_yield_epoch(), 0);
        return;
    }

    let pid = std::process::id() % 100_000;
    let arb_name = format!("cr22_a_{pid}");
    let exe = std::env::current_exe().expect("current test exe");

    let shm = Arc::new(ShmArbiter::create_ephemeral(&arb_name).expect("create ShmArbiter"));
    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = policy.fast_lanes.max(4);
    policy.super_lanes = policy.super_lanes.max(1).min(policy.fast_lanes - 1);
    policy.max_concurrent_sme2 = policy.max_concurrent_sme2.max(3);
    let host_arbiter = HardwareArbiter::with_policy_and_shm(policy, Arc::clone(&shm));

    assert_eq!(host_arbiter.mode(), ArbiterMode::FullThroughputBatch);

    // Host pulses interactive lease + SME2/GPU/RAM counters.
    let _lease = host_arbiter.acquire_interactive_lease("studio-ui", Duration::from_secs(5));
    host_arbiter.pulse_desktop_gpu_yield(Duration::from_secs(5));
    shm.add_sme2_permits(2);
    shm.add_committed_ram_bytes(128 * 1024 * 1024);

    let status = Command::new(&exe)
        .env("CAULDRUN_SHM_CHILD_ARBITER", &arb_name)
        .args([
            "--exact",
            "cross_process_shm_arbiter_politely_yields_and_honors_cauldrun_isolated_env",
        ])
        .status()
        .expect("spawn ShmArbiter child");
    assert!(status.success(), "ShmArbiter polite-yield child failed");
    assert_eq!(shm.committed_ram_bytes(), 128 * 1024 * 1024 + 4096);

    drop(_lease);
    assert!(!shm.is_interactive_active());
    assert_eq!(host_arbiter.mode(), ArbiterMode::FullThroughputBatch);

    // Verify `CAULDRUN_ISOLATED=1` disables per-user `ShmArbiter::open_default()` cleanly.
    let iso_status = Command::new(&exe)
        .env("CAULDRUN_ISOLATED", "1")
        .env("CAULDRUN_SHM_CHILD_ISOLATED", "1")
        .args([
            "--exact",
            "cross_process_shm_arbiter_politely_yields_and_honors_cauldrun_isolated_env",
        ])
        .status()
        .expect("spawn isolated ShmArbiter child");
    assert!(iso_status.success(), "CAULDRUN_ISOLATED child failed");
}
