use super::*;
use cauldrun_core::shm::ShmError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SHM_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_shm_name(prefix: &str) -> String {
    let seq = SHM_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() % 100_000;
    format!("{prefix}_{pid}_{seq}")
}

#[test]
fn shm_ring_roundtrips_framed_messages_with_wrap_around_and_backpressure() {
    let name = unique_shm_name("cr_ring");
    let producer = ShmRing::create(&name, 4096).expect("create ShmRing");
    let consumer = ShmRing::open(&name, 4096).expect("open ShmRing");

    let mut recv_buf = Vec::new();
    assert_eq!(consumer.try_recv(&mut recv_buf).unwrap(), None);

    // Send and receive 64 variable-length frames forcing multiple wrap-arounds across 4 KiB.
    for i in 0..64u32 {
        let payload: Vec<u8> = (0..(120 + (i as usize % 37)))
            .map(|b| ((b as u32 + i * 7) & 0xff) as u8)
            .collect();
        let seq = producer.try_send(i, &payload).expect("send frame");
        assert_eq!(seq, u64::from(i));

        let got = consumer.try_recv(&mut recv_buf).expect("recv frame");
        assert_eq!(got, Some((i, u64::from(i))));
        assert_eq!(recv_buf, payload);
    }

    // Verify backpressure (`ShmError::Full`) and oversize rejection (`ShmError::MessageTooLarge`).
    assert!(matches!(
        producer.try_send(0, &[0u8; 4096]),
        Err(ShmError::MessageTooLarge { .. })
    ));

    let chunk = vec![0x42u8; 1000];
    let mut sent = 0usize;
    while producer.try_send(1, &chunk).is_ok() {
        sent += 1;
    }
    assert!(sent >= 3);
    assert!(matches!(producer.try_send(1, &chunk), Err(ShmError::Full)));

    while consumer.try_recv(&mut recv_buf).unwrap().is_some() {}
    assert_eq!(consumer.unread_bytes(), 0);
}

#[test]
fn shm_bulk_arena_publishes_and_reads_zero_copy_payload() {
    let name = unique_shm_name("cr_bulk");
    let mut writer = ShmBulkArena::create(&name, 1024 * 1024).expect("create bulk arena");
    let reader = ShmBulkArena::open(&name, 1024 * 1024).expect("open bulk arena");

    let buf = writer.payload_mut();
    for (i, slot) in buf[..65_536].iter_mut().enumerate() {
        *slot = ((i * 29 + 3) & 0xff) as u8;
    }

    let seq = writer.publish(65_536).expect("publish");
    assert_eq!(reader.published(), (seq, 65_536));

    let view = reader.payload_slice(65_536).expect("zero-copy view");
    assert_eq!(view[0], 3);
    assert_eq!(view[65_535], ((65_535 * 29 + 3) & 0xff) as u8);

    reader.acknowledge(seq);
    assert_eq!(writer.acknowledged_seq(), seq);
}

#[test]
fn shm_arbiter_shares_lease_sme2_gpu_epoch_and_ram_lock_free() {
    let name = unique_shm_name("cr_arb");
    let host = ShmArbiter::create_ephemeral(&name).expect("create ephemeral ShmArbiter");
    let peer = ShmArbiter::open_existing(&name).expect("attach peer ShmArbiter");

    assert!(host.is_enabled());
    assert!(peer.is_enabled());
    assert!(!peer.is_interactive_active());
    assert_eq!(peer.interactive_lease_remaining_ms(), 0);

    host.extend_interactive_lease(Duration::from_millis(250));
    assert!(peer.is_interactive_active());
    assert!(peer.interactive_lease_remaining_ms() >= 1);

    assert_eq!(host.add_sme2_permits(2), 2);
    assert_eq!(peer.active_sme2_permits(), 2);
    assert_eq!(host.sub_sme2_permits(1), 1);
    assert_eq!(peer.active_sme2_permits(), 1);

    assert_eq!(host.bump_gpu_yield_epoch(), 1);
    assert_eq!(peer.gpu_yield_epoch(), 1);

    assert_eq!(
        host.add_committed_ram_bytes(64 * 1024 * 1024),
        64 * 1024 * 1024
    );
    assert_eq!(peer.committed_ram_bytes(), 64 * 1024 * 1024);
    assert_eq!(
        host.sub_committed_ram_bytes(32 * 1024 * 1024),
        32 * 1024 * 1024
    );
    assert_eq!(peer.committed_ram_bytes(), 32 * 1024 * 1024);

    host.clear_interactive_lease();
    assert!(!peer.is_interactive_active());

    let disabled = ShmArbiter::disabled();
    assert!(!disabled.is_enabled());
    disabled.extend_interactive_lease(Duration::from_secs(1));
    assert!(!disabled.is_interactive_active());
    assert_eq!(disabled.bump_gpu_yield_epoch(), 0);
}

#[cfg(not(miri))]
#[test]
fn shm_bulk_arena_huge_pages_and_large_ring_nontemporal_wrap_around() {
    // 1. 4 MiB (>= 2 MiB) ShmBulkArena exercises Linux `MADV_HUGEPAGE` / Windows large-page fallback.
    let bulk_name = unique_shm_name("cr_hp");
    let bulk_cap = 4 * 1024 * 1024;
    let mut writer = ShmBulkArena::create(&bulk_name, bulk_cap).expect("create 4 MiB bulk");
    let reader = ShmBulkArena::open(&bulk_name, bulk_cap).expect("open 4 MiB bulk");
    #[cfg(target_os = "linux")]
    assert!(
        writer.uses_huge_pages(),
        "Linux MADV_HUGEPAGE should succeed on >= 2 MiB ShmBulkArena"
    );
    {
        let dst = writer.payload_mut();
        dst[0] = 0x11;
        dst[2 * 1024 * 1024 - 1] = 0x22;
        dst[2 * 1024 * 1024] = 0x33;
        dst[bulk_cap - 1] = 0x44;
    }
    let seq = writer.publish(bulk_cap).expect("publish 4 MiB");
    assert_eq!(reader.published(), (seq, bulk_cap));
    let view = reader.payload_slice(bulk_cap).expect("view 4 MiB");
    assert_eq!(view[0], 0x11);
    assert_eq!(view[2 * 1024 * 1024 - 1], 0x22);
    assert_eq!(view[2 * 1024 * 1024], 0x33);
    assert_eq!(view[bulk_cap - 1], 0x44);

    // 2. 64 MiB (>= L3/2 = 48 MiB on 9800X3D) ShmRing exercises AVX-512 non-temporal streaming
    //    stores (`vmovntdq` + `_mm_sfence()`) with unaligned sizes & wrap-around!
    let ring_name = unique_shm_name("cr_nt");
    let ring_cap = 64 * 1024 * 1024;
    let tx = ShmRing::create(&ring_name, ring_cap).expect("create 64 MiB ShmRing");
    let rx = ShmRing::open(&ring_name, ring_cap).expect("open 64 MiB ShmRing");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f")
        && ring_cap >= tx.nontemporal_threshold_bytes()
    {
        assert!(
            tx.uses_nontemporal_stores(),
            "64 MiB ShmRing on AVX-512F host should enable non-temporal streaming stores"
        );
    }

    // Send > 64 MiB across unaligned frame lengths (forcing wrap-around + prefix/tail handling).
    let frame_len = 2 * 1024 * 1024 + 137; // awkward unaligned size > 2 MiB
    let mut payload = vec![0u8; frame_len];
    let mut recv = Vec::with_capacity(frame_len);
    for iter in 0..34u32 {
        // Fill deterministic markers across prefix, aligned body, and unaligned tail.
        let seed = (iter as u8).wrapping_mul(13).wrapping_add(5);
        payload[..128].fill(seed);
        payload[frame_len / 2] = seed ^ 0x5A;
        payload[frame_len - 128..].fill(seed ^ 0xA5);

        let got_seq = tx.try_send(iter, &payload).expect("nt send");
        let rec = rx.try_recv(&mut recv).expect("nt recv");
        assert_eq!(rec, Some((iter, got_seq)));
        assert_eq!(recv.len(), frame_len);
        assert_eq!(&recv[..128], &payload[..128]);
        assert_eq!(recv[frame_len / 2], seed ^ 0x5A);
        assert_eq!(&recv[frame_len - 128..], &payload[frame_len - 128..]);
    }
}
