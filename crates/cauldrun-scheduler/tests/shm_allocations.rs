//! Verify zero heap allocations inside steady-state `ShmRing`, `ShmBulkArena`, and
//! `ShmArbiter` hot loops (including ring wrap-arounds and interactive lease updates).

use cauldrun_scheduler::{ShmArbiter, ShmBulkArena, ShmRing};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::time::Duration;

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static FIRST_SIZE: AtomicUsize = AtomicUsize::new(0);
static FIRST_ALIGN: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) && ALLOCATIONS.fetch_add(1, SeqCst) == 0 {
            FIRST_SIZE.store(layout.size(), SeqCst);
            FIRST_ALIGN.store(layout.align(), SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn shm_ring_bulk_arena_and_shm_arbiter_steady_state_hot_loops_are_zero_allocation() {
    let pid = std::process::id() % 100_000;
    let ring_name = format!("za_ring_{pid}");
    let bulk_name = format!("za_bulk_{pid}");
    let arb_name = format!("za_arb_{pid}");

    let tx_ring = ShmRing::create(&ring_name, 8192).expect("create ShmRing");
    let rx_ring = ShmRing::open(&ring_name, 8192).expect("open ShmRing");
    let payload = [0x5Au8; 317]; // awkward unaligned length to force alignment & wrap-arounds
    let mut recv_buf = Vec::with_capacity(1024);

    let mut tx_bulk = ShmBulkArena::create(&bulk_name, 65_536).expect("create ShmBulkArena");
    let rx_bulk = ShmBulkArena::open(&bulk_name, 65_536).expect("open ShmBulkArena");

    let host_arb = ShmArbiter::create_ephemeral(&arb_name).expect("create ShmArbiter");
    let peer_arb = ShmArbiter::open_existing(&arb_name).expect("open ShmArbiter");

    // Warm up each primitive once before enabling allocation tracking.
    let _ = cauldrun_scheduler::HardwareTopology::detect().l3_cache_bytes();
    let _ = tx_ring.try_send(0, &payload).expect("warm send");
    let _ = rx_ring.try_recv(&mut recv_buf).expect("warm recv");
    let warm_seq = tx_bulk.publish(4096).expect("warm bulk publish");
    let _ = rx_bulk.published();
    rx_bulk.acknowledge(warm_seq);
    host_arb.extend_interactive_lease(Duration::from_millis(50));
    let _ = peer_arb.is_interactive_active();
    host_arb.clear_interactive_lease();

    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    // 1. ShmRing hot loop across multiple 8 KiB ring wrap-arounds with varying lengths.
    for i in 0..256u32 {
        let len = 64 + ((i as usize * 37) % 253);
        let seq = tx_ring.try_send(i, &payload[..len]).expect("ring send");
        let got = rx_ring.try_recv(&mut recv_buf).expect("ring recv");
        assert_eq!(got, Some((i, seq)));
        assert_eq!(recv_buf.len(), len);
        assert_eq!(recv_buf[0], 0x5A);
    }

    // Verify `l3_cache_bytes()` and `uses_huge_pages()` / `uses_nontemporal_stores()` are zero-alloc.
    let _ = std::hint::black_box((
        cauldrun_scheduler::HardwareTopology::detect().l3_cache_bytes(),
        tx_ring.uses_nontemporal_stores(),
        tx_bulk.uses_huge_pages(),
    ));

    // 2. ShmBulkArena zero-copy publish -> poll -> slice -> acknowledge hot loop.
    for i in 0..128usize {
        let write_len = 4096 + (i % 16) * 256;
        let dst = tx_bulk.payload_mut();
        dst[0] = (i & 0xff) as u8;
        dst[write_len - 1] = ((i.wrapping_mul(7)) & 0xff) as u8;

        let seq = tx_bulk.publish(write_len).expect("bulk publish");
        let (got_seq, got_len) = rx_bulk.published();
        assert_eq!(got_seq, seq);
        assert_eq!(got_len, write_len);
        let view = rx_bulk.payload_slice(got_len).expect("bulk view");
        assert_eq!(view[0], (i & 0xff) as u8);
        assert_eq!(view[write_len - 1], ((i.wrapping_mul(7)) & 0xff) as u8);
        rx_bulk.acknowledge(got_seq);
        assert_eq!(tx_bulk.acknowledged_seq(), seq);
    }

    // 3. 4 KB ShmArbiter hot loop covering all four cacheline-isolated fields.
    for _ in 0..256 {
        assert!(!peer_arb.is_interactive_active());
        host_arb.extend_interactive_lease(Duration::from_millis(25));
        assert!(peer_arb.is_interactive_active());
        let _ = peer_arb.interactive_lease_until_ns();
        let _ = peer_arb.interactive_lease_remaining_ms();

        let p = host_arb.add_sme2_permits(1);
        assert_eq!(p, 1);
        assert_eq!(peer_arb.active_sme2_permits(), 1);
        assert_eq!(host_arb.sub_sme2_permits(1), 0);

        let ep = host_arb.bump_gpu_yield_epoch();
        assert_eq!(peer_arb.gpu_yield_epoch(), ep);

        assert_eq!(host_arb.add_committed_ram_bytes(4096), 4096);
        assert_eq!(peer_arb.committed_ram_bytes(), 4096);
        assert_eq!(host_arb.sub_committed_ram_bytes(4096), 0);

        let _ = peer_arb.snapshot();
        host_arb.clear_interactive_lease();
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected SHM/ShmArbiter hot-loop alloc: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );
}
