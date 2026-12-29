//! Verify zero warm-path heap allocations (`alloc_count == 0`) on
//! `SingleTransferPanelBuffer` cache hits (`get_or_fetch` + `try_acquire`) and `PanelLease` drop.

use cauldrun_cluster::{PanelKey, SingleTransferPanelBuffer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static FIRST_SIZE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) && ALLOCATIONS.fetch_add(1, SeqCst) == 0 {
            FIRST_SIZE.store(layout.size(), SeqCst);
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
fn single_transfer_panel_buffer_hit_path_performs_zero_heap_allocations() {
    let buffer = SingleTransferPanelBuffer::with_capacity(64);
    let key = PanelKey::new(7, 3);
    let total_uses = 1_001usize;

    // Cold transfer once before enabling allocation tracking.
    let initial = buffer
        .get_or_fetch(key, total_uses, || Ok::<_, ()>(vec![0x5Au8; 16 * 1024]))
        .expect("initial panel transfer");
    let expected_ptr = initial.as_ptr();
    drop(initial);

    ALLOCATIONS.store(0, SeqCst);
    FIRST_SIZE.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for i in 0..500usize {
        let lease = buffer
            .get_or_fetch(key, total_uses, || -> Result<Vec<u8>, ()> {
                panic!("warm hit must never invoke fetch")
            })
            .expect("warm get_or_fetch hit");
        assert_eq!(lease.as_ptr(), expected_ptr);
        black_box(lease[i & 1023]);
        drop(lease);

        let fast_lease = buffer.try_acquire(key).expect("warm try_acquire hit");
        assert_eq!(fast_lease.as_ptr(), expected_ptr);
        black_box(fast_lease[(i + 1) & 1023]);
        drop(fast_lease);
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected heap allocation on SingleTransferPanelBuffer hit path (first_size={})",
        FIRST_SIZE.load(SeqCst)
    );

    // 1 initial + 1000 warm hits == 1001 total_uses -> slot must now be immediately evicted!
    assert_eq!(buffer.resident_panels(), 0);
    assert_eq!(buffer.resident_bytes(), 0);
    let stats = buffer.stats();
    assert_eq!(stats.transfers, 1);
    assert_eq!(stats.hits, 1_000);
    assert_eq!(stats.evictions, 1);
}
