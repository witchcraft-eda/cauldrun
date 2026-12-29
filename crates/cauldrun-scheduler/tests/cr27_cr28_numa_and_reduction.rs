//! Verification suite for CR27 (NUMA-local scratch fission, huge-page worker arenas,
//! page-aware first-touch, and `NumaBuffer`) and CR28 (zero-allocation SIMD-leaf deterministic
//! tree reductions with parallel canonical pairwise combine).

use cauldrun_core::{
    DeterministicFold, Executor, LANE_ALIGN, MemBuffer, MemStack, ScratchMode, StackReq,
};
use cauldrun_scheduler::{
    CancelToken, DispatchOptions, HUGE_PAGE_THRESHOLD_BYTES, NumaBuffer, WorkScheduler,
    first_touch_chunk_bytes, os_page_size,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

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

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn cr27_and_cr28_zero_alloc_numa_fission_and_deterministic_ranges() {
    verify_reduce_deterministic_ranges_zero_alloc_and_bit_identical();
    verify_worker_local_fission_zero_alloc_and_numa_buffer();
}

fn verify_reduce_deterministic_ranges_zero_alloc_and_bit_identical() {
    let sched = WorkScheduler::isolated(8);
    let data: Vec<f64> = (0..16_387)
        .map(|i| {
            let x = (i as f64) * 0.137_913_27 - 1024.25;
            let sign = if i % 3 == 0 { 1.0 } else { -1.0 };
            sign * (1.0e9 + x * x * 1.0e-3) + ((i as f64) * 0.713 + 1.0).recip()
        })
        .collect();

    let leaf_size = 64usize;
    let fold_cfg = DeterministicFold::new(leaf_size);

    let mut seq_buf = MemBuffer::new(StackReq::new_aligned::<u8>(LANE_ALIGN, LANE_ALIGN));
    let canonical = fold_cfg.reduce_ranges(
        Executor::Seq,
        MemStack::new(&mut seq_buf),
        data.len(),
        || 0.0_f64,
        |range, _| data[range].iter().copied().fold(0.0_f64, |acc, v| acc + v),
        |a, b| a + b,
    );

    let canonical_index = fold_cfg.reduce_index(
        Executor::Seq,
        MemStack::new(&mut seq_buf),
        data.len(),
        || 0.0_f64,
        |acc, i, _| acc + data[i],
        |a, b| a + b,
    );
    assert_eq!(canonical.to_bits(), canonical_index.to_bits());

    let partials_req = fold_cfg
        .partials_stack_req::<f64>(data.len())
        .and(StackReq::new_aligned::<AtomicBool>(
            fold_cfg.leaf_count(data.len()),
            std::mem::align_of::<AtomicBool>(),
        ));
    let mut caller_buf = MemBuffer::new(partials_req);

    // Pre-warm worker threads and driver arena TLS once before counting allocations.
    sched.prewarm_driver_arena(partials_req);
    let _ = sched
        .interactive()
        .max_lanes(8)
        .reduce_deterministic_ranges(
            data.len(),
            leaf_size,
            || 0.0_f64,
            |range, _| data[range].iter().copied().fold(0.0_f64, |acc, v| acc + v),
            |a, b| a + b,
        )
        .expect("warmup range reduction");

    let _ = sched
        .reduce_deterministic_ranges_with_stack(
            MemStack::new(&mut caller_buf),
            data.len(),
            leaf_size,
            DispatchOptions::interactive().with_max_lanes(8),
            || 0.0_f64,
            |range, _| data[range].iter().copied().fold(0.0_f64, |acc, v| acc + v),
            |a, b| a + b,
        )
        .expect("warmup stack range reduction");

    // Track heap allocations across 1, 2, 4, and 8 threads (both driver-arena and caller-stack).
    ALLOCATIONS.store(0, SeqCst);
    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for max_lanes in [1usize, 2, 4, 8] {
        for _ in 0..4 {
            let got = sched
                .interactive()
                .max_lanes(max_lanes)
                .reduce_deterministic_ranges(
                    data.len(),
                    leaf_size,
                    || 0.0_f64,
                    |range, _| {
                        if range.start % 192 == 0 {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                        }

                        data[range].iter().copied().fold(0.0_f64, |acc, v| acc + v)
                    },
                    |a, b| a + b,
                )
                .expect("reduce_deterministic_ranges");

            assert_eq!(
                got.to_bits(),
                canonical.to_bits(),
                "bit mismatch at max_lanes={max_lanes}: got={got:.17e} canonical={canonical:.17e}"
            );

            let got_stack = sched
                .reduce_deterministic_ranges_with_stack(
                    MemStack::new(&mut caller_buf),
                    data.len(),
                    leaf_size,
                    DispatchOptions::interactive().with_max_lanes(max_lanes),
                    || 0.0_f64,
                    |range, _| data[range].iter().copied().fold(0.0_f64, |acc, v| acc + v),
                    |a, b| a + b,
                )
                .expect("reduce_deterministic_ranges_with_stack");

            assert_eq!(
                got_stack.to_bits(),
                canonical.to_bits(),
                "stack bit mismatch at max_lanes={max_lanes}"
            );
        }
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected heap allocation in reduce_deterministic_ranges: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );

    // Verify cancellation and panic-drop cleanup with non-Copy `Drop` accumulators.
    let cancel = CancelToken::new();
    cancel.cancel();
    let cancelled = sched.reduce_deterministic_ranges(
        data.len(),
        leaf_size,
        DispatchOptions::interactive().with_cancel(cancel),
        || 0.0_f64,
        |range, _| data[range].iter().sum(),
        |a, b| a + b,
    );
    assert!(cancelled.is_err());

    let live_acc = Arc::new(AtomicUsize::new(0));
    struct DropAcc {
        val: usize,
        live: Arc<AtomicUsize>,
    }

    impl Drop for DropAcc {
        fn drop(&mut self) {
            self.live.fetch_sub(1, SeqCst);
        }
    }

    let live_ref = &live_acc;
    let panic_res = catch_unwind(AssertUnwindSafe(|| {
        let _ = sched
            .interactive()
            .max_lanes(4)
            .reduce_deterministic_ranges(
                1024,
                32,
                || {
                    live_ref.fetch_add(1, SeqCst);
                    DropAcc {
                        val: 0,
                        live: Arc::clone(live_ref),
                    }
                },
                |range, _| {
                    live_ref.fetch_add(1, SeqCst);
                    DropAcc {
                        val: range.sum(),
                        live: Arc::clone(live_ref),
                    }
                },
                |a, b| {
                    if a.val > 10_000 {
                        panic!("deliberate combine panic");
                    }

                    live_ref.fetch_add(1, SeqCst);
                    DropAcc {
                        val: a.val + b.val,
                        live: Arc::clone(live_ref),
                    }
                },
            );
    }));

    assert!(panic_res.is_err());
    assert_eq!(
        live_acc.load(SeqCst),
        0,
        "all initialized leaf partials must be dropped cleanly on combine panic"
    );
}

fn verify_worker_local_fission_zero_alloc_and_numa_buffer() {
    let sched = WorkScheduler::isolated(4);
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<f64>(128, LANE_ALIGN);

    // Caller fallback buffer holds only 1 lane (not `4 * per_lane`).
    let mut fallback =
        MemBuffer::new(exec.fission_scratch_req_with_mode(per_lane, ScratchMode::WorkerLocal));
    let fb_lo = fallback.as_ptr().addr();
    let fb_hi = fb_lo + fallback.len();

    // Warm up workers and driver arena once before verifying zero steady-state allocations.
    sched.prewarm_driver_arena(per_lane);
    exec.fission_for_each_local(16, per_lane, MemStack::new(&mut fallback), |_, _, stack| {
        let _ = stack.make_aligned_uninit::<f64>(128, LANE_ALIGN);
    });
    sched.fission_for_each_local(16, per_lane, |_, _, stack| {
        let _ = stack.make_aligned_uninit::<f64>(128, LANE_ALIGN);
    });
    let _ = exec.join_local(
        per_lane,
        MemStack::new(&mut fallback),
        |_, s| {
            let _ = s.make_aligned_uninit::<f64>(128, LANE_ALIGN);
            1usize
        },
        |_, s| {
            let _ = s.make_aligned_uninit::<f64>(128, LANE_ALIGN);
            2usize
        },
    );

    let outside_caller_buf = AtomicUsize::new(0);
    let sum = AtomicUsize::new(0);

    ALLOCATIONS.store(0, SeqCst);
    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..8 {
        exec.fission_for_each_local(16, per_lane, MemStack::new(&mut fallback), |i, _, s| {
            let addr = s.as_ptr().addr();
            assert_eq!(addr % LANE_ALIGN, 0);
            assert!(s.can_hold(per_lane));

            if addr < fb_lo || addr >= fb_hi {
                outside_caller_buf.fetch_add(1, SeqCst);
            }

            let (vals, _) = s.make_aligned_uninit::<f64>(128, LANE_ALIGN);
            vals[0].write(i as f64);
            sum.fetch_add(i + 1, SeqCst);
        });

        sched.fission_for_each_local(16, per_lane, |i, _, s| {
            assert_eq!(s.as_ptr().addr() % LANE_ALIGN, 0);
            assert!(s.can_hold(per_lane));
            let (vals, _) = s.make_aligned_uninit::<f64>(128, LANE_ALIGN);
            vals[0].write(i as f64);
            sum.fetch_add(i + 1, SeqCst);
        });

        let (a, b) = exec.join_local(
            per_lane,
            MemStack::new(&mut fallback),
            |_, s| {
                assert!(s.can_hold(per_lane));
                19usize
            },
            |_, s| {
                assert!(s.can_hold(per_lane));
                23usize
            },
        );
        sum.fetch_add(a + b, SeqCst);
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected heap alloc in worker-local fission: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );
    assert!(
        outside_caller_buf.load(SeqCst) > 0,
        "worker-local fission must execute on worker-local arenas instead of caller fallback"
    );
    assert_eq!(sum.load(SeqCst), 8 * (2 * (1..=16).sum::<usize>() + 42));

    // Exercise page-aware `NumaBuffer` including >= 2 MiB huge-page hint threshold.
    let page = os_page_size();
    assert!(page >= 4096 && page.is_power_of_two());
    assert_eq!(
        first_touch_chunk_bytes(HUGE_PAGE_THRESHOLD_BYTES * 8, 4),
        HUGE_PAGE_THRESHOLD_BYTES
    );

    let big = NumaBuffer::<u64>::filled(&sched, 262_144, 0xCAFE_BABE); // 2 MiB
    assert_eq!((big.as_ptr().addr()) % page, 0);
    assert_eq!(big[0], 0xCAFE_BABE);
    assert_eq!(big[big.len() - 1], 0xCAFE_BABE);
}
