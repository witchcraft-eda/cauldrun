use crate::scheduler::tests::test_policy;
use crate::scheduler::{
    CancelToken, Cancelled, GenerationEpoch, WorkScheduler, is_ambient_cancelled, with_lane_cap,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

#[test]
fn dispatch_slice_for_each_mut_and_chunks_mut_cover_every_element() {
    let sched = WorkScheduler::with_policy(test_policy(4, 0));

    let mut data: Vec<usize> = (0..67).collect();
    sched
        .interactive()
        .for_each_mut(&mut data, |x, _| *x = *x * 3 + 1)
        .unwrap();

    for (i, &v) in data.iter().enumerate() {
        assert_eq!(v, i * 3 + 1);
    }

    let mut chunked = vec![0usize; 25];
    sched
        .interactive()
        .for_each_chunks_mut(&mut chunked, 6, |chunk_idx, chunk, _| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = chunk_idx * 100 + offset;
            }
        })
        .unwrap();

    for (i, &v) in chunked.iter().enumerate() {
        assert_eq!(v, (i / 6) * 100 + (i % 6));
    }
}

#[test]
fn dispatch_try_for_each_mut_returns_canonical_lowest_index_error() {
    let sched = WorkScheduler::with_policy(test_policy(4, 0));
    let mut items: Vec<usize> = (0..32).collect();

    let err = sched
        .interactive()
        .grain(1)
        .try_for_each_mut(&mut items, |x, _| {
            if *x == 17 {
                return Err(*x);
            }
            if *x == 5 {
                thread::sleep(Duration::from_millis(5));
                return Err(*x);
            }
            *x += 100;
            Ok(())
        })
        .unwrap_err();

    assert_eq!(
        err, 5,
        "try_for_each_mut must return canonical lowest-index error"
    );
}

#[test]
fn dispatch_min_len_serial_if_and_on_cancel_with_lane_state() {
    let sched = WorkScheduler::with_policy(test_policy(4, 0));
    let init_calls = AtomicUsize::new(0);
    let inputs: Vec<usize> = (0..8).collect();

    let out = sched
        .batch(100)
        .fast_only()
        .min_len(16)
        .with_lane_state(|| -> Result<usize, &'static str> {
            init_calls.fetch_add(1, Ordering::Relaxed);
            Ok(10)
        })
        .try_map(&inputs, |&x, bias, _| Ok(x + *bias))
        .unwrap();

    assert_eq!(init_calls.load(Ordering::Relaxed), 1);
    assert_eq!(out, (10..18).collect::<Vec<_>>());

    let epoch = GenerationEpoch::new();
    let tok = epoch.token_for(0);
    epoch.advance();

    let init_after_cancel = AtomicUsize::new(0);
    let err: Result<Vec<usize>, &'static str> = sched
        .interactive()
        .cancel(tok)
        .on_cancel(|| "cancelled")
        .with_lane_state(|| {
            init_after_cancel.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .try_map(&inputs, |&x, _, _| Ok(x));

    assert_eq!(err, Err("cancelled"));
    assert_eq!(
        init_after_cancel.load(Ordering::Relaxed),
        0,
        "pre-cancelled LaneDispatch must not invoke init_lane"
    );
}

#[test]
fn dispatch_reduce_ordered_is_bit_identical_across_lane_counts() {
    let sched = WorkScheduler::with_policy(test_policy(6, 2));
    let values: Vec<f64> = (0..2_000)
        .map(|i| {
            let x = (i as f64 + 1.0) * 1.137_913;
            (x.sin() * 1e-3) + (x.cos() * 1e2) - (x * 0.017).tan().clamp(-50.0, 50.0)
        })
        .collect();

    let run_with_lanes = |lanes: usize| -> u64 {
        with_lane_cap(lanes, || {
            sched
                .batch(500)
                .reduce_ordered(
                    &values,
                    37,
                    || -0.0_f64,
                    |acc, &v, _| acc + v * 1.000_000_1 - v * 0.999_999_9,
                    |a, b| a + b,
                )
                .unwrap()
                .to_bits()
        })
    };

    let bits_1 = run_with_lanes(1);
    let bits_2 = run_with_lanes(2);
    let bits_6 = run_with_lanes(6);
    let bits_8 = run_with_lanes(8);

    assert_eq!(bits_1, bits_2);
    assert_eq!(bits_1, bits_6);
    assert_eq!(bits_1, bits_8);

    let flag = Arc::new(AtomicBool::new(true));
    let cancelled = sched
        .interactive()
        .cancel(CancelToken::flag(flag))
        .reduce_ordered(&values, 37, || 0.0_f64, |acc, &v, _| acc + v, |a, b| a + b);
    assert_eq!(cancelled, Err(Cancelled));
}

#[test]
fn dispatch_join_and_try_join_run_in_parallel_and_preserve_errors_and_panics() {
    let sched = WorkScheduler::with_policy(test_policy(4, 0));
    let flag = Arc::new(AtomicBool::new(false));
    let tok = CancelToken::flag(Arc::clone(&flag));

    let (a, b) = sched.interactive().cancel(tok.clone()).join(
        || (1..=100).sum::<usize>(),
        || (!is_ambient_cancelled(), 42usize),
    );
    assert_eq!(a, 5050);
    assert_eq!(b, (true, 42));

    let both_err: Result<(usize, usize), &'static str> = sched.interactive().try_join(
        || {
            thread::sleep(Duration::from_millis(5));
            Err("left-err")
        },
        || Err("right-err"),
    );
    assert_eq!(
        both_err,
        Err("left-err"),
        "try_join must prefer left's error when both branches fail"
    );

    flag.store(true, Ordering::Release);
    let cancelled: Result<(usize, usize), &'static str> = sched
        .interactive()
        .cancel(tok)
        .on_cancel(|| "join-cancelled")
        .try_join(|| Ok(1), || Ok(2));
    assert_eq!(cancelled, Err("join-cancelled"));

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        sched
            .interactive()
            .join(|| panic!("deliberate join panic"), || 99usize)
    }));
    assert!(panicked.is_err());

    // Scheduler remains healthy after a join panic.
    assert_eq!(sched.interactive().join(|| 7, || 8), (7, 8));
}

#[test]
fn composable_nested_budgets_share_idle_lanes_without_oversubscription() {
    use crate::scheduler::current_nested_lane_budget;

    let sched = WorkScheduler::with_policy(test_policy(8, 0));

    // 1. Coarse 2-item outer sweep on 8 lanes hands 4 lanes to each outer item.
    let inner_max_lane = AtomicUsize::new(0);
    let sums: Vec<usize> = sched
        .interactive()
        .try_map_index(2, |outer, _| -> Result<usize, ()> {
            assert_eq!(current_nested_lane_budget(), Some(4));
            assert_eq!(sched.effective_fast_lanes(), 4);

            let vals = sched
                .ambient_fast()
                .map_index(64, |i, ctx| {
                    // Inner loop saturates its 4-lane budget (`64 >= 4`), so nested-nested
                    // calls degrade cleanly to 1 lane with zero oversubscription.
                    assert_eq!(sched.effective_fast_lanes(), 1);
                    inner_max_lane.fetch_max(ctx.lane_id, Ordering::Relaxed);
                    thread::sleep(Duration::from_micros(50));
                    outer * 1000 + i
                })
                .unwrap();

            Ok(vals.into_iter().sum())
        })
        .unwrap();

    let expected_0: usize = (0..64).sum();
    let expected_1: usize = (0..64).map(|i| 1000 + i).sum();
    assert_eq!(sums, vec![expected_0, expected_1]);
    assert!(
        inner_max_lane.load(Ordering::Relaxed) > 0,
        "inner parallel sweep inside coarse outer loop should use idle workers"
    );

    // 2. Recursive `Dispatch::join` splits budgets cleanly: 8 -> (4, 4) -> (2, 2, 2, 2).
    let ((l1, l2), (r1, r2)) = sched.interactive().join(
        || {
            assert_eq!(sched.effective_fast_lanes(), 4);
            sched.interactive().join(
                || sched.effective_fast_lanes(),
                || sched.effective_fast_lanes(),
            )
        },
        || {
            assert_eq!(sched.effective_fast_lanes(), 4);
            sched.interactive().join(
                || sched.effective_fast_lanes(),
                || sched.effective_fast_lanes(),
            )
        },
    );
    assert_eq!((l1, l2, r1, r2), (2, 2, 2, 2));
}

#[test]
fn autotune_elides_tiny_loops_and_scales_heavy_loops_without_magic_constants() {
    let sched = WorkScheduler::with_policy(test_policy(4, 0));

    // Warm up tiny loop call site so EWMA learns it takes < 12 us total and runs inline.
    let mut tiny = [0usize; 16];
    let run_tiny = |buf: &mut [usize]| -> usize {
        let max_lane = AtomicUsize::new(0);
        sched
            .auto()
            .for_each_mut(buf, |slot, ctx| {
                *slot += 1;
                max_lane.fetch_max(ctx.lane_id, Ordering::Relaxed);
            })
            .unwrap();
        max_lane.load(Ordering::Relaxed)
    };

    for _ in 0..4 {
        let _ = run_tiny(&mut tiny);
    }
    let steady_max_lane = run_tiny(&mut tiny);
    assert_eq!(
        steady_max_lane,
        0,
        "tiny auto() loop should calibrate to serial lane 0 (table={:?})",
        sched.core.autotune.debug_entries()
    );
    assert!(tiny.iter().all(|&v| v == 5));

    // Heavy loop call site learns high ns/item and fans out across workers.
    let run_heavy = || -> (Vec<usize>, usize) {
        let max_lane = AtomicUsize::new(0);
        let out = sched
            .batch_auto()
            .map_index(16, |i, ctx| {
                max_lane.fetch_max(ctx.lane_id, Ordering::Relaxed);
                thread::sleep(Duration::from_micros(400));
                i * 3
            })
            .unwrap();
        (out, max_lane.load(Ordering::Relaxed))
    };

    let (out1, _) = run_heavy();
    let (out2, heavy_max_lane) = run_heavy();
    let expected: Vec<usize> = (0..16).map(|i| i * 3).collect();
    assert_eq!(out1, expected);
    assert_eq!(out2, expected);
    assert!(
        heavy_max_lane > 0,
        "heavy batch_auto() loop should fan out across background workers"
    );
}

#[test]
fn par_first_touch_fill_populates_large_buffer() {
    let sched = WorkScheduler::with_policy(test_policy(4, 0));
    let mut buf = vec![0.0_f64; 16_384];

    sched.par_first_touch_fill(&mut buf, 42.5);

    assert!(buf.iter().all(|&v| v == 42.5));
}

#[test]
fn lane_dispatch_locks_once_per_claimed_chunk_and_hoists_cancel_tls() {
    use crate::scheduler::CachePadded;
    use std::sync::Mutex;

    assert!(std::mem::size_of::<CachePadded<Mutex<Option<usize>>>>() >= 128);

    let sched = WorkScheduler::with_policy(test_policy(4, 0));
    let n = 256usize;
    let grain = 16usize;

    // Track `(state_addr, thread_id)` observed at every index; within any grain-aligned
    // chunk `[c*grain .. (c+1)*grain)`, locking once per claimed range chunk guarantees
    // every index in that chunk runs on the exact same lane state & thread contiguously.
    let state_addrs: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let flag = Arc::new(AtomicBool::new(false));
    let tok = CancelToken::flag(Arc::clone(&flag));

    sched
        .interactive()
        .grain(grain)
        .cancel(tok.clone())
        .with_lane_state(|| Ok::<Box<usize>, &'static str>(Box::new(0)))
        .try_for_each_index(n, |i, state, ctx| {
            assert!(!ctx.is_cancelled());
            assert!(!is_ambient_cancelled());
            **state += 1;
            state_addrs[i].store(std::ptr::from_ref(&**state).addr(), Ordering::Relaxed);
            Ok(())
        })
        .unwrap();

    for chunk in state_addrs.chunks(grain) {
        let first = chunk[0].load(Ordering::Acquire);
        assert_ne!(first, 0);
        for slot in chunk {
            assert_eq!(
                slot.load(Ordering::Acquire),
                first,
                "all items in one grain={grain} chunk must share the single chunk-locked lane state"
            );
        }
    }

    // Verify `try_for_each_index` with hoisted ambient `CancelToken` propagates mid-flight
    // cancellation to both `ctx.is_cancelled()` and `is_ambient_cancelled()` and maps cleanly.
    let saw_ambient_cancel = AtomicBool::new(false);
    let cancel_err: Result<(), &'static str> = sched
        .interactive()
        .grain(4)
        .cancel(tok)
        .on_cancel(|| "mapped-cancel")
        .try_for_each_index(64, |i, ctx| {
            if i == 2 {
                flag.store(true, Ordering::Release);
            }
            if is_ambient_cancelled() {
                saw_ambient_cancel.store(true, Ordering::Release);
            }
            if ctx.is_cancelled() {
                return Err("item-saw-cancel");
            }
            thread::sleep(Duration::from_micros(200));
            Ok(())
        });
    assert!(cancel_err.is_err());
    assert!(
        saw_ambient_cancel.load(Ordering::Acquire),
        "hoisted CancelToken must be visible through ambient TLS inside worker drains"
    );
}
