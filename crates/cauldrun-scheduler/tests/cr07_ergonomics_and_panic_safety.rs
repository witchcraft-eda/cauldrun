//! CR07 verification suite: short-circuiting fallible combinators, scoped heterogeneous tasks,
//! hierarchical/deadline cancellation, deterministic replay parity, and unwind torture tests.

use cauldrun_scheduler::{
    ArbiterMode, CancelToken, DeterministicBackend, DispatchOptions, Executor, GenerationEpoch,
    JobPriority, LANE_ALIGN, MemBuffer, MemStack, StackReq, WorkScheduler,
    current_ambient_priority, is_ambient_cancelled, with_ambient_context, with_lane_cap,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[test]
fn hierarchical_and_deadline_cancel_tokens_cascade_and_isolate_cleanly() {
    let root = CancelToken::new();
    let child_a = root.child();
    let child_b = root.child();
    let grand_a = child_a.child();

    assert!(!root.is_cancelled());
    assert!(!child_a.is_cancelled());
    assert!(!child_b.is_cancelled());
    assert!(!grand_a.is_cancelled());

    // Cancelling child_a affects only child_a and grand_a — never root or sibling child_b.
    child_a.cancel();

    assert!(child_a.is_cancelled());
    assert!(grand_a.is_cancelled());
    assert!(!root.is_cancelled());
    assert!(!child_b.is_cancelled());

    // Cancelling root cascades atomically to remaining live descendants.
    root.cancel();

    assert!(root.is_cancelled());
    assert!(child_b.is_cancelled());

    // Epoch parent propagates to derived children immediately on advance().
    let epoch = GenerationEpoch::new();
    let ep_tok = epoch.token_current();
    let ep_child = ep_tok.child();
    let ep_grand = ep_child.child();

    assert!(!ep_grand.is_cancelled());
    epoch.advance();
    assert!(ep_child.is_cancelled());
    assert!(ep_grand.is_cancelled());

    // Deadlines fire automatically and propagate to children without cancelling parent.
    let zero_dl = CancelToken::with_deadline(Duration::ZERO);
    assert!(zero_dl.is_cancelled());

    let parent = CancelToken::new();
    let timed = parent.child_with_deadline(Duration::from_millis(15));
    let timed_child = timed.child();

    assert!(!timed.is_cancelled());
    assert!(!timed_child.is_cancelled());

    thread::sleep(Duration::from_millis(25));

    assert!(timed.is_cancelled());
    assert!(timed_child.is_cancelled());
    assert!(!parent.is_cancelled());

    // Creating and dropping many short-lived children prunes weak entries without panic or leak.
    let long_lived = CancelToken::new().child();
    for _ in 0..512 {
        let ephemeral = long_lived.child();
        assert!(!ephemeral.is_cancelled());
    }
    long_lived.cancel();
    assert!(long_lived.is_cancelled());
}

#[test]
fn fallible_combinators_short_circuit_siblings_and_preserve_canonical_error() {
    let sched = WorkScheduler::isolated(4);

    // 1. `try_for_each_index` cancels in-flight higher-index siblings via `ctx.is_cancelled()`
    //    and `is_ambient_cancelled()` while letting lower indices finish for determinism.
    let higher_entered = AtomicBool::new(false);
    let sibling_saw_abort = AtomicBool::new(false);
    let err = sched
        .interactive()
        .grain(1)
        .try_for_each_index(32, |i, ctx| -> Result<(), usize> {
            if i == 2 {
                let wait_start = Instant::now();
                while !higher_entered.load(Ordering::Acquire)
                    && wait_start.elapsed() < Duration::from_millis(200)
                {
                    thread::yield_now();
                }
                return Err(2);
            }

            if i > 2 {
                higher_entered.store(true, Ordering::Release);
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_millis(200) {
                    if ctx.is_cancelled() && is_ambient_cancelled() {
                        sibling_saw_abort.store(true, Ordering::Release);
                        return Ok(());
                    }
                    thread::yield_now();
                }
            }

            Ok(())
        })
        .unwrap_err();

    assert_eq!(err, 2);
    assert!(
        sibling_saw_abort.load(Ordering::Acquire),
        "sibling lane working on index > 2 should observe scoped abort"
    );

    // 2. `try_for_each_chunk_mut` on both `Dispatch` and `LaneDispatch`.
    let mut data: Vec<usize> = (0..40).collect();
    let chunk_err = sched
        .interactive()
        .grain(1)
        .try_for_each_chunk_mut(&mut data, 5, |chunk_idx, chunk, _| -> Result<(), usize> {
            if chunk_idx == 6 {
                return Err(6);
            }
            if chunk_idx == 2 {
                thread::sleep(Duration::from_millis(4));
                return Err(2);
            }
            for x in chunk.iter_mut() {
                *x += 1;
            }
            Ok(())
        })
        .unwrap_err();
    assert_eq!(chunk_err, 2);

    let mut lane_data = vec![0usize; 30];
    sched
        .interactive()
        .with_lane_state(|| Ok::<usize, &'static str>(7))
        .try_for_each_chunk_mut(&mut lane_data, 5, |chunk_idx, chunk, bias, _| {
            for (k, slot) in chunk.iter_mut().enumerate() {
                *slot = chunk_idx * 100 + k + *bias;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(lane_data[0], 7);
    assert_eq!(lane_data[29], 500 + 4 + 7);

    // 3. `try_reduce_ordered_index` is bit-identical across lane counts on Ok and deterministic on Err.
    let vals: Vec<f64> = (0..1_024)
        .map(|i| ((i as f64 + 1.0) * 0.731_29).sin() * 1e2)
        .collect();

    let bits_1 = with_lane_cap(1, || {
        sched
            .interactive()
            .try_reduce_ordered(
                &vals,
                29,
                || 0.0_f64,
                |acc, &v, _| Ok::<f64, usize>(acc + v * 1.000_001 - v * 0.999_999),
                |a, b| a + b,
            )
            .unwrap()
            .to_bits()
    });
    let bits_4 = sched
        .interactive()
        .try_reduce_ordered(
            &vals,
            29,
            || 0.0_f64,
            |acc, &v, _| Ok::<f64, usize>(acc + v * 1.000_001 - v * 0.999_999),
            |a, b| a + b,
        )
        .unwrap()
        .to_bits();
    assert_eq!(bits_1, bits_4);

    let reduce_err = sched
        .interactive()
        .try_reduce_ordered_index(
            128,
            8,
            || 0usize,
            |acc, i, _| {
                if i == 75 {
                    return Err(75);
                }
                if i == 19 {
                    thread::sleep(Duration::from_millis(5));
                    return Err(19);
                }
                Ok(acc + i)
            },
            |a, b| a + b,
        )
        .unwrap_err();
    assert_eq!(reduce_err, 19);

    // 4. `try_join` signals right branch to stop when left branch returns Err.
    let right_saw_abort = AtomicBool::new(false);
    let join_err: Result<(usize, usize), &'static str> = sched.interactive().try_join(
        || {
            thread::sleep(Duration::from_millis(2));
            Err("left-boom")
        },
        || {
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_millis(30) {
                if is_ambient_cancelled() {
                    right_saw_abort.store(true, Ordering::Release);
                    return Ok(0);
                }
                std::hint::spin_loop();
            }
            Ok(1)
        },
    );
    assert_eq!(join_err, Err("left-boom"));
    assert!(right_saw_abort.load(Ordering::Acquire));

    // 5. `Executor::try_join` and `Executor::try_fission_for_each` on `WorkScheduler`.
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<u64>(16, LANE_ALIGN);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

    let (a, b) = exec
        .try_join(
            MemStack::new(&mut buf),
            |_, _| Ok::<usize, &'static str>(14),
            |_, _| Ok::<usize, &'static str>(28),
        )
        .unwrap();
    assert_eq!(a + b, 42);

    let f_err = exec
        .try_fission_for_each(16, MemStack::new(&mut buf), |i, _, _| {
            if i == 11 {
                return Err(11);
            }
            if i == 4 {
                thread::sleep(Duration::from_millis(4));
                return Err(4);
            }
            Ok(())
        })
        .unwrap_err();
    assert_eq!(f_err, 4);
}

#[test]
fn work_scheduler_scope_borrows_stack_data_runs_recursively_and_inherits_context() {
    let sched = WorkScheduler::isolated(4);

    // Borrow non-'static stack slices and mutate disjoint halves concurrently.
    let input: Vec<f64> = (0..128).map(|i| i as f64 * 0.5).collect();
    let mut left_out = vec![0.0_f64; 64];
    let mut right_out = vec![0.0_f64; 64];
    let worker_hit = AtomicBool::new(false);

    let ret = sched.scope(|s| {
        let input_ref = &input;
        let left_ref = &mut left_out;
        let right_ref = &mut right_out;
        let hit_ref = &worker_hit;

        s.spawn(move |ctx| {
            if ctx.lane_id > 0 {
                hit_ref.store(true, Ordering::Relaxed);
            }
            thread::sleep(Duration::from_millis(2));
            for i in 0..64 {
                left_ref[i] = input_ref[i] * 2.0 + 1.0;
            }
        });

        s.spawn(move |ctx| {
            if ctx.lane_id > 0 {
                hit_ref.store(true, Ordering::Relaxed);
            }
            thread::sleep(Duration::from_millis(2));
            for i in 0..64 {
                right_ref[i] = input_ref[64 + i] * 3.0 - 1.0;
            }
        });

        "scope-return"
    });

    assert_eq!(ret, "scope-return");
    assert!(worker_hit.load(Ordering::Relaxed));
    for i in 0..64 {
        assert_eq!(left_out[i], input[i] * 2.0 + 1.0);
        assert_eq!(right_out[i], input[64 + i] * 3.0 - 1.0);
    }

    // Recursive `s.spawn` inside spawned tasks + ambient priority/cancellation inheritance.
    let cancel = CancelToken::new();
    let visited = AtomicUsize::new(0);
    let saw_interactive = AtomicBool::new(true);
    let saw_cancel = AtomicBool::new(false);

    with_ambient_context(JobPriority::Interactive, cancel.clone(), || {
        sched.scope(|s| {
            assert_eq!(s.priority(), JobPriority::Interactive);

            let visited_ref = &visited;
            let prio_ref = &saw_interactive;
            let cancel_ref = &saw_cancel;
            let tok_ref = &cancel;

            for _ in 0..4 {
                s.spawn(move |ctx| {
                    if current_ambient_priority() != Some(JobPriority::Interactive) {
                        prio_ref.store(false, Ordering::SeqCst);
                    }
                    visited_ref.fetch_add(1, Ordering::Relaxed);

                    s.spawn(move |inner_ctx| {
                        tok_ref.cancel();
                        if inner_ctx.is_cancelled() && is_ambient_cancelled() {
                            cancel_ref.store(true, Ordering::Release);
                        }
                        visited_ref.fetch_add(1, Ordering::Relaxed);
                    });

                    let _ = ctx.is_cancelled();
                });
            }
        });
    });

    assert_eq!(visited.load(Ordering::Acquire), 8);
    assert!(saw_interactive.load(Ordering::Acquire));
    assert!(saw_cancel.load(Ordering::Acquire));

    // Nested scopes under `with_lane_cap(1)` run inline with zero deadlock.
    let serial_sum = AtomicUsize::new(0);
    let sched_ref = &sched;
    with_lane_cap(1, || {
        sched_ref.scope(|outer| {
            let sum_ref = &serial_sum;
            outer.spawn(move |_| {
                sched_ref.scope(|inner| {
                    inner.spawn(move |_| {
                        sum_ref.fetch_add(21, Ordering::Relaxed);
                    });
                });
                sum_ref.fetch_add(21, Ordering::Relaxed);
            });
        });
    });
    assert_eq!(serial_sum.load(Ordering::Acquire), 42);
}

#[test]
fn deterministic_backend_matches_work_scheduler_tree_reduction_bit_for_bit() {
    fn tree_dot(exec: Executor<'_>, stack: &mut MemStack, a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(stack.as_ptr() as usize % LANE_ALIGN, 0);
        if exec.lanes() <= 1 || a.len() <= 8 {
            let mut sum = 0.0_f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                sum += x * y;
            }
            return sum;
        }

        let mid = a.len() / 2;
        let (a_l, a_r) = a.split_at(mid);
        let (b_l, b_r) = b.split_at(mid);

        let (l, r) = exec.join(
            stack,
            |le, ls| tree_dot(le, ls, a_l, b_l),
            |re, rs| tree_dot(re, rs, a_r, b_r),
        );
        l + r
    }

    let a: Vec<f64> = (0..512)
        .map(|i| ((i as f64 + 1.0) * 1.371).sin() * 1e3)
        .collect();
    let b: Vec<f64> = (0..512)
        .map(|i| ((i as f64 + 1.0) * 0.917).cos() * 1e-2)
        .collect();
    let per_lane = StackReq::new_aligned::<u64>(8, LANE_ALIGN);

    for lanes in [1, 2, 3, 4, 6, 8] {
        let det = DeterministicBackend::new(lanes);
        let sched = WorkScheduler::isolated(lanes);

        let mut det_buf = MemBuffer::new(det.executor().fission_scratch_req(per_lane));
        let mut par_buf = MemBuffer::new(sched.fast_executor().fission_scratch_req(per_lane));

        let det_val = tree_dot(det.executor(), MemStack::new(&mut det_buf), &a, &b);
        let par_val = tree_dot(sched.fast_executor(), MemStack::new(&mut par_buf), &a, &b);

        assert_eq!(
            det_val.to_bits(),
            par_val.to_bits(),
            "tree reduction diverged between DeterministicBackend and WorkScheduler for lanes={lanes}"
        );
    }
}

#[test]
fn unwind_torture_across_executor_dispatch_scope_sme2_and_arbiter_leaves_zero_leaks() {
    let sched = WorkScheduler::isolated(4);
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<u64>(16, LANE_ALIGN);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
    let max_sme2 = sched.sme2_governor().max_permits();

    for round in 0..8usize {
        // 1. Panic inside `Executor::join` holding nested re-entrant `Sme2Permit` + `InteractiveLeaseGuard`.
        let res_join = catch_unwind(AssertUnwindSafe(|| {
            exec.join(
                MemStack::new(&mut buf),
                |_, _| {
                    let _lease = sched
                        .arbiter()
                        .acquire_interactive_lease(format!("join-{round}"), Duration::from_secs(5));
                    let _p1 = sched.sme2_governor().acquire_or_yield();
                    let _p2 = sched.sme2_governor().acquire_or_yield();
                    panic!("join left panic {round}");
                },
                |_, _| {
                    let _p = sched.sme2_governor().acquire_or_yield();
                    thread::sleep(Duration::from_millis(1));
                },
            );
        }));
        assert!(res_join.is_err());

        // 2. Panic inside `Executor::fission_for_each` holding `Sme2Permit`.
        let res_fission = catch_unwind(AssertUnwindSafe(|| {
            exec.fission_for_each(8, MemStack::new(&mut buf), |i, _, _| {
                let _p = sched.sme2_governor().acquire_or_yield();
                if i == round % 8 {
                    panic!("fission panic {round}");
                }
            });
        }));
        assert!(res_fission.is_err());

        // 3. Panic inside `reduce_ordered_index` and `try_reduce_ordered_index`.
        let res_reduce = catch_unwind(AssertUnwindSafe(|| {
            let _ = sched.interactive().reduce_ordered_index(
                64,
                8,
                || 0usize,
                |acc, i, _| {
                    let _p = sched.sme2_governor().acquire_or_yield();
                    if i == 23 {
                        panic!("reduce panic {round}");
                    }
                    acc + i
                },
                |a, b| a + b,
            );
        }));
        assert!(res_reduce.is_err());

        let res_try_reduce = catch_unwind(AssertUnwindSafe(|| {
            let _ = sched.interactive().try_reduce_ordered_index(
                64,
                8,
                || 0usize,
                |acc, i, _| -> Result<usize, ()> {
                    if i == 31 {
                        panic!("try_reduce panic {round}");
                    }
                    Ok(acc + i)
                },
                |a, b| a + b,
            );
        }));
        assert!(res_try_reduce.is_err());

        // 4. Panic inside `WorkScheduler::scope` (both spawned task AND scope body while worker runs).
        let worker_finished_before_drop = Arc::new(AtomicBool::new(false));
        let flag_clone = Arc::clone(&worker_finished_before_drop);
        let stack_val = 12345usize;

        let res_scope_body = catch_unwind(AssertUnwindSafe(|| {
            let sched_ref = &sched;
            sched_ref.scope_with_options(DispatchOptions::interactive(), |s| {
                let _lease = sched_ref
                    .arbiter()
                    .acquire_interactive_lease(format!("scope-{round}"), Duration::from_secs(5));
                let val_ref = &stack_val;
                let done_ref = &flag_clone;

                s.spawn(move |_| {
                    let _p = sched_ref.sme2_governor().acquire_or_yield();
                    thread::sleep(Duration::from_millis(3));
                    assert_eq!(*val_ref, 12345);
                    done_ref.store(true, Ordering::Release);
                });

                thread::sleep(Duration::from_millis(1));
                panic!("scope body panic {round}");
            });
        }));
        assert!(res_scope_body.is_err());
        assert!(
            worker_finished_before_drop.load(Ordering::Acquire),
            "scope must drain running worker before unwinding caller frame"
        );

        let res_scope_task = catch_unwind(AssertUnwindSafe(|| {
            sched.scope(|s| {
                s.spawn(|_| {
                    let _p = sched.sme2_governor().acquire_or_yield();
                    panic!("scope worker panic {round}");
                });
                s.spawn(|_| {
                    let _p = sched.sme2_governor().acquire_or_yield();
                    thread::sleep(Duration::from_millis(1));
                });
            });
        }));
        assert!(res_scope_task.is_err());

        // After every single panic round: zero leaked SME2 permits, zero stuck leases!
        assert_eq!(
            sched.sme2_governor().available_permits(),
            max_sme2,
            "SME2 permits leaked after unwind round {round}"
        );
        assert_eq!(
            sched.arbiter().mode(),
            ArbiterMode::FullThroughputBatch,
            "InteractiveLease leaked after unwind round {round}"
        );
        assert!(sched.arbiter().active_interactive_leases().is_empty());
    }

    // Confirm scheduler remains 100% healthy after all unwind torture rounds.
    let sum = sched
        .interactive()
        .reduce_ordered_index(100, 10, || 0usize, |acc, i, _| acc + i, |a, b| a + b)
        .unwrap();
    assert_eq!(sum, (0..100).sum::<usize>());
}
