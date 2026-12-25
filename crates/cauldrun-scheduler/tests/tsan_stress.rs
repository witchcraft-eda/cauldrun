//! Multi-threaded ThreadSanitizer (`TSan`) stress suite pounding concurrent `WorkScheduler`
//! steals, `Scope` dynamic spawns, `try_for_each_index` short-circuit cancellation,
//! hierarchical `CancelToken`s, `HardwareArbiter` interactive lease churn, `Sme2Governor`
//! permit contention, and panicking unwinds across multiple concurrent driver threads.

use cauldrun_scheduler::{
    CancelToken, GenerationEpoch, HardwareArbiter, JobPriority, SchedulerPolicy, Sme2Governor,
    WorkScheduler,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

#[test]
fn tsan_concurrent_steals_scopes_cancellations_arbiter_and_panics() {
    let sched = Arc::new(WorkScheduler::isolated(6));
    let arbiter = Arc::new(HardwareArbiter::with_policy(
        SchedulerPolicy::default_for_host().clone(),
    ));
    let governor = Arc::new(Sme2Governor::with_limit(2));
    let epoch = Arc::new(GenerationEpoch::new());

    let completed_drivers = Arc::new(AtomicUsize::new(0));

    thread::scope(|s| {
        // 1. Concurrent interactive & batch stealers with non-uniform work skew.
        for driver in 0..3usize {
            let sched = Arc::clone(&sched);
            let done = Arc::clone(&completed_drivers);
            s.spawn(move || {
                let mut buf = vec![0usize; 256];
                for iter in 0..24usize {
                    if (driver + iter) % 2 == 0 {
                        sched
                            .interactive()
                            .grain(4)
                            .for_each_mut(&mut buf, |slot, ctx| {
                                *slot = slot.wrapping_add(ctx.lane_id + 1);
                            })
                            .expect("interactive sweep");
                    } else {
                        sched
                            .batch(50)
                            .grain(4)
                            .for_each_mut(&mut buf, |slot, _| {
                                *slot = slot.wrapping_add(1);
                            })
                            .expect("batch sweep");
                    }

                    // Ordered reduction across varying chunk sizes.
                    let sum = sched
                        .interactive()
                        .reduce_ordered_index(
                            128,
                            8,
                            || 0usize,
                            |acc, idx, _| acc + idx,
                            |a, b| a + b,
                        )
                        .expect("ordered reduction");
                    assert_eq!(sum, (0..128).sum::<usize>());
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }

        // 2. Dynamic `scope` spawns + recursive nested spawns + stack borrows.
        {
            let sched = Arc::clone(&sched);
            let done = Arc::clone(&completed_drivers);
            s.spawn(move || {
                for _ in 0..20 {
                    let counter = AtomicUsize::new(0);
                    let sched_ref = &*sched;
                    sched_ref.scope(|sp| {
                        for i in 0..16usize {
                            let c = &counter;
                            sp.spawn(move |_| {
                                c.fetch_add(i + 1, Ordering::Relaxed);
                                if i % 4 == 0 {
                                    sp.spawn(move |_| {
                                        c.fetch_add(100, Ordering::Relaxed);
                                    });
                                }
                            });
                        }
                    });
                    assert_eq!(
                        counter.load(Ordering::Acquire),
                        (1..=16).sum::<usize>() + 400
                    );
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }

        // 3. Fallible short-circuiting & hierarchical/generation cancellation churn.
        {
            let sched = Arc::clone(&sched);
            let epoch = Arc::clone(&epoch);
            let done = Arc::clone(&completed_drivers);
            s.spawn(move || {
                for round in 0..20usize {
                    let parent = CancelToken::new();
                    let child = parent.child();
                    let fail_at = (round % 16) + 1;

                    let err = sched
                        .interactive()
                        .grain(1)
                        .cancel(child.clone())
                        .try_for_each_index(64, |i, ctx| -> Result<(), usize> {
                            if i == fail_at {
                                return Err(fail_at);
                            }
                            if ctx.is_cancelled() {
                                return Ok(());
                            }
                            Ok(())
                        })
                        .unwrap_err();
                    assert_eq!(err, fail_at);

                    let gen_tok = epoch.token_for(epoch.current());
                    if round % 3 == 0 {
                        epoch.advance();
                        assert!(gen_tok.is_cancelled());
                    }
                    parent.cancel();
                    assert!(child.is_cancelled());
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }

        // 4. Concurrent `HardwareArbiter` lease churn + `Sme2Governor` permit contention.
        for worker_id in 0..2usize {
            let arbiter = Arc::clone(&arbiter);
            let gov = Arc::clone(&governor);
            let done = Arc::clone(&completed_drivers);
            s.spawn(move || {
                for iter in 0..40usize {
                    let prio = if (worker_id + iter) % 2 == 0 {
                        JobPriority::Interactive
                    } else {
                        JobPriority::Batch
                    };

                    if iter % 4 == 0 {
                        let lease = arbiter.acquire_interactive_lease(
                            format!("tsan-client-{worker_id}"),
                            Duration::from_millis(10),
                        );
                        let _p = gov.acquire_or_yield_with_arbiter(prio, &arbiter);
                        let _reentrant = gov.try_acquire_with_arbiter(prio, &arbiter);
                        let _ = lease.refresh();
                    } else {
                        let _p = gov.acquire_or_yield_with_arbiter(prio, &arbiter);
                    }
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }

        // 5. Concurrent panicking unwinds verifying zero slot/permit/lease leaks under TSan.
        {
            let sched = Arc::clone(&sched);
            let done = Arc::clone(&completed_drivers);
            s.spawn(move || {
                for round in 0..12usize {
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        let _ = sched.interactive().grain(1).for_each_index(32, |i, _| {
                            if i == round % 16 {
                                panic!("tsan intentional unwind {round}");
                            }
                        });
                    }));
                    assert!(res.is_err());

                    let scope_res = catch_unwind(AssertUnwindSafe(|| {
                        sched.scope(|sp| {
                            for i in 0..8usize {
                                sp.spawn(move |_| {
                                    if i == 3 {
                                        panic!("tsan scope unwind {round}");
                                    }
                                });
                            }
                        });
                    }));
                    assert!(scope_res.is_err());
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }
    });

    assert_eq!(completed_drivers.load(Ordering::Acquire), 8);
    assert_eq!(governor.available_permits(), 2);

    // Final sanity check confirming scheduler stays healthy after intense TSan torture.
    let total = sched
        .interactive()
        .reduce_ordered_index(256, 16, || 0usize, |acc, i, _| acc + i, |a, b| a + b)
        .expect("post-stress reduction");
    assert_eq!(total, (0..256).sum::<usize>());
}
