use super::SLOTS_PER_LANE;
use crate::scheduler::tests::test_policy;
use crate::scheduler::{
    CancelToken, Cancelled, DispatchOptions, JobPriority, WorkScheduler, current_ambient_priority,
    is_ambient_cancelled, with_ambient_context,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

#[test]
fn rapid_slot_reuse_5000_micro_barriers_zero_aba_or_hang() {
    let scheduler = WorkScheduler::with_policy(test_policy(6, 0));
    let mut buf = vec![0usize; 16];
    for iter in 0..5_000usize {
        scheduler
            .par_chunks_mut(
                &mut buf,
                2,
                DispatchOptions::interactive(),
                |base, slice, _| {
                    for (k, v) in slice.iter_mut().enumerate() {
                        *v = iter + base + k;
                    }
                },
            )
            .unwrap();
        assert_eq!(buf[0], iter);
        assert_eq!(buf[15], iter + 15);
    }
}

#[test]
fn workers_inherit_slot_ambient_priority() {
    let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
    let worker_runs = AtomicUsize::new(0);
    scheduler
        .par_for_each_with_options(
            32,
            DispatchOptions::interactive().with_grain(1),
            |_, ctx| {
                assert_eq!(
                    current_ambient_priority(),
                    Some(JobPriority::Interactive),
                    "lane {} must observe Interactive ambient priority",
                    ctx.lane_id
                );
                if ctx.lane_id > 0 {
                    worker_runs.fetch_add(1, Ordering::Relaxed);
                }
                thread::sleep(Duration::from_micros(100));
            },
        )
        .unwrap();
    assert!(
        worker_runs.load(Ordering::Relaxed) > 0,
        "expected at least one background worker to participate"
    );

    let batch_worker_runs = AtomicUsize::new(0);
    scheduler
        .par_for_each_with_options(
            32,
            DispatchOptions::batch(100).fast_only().with_grain(1),
            |_, ctx| {
                assert_eq!(
                    current_ambient_priority(),
                    Some(JobPriority::Batch),
                    "lane {} must observe Batch ambient priority",
                    ctx.lane_id
                );
                if ctx.lane_id > 0 {
                    batch_worker_runs.fetch_add(1, Ordering::Relaxed);
                }
                thread::sleep(Duration::from_micros(100));
            },
        )
        .unwrap();
    assert!(batch_worker_runs.load(Ordering::Relaxed) > 0);
}

#[test]
fn cancelled_batch_driver_helping_interactive_job_does_not_leak_cancel() {
    let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(3, 0)));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let batch_token = CancelToken::flag(Arc::clone(&cancel_flag));

    let batch_in_flight = Arc::new(AtomicBool::new(false));
    let ui_started = Arc::new(AtomicBool::new(false));
    let ui_saw_cancel = Arc::new(AtomicBool::new(false));
    let ui_wrong_prio = Arc::new(AtomicBool::new(false));

    let s_ui = Arc::clone(&scheduler);
    let bif = Arc::clone(&batch_in_flight);
    let cf = Arc::clone(&cancel_flag);
    let us = Arc::clone(&ui_started);
    let usc = Arc::clone(&ui_saw_cancel);
    let uwp = Arc::clone(&ui_wrong_prio);

    let ui_thread = thread::spawn(move || {
        while !bif.load(Ordering::Acquire) {
            thread::yield_now();
        }
        cf.store(true, Ordering::Release);
        us.store(true, Ordering::Release);
        for _ in 0..8 {
            s_ui.par_for_each_with_options(
                16,
                DispatchOptions::interactive().with_grain(1),
                |_, ctx| {
                    if is_ambient_cancelled() || ctx.is_cancelled() {
                        usc.store(true, Ordering::SeqCst);
                    }
                    if current_ambient_priority() != Some(JobPriority::Interactive) {
                        uwp.store(true, Ordering::SeqCst);
                    }
                    thread::sleep(Duration::from_micros(50));
                },
            )
            .unwrap();
        }
    });

    let res = with_ambient_context(JobPriority::Batch, batch_token.clone(), || {
        scheduler.par_for_each_with_options(
            16,
            DispatchOptions::batch(100)
                .fast_only()
                .with_cancel(batch_token)
                .with_grain(1),
            |_, ctx| {
                if ctx.lane_id > 0 {
                    batch_in_flight.store(true, Ordering::Release);
                    // Hold this worker briefly so the cancelled driver stays in its drain
                    // loop and helps the concurrent Interactive job.
                    thread::sleep(Duration::from_millis(5));
                } else {
                    while !ui_started.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                }
            },
        )
    });
    assert_eq!(res, Err(Cancelled));
    ui_thread.join().unwrap();

    assert!(
        !ui_saw_cancel.load(Ordering::SeqCst),
        "cancelled Batch driver must never leak ambient cancellation into Interactive jobs"
    );
    assert!(
        !ui_wrong_prio.load(Ordering::SeqCst),
        "Interactive job must always observe Interactive ambient priority"
    );
}

#[test]
fn repeated_panics_across_slot_reuse_never_drop_panic_payload() {
    let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
    // Exceed `SLOTS_PER_LANE` to guarantee slots are repeatedly reused after panics.
    for round in 0..(SLOTS_PER_LANE + 4) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            scheduler.par_for_each_indexed(16, JobPriority::Interactive, |i, _| {
                if i == round % 16 {
                    panic!("round {round} panic");
                }
            });
        }));
        assert!(res.is_err(), "panic in round {round} must not be swallowed");
    }
    // Verify slots remain healthy afterwards.
    let sum: usize = scheduler
        .par_map_indexed(32, JobPriority::Interactive, |i, _| i + 1)
        .into_iter()
        .sum();
    assert_eq!(sum, (1..=32).sum::<usize>());
}

#[test]
fn driver_parks_and_wakes_cleanly_on_skewed_tail() {
    let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
    let completed = AtomicUsize::new(0);

    for _ in 0..3 {
        completed.store(0, Ordering::Relaxed);
        scheduler.par_for_each_indexed(8, JobPriority::Batch, |i, ctx| {
            if ctx.lane_id > 0 && i == 1 {
                thread::sleep(Duration::from_millis(15));
            }
            completed.fetch_add(1, Ordering::Relaxed);
        });

        assert_eq!(completed.load(Ordering::Acquire), 8);
    }

    // Confirm no slot retains a stale `driver_waiting` flag or thread handle.
    for slot in &scheduler.core.batch_slots[..] {
        assert!(!slot.driver_waiting.load(Ordering::Acquire));
        assert!(slot.driver_waiter.lock().unwrap().is_none());
    }
}

#[test]
fn batch_driver_helps_interactive_mid_batch_before_exhausting_batch() {
    let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(2, 0)));
    let driver_tid = thread::current().id();
    let driver_in_first_chunk = Arc::new(AtomicBool::new(false));
    let ui_ready = Arc::new(AtomicBool::new(false));
    let driver_helped_ui_early = Arc::new(AtomicBool::new(false));
    let batch_items_done = Arc::new(AtomicUsize::new(0));

    let s_ui = Arc::clone(&scheduler);
    let dfc = Arc::clone(&driver_in_first_chunk);
    let ur = Arc::clone(&ui_ready);
    let dhu = Arc::clone(&driver_helped_ui_early);
    let bid = Arc::clone(&batch_items_done);

    let ui_thread = thread::spawn(move || {
        while !dfc.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let ui_started = AtomicBool::new(false);
        s_ui.par_for_each_with_options(32, DispatchOptions::interactive().with_grain(1), |_, _| {
            if !ui_started.swap(true, Ordering::AcqRel) {
                ur.store(true, Ordering::Release);
            }
            if thread::current().id() == driver_tid && bid.load(Ordering::Acquire) < 16 {
                dhu.store(true, Ordering::SeqCst);
            }
            if !dhu.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(2));
            }
        })
        .unwrap();
    });

    scheduler
        .par_for_each_with_options(
            16,
            DispatchOptions::batch(100).fast_only().with_grain(1),
            |_, ctx| {
                if ctx.lane_id == 0 && !driver_in_first_chunk.swap(true, Ordering::AcqRel) {
                    while !ui_ready.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                } else if ctx.lane_id > 0 {
                    while !ui_ready.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    if !driver_helped_ui_early.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(2));
                    }
                }
                batch_items_done.fetch_add(1, Ordering::AcqRel);
            },
        )
        .unwrap();

    ui_thread.join().unwrap();

    assert_eq!(batch_items_done.load(Ordering::Acquire), 16);
    assert!(
        driver_helped_ui_early.load(Ordering::SeqCst),
        "Batch driver should help Interactive work between batch chunks"
    );
}

#[test]
fn ecore_tail_reserve_scales_with_grain() {
    let mut policy = test_policy(2, 2);
    policy.ecore_min_batch_items = 4;
    policy.ecore_min_task_us = 100;
    let scheduler = WorkScheduler::with_policy(policy);

    // `num_chunks == 2 <= fast_lanes` must not even spawn E-cores.
    scheduler
        .par_for_each_with_options(16, DispatchOptions::batch(500).with_grain(8), |_, _| {})
        .unwrap();
    assert!(!scheduler.ecores_spawned());

    // With `n = 48, grain = 8, fast_lanes = 2`, the final `2 * 8 = 16` items (`32..48`)
    // must remain strictly reserved for fast cores.
    let ecore_touched_tail = AtomicBool::new(false);
    scheduler
        .par_for_each_with_options(48, DispatchOptions::batch(500).with_grain(8), |i, ctx| {
            if !ctx.is_fast_core && i >= 32 {
                ecore_touched_tail.store(true, Ordering::SeqCst);
            }
            if ctx.is_fast_core {
                thread::sleep(Duration::from_micros(200));
            }
        })
        .unwrap();

    assert!(scheduler.ecores_spawned());
    assert!(
        !ecore_touched_tail.load(Ordering::SeqCst),
        "E-cores must never steal chunks inside `fast_lanes * grain` tail reserve"
    );
}

#[test]
fn home_ranges_preserve_lane_affinity_and_steal_under_skew() {
    let scheduler = WorkScheduler::with_policy(test_policy(4, 0));

    // Warm workers so all 4 lanes are spinning before measuring affinity.
    scheduler.par_for_each_indexed(32, JobPriority::Interactive, |_, _| {});

    // Under extreme single-lane skew (item 0 sleeps 15 ms in lane 0's home range),
    // peer lanes must half-steal lane 0's remaining items with zero duplicates or misses.
    let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
    let stolen_from_home0 = AtomicUsize::new(0);

    scheduler
        .par_for_each_with_options(
            64,
            DispatchOptions::interactive().with_grain(1),
            |i, ctx| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                if i == 0 {
                    thread::sleep(Duration::from_millis(15));
                } else if i < 16 && ctx.lane_id > 0 {
                    stolen_from_home0.fetch_add(1, Ordering::Relaxed);
                }
            },
        )
        .unwrap();

    for (i, h) in hits.iter().enumerate() {
        assert_eq!(
            h.load(Ordering::Acquire),
            1,
            "index {i} must be executed exactly once"
        );
    }
    assert!(
        stolen_from_home0.load(Ordering::Acquire) > 0,
        "sibling lanes should steal remaining items from stalled lane 0 home range"
    );
}

#[test]
fn multi_domain_numa_locality_policies_and_tree_wakeup() {
    use crate::scheduler::LocalityPolicy;

    // 16 fast lanes arranged as 2 NUMA nodes x 2 CCD domains x 4 cores each.
    let policy = test_policy(16, 0).with_fast_domains(vec![4, 4, 4, 4], vec![0, 0, 1, 1]);
    let scheduler = WorkScheduler::with_policy(policy);
    assert_eq!(scheduler.fast_domain_count(), 4);

    // LocalDomain keeps execution strictly inside domain 0 (`lane_id in 0..4`).
    let max_local_dom = AtomicUsize::new(0);
    scheduler
        .interactive()
        .locality(LocalityPolicy::LocalDomain)
        .for_each_index(64, |_, ctx| {
            max_local_dom.fetch_max(ctx.lane_id, Ordering::Relaxed);
            thread::sleep(Duration::from_micros(50));
        })
        .unwrap();
    assert!(
        max_local_dom.load(Ordering::Acquire) < 4,
        "LocalDomain must stay within domain 0 (lanes 0..4), saw lane {}",
        max_local_dom.load(Ordering::Acquire)
    );

    // LocalNuma keeps execution strictly inside NUMA node 0 (`lane_id in 0..8`).
    let max_local_numa = AtomicUsize::new(0);
    scheduler
        .interactive()
        .locality(LocalityPolicy::LocalNuma)
        .for_each_index(128, |_, ctx| {
            max_local_numa.fetch_max(ctx.lane_id, Ordering::Relaxed);
            thread::sleep(Duration::from_micros(50));
        })
        .unwrap();
    assert!(
        max_local_numa.load(Ordering::Acquire) < 8,
        "LocalNuma must stay within NUMA node 0 (lanes 0..8), saw lane {}",
        max_local_numa.load(Ordering::Acquire)
    );

    // AllDomains triggers remote domain tree fan-out and covers every index exactly once.
    let hits: Vec<AtomicUsize> = (0..256).map(|_| AtomicUsize::new(0)).collect();
    let max_all = AtomicUsize::new(0);
    scheduler
        .interactive()
        .locality(LocalityPolicy::AllDomains)
        .for_each_index(256, |i, ctx| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            max_all.fetch_max(ctx.lane_id, Ordering::Relaxed);
            thread::sleep(Duration::from_micros(50));
        })
        .unwrap();

    assert!(hits.iter().all(|h| h.load(Ordering::Acquire) == 1));
    assert!(
        max_all.load(Ordering::Acquire) >= 4,
        "AllDomains tree wakeup should enlist workers beyond domain 0"
    );

    // Immediately after `AllDomains` (while remote domains 1..3 are warm and spinning),
    // `LocalDomain` must still strictly reject steals from outside domain 0.
    let max_local_after_warm = AtomicUsize::new(0);
    scheduler
        .interactive()
        .locality(LocalityPolicy::LocalDomain)
        .for_each_index(64, |_, ctx| {
            max_local_after_warm.fetch_max(ctx.lane_id, Ordering::Relaxed);
            thread::sleep(Duration::from_micros(50));
        })
        .unwrap();
    assert!(
        max_local_after_warm.load(Ordering::Acquire) < 4,
        "LocalDomain must strictly reject warm remote-domain workers, saw lane {}",
        max_local_after_warm.load(Ordering::Acquire)
    );
}

#[test]
fn job_slot_cache_line_separation_and_o1_exhaustion_invariants() {
    use super::JobSlot;
    use crate::scheduler::CachePadded;

    // 1. Verify read-only `payload` is separated onto its own 128-byte cache line from
    //    mutable `exhausted`, `stop`, `driver_waiting`, `active_nonempty_lanes`, and `has_panic`,
    //    and that `scratch_lanes` entries are cache-line padded.
    let off_control = std::mem::offset_of!(JobSlot, control);
    let off_nonempty = std::mem::offset_of!(JobSlot, active_nonempty_lanes);
    let off_exhausted = std::mem::offset_of!(JobSlot, exhausted);
    let off_stop = std::mem::offset_of!(JobSlot, stop);
    let off_driver_wait = std::mem::offset_of!(JobSlot, driver_waiting);
    let off_payload = std::mem::offset_of!(JobSlot, payload);
    let off_panic = std::mem::offset_of!(JobSlot, has_panic);

    assert!(off_nonempty.abs_diff(off_control) >= 128);
    assert!(off_exhausted.abs_diff(off_nonempty) >= 128);
    assert!(off_stop.abs_diff(off_exhausted) >= 128);
    assert!(off_driver_wait.abs_diff(off_stop) >= 128);
    assert!(off_payload.abs_diff(off_driver_wait) >= 128);
    assert!(off_panic > off_payload && (off_panic - off_payload) >= 128);
    assert!(std::mem::size_of::<CachePadded<AtomicBool>>() >= 128);

    // 2. Stress O(1) `active_nonempty_lanes` exhaustion across skewed multi-domain steals
    //    with varying item counts and grains; every item executes strictly once and every
    //    slot drains back to `active_nonempty_lanes == 0`.
    let policy = test_policy(8, 2).with_fast_domains(vec![4, 4], vec![0, 1]);
    let scheduler = WorkScheduler::with_policy(policy);

    for round in 0..200usize {
        let n = 17 + (round * 13) % 192;
        let grain = 1 + (round % 5);
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

        scheduler
            .par_for_each_with_options(n, DispatchOptions::batch(500).with_grain(grain), |i, _| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                if i == 0 && round % 20 == 0 {
                    thread::sleep(Duration::from_micros(200));
                }
            })
            .unwrap();

        for (i, hit) in hits.iter().enumerate() {
            assert_eq!(
                hit.load(Ordering::Acquire),
                1,
                "round {round} (n={n}, grain={grain}): index {i} executed {} times",
                hit.load(Ordering::Acquire)
            );
        }
    }

    for slot in scheduler
        .core
        .interactive_slots
        .iter()
        .chain(scheduler.core.batch_slots.iter())
    {
        assert_eq!(slot.active_nonempty_lanes.load(Ordering::Acquire), 0);
    }
}

#[test]
fn deferred_ecore_gate_skips_fast_micro_batch_and_activates_on_long_batch() {
    let mut policy = test_policy(4, 2);
    policy.ecore_min_batch_items = 8;
    policy.ecore_min_task_us = 200;
    let scheduler = WorkScheduler::with_policy(policy);

    // Short micro-item batch passing a coarse `batch(500)` hint must NOT spawn or wake
    // E-cores because first-chunk calibration observes sub-microsecond item duration.
    let mut work: Vec<f64> = (0..4096).map(|i| i as f64 * 0.001).collect();

    scheduler
        .batch(500)
        .for_each_mut(&mut work, |x, _| {
            *x = (*x).sin() + 1.0;
        })
        .unwrap();

    assert!(
        !scheduler.ecores_spawned(),
        "fast 4096-item micro-batch must not wake E-cores"
    );
    assert!((work[0] - 1.0).abs() < 1e-12);

    // Genuinely heavy batch whose fast-pool remaining work exceeds the amortization window
    // must spawn E-cores cleanly and execute every index exactly once.
    let hits: Vec<AtomicUsize> = (0..32).map(|_| AtomicUsize::new(0)).collect();

    scheduler
        .batch(500)
        .for_each_index(32, |i, ctx| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            if ctx.is_fast_core {
                thread::sleep(Duration::from_micros(250));
            }
        })
        .unwrap();

    assert!(
        scheduler.ecores_spawned(),
        "genuinely heavy batch must activate E-cores after first-chunk calibration"
    );
    for (i, hit) in hits.iter().enumerate() {
        assert_eq!(hit.load(Ordering::Acquire), 1, "index {i} hit count");
    }
}

#[test]
fn adaptive_grain_covers_all_indices_and_preserves_local_domain() {
    use crate::scheduler::LocalityPolicy;

    let policy = test_policy(6, 2).with_fast_domains(vec![2, 4], vec![0, 0]);
    let scheduler = WorkScheduler::with_policy(policy);

    // Warm all domains first, then exercise both `AllDomains` and `LocalDomain` adaptive
    // grain ramping across micro-item sweeps.
    let mut all_buf: Vec<usize> = vec![0; 8192];

    scheduler
        .interactive()
        .locality(LocalityPolicy::AllDomains)
        .for_each_mut(&mut all_buf, |slot, _| {
            *slot += 1;
        })
        .unwrap();

    assert!(all_buf.iter().all(|&v| v == 1));

    let mut local_buf: Vec<usize> = vec![0; 4096];
    let max_local_lane = AtomicUsize::new(0);

    scheduler
        .interactive()
        .locality(LocalityPolicy::LocalDomain)
        .for_each_mut(&mut local_buf, |slot, ctx| {
            max_local_lane.fetch_max(ctx.lane_id, Ordering::Relaxed);
            *slot += 1;
        })
        .unwrap();

    assert!(local_buf.iter().all(|&v| v == 1));
    assert!(
        max_local_lane.load(Ordering::Acquire) < 2,
        "LocalDomain adaptive grain must stay inside domain 0 (lanes 0..2), saw lane {}",
        max_local_lane.load(Ordering::Acquire)
    );
}
