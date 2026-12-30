//! Core parallel range, indexed, inline-serial, and fission slot dispatch drivers.
#![deny(unsafe_op_in_unsafe_fn)]

use super::slot::{
    DRIVER_SPIN_LIMIT, DeferredEcoreGate, EPOCH_ONE, EPOCH_SHIFT, JobPayload, SLOT_ACTIVE,
    SlotGuard, pack_range, unpack_range,
};
use crate::partition::boundary;
use crate::scheduler::WorkScheduler;
use crate::scheduler::autotune::{
    LocalityPolicy, report_autotune_sample, take_active_autotune_flag,
};
use crate::scheduler::context::{
    AmbientContextGuard, CancelToken, Cancelled, DispatchOptions, JobPriority, TaskContext,
    current_ambient_cancel, current_fission_budget, current_lane_cap, current_scoped_abort_flag,
    has_active_scoped_abort, is_in_parallel_scope, with_ambient_context, with_driver_arena,
    with_scoped_abort_flag,
};
use crate::scheduler::exec_ctx::current_execution_context;
use crate::scheduler::worker::{CurrentSchedulerGuard, SchedulerCore, current_thread_lane_for};
use cauldrun_core::MemStack;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
fn run_inline_serial_range_core<F>(
    core: &SchedulerCore,
    n: usize,
    opts: &DispatchOptions,
    use_caller_stack: bool,
    record_autotune: bool,
    stop_on_cancel: bool,
    abort_flag: Option<&AtomicBool>,
    f: &F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, usize, &mut TaskContext<'_>) + Sync,
{
    let mut cancelled = false;
    let mut work_ns = 0u64;
    let min_bytes =
        if (use_caller_stack || is_in_parallel_scope()) && opts.scratch_req.size_bytes() == 0 {
            0
        } else {
            core.policy.worker_arena_bytes
        };

    let _ambient = AmbientContextGuard::install(opts.priority, opts.cancel.clone());
    with_driver_arena(min_bytes, opts.scratch_req, |arena| {
        let t0 = record_autotune.then(Instant::now);

        if stop_on_cancel && opts.cancel.is_cancelled() {
            cancelled = true;
            return;
        }

        let mut invoke = || {
            let mut ctx = TaskContext {
                stack: MemStack::new(arena),
                lane_id: 0,
                is_fast_core: true,
                cancel: &opts.cancel,
            };
            f(0, n, &mut ctx);
        };

        if let Some(flag) = abort_flag {
            with_scoped_abort_flag(flag, invoke);
        } else {
            invoke();
        }

        core.stats.fast_tasks.fetch_add(n as u64, Ordering::Relaxed);

        if stop_on_cancel && opts.cancel.is_cancelled() {
            cancelled = true;
        } else if let Some(start) = t0 {
            work_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        }
    });

    if cancelled {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        Err(Cancelled)
    } else {
        if record_autotune {
            report_autotune_sample(work_ns, n as u64);
        }
        Ok(())
    }
}

pub(in crate::scheduler) fn par_for_each_core<F>(
    core: &Arc<SchedulerCore>,
    scheduler_opt: Option<&WorkScheduler>,
    n: usize,
    opts: DispatchOptions,
    allow_budgeted_nesting: bool,
    adaptive_grain: bool,
    f: F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    par_for_each_range_core(
        core,
        scheduler_opt,
        n,
        opts,
        allow_budgeted_nesting,
        true,
        adaptive_grain,
        |start, end, ctx| {
            // Hoist non-cancellable check outside the inner range loop so micro-item loops
            // never pay per-element TLS lookups when neither `CancelToken` nor scoped abort exists.
            if matches!(ctx.cancel_token(), CancelToken::None) && !has_active_scoped_abort() {
                for i in start..end {
                    f(i, ctx);
                }
            } else {
                for i in start..end {
                    if ctx.is_cancelled() {
                        break;
                    }

                    f(i, ctx);
                }
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::scheduler) fn par_for_each_range_core<F>(
    core: &Arc<SchedulerCore>,
    scheduler_opt: Option<&WorkScheduler>,
    n: usize,
    opts: DispatchOptions,
    allow_budgeted_nesting: bool,
    stop_on_cancel: bool,
    adaptive_grain: bool,
    f: F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, usize, &mut TaskContext<'_>) + Sync,
{
    par_for_each_range_core_with_abort(
        core,
        scheduler_opt,
        n,
        opts,
        allow_budgeted_nesting,
        stop_on_cancel,
        adaptive_grain,
        None,
        f,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::scheduler) fn par_for_each_range_core_with_abort<F>(
    core: &Arc<SchedulerCore>,
    scheduler_opt: Option<&WorkScheduler>,
    n: usize,
    mut opts: DispatchOptions,
    allow_budgeted_nesting: bool,
    stop_on_cancel: bool,
    adaptive_grain: bool,
    abort_flag: Option<&AtomicBool>,
    f: F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, usize, &mut TaskContext<'_>) + Sync,
{
    let record_autotune = take_active_autotune_flag();

    if n == 0 {
        return Ok(());
    }

    if matches!(opts.cancel, CancelToken::None) {
        let ambient = current_ambient_cancel();
        if !matches!(ambient, CancelToken::None) {
            opts.cancel = ambient;
        }
    }

    if stop_on_cancel && opts.cancel.is_cancelled() {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        return Err(Cancelled);
    }

    match opts.priority {
        JobPriority::Interactive => {
            core.stats.interactive_jobs.fetch_add(1, Ordering::Relaxed);
        }
        JobPriority::Batch => {
            core.stats.batch_jobs.fetch_add(1, Ordering::Relaxed);
        }
    }

    let fast_lanes = core.fast_lanes();
    let eff_bg = core.eff_bg();
    let arbiter = core.arbiter();
    let batch_limits =
        (opts.priority == JobPriority::Batch).then(|| arbiter.batch_dispatch_limits(&core.policy));
    let arbiter_leased_batch = batch_limits.is_some_and(|l| l.lease_active);
    let reserved_super = batch_limits.map_or(0, |l| l.reserved_super_lanes);
    let fast_limit_for_job = batch_limits.map_or(fast_lanes, |l| l.fast_lane_cap.min(fast_lanes));

    let mut max_lanes = opts.max_lanes.unwrap_or(usize::MAX);
    if let Some(limits) = batch_limits
        && let Some(cap) = limits.effective_lane_cap(opts.fast_cores_only)
    {
        max_lanes = max_lanes.min(cap);
        arbiter.record_batch_lane_cap();
    }
    if let Some(cap) = current_lane_cap() {
        max_lanes = max_lanes.min(cap);
    }
    if is_in_parallel_scope() && !allow_budgeted_nesting {
        max_lanes = max_lanes.min(current_fission_budget().max(1));
    }

    let (driver_lane_id, driver_is_fast) = current_thread_lane_for(core);
    let caller_domain = core.lane_domain_id(driver_lane_id);

    let (allowed_domain, allowed_numa) = match opts.locality {
        LocalityPolicy::LocalDomain => (Some(caller_domain), None),
        LocalityPolicy::LocalNuma => (None, Some(core.fast_domains[caller_domain].numa_node)),
        LocalityPolicy::Auto | LocalityPolicy::AllDomains => (None, None),
    };

    match opts.locality {
        LocalityPolicy::LocalDomain => {
            opts.fast_cores_only = true;
            max_lanes = max_lanes.min(core.domain_fast_lanes(caller_domain));
        }
        LocalityPolicy::LocalNuma => {
            opts.fast_cores_only = true;
            max_lanes = max_lanes.min(core.numa_fast_lanes(caller_domain));
        }
        LocalityPolicy::Auto | LocalityPolicy::AllDomains => {}
    }

    let grain = opts.grain.max(1);
    let num_chunks = n.div_ceil(grain);

    if max_lanes <= 1 || num_chunks <= 1 || core.fast_wakers.is_empty() {
        return run_inline_serial_range_core(
            core,
            n,
            &opts,
            allow_budgeted_nesting,
            record_autotune,
            stop_on_cancel,
            abort_flag,
            &f,
        );
    }

    let Some(slot_idx) = core.acquire_slot(opts.priority) else {
        return run_inline_serial_range_core(
            core,
            n,
            &opts,
            allow_budgeted_nesting,
            record_autotune,
            stop_on_cancel,
            abort_flag,
            &f,
        );
    };

    let ecores_eligible = opts.priority == JobPriority::Batch
        && !opts.fast_cores_only
        && eff_bg > 0
        && max_lanes > fast_limit_for_job
        && num_chunks > fast_lanes
        && core.policy.should_use_ecores(n, opts.est_task_us)
        && (scheduler_opt.is_some() || core.ecore_wakers.iter().all(|w| w.thread.get().is_some()));

    let slots = match opts.priority {
        JobPriority::Interactive => &core.interactive_slots[..],
        JobPriority::Batch => &core.batch_slots[..],
    };
    let slot = &slots[slot_idx];

    unsafe fn range_trampoline<F: Fn(usize, usize, &mut TaskContext<'_>) + Sync>(
        arg: *const (),
        start: usize,
        end: usize,
        ctx: &mut TaskContext<'_>,
    ) {
        // SAFETY: `arg` points to caller's `&F` which stays live until `in_flight == 0`.
        let f = unsafe { &*arg.cast::<F>() };
        f(start, end, ctx);
    }

    let use_range_deques = n <= u32::MAX as usize;
    slot.use_range_deques
        .store(use_range_deques, Ordering::Relaxed);
    slot.active_nonempty_lanes.store(0, Ordering::Relaxed);
    slot.next_item.store(0, Ordering::Relaxed);
    slot.exhausted.store(false, Ordering::Relaxed);
    slot.stop.store(false, Ordering::Relaxed);

    let domain_allowed = |dom_idx: usize| -> bool {
        if let Some(req_dom) = allowed_domain
            && dom_idx != req_dom
        {
            return false;
        }
        if let Some(req_numa) = allowed_numa
            && core.fast_domains[dom_idx].numa_node != req_numa
        {
            return false;
        }
        true
    };

    if use_range_deques {
        let range_len = slot.lane_ranges.len();
        let clear_if_nonempty = |r: &AtomicU64| {
            let (cur, end) = unpack_range(r.load(Ordering::Relaxed));
            if cur < end {
                r.store(pack_range(0, 0), Ordering::Relaxed);
            }
        };

        // Under `LocalDomain` / `LocalNuma`, touch ONLY the allowed domain(s)' `lane_ranges` so
        // remote CCDs / NUMA nodes suffer zero Infinity Fabric cache-line reads or RFO writes.
        // Under `AllDomains`, test `cur < end` (not `!= 0`, since drained ranges hold `(e, e)`).
        if allowed_domain.is_none() && allowed_numa.is_none() {
            for r in &slot.lane_ranges[..] {
                clear_if_nonempty(r);
            }
        } else {
            if driver_is_fast && driver_lane_id < range_len {
                clear_if_nonempty(&slot.lane_ranges[driver_lane_id]);
            }
            for (dom_idx, dom) in core.fast_domains.iter().enumerate() {
                if !domain_allowed(dom_idx) {
                    continue;
                }
                let end_lane = dom.lane_end.min(range_len);
                for r in &slot.lane_ranges[dom.lane_start..end_lane] {
                    clear_if_nonempty(r);
                }
            }
        }

        let target_home_lanes = max_lanes.min(fast_limit_for_job).min(num_chunks).max(1);

        // Pass 1 (zero allocations): count eligible fast lanes in locality order.
        let mut eligible_count = 0usize;
        if driver_is_fast && driver_lane_id < range_len {
            eligible_count += 1;
        }
        for &dom_idx in &core.fast_domains[caller_domain].victim_domains[..] {
            if eligible_count >= target_home_lanes {
                break;
            }
            if !domain_allowed(dom_idx) {
                continue;
            }
            let dom = &core.fast_domains[dom_idx];
            let end_lane = dom.lane_end.min(range_len);
            for lane in dom.lane_start..end_lane {
                if eligible_count >= target_home_lanes {
                    break;
                }
                if lane == driver_lane_id && driver_is_fast {
                    continue;
                }
                if arbiter_leased_batch && lane > 0 && lane <= reserved_super {
                    continue;
                }
                eligible_count += 1;
            }
        }
        let eligible_count = eligible_count.max(1);

        // Pass 2 (zero allocations): assign deterministic contiguous home ranges across eligible
        // lanes starting in `caller_domain` (preserving L2/L3/NUMA affinity across barriers).
        let mut pos = 0usize;
        let mut initial_nonempty = 0usize;
        let assign = |lane: usize, pos: &mut usize, nonempty: &mut usize| {
            let chunk_lo = boundary(*pos, num_chunks, eligible_count);
            let chunk_hi = boundary(*pos + 1, num_chunks, eligible_count);
            let item_lo = (chunk_lo * grain).min(n) as u32;
            let item_hi = (chunk_hi * grain).min(n) as u32;
            slot.lane_ranges[lane].store(pack_range(item_lo, item_hi), Ordering::Relaxed);
            if item_lo < item_hi {
                *nonempty += 1;
            }
            *pos += 1;
        };

        if driver_is_fast && driver_lane_id < range_len {
            assign(driver_lane_id, &mut pos, &mut initial_nonempty);
        }
        for &dom_idx in &core.fast_domains[caller_domain].victim_domains[..] {
            if pos >= eligible_count {
                break;
            }
            if !domain_allowed(dom_idx) {
                continue;
            }
            let dom = &core.fast_domains[dom_idx];
            let end_lane = dom.lane_end.min(range_len);
            for lane in dom.lane_start..end_lane {
                if pos >= eligible_count {
                    break;
                }
                if lane == driver_lane_id && driver_is_fast {
                    continue;
                }
                if arbiter_leased_batch && lane > 0 && lane <= reserved_super {
                    continue;
                }
                assign(lane, &mut pos, &mut initial_nonempty);
            }
        }
        if pos == 0 {
            slot.lane_ranges[0].store(pack_range(0, n as u32), Ordering::Relaxed);
            initial_nonempty = 1;
        }
        slot.active_nonempty_lanes
            .store(initial_nonempty, Ordering::Relaxed);
    }

    if slot.has_panic.load(Ordering::Acquire) && slot.has_panic.swap(false, Ordering::AcqRel) {
        let mut guard = slot
            .panic_payload
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    slot.was_cancelled.store(false, Ordering::Relaxed);
    slot.allow_ecores.store(false, Ordering::Relaxed);
    slot.ecore_chunk_size.store(grain, Ordering::Relaxed);
    slot.ecore_tail_reserve
        .store(fast_lanes.saturating_mul(grain), Ordering::Relaxed);

    let pool_cap = if ecores_eligible {
        fast_limit_for_job + eff_bg
    } else {
        fast_limit_for_job
    };
    let active_outer_lanes = max_lanes.min(pool_cap).max(1);
    let child_lane_budget = if num_chunks >= active_outer_lanes {
        1
    } else {
        (active_outer_lanes / num_chunks).max(1)
    };

    let exec_ctx = current_execution_context();
    let effective_abort_flag =
        abort_flag.map_or_else(current_scoped_abort_flag, std::ptr::from_ref);

    // SAFETY: slot state is `SLOT_RESERVED` with `in_flight == 0`, so we have exclusive access.
    unsafe {
        *slot.payload.get() = JobPayload {
            func: Some(range_trampoline::<F>),
            arg: (&f as *const F).cast(),
            total_items: n,
            dynamic_tasks: false,
            grain,
            adaptive_grain,
            max_lanes,
            use_scratch_lanes: allow_budgeted_nesting,
            stop_on_cancel,
            child_lane_budget,
            allowed_domain,
            allowed_numa,
            scratch_req: opts.scratch_req,
            priority: opts.priority,
            cancel: opts.cancel.clone(),
            exec_ctx,
            abort_flag: effective_abort_flag,
        };
    }

    let bit = 1u64 << slot_idx;
    let cur_ctrl = slot.control.load(Ordering::Relaxed);
    let next_epoch = cur_ctrl.wrapping_add(EPOCH_ONE) & !((1u64 << EPOCH_SHIFT) - 1);
    slot.control
        .store(next_epoch | SLOT_ACTIVE, Ordering::Release);

    match opts.priority {
        JobPriority::Interactive => {
            core.interactive_mask.fetch_or(bit, Ordering::SeqCst);
        }
        JobPriority::Batch => {
            core.batch_mask.fetch_or(bit, Ordering::SeqCst);
        }
    }

    let _trace_dispatch = cauldrun_core::trace::TraceSpan::enter(
        cauldrun_core::trace::TraceEventKind::Dispatch,
        u32::from(opts.priority == JobPriority::Interactive),
        n as u64,
    );

    let mut guard = SlotGuard {
        core,
        slot,
        slot_idx,
        priority: opts.priority,
        use_ecores: false,
        released: false,
    };

    let fast_needed = num_chunks
        .saturating_sub(1)
        .min(max_lanes.saturating_sub(1))
        .min(fast_limit_for_job.saturating_sub(1));
    let min_waker = if arbiter_leased_batch {
        reserved_super
    } else {
        0
    };
    core.wake_fast_workers_locality(
        caller_domain,
        min_waker,
        fast_needed,
        allowed_domain,
        allowed_numa,
    );

    let mut ecore_gate = ecores_eligible.then(|| {
        let amortize_us = if core.policy.ecore_min_task_us < 100 {
            core.policy.ecore_min_task_us
        } else {
            core.policy.ecore_min_task_us.saturating_mul(2)
        };
        let eff_needed = num_chunks
            .saturating_sub(fast_limit_for_job)
            .min(max_lanes.saturating_sub(fast_limit_for_job));

        DeferredEcoreGate {
            scheduler_opt,
            slot_bit: bit,
            total_items: n,
            base_grain: grain,
            fast_lanes,
            fast_limit_for_job,
            eff_needed,
            adaptive_grain,
            amortize_us,
            probe_ns: 0,
            probe_items: 0,
            decided: false,
        }
    });

    let _scheduler_scope = CurrentSchedulerGuard::enter_driver(core);
    let min_driver_bytes = if allow_budgeted_nesting && opts.scratch_req.size_bytes() == 0 {
        0
    } else {
        core.policy.worker_arena_bytes
    };
    let mut driver_slot_ns = 0u64;
    let mut driver_slot_items = 0u64;

    with_driver_arena(min_driver_bytes, opts.scratch_req, |arena| {
        let mut driver_items = 0u64;
        let mut drive_spins = 0u32;

        loop {
            if stop_on_cancel && opts.cancel.is_cancelled() {
                slot.was_cancelled.store(true, Ordering::Release);
                slot.stop.store(true, Ordering::Release);
                break;
            }

            if !allow_budgeted_nesting
                && driver_is_fast
                && opts.priority == JobPriority::Batch
                && core.interactive_mask.load(Ordering::Acquire) != 0
            {
                let helped = core.try_run_interactive_task(driver_lane_id, arena);
                if helped > 0 {
                    driver_items += helped as u64;
                    drive_spins = 0;
                    continue;
                }
            }

            let (worked, items) = slot.try_drain_driver(
                core,
                driver_lane_id,
                driver_is_fast,
                arena,
                record_autotune.then_some(&mut driver_slot_ns),
                ecore_gate.as_mut(),
            );
            if worked {
                driver_items += items as u64;
                driver_slot_items += items as u64;
                drive_spins = 0;
                continue;
            }

            let done = if use_range_deques {
                slot.exhausted.load(Ordering::Acquire) || slot.stop.load(Ordering::Acquire)
            } else {
                slot.next_item.load(Ordering::Acquire) >= n || slot.stop.load(Ordering::Acquire)
            };
            if done {
                break;
            }

            if stop_on_cancel && opts.cancel.is_cancelled() {
                slot.was_cancelled.store(true, Ordering::Release);
                slot.stop.store(true, Ordering::Release);
                break;
            }

            if drive_spins < 256 {
                std::hint::spin_loop();
                drive_spins += 1;
            } else {
                thread::yield_now();
            }
        }

        let mut spins = 0u32;
        while slot.in_flight_count() > 0 {
            if !allow_budgeted_nesting
                && driver_is_fast
                && opts.priority == JobPriority::Batch
                && core.interactive_mask.load(Ordering::Acquire) != 0
            {
                let helped = core.try_run_interactive_task(driver_lane_id, arena);
                if helped > 0 {
                    driver_items += helped as u64;
                    spins = 0;
                    continue;
                }
            }

            if spins < DRIVER_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                slot.park_if_in_flight();
                spins = 0;
            }
        }

        if driver_items > 0 {
            if driver_is_fast {
                core.stats
                    .fast_tasks
                    .fetch_add(driver_items, Ordering::Relaxed);
            } else {
                core.stats
                    .ecore_tasks
                    .fetch_add(driver_items, Ordering::Relaxed);
            }
        }
    });

    let (slot_cancelled, panic_err) = guard.release_and_collect();
    drop(guard);
    let cancelled = stop_on_cancel && (slot_cancelled || opts.cancel.is_cancelled());

    if let Some(payload) = panic_err {
        resume_unwind(payload);
    }
    if cancelled {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        return Err(Cancelled);
    }
    if record_autotune {
        report_autotune_sample(driver_slot_ns, driver_slot_items);
    }
    Ok(())
}

pub(super) fn par_for_each_fission_core<F>(
    core: &Arc<SchedulerCore>,
    n: usize,
    opts: DispatchOptions,
    f: F,
) where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    let priority = opts.priority;
    with_ambient_context(priority, CancelToken::None, || {
        par_for_each_core(
            core,
            None,
            n,
            opts.with_cancel(CancelToken::None),
            true,
            false,
            f,
        )
    })
    .expect("non-cancellable Executor fission dispatch cannot be cancelled");
}
