//! Scoped heterogeneous parallel tasks ([`Scope`]) supporting borrowing non-`'static` stack
//! references across [`WorkScheduler`] persistent workers with automatic priority/cancellation
//! inheritance and panic-safe join-before-unwind guarantees.
#![deny(unsafe_op_in_unsafe_fn)]

use super::WorkScheduler;
use super::autotune::LocalityPolicy;
use super::context::{
    CancelToken, DispatchOptions, JobPriority, TaskContext, current_ambient_cancel,
    current_fission_budget, current_lane_cap, is_in_parallel_scope, with_ambient_context,
    with_driver_arena,
};
use super::deque::{EPOCH_ONE, EPOCH_SHIFT, JobPayload, JobSlot, SLOT_ACTIVE, SlotGuard};
use super::worker::{CurrentSchedulerGuard, SchedulerCore, current_thread_lane_for};
use cauldrun_core::MemStack;
use std::any::Any;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

type BoxedScopeTask<'scope> = Box<dyn FnOnce(&mut TaskContext<'_>) + Send + 'scope>;
type StaticScopeTask = Box<dyn FnOnce(&mut TaskContext<'_>) + Send + 'static>;

/// Spin limit for the scope driver thread before parking on `driver_waiter`.
const SCOPE_DRIVER_SPIN_LIMIT: u32 = 4096;

struct ScopeState {
    queue: Mutex<VecDeque<StaticScopeTask>>,
    remaining: AtomicUsize,
    effective_cancel: CancelToken,
    priority: JobPriority,
    inline_panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl ScopeState {
    fn new(priority: JobPriority, effective_cancel: CancelToken) -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            remaining: AtomicUsize::new(0),
            effective_cancel,
            priority,
            inline_panic: Mutex::new(None),
        }
    }

    fn queue_is_empty(&self) -> bool {
        self.queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
    }
}

struct RemainingGuard<'a>(&'a AtomicUsize);

impl Drop for RemainingGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Active parallel scope created by [`WorkScheduler::scope`] or
/// [`WorkScheduler::scope_with_options`].
///
/// Spawned tasks may borrow stack data outliving `'env` (`'env: 'scope`), inherit the scope's
/// [`JobPriority`] and [`CancelToken`], and may recursively call [`Scope::spawn`] on `&Scope`.
/// All spawned tasks are guaranteed to finish before [`WorkScheduler::scope`] returns or unwinds.
pub struct Scope<'scope, 'env: 'scope> {
    core: &'scope Arc<SchedulerCore>,
    state: &'scope ScopeState,
    slot: Option<&'scope JobSlot>,
    caller_domain: usize,
    min_waker: usize,
    allowed_domain: Option<usize>,
    allowed_numa: Option<usize>,
    scratch_req: cauldrun_core::StackReq,
    _scope: PhantomData<fn(&'scope ()) -> &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}

// SAFETY: Every field on `Scope` is a shared reference to `Sync` state or `Copy` metadata.
unsafe impl<'scope, 'env: 'scope> Sync for Scope<'scope, 'env> {}

impl<'scope, 'env: 'scope> Scope<'scope, 'env> {
    /// Queue a heterogeneous task borrowing `'env` stack data for parallel execution on
    /// [`WorkScheduler`]'s persistent worker pool.
    ///
    /// Tasks inherit the scope's [`JobPriority`] and [`CancelToken`] (accessible via both
    /// `ctx.is_cancelled()` and [`crate::is_ambient_cancelled`]). When the scope runs serially
    /// (e.g., under `with_lane_cap(1)` or slot saturation), the task executes inline immediately.
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce(&mut TaskContext<'_>) + Send + 'scope,
    {
        if let Some(slot) = self.slot {
            if slot.stop.load(Ordering::Acquire) {
                return;
            }

            let boxed: BoxedScopeTask<'scope> = Box::new(f);

            // SAFETY: `WorkScheduler::scope_with_options` joins all workers (`in_flight == 0`)
            // and drops `ScopeState::queue` before returning or unwinding out of `'scope`, so
            // no borrowed `'env` reference can outlive the caller's stack frame.
            let erased: StaticScopeTask =
                unsafe { std::mem::transmute::<BoxedScopeTask<'scope>, StaticScopeTask>(boxed) };

            self.state.remaining.fetch_add(1, Ordering::AcqRel);
            {
                let mut guard = self
                    .state
                    .queue
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.push_back(erased);
            }

            slot.published_items.fetch_add(1, Ordering::SeqCst);
            slot.exhausted.store(false, Ordering::SeqCst);

            self.core.wake_fast_workers_locality(
                self.caller_domain,
                self.min_waker,
                1,
                self.allowed_domain,
                self.allowed_numa,
            );
            slot.wake_driver_if_waiting();
            return;
        }

        // Inline serial fallback when `max_lanes <= 1` or all slots are saturated.
        let min_bytes = if is_in_parallel_scope() && self.scratch_req.size_bytes() == 0 {
            0
        } else {
            self.core.policy.worker_arena_bytes
        };

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            with_ambient_context(
                self.state.priority,
                self.state.effective_cancel.clone(),
                || {
                    with_driver_arena(min_bytes, self.scratch_req, |arena| {
                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &self.state.effective_cancel,
                        };
                        f(&mut ctx);
                        self.core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                    });
                },
            );
        }));

        if let Err(payload) = outcome {
            let mut guard = self
                .state
                .inline_panic
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.is_none() {
                *guard = Some(payload);
            }
        }
    }

    /// Priority lane inherited by tasks spawned in this scope.
    #[inline]
    pub fn priority(&self) -> JobPriority {
        self.state.priority
    }

    /// Borrow the cooperative [`CancelToken`] inherited by tasks in this scope.
    #[inline]
    pub fn cancel_token(&self) -> &CancelToken {
        &self.state.effective_cancel
    }

    /// Check whether this scope's [`CancelToken`] has been triggered.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.state.effective_cancel.is_cancelled()
    }
}

unsafe fn scope_trampoline(arg: *const (), _start: usize, _end: usize, ctx: &mut TaskContext<'_>) {
    // SAFETY: `arg` points to `ScopeState`, which lives until `SlotGuard` drains `in_flight == 0`.
    let state = unsafe { &*arg.cast::<ScopeState>() };

    let task = {
        let mut guard = state
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.pop_front()
    };

    let Some(task) = task else {
        return;
    };

    let _remaining_guard = RemainingGuard(&state.remaining);

    let mut sub_ctx = TaskContext {
        stack: ctx.stack,
        lane_id: ctx.lane_id,
        is_fast_core: ctx.is_fast_core,
        cancel: &state.effective_cancel,
    };

    if matches!(state.effective_cancel, CancelToken::None) {
        task(&mut sub_ctx);
    } else {
        with_ambient_context(state.priority, state.effective_cancel.clone(), || {
            task(&mut sub_ctx);
        });
    }
}

impl WorkScheduler {
    /// Execute heterogeneous scoped parallel tasks borrowing non-`'static` stack references.
    ///
    /// Inherits the calling thread's ambient [`JobPriority`] (defaulting to
    /// [`JobPriority::Batch`] on `FastPool`) and ambient [`CancelToken`]. All tasks spawned
    /// on [`Scope`] finish before `scope` returns or unwinds. If `f` or any spawned task panics,
    /// all running workers drain before the panic resumes on the calling thread.
    pub fn scope<'env, R>(
        &self,
        f: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
    ) -> R {
        self.scope_with_options(DispatchOptions::from_ambient_fast(), f)
    }

    /// Execute heterogeneous scoped parallel tasks with explicit [`DispatchOptions`].
    ///
    /// Spawned tasks run on this scheduler's persistent worker pool, respecting priority,
    /// cancellation inheritance, locality, lane caps, and nested lane budgets.
    pub fn scope_with_options<'env, R>(
        &self,
        mut opts: DispatchOptions,
        f: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
    ) -> R {
        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };

        let fast_lanes = self.core.fast_lanes();
        let arbiter = self.core.arbiter();
        let batch_limits = (opts.priority == JobPriority::Batch)
            .then(|| arbiter.batch_dispatch_limits(&self.core.policy));
        let arbiter_leased_batch = batch_limits.is_some_and(|l| l.lease_active);
        let reserved_super = batch_limits.map_or(0, |l| l.reserved_super_lanes);
        let fast_limit = batch_limits.map_or(fast_lanes, |l| l.fast_lane_cap.min(fast_lanes));

        let mut max_lanes = opts.max_lanes.unwrap_or(usize::MAX).min(fast_limit);
        if let Some(limits) = batch_limits
            && let Some(cap) = limits.effective_lane_cap(true)
        {
            max_lanes = max_lanes.min(cap);
            arbiter.record_batch_lane_cap();
        }
        if let Some(cap) = current_lane_cap() {
            max_lanes = max_lanes.min(cap);
        }
        if is_in_parallel_scope() {
            max_lanes = max_lanes.min(current_fission_budget().max(1));
        }

        let (driver_lane_id, driver_is_fast) = current_thread_lane_for(&self.core);
        let caller_domain = self.core.lane_domain_id(driver_lane_id);

        let (allowed_domain, allowed_numa) = match opts.locality {
            LocalityPolicy::LocalDomain => (Some(caller_domain), None),
            LocalityPolicy::LocalNuma => {
                (None, Some(self.core.fast_domains[caller_domain].numa_node))
            }
            LocalityPolicy::Auto | LocalityPolicy::AllDomains => (None, None),
        };

        match opts.locality {
            LocalityPolicy::LocalDomain => {
                opts.fast_cores_only = true;
                max_lanes = max_lanes.min(self.core.domain_fast_lanes(caller_domain));
            }
            LocalityPolicy::LocalNuma => {
                opts.fast_cores_only = true;
                max_lanes = max_lanes.min(self.core.numa_fast_lanes(caller_domain));
            }
            LocalityPolicy::Auto | LocalityPolicy::AllDomains => {}
        }

        let state = ScopeState::new(opts.priority, effective_cancel.clone());
        let min_waker = if arbiter_leased_batch {
            reserved_super
        } else {
            0
        };

        let acquired_slot = if max_lanes > 1 && !self.core.fast_wakers.is_empty() {
            self.core.acquire_slot(opts.priority)
        } else {
            None
        };

        let Some(slot_idx) = acquired_slot else {
            // Serial inline execution path (single lane or slot table full).
            let scope = Scope {
                core: &self.core,
                state: &state,
                slot: None,
                caller_domain,
                min_waker,
                allowed_domain,
                allowed_numa,
                scratch_req: opts.scratch_req,
                _scope: PhantomData,
                _env: PhantomData,
            };

            let body_res = with_ambient_context(opts.priority, effective_cancel, || {
                catch_unwind(AssertUnwindSafe(|| f(&scope)))
            });

            let inline_panic = state
                .inline_panic
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            return match (body_res, inline_panic) {
                (Err(p), _) | (Ok(_), Some(p)) => resume_unwind(p),
                (Ok(ret), None) => ret,
            };
        };

        match opts.priority {
            JobPriority::Interactive => {
                self.core
                    .stats
                    .interactive_jobs
                    .fetch_add(1, Ordering::Relaxed);
            }
            JobPriority::Batch => {
                self.core.stats.batch_jobs.fetch_add(1, Ordering::Relaxed);
            }
        }

        let slots = match opts.priority {
            JobPriority::Interactive => &self.core.interactive_slots[..],
            JobPriority::Batch => &self.core.batch_slots[..],
        };
        let slot = &slots[slot_idx];

        slot.use_range_deques.store(false, Ordering::Relaxed);
        slot.active_nonempty_lanes.store(0, Ordering::Relaxed);
        slot.next_item.store(0, Ordering::Relaxed);
        slot.published_items.store(0, Ordering::Relaxed);
        slot.exhausted.store(true, Ordering::Relaxed);
        slot.stop.store(false, Ordering::Relaxed);
        slot.was_cancelled.store(false, Ordering::Relaxed);
        slot.allow_ecores.store(false, Ordering::Relaxed);

        if slot.has_panic.load(Ordering::Acquire) && slot.has_panic.swap(false, Ordering::AcqRel) {
            let mut guard = slot
                .panic_payload
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = None;
        }

        // SAFETY: slot state is `SLOT_RESERVED` with `in_flight == 0`, so we have exclusive access.
        unsafe {
            *slot.payload.get() = JobPayload {
                func: Some(scope_trampoline),
                arg: (&state as *const ScopeState).cast(),
                total_items: usize::MAX,
                dynamic_tasks: true,
                grain: 1,
                adaptive_grain: false,
                max_lanes,
                use_scratch_lanes: false,
                stop_on_cancel: false,
                child_lane_budget: 1,
                allowed_domain,
                allowed_numa,
                scratch_req: opts.scratch_req,
                priority: opts.priority,
                cancel: CancelToken::None,
            };
        }

        let bit = 1u64 << slot_idx;
        let cur_ctrl = slot.control.load(Ordering::Relaxed);
        let next_epoch = cur_ctrl.wrapping_add(EPOCH_ONE) & !((1u64 << EPOCH_SHIFT) - 1);
        slot.control
            .store(next_epoch | SLOT_ACTIVE, Ordering::Release);

        match opts.priority {
            JobPriority::Interactive => {
                self.core.interactive_mask.fetch_or(bit, Ordering::SeqCst);
            }
            JobPriority::Batch => {
                self.core.batch_mask.fetch_or(bit, Ordering::SeqCst);
            }
        }

        let mut guard = SlotGuard {
            core: &self.core,
            slot,
            slot_idx,
            priority: opts.priority,
            use_ecores: false,
            released: false,
        };

        let _scheduler_scope = CurrentSchedulerGuard::enter_driver(&self.core);

        let scope = Scope {
            core: &self.core,
            state: &state,
            slot: Some(slot),
            caller_domain,
            min_waker,
            allowed_domain,
            allowed_numa,
            scratch_req: opts.scratch_req,
            _scope: PhantomData,
            _env: PhantomData,
        };

        let body_res = with_ambient_context(opts.priority, effective_cancel, || {
            catch_unwind(AssertUnwindSafe(|| f(&scope)))
        });

        if body_res.is_err() {
            // Stop unstarted tasks while `SlotGuard` waits for all in-flight workers to exit.
            slot.stop.store(true, Ordering::Release);
        } else {
            let min_driver_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.core.policy.worker_arena_bytes
            };

            with_driver_arena(min_driver_bytes, opts.scratch_req, |arena| {
                let mut driver_items = 0u64;
                let mut spins = 0u32;

                while state.remaining.load(Ordering::Acquire) > 0
                    && !slot.stop.load(Ordering::Acquire)
                {
                    let (worked, items) = slot.try_drain_driver(
                        &self.core,
                        driver_lane_id,
                        driver_is_fast,
                        arena,
                        None,
                        None,
                    );
                    if worked {
                        driver_items += items as u64;
                        spins = 0;
                        continue;
                    }

                    if state.remaining.load(Ordering::Acquire) == 0
                        || slot.stop.load(Ordering::Acquire)
                    {
                        break;
                    }

                    if !state.queue_is_empty() {
                        slot.exhausted.store(false, Ordering::Release);
                        continue;
                    }

                    if spins < SCOPE_DRIVER_SPIN_LIMIT {
                        std::hint::spin_loop();
                        spins += 1;
                    } else if slot.in_flight_count() > 0 {
                        slot.park_if_in_flight();
                        spins = 0;
                    } else {
                        thread::yield_now();
                        spins = 0;
                    }
                }

                if driver_items > 0 {
                    if driver_is_fast {
                        self.core
                            .stats
                            .fast_tasks
                            .fetch_add(driver_items, Ordering::Relaxed);
                    } else {
                        self.core
                            .stats
                            .ecore_tasks
                            .fetch_add(driver_items, Ordering::Relaxed);
                    }
                }
            });
        }

        // Wait for every worker to leave `scope_trampoline` before dropping `ScopeState` and `'env`.
        let (_, worker_panic) = guard.release_and_collect();
        drop(guard);
        drop(state);

        match (body_res, worker_panic) {
            (Err(p), _) | (Ok(_), Some(p)) => resume_unwind(p),
            (Ok(ret), None) => ret,
        }
    }
}
