//! Fluent Rayon/Cilk-inspired [`Dispatch`] builder over [`WorkScheduler`].
//!
//! Composes priority, cancellation, grain size, serial cutoffs, per-lane reusable state,
//! fallible mutable slice traversal, deterministic ordered reductions, and heterogeneous
//! fork-join (`join` / `try_join`) on top of the single persistent [`WorkScheduler`] pool
//! without `ParallelIterator` trait overhead or non-deterministic floating-point splits.
#![deny(unsafe_op_in_unsafe_fn)]

use super::autotune::{
    ActiveAutoTuneSlot, AutoTuneInput, LocalityPolicy, decide_autotune, location_key,
    pop_autotune_scope, push_autotune_scope,
};
use super::context::{
    CachePadded, CancelToken, Cancelled, DispatchOptions, JobPriority, TaskContext,
    current_ambient_cancel, is_in_parallel_scope, with_ambient_context, with_driver_arena,
    with_fission_budget, with_scoped_abort, with_scoped_abort_chunk,
};
use super::deque::par_for_each_range_core;
use super::worker::current_thread_lane_for;
use super::{SyncMutPtr, WorkScheduler};
use cauldrun_core::{MemStack, StackReq};
use std::cell::UnsafeCell;
use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

mod sealed {
    pub trait Sealed {}
}

/// Marker indicating no automatic cancellation-to-error conversion is attached to a [`Dispatch`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoCancel;

/// Wrapper holding a closure that maps cooperative cancellation into a caller error type `E`.
#[derive(Clone, Copy, Debug)]
pub struct MapCancel<F>(pub(super) F);

impl sealed::Sealed for NoCancel {}
impl<F> sealed::Sealed for MapCancel<F> {}

/// Sealed cancellation-mapping policy used by [`Dispatch`] and [`LaneDispatch`] fallible methods.
pub trait CancelPolicy<E>: sealed::Sealed + Sync {
    /// True when this policy converts observed [`CancelToken`] signals into `Err(E)`.
    const MAPS_CANCEL: bool;

    /// Construct the mapped cancellation error, or `None` for [`NoCancel`].
    fn make_cancel_err(&self) -> Option<E>;
}

impl<E> CancelPolicy<E> for NoCancel {
    const MAPS_CANCEL: bool = false;

    #[inline]
    fn make_cancel_err(&self) -> Option<E> {
        None
    }
}

impl<E, F> CancelPolicy<E> for MapCancel<F>
where
    F: Fn() -> E + Sync,
{
    const MAPS_CANCEL: bool = true;

    #[inline]
    fn make_cancel_err(&self) -> Option<E> {
        Some((self.0)())
    }
}

/// Fluent parallel job builder borrowing a [`WorkScheduler`].
///
/// Construct via [`WorkScheduler::dispatch`], [`WorkScheduler::interactive`],
/// [`WorkScheduler::batch`], [`WorkScheduler::ambient_fast`], [`WorkScheduler::ambient_batch`],
/// or the self-tuning [`WorkScheduler::auto`] / [`WorkScheduler::batch_auto`] /
/// [`WorkScheduler::ambient_batch_auto`].
#[derive(Clone, Debug)]
pub struct Dispatch<'s, C = NoCancel> {
    scheduler: &'s WorkScheduler,
    opts: DispatchOptions,
    min_len: usize,
    force_serial: bool,
    locality: LocalityPolicy,
    explicit_grain: bool,
    explicit_max_lanes: bool,
    explicit_est_us: bool,
    auto_tune_site: Option<usize>,
    cancel_policy: C,
}

struct AutoTuneTimer<'s> {
    scheduler: &'s WorkScheduler,
    site_key: usize,
    items: usize,
    started: Option<Instant>,
    prev_scope: Option<ActiveAutoTuneSlot>,
}

impl<'s> AutoTuneTimer<'s> {
    #[inline]
    fn start(scheduler: &'s WorkScheduler, site_key: Option<usize>, items: usize) -> Self {
        match site_key {
            Some(key) if items > 0 => Self {
                scheduler,
                site_key: key,
                items,
                started: Some(Instant::now()),
                prev_scope: Some(push_autotune_scope()),
            },
            _ => Self {
                scheduler,
                site_key: 0,
                items: 0,
                started: None,
                prev_scope: None,
            },
        }
    }

    #[inline]
    fn finish_ok(mut self) {
        let Some(prev) = self.prev_scope.take() else {
            return;
        };

        let cur = pop_autotune_scope(prev);
        if cur.handled_by_core {
            if let Some(quot) = cur.work_ns.checked_div(cur.work_items) {
                self.scheduler
                    .core
                    .autotune
                    .record(self.site_key, quot.max(1));
            }
        } else if let Some(t0) = self.started {
            let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let ns_per_item = (elapsed_ns / (self.items as u64).max(1)).max(1);
            self.scheduler
                .core
                .autotune
                .record(self.site_key, ns_per_item);
        }
    }
}

impl Drop for AutoTuneTimer<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(prev) = self.prev_scope.take() {
            let _ = pop_autotune_scope(prev);
        }
    }
}

/// Fluent parallel job builder carrying a lazy per-lane state initializer (`Init`).
///
/// Created by [`Dispatch::with_lane_state`]. Automatically bypasses per-lane `Mutex`
/// allocation and job-slot synchronization whenever execution runs serially.
#[derive(Clone, Debug)]
pub struct LaneDispatch<'s, Init, C = NoCancel> {
    dispatch: Dispatch<'s, C>,
    init_lane: Init,
}

impl<'s> Dispatch<'s, NoCancel> {
    #[inline]
    pub(super) fn new(scheduler: &'s WorkScheduler, opts: DispatchOptions) -> Self {
        let explicit_est_us = opts.est_task_us > 0;
        let explicit_max_lanes = opts.max_lanes.is_some();
        Self {
            scheduler,
            opts,
            min_len: 2,
            force_serial: false,
            locality: LocalityPolicy::Auto,
            explicit_grain: false,
            explicit_max_lanes,
            explicit_est_us,
            auto_tune_site: None,
            cancel_policy: NoCancel,
        }
    }

    #[inline]
    pub(super) fn new_auto_tuned(
        scheduler: &'s WorkScheduler,
        opts: DispatchOptions,
        caller: &'static Location<'static>,
    ) -> Self {
        Self {
            scheduler,
            opts,
            min_len: 2,
            force_serial: false,
            locality: LocalityPolicy::Auto,
            explicit_grain: false,
            explicit_max_lanes: false,
            explicit_est_us: false,
            auto_tune_site: Some(location_key(caller)),
            cancel_policy: NoCancel,
        }
    }
}

impl<'s, C> Dispatch<'s, C> {
    /// Set how many work items each steal claims at once (`>= 1`).
    #[must_use]
    #[inline]
    pub fn grain(mut self, grain: usize) -> Self {
        self.opts.grain = grain.max(1);
        self.explicit_grain = true;
        self
    }

    /// Cap concurrent execution lanes, including the calling driver thread (`>= 1`).
    #[must_use]
    #[inline]
    pub fn max_lanes(mut self, max_lanes: usize) -> Self {
        self.opts.max_lanes = Some(max_lanes.max(1));
        self.explicit_max_lanes = true;
        self
    }

    /// Dynamically cap concurrency for this dispatch against `budget`, reserving
    /// `granted_lanes * per_lane_bytes` for the lifetime of the returned
    /// [`cauldrun_core::MemoryReservation`].
    ///
    /// If the full lane pool exceeds `budget`, concurrency scales down smoothly (for example from
    /// `12` lanes to `4`) so parallel sweeps avoid OS OOM kills. Returns
    /// [`cauldrun_core::MemoryBudgetExceeded`] cleanly before launching any worker if even `1`
    /// lane cannot fit.
    ///
    /// # Errors
    ///
    /// Returns [`cauldrun_core::MemoryBudgetExceeded`] if `per_lane_bytes` exceeds the budget's
    /// remaining available bytes.
    pub fn cap_lanes_for_budget<'b>(
        mut self,
        budget: &'b cauldrun_core::MemoryBudget,
        per_lane_bytes: u64,
    ) -> Result<(Self, cauldrun_core::MemoryReservation<'b>), cauldrun_core::MemoryBudgetExceeded>
    {
        let requested = if self.force_serial {
            1
        } else {
            let pool_lanes =
                if self.opts.fast_cores_only || self.opts.priority == JobPriority::Interactive {
                    self.scheduler.effective_fast_lanes()
                } else {
                    self.scheduler.effective_total_lanes()
                };

            self.opts
                .max_lanes
                .map_or(pool_lanes, |m| m.min(pool_lanes))
                .max(1)
        };

        let (granted, reservation) = budget.try_reserve_lanes(requested, per_lane_bytes)?;
        self.opts.max_lanes = Some(granted);
        self.explicit_max_lanes = true;

        Ok((self, reservation))
    }

    /// Restrict execution to `FastPool` cores (`Super + Performance`), never waking E-cores.
    #[must_use]
    #[inline]
    pub fn fast_only(mut self) -> Self {
        self.opts.fast_cores_only = true;
        self
    }

    /// Configure cache/NUMA locality placement (`Auto`, `LocalDomain`, `LocalNuma`, `AllDomains`).
    #[must_use]
    #[inline]
    pub fn locality(mut self, locality: LocalityPolicy) -> Self {
        self.locality = locality;
        self
    }

    /// Enable lock-free per-call-site EWMA auto-tuning for serial cutoff, grain, E-core cost
    /// estimation, and domain/NUMA locality fan-out.
    #[must_use]
    #[inline]
    #[track_caller]
    pub fn auto_tune(mut self) -> Self {
        self.auto_tune_site = Some(location_key(Location::caller()));
        self
    }

    /// Force inline serial execution when `force_serial` is `true` (e.g., `serial_if(!parallel)`).
    #[must_use]
    #[inline]
    pub fn serial_if(mut self, force_serial: bool) -> Self {
        self.force_serial |= force_serial;
        self
    }

    /// Run inline serially whenever the input length is strictly below `min_len`.
    #[must_use]
    #[inline]
    pub fn min_len(mut self, min_len: usize) -> Self {
        self.min_len = min_len;
        self
    }

    /// Attach an explicit cooperative [`CancelToken`] (overriding any ambient token).
    #[must_use]
    #[inline]
    pub fn cancel(mut self, cancel: CancelToken) -> Self {
        self.opts.cancel = cancel;
        self
    }

    /// Ensure at least `req` scratch space on each worker's [`TaskContext::stack`].
    #[must_use]
    #[inline]
    pub fn scratch(mut self, req: StackReq) -> Self {
        self.opts.scratch_req = req;
        self
    }

    /// Map cooperative cancellation observed before or during a fallible `try_*` dispatch into
    /// a caller error produced by `make_err`.
    #[must_use]
    #[inline]
    pub fn on_cancel<F>(self, make_err: F) -> Dispatch<'s, MapCancel<F>> {
        Dispatch {
            scheduler: self.scheduler,
            opts: self.opts,
            min_len: self.min_len,
            force_serial: self.force_serial,
            locality: self.locality,
            explicit_grain: self.explicit_grain,
            explicit_max_lanes: self.explicit_max_lanes,
            explicit_est_us: self.explicit_est_us,
            auto_tune_site: self.auto_tune_site,
            cancel_policy: MapCancel(make_err),
        }
    }

    /// Attach a lazy reusable per-lane state initializer for fallible parallel loops.
    #[must_use]
    #[inline]
    pub fn with_lane_state<Init>(self, init_lane: Init) -> LaneDispatch<'s, Init, C> {
        LaneDispatch {
            dispatch: self,
            init_lane,
        }
    }

    #[inline]
    fn resolve_opts(&self, item_count: usize) -> DispatchOptions {
        let mut opts = self.opts.clone();

        if self.force_serial || item_count < self.min_len {
            opts.max_lanes = Some(1);
            return opts;
        }

        let (driver_lane, _) = current_thread_lane_for(&self.scheduler.core);
        let caller_domain = self.scheduler.core.lane_domain_id(driver_lane);
        let local_domain_lanes = self.scheduler.core.domain_fast_lanes(caller_domain);
        let local_numa_lanes = self.scheduler.core.numa_fast_lanes(caller_domain);

        opts.locality = self.locality;
        match self.locality {
            LocalityPolicy::LocalDomain => {
                opts.fast_cores_only = true;
                opts.max_lanes = Some(
                    opts.max_lanes
                        .map_or(local_domain_lanes, |m| m.min(local_domain_lanes)),
                );
            }
            LocalityPolicy::LocalNuma => {
                opts.fast_cores_only = true;
                opts.max_lanes = Some(
                    opts.max_lanes
                        .map_or(local_numa_lanes, |m| m.min(local_numa_lanes)),
                );
            }
            LocalityPolicy::Auto | LocalityPolicy::AllDomains => {}
        }

        let pool_lanes = if opts.fast_cores_only || opts.priority == JobPriority::Interactive {
            self.scheduler.effective_fast_lanes()
        } else {
            self.scheduler.effective_total_lanes()
        };

        if let Some(site_key) = self.auto_tune_site {
            if let Some((_, ewma_ns)) = self.scheduler.core.autotune.lookup(site_key) {
                let decision = decide_autotune(AutoTuneInput {
                    ewma_ns,
                    n: item_count,
                    num_domains: self.scheduler.core.fast_domains.len(),
                    local_domain_lanes,
                    local_numa_lanes,
                    total_eligible_lanes: pool_lanes,
                    explicit_grain: self.explicit_grain,
                    explicit_max_lanes: self.explicit_max_lanes,
                    locality: self.locality,
                });

                if decision.force_serial {
                    opts.max_lanes = Some(1);
                    return opts;
                }

                if let Some(g) = decision.grain {
                    opts.grain = g;
                }
                if let Some(m) = decision.max_lanes {
                    opts.max_lanes = Some(opts.max_lanes.map_or(m, |cur| cur.min(m)));
                }
                if let Some(loc) = decision.locality_override {
                    opts.locality = loc;
                    opts.fast_cores_only = true;
                }
                if let Some(us) = decision.est_task_us
                    && !self.explicit_est_us
                {
                    opts.est_task_us = us;
                }
            } else if !self.explicit_grain && item_count >= pool_lanes.saturating_mul(8).max(8) {
                opts.grain = (item_count / pool_lanes.saturating_mul(8).max(1)).clamp(1, 64);
            }
        }

        opts
    }

    #[inline]
    fn uses_adaptive_grain(&self) -> bool {
        !self.explicit_grain && self.auto_tune_site.is_none()
    }

    #[inline]
    fn effective_cancel(&self) -> CancelToken {
        if matches!(self.opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            self.opts.cancel.clone()
        }
    }

    /// Run `f(index, &mut ctx)` across `0..n`, stopping early on first error or cancellation
    /// and returning the canonical lowest-index `Err(E)`.
    ///
    /// Performs zero heap allocations on the success (`Ok(())`) path in steady state.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` produced by `f`, or the mapped cancellation error when
    /// [`Self::on_cancel`] is attached and the active [`CancelToken`] triggers.
    pub fn try_for_each_index<E, F>(self, n: usize, f: F) -> Result<(), E>
    where
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        if n == 0 {
            return Ok(());
        }

        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.resolve_opts(n);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, n);

        if self.scheduler.should_run_lanes_serially(n, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(self
                                .cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        f(i, &mut ctx)?;

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);
                    }

                    Ok(())
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }
            return res;
        }

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let has_err = AtomicBool::new(false);
        let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
        let inner_opts = DispatchOptions {
            cancel: effective_cancel.clone(),
            ..opts
        };

        let adaptive_grain = self.uses_adaptive_grain();

        // Pass `effective_cancel` into the `JobSlot` payload with `stop_on_cancel = false` so
        // ambient priority/cancel TLS is installed once per worker drain instead of per index.
        let _ = par_for_each_range_core(
            &self.scheduler.core,
            Some(self.scheduler),
            n,
            inner_opts,
            false,
            false,
            adaptive_grain,
            |start, end, ctx| {
                if start >= first_err_idx.load(Ordering::Acquire) {
                    return;
                }

                with_scoped_abort_chunk(&first_err_idx, |abort_idx| {
                    for i in start..end {
                        if i >= first_err_idx.load(Ordering::Acquire) {
                            break;
                        }

                        if C::MAPS_CANCEL && ctx.cancel_token().is_cancelled() {
                            first_err_idx.fetch_min(i, Ordering::AcqRel);
                            let mut guard = first_err
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            if guard.as_ref().is_none_or(|(prev, _)| i < *prev) {
                                *guard = Some((
                                    i,
                                    self.cancel_policy
                                        .make_cancel_err()
                                        .expect("MAPS_CANCEL implies make_cancel_err returns Some"),
                                ));
                                has_err.store(true, Ordering::Release);
                            }
                            break;
                        }

                        abort_idx.set(i);

                        if let Err(err) = f(i, ctx) {
                            first_err_idx.fetch_min(i, Ordering::AcqRel);
                            let mut guard = first_err
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            if guard.as_ref().is_none_or(|(prev, _)| i < *prev) {
                                *guard = Some((i, err));
                                has_err.store(true, Ordering::Release);
                            }
                            break;
                        }
                    }
                });
            },
        );

        if has_err.load(Ordering::Acquire) {
            let err = first_err
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .map(|(_, e)| e);

            if let Some(e) = err {
                if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                    self.scheduler
                        .core
                        .stats
                        .cancelled_jobs
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Err(e);
            }
        }

        timer.finish_ok();
        Ok(())
    }

    /// Run fallible `f(item, &mut ctx)` across every element of `slice`, returning the canonical
    /// lowest-index `Err(E)` if any element fails or cancels.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `f` or the mapped cancellation error from [`Self::on_cancel`].
    pub fn try_for_each<T, E, F>(self, slice: &[T], f: F) -> Result<(), E>
    where
        T: Sync,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(&T, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        self.try_for_each_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Run fallible `f(item, &mut ctx)` across disjoint mutable elements of `slice`, returning
    /// the canonical lowest-index `Err(E)` on failure or cancellation.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `f` or the mapped cancellation error from [`Self::on_cancel`].
    pub fn try_for_each_mut<T, E, F>(self, slice: &mut [T], f: F) -> Result<(), E>
    where
        T: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(&mut T, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.try_for_each_index(len, |i, ctx| {
            // SAFETY: each index `i` in `0..len` is claimed at most once across all workers,
            // and `try_for_each_index` joins all workers before returning.
            let elem = unsafe { &mut *base_ptr.as_ptr().add(i) };
            f(elem, ctx)
        })
    }

    /// Run fallible `f(chunk_idx, chunk, &mut ctx)` across disjoint mutable chunks of `slice`
    /// (`chunk_idx` matches `slice.chunks_mut(chunk_len).enumerate()`), stopping higher-index
    /// chunks early on failure and returning the canonical lowest-chunk-index `Err(E)`.
    ///
    /// # Errors
    ///
    /// Returns the lowest-chunk-index error `E` from `f` or the mapped cancellation error from [`Self::on_cancel`].
    pub fn try_for_each_chunk_mut<T, E, F>(
        self,
        slice: &mut [T],
        chunk_len: usize,
        f: F,
    ) -> Result<(), E>
    where
        T: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut [T], &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let step = chunk_len.max(1);
        let num_chunks = len.div_ceil(step);
        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());

        self.try_for_each_index(num_chunks, |chunk_idx, ctx| {
            let start = chunk_idx * step;
            let end = (start + step).min(len);

            // SAFETY: each `chunk_idx` in `0..num_chunks` maps to a strictly disjoint sub-slice
            // `[start..end)` of `slice`, and all workers join before returning.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(start), end - start)
            };
            f(chunk_idx, chunk, ctx)
        })
    }

    /// Fallible deterministic indexed parallel map returning outputs in canonical `0..n` order,
    /// or the canonical lowest-index `Err(E)` on failure or cancellation.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `f` or the mapped cancellation error from [`Self::on_cancel`].
    pub fn try_map_index<R, E, F>(self, n: usize, f: F) -> Result<Vec<R>, E>
    where
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }

        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.resolve_opts(n);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, n);

        if self.scheduler.should_run_lanes_serially(n, &opts) {
            let mut out = Vec::with_capacity(n);
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(self
                                .cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        let val = f(i, &mut ctx)?;

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);
                        out.push(val);
                    }

                    Ok(out)
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }
            return res;
        }

        let cancel_policy = &self.cancel_policy;
        let res = self.scheduler.par_try_map_indexed(n, opts, |i, ctx| {
            if C::MAPS_CANCEL && ctx.is_cancelled() {
                return Err(cancel_policy
                    .make_cancel_err()
                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
            }

            f(i, ctx)
        });

        if res.is_ok() {
            timer.finish_ok();
        }
        res
    }

    /// Fallible deterministic parallel map over `slice`, returning outputs in canonical order.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `f` or the mapped cancellation error from [`Self::on_cancel`].
    pub fn try_map<T, R, E, F>(self, slice: &[T], f: F) -> Result<Vec<R>, E>
    where
        T: Sync,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(&T, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        self.try_map_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Fallible bit-identical ordered parallel reduction across `0..n` using fixed `chunk_len`
    /// partitions.
    ///
    /// Every chunk `c` (`0..n.div_ceil(chunk_len)`) starts from `identity()`, folds its indices
    /// strictly in ascending order via `fold`, and chunk accumulators are combined left-to-right
    /// via `combine`. On `Ok`, results are bit-for-bit identical across `1..N` lanes.
    ///
    /// When any chunk `c` returns `Err(e)`, sibling lanes executing higher chunks `> c` observe
    /// `ctx.is_cancelled() == true` immediately and abort early, while chunks `< c` finish so the
    /// canonical lowest-chunk-index error is returned deterministically.
    ///
    /// # Errors
    ///
    /// Returns the lowest-chunk-index error `E` from `fold`, or the mapped cancellation error
    /// when [`Self::on_cancel`] is attached and the active [`CancelToken`] triggers.
    pub fn try_reduce_ordered_index<T, E, Id, Fold, Comb>(
        self,
        n: usize,
        chunk_len: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, E>
    where
        T: Send,
        E: Send,
        C: CancelPolicy<E>,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, usize, &mut TaskContext<'_>) -> Result<T, E> + Sync,
        Comb: Fn(T, T) -> T,
    {
        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        if n == 0 {
            return Ok(identity());
        }

        let step = chunk_len.max(1);
        let num_chunks = n.div_ceil(step);
        let opts = self.resolve_opts(num_chunks);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, num_chunks);

        if num_chunks <= 1 || self.scheduler.should_run_lanes_serially(num_chunks, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    let mut total: Option<T> = None;

                    for chunk_idx in 0..num_chunks {
                        let start = chunk_idx * step;
                        let end = (start + step).min(n);
                        let mut acc = identity();

                        for i in start..end {
                            if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                                self.scheduler
                                    .core
                                    .stats
                                    .cancelled_jobs
                                    .fetch_add(1, Ordering::Relaxed);
                                return Err(self
                                    .cancel_policy
                                    .make_cancel_err()
                                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                            }

                            let mut ctx = TaskContext {
                                stack: MemStack::new(arena),
                                lane_id: 0,
                                is_fast_core: true,
                                cancel: &effective_cancel,
                            };
                            acc = fold(acc, i, &mut ctx)?;
                        }

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);

                        total = Some(match total {
                            None => acc,
                            Some(prev) => combine(prev, acc),
                        });
                    }

                    Ok(total.unwrap_or_else(&identity))
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }
            return res;
        }

        let cancel_policy = &self.cancel_policy;
        let partials = self.scheduler.par_try_map_indexed(
            num_chunks,
            opts.with_grain(1),
            |chunk_idx, ctx| {
                let start = chunk_idx * step;
                let end = (start + step).min(n);
                let mut acc = identity();

                for i in start..end {
                    if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                        return Err(cancel_policy
                            .make_cancel_err()
                            .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                    }

                    // Exit early when a strictly earlier chunk has already recorded an error.
                    if ctx.is_cancelled() && !effective_cancel.is_cancelled() {
                        return Ok(acc);
                    }

                    acc = fold(acc, i, ctx)?;
                }

                Ok(acc)
            },
        )?;

        timer.finish_ok();
        let mut iter = partials.into_iter();
        let first = iter.next().unwrap_or_else(&identity);
        Ok(iter.fold(first, combine))
    }

    /// Fallible bit-identical ordered parallel reduction across `slice` using fixed `chunk_len`
    /// partitions.
    ///
    /// # Errors
    ///
    /// Returns the lowest-chunk-index error `E` from `fold`, or the mapped cancellation error
    /// when [`Self::on_cancel`] is attached and the active [`CancelToken`] triggers.
    pub fn try_reduce_ordered<Item, T, E, Id, Fold, Comb>(
        self,
        slice: &[Item],
        chunk_len: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, E>
    where
        Item: Sync,
        T: Send,
        E: Send,
        C: CancelPolicy<E>,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, &Item, &mut TaskContext<'_>) -> Result<T, E> + Sync,
        Comb: Fn(T, T) -> T,
    {
        self.try_reduce_ordered_index(
            slice.len(),
            chunk_len,
            identity,
            |acc, i, ctx| fold(acc, &slice[i], ctx),
            combine,
        )
    }

    /// Run two heterogeneous fallible closures potentially in parallel on [`WorkScheduler`].
    ///
    /// If both branches fail, returns `left`'s error deterministically. If `on_cancel` is
    /// attached and cancellation is active before a branch begins, returns the mapped cancel error.
    ///
    /// # Errors
    ///
    /// Returns `left`'s error if `left` fails, otherwise `right`'s error, or the mapped
    /// cancellation error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_join<A, B, E, FA, FB>(self, left: FA, right: FB) -> Result<(A, B), E>
    where
        A: Send,
        B: Send,
        E: Send,
        C: CancelPolicy<E>,
        FA: FnOnce() -> Result<A, E> + Send,
        FB: FnOnce() -> Result<B, E> + Send,
    {
        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.resolve_opts(2);
        if self.scheduler.should_run_lanes_serially(2, &opts) {
            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                let a = left()?;

                if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                    self.scheduler
                        .core
                        .stats
                        .cancelled_jobs
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(self
                        .cancel_policy
                        .make_cancel_err()
                        .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                }

                let b = right()?;
                Ok((a, b))
            });
        }

        struct TryJoinState<A, B, E, FA, FB> {
            left: UnsafeCell<Option<FA>>,
            right: UnsafeCell<Option<FB>>,
            out_a: UnsafeCell<Option<Result<A, E>>>,
            out_b: UnsafeCell<Option<Result<B, E>>>,
            first_err_idx: AtomicUsize,
        }

        // SAFETY: index 0 exclusively touches `left`/`out_a`, index 1 exclusively touches
        // `right`/`out_b`, and `par_for_each_with_options` joins all workers before reading outputs.
        unsafe impl<A: Send, B: Send, E: Send, FA: Send, FB: Send> Sync for TryJoinState<A, B, E, FA, FB> {}

        let state = TryJoinState {
            left: UnsafeCell::new(Some(left)),
            right: UnsafeCell::new(Some(right)),
            out_a: UnsafeCell::new(None),
            out_b: UnsafeCell::new(None),
            first_err_idx: AtomicUsize::new(usize::MAX),
        };
        let state_ref = &state;
        let priority = opts.priority;
        let pool_lanes = if opts.fast_cores_only || priority == JobPriority::Interactive {
            self.scheduler.effective_fast_lanes()
        } else {
            self.scheduler.effective_total_lanes()
        };
        let parent_lanes = opts
            .max_lanes
            .map_or(pool_lanes, |m| pool_lanes.min(m.max(1)));
        let left_budget = (parent_lanes / 2).max(1);
        let right_budget = parent_lanes.saturating_sub(left_budget).max(1);

        let slot_opts = DispatchOptions {
            cancel: CancelToken::None,
            grain: 1,
            max_lanes: Some(2),
            ..opts
        };

        let _ = with_ambient_context(priority, CancelToken::None, || {
            self.scheduler
                .par_for_each_with_options(2, slot_opts, |idx, _| {
                    let s = state_ref;
                    if idx >= s.first_err_idx.load(Ordering::Acquire) {
                        return;
                    }

                    if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                        s.first_err_idx.fetch_min(idx, Ordering::AcqRel);
                        let err = self
                            .cancel_policy
                            .make_cancel_err()
                            .expect("MAPS_CANCEL implies make_cancel_err returns Some");

                        // SAFETY: disjoint per-index output slot.
                        unsafe {
                            if idx == 0 {
                                *s.out_a.get() = Some(Err(err));
                            } else {
                                *s.out_b.get() = Some(Err(err));
                            }
                        }
                        return;
                    }

                    let branch_budget = if idx == 0 { left_budget } else { right_budget };
                    let run_branch = || {
                        with_fission_budget(branch_budget, || {
                            with_scoped_abort(&s.first_err_idx, idx, || {
                                if idx == 0 {
                                    // SAFETY: index 0 exclusively owns `left` and `out_a`.
                                    let f =
                                        unsafe { (*s.left.get()).take().expect("left closure") };
                                    let res = f();
                                    if res.is_err() {
                                        s.first_err_idx.fetch_min(0, Ordering::AcqRel);
                                    }
                                    unsafe { *s.out_a.get() = Some(res) };
                                } else {
                                    // SAFETY: index 1 exclusively owns `right` and `out_b`.
                                    let f =
                                        unsafe { (*s.right.get()).take().expect("right closure") };
                                    let res = f();
                                    if res.is_err() {
                                        s.first_err_idx.fetch_min(1, Ordering::AcqRel);
                                    }
                                    unsafe { *s.out_b.get() = Some(res) };
                                }
                            });
                        });
                    };

                    if matches!(effective_cancel, CancelToken::None) {
                        run_branch();
                    } else {
                        with_ambient_context(priority, effective_cancel.clone(), run_branch);
                    }
                })
        });

        let res_a = state.out_a.into_inner();
        let res_b = state.out_b.into_inner();

        match (res_a, res_b) {
            (Some(Err(e)), _) => Err(e),
            (Some(Ok(_)), Some(Err(e))) | (None, Some(Err(e))) => Err(e),
            (Some(Ok(a)), Some(Ok(b))) => Ok((a, b)),
            _ => unreachable!("try_join always records either both Ok values or at least one Err"),
        }
    }
}

impl<'s> Dispatch<'s, NoCancel> {
    /// Execute `f(index, &mut ctx)` across `0..n`.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all items complete.
    pub fn for_each_index<F>(self, n: usize, f: F) -> Result<(), Cancelled>
    where
        F: Fn(usize, &mut TaskContext<'_>) + Sync,
    {
        let adaptive_grain = self.uses_adaptive_grain();
        let opts = self.resolve_opts(n);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, n);

        let res = self
            .scheduler
            .par_for_each_with_options_inner(n, opts, adaptive_grain, f);
        if res.is_ok() {
            timer.finish_ok();
        }
        res
    }

    /// Execute `f(item, &mut ctx)` across every element of `slice`.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all elements complete.
    pub fn for_each<T, F>(self, slice: &[T], f: F) -> Result<(), Cancelled>
    where
        T: Sync,
        F: Fn(&T, &mut TaskContext<'_>) + Sync,
    {
        self.for_each_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Execute `f(item, &mut ctx)` across disjoint mutable elements of `slice`.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all elements complete.
    pub fn for_each_mut<T, F>(self, slice: &mut [T], f: F) -> Result<(), Cancelled>
    where
        T: Send,
        F: Fn(&mut T, &mut TaskContext<'_>) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.for_each_index(len, |i, ctx| {
            // SAFETY: each index `i` in `0..len` is claimed at most once across all workers,
            // and `for_each_index` joins all workers before returning.
            let elem = unsafe { &mut *base_ptr.as_ptr().add(i) };
            f(elem, ctx);
        })
    }

    /// Execute `f(chunk_idx, chunk, &mut ctx)` across disjoint mutable chunks of `slice`
    /// (`chunk_idx` matches `slice.chunks_mut(chunk_len).enumerate()`).
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all chunks complete.
    pub fn for_each_chunks_mut<T, F>(
        self,
        slice: &mut [T],
        chunk_len: usize,
        f: F,
    ) -> Result<(), Cancelled>
    where
        T: Send,
        F: Fn(usize, &mut [T], &mut TaskContext<'_>) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let step = chunk_len.max(1);
        let num_chunks = len.div_ceil(step);
        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());

        self.for_each_index(num_chunks, |chunk_idx, ctx| {
            let start = chunk_idx * step;
            let end = (start + step).min(len);

            // SAFETY: each `chunk_idx` in `0..num_chunks` maps to a strictly disjoint sub-slice
            // `[start..end)` of `slice`, and all workers join before returning.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(start), end - start)
            };
            f(chunk_idx, chunk, ctx);
        })
    }

    /// Deterministically evaluate `f(index, &mut ctx) -> R` for `0..n` in canonical order.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all items complete.
    pub fn map_index<R, F>(self, n: usize, f: F) -> Result<Vec<R>, Cancelled>
    where
        R: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> R + Sync,
    {
        let adaptive_grain = self.uses_adaptive_grain();
        let opts = self.resolve_opts(n);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, n);

        let res = self
            .scheduler
            .par_map_indexed_cancellable_inner(n, opts, adaptive_grain, f);
        if res.is_ok() {
            timer.finish_ok();
        }
        res
    }

    /// Deterministically evaluate `f(item, &mut ctx) -> R` across `slice` in canonical order.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all items complete.
    pub fn map<T, R, F>(self, slice: &[T], f: F) -> Result<Vec<R>, Cancelled>
    where
        T: Sync,
        R: Send,
        F: Fn(&T, &mut TaskContext<'_>) -> R + Sync,
    {
        self.map_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Bit-identical ordered parallel reduction across `0..n` using fixed `chunk_len` partitions.
    ///
    /// Every chunk `c` (`0..n.div_ceil(chunk_len)`) starts from `identity()`, folds its indices
    /// strictly in ascending order via `fold`, and chunk accumulators are combined left-to-right
    /// via `combine`. Because chunk boundaries depend only on `(n, chunk_len)` — never on active
    /// thread count or steal order — IEEE-754 results are bit-for-bit identical across `1..N` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before reduction finishes.
    pub fn reduce_ordered_index<T, Id, Fold, Comb>(
        self,
        n: usize,
        chunk_len: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, usize, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T,
    {
        let effective_cancel = self.effective_cancel();
        if effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(Cancelled);
        }

        if n == 0 {
            return Ok(identity());
        }

        let step = chunk_len.max(1);
        let num_chunks = n.div_ceil(step);
        let opts = self.resolve_opts(num_chunks);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, num_chunks);

        if num_chunks <= 1 || self.scheduler.should_run_lanes_serially(num_chunks, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    let mut total: Option<T> = None;

                    for chunk_idx in 0..num_chunks {
                        if effective_cancel.is_cancelled() {
                            self.scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(Cancelled);
                        }

                        let start = chunk_idx * step;
                        let end = (start + step).min(n);
                        let mut acc = identity();

                        for i in start..end {
                            if effective_cancel.is_cancelled() {
                                self.scheduler
                                    .core
                                    .stats
                                    .cancelled_jobs
                                    .fetch_add(1, Ordering::Relaxed);
                                return Err(Cancelled);
                            }

                            let mut ctx = TaskContext {
                                stack: MemStack::new(arena),
                                lane_id: 0,
                                is_fast_core: true,
                                cancel: &effective_cancel,
                            };
                            acc = fold(acc, i, &mut ctx);
                        }

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);

                        total = Some(match total {
                            None => acc,
                            Some(prev) => combine(prev, acc),
                        });
                    }

                    Ok(total.unwrap_or_else(&identity))
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }
            return res;
        }

        let partials = self.scheduler.par_map_indexed_cancellable(
            num_chunks,
            opts.with_grain(1),
            |chunk_idx, ctx| {
                let start = chunk_idx * step;
                let end = (start + step).min(n);
                let mut acc = identity();

                for i in start..end {
                    if ctx.is_cancelled() {
                        break;
                    }
                    acc = fold(acc, i, ctx);
                }

                acc
            },
        )?;

        timer.finish_ok();
        let mut iter = partials.into_iter();
        let first = iter.next().unwrap_or_else(&identity);
        Ok(iter.fold(first, combine))
    }

    /// Bit-identical ordered parallel reduction across `slice` using fixed `chunk_len` partitions.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before reduction finishes.
    pub fn reduce_ordered<Item, T, Id, Fold, Comb>(
        self,
        slice: &[Item],
        chunk_len: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        Item: Sync,
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, &Item, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T,
    {
        self.reduce_ordered_index(
            slice.len(),
            chunk_len,
            identity,
            |acc, i, ctx| fold(acc, &slice[i], ctx),
            combine,
        )
    }

    /// Thread-count-invariant deterministic fixed-arity binary tree reduction across `0..n`.
    ///
    /// Partitions `0..n` into fixed leaves of size `leaf_size` (`>= 1`), evaluates every leaf
    /// sequentially in ascending index order from `identity()`, and combines leaf accumulators
    /// along the canonical balanced binary tree (`left = count / 2`, `right = count - left`)
    /// defined by [`cauldrun_core::DeterministicFold`].
    ///
    /// Because the reduction tree depends solely on `(n, leaf_size)` and never on active worker
    /// count or work-stealing schedule, IEEE-754 floating-point results are bit-for-bit identical
    /// across `1`, `2`, `4`, `8`, `auto` lanes, and [`cauldrun_core::DeterministicFold::reduce_index`],
    /// with $O(\log_2 M)$ pairwise rounding drift instead of linear $O(M)$ accumulation error.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before reduction finishes.
    pub fn reduce_deterministic_index<T, Id, Fold, Comb>(
        self,
        n: usize,
        leaf_size: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, usize, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T,
    {
        let effective_cancel = self.effective_cancel();
        if effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(Cancelled);
        }

        let fold_cfg = cauldrun_core::DeterministicFold::new(leaf_size);
        if n == 0 {
            return Ok(identity());
        }

        let step = fold_cfg.leaf_size();
        let num_leaves = fold_cfg.leaf_count(n);
        let opts = self.resolve_opts(num_leaves);
        let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, num_leaves);

        if num_leaves <= 1 || self.scheduler.should_run_lanes_serially(num_leaves, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            #[allow(clippy::too_many_arguments)]
            fn eval_serial_tree<T, Id, Fold, Comb>(
                core: &super::worker::SchedulerCore,
                arena: &mut cauldrun_core::MemBuffer,
                cancel: &CancelToken,
                leaf_start: usize,
                leaf_count: usize,
                step: usize,
                n: usize,
                identity: &Id,
                fold: &Fold,
                combine: &Comb,
            ) -> Result<T, Cancelled>
            where
                Id: Fn() -> T,
                Fold: Fn(T, usize, &mut TaskContext<'_>) -> T,
                Comb: Fn(T, T) -> T,
            {
                if leaf_count == 1 {
                    if cancel.is_cancelled() {
                        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
                        return Err(Cancelled);
                    }

                    let start = leaf_start * step;
                    let end = (start + step).min(n);
                    let mut acc = identity();

                    for i in start..end {
                        if cancel.is_cancelled() {
                            core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
                            return Err(Cancelled);
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel,
                        };
                        acc = fold(acc, i, &mut ctx);
                    }

                    core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                    return Ok(acc);
                }

                let left_count = leaf_count / 2;
                let right_count = leaf_count - left_count;
                let left = eval_serial_tree(
                    core, arena, cancel, leaf_start, left_count, step, n, identity, fold, combine,
                )?;
                let right = eval_serial_tree(
                    core,
                    arena,
                    cancel,
                    leaf_start + left_count,
                    right_count,
                    step,
                    n,
                    identity,
                    fold,
                    combine,
                )?;
                Ok(combine(left, right))
            }

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    eval_serial_tree(
                        &self.scheduler.core,
                        arena,
                        &effective_cancel,
                        0,
                        num_leaves,
                        step,
                        n,
                        &identity,
                        &fold,
                        &combine,
                    )
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }
            return res;
        }

        let partials = self.scheduler.par_map_indexed_cancellable(
            num_leaves,
            opts.with_grain(1),
            |leaf_idx, ctx| {
                let start = leaf_idx * step;
                let end = (start + step).min(n);
                let mut acc = identity();

                for i in start..end {
                    if ctx.is_cancelled() {
                        break;
                    }
                    acc = fold(acc, i, ctx);
                }

                acc
            },
        )?;

        timer.finish_ok();
        Ok(fold_cfg.reduce_leaves(partials, identity, combine))
    }

    /// Thread-count-invariant deterministic fixed-arity binary tree reduction across `slice`.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before reduction finishes.
    pub fn reduce_deterministic<Item, T, Id, Fold, Comb>(
        self,
        slice: &[Item],
        leaf_size: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        Item: Sync,
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, &Item, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T,
    {
        self.reduce_deterministic_index(
            slice.len(),
            leaf_size,
            identity,
            |acc, i, ctx| fold(acc, &slice[i], ctx),
            combine,
        )
    }

    /// Run two heterogeneous closures potentially in parallel on [`WorkScheduler`], returning `(A, B)`.
    ///
    /// Inherits configured priority and ambient/explicit cancellation inside both branches without
    /// skipping either branch on cancellation, and executes inline when nested or single-lane.
    pub fn join<A, B, FA, FB>(self, left: FA, right: FB) -> (A, B)
    where
        A: Send,
        B: Send,
        FA: FnOnce() -> A + Send,
        FB: FnOnce() -> B + Send,
    {
        let effective_cancel = self.effective_cancel();
        let opts = self.resolve_opts(2);
        if self.scheduler.should_run_lanes_serially(2, &opts) {
            return with_ambient_context(opts.priority, effective_cancel, || (left(), right()));
        }

        struct JoinState<A, B, FA, FB> {
            left: UnsafeCell<Option<FA>>,
            right: UnsafeCell<Option<FB>>,
            out_a: UnsafeCell<Option<A>>,
            out_b: UnsafeCell<Option<B>>,
        }

        // SAFETY: index 0 exclusively touches `left`/`out_a`, index 1 exclusively touches
        // `right`/`out_b`, and `par_for_each_with_options` joins all workers before reading outputs.
        unsafe impl<A: Send, B: Send, FA: Send, FB: Send> Sync for JoinState<A, B, FA, FB> {}

        let state = JoinState {
            left: UnsafeCell::new(Some(left)),
            right: UnsafeCell::new(Some(right)),
            out_a: UnsafeCell::new(None),
            out_b: UnsafeCell::new(None),
        };
        let state_ref = &state;
        let priority = opts.priority;
        let pool_lanes = if opts.fast_cores_only || priority == JobPriority::Interactive {
            self.scheduler.effective_fast_lanes()
        } else {
            self.scheduler.effective_total_lanes()
        };
        let parent_lanes = opts
            .max_lanes
            .map_or(pool_lanes, |m| pool_lanes.min(m.max(1)));
        let left_budget = (parent_lanes / 2).max(1);
        let right_budget = parent_lanes.saturating_sub(left_budget).max(1);

        let slot_opts = DispatchOptions {
            cancel: CancelToken::None,
            grain: 1,
            max_lanes: Some(2),
            ..opts
        };

        with_ambient_context(priority, CancelToken::None, || {
            self.scheduler
                .par_for_each_with_options(2, slot_opts, |idx, _| {
                    let s = state_ref;
                    let branch_budget = if idx == 0 { left_budget } else { right_budget };
                    let run_branch = || {
                        with_fission_budget(branch_budget, || {
                            if idx == 0 {
                                // SAFETY: index 0 exclusively owns `left` and `out_a`.
                                let f = unsafe { (*s.left.get()).take().expect("left closure") };
                                let a = f();
                                unsafe { *s.out_a.get() = Some(a) };
                            } else {
                                // SAFETY: index 1 exclusively owns `right` and `out_b`.
                                let f = unsafe { (*s.right.get()).take().expect("right closure") };
                                let b = f();
                                unsafe { *s.out_b.get() = Some(b) };
                            }
                        });
                    };

                    if matches!(effective_cancel, CancelToken::None) {
                        run_branch();
                    } else {
                        with_ambient_context(priority, effective_cancel.clone(), run_branch);
                    }
                })
        })
        .expect("non-cancellable join dispatch cannot cancel");

        (
            state.out_a.into_inner().expect("left join output"),
            state.out_b.into_inner().expect("right join output"),
        )
    }
}

impl<'s, Init, C> LaneDispatch<'s, Init, C> {
    /// Map cooperative cancellation observed before or during execution into a caller error.
    #[must_use]
    #[inline]
    pub fn on_cancel<F>(self, make_err: F) -> LaneDispatch<'s, Init, MapCancel<F>> {
        LaneDispatch {
            dispatch: self.dispatch.on_cancel(make_err),
            init_lane: self.init_lane,
        }
    }

    /// Fallible deterministic indexed parallel map with reusable per-lane state `S`.
    ///
    /// Automatically bypasses per-lane `Mutex` allocation and job-slot synchronization when
    /// running serially (including `min_len`, `serial_if`, `max_lanes(1)`, or nested scopes).
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `init_lane` or `f`, or the mapped cancellation
    /// error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_map_index<S, R, E, F>(self, n: usize, f: F) -> Result<Vec<R>, E>
    where
        S: Send,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }

        let opts = self.dispatch.resolve_opts(n);
        let timer = AutoTuneTimer::start(self.dispatch.scheduler, self.dispatch.auto_tune_site, n);

        let res = if C::MAPS_CANCEL {
            let cancel_policy = &self.dispatch.cancel_policy;
            self.dispatch.scheduler.par_try_map_lanes_or_serial(
                n,
                opts,
                self.init_lane,
                || {
                    cancel_policy
                        .make_cancel_err()
                        .expect("MAPS_CANCEL implies make_cancel_err returns Some")
                },
                f,
            )
        } else {
            self.dispatch
                .scheduler
                .par_try_map_with_lane_state(n, opts, self.init_lane, f)
        };

        if res.is_ok() {
            timer.finish_ok();
        }
        res
    }

    /// Fallible deterministic parallel map over `slice` with reusable per-lane state `S`.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `init_lane` or `f`, or the mapped cancellation
    /// error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_map<T, S, R, E, F>(self, slice: &[T], f: F) -> Result<Vec<R>, E>
    where
        T: Sync,
        S: Send,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(&T, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        self.try_map_index(slice.len(), |i, state, ctx| f(&slice[i], state, ctx))
    }

    /// Fallible indexed parallel loop with reusable per-lane state `S`.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `init_lane` or `f`, or the mapped cancellation
    /// error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_for_each_index<S, E, F>(self, n: usize, f: F) -> Result<(), E>
    where
        S: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        if n == 0 {
            return Ok(());
        }

        let effective_cancel = self.dispatch.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.dispatch
                .scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .dispatch
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.dispatch.resolve_opts(n);
        if self.dispatch.scheduler.should_run_lanes_serially(n, &opts) {
            let timer =
                AutoTuneTimer::start(self.dispatch.scheduler, self.dispatch.auto_tune_site, n);
            let mut state = (self.init_lane)()?;
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.dispatch.scheduler.core.policy.worker_arena_bytes
            };

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.dispatch
                                .scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(self
                                .dispatch
                                .cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        f(i, &mut state, &mut ctx)?;

                        self.dispatch
                            .scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);
                    }

                    Ok(())
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }
            return res;
        }

        let timer = AutoTuneTimer::start(self.dispatch.scheduler, self.dispatch.auto_tune_site, n);
        let lane_slots = self.dispatch.scheduler.total_lanes().max(1);
        let states: Vec<CachePadded<Mutex<Option<S>>>> = (0..lane_slots)
            .map(|_| CachePadded::new(Mutex::new(None)))
            .collect();
        let init_lane = &self.init_lane;
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let has_err = AtomicBool::new(false);
        let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
        let inner_opts = DispatchOptions {
            cancel: effective_cancel.clone(),
            ..opts
        };

        let adaptive_grain = self.dispatch.uses_adaptive_grain();

        let _ = par_for_each_range_core(
            &self.dispatch.scheduler.core,
            Some(self.dispatch.scheduler),
            n,
            inner_opts,
            false,
            false,
            adaptive_grain,
            |start, end, ctx| {
                if start >= first_err_idx.load(Ordering::Acquire) {
                    return;
                }

                let record_err = |idx: usize, err: E| {
                    first_err_idx.fetch_min(idx, Ordering::AcqRel);
                    let mut guard = first_err
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if guard.as_ref().is_none_or(|(prev, _)| idx < *prev) {
                        *guard = Some((idx, err));
                        has_err.store(true, Ordering::Release);
                    }
                };

                if C::MAPS_CANCEL && ctx.cancel_token().is_cancelled() {
                    record_err(
                        start,
                        self.dispatch
                            .cancel_policy
                            .make_cancel_err()
                            .expect("MAPS_CANCEL implies make_cancel_err returns Some"),
                    );
                    return;
                }

                // Acquire this worker's cache-padded lane mutex ONCE for the entire claimed range
                // chunk `[start..end)` instead of locking/unlocking per element index.
                let preferred = ctx.lane_id.min(states.len() - 1);
                let mut lane_guard = match states[preferred].try_lock() {
                    Ok(g) => g,
                    Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        let mut acquired = None;
                        for offset in 1..states.len() {
                            let idx = (preferred + offset) % states.len();
                            match states[idx].try_lock() {
                                Ok(g) => {
                                    acquired = Some(g);
                                    break;
                                }
                                Err(std::sync::TryLockError::Poisoned(p)) => {
                                    acquired = Some(p.into_inner());
                                    break;
                                }
                                Err(std::sync::TryLockError::WouldBlock) => {}
                            }
                        }

                        acquired.unwrap_or_else(|| {
                            states[preferred]
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                        })
                    }
                };

                if lane_guard.is_none() {
                    match init_lane() {
                        Ok(val) => *lane_guard = Some(val),
                        Err(err) => {
                            record_err(start, err);
                            return;
                        }
                    }
                }

                let state = lane_guard.as_mut().expect("lane state initialized");

                with_scoped_abort_chunk(&first_err_idx, |abort_idx| {
                    for i in start..end {
                        if i >= first_err_idx.load(Ordering::Acquire) {
                            break;
                        }

                        if C::MAPS_CANCEL && ctx.cancel_token().is_cancelled() {
                            record_err(
                                i,
                                self.dispatch
                                    .cancel_policy
                                    .make_cancel_err()
                                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"),
                            );
                            break;
                        }

                        abort_idx.set(i);

                        if let Err(err) = f(i, state, ctx) {
                            record_err(i, err);
                            break;
                        }
                    }
                });
            },
        );

        if has_err.load(Ordering::Acquire) {
            let err = first_err
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .map(|(_, e)| e);

            if let Some(e) = err {
                if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                    self.dispatch
                        .scheduler
                        .core
                        .stats
                        .cancelled_jobs
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Err(e);
            }
        }

        timer.finish_ok();
        Ok(())
    }

    /// Fallible parallel loop over disjoint mutable elements of `slice` with reusable per-lane state `S`.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` from `init_lane` or `f`, or the mapped cancellation
    /// error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_for_each_mut<T, S, E, F>(self, slice: &mut [T], f: F) -> Result<(), E>
    where
        T: Send,
        S: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(&mut T, &mut S, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.try_for_each_index(len, |i, state, ctx| {
            // SAFETY: each index `i` in `0..len` is claimed at most once across all workers,
            // and `try_for_each_index` joins all workers before returning.
            let elem = unsafe { &mut *base_ptr.as_ptr().add(i) };
            f(elem, state, ctx)
        })
    }

    /// Fallible parallel loop over disjoint mutable chunks of `slice` with reusable per-lane
    /// state `S`.
    ///
    /// # Errors
    ///
    /// Returns the lowest-chunk-index error `E` from `init_lane` or `f`, or the mapped
    /// cancellation error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_for_each_chunk_mut<T, S, E, F>(
        self,
        slice: &mut [T],
        chunk_len: usize,
        f: F,
    ) -> Result<(), E>
    where
        T: Send,
        S: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut [T], &mut S, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let step = chunk_len.max(1);
        let num_chunks = len.div_ceil(step);
        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());

        self.try_for_each_index(num_chunks, |chunk_idx, state, ctx| {
            let start = chunk_idx * step;
            let end = (start + step).min(len);

            // SAFETY: each `chunk_idx` in `0..num_chunks` maps to a strictly disjoint sub-slice
            // `[start..end)` of `slice`, and all workers join before returning.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(start), end - start)
            };
            f(chunk_idx, chunk, state, ctx)
        })
    }
}

#[cfg(test)]
mod tests {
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
        use super::CachePadded;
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
}
