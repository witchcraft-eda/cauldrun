//! Fluent Rayon/Cilk-inspired [`Dispatch`] builder over [`WorkScheduler`].
//!
//! Composes priority, cancellation, grain size, serial cutoffs, per-lane reusable state,
//! fallible mutable slice traversal, deterministic ordered reductions, and heterogeneous
//! fork-join (`join` / `try_join`) on top of the single persistent [`WorkScheduler`] pool
//! without `ParallelIterator` trait overhead or non-deterministic floating-point splits.
#![deny(unsafe_op_in_unsafe_fn)]

mod fallible;
mod lane;
mod ops;
mod race;

#[cfg(test)]
mod tests;

use super::WorkScheduler;
use super::autotune::{
    ActiveAutoTuneSlot, AutoTuneInput, LocalityPolicy, decide_autotune, location_key,
    pop_autotune_scope, push_autotune_scope,
};
#[cfg(doc)]
use super::context::TaskContext;
use super::context::{CancelToken, DispatchOptions, JobPriority, current_ambient_cancel};
use super::exec_ctx::{ExecutionContext, is_current_exec_context_ptr, with_execution_context};
use super::worker::current_thread_lane_for;
use cauldrun_core::StackReq;
use std::panic::Location;
use std::sync::Arc;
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
    exec_ctx: Option<Arc<ExecutionContext>>,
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
            exec_ctx: None,
            cancel_policy: NoCancel,
        }
    }

    #[inline]
    pub(super) fn new_with_context(
        scheduler: &'s WorkScheduler,
        ctx: &Arc<ExecutionContext>,
    ) -> Self {
        let opts = ctx.to_dispatch_options();
        let explicit_max_lanes = opts.max_lanes.is_some();

        Self {
            scheduler,
            opts,
            min_len: 2,
            force_serial: false,
            locality: LocalityPolicy::Auto,
            explicit_grain: false,
            explicit_max_lanes,
            explicit_est_us: false,
            auto_tune_site: None,
            exec_ctx: Some(Arc::clone(ctx)),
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
            exec_ctx: None,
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
            exec_ctx: self.exec_ctx,
            cancel_policy: MapCancel(make_err),
        }
    }
}

#[inline]
pub(super) fn run_with_exec_ctx<R>(
    exec_ctx: Option<&Arc<ExecutionContext>>,
    f: impl FnOnce() -> R,
) -> R {
    match exec_ctx {
        Some(ctx) if !is_current_exec_context_ptr(ctx) => with_execution_context(ctx, f),
        _ => f(),
    }
}

impl<'s, C> Dispatch<'s, C> {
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
}
