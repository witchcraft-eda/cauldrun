//! Unified inheritable [`ExecutionContext`] combining priority, hierarchical cancellation,
//! cooperative checkpoint pause barriers, memory budgets, lane caps, and deadlines with
//! zero-allocation ambient thread-local inheritance across [`super::WorkScheduler`] and
//! [`super::Scope`] tasks.
#![forbid(unsafe_code)]

use super::context::{
    CancelToken, Cancelled, DispatchOptions, JobPriority, narrow_thread_lane_cap,
    replace_ambient_cancel, replace_ambient_priority, restore_thread_lane_cap,
};
use crate::checkpoint::{ActiveWorkerGuard, PauseBarrier};
use cauldrun_core::MemoryBudget;
use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};

thread_local! {
    static THREAD_EXEC_CONTEXT: RefCell<Option<Arc<ExecutionContext>>> = const { RefCell::new(None) };
}

/// Unified execution context bundling scheduling priority, cooperative cancellation, checkpoint
/// quiescing, memory limits, lane caps, and execution deadlines.
///
/// Designed to be shared cheaply across threads as `Arc<ExecutionContext>` and inherited
/// automatically via [`with_execution_context`], [`super::WorkScheduler::with_context`],
/// [`super::WorkScheduler`] dispatches, and [`super::Scope::spawn`] tasks with zero steady-state
/// heap allocations.
#[derive(Clone, Debug)]
pub struct ExecutionContext {
    priority: JobPriority,
    cancel: CancelToken,
    pause: Option<Arc<PauseBarrier>>,
    memory_budget: Option<Arc<MemoryBudget>>,
    lane_cap: Option<usize>,
    deadline: Option<Instant>,
}

impl Default for ExecutionContext {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionContext {
    /// Construct a default [`ExecutionContext`] (`JobPriority::Batch`, uncapped, no deadline).
    #[must_use]
    #[inline]
    pub fn new() -> Self {
        Self {
            priority: JobPriority::Batch,
            cancel: CancelToken::None,
            pause: None,
            memory_budget: None,
            lane_cap: None,
            deadline: None,
        }
    }

    /// Construct a high-priority `Lane 0 Interactive` [`ExecutionContext`].
    #[must_use]
    #[inline]
    pub fn interactive() -> Self {
        Self {
            priority: JobPriority::Interactive,
            ..Self::new()
        }
    }

    /// Construct a throughput-oriented `Lane 1 Batch` [`ExecutionContext`].
    #[must_use]
    #[inline]
    pub fn batch() -> Self {
        Self::new()
    }

    /// Wrap this context in an [`Arc`] for cheap shared propagation across threads.
    #[must_use]
    #[inline]
    pub fn into_arc(self) -> Arc<Self> {
        Arc::new(self)
    }

    /// Override the scheduling [`JobPriority`] lane.
    #[must_use]
    #[inline]
    pub fn with_priority(mut self, priority: JobPriority) -> Self {
        self.priority = priority;
        self
    }

    /// Attach a cooperative [`CancelToken`].
    ///
    /// If a deadline is already configured on this context (or carried by `cancel`), the earliest
    /// deadline is preserved so `cancel_token().is_cancelled()` observes both explicit
    /// cancellation and deadline expiry.
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        let token_dl = cancel.deadline_instant();

        if let Some(tdl) = token_dl {
            self.deadline = Some(self.deadline.map_or(tdl, |prev| prev.min(tdl)));
        }

        self.cancel = match self.deadline {
            Some(dl) if token_dl.is_none_or(|tdl| tdl > dl) => cancel.child_with_deadline_at(dl),
            _ => cancel,
        };

        self
    }

    /// Attach a cooperative [`PauseBarrier`] checked by [`Self::check_checkpoint`].
    #[must_use]
    #[inline]
    pub fn with_pause(mut self, pause: Arc<PauseBarrier>) -> Self {
        self.pause = Some(pause);
        self
    }

    /// Attach a shared [`MemoryBudget`] inherited by nested solvers and dispatches.
    #[must_use]
    #[inline]
    pub fn with_memory_budget(mut self, budget: Arc<MemoryBudget>) -> Self {
        self.memory_budget = Some(budget);
        self
    }

    /// Constrain concurrency to at most `max_lanes` (`>= 1`).
    ///
    /// When a lane cap is already present (for example inherited from a parent context), this
    /// monotonically narrows to `min(existing_cap, max_lanes.max(1))` so derived children never
    /// widen a parent's concurrency limit.
    #[must_use]
    #[inline]
    pub fn with_lane_cap(mut self, max_lanes: usize) -> Self {
        let clamped = max_lanes.max(1);
        self.lane_cap = Some(self.lane_cap.map_or(clamped, |prev| prev.min(clamped)));
        self
    }

    /// Constrain execution to complete before `deadline`.
    ///
    /// When a deadline is already present, tightens monotonically to `min(existing_deadline, deadline)`
    /// and links the context's [`CancelToken`] so downstream workers automatically observe expiry.
    #[must_use]
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        let effective = self.deadline.map_or(deadline, |prev| prev.min(deadline));
        self.deadline = Some(effective);
        self.cancel = self.cancel.child_with_deadline_at(effective);
        self
    }

    /// Constrain execution to complete within `timeout` from now.
    ///
    /// A zero `timeout` produces an immediately expired and cancelled context.
    #[must_use]
    pub fn with_timeout(self, timeout: Duration) -> Self {
        if timeout.is_zero() {
            return self.with_deadline(Instant::now());
        }

        match Instant::now().checked_add(timeout) {
            Some(deadline) => self.with_deadline(deadline),
            None => self,
        }
    }

    /// Derive a child [`ExecutionContext`] with a linked child [`CancelToken`].
    ///
    /// Cancelling the parent cascades atomically to the child, while cancelling the child stays
    /// local to the child's subtree. Preserves the parent's priority, [`PauseBarrier`],
    /// [`MemoryBudget`], lane cap, and deadline.
    #[must_use]
    pub fn child(&self) -> Self {
        let child_cancel = match self.deadline {
            Some(dl) => self.cancel.child_with_deadline_at(dl),
            None => self.cancel.child(),
        };

        Self {
            priority: self.priority,
            cancel: child_cancel,
            pause: self.pause.clone(),
            memory_budget: self.memory_budget.clone(),
            lane_cap: self.lane_cap,
            deadline: self.deadline,
        }
    }

    /// Derive a child [`ExecutionContext`] whose deadline is tightened to
    /// `min(parent_deadline, Instant::now() + timeout)` while preserving parent pause barrier,
    /// memory budget, priority, and lane cap (which may be further narrowed via
    /// [`Self::with_lane_cap`]).
    #[must_use]
    pub fn child_with_timeout(&self, timeout: Duration) -> Self {
        let target = if timeout.is_zero() {
            Some(Instant::now())
        } else {
            Instant::now().checked_add(timeout)
        };

        let effective_deadline = match (self.deadline, target) {
            (Some(parent_dl), Some(new_dl)) => Some(parent_dl.min(new_dl)),
            (Some(parent_dl), None) => Some(parent_dl),
            (None, Some(new_dl)) => Some(new_dl),
            (None, None) => None,
        };

        let child_cancel = match effective_deadline {
            Some(dl) => self.cancel.child_with_deadline_at(dl),
            None => self.cancel.child(),
        };

        Self {
            priority: self.priority,
            cancel: child_cancel,
            pause: self.pause.clone(),
            memory_budget: self.memory_budget.clone(),
            lane_cap: self.lane_cap,
            deadline: effective_deadline,
        }
    }

    /// Scheduling [`JobPriority`] carried by this context.
    #[inline]
    pub fn priority(&self) -> JobPriority {
        self.priority
    }

    /// Borrow the cooperative [`CancelToken`] carried by this context.
    #[inline]
    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }

    /// Borrow the optional cooperative [`PauseBarrier`] attached to this context.
    #[inline]
    pub fn pause_barrier(&self) -> Option<&Arc<PauseBarrier>> {
        self.pause.as_ref()
    }

    /// Borrow the optional [`MemoryBudget`] attached to this context.
    #[inline]
    pub fn memory_budget(&self) -> Option<&Arc<MemoryBudget>> {
        self.memory_budget.as_ref()
    }

    /// Optional maximum lane cap configured on this context.
    #[inline]
    pub fn lane_cap(&self) -> Option<usize> {
        self.lane_cap
    }

    /// Optional execution deadline configured on this context.
    #[inline]
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// Remaining duration before [`Self::deadline`] expires (`Some(Duration::ZERO)` once expired,
    /// or `None` when no deadline is set).
    #[inline]
    pub fn remaining_time(&self) -> Option<Duration> {
        self.deadline
            .map(|dl| dl.saturating_duration_since(Instant::now()))
    }

    /// Return `true` when [`Self::deadline`] has been reached or passed.
    #[inline]
    pub fn is_expired(&self) -> bool {
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    /// Fast check returning `true` if this context's deadline has expired or its [`CancelToken`]
    /// has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.is_expired() || self.cancel.is_cancelled()
    }

    /// Register the calling thread as active on the attached [`PauseBarrier`], if any.
    #[inline]
    pub fn enter_active(&self) -> Option<ActiveWorkerGuard<'_>> {
        self.pause.as_deref().map(PauseBarrier::enter_active)
    }

    /// Cooperative checkpoint combining [`PauseBarrier`] pause handling with cancellation and
    /// deadline checks.
    ///
    /// On the unpaused fast path this performs zero heap allocations and zero mutex locks. When a
    /// coordinator has requested a pause on the attached [`PauseBarrier`], parks until
    /// [`PauseBarrier::resume`] releases workers and re-checks cancellation/deadline before
    /// returning.
    ///
    /// If the calling thread already holds an [`ActiveWorkerGuard`] from [`Self::enter_active`]
    /// or [`PauseBarrier::enter_active`], use [`Self::checkpoint_active`] instead to avoid
    /// double-registering on the barrier.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if this context's [`CancelToken`] is cancelled or its deadline has
    /// expired before or during the checkpoint.
    #[inline]
    pub fn check_checkpoint(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            return Err(Cancelled);
        }

        if let Some(pause) = &self.pause
            && pause.is_pause_requested()
        {
            self.wait_pause_slow(pause);

            if self.is_cancelled() {
                return Err(Cancelled);
            }
        }

        Ok(())
    }

    /// Cooperative checkpoint for a worker that already holds an [`ActiveWorkerGuard`] on this
    /// context's [`PauseBarrier`].
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if this context is cancelled or expired before or after pausing.
    #[inline]
    pub fn checkpoint_active(&self, guard: &ActiveWorkerGuard<'_>) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            return Err(Cancelled);
        }

        guard.checkpoint();

        if self.is_cancelled() {
            return Err(Cancelled);
        }

        Ok(())
    }

    #[cold]
    fn wait_pause_slow(&self, pause: &PauseBarrier) {
        // `enter_active()` blocks while `pause_requested` is true (counting this thread in
        // `paused_workers`) and immediately unregisters on drop once `resume()` runs.
        let _guard = pause.enter_active();
    }

    /// Convert this context into [`DispatchOptions`] with default zero per-item cost estimate.
    #[must_use]
    #[inline]
    pub fn to_dispatch_options(&self) -> DispatchOptions {
        self.to_dispatch_options_with_est(0)
    }

    /// Convert this context into [`DispatchOptions`] carrying `est_task_us`, priority,
    /// cancellation/deadline token, and lane cap.
    #[must_use]
    #[inline]
    pub fn to_dispatch_options_with_est(&self, est_task_us: u64) -> DispatchOptions {
        let mut opts = match self.priority {
            JobPriority::Interactive => DispatchOptions::interactive(),
            JobPriority::Batch => DispatchOptions::batch(est_task_us),
        };

        opts.est_task_us = est_task_us;
        opts.cancel = self.cancel.clone();
        opts.max_lanes = self.lane_cap;
        opts
    }
}

#[inline]
pub(super) fn touch_exec_context_tls() {
    let _ = THREAD_EXEC_CONTEXT.with(|c| c.borrow().is_some());
}

#[inline]
pub(super) fn replace_thread_exec_context(
    next: Option<Arc<ExecutionContext>>,
) -> Option<Arc<ExecutionContext>> {
    THREAD_EXEC_CONTEXT.with(|c| c.replace(next))
}

#[inline]
pub(super) fn is_current_exec_context_ptr(ctx: &Arc<ExecutionContext>) -> bool {
    THREAD_EXEC_CONTEXT.with(|c| {
        c.borrow()
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, ctx))
    })
}

/// Return a cloned [`Arc<ExecutionContext>`] installed on the calling thread, if any.
#[inline]
pub fn current_execution_context() -> Option<Arc<ExecutionContext>> {
    THREAD_EXEC_CONTEXT.with(|c| c.borrow().clone())
}

/// Inspect the calling thread's active [`ExecutionContext`] without bumping its [`Arc`]
/// reference count or allocating.
///
/// Holds a shared borrow of the thread-local context slot for the duration of `f`; callers may
/// nest [`try_with_current_execution_context`] or [`current_execution_context`] inside `f`, but
/// must not call [`with_execution_context`] re-entrantly from within `f`.
#[inline]
pub fn try_with_current_execution_context<R>(f: impl FnOnce(Option<&ExecutionContext>) -> R) -> R {
    THREAD_EXEC_CONTEXT.with(|c| {
        let borrow = c.borrow();
        f(borrow.as_deref())
    })
}

/// Execute `f` with `ctx` installed as the calling thread's ambient [`ExecutionContext`].
///
/// Synchronizes ambient priority, cooperative [`CancelToken`] (including deadlines), and lane
/// cap narrowing so all inner [`super::WorkScheduler`] dispatches, [`super::Scope::spawn`] tasks,
/// and legacy ambient-context callers inherit `ctx` seamlessly with zero steady-state heap
/// allocations. All previous thread-local state is restored automatically on return or unwind.
pub fn with_execution_context<R>(ctx: &Arc<ExecutionContext>, f: impl FnOnce() -> R) -> R {
    let prev_ctx = replace_thread_exec_context(Some(Arc::clone(ctx)));
    let prev_priority = replace_ambient_priority(Some(ctx.priority()));
    let prev_cancel = replace_ambient_cancel(ctx.cancel_token().clone());
    let prev_lane_cap = ctx.lane_cap().map(narrow_thread_lane_cap);

    struct Restore {
        prev_ctx: Option<Arc<ExecutionContext>>,
        prev_priority: Option<JobPriority>,
        prev_cancel: Option<CancelToken>,
        prev_lane_cap: Option<usize>,
    }

    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = replace_thread_exec_context(self.prev_ctx.take());

            if let Some(old_cap) = self.prev_lane_cap.take() {
                restore_thread_lane_cap(old_cap);
            }

            let _ = replace_ambient_priority(self.prev_priority);

            if let Some(tok) = self.prev_cancel.take() {
                let _ = replace_ambient_cancel(tok);
            }
        }
    }

    let _guard = Restore {
        prev_ctx,
        prev_priority,
        prev_cancel: Some(prev_cancel),
        prev_lane_cap,
    };

    f()
}
