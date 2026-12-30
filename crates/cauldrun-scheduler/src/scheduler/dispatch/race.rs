//! Speculative [`WorkScheduler::race_with_options`] / [`Dispatch::race`] and fast unordered
//! short-circuit [`WorkScheduler::try_for_each_short_circuit_with_options`] /
//! [`Dispatch::try_for_each_short_circuit`] primitives.
//!
//! Both primitives use a stack-allocated lock-free [`WinnerSlot`] whose `claimed` [`AtomicBool`]
//! is wired directly into the scheduler's zero-allocation TLS abort stack (`ACTIVE_SCOPED_ABORT`
//! and `JobPayload::abort_flag`), delivering `< 1 µs` sibling cancellation propagation with
//! `0` heap allocations in steady state.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{AutoTuneTimer, CancelPolicy, Dispatch, NoCancel, run_with_exec_ctx};
use crate::scheduler::WorkScheduler;
use crate::scheduler::context::{
    CancelToken, DispatchOptions, TaskContext, current_ambient_cancel, current_scoped_abort_flag,
    is_in_parallel_scope, is_scoped_abort_active, with_ambient_context, with_driver_arena,
    with_scoped_abort_flag,
};
use crate::scheduler::deque::par_for_each_range_core_with_abort;
use cauldrun_core::MemStack;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};

/// Stack-allocated lock-free single-winner slot supporting panic-safe drop and zero heap
/// allocations.
struct WinnerSlot<T> {
    claimed: AtomicBool,
    ready: AtomicBool,
    value: UnsafeCell<MaybeUninit<(usize, T)>>,
}

// SAFETY: `claimed.compare_exchange(false, true, AcqRel, Acquire)` guarantees at most one thread
// writes `value`, and `ready.store(true, Release)` publishes initialization before `take()` or
// `Drop` reads `value` after all workers have joined.
unsafe impl<T: Send> Sync for WinnerSlot<T> {}

impl<T> WinnerSlot<T> {
    #[inline]
    const fn new() -> Self {
        Self {
            claimed: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    #[inline]
    fn try_claim(&self, idx: usize, val: T) -> bool {
        if self
            .claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            // SAFETY: Winning the `claimed` CAS grants exclusive write access to `self.value`.
            // Moving `(idx, val)` cannot panic, so `ready` is always published before exit.
            unsafe {
                (*self.value.get()).write((idx, val));
            }
            self.ready.store(true, Ordering::Release);
            true
        } else {
            // Unclaimed losing value drops immediately here without leaking.
            false
        }
    }

    #[inline]
    fn take(&mut self) -> Option<(usize, T)> {
        if *self.ready.get_mut() {
            *self.ready.get_mut() = false;
            // SAFETY: `ready == true` proves `value` was initialized once and `&mut self` proves
            // all worker threads have joined. Clearing `ready` prevents double-drop in `Drop`.
            Some(unsafe { self.value.get_mut().assume_init_read() })
        } else {
            None
        }
    }
}

impl<T> Drop for WinnerSlot<T> {
    fn drop(&mut self) {
        if *self.ready.get_mut() {
            // SAFETY: `ready == true` proves `value` was initialized once and not yet taken, and
            // `&mut self` proves all workers have joined before unwinding reaches `Drop`.
            unsafe {
                self.value.get_mut().assume_init_drop();
            }
        }
    }
}

/// `Send + Sync` pointer to an enclosing stack-allocated abort flag for nested speculative races.
#[derive(Clone, Copy)]
struct SyncAbortPtr(*const AtomicBool);

// SAFETY: The target `AtomicBool` is `Sync` and lives in an enclosing synchronous dispatch frame
// that joins all workers before returning or unwinding.
unsafe impl Send for SyncAbortPtr {}
unsafe impl Sync for SyncAbortPtr {}

impl SyncAbortPtr {
    #[inline]
    fn is_tripped(self) -> bool {
        if self.0.is_null() {
            false
        } else {
            // SAFETY: Enclosing dispatch frame outlives this nested dispatch.
            unsafe { &*self.0 }.load(Ordering::Acquire)
        }
    }

    #[inline]
    fn with_nested_guard<R>(self, f: impl FnOnce() -> R) -> R {
        if self.0.is_null() {
            f()
        } else {
            // SAFETY: Enclosing dispatch frame outlives this nested dispatch.
            with_scoped_abort_flag(unsafe { &*self.0 }, f)
        }
    }
}

impl WorkScheduler {
    /// Speculatively execute indexed candidate tasks `0..len` in parallel using ambient fast-tier
    /// priority and cancellation, returning the first `Some(value)` as `Some((winner_idx, value))`.
    ///
    /// As soon as any candidate returns `Some`, every sibling lane observes
    /// `ctx.is_cancelled() == true` in `< 1 µs` and exits cooperatively with zero steady-state
    /// heap allocations.
    pub fn race<T, F>(&self, len: usize, f: F) -> Option<(usize, T)>
    where
        T: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> Option<T> + Sync,
    {
        self.race_with_options(len, DispatchOptions::from_ambient_fast(), f)
    }

    /// Speculatively execute indexed candidate tasks `0..len` in parallel with explicit
    /// [`DispatchOptions`], returning the first `Some(value)` as `Some((winner_idx, value))`.
    ///
    /// The instant any lane produces `Some(val)`, it atomically claims the stack-allocated winner
    /// slot and trips the zero-allocation abort flag so all sibling lanes observe
    /// `ctx.is_cancelled() == true` immediately (`< 1 µs` median) and exit cooperatively.
    ///
    /// Returns `None` if `len == 0`, no candidate succeeds, or the active [`CancelToken`]
    /// cancels before any candidate claims a win. Unreturned values are dropped cleanly,
    /// including on panic unwind.
    pub fn race_with_options<T, F>(
        &self,
        len: usize,
        opts: DispatchOptions,
        f: F,
    ) -> Option<(usize, T)>
    where
        T: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> Option<T> + Sync,
    {
        if len == 0 {
            return None;
        }

        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };

        if effective_cancel.is_cancelled() || is_scoped_abort_active() {
            self.core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }

        if self.should_run_lanes_serially(len, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.core.policy.worker_arena_bytes
            };

            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..len {
                        if effective_cancel.is_cancelled() || is_scoped_abort_active() {
                            self.core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return None;
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        let res = f(i, &mut ctx);
                        self.core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);

                        if let Some(val) = res {
                            return Some((i, val));
                        }
                    }

                    None
                })
            });
        }

        let mut winner = WinnerSlot::<T>::new();
        let parent_abort = SyncAbortPtr(current_scoped_abort_flag());
        let inner_opts = DispatchOptions {
            cancel: effective_cancel.clone(),
            ..opts
        };

        let _ = par_for_each_range_core_with_abort(
            &self.core,
            Some(self),
            len,
            inner_opts,
            false,
            false,
            false,
            Some(&winner.claimed),
            |start, end, ctx| {
                if winner.claimed.load(Ordering::Acquire)
                    || ctx.cancel_token().is_cancelled()
                    || parent_abort.is_tripped()
                {
                    return;
                }

                parent_abort.with_nested_guard(|| {
                    for i in start..end {
                        if winner.claimed.load(Ordering::Acquire)
                            || ctx.cancel_token().is_cancelled()
                            || parent_abort.is_tripped()
                        {
                            break;
                        }

                        if let Some(val) = f(i, ctx) {
                            let _ = winner.try_claim(i, val);
                            break;
                        }
                    }
                });
            },
        );

        let result = winner.take();
        if result.is_none() && effective_cancel.is_cancelled() {
            self.core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
        }

        result
    }

    /// Execute fallible `f(idx, &mut ctx)` across `0..len` using ambient fast-tier priority and
    /// cancellation with unordered first-failure short-circuiting.
    ///
    /// # Errors
    ///
    /// Returns `Err((failing_idx, err))` for the first lane that reports an error.
    pub fn try_for_each_short_circuit<E, F>(&self, len: usize, f: F) -> Result<(), (usize, E)>
    where
        E: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        self.try_for_each_short_circuit_with_options(len, DispatchOptions::from_ambient_fast(), f)
    }

    /// Execute fallible `f(idx, &mut ctx)` across `0..len` with fast unordered first-failure
    /// short-circuiting and explicit [`DispatchOptions`].
    ///
    /// Unlike [`Dispatch::try_for_each_index`] (which waits for lower indices to preserve canonical
    /// lowest-index error ordering), the instant *any* lane returns `Err(err)` this immediately
    /// trips a stack-allocated abort flag so all remaining lanes — regardless of index — observe
    /// `ctx.is_cancelled() == true` in `< 1 µs` and exit cooperatively with zero steady-state
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Returns `Err((failing_idx, err))` for the first lane that claims failure.
    pub fn try_for_each_short_circuit_with_options<E, F>(
        &self,
        len: usize,
        opts: DispatchOptions,
        f: F,
    ) -> Result<(), (usize, E)>
    where
        E: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        self.try_for_each_short_circuit_inner(len, opts, &NoCancel, false, f)
    }

    pub(super) fn try_for_each_short_circuit_inner<E, C, F>(
        &self,
        len: usize,
        opts: DispatchOptions,
        cancel_policy: &C,
        adaptive_grain: bool,
        f: F,
    ) -> Result<(), (usize, E)>
    where
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        if len == 0 {
            return Ok(());
        }

        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };

        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err((
                0,
                cancel_policy
                    .make_cancel_err()
                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"),
            ));
        }

        if self.should_run_lanes_serially(len, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.core.policy.worker_arena_bytes
            };

            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..len {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err((
                                i,
                                cancel_policy
                                    .make_cancel_err()
                                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"),
                            ));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };

                        if let Err(err) = f(i, &mut ctx) {
                            return Err((i, err));
                        }

                        self.core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                    }

                    Ok(())
                })
            });
        }

        let mut first_err = WinnerSlot::<E>::new();
        let parent_abort = SyncAbortPtr(current_scoped_abort_flag());
        let inner_opts = DispatchOptions {
            cancel: effective_cancel.clone(),
            ..opts
        };

        let _ = par_for_each_range_core_with_abort(
            &self.core,
            Some(self),
            len,
            inner_opts,
            false,
            false,
            adaptive_grain,
            Some(&first_err.claimed),
            |start, end, ctx| {
                if first_err.claimed.load(Ordering::Acquire) || parent_abort.is_tripped() {
                    return;
                }

                parent_abort.with_nested_guard(|| {
                    for i in start..end {
                        if first_err.claimed.load(Ordering::Acquire) || parent_abort.is_tripped() {
                            break;
                        }

                        if C::MAPS_CANCEL && ctx.cancel_token().is_cancelled() {
                            let err = cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some");
                            let _ = first_err.try_claim(i, err);
                            break;
                        }

                        if let Err(err) = f(i, ctx) {
                            let _ = first_err.try_claim(i, err);
                            break;
                        }
                    }
                });
            },
        );

        if let Some((idx, err)) = first_err.take() {
            if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                self.core
                    .stats
                    .cancelled_jobs
                    .fetch_add(1, Ordering::Relaxed);
            }
            return Err((idx, err));
        }

        Ok(())
    }
}

impl<'s> Dispatch<'s, NoCancel> {
    /// Speculatively execute indexed candidate tasks `0..len` in parallel and return the first
    /// `Some(value)` as `Some((winner_idx, value))`, cancelling all sibling lanes in `< 1 µs`
    /// with zero steady-state heap allocations.
    pub fn race<T, F>(mut self, len: usize, f: F) -> Option<(usize, T)>
    where
        T: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> Option<T> + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            let opts = self.resolve_opts(len);
            self.scheduler.race_with_options(len, opts, f)
        })
    }
}

impl<'s, C> Dispatch<'s, C> {
    /// Execute fallible `f(idx, &mut ctx)` across `0..len` with fast unordered first-failure
    /// short-circuiting.
    ///
    /// As soon as any lane returns `Err(err)`, all sibling lanes immediately observe
    /// `ctx.is_cancelled() == true` in `< 1 µs` and exit cooperatively with zero steady-state
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Returns `Err((failing_idx, err))` for the first lane that claims failure, or the mapped
    /// cancellation error when [`Self::on_cancel`] is attached and cancellation triggers.
    pub fn try_for_each_short_circuit<E, F>(mut self, len: usize, f: F) -> Result<(), (usize, E)>
    where
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            let adaptive_grain = self.uses_adaptive_grain();
            let opts = self.resolve_opts(len);
            let timer = AutoTuneTimer::start(self.scheduler, self.auto_tune_site, len);

            let res = self.scheduler.try_for_each_short_circuit_inner(
                len,
                opts,
                &self.cancel_policy,
                adaptive_grain,
                f,
            );

            if res.is_ok() {
                timer.finish_ok();
            }

            res
        })
    }
}
