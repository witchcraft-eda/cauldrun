//! Per-lane reusable state ([`LaneDispatch`]) fallible parallel map and traversal methods.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{AutoTuneTimer, CancelPolicy, LaneDispatch, MapCancel, run_with_exec_ctx};
use crate::scheduler::SyncMutPtr;
use crate::scheduler::context::{
    CachePadded, DispatchOptions, TaskContext, is_in_parallel_scope, with_ambient_context,
    with_driver_arena, with_scoped_abort_chunk,
};
use crate::scheduler::deque::par_for_each_range_core;
use cauldrun_core::MemStack;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
    pub fn try_map_index<S, R, E, F>(mut self, n: usize, f: F) -> Result<Vec<R>, E>
    where
        S: Send,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        let exec_ctx = self.dispatch.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || self.try_map_index_inner(n, f))
    }

    fn try_map_index_inner<S, R, E, F>(self, n: usize, f: F) -> Result<Vec<R>, E>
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
    pub fn try_for_each_index<S, E, F>(mut self, n: usize, f: F) -> Result<(), E>
    where
        S: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let exec_ctx = self.dispatch.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || self.try_for_each_index_inner(n, f))
    }

    fn try_for_each_index_inner<S, E, F>(self, n: usize, f: F) -> Result<(), E>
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
