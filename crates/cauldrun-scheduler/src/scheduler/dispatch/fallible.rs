//! Fallible (`try_*`) parallel traversal, mapping, ordered reduction, and fork-join methods on [`Dispatch`].
#![deny(unsafe_op_in_unsafe_fn)]

use super::{AutoTuneTimer, CancelPolicy, Dispatch, run_with_exec_ctx};
use crate::scheduler::SyncMutPtr;
#[cfg(doc)]
use crate::scheduler::WorkScheduler;
use crate::scheduler::context::{
    CancelToken, DispatchOptions, JobPriority, TaskContext, is_in_parallel_scope,
    with_ambient_context, with_driver_arena, with_fission_budget, with_scoped_abort,
    with_scoped_abort_chunk,
};
use crate::scheduler::deque::par_for_each_range_core;
use cauldrun_core::MemStack;
use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

impl<'s, C> Dispatch<'s, C> {
    /// Run `f(index, &mut ctx)` across `0..n`, stopping early on first error or cancellation
    /// and returning the canonical lowest-index `Err(E)`.
    ///
    /// Performs zero heap allocations on the success (`Ok(())`) path in steady state.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` produced by `f`, or the mapped cancellation error when
    /// [`Self::on_cancel`] is attached and the active [`CancelToken`] triggers.
    pub fn try_for_each_index<E, F>(mut self, n: usize, f: F) -> Result<(), E>
    where
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || self.try_for_each_index_inner(n, f))
    }

    fn try_for_each_index_inner<E, F>(self, n: usize, f: F) -> Result<(), E>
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
    pub fn try_map_index<R, E, F>(mut self, n: usize, f: F) -> Result<Vec<R>, E>
    where
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || self.try_map_index_inner(n, f))
    }

    fn try_map_index_inner<R, E, F>(self, n: usize, f: F) -> Result<Vec<R>, E>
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
        mut self,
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
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            self.try_reduce_ordered_index_inner(n, chunk_len, identity, fold, combine)
        })
    }

    fn try_reduce_ordered_index_inner<T, E, Id, Fold, Comb>(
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
    pub fn try_join<A, B, E, FA, FB>(mut self, left: FA, right: FB) -> Result<(A, B), E>
    where
        A: Send,
        B: Send,
        E: Send,
        C: CancelPolicy<E>,
        FA: FnOnce() -> Result<A, E> + Send,
        FB: FnOnce() -> Result<B, E> + Send,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || self.try_join_inner(left, right))
    }

    fn try_join_inner<A, B, E, FA, FB>(self, left: FA, right: FB) -> Result<(A, B), E>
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
