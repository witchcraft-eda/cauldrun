//! Infallible / [`Cancelled`]-returning parallel traversal, mapping, reduction, and join methods on [`Dispatch`].
#![deny(unsafe_op_in_unsafe_fn)]

use super::{AutoTuneTimer, Dispatch, NoCancel, run_with_exec_ctx};
use crate::scheduler::SyncMutPtr;
#[cfg(doc)]
use crate::scheduler::WorkScheduler;
use crate::scheduler::context::{
    CancelToken, Cancelled, DispatchOptions, JobPriority, TaskContext, is_in_parallel_scope,
    with_ambient_context, with_driver_arena, with_fission_budget,
};
use crate::scheduler::worker::SchedulerCore;
use cauldrun_core::{Executor, LANE_ALIGN, MemStack, StackReq};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

impl<'s> Dispatch<'s, NoCancel> {
    /// Execute `f(index, &mut ctx)` across `0..n`.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before all items complete.
    pub fn for_each_index<F>(mut self, n: usize, f: F) -> Result<(), Cancelled>
    where
        F: Fn(usize, &mut TaskContext<'_>) + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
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
        })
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
    pub fn map_index<R, F>(mut self, n: usize, f: F) -> Result<Vec<R>, Cancelled>
    where
        R: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> R + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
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
        })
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
        mut self,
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
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            self.reduce_ordered_index_inner(n, chunk_len, identity, fold, combine)
        })
    }

    fn reduce_ordered_index_inner<T, Id, Fold, Comb>(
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
        mut self,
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
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            self.reduce_deterministic_index_inner(n, leaf_size, identity, fold, combine)
        })
    }

    fn reduce_deterministic_index_inner<T, Id, Fold, Comb>(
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
                core: &SchedulerCore,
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

    /// Zero-allocation SIMD-leaf deterministic fixed-arity binary tree reduction across `0..n`.
    ///
    /// Partitions `0..n` into canonical leaves of size `leaf_size` (`>= 1`), invoking
    /// `fold_range(start..end, ctx)` once per leaf (enabling vectorized slice kernels with zero
    /// per-element cancellation checks). Leaf partials are stored in the driver's reusable
    /// scratch arena (`0` steady-state heap allocations), and upper tree levels are combined in
    /// parallel along the exact canonical binary topology (`left = count / 2`,
    /// `right = count - left`) defined by [`cauldrun_core::DeterministicFold`].
    ///
    /// Guarantees bit-identical IEEE-754 results across `1`, `2`, `4`, `8`, and `auto` lanes,
    /// matching [`cauldrun_core::DeterministicFold::reduce_ranges`] bit-for-bit.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before reduction finishes.
    pub fn reduce_deterministic_ranges<T, Id, FoldRange, Comb>(
        mut self,
        n: usize,
        leaf_size: usize,
        identity: Id,
        fold_range: FoldRange,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        FoldRange: Fn(Range<usize>, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            self.reduce_deterministic_ranges_impl(None, n, leaf_size, identity, fold_range, combine)
        })
    }

    /// Zero-allocation SIMD-leaf deterministic binary tree reduction storing leaf partials in
    /// caller-provided `stack` (falling back to the driver's scratch arena only if `stack` is
    /// smaller than the required leaf-partial layout).
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if the active [`CancelToken`] triggers before reduction finishes.
    pub fn reduce_deterministic_ranges_in<T, Id, FoldRange, Comb>(
        mut self,
        stack: &mut MemStack,
        n: usize,
        leaf_size: usize,
        identity: Id,
        fold_range: FoldRange,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        FoldRange: Fn(Range<usize>, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || {
            self.reduce_deterministic_ranges_impl(
                Some(stack),
                n,
                leaf_size,
                identity,
                fold_range,
                combine,
            )
        })
    }

    fn reduce_deterministic_ranges_impl<T, Id, FoldRange, Comb>(
        self,
        caller_stack: Option<&mut MemStack>,
        n: usize,
        leaf_size: usize,
        identity: Id,
        fold_range: FoldRange,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        FoldRange: Fn(Range<usize>, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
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
            #[allow(clippy::too_many_arguments)]
            fn eval_serial_ranges<T, FoldRange, Comb>(
                core: &SchedulerCore,
                stack: &mut MemStack,
                cancel: &CancelToken,
                leaf_start: usize,
                leaf_count: usize,
                step: usize,
                n: usize,
                fold_range: &FoldRange,
                combine: &Comb,
            ) -> Result<T, Cancelled>
            where
                FoldRange: Fn(Range<usize>, &mut TaskContext<'_>) -> T,
                Comb: Fn(T, T) -> T,
            {
                if leaf_count == 1 {
                    if cancel.is_cancelled() {
                        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
                        return Err(Cancelled);
                    }

                    let start = leaf_start * step;
                    let end = (start + step).min(n);

                    let mut ctx = TaskContext {
                        stack,
                        lane_id: 0,
                        is_fast_core: true,
                        cancel,
                    };

                    let acc = fold_range(start..end, &mut ctx);
                    core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                    return Ok(acc);
                }

                let left_count = leaf_count / 2;
                let right_count = leaf_count - left_count;

                let left = eval_serial_ranges(
                    core, stack, cancel, leaf_start, left_count, step, n, fold_range, combine,
                )?;
                let right = eval_serial_ranges(
                    core,
                    stack,
                    cancel,
                    leaf_start + left_count,
                    right_count,
                    step,
                    n,
                    fold_range,
                    combine,
                )?;

                Ok(combine(left, right))
            }

            let res = with_ambient_context(opts.priority, effective_cancel.clone(), || {
                if let Some(stack) = caller_stack
                    && stack.can_hold(opts.scratch_req)
                {
                    return eval_serial_ranges(
                        &self.scheduler.core,
                        stack,
                        &effective_cancel,
                        0,
                        num_leaves,
                        step,
                        n,
                        &fold_range,
                        &combine,
                    );
                }

                let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                    0
                } else {
                    self.scheduler.core.policy.worker_arena_bytes
                };

                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    eval_serial_ranges(
                        &self.scheduler.core,
                        MemStack::new(arena),
                        &effective_cancel,
                        0,
                        num_leaves,
                        step,
                        n,
                        &fold_range,
                        &combine,
                    )
                })
            });

            if res.is_ok() {
                timer.finish_ok();
            }

            return res;
        }

        let partials_align = std::mem::align_of::<T>().max(LANE_ALIGN);
        let partials_req = StackReq::new_aligned::<MaybeUninit<T>>(num_leaves, partials_align);
        let flags_req =
            StackReq::new_aligned::<AtomicBool>(num_leaves, std::mem::align_of::<AtomicBool>());
        let storage_req = partials_req.and(flags_req);

        struct PartialsGuard<'a, T> {
            base: *mut MaybeUninit<T>,
            flags: &'a [AtomicBool],
        }

        impl<T> Drop for PartialsGuard<'_, T> {
            fn drop(&mut self) {
                for (i, flag) in self.flags.iter().enumerate() {
                    if flag.swap(false, Ordering::AcqRel) {
                        // SAFETY: `flag == true` proves slot `i` was initialized once and not yet
                        // consumed; all workers joined before `PartialsGuard` dropped.
                        unsafe {
                            (*self.base.add(i)).assume_init_drop();
                        }
                    }
                }
            }
        }

        fn combine_tree<T, Comb>(
            exec: Executor<'_>,
            base: SyncMutPtr<MaybeUninit<T>>,
            flags: &[AtomicBool],
            start: usize,
            count: usize,
            combine: &Comb,
        ) -> T
        where
            T: Send,
            Comb: Fn(T, T) -> T + Sync,
        {
            debug_assert!(count >= 1);

            if count == 1 {
                flags[start].store(false, Ordering::Release);
                // SAFETY: Subtree `(start, 1)` exclusively owns slot `start`, which was
                // initialized during leaf evaluation; clearing `flags[start]` prevents double-drop.
                return unsafe { (*base.as_ptr().add(start)).assume_init_read() };
            }

            let left_count = count / 2;
            let right_count = count - left_count;
            let right_start = start + left_count;

            if exec.lanes() <= 1 || count < 4 {
                let left = combine_tree(exec, base, flags, start, left_count, combine);
                let right = combine_tree(exec, base, flags, right_start, right_count, combine);
                return combine(left, right);
            }

            let (left, right) = exec.join(
                MemStack::new(&mut []),
                |le, _| combine_tree(le, base, flags, start, left_count, combine),
                |re, _| combine_tree(re, base, flags, right_start, right_count, combine),
            );

            combine(left, right)
        }

        let pool_lanes = if opts.fast_cores_only || opts.priority == JobPriority::Interactive {
            self.scheduler.effective_fast_lanes()
        } else {
            self.scheduler.effective_total_lanes()
        };
        let combine_lanes = opts
            .max_lanes
            .map_or(pool_lanes, |m| pool_lanes.min(m.max(1)))
            .min(self.scheduler.fast_lanes())
            .min(num_leaves)
            .max(1);
        let combine_exec = self.scheduler.fast_partition_executor(combine_lanes);

        let run_parallel = |storage: &mut MemStack| -> Result<T, Cancelled> {
            let (partials, rest) = storage.make_aligned_uninit::<T>(num_leaves, partials_align);
            let base_ptr = SyncMutPtr::new(partials.as_mut_ptr());
            let (flags, _) = rest.make_with(num_leaves, |_| AtomicBool::new(false));
            let flags_ref: &[AtomicBool] = &flags;

            let _guard = PartialsGuard {
                base: base_ptr.as_ptr(),
                flags: flags_ref,
            };

            self.scheduler.par_for_each_with_options_inner(
                num_leaves,
                opts.clone().with_grain(1),
                false,
                |leaf_idx, ctx| {
                    if ctx.is_cancelled() {
                        return;
                    }

                    let start = leaf_idx * step;
                    let end = (start + step).min(n);
                    let val = fold_range(start..end, ctx);

                    // SAFETY: Each `leaf_idx` in `0..num_leaves` is claimed at most once across
                    // all workers, and all workers join before `partials` is read or dropped.
                    unsafe {
                        base_ptr.as_ptr().add(leaf_idx).write(MaybeUninit::new(val));
                    }

                    flags_ref[leaf_idx].store(true, Ordering::Release);
                },
            )?;

            if !flags_ref.iter().all(|fl| fl.load(Ordering::Acquire)) {
                return Err(Cancelled);
            }

            Ok(combine_tree(
                combine_exec,
                base_ptr,
                flags_ref,
                0,
                num_leaves,
                &combine,
            ))
        };

        let res = if let Some(stack) = caller_stack
            && stack.can_hold(storage_req)
        {
            run_parallel(stack)
        } else {
            with_driver_arena(storage_req.size_bytes(), storage_req, |arena| {
                run_parallel(MemStack::new(arena))
            })
        };

        if res.is_ok() {
            timer.finish_ok();
        }

        res
    }

    /// Run two heterogeneous closures potentially in parallel on [`WorkScheduler`], returning `(A, B)`.
    ///
    /// Inherits configured priority and ambient/explicit cancellation inside both branches without
    /// skipping either branch on cancellation, and executes inline when nested or single-lane.
    pub fn join<A, B, FA, FB>(mut self, left: FA, right: FB) -> (A, B)
    where
        A: Send,
        B: Send,
        FA: FnOnce() -> A + Send,
        FB: FnOnce() -> B + Send,
    {
        let exec_ctx = self.exec_ctx.take();
        run_with_exec_ctx(exec_ctx.as_ref(), || self.join_inner(left, right))
    }

    fn join_inner<A, B, FA, FB>(self, left: FA, right: FB) -> (A, B)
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
