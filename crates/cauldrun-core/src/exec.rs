//! Scoped execution budgets, [`ParallelBackend`] lane fission, and [`Executor`].
//!
//! Persistent worker threads live in external schedulers or thread pools implementing
//! [`ParallelBackend`]. An [`Executor<'a>`] borrows either serial execution ([`Executor::Seq`])
//! or a dynamic parallel backend ([`Executor::Backend`]), while [`crate::Scratch`] remains a
//! separate mutable memory argument supporting both dynamic growth and strict fixed capacity.
#![forbid(unsafe_code)]

use crate::coprocessor::{
    CoprocessorThresholds, KernelPreference, MatrixUnitGovernor, MatrixUnitLease,
};
#[cfg(feature = "std")]
use crate::coprocessor::{Sme2StreamingRegion, default_matrix_governor};
#[cfg(feature = "alloc")]
use crate::scratch::LANE_ALIGN;
use crate::scratch::fission_scratch_req_for_lanes;
#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::sync::Arc;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
#[cfg(feature = "alloc")]
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, Ordering};
use dyn_stack::{MemStack, StackReq};

/// Error returned when a cancellable execution or parallel dispatch aborts cooperatively.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("job cancelled")]
pub struct Cancelled;

/// Strategy governing how parallel [`Executor`] lanes obtain per-lane [`MemStack`] scratch.
///
/// - [`Self::CallerFissured`] (default): slices the caller-supplied [`MemStack`] into disjoint
///   [`crate::LANE_ALIGN`]-byte-aligned regions (`0` worker-arena overhead, ideal on single-NUMA
///   UMA hosts or when the caller controls an exact fixed scratch budget).
/// - [`Self::WorkerLocal`]: runs each participating worker against its own NUMA-pinned persistent
///   scratch arena (`TaskContext::stack`), eliminating cross-NUMA / cross-CCD memory traffic caused
///   by slicing lane 0's driver-allocated buffer across remote sockets.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScratchMode {
    /// Slice the caller-supplied [`MemStack`] across active lanes.
    #[default]
    CallerFissured,
    /// Use each worker's own NUMA-local persistent scratch arena.
    WorkerLocal,
}

/// Object-safe, zero-allocation parallel execution backend backing [`Executor::Backend`].
///
/// Decouples compute kernels from concrete thread-pool or work-stealing scheduler
/// implementations while preserving [`crate::LANE_ALIGN`]-byte-aligned [`MemStack`] fission with
/// zero steady-state heap allocations.
pub trait ParallelBackend: Sync + fmt::Debug {
    /// Total execution lanes available (`>= 1`, including the calling driver thread).
    fn lanes(&self) -> usize;

    /// True if the calling thread is already executing inside an active parallel scope
    /// of this backend.
    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        false
    }

    /// True if execution under this backend has been cooperatively cancelled.
    #[inline]
    fn is_cancelled(&self) -> bool {
        false
    }

    /// Optional hardware matrix-unit governor and threshold provider bound to this backend.
    ///
    /// Returning `None` falls back to the process-wide default governor when the `std` feature
    /// is enabled (and [`CoprocessorThresholds::DEFAULT`] otherwise).
    #[inline]
    fn matrix_governor(&self) -> Option<&dyn MatrixUnitGovernor> {
        None
    }

    /// Override kernel dispatch for this execution.
    #[inline]
    fn kernel_preference(&self) -> KernelPreference {
        KernelPreference::Auto
    }

    /// Compute the [`StackReq`] needed for [`Self::fission_for_each`] or [`Self::join_raw`]
    /// when each lane requires `per_lane` scratch space.
    #[inline]
    fn fission_scratch_req(&self, per_lane: StackReq) -> StackReq {
        fission_scratch_req_for_lanes(self.lanes(), per_lane)
    }

    /// Return the `part_index`-th (`0..total_parts`) disjoint sub-backend for
    /// [`Executor::fission`], or `None` when that partition receives `<= 1` lane
    /// (degrading to [`Executor::Seq`]).
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend>;

    /// Execute `f(index, sub_exec, sub_stack)` for `index in 0..n` across this backend's lanes
    /// using [`crate::LANE_ALIGN`]-byte-aligned disjoint sub-stacks and zero heap allocations.
    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    );

    /// Execute `left` and `right` potentially in parallel on disjoint lane budgets and
    /// [`crate::LANE_ALIGN`]-byte-aligned sub-stacks with zero heap allocations.
    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    );

    /// Execute `f(index, sub_exec, sub_stack)` for `index in 0..n` using each worker's own
    /// NUMA-local scratch arena guaranteed to hold at least `per_lane_req`.
    ///
    /// Backends without persistent per-worker arenas fall back to slicing `fallback_stack`
    /// via [`Self::fission_for_each`].
    fn fission_for_each_local(
        &self,
        n: usize,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        let _ = per_lane_req;
        self.fission_for_each(n, fallback_stack, f);
    }

    /// Execute `left` and `right` potentially in parallel using each worker's own NUMA-local
    /// scratch arena guaranteed to hold at least `per_lane_req`.
    ///
    /// Backends without persistent per-worker arenas fall back to slicing `fallback_stack`
    /// via [`Self::join_raw`].
    fn join_raw_local(
        &self,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let _ = per_lane_req;
        self.join_raw(fallback_stack, left, right);
    }
}

/// Compute partition passed into kernels alongside [`crate::Scratch`] (or `&mut MemStack`).
#[derive(Clone, Copy, Debug)]
pub enum Executor<'a> {
    /// Serial execution on the calling thread (`1` lane, zero synchronization overhead).
    Seq,
    /// Parallel execution delegated to a zero-allocation [`ParallelBackend`].
    Backend(&'a dyn ParallelBackend),
}

/// Disjoint child [`Executor`] budgets produced by [`Executor::fission`].
#[derive(Clone, Debug)]
pub struct Fission<'a> {
    backend: Option<&'a dyn ParallelBackend>,
    next_index: usize,
    total_parts: usize,
}

impl<'a> Iterator for Fission<'a> {
    type Item = Executor<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_index >= self.total_parts {
            return None;
        }

        let idx = self.next_index;
        self.next_index += 1;

        match self.backend {
            None => Some(Executor::Seq),
            Some(b) => match b.fission_part(idx, self.total_parts) {
                Some(sub) => Some(Executor::Backend(sub)),
                None => Some(Executor::Seq),
            },
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.total_parts.saturating_sub(self.next_index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for Fission<'_> {
    fn len(&self) -> usize {
        self.total_parts.saturating_sub(self.next_index)
    }
}

impl<'a> Executor<'a> {
    /// Wrap any [`ParallelBackend`] into an [`Executor`], preserving its capability hooks even on
    /// single-lane partitions while [`Self::is_seq`] reports `true` whenever `lanes() <= 1`.
    #[inline]
    pub fn from_backend(backend: &'a dyn ParallelBackend) -> Self {
        Self::Backend(backend)
    }

    /// Total execution lanes available (`1` for [`Executor::Seq`]).
    #[inline]
    pub fn lanes(self) -> usize {
        match self {
            Self::Seq => 1,
            Self::Backend(b) => b.lanes().max(1),
        }
    }

    /// True if this executor runs strictly serially on the calling thread (`lanes() <= 1`).
    #[inline]
    pub fn is_seq(self) -> bool {
        self.lanes() <= 1
    }

    /// True if the calling thread is currently inside an active parallel scope of this
    /// executor's backend.
    #[inline]
    pub fn is_in_parallel_scope(self) -> bool {
        match self {
            Self::Seq => false,
            Self::Backend(b) => b.is_in_parallel_scope(),
        }
    }

    /// True if execution under this executor has been cooperatively cancelled.
    #[inline]
    pub fn is_cancelled(self) -> bool {
        match self {
            Self::Seq => false,
            Self::Backend(b) => b.is_cancelled(),
        }
    }

    /// Check cooperative cancellation at an algorithm boundary.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] when [`Self::is_cancelled`] is `true`.
    #[inline]
    pub fn check_cancelled(self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    /// Return the hardware matrix-unit governor bound to this executor, falling back to the
    /// process-wide default governor when the `std` feature is enabled.
    #[inline]
    pub fn matrix_governor(self) -> Option<&'a (dyn MatrixUnitGovernor + 'a)> {
        #[cfg(feature = "std")]
        let fallback = || default_matrix_governor().map(|g| g as &'a (dyn MatrixUnitGovernor + 'a));

        #[cfg(not(feature = "std"))]
        let fallback = || None;

        match self {
            Self::Seq => fallback(),
            Self::Backend(b) => b.matrix_governor().or_else(fallback),
        }
    }

    /// Notify the backend's governor of a batched coprocessor operation.
    #[inline]
    pub fn record_batch(self) {
        if let Some(g) = self.matrix_governor() {
            g.record_batch();
        }
    }

    /// Return the backend's dispatch override, or [`KernelPreference::Auto`] for serial work.
    #[inline]
    pub fn kernel_preference(self) -> KernelPreference {
        match self {
            Self::Seq => KernelPreference::Auto,
            Self::Backend(backend) => backend.kernel_preference(),
        }
    }

    /// Return calibrated coprocessor crossover thresholds for this executor.
    #[inline]
    pub fn coprocessor_thresholds(self) -> CoprocessorThresholds {
        self.matrix_governor().map_or(
            CoprocessorThresholds::DEFAULT,
            MatrixUnitGovernor::thresholds,
        )
    }

    /// Non-blocking attempt to acquire a shared hardware matrix-unit lease.
    #[inline]
    pub fn try_acquire_matrix_unit(self) -> Option<MatrixUnitLease<'a>> {
        match self.matrix_governor() {
            Some(gov) => gov.try_acquire(),
            None => Some(MatrixUnitLease::unthrottled()),
        }
    }

    /// Acquire a shared hardware matrix-unit lease, or return `None` when saturated and
    /// `work_flops` should spill onto per-core vector SIMD.
    #[inline]
    pub fn acquire_matrix_unit_or_spill(self, work_flops: usize) -> Option<MatrixUnitLease<'a>> {
        match self.matrix_governor() {
            Some(gov) => gov.acquire_or_spill(work_flops),
            None => Some(MatrixUnitLease::unthrottled()),
        }
    }

    /// Enter a thread-local [`Sme2StreamingRegion`] governed by this executor's matrix-unit
    /// governor so fused multi-kernel chains amortize permit & `smstart`/`smstop` boundaries.
    #[cfg(feature = "std")]
    #[inline]
    pub fn enter_streaming_region(self) -> Sme2StreamingRegion<'a> {
        if let Some(nested) = Sme2StreamingRegion::enter_nested() {
            return nested;
        }

        let lease = match self.matrix_governor() {
            Some(gov) => gov
                .acquire_or_spill(usize::MAX)
                .unwrap_or_else(MatrixUnitLease::unthrottled),
            None => MatrixUnitLease::unthrottled(),
        };

        Sme2StreamingRegion::from_lease(lease)
    }

    /// Non-blocking attempt to enter a thread-local [`Sme2StreamingRegion`] governed by this
    /// executor's matrix-unit governor.
    #[cfg(feature = "std")]
    #[inline]
    pub fn try_enter_streaming_region(self) -> Option<Sme2StreamingRegion<'a>> {
        if let Some(nested) = Sme2StreamingRegion::enter_nested() {
            return Some(nested);
        }

        let lease = self.try_acquire_matrix_unit()?;
        Some(Sme2StreamingRegion::from_lease(lease))
    }

    /// Divide the total lane budget, including the driver, among `parts` children.
    ///
    /// The iterator always yields `parts` executors. If there are more parts than
    /// lanes, all children are serial and the caller must limit concurrency.
    #[inline]
    pub fn fission(self, parts: usize) -> Fission<'a> {
        let backend = match self {
            Self::Seq => None,
            Self::Backend(b) => Some(b),
        };

        Fission {
            backend,
            next_index: 0,
            total_parts: parts,
        }
    }

    /// Compute the [`StackReq`] needed for [`Self::fission_for_each`] (or [`Self::join`])
    /// when each lane requires `per_lane` scratch space.
    #[inline]
    pub fn fission_scratch_req(self, per_lane: StackReq) -> StackReq {
        match self {
            Self::Seq => per_lane,
            Self::Backend(b) if b.lanes() <= 1 => per_lane,
            Self::Backend(b) => b.fission_scratch_req(per_lane),
        }
    }

    /// Compute the caller-side [`StackReq`] needed under `mode` when each lane requires
    /// `per_lane` scratch space.
    ///
    /// Under [`ScratchMode::WorkerLocal`], remote workers draw from their own NUMA-local arenas,
    /// so the caller only needs enough fallback storage for a single lane (`per_lane`).
    #[inline]
    pub fn fission_scratch_req_with_mode(self, per_lane: StackReq, mode: ScratchMode) -> StackReq {
        match mode {
            ScratchMode::CallerFissured => self.fission_scratch_req(per_lane),
            ScratchMode::WorkerLocal => per_lane,
        }
    }

    /// Execute `f(index, sub_exec, sub_stack)` for `index in 0..n`.
    ///
    /// - A single item or a single lane runs inline with the original stack and zero
    ///   synchronization while preserving any backend capabilities on `self`.
    /// - Otherwise, slices `stack` into [`crate::LANE_ALIGN`]-byte-aligned disjoint sub-stacks
    ///   and partitions the total lane budget without allocating.
    pub fn fission_for_each<F>(self, n: usize, stack: &mut MemStack, f: F)
    where
        F: Fn(usize, Executor<'_>, &mut MemStack) + Sync,
    {
        if n == 0 {
            return;
        }

        if n == 1 {
            f(0, self, stack);
            return;
        }

        match self {
            Self::Seq => {
                for i in 0..n {
                    f(i, Executor::Seq, stack);
                }
            }
            Self::Backend(b) if b.lanes() <= 1 => {
                for i in 0..n {
                    f(i, self, stack);
                }
            }
            Self::Backend(b) => b.fission_for_each(n, stack, &f),
        }
    }

    /// Execute `f(index, sub_exec, sub_stack)` for `index in 0..n` using each worker's own
    /// NUMA-local scratch arena sized for at least `per_lane_req`.
    ///
    /// When `self` runs serially (or on a backend without worker-local arenas), `fallback_stack`
    /// is used directly.
    pub fn fission_for_each_local<F>(
        self,
        n: usize,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        f: F,
    ) where
        F: Fn(usize, Executor<'_>, &mut MemStack) + Sync,
    {
        if n == 0 {
            return;
        }

        if n == 1 {
            f(0, self, fallback_stack);
            return;
        }

        match self {
            Self::Seq => {
                for i in 0..n {
                    f(i, Executor::Seq, fallback_stack);
                }
            }
            Self::Backend(b) if b.lanes() <= 1 => {
                for i in 0..n {
                    f(i, self, fallback_stack);
                }
            }
            Self::Backend(b) => b.fission_for_each_local(n, per_lane_req, fallback_stack, &f),
        }
    }

    /// Execute `f(index, sub_exec, sub_stack)` for `index in 0..n` selecting between
    /// [`ScratchMode::CallerFissured`] and [`ScratchMode::WorkerLocal`].
    pub fn fission_for_each_with_mode<F>(
        self,
        n: usize,
        mode: ScratchMode,
        per_lane_req: StackReq,
        stack: &mut MemStack,
        f: F,
    ) where
        F: Fn(usize, Executor<'_>, &mut MemStack) + Sync,
    {
        match mode {
            ScratchMode::CallerFissured => self.fission_for_each(n, stack, f),
            ScratchMode::WorkerLocal => self.fission_for_each_local(n, per_lane_req, stack, f),
        }
    }

    /// Run two closures potentially in parallel on disjoint lane partitions using each worker's
    /// own NUMA-local scratch arena sized for at least `per_lane_req`.
    pub fn join_local<A, B, RA, RB>(
        self,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        fa: A,
        fb: B,
    ) -> (RA, RB)
    where
        A: FnOnce(Executor<'_>, &mut MemStack) -> RA + Send,
        B: FnOnce(Executor<'_>, &mut MemStack) -> RB + Send,
        RA: Send,
        RB: Send,
    {
        match self {
            Self::Seq => {
                let ra = fa(Executor::Seq, fallback_stack);
                let rb = fb(Executor::Seq, fallback_stack);
                (ra, rb)
            }
            Self::Backend(b) if b.lanes() <= 1 => {
                let ra = fa(self, fallback_stack);
                let rb = fb(self, fallback_stack);
                (ra, rb)
            }
            Self::Backend(b) => {
                let mut fa_opt = Some(fa);
                let mut fb_opt = Some(fb);
                let mut ra_opt: Option<RA> = None;
                let mut rb_opt: Option<RB> = None;

                let mut left_fn = |sub_exec: Executor<'_>, sub_stack: &mut MemStack| {
                    let func = fa_opt.take().expect("join_local left closure invoked once");
                    ra_opt = Some(func(sub_exec, sub_stack));
                };

                let mut right_fn = |sub_exec: Executor<'_>, sub_stack: &mut MemStack| {
                    let func = fb_opt
                        .take()
                        .expect("join_local right closure invoked once");
                    rb_opt = Some(func(sub_exec, sub_stack));
                };

                b.join_raw_local(per_lane_req, fallback_stack, &mut left_fn, &mut right_fn);

                (
                    ra_opt.expect("join_local left result"),
                    rb_opt.expect("join_local right result"),
                )
            }
        }
    }

    /// Run two closures potentially in parallel on disjoint lane partitions and
    /// [`crate::LANE_ALIGN`]-byte-aligned sub-stacks, with zero heap allocation.
    pub fn join<A, B, RA, RB>(self, stack: &mut MemStack, fa: A, fb: B) -> (RA, RB)
    where
        A: FnOnce(Executor<'_>, &mut MemStack) -> RA + Send,
        B: FnOnce(Executor<'_>, &mut MemStack) -> RB + Send,
        RA: Send,
        RB: Send,
    {
        match self {
            Self::Seq => {
                let ra = fa(Executor::Seq, stack);
                let rb = fb(Executor::Seq, stack);
                (ra, rb)
            }
            Self::Backend(b) if b.lanes() <= 1 => {
                let ra = fa(self, stack);
                let rb = fb(self, stack);
                (ra, rb)
            }
            Self::Backend(b) => {
                let mut fa_opt = Some(fa);
                let mut fb_opt = Some(fb);
                let mut ra_opt: Option<RA> = None;
                let mut rb_opt: Option<RB> = None;

                let mut left_fn = |sub_exec: Executor<'_>, sub_stack: &mut MemStack| {
                    let func = fa_opt.take().expect("join left closure invoked once");
                    ra_opt = Some(func(sub_exec, sub_stack));
                };
                let mut right_fn = |sub_exec: Executor<'_>, sub_stack: &mut MemStack| {
                    let func = fb_opt.take().expect("join right closure invoked once");
                    rb_opt = Some(func(sub_exec, sub_stack));
                };

                b.join_raw(stack, &mut left_fn, &mut right_fn);

                (
                    ra_opt.expect("join left result"),
                    rb_opt.expect("join right result"),
                )
            }
        }
    }

    /// Run two fallible closures potentially in parallel on disjoint lane partitions and
    /// [`crate::LANE_ALIGN`]-byte-aligned sub-stacks, with zero heap allocation.
    ///
    /// If one branch returns `Err` before the sibling starts, the sibling is skipped. When both
    /// branches fail, `left`'s error is returned deterministically.
    ///
    /// # Errors
    ///
    /// Returns `left`'s error if `left` fails, otherwise `right`'s error.
    pub fn try_join<A, B, RA, RB, E>(
        self,
        stack: &mut MemStack,
        fa: A,
        fb: B,
    ) -> Result<(RA, RB), E>
    where
        A: FnOnce(Executor<'_>, &mut MemStack) -> Result<RA, E> + Send,
        B: FnOnce(Executor<'_>, &mut MemStack) -> Result<RB, E> + Send,
        RA: Send,
        RB: Send,
        E: Send,
    {
        match self {
            Self::Seq => {
                let ra = fa(Executor::Seq, stack)?;
                let rb = fb(Executor::Seq, stack)?;
                Ok((ra, rb))
            }
            Self::Backend(b) if b.lanes() <= 1 => {
                let ra = fa(self, stack)?;
                let rb = fb(self, stack)?;
                Ok((ra, rb))
            }
            Self::Backend(_) => {
                let aborted = AtomicBool::new(false);

                let (res_a, res_b) = self.join(
                    stack,
                    |sub_exec, sub_stack| {
                        let out = fa(sub_exec, sub_stack);
                        if out.is_err() {
                            aborted.store(true, Ordering::Release);
                        }
                        out
                    },
                    |sub_exec, sub_stack| {
                        if aborted.load(Ordering::Acquire) {
                            return None;
                        }

                        let out = fb(sub_exec, sub_stack);
                        if out.is_err() {
                            aborted.store(true, Ordering::Release);
                        }
                        Some(out)
                    },
                );

                match (res_a, res_b) {
                    (Err(e), _) => Err(e),
                    (Ok(_), Some(Err(e))) => Err(e),
                    (Ok(a), Some(Ok(b))) => Ok((a, b)),
                    (Ok(_), None) => unreachable!("right branch only skipped when left errored"),
                }
            }
        }
    }

    /// Fallible variant of [`Self::fission_for_each`], returning the canonical lowest-index `Err(E)`.
    ///
    /// Once any index `k` fails, unstarted indices `i >= k` are skipped immediately so sibling
    /// lanes stop work early while lower indices `< k` complete for deterministic error ordering.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` produced by `f`.
    #[cfg(feature = "std")]
    pub fn try_fission_for_each<E, F>(self, n: usize, stack: &mut MemStack, f: F) -> Result<(), E>
    where
        E: Send,
        F: Fn(usize, Executor<'_>, &mut MemStack) -> Result<(), E> + Sync,
    {
        use core::sync::atomic::AtomicUsize;
        use std::sync::Mutex;

        if n == 0 {
            return Ok(());
        }

        if n == 1 {
            return f(0, self, stack);
        }

        if self.is_seq() {
            for i in 0..n {
                f(i, self, stack)?;
            }
            return Ok(());
        }

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);

        self.fission_for_each(n, stack, |i, sub_exec, sub_stack| {
            if i >= first_err_idx.load(Ordering::Acquire) {
                return;
            }

            if let Err(err) = f(i, sub_exec, sub_stack) {
                first_err_idx.fetch_min(i, Ordering::AcqRel);

                let mut guard = first_err
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if guard.as_ref().is_none_or(|(prev, _)| i < *prev) {
                    *guard = Some((i, err));
                }
            }
        });

        match first_err
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            Some((_, err)) => Err(err),
            None => Ok(()),
        }
    }
}

/// Configuration for thread-count-invariant fixed-arity binary tree reductions.
///
/// Partitions `0..len` into fixed leaves of size [`Self::leaf_size`] and reduces the leaf
/// accumulators along a canonical balanced binary tree (`left = count / 2`, `right = count - left`)
/// whose shape depends **solely** on `(len, leaf_size)` — never on active worker count or
/// work-stealing schedule. This guarantees bit-identical IEEE-754 floating-point outputs across
/// `1`, `2`, `4`, `8`, and `auto` lanes while providing $O(\log_2 M)$ pairwise rounding error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicFold {
    leaf_size: usize,
}

impl Default for DeterministicFold {
    #[inline]
    fn default() -> Self {
        Self::new(Self::DEFAULT_LEAF_SIZE)
    }
}

impl DeterministicFold {
    /// Default leaf size (`64` items) balancing cache locality with parallel tree width.
    pub const DEFAULT_LEAF_SIZE: usize = 64;

    /// Construct a deterministic fold with the given fixed leaf size (`>= 1`).
    #[inline]
    pub const fn new(leaf_size: usize) -> Self {
        Self {
            leaf_size: if leaf_size == 0 { 1 } else { leaf_size },
        }
    }

    /// Configured fixed leaf size (`>= 1`).
    #[inline]
    pub const fn leaf_size(self) -> usize {
        self.leaf_size
    }

    /// Number of fixed leaves covering `len` items (`0` when `len == 0`).
    #[inline]
    pub const fn leaf_count(self, len: usize) -> usize {
        len.div_ceil(self.leaf_size)
    }

    /// Minimum [`StackReq`] needed to store all canonical leaf partials of type `T` for `len` items.
    #[inline]
    pub fn partials_stack_req<T>(self, len: usize) -> StackReq {
        let leaves = self.leaf_count(len);
        if leaves == 0 {
            return StackReq::EMPTY;
        }

        let align = core::mem::align_of::<T>().max(crate::scratch::LANE_ALIGN);
        StackReq::new_aligned::<T>(leaves, align)
    }

    /// Reduce pre-computed leaf accumulators in canonical balanced binary tree order
    /// (`left = count / 2`, `right = count - left`), returning `identity()` if `leaves` is empty.
    #[cfg(feature = "alloc")]
    pub fn reduce_leaves<T, Id, Comb>(self, leaves: Vec<T>, identity: Id, combine: Comb) -> T
    where
        Id: Fn() -> T,
        Comb: Fn(T, T) -> T,
    {
        fn reduce_iter<T, Comb>(
            iter: &mut alloc::vec::IntoIter<T>,
            count: usize,
            combine: &Comb,
        ) -> T
        where
            Comb: Fn(T, T) -> T,
        {
            debug_assert!(count >= 1);
            if count == 1 {
                return iter.next().expect("canonical tree leaf present");
            }

            let left_count = count / 2;
            let right_count = count - left_count;
            let left = reduce_iter(iter, left_count, combine);
            let right = reduce_iter(iter, right_count, combine);
            combine(left, right)
        }

        let count = leaves.len();
        if count == 0 {
            return identity();
        }

        let mut iter = leaves.into_iter();
        reduce_iter(&mut iter, count, &combine)
    }

    /// Evaluate and reduce `0..n` along the canonical fixed-arity binary tree using range-based
    /// leaves (`Range<usize>`), allowing SIMD slice kernels with zero per-element overhead and
    /// zero heap allocation.
    ///
    /// Each canonical leaf receives its exact contiguous index range `start..end`
    /// (`end - start <= self.leaf_size()`) and returns its leaf accumulator `T`. Upper tree nodes
    /// combine pairs strictly along the canonical balanced binary topology
    /// (`left = count / 2`, `right = count - left`), guaranteeing bit-identical IEEE-754 outputs
    /// across any lane count.
    pub fn reduce_ranges<T, Id, FoldRange, Comb>(
        self,
        exec: Executor<'_>,
        stack: &mut MemStack,
        n: usize,
        identity: Id,
        fold_range: FoldRange,
        combine: Comb,
    ) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        FoldRange: Fn(core::ops::Range<usize>, &mut MemStack) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        #[allow(clippy::too_many_arguments)]
        fn eval_tree<T, FoldRange, Comb>(
            exec: Executor<'_>,
            stack: &mut MemStack,
            leaf_start: usize,
            leaf_count: usize,
            leaf_size: usize,
            total_len: usize,
            fold_range: &FoldRange,
            combine: &Comb,
        ) -> T
        where
            T: Send,
            FoldRange: Fn(core::ops::Range<usize>, &mut MemStack) -> T + Sync,
            Comb: Fn(T, T) -> T + Sync,
        {
            debug_assert!(leaf_count >= 1);

            if leaf_count == 1 {
                let start = leaf_start * leaf_size;
                let end = (start + leaf_size).min(total_len);
                return fold_range(start..end, stack);
            }

            let left_count = leaf_count / 2;
            let right_count = leaf_count - left_count;
            let right_start = leaf_start + left_count;

            if exec.lanes() <= 1 {
                let left = eval_tree(
                    exec, stack, leaf_start, left_count, leaf_size, total_len, fold_range, combine,
                );
                let right = eval_tree(
                    exec,
                    stack,
                    right_start,
                    right_count,
                    leaf_size,
                    total_len,
                    fold_range,
                    combine,
                );
                return combine(left, right);
            }

            let (left, right) = exec.join(
                stack,
                |sub_exec, sub_stack| {
                    eval_tree(
                        sub_exec, sub_stack, leaf_start, left_count, leaf_size, total_len,
                        fold_range, combine,
                    )
                },
                |sub_exec, sub_stack| {
                    eval_tree(
                        sub_exec,
                        sub_stack,
                        right_start,
                        right_count,
                        leaf_size,
                        total_len,
                        fold_range,
                        combine,
                    )
                },
            );

            combine(left, right)
        }

        if n == 0 {
            return identity();
        }

        let leaves = self.leaf_count(n);
        eval_tree(
            exec,
            stack,
            0,
            leaves,
            self.leaf_size,
            n,
            &fold_range,
            &combine,
        )
    }

    /// Evaluate and reduce `0..n` along the canonical fixed-arity binary tree using `exec` and
    /// `stack`, with zero heap allocation and bit-identical results across any lane count.
    pub fn reduce_index<T, Id, Fold, Comb>(
        self,
        exec: Executor<'_>,
        stack: &mut MemStack,
        n: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, usize, &mut MemStack) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        self.reduce_ranges(
            exec,
            stack,
            n,
            &identity,
            |range, s| {
                let mut acc = identity();

                for i in range {
                    acc = fold(acc, i, s);
                }

                acc
            },
            combine,
        )
    }

    /// Evaluate and reduce `slice` along the canonical fixed-arity binary tree using `exec`.
    pub fn reduce_slice<Item, T, Id, Fold, Comb>(
        self,
        exec: Executor<'_>,
        stack: &mut MemStack,
        slice: &[Item],
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> T
    where
        Item: Sync,
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, &Item, &mut MemStack) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        self.reduce_index(
            exec,
            stack,
            slice.len(),
            identity,
            |acc, i, s| fold(acc, &slice[i], s),
            combine,
        )
    }
}

/// Serial replay [`ParallelBackend`] executing on the calling thread in exact partition order.
///
/// Mirrors the lane-budget subdivision (`fission`, `fission_for_each`, `join`) and
/// [`crate::LANE_ALIGN`]-byte-aligned [`MemStack`] slicing of a multi-threaded `lanes`-lane
/// backend on a single thread so recursive tree reductions and parallel algorithms reproduce
/// bit-for-bit deterministically without spawning worker threads.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct DeterministicBackend {
    lanes: usize,
    preference: KernelPreference,
    lower: Box<[Arc<DeterministicBackend>]>,
}

#[cfg(feature = "alloc")]
impl DeterministicBackend {
    /// Construct a single-threaded replay backend simulating `lanes` (`>= 1`) parallel lanes.
    pub fn new(lanes: usize) -> Self {
        Self::with_preference(lanes, KernelPreference::Auto)
    }

    /// Construct a replay backend with an explicit [`KernelPreference`] override.
    pub fn with_preference(lanes: usize, preference: KernelPreference) -> Self {
        let lanes = lanes.max(1);
        let mut nodes: Vec<Arc<DeterministicBackend>> = Vec::with_capacity(lanes);

        for count in 1..=lanes {
            let lower: Box<[Arc<DeterministicBackend>]> = nodes.iter().cloned().collect();
            nodes.push(Arc::new(Self {
                lanes: count,
                preference,
                lower,
            }));
        }

        let top = nodes.pop().expect("lanes >= 1");
        Arc::try_unwrap(top).unwrap_or_else(|arc| (*arc).clone())
    }

    /// Borrow an [`Executor`] backed by this deterministic replay backend.
    #[inline]
    pub fn executor(&self) -> Executor<'_> {
        Executor::from_backend(self)
    }

    #[inline]
    fn boundary(index: usize, lanes: usize, parts: usize) -> usize {
        ((index as u128 * lanes as u128) / parts as u128) as usize
    }

    #[inline]
    fn sub_lanes(&self, count: usize) -> Option<&dyn ParallelBackend> {
        if count == 0 || count > self.lanes {
            None
        } else if count == self.lanes {
            Some(self)
        } else {
            Some(&*self.lower[count - 1])
        }
    }

    fn slice_lane_storage(stack: &mut MemStack, lanes: usize) -> (&mut [MaybeUninit<u8>], usize) {
        let pad = stack.as_ptr().align_offset(LANE_ALIGN);
        let usable = stack.len_bytes().saturating_sub(pad);
        let stride = (usable / lanes) & !(LANE_ALIGN - 1);

        if stride == 0 {
            return (&mut [], 0);
        }

        let (buf, _) = stack.make_aligned_uninit::<u8>(lanes * stride, LANE_ALIGN);
        (buf, stride)
    }
}

#[cfg(feature = "alloc")]
impl ParallelBackend for DeterministicBackend {
    #[inline]
    fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline]
    fn kernel_preference(&self) -> KernelPreference {
        self.preference
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }

        let lo = Self::boundary(part_index, self.lanes, total_parts);
        let hi = Self::boundary(part_index + 1, self.lanes, total_parts);
        let share = hi.saturating_sub(lo).max(1);

        self.sub_lanes(share)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        if n == 0 {
            return;
        }

        if n == 1 || self.lanes <= 1 {
            let sub = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            for i in 0..n {
                f(i, sub, stack);
            }
            return;
        }

        let (buf, stride) = Self::slice_lane_storage(stack, self.lanes);

        if n < self.lanes {
            let mut rest = buf;
            for i in 0..n {
                let lo = Self::boundary(i, self.lanes, n);
                let hi = Self::boundary(i + 1, self.lanes, n);
                let share = hi - lo;
                let (part, tail) = rest.split_at_mut(share * stride);
                rest = tail;

                let exec = self
                    .sub_lanes(share)
                    .map_or(Executor::Seq, Executor::Backend);
                f(i, exec, MemStack::new(part));
            }
        } else {
            let (lane0, _) = buf.split_at_mut(stride);
            let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            for i in 0..n {
                f(i, exec, MemStack::new(lane0));
            }
        }
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        if self.lanes <= 1 {
            let sub = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            left(sub, stack);
            right(sub, stack);
            return;
        }

        let left_lanes = self.lanes / 2;
        let right_lanes = self.lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, Executor::Backend);
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, Executor::Backend);

        let (buf, stride) = Self::slice_lane_storage(stack, self.lanes);
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);

        left(left_exec, MemStack::new(left_buf));
        right(right_exec, MemStack::new(right_buf));
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::LANE_ALIGN;
    use alloc::boxed::Box;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use dyn_stack::MemBuffer;

    #[derive(Debug)]
    struct MockSerialBackend {
        lanes: usize,
        sub: Option<Box<MockSerialBackend>>,
    }

    impl ParallelBackend for MockSerialBackend {
        fn lanes(&self) -> usize {
            self.lanes
        }

        fn fission_part(
            &self,
            part_index: usize,
            total_parts: usize,
        ) -> Option<&dyn ParallelBackend> {
            if total_parts == 0 || part_index >= total_parts {
                return None;
            }
            if total_parts == 1 {
                return Some(self);
            }
            if part_index == 0 {
                self.sub.as_deref().map(|s| s as &dyn ParallelBackend)
            } else {
                None
            }
        }

        fn fission_for_each(
            &self,
            n: usize,
            stack: &mut MemStack,
            f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
        ) {
            for i in 0..n {
                f(i, Executor::Seq, stack);
            }
        }

        fn join_raw(
            &self,
            stack: &mut MemStack,
            left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
            right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        ) {
            left(Executor::Seq, stack);
            right(Executor::Seq, stack);
        }
    }

    #[test]
    fn sequential_fission_preserves_exact_size_and_partition_count() {
        let mut iter = Executor::Seq.fission(3);
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.size_hint(), (3, Some(3)));

        let first = iter.next().unwrap();
        assert!(first.is_seq());
        assert_eq!(iter.len(), 2);

        let rest: Vec<_> = iter.collect();
        assert_eq!(rest.len(), 2);
        assert!(rest.iter().all(|e| e.is_seq()));
    }

    #[test]
    fn seq_executor_runs_serially_with_zero_sync() {
        let mut buf = MemBuffer::new(StackReq::new::<u64>(64));
        let stack = MemStack::new(&mut buf);
        let exec = Executor::Seq;

        assert_eq!(exec.lanes(), 1);
        assert!(exec.is_seq());
        assert!(!exec.is_in_parallel_scope());
        assert!(exec.check_cancelled().is_ok());

        let count = AtomicUsize::new(0);
        exec.fission_for_each(5, stack, |i, sub_exec, sub_stack| {
            assert!(sub_exec.is_seq());
            let (slice, _) = sub_stack.make_aligned_uninit::<u64>(16, 8);
            slice[0].write(i as u64);
            count.fetch_add(1, Ordering::Relaxed);
        });

        assert_eq!(count.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn mock_backend_delegates_join_and_fission_without_threads() {
        let single = MockSerialBackend {
            lanes: 1,
            sub: None,
        };
        assert!(Executor::from_backend(&single).is_seq());

        let backend = MockSerialBackend {
            lanes: 4,
            sub: Some(Box::new(MockSerialBackend {
                lanes: 2,
                sub: None,
            })),
        };
        let exec = Executor::from_backend(&backend);

        assert_eq!(exec.lanes(), 4);
        assert!(!exec.is_seq());

        let fission = exec.fission(3);
        assert_eq!(fission.len(), 3);
        let parts: Vec<_> = fission.map(Executor::lanes).collect();
        assert_eq!(parts, vec![2, 1, 1]);

        let per_lane = StackReq::new_aligned::<f64>(16, LANE_ALIGN);
        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
        let (a, b) = exec.join(MemStack::new(&mut buf), |_, _| 19usize, |_, _| 23usize);

        assert_eq!(a + b, 42);
    }

    #[test]
    fn backend_matrix_governor_capability_routes_thresholds_and_leases() {
        #[derive(Debug)]
        struct LocalGov {
            batches: AtomicUsize,
            releases: AtomicUsize,
            thresholds: CoprocessorThresholds,
        }

        impl MatrixUnitGovernor for LocalGov {
            fn record_batch(&self) {
                self.batches.fetch_add(1, Ordering::Relaxed);
            }

            fn release(&self, _reentrant: bool) {
                self.releases.fetch_add(1, Ordering::Relaxed);
            }

            fn thresholds(&self) -> CoprocessorThresholds {
                self.thresholds
            }

            fn try_acquire(&self) -> Option<MatrixUnitLease<'_>> {
                Some(MatrixUnitLease::new(self, false))
            }

            fn acquire_or_spill(&self, work_flops: usize) -> Option<MatrixUnitLease<'_>> {
                (work_flops > self.thresholds.vector_spillover_max_flops)
                    .then(|| MatrixUnitLease::new(self, false))
            }
        }

        #[derive(Debug)]
        struct GovernedBackend(LocalGov);

        impl ParallelBackend for GovernedBackend {
            fn lanes(&self) -> usize {
                1
            }

            fn matrix_governor(&self) -> Option<&dyn MatrixUnitGovernor> {
                Some(&self.0)
            }

            fn fission_part(&self, _: usize, _: usize) -> Option<&dyn ParallelBackend> {
                None
            }

            fn fission_for_each(
                &self,
                n: usize,
                stack: &mut MemStack,
                f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
            ) {
                for i in 0..n {
                    f(i, Executor::from_backend(self), stack);
                }
            }

            fn join_raw(
                &self,
                stack: &mut MemStack,
                left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
                right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
            ) {
                left(Executor::from_backend(self), stack);
                right(Executor::from_backend(self), stack);
            }
        }

        let custom = CoprocessorThresholds {
            intra_min_flops: 123_456,
            vector_spillover_max_flops: 1_000,
            ..CoprocessorThresholds::DEFAULT
        };
        let backend = GovernedBackend(LocalGov {
            batches: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
            thresholds: custom,
        });
        let exec = Executor::from_backend(&backend);

        assert_eq!(exec.coprocessor_thresholds().intra_min_flops, 123_456);
        exec.record_batch();
        assert_eq!(backend.0.batches.load(Ordering::Relaxed), 1);
        assert!(exec.acquire_matrix_unit_or_spill(500).is_none());

        {
            let _lease = exec.acquire_matrix_unit_or_spill(2_000).expect("lease");
            let _lease2 = exec.try_acquire_matrix_unit().expect("lease2");
        }

        assert_eq!(backend.0.releases.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn deterministic_backend_matches_lane_fission_and_try_join_invariants() {
        let det = DeterministicBackend::new(6);
        let exec = det.executor();

        assert_eq!(exec.lanes(), 6);

        let parts: Vec<usize> = exec.fission(4).map(Executor::lanes).collect();
        assert_eq!(parts, vec![1, 2, 1, 2]);

        let per_lane = StackReq::new_aligned::<u64>(16, LANE_ALIGN);
        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

        // Recursive tree join mirrors 6 -> (3, 3) -> (1, 2) + (1, 2) -> 6 leaves.
        fn count_leaves(exec: Executor<'_>, stack: &mut MemStack) -> usize {
            assert_eq!(stack.as_ptr() as usize % LANE_ALIGN, 0);
            if exec.lanes() <= 1 {
                return 1;
            }

            let (l, r) = exec.join(stack, count_leaves, count_leaves);
            l + r
        }

        let leaves = count_leaves(exec, MemStack::new(&mut buf));
        assert_eq!(leaves, 6);

        // `try_join` skips the right branch when the left branch fails on serial replay,
        // and returns left's error deterministically when both fail.
        let right_ran = AtomicBool::new(false);
        let err = exec
            .try_join(
                MemStack::new(&mut buf),
                |_, _| Err::<usize, &'static str>("left-fail"),
                |_, _| {
                    right_ran.store(true, Ordering::Relaxed);
                    Ok::<usize, &'static str>(99)
                },
            )
            .unwrap_err();

        assert_eq!(err, "left-fail");
        assert!(!right_ran.load(Ordering::Relaxed));

        let ok = exec
            .try_join(
                MemStack::new(&mut buf),
                |_, _| Ok::<usize, ()>(19),
                |_, _| Ok::<usize, ()>(23),
            )
            .unwrap();
        assert_eq!(ok, (19, 23));
    }

    #[cfg(feature = "std")]
    #[test]
    fn executor_try_fission_for_each_short_circuits_and_returns_lowest_error() {
        let det = DeterministicBackend::new(4);
        let exec = det.executor();
        let per_lane = StackReq::new_aligned::<u64>(8, LANE_ALIGN);
        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

        let visited = AtomicUsize::new(0);
        let err = exec
            .try_fission_for_each(16, MemStack::new(&mut buf), |i, _, _| {
                visited.fetch_add(1, Ordering::Relaxed);
                if i == 3 { Err(i) } else { Ok(()) }
            })
            .unwrap_err();

        assert_eq!(err, 3);
        assert_eq!(visited.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn deterministic_fold_is_bit_identical_across_seq_and_lane_counts() {
        let values: Vec<f64> = (0..1027)
            .map(|i| {
                let x = (i as f64) * 0.371_293_41 - 190.5;
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * (1.0e8 + x * x * 1.0e-3) + (i as f64 + 1.0).recip()
            })
            .collect();

        let fold_cfg = DeterministicFold::new(17);
        let per_lane = StackReq::new_aligned::<f64>(8, LANE_ALIGN);

        let mut seq_buf = MemBuffer::new(per_lane);
        let seq_val = fold_cfg.reduce_slice(
            Executor::Seq,
            MemStack::new(&mut seq_buf),
            &values,
            || 0.0_f64,
            |acc, &v, _| acc + v,
            |a, b| a + b,
        );

        for lanes in [1usize, 2, 3, 4, 8] {
            let det = DeterministicBackend::new(lanes);
            let exec = det.executor();
            let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

            let got = fold_cfg.reduce_slice(
                exec,
                MemStack::new(&mut buf),
                &values,
                || 0.0_f64,
                |acc, &v, _| acc + v,
                |a, b| a + b,
            );

            assert_eq!(
                got.to_bits(),
                seq_val.to_bits(),
                "DeterministicFold mismatch at lanes={lanes}: got={got:.17e} seq={seq_val:.17e}"
            );

            let got_ranges = fold_cfg.reduce_ranges(
                exec,
                MemStack::new(&mut buf),
                values.len(),
                || 0.0_f64,
                |range, _| {
                    values[range]
                        .iter()
                        .copied()
                        .fold(0.0_f64, |acc, v| acc + v)
                },
                |a, b| a + b,
            );

            assert_eq!(
                got_ranges.to_bits(),
                seq_val.to_bits(),
                "DeterministicFold::reduce_ranges mismatch at lanes={lanes}"
            );
        }
    }

    #[test]
    fn scratch_mode_and_local_fission_helpers_match_expected_contracts() {
        let det = DeterministicBackend::new(4);
        let exec = det.executor();
        let per_lane = StackReq::new_aligned::<u64>(16, LANE_ALIGN);

        assert_eq!(
            exec.fission_scratch_req_with_mode(per_lane, ScratchMode::CallerFissured),
            exec.fission_scratch_req(per_lane)
        );
        assert_eq!(
            exec.fission_scratch_req_with_mode(per_lane, ScratchMode::WorkerLocal),
            per_lane
        );

        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
        let sum = AtomicUsize::new(0);

        exec.fission_for_each_with_mode(
            8,
            ScratchMode::WorkerLocal,
            per_lane,
            MemStack::new(&mut buf),
            |i, _, sub| {
                assert!(sub.can_hold(per_lane));
                sum.fetch_add(i + 1, Ordering::Relaxed);
            },
        );

        assert_eq!(sum.load(Ordering::Relaxed), (1..=8).sum::<usize>());

        let (l, r) = exec.join_local(
            per_lane,
            MemStack::new(&mut buf),
            |_, _| 17usize,
            |_, _| 25usize,
        );

        assert_eq!(l + r, 42);
    }
}
