//! Scoped execution budgets, [`ParallelBackend`] lane fission, and [`Executor`].
//!
//! Persistent worker threads live in external schedulers or thread pools implementing
//! [`ParallelBackend`]. An [`Executor<'a>`] borrows either serial execution ([`Executor::Seq`])
//! or a dynamic parallel backend ([`Executor::Backend`]), while [`crate::Scratch`] remains a
//! separate mutable memory argument supporting both dynamic growth and strict fixed capacity.
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
use crate::coprocessor::default_matrix_governor;
use crate::coprocessor::{
    CoprocessorThresholds, KernelPreference, MatrixUnitGovernor, MatrixUnitLease,
};
use crate::scratch::fission_scratch_req_for_lanes;
use core::fmt;
use dyn_stack::{MemStack, StackReq};

/// Error returned when a cancellable execution or parallel dispatch aborts cooperatively.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("job cancelled")]
pub struct Cancelled;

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
}
