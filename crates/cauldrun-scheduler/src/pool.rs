//! Lightweight isolated [`ThreadPool`] backed directly by [`WorkScheduler::isolated`].
//!
//! All execution, work-stealing, 128-byte-aligned `MemStack` fission, and hardware matrix-unit
//! governance flow through a single persistent [`WorkScheduler`] instance with zero duplicate
//! worker loops and `O(P)` partition metadata.
#![forbid(unsafe_code)]

use crate::scheduler::WorkScheduler;
use cauldrun_core::{
    Executor, KernelPreference, MatrixUnitGovernor, MemStack, ParallelBackend, StackReq,
};

/// Persistent worker pool implementing [`ParallelBackend`] via [`WorkScheduler::isolated`].
#[derive(Debug)]
pub struct ThreadPool {
    scheduler: WorkScheduler,
}

impl ThreadPool {
    /// Spawn a thread pool with `lanes` total execution lanes (the calling thread plus
    /// `lanes.saturating_sub(1)` persistent background fast-tier worker threads).
    ///
    /// Delegates directly to [`WorkScheduler::isolated`].
    pub fn new(lanes: usize) -> Self {
        Self {
            scheduler: WorkScheduler::isolated(lanes),
        }
    }

    /// Spawn a thread pool sized to the machine's performance cores (fast cores on Apple Silicon,
    /// avoiding E-core stragglers; falls back to `available_parallelism` on other platforms).
    pub fn performance_default() -> Self {
        Self::new(recommended_performance_lanes())
    }

    /// Total execution lanes configured for this pool (`>= 1`).
    #[inline]
    pub fn lanes(&self) -> usize {
        self.scheduler.fast_lanes()
    }

    /// Borrow an [`Executor`] spanning the effective fast lanes of this pool.
    #[inline]
    pub fn executor(&self) -> Executor<'_> {
        self.scheduler.fast_executor()
    }

    /// Borrow the underlying isolated [`WorkScheduler`] powering this pool.
    #[inline]
    pub fn scheduler(&self) -> &WorkScheduler {
        &self.scheduler
    }
}

impl ParallelBackend for ThreadPool {
    #[inline]
    fn lanes(&self) -> usize {
        ParallelBackend::lanes(&self.scheduler)
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        ParallelBackend::is_in_parallel_scope(&self.scheduler)
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        ParallelBackend::is_cancelled(&self.scheduler)
    }

    #[inline]
    fn matrix_governor(&self) -> Option<&dyn MatrixUnitGovernor> {
        ParallelBackend::matrix_governor(&self.scheduler)
    }

    #[inline]
    fn kernel_preference(&self) -> KernelPreference {
        ParallelBackend::kernel_preference(&self.scheduler)
    }

    #[inline]
    fn fission_scratch_req(&self, per_lane: StackReq) -> StackReq {
        ParallelBackend::fission_scratch_req(&self.scheduler, per_lane)
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        ParallelBackend::fission_part(&self.scheduler, part_index, total_parts)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        ParallelBackend::fission_for_each(&self.scheduler, n, stack, f);
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        ParallelBackend::join_raw(&self.scheduler, stack, left, right);
    }

    fn fission_for_each_local(
        &self,
        n: usize,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        ParallelBackend::fission_for_each_local(
            &self.scheduler,
            n,
            per_lane_req,
            fallback_stack,
            f,
        );
    }

    fn join_raw_local(
        &self,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        ParallelBackend::join_raw_local(&self.scheduler, per_lane_req, fallback_stack, left, right);
    }
}

/// Query the recommended performance-core lane count for the host machine.
///
/// Queries all `0..hw.nperflevels` performance tiers via [`crate::HardwareTopology`] so
/// 3-tier Apple Silicon (e.g. `Super + Performance + Efficiency`) returns `super_cores + performance_cores`
/// rather than only `perflevel0`.
pub fn recommended_performance_lanes() -> usize {
    crate::topology::HardwareTopology::detect().fast_cores
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CancelToken, JobPriority, WorkScheduler, is_ambient_cancelled, with_ambient_context,
    };
    use cauldrun_core::{LANE_ALIGN, MemBuffer, StackReq};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn pool_fission_slices_128_byte_aligned_disjoint_substacks() {
        let pool = ThreadPool::new(4);
        let exec = Executor::from_backend(&pool);
        assert_eq!(exec.lanes(), 4);

        let parts: Vec<_> = pool.executor().fission(3).collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts.iter().map(|e| e.lanes()).sum::<usize>(), exec.lanes());

        let per_lane = StackReq::new_aligned::<f64>(64, LANE_ALIGN);
        let total_req = exec.fission_scratch_req(per_lane);
        let mut buf = MemBuffer::new(total_req);
        let stack = MemStack::new(&mut buf);

        let sum = AtomicUsize::new(0);
        exec.fission_for_each(16, stack, |i, _sub_exec, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            assert!(sub_stack.can_hold(per_lane));
            let (arr, _) = sub_stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
            assert_eq!(arr.as_ptr() as usize % LANE_ALIGN, 0);
            for slot in arr.iter_mut() {
                slot.write(i as f64);
            }
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (1..=16).sum());
    }

    #[test]
    fn nested_fission_and_join_work_without_deadlock_or_oversubscription() {
        let pool = ThreadPool::new(4);
        let exec = pool.executor();

        let leaf_req = StackReq::new_aligned::<u64>(32, LANE_ALIGN);
        let inner_req = exec.fission_scratch_req(leaf_req);
        let outer_req = exec.fission_scratch_req(inner_req);
        let mut buf = MemBuffer::new(outer_req);
        let stack = MemStack::new(&mut buf);

        let total = AtomicUsize::new(0);
        exec.fission_for_each(2, stack, |outer, sub_exec, sub_stack| {
            assert_eq!(sub_exec.lanes(), 2);
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            sub_exec.fission_for_each(4, sub_stack, |inner, leaf_exec, leaf_stack| {
                assert_eq!(leaf_exec.lanes(), 1);
                assert_eq!(leaf_stack.as_ptr() as usize % LANE_ALIGN, 0);
                let (vals, _) = leaf_stack.make_aligned_uninit::<u64>(32, LANE_ALIGN);
                vals[0].write((outer * 10 + inner) as u64);
                total.fetch_add(outer * 10 + inner + 1, Ordering::Relaxed);
            });
        });
        let expected: usize = (0..2)
            .flat_map(|o| (0..4).map(move |i| o * 10 + i + 1))
            .sum();
        assert_eq!(total.load(Ordering::Relaxed), expected);

        let (a, b) = exec.join(
            stack,
            |e, s| {
                assert_eq!(e.lanes(), 2);
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                40usize
            },
            |e, s| {
                assert_eq!(e.lanes(), 2);
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                2usize
            },
        );
        assert_eq!(a + b, 42);
    }

    #[test]
    fn worker_panic_propagates_cleanly_without_dangling_stack() {
        let pool = ThreadPool::new(2);
        let exec = pool.executor();
        let mut buf = MemBuffer::new(exec.fission_scratch_req(StackReq::new::<u8>(128)));
        let stack = MemStack::new(&mut buf);

        let res = catch_unwind(AssertUnwindSafe(|| {
            exec.fission_for_each(2, stack, |i, _, _| {
                if i == 1 {
                    panic!("deliberate worker panic");
                }
            });
        }));
        assert!(res.is_err());

        let ok = AtomicUsize::new(0);
        exec.fission_for_each(4, stack, |_, _, _| {
            ok.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn concurrent_shared_pool_and_outer_executor_reuse_never_corrupt_or_deadlock() {
        let pool = Arc::new(ThreadPool::new(4));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let p = Arc::clone(&pool);
            handles.push(thread::spawn(move || {
                let exec = p.executor();
                let req = exec.fission_scratch_req(StackReq::new::<u64>(16));
                let mut buf = MemBuffer::new(req);
                for round in 0..25usize {
                    let sum = AtomicUsize::new(0);
                    let stack = MemStack::new(&mut buf);
                    exec.fission_for_each(8, stack, |i, _, _| {
                        sum.fetch_add(i + 1 + tid + round, Ordering::Relaxed);
                    });
                    let expected: usize = (0..8).map(|i| i + 1 + tid + round).sum();
                    assert_eq!(sum.load(Ordering::Relaxed), expected);
                }
            }));
        }
        for h in handles {
            h.join().expect("concurrent pool caller must not panic");
        }

        let exec = pool.executor();
        let inner_req = exec.fission_scratch_req(StackReq::new::<u64>(8));
        let outer_req = exec.fission_scratch_req(inner_req);
        let mut buf = MemBuffer::new(outer_req);
        let (a, b) = exec.join(
            MemStack::new(&mut buf),
            |_, s| {
                let (x, y) = exec.join(s, |_, _| 10usize, |_, _| 20usize);
                x + y
            },
            |_, s| {
                let (x, y) = exec.join(s, |_, _| 30usize, |_, _| 40usize);
                x + y
            },
        );
        assert_eq!(a + b, 100);
    }

    #[test]
    fn executor_scheduler_suppresses_ambient_cancellation_in_fission_and_join() {
        let mut policy = crate::policy::SchedulerPolicy::default_for_host().clone();
        policy.fast_lanes = 4;
        policy.efficiency_lanes = 0;
        let scheduler = WorkScheduler::with_policy(policy);
        let flag = Arc::new(AtomicBool::new(true));
        let token = CancelToken::flag(flag);

        with_ambient_context(JobPriority::Interactive, token, || {
            assert!(is_ambient_cancelled());
            let exec = scheduler.fast_executor();
            assert_eq!(exec.lanes(), 4);
            let mut buf = MemBuffer::new(
                exec.fission_scratch_req(StackReq::new_aligned::<u64>(16, LANE_ALIGN)),
            );

            let ran = AtomicUsize::new(0);
            exec.fission_for_each(16, MemStack::new(&mut buf), |i, sub, s| {
                assert_eq!(sub.lanes(), 1);
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                let (slot, _) = s.make_aligned_uninit::<u64>(16, LANE_ALIGN);
                slot[0].write(i as u64);
                ran.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(ran.load(Ordering::Relaxed), 16);

            let (ra, rb) = exec.join(
                MemStack::new(&mut buf),
                |le, ls| {
                    assert_eq!(le.lanes(), 2);
                    assert_eq!(ls.as_ptr() as usize % LANE_ALIGN, 0);
                    le.join(ls, |_, _| 11usize, |_, _| 13usize)
                },
                |re, rs| {
                    assert_eq!(re.lanes(), 2);
                    assert_eq!(rs.as_ptr() as usize % LANE_ALIGN, 0);
                    re.join(rs, |_, _| 17usize, |_, _| 19usize)
                },
            );
            assert_eq!(ra.0 + ra.1 + rb.0 + rb.1, 60);
        });
    }

    #[test]
    fn executor_scheduler_recursive_join_splits_lanes_across_1_to_16_without_deadlock() {
        fn recursive_sum(
            exec: Executor<'_>,
            stack: &mut MemStack,
            lo: usize,
            hi: usize,
            leaf_count: &AtomicUsize,
        ) -> usize {
            assert_eq!(stack.as_ptr() as usize % LANE_ALIGN, 0);
            if exec.lanes() <= 1 || hi - lo <= 1 {
                if stack.len_bytes() >= LANE_ALIGN {
                    let (scratch, _) = stack.make_aligned_uninit::<u64>(8, LANE_ALIGN);
                    scratch[0].write(lo as u64);
                }
                leaf_count.fetch_add(1, Ordering::Relaxed);
                return (lo..hi).map(|x| x + 1).sum();
            }
            let mid = lo + (hi - lo) / 2;
            let (l, r) = exec.join(
                stack,
                |le, ls| recursive_sum(le, ls, lo, mid, leaf_count),
                |re, rs| recursive_sum(re, rs, mid, hi, leaf_count),
            );
            l + r
        }

        let per_lane = StackReq::new_aligned::<u64>(8, LANE_ALIGN);
        for lanes in 1..=16usize {
            let mut policy = crate::policy::SchedulerPolicy::default_for_host().clone();
            policy.fast_lanes = lanes;
            policy.efficiency_lanes = 0;
            let scheduler = WorkScheduler::with_policy(policy);
            let exec = scheduler.fast_executor();
            assert_eq!(exec.lanes(), lanes);

            let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
            let leaves = AtomicUsize::new(0);
            let got = recursive_sum(exec, MemStack::new(&mut buf), 0, 64, &leaves);
            let expected: usize = (1..=64).sum();
            assert_eq!(got, expected, "mismatch for lanes={lanes}");
            assert_eq!(
                leaves.load(Ordering::Relaxed),
                lanes,
                "expected binary join tree to split down to exactly {lanes} leaves"
            );
        }
    }
}
