//! Exercise the same executor contract on both persistent backends.
use cauldrun_scheduler::{
    Executor, LANE_ALIGN, MemBuffer, MemStack, SchedulerPolicy, StackReq, ThreadPool, WorkScheduler,
};
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

fn scheduler(lanes: usize) -> WorkScheduler {
    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = lanes;
    policy.super_lanes = lanes;
    policy.efficiency_lanes = 0;
    policy.worker_arena_bytes = LANE_ALIGN;
    WorkScheduler::with_policy(policy)
}

#[test]
fn partitions_divide_total_lanes_and_match_callback_budgets() {
    for lanes in 2..=9 {
        let pool = ThreadPool::new(lanes);
        let scheduler = scheduler(lanes);
        for exec in [pool.executor(), scheduler.fast_executor()] {
            for n in 0..=lanes + 2 {
                let expected: Vec<_> = (0..n)
                    .map(|i| (((i + 1) * lanes / n) - (i * lanes / n)).max(1))
                    .collect();
                assert_eq!(
                    exec.fission(n).map(Executor::lanes).collect::<Vec<_>>(),
                    expected
                );
                let calls = AtomicUsize::new(0);
                let per_lane = StackReq::new_aligned::<u8>(317, 512);
                let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
                exec.fission_for_each(n, MemStack::new(&mut buf), |i, sub, scratch| {
                    assert_eq!(sub.lanes(), expected[i], "lanes={lanes}, n={n}, i={i}");
                    assert!(scratch.can_hold(sub.fission_scratch_req(per_lane)));
                    calls.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(calls.load(Ordering::Relaxed), n);
            }
            // Even the first few boundaries must not overflow on a huge split.
            assert!(exec.fission(usize::MAX).take(4).all(Executor::is_seq));
        }
    }
}

#[test]
fn parallel_scope_is_local_to_this_caller_and_backend() {
    let pool = ThreadPool::new(4);
    let other_pool = ThreadPool::new(2);
    let scheduler = scheduler(4);
    let other_scheduler = self::scheduler(2);
    for (exec, direct, other) in [
        (
            pool.executor(),
            Executor::from_backend(&pool),
            other_pool.executor(),
        ),
        (
            scheduler.fast_executor(),
            Executor::from_backend(&scheduler),
            other_scheduler.fast_executor(),
        ),
    ] {
        let check = || {
            assert!(exec.is_in_parallel_scope());
            assert!(direct.is_in_parallel_scope());
            assert!(!other.is_in_parallel_scope());
        };
        let gate = Barrier::new(2);
        thread::scope(|s| {
            s.spawn(|| {
                exec.join(
                    MemStack::new(&mut []),
                    |_, _| check(),
                    |_, _| {
                        gate.wait();
                        gate.wait();
                        check();
                    },
                );
                assert!(!exec.is_in_parallel_scope());
            });
            gate.wait();
            let unrelated = exec.is_in_parallel_scope() || direct.is_in_parallel_scope();
            gate.wait();
            assert!(!unrelated);
        });
        exec.fission_for_each(16, MemStack::new(&mut []), |_, _, stack| {
            assert_eq!(stack.as_ptr() as usize % LANE_ALIGN, 0);
            check();
        });
        let result = catch_unwind(AssertUnwindSafe(|| {
            exec.join(MemStack::new(&mut []), |_, _| panic!("unwind"), |_, _| ());
        }));
        assert!(result.is_err());
        assert!(!exec.is_in_parallel_scope());
    }
}

#[test]
fn dynamic_and_nested_scratch_stays_disjoint_in_an_unaligned_caller_buffer() {
    let pool = ThreadPool::new(6);
    let scheduler = scheduler(6);
    for exec in [pool.executor(), scheduler.fast_executor()] {
        let per_lane = StackReq::new_aligned::<u8>(301, 512);
        let req = exec.fission_scratch_req(per_lane);
        let mut data = vec![MaybeUninit::<u8>::uninit(); req.size_bytes() + LANE_ALIGN];
        let offset = usize::from(data.as_ptr().align_offset(LANE_ALIGN) == 0);
        let stack = MemStack::new(&mut data[offset..]);
        assert!(stack.can_hold(req));
        let base = stack.as_ptr() as usize + stack.as_ptr().align_offset(LANE_ALIGN);
        let stride = req.size_bytes() / exec.lanes();
        let active = AtomicUsize::new(0);
        let calls = AtomicUsize::new(0);
        let check = |_: usize, child: Executor<'_>, s: &mut MemStack| {
            assert!(child.is_seq());
            assert!(s.can_hold(per_lane));
            let addr = s.as_ptr() as usize;
            assert!(addr >= base && addr + s.len_bytes() <= base + req.size_bytes());
            assert_eq!((addr - base) % stride, 0);
            assert_eq!(s.len_bytes(), stride);
            let bit = 1 << ((addr - base) / stride);
            assert_eq!(active.fetch_or(bit, Ordering::AcqRel) & bit, 0);
            let (scratch, _) = s.make_aligned_uninit::<u8>(301, 512);
            scratch[300].write(42);
            thread::yield_now();
            calls.fetch_add(1, Ordering::Relaxed);
            active.fetch_and(!bit, Ordering::Release);
        };
        exec.fission_for_each(256, stack, check);
        exec.fission_for_each(3, stack, |_, sub, s| sub.fission_for_each(32, s, check));
        exec.join(
            stack,
            |left, s| left.fission_for_each(32, s, check),
            |right, s| right.fission_for_each(32, s, check),
        );
        assert_eq!(calls.load(Ordering::Relaxed), 256 + 5 * 32);
        assert_eq!(active.load(Ordering::Relaxed), 0);
    }
}
