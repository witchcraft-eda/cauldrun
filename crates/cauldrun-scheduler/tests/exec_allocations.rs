//! Verify zero heap allocations inside `Executor::fission_for_each` and `Executor::join`.
use cauldrun_scheduler::{
    HardwareTopology, LANE_ALIGN, MemBuffer, MemStack, PerfLevel, PerfTierKind, SchedulerPolicy,
    StackReq, ThreadPool, WorkScheduler, global_lane_cap, set_global_lane_cap,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn fission_for_each_and_join_are_zero_allocation() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();
    let per_lane = StackReq::new_aligned::<f64>(32, LANE_ALIGN);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

    let total = AtomicUsize::new(0);

    TRACK.store(true, SeqCst);
    for _ in 0..8 {
        let stack = MemStack::new(&mut buf);
        exec.fission_for_each(12, stack, |i, _e, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (vals, _) = sub_stack.make_aligned_uninit::<f64>(32, LANE_ALIGN);
            vals[0].write(i as f64);
            total.fetch_add(i + 1, SeqCst);
        });
        let (a, b) = exec.join(
            stack,
            |_e, s| {
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                1usize
            },
            |_e, s| {
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                2usize
            },
        );
        total.fetch_add(a + b, SeqCst);
    }
    TRACK.store(false, SeqCst);

    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
    assert_eq!(total.load(SeqCst), 8 * ((1..=12).sum::<usize>() + 3));

    // The scheduler's fast executor must honor the lane cap and reuse its worker pool
    // without allocating in steady state.
    let topo = HardwareTopology::from_levels(
        "SchedulerExecTest",
        4,
        vec![PerfLevel {
            index: 0,
            name: "Performance".into(),
            kind: PerfTierKind::Performance,
            physical_cpus: 4,
            logical_cpus: 4,
            cpus_per_l2: 4,
            l2_cache_bytes: 8 * 1024 * 1024,
            l1d_cache_bytes: 64 * 1024,
            l1i_cache_bytes: 128 * 1024,
        }],
        false,
        false,
        false,
    );
    let mut policy = SchedulerPolicy::from_hardware_base(&topo);
    policy.worker_arena_bytes = 256;
    let scheduler = WorkScheduler::with_policy(policy);

    // Verify global lane cap bounds `effective_fast_lanes` and `fast_executor`.
    set_global_lane_cap(Some(1));
    assert_eq!(global_lane_cap(), Some(1));
    assert_eq!(scheduler.effective_fast_lanes(), 1);
    assert!(scheduler.fast_executor().is_seq());
    set_global_lane_cap(None);
    assert_eq!(global_lane_cap(), None);

    let sexec = scheduler.fast_executor();
    assert_eq!(sexec.lanes(), 4);
    let mut sbuf = MemBuffer::new(sexec.fission_scratch_req(per_lane));
    // The first call and a subsequent jump in scratch size must both
    // use caller storage. Keep both in this test for the process-wide counter.
    let large_req = StackReq::new_aligned::<u8>(2 * 1024 * 1024, LANE_ALIGN);
    let mut large = MemBuffer::new(sexec.fission_scratch_req(large_req));

    let stotal = AtomicUsize::new(0);
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    sexec.fission_for_each(8, MemStack::new(&mut sbuf), |_, _, _| {});
    sexec.fission_for_each(32, MemStack::new(&mut large), |_, _, s| {
        assert!(s.can_hold(large_req));
    });
    for _ in 0..8 {
        let stack = MemStack::new(&mut sbuf);
        sexec.fission_for_each(12, stack, |i, _e, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (vals, _) = sub_stack.make_aligned_uninit::<f64>(32, LANE_ALIGN);
            vals[0].write(i as f64);
            stotal.fetch_add(i + 1, SeqCst);
        });
        let (a, b) = sexec.join(
            stack,
            |le, s| {
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                let (x, y) = le.join(s, |_, _| 1usize, |_, _| 0usize);
                x + y
            },
            |re, s| {
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                let (x, y) = re.join(s, |_, _| 1usize, |_, _| 1usize);
                x + y
            },
        );
        stotal.fetch_add(a + b, SeqCst);
    }
    TRACK.store(false, SeqCst);
    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
    assert_eq!(stotal.load(SeqCst), 8 * ((1..=12).sum::<usize>() + 3));
}
