//! Verify zero heap allocations inside steady-state `WorkScheduler::par_for_each_indexed`
//! with persistent per-worker 128-byte-aligned `MemStack` arenas.
use cauldrun_scheduler::{
    CancelToken, HardwareArbiter, HardwareTopology, JobPriority, LANE_ALIGN, LocalityPolicy,
    PerfLevel, PerfTierKind, SchedulerPolicy, Sme2Governor, StackReq, WorkScheduler,
    default_os_gpu_yield_probe, enter_streaming_region, is_sme2_streaming_active,
    try_enter_streaming_region,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static FIRST_SIZE: AtomicUsize = AtomicUsize::new(0);
static FIRST_ALIGN: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) && ALLOCATIONS.fetch_add(1, SeqCst) == 0 {
            FIRST_SIZE.store(layout.size(), SeqCst);
            FIRST_ALIGN.store(layout.align(), SeqCst);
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
fn work_scheduler_steady_state_par_for_each_is_zero_allocation() {
    let topo = HardwareTopology::from_levels(
        "AllocTest",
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
    policy.worker_arena_bytes = 256 * 1024;
    let scheduler = WorkScheduler::with_policy(policy);
    scheduler.prewarm_driver_arena(StackReq::new_aligned::<f64>(64, LANE_ALIGN));

    // Warm up workers and global arbiter/governor singletons once before tracking allocations.
    scheduler.par_for_each_indexed(16, JobPriority::Interactive, |_, ctx| {
        let _ = ctx.stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
    });
    let gov = Sme2Governor::with_limit(3);
    let _warm_p = gov.try_acquire().unwrap();
    drop(_warm_p);
    let arb = HardwareArbiter::global();
    HardwareArbiter::install_os_gpu_yield_probe();
    let _ = arb.is_interactive_lease_active();
    let _ = arb.desktop_gpu_yield_state();
    let _ = default_os_gpu_yield_probe();
    let global_gov = Sme2Governor::global();
    let _warm_gp = global_gov
        .try_acquire_for(JobPriority::Interactive)
        .unwrap();
    drop(_warm_gp);

    let sharded_gov = Sme2Governor::with_cluster_limits(&[1, 2]);
    let _warm_sr = sharded_gov.enter_streaming_region();
    drop(_warm_sr);
    let _warm_global_sr = enter_streaming_region();
    drop(_warm_global_sr);

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_token = CancelToken::flag(Arc::clone(&cancel_flag));
    let total = AtomicUsize::new(0);
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..8 {
        scheduler.par_for_each_indexed(32, JobPriority::Interactive, |i, ctx| {
            assert_eq!(ctx.stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (vals, _) = ctx.stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
            vals[0].write(i as f64);
            total.fetch_add(i + 1, SeqCst);
        });

        scheduler.par_for_each_indexed(32, JobPriority::Batch, |i, ctx| {
            assert_eq!(ctx.stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (vals, _) = ctx.stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
            vals[0].write(i as f64);
            total.fetch_add(i + 1, SeqCst);
        });

        let mut scratch_items = [0usize; 16];
        scheduler
            .interactive()
            .cancel(cancel_token.clone())
            .try_for_each_mut(&mut scratch_items, |slot, _| -> Result<(), ()> {
                *slot = 1;
                Ok(())
            })
            .unwrap();

        let mut auto_items = [0usize; 16];
        scheduler
            .auto()
            .try_for_each_mut(&mut auto_items, |slot, _| -> Result<(), ()> {
                *slot = 1;
                Ok(())
            })
            .unwrap();

        let (a, b) = scheduler.interactive().join(|| 1usize, || 2usize);
        total.fetch_add(
            a + b + scratch_items.iter().sum::<usize>() + auto_items.iter().sum::<usize>(),
            SeqCst,
        );
    }

    // Verify Sme2Governor, Sme2StreamingRegion & HardwareArbiter steady-state hot paths perform
    // zero allocations.
    for _ in 0..64 {
        let p = gov.try_acquire().unwrap();
        let p_re = gov.try_acquire().unwrap();
        drop(p_re);
        drop(p);

        let sp = sharded_gov.try_acquire().unwrap();
        drop(sp);

        {
            let outer_sr = sharded_gov.enter_streaming_region();
            assert!(outer_sr.is_outermost());
            assert!(is_sme2_streaming_active());

            let inner_sr = sharded_gov.enter_streaming_region();
            assert!(!inner_sr.is_outermost());
            drop(inner_sr);
            drop(outer_sr);
        }

        {
            let g_sr = enter_streaming_region();
            assert!(is_sme2_streaming_active());
            let nested_sr = try_enter_streaming_region().unwrap();
            assert!(!nested_sr.is_outermost());
            drop(nested_sr);
            drop(g_sr);
        }
        assert!(!is_sme2_streaming_active());

        let gp = global_gov.try_acquire_for(JobPriority::Batch).unwrap();
        drop(gp);

        let _ = arb.is_interactive_lease_active();
        let _ = arb.mode();
        let _ = arb.reserved_super_lanes();
        let _ = arb.desktop_gpu_yield_state();
        let _ = default_os_gpu_yield_probe();
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected alloc: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );
    assert_eq!(total.load(SeqCst), 16 * (1..=32).sum::<usize>() + 8 * 35);

    // Also verify zero steady-state allocations across multi-CCD / multi-NUMA locality policies
    // (`LocalDomain`, `LocalNuma`, `AllDomains`) and zero cross-CCD lane leakage under `LocalDomain`.
    let mut ccd_policy = SchedulerPolicy::from_hardware_base(&topo);
    ccd_policy.pin_workers_to_domains = false;
    ccd_policy.worker_arena_bytes = 64 * 1024;
    ccd_policy = ccd_policy.with_fast_domains(vec![2, 2], vec![0, 1]);
    let ccd_sched = WorkScheduler::with_policy(ccd_policy);
    ccd_sched.prewarm_driver_arena(StackReq::new_aligned::<f64>(64, LANE_ALIGN));

    // Warm up both CCD domains once before tracking allocations.
    ccd_sched
        .batch(100)
        .fast_only()
        .locality(LocalityPolicy::AllDomains)
        .grain(1)
        .for_each_index(32, |_, _| {})
        .unwrap();

    let cross_ccd_leaks = AtomicUsize::new(0);
    let ccd_total = AtomicUsize::new(0);
    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..8 {
        for loc in [
            LocalityPolicy::LocalDomain,
            LocalityPolicy::LocalNuma,
            LocalityPolicy::AllDomains,
        ] {
            ccd_sched
                .batch(100)
                .fast_only()
                .locality(loc)
                .grain(1)
                .for_each_index(32, |i, ctx| {
                    if matches!(loc, LocalityPolicy::LocalDomain | LocalityPolicy::LocalNuma)
                        && ctx.lane_id >= 2
                    {
                        cross_ccd_leaks.fetch_add(1, SeqCst);
                    }
                    let (vals, _) = ctx.stack.make_aligned_uninit::<f64>(16, LANE_ALIGN);
                    vals[0].write(i as f64);
                    ccd_total.fetch_add(i + 1, SeqCst);
                })
                .unwrap();
        }
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected multi-CCD alloc: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );
    assert_eq!(
        cross_ccd_leaks.load(SeqCst),
        0,
        "LocalDomain/LocalNuma leaked work to remote CCD lanes"
    );
    assert_eq!(ccd_total.load(SeqCst), 24 * (1..=32).sum::<usize>());
}
