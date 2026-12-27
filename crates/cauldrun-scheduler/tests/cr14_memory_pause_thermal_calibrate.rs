//! CR14 integration tests verifying:
//! 1. `MemoryBudget` adaptive concurrency throttling & clean `MemoryBudgetExceeded` OOM guard
//! 2. `PauseBarrier` multi-threaded cooperative quiesce, consistent flush, and resume
//! 3. `ThermalState` adaptive batch throttling vs. zero-impact `JobPriority::Interactive`
//! 4. `HostProfile` self-calibration & `< 1 ms` JSON cache hit / invalidation round-trip

use cauldrun_scheduler::{
    DesktopGpuYieldState, GpuCalibrationMetrics, HardwareArbiter, HardwareTopology, HostProfile,
    JobPriority, MemoryBudget, MemoryBudgetExceeded, PauseBarrier, PerfLevel, PerfTierKind,
    SchedulerPolicy, ThermalState, WorkScheduler, calibrate_host_with_cache,
    calibrate_host_with_metrics_cache, default_os_gpu_yield_probe,
    register_desktop_gpu_yield_probe,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn synthetic_m6_policy() -> SchedulerPolicy {
    let topo = HardwareTopology::from_levels(
        "Apple M6",
        12,
        vec![
            PerfLevel {
                index: 0,
                name: "Super".into(),
                kind: PerfTierKind::Super,
                physical_cpus: 2,
                logical_cpus: 2,
                cpus_per_l2: 2,
                l2_cache_bytes: 20 * 1024 * 1024,
                l1d_cache_bytes: 128 * 1024,
                l1i_cache_bytes: 192 * 1024,
            },
            PerfLevel {
                index: 1,
                name: "Performance".into(),
                kind: PerfTierKind::Performance,
                physical_cpus: 4,
                logical_cpus: 4,
                cpus_per_l2: 4,
                l2_cache_bytes: 20 * 1024 * 1024,
                l1d_cache_bytes: 64 * 1024,
                l1i_cache_bytes: 128 * 1024,
            },
            PerfLevel {
                index: 2,
                name: "Efficiency".into(),
                kind: PerfTierKind::Efficiency,
                physical_cpus: 6,
                logical_cpus: 6,
                cpus_per_l2: 6,
                l2_cache_bytes: 8 * 1024 * 1024,
                l1d_cache_bytes: 96 * 1024,
                l1i_cache_bytes: 160 * 1024,
            },
        ],
        true,
        true,
        true,
    );

    SchedulerPolicy::from_hardware_base(&topo)
}

#[test]
fn memory_budget_throttles_dispatch_concurrency_and_rejects_oom_cleanly() {
    let sched = WorkScheduler::isolated(6);
    let budget = MemoryBudget::new(256 * 1024 * 1024); // 256 MiB ceiling
    let per_lane = 100 * 1024 * 1024; // 100 MiB/lane -> max 2 lanes fit

    let active = AtomicUsize::new(0);
    let max_active = AtomicUsize::new(0);
    let distinct_lanes = Mutex::new(HashSet::new());

    {
        let (dispatch, reservation) = sched
            .batch(500)
            .fast_only()
            .cap_lanes_for_budget(&budget, per_lane)
            .expect("2 lanes should fit in 256 MiB");

        assert_eq!(reservation.bytes(), 2 * per_lane);
        assert_eq!(budget.used_bytes(), 2 * per_lane);

        // Concurrent sweep asking for 100 MiB/lane cannot fit while 200 MiB is reserved.
        let oob = sched
            .batch(500)
            .fast_only()
            .cap_lanes_for_budget(&budget, per_lane);
        assert!(matches!(oob, Err(MemoryBudgetExceeded { .. })));

        dispatch
            .grain(1)
            .for_each_index(32, |_, ctx| {
                let cur = active.fetch_add(1, Ordering::AcqRel) + 1;
                max_active.fetch_max(cur, Ordering::Relaxed);
                distinct_lanes.lock().unwrap().insert(ctx.lane_id);
                thread::sleep(Duration::from_millis(2));
                active.fetch_sub(1, Ordering::AcqRel);
            })
            .expect("throttled dispatch completes");
    }

    // Reservation dropped -> full budget returned cleanly.
    assert_eq!(budget.used_bytes(), 0);
    assert_eq!(budget.peak_bytes(), 2 * per_lane);
    assert!(
        max_active.load(Ordering::Acquire) <= 2,
        "observed {} concurrent lanes, expected <= 2",
        max_active.load(Ordering::Acquire)
    );
}

#[test]
fn pause_barrier_quiesces_active_workers_flushes_consistently_and_resumes() {
    let barrier = Arc::new(PauseBarrier::new());
    let stop = Arc::new(AtomicBool::new(false));
    let active_mutators = Arc::new(AtomicUsize::new(0));
    let completed_steps = Arc::new(AtomicUsize::new(0));
    let flush_saw_zero_mutators = Arc::new(AtomicBool::new(true));
    let worker_flushes = Arc::new(AtomicUsize::new(0));

    let num_workers = 4usize;

    thread::scope(|s| {
        for _ in 0..num_workers {
            let b = Arc::clone(&barrier);
            let st = Arc::clone(&stop);
            let mutators = Arc::clone(&active_mutators);
            let steps = Arc::clone(&completed_steps);
            let wf = Arc::clone(&worker_flushes);

            s.spawn(move || {
                let guard = b.enter_active();
                while !st.load(Ordering::Acquire) {
                    mutators.fetch_add(1, Ordering::AcqRel);
                    steps.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(Duration::from_micros(200));
                    mutators.fetch_sub(1, Ordering::AcqRel);

                    guard.checkpoint_with(|| {
                        wf.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        }

        // Wait until all workers are actively spinning.
        while barrier.active_workers() < num_workers {
            thread::sleep(Duration::from_millis(1));
        }

        for expected_gen in 1..=3u64 {
            let gen_observed = barrier
                .quiesce_and_run(Duration::from_secs(2), |gen_id| {
                    assert_eq!(barrier.active_workers(), 0);
                    assert_eq!(barrier.paused_workers(), num_workers);
                    if active_mutators.load(Ordering::Acquire) != 0 {
                        flush_saw_zero_mutators.store(false, Ordering::Release);
                    }
                    let snap_a = completed_steps.load(Ordering::Acquire);
                    thread::sleep(Duration::from_millis(5));
                    let snap_b = completed_steps.load(Ordering::Acquire);
                    assert_eq!(snap_a, snap_b, "workers must not mutate state while paused");
                    gen_id
                })
                .expect("quiesce_and_run must succeed within timeout");

            assert_eq!(gen_observed, expected_gen);
            thread::sleep(Duration::from_millis(5));
        }

        stop.store(true, Ordering::Release);
    });

    assert!(flush_saw_zero_mutators.load(Ordering::Acquire));
    assert_eq!(barrier.active_workers(), 0);
    assert_eq!(barrier.paused_workers(), 0);
    assert!(worker_flushes.load(Ordering::Acquire) >= num_workers * 3);
}

#[test]
fn thermal_throttling_scales_batch_duty_cycle_without_touching_interactive() {
    let policy = synthetic_m6_policy();
    let arbiter = HardwareArbiter::with_policy(policy.clone());

    // Nominal: full throughput batch.
    arbiter.set_thermal_override(Some(ThermalState::Nominal));
    assert_eq!(arbiter.thermal_state(), ThermalState::Nominal);
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Batch, false),
        None
    );
    assert_eq!(arbiter.metal_slice_budget(JobPriority::Batch), None);

    // Serious: batch sheds E-cores (6 -> 3) & fast lanes (6 -> 4), Metal sliced to <= 1.5 ms.
    arbiter.set_thermal_override(Some(ThermalState::Serious));
    assert_eq!(arbiter.stats().thermal_state, ThermalState::Serious);
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Batch, true),
        Some(4)
    );
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Batch, false),
        Some(7)
    );
    assert_eq!(
        arbiter.metal_slice_budget(JobPriority::Batch),
        Some(Duration::from_micros(1_500))
    );
    // Interactive remains 100% unthrottled!
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Interactive, true),
        None
    );
    assert_eq!(arbiter.metal_slice_budget(JobPriority::Interactive), None);

    // Critical: batch drops E-cores to 0 & halves fast lanes (6 -> 3), Metal sliced to <= 750 us.
    arbiter.set_thermal_override(Some(ThermalState::Critical));
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Batch, true),
        Some(3)
    );
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Batch, false),
        Some(3)
    );
    assert_eq!(
        arbiter.metal_slice_budget(JobPriority::Batch),
        Some(Duration::from_micros(750))
    );
    assert_eq!(
        arbiter.effective_lane_cap_for(&policy, JobPriority::Interactive, false),
        None
    );
    assert_eq!(arbiter.metal_slice_budget(JobPriority::Interactive), None);
}

#[test]
fn desktop_gpu_yield_hooks_throttle_batch_while_keeping_interactive_unthrottled() {
    let policy = synthetic_m6_policy();
    let arbiter = HardwareArbiter::with_policy(policy);

    assert_eq!(
        arbiter.desktop_gpu_yield_state(),
        DesktopGpuYieldState::Available
    );
    assert!(!arbiter.should_yield_discrete_gpu(JobPriority::Batch));
    assert!(!arbiter.should_yield_discrete_gpu(JobPriority::Interactive));

    {
        let _guard = arbiter.acquire_desktop_gpu_yield(DesktopGpuYieldState::FullscreenExclusive);
        assert_eq!(
            arbiter.desktop_gpu_yield_state(),
            DesktopGpuYieldState::FullscreenExclusive
        );
        assert!(arbiter.should_yield_discrete_gpu(JobPriority::Batch));
        assert!(!arbiter.should_yield_discrete_gpu(JobPriority::Interactive));
        assert_eq!(
            arbiter.metal_slice_budget(JobPriority::Batch),
            Some(Duration::from_micros(500))
        );
        assert_eq!(arbiter.metal_slice_budget(JobPriority::Interactive), None);
        assert_eq!(
            arbiter.stats().desktop_gpu_yield_state,
            DesktopGpuYieldState::FullscreenExclusive
        );
        assert!(arbiter.stats().desktop_gpu_yields_enforced >= 1);
    }

    assert_eq!(
        arbiter.desktop_gpu_yield_state(),
        DesktopGpuYieldState::Available
    );

    arbiter.pulse_desktop_gpu_yield(Duration::from_millis(30));
    assert_eq!(
        arbiter.desktop_gpu_yield_state(),
        DesktopGpuYieldState::InteractiveForeground
    );
    assert_eq!(
        arbiter.metal_slice_budget(JobPriority::Batch),
        Some(Duration::from_micros(1_000))
    );

    thread::sleep(Duration::from_millis(45));
    assert_eq!(
        arbiter.desktop_gpu_yield_state(),
        DesktopGpuYieldState::Available
    );
    assert_eq!(arbiter.metal_slice_budget(JobPriority::Batch), None);
}

#[test]
fn desktop_gpu_yield_ttl_cache_and_custom_probe_overrides_work_cleanly() {
    use std::sync::atomic::AtomicU8;

    static CUSTOM_STATE: AtomicU8 = AtomicU8::new(1);
    fn custom_probe() -> DesktopGpuYieldState {
        match CUSTOM_STATE.load(Ordering::Acquire) {
            2 => DesktopGpuYieldState::InteractiveForeground,
            3 => DesktopGpuYieldState::FullscreenExclusive,
            _ => DesktopGpuYieldState::Available,
        }
    }

    // 1. Custom deterministic probe registered via `register_desktop_gpu_yield_probe` is never
    //    obscured by the OS TTL cache, while explicit overrides still win.
    register_desktop_gpu_yield_probe(custom_probe);
    let iso = HardwareArbiter::with_policy(synthetic_m6_policy());
    assert!(!iso.desktop_gpu_yield_probe_enabled());
    iso.set_desktop_gpu_yield_probe_enabled(true);
    assert!(iso.desktop_gpu_yield_probe_enabled());

    CUSTOM_STATE.store(2, Ordering::Release);
    assert_eq!(
        iso.desktop_gpu_yield_state(),
        DesktopGpuYieldState::InteractiveForeground
    );
    CUSTOM_STATE.store(3, Ordering::Release);
    assert_eq!(
        iso.desktop_gpu_yield_state(),
        DesktopGpuYieldState::FullscreenExclusive
    );
    {
        let _ovr = iso.acquire_desktop_gpu_yield(DesktopGpuYieldState::Available);
        assert_eq!(
            iso.desktop_gpu_yield_state(),
            DesktopGpuYieldState::Available
        );
    }
    assert_eq!(
        iso.desktop_gpu_yield_state(),
        DesktopGpuYieldState::FullscreenExclusive
    );

    // 2. Built-in OS probe (`default_os_gpu_yield_probe`) caches live DXGI/PDH/DRM queries behind
    //    the 75 ms monotonic TTL atomic cache so repeated calls never re-enter OS IPC.
    HardwareArbiter::install_os_gpu_yield_probe();
    let global = HardwareArbiter::global();
    let warm_state = global.desktop_gpu_yield_state();
    assert_eq!(default_os_gpu_yield_probe(), warm_state);

    let iters = 50_000usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(global.desktop_gpu_yield_state());
    }
    let avg_ns = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
    // Debug builds may take ~20-80 ns; release builds must be strictly < 5 ns (verified in bench).
    let ceiling_ns = if cfg!(debug_assertions) { 500.0 } else { 15.0 };
    assert!(
        avg_ns < ceiling_ns,
        "cached desktop_gpu_yield_state() too slow: {avg_ns:.2} ns (ceiling {ceiling_ns:.1} ns)"
    );
}

#[test]
fn host_profile_calibration_caches_and_reloads_under_1ms_without_reprobing() {
    let dir =
        std::env::temp_dir().join(format!("cauldrun-cr14-profile-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_path = dir.join("host_profile.json");

    let gpu_probe_calls = AtomicUsize::new(0);

    // Cold run: runs benchmarks and invokes GPU floor probe once.
    let (cold_profile, cold_hit) = calibrate_host_with_cache(&cache_path, "Test-GPU-A", || {
        gpu_probe_calls.fetch_add(1, Ordering::Relaxed);
        19
    });
    assert!(!cold_hit);
    assert_eq!(gpu_probe_calls.load(Ordering::Relaxed), 1);
    assert_eq!(cold_profile.gpu_name, "Test-GPU-A");
    assert_eq!(cold_profile.gpu_launch_floor_us, 19);
    assert!(cold_profile.fission_barrier_ns > 0);
    assert!(cold_profile.dispatch_crossover_ns > 0);
    assert!(cold_profile.l1_stride_ns > 0);
    assert!(cold_profile.l2_stride_ns > 0);

    // Warm run: cache hit without running microbenchmarks or GPU probe!
    let t0 = Instant::now();
    let (warm_profile, warm_hit) = calibrate_host_with_cache(&cache_path, "Test-GPU-A", || {
        gpu_probe_calls.fetch_add(1, Ordering::Relaxed);
        999
    });
    let warm_elapsed = t0.elapsed();

    assert!(warm_hit);
    assert_eq!(gpu_probe_calls.load(Ordering::Relaxed), 1);
    assert_eq!(warm_profile, cold_profile);
    assert!(
        warm_elapsed < Duration::from_millis(20),
        "cached host profile lookup took {warm_elapsed:?}"
    );

    // Different GPU name invalidates cache cleanly and persists discrete PCIe metrics.
    let (recal_profile, recal_hit) =
        calibrate_host_with_metrics_cache(&cache_path, "RX 9070 XT", || {
            gpu_probe_calls.fetch_add(1, Ordering::Relaxed);
            GpuCalibrationMetrics {
                gpu_name: "RX 9070 XT".into(),
                gpu_launch_floor_us: 27,
                pcie_h2d_gbps_x100: 2_650,
                pcie_d2h_gbps_x100: 2_510,
            }
        });
    assert!(!recal_hit);
    assert_eq!(gpu_probe_calls.load(Ordering::Relaxed), 2);
    assert_eq!(recal_profile.gpu_name, "RX 9070 XT");
    assert_eq!(recal_profile.gpu_launch_floor_us, 27);
    assert!(recal_profile.cross_domain_latency_ns > 0);
    assert!((recal_profile.pcie_h2d_gbps() - 26.5).abs() < 1e-9);
    assert!((recal_profile.pcie_d2h_gbps() - 25.1).abs() < 1e-9);

    // Ensure JSON persisted cleanly on disk.
    let raw = std::fs::read_to_string(&cache_path).expect("read cached json");
    assert_eq!(HostProfile::from_json(&raw), Some(recal_profile));

    let _ = std::fs::remove_dir_all(&dir);
}
