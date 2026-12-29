//! Runtime micro-benchmarks for `cauldrun`:
//! - `WorkScheduler` fine-grain & coarse-grain dispatch (`1T` vs `FastPool` vs `FastPool + E-cores`)
//! - `MemStack` lane-fission zero-allocation throughput
//! - `Sme2Governor` uncontended & re-entrant acquire/release latency
//! - Apple Metal empty command-buffer dispatch floor and `SharedMetalArena` lease overhead
//! - AMD HIP (`gfx1201`) before/after benchmarks:
//!   1. `1000` sequential `HipFlight` launches vs `HipGraphExec` replay
//!   2. Single-stream synchronous H2D->Compute->D2H vs `HipTripleBufferedPipeline` 3-stream overlap
//!   3. Raw `hipMalloc`/`hipFree` vs `HipArena` steady-state slab lease latency

use cauldrun::hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipArena, HipCompileOptions, HipContext, HipKernelArgs,
    HipPinnedPool, HipTripleBufferedPipeline, PinnedHostBuffer, c64_to_dsc, f64_to_ds,
};
use cauldrun::metal::{
    MetalBufferBinding, MetalComputeGraph, MetalContext, MetalDispatchSpec, MtlSize,
    SharedMetalArena,
};
use cauldrun::{
    HardwareArbiter, HardwareTopology, JobPriority, LANE_ALIGN, LocalityPolicy, MemBuffer,
    MemStack, SchedulerPolicy, ShmArbiter, ShmBulkArena, ShmRing, Sme2Governor, StackReq,
    WorkScheduler, default_os_gpu_yield_probe, is_sme2_streaming_active,
};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn bench_dispatch(sched: &WorkScheduler) {
    let n_fine = 4_096usize;
    let mut data = vec![1.0_f64; n_fine];

    // Warm up workers.
    sched
        .interactive()
        .for_each_mut(&mut data, |x, _| *x += 1.0)
        .unwrap();

    let iters = 200usize;
    let t_serial = Instant::now();
    for _ in 0..iters {
        sched
            .interactive()
            .max_lanes(1)
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_serial = t_serial.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_fast = Instant::now();
    for _ in 0..iters {
        sched
            .interactive()
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_fast = t_fast.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_batch = Instant::now();
    for _ in 0..iters {
        sched
            .batch(500)
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_batch = t_batch.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_auto = Instant::now();
    for _ in 0..iters {
        sched
            .auto()
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_auto = t_auto.elapsed().as_secs_f64() * 1e6 / iters as f64;

    black_box(&data);
    println!(
        "WorkScheduler 4096 sin() : 1T={us_serial:.1} us | FastPool={us_fast:.1} us ({:.2}x) | Auto={us_auto:.1} us ({:.2}x) | Batch={us_batch:.1} us ({:.2}x)",
        us_serial / us_fast,
        us_serial / us_auto,
        us_serial / us_batch,
    );

    // Measure pure work-steal / per-chunk dispatch latency using lightweight empty chunks.
    let n_steal = 256usize;
    let steal_iters = 2_000usize;
    let t_steal = Instant::now();
    for _ in 0..steal_iters {
        sched
            .interactive()
            .grain(1)
            .for_each_index(n_steal, |i, _| {
                black_box(i);
            })
            .unwrap();
    }
    let ns_per_chunk = t_steal.elapsed().as_secs_f64() * 1e9 / (steal_iters * n_steal) as f64;
    let us_steal_barrier = t_steal.elapsed().as_secs_f64() * 1e6 / steal_iters as f64;
    println!(
        "Work-steal 256x1 chunks  : {us_steal_barrier:.2} us / barrier ({ns_per_chunk:.1} ns / chunk)"
    );
}

fn bench_fission(sched: &WorkScheduler) {
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<f64>(256, LANE_ALIGN);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
    let iters = 2_000usize;

    let t0 = Instant::now();
    for _ in 0..iters {
        let stack = MemStack::new(&mut buf);
        exec.fission_for_each(exec.lanes(), stack, |lane, _, sub_stack| {
            let (slice, _) = sub_stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
            slice[0].write(lane as f64);
            black_box(slice.as_ptr());
        });
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let mut fallback = MemBuffer::new(per_lane);
    sched.prewarm_driver_arena(per_lane);
    exec.fission_for_each_local(
        exec.lanes(),
        per_lane,
        MemStack::new(&mut fallback),
        |_, _, _| {},
    );

    let t_local = Instant::now();
    for _ in 0..iters {
        exec.fission_for_each_local(
            exec.lanes(),
            per_lane,
            MemStack::new(&mut fallback),
            |lane, _, sub_stack| {
                let (slice, _) = sub_stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
                slice[0].write(lane as f64);
                black_box(slice.as_ptr());
            },
        );
    }
    let us_local = t_local.elapsed().as_secs_f64() * 1e6 / iters as f64;

    println!(
        "MemStack lane fission ({} lanes): caller={us:.2} us | worker_local={us_local:.2} us / barrier",
        exec.lanes()
    );

    // CR28: Zero-alloc SIMD-leaf `reduce_deterministic_ranges` vs `reduce_deterministic_index`.
    let n_red = 65_536usize;
    let red_data: Vec<f64> = (0..n_red).map(|i| (i as f64) * 0.125 + 1.0).collect();
    let red_iters = 200usize;
    let leaf = 256usize;

    let _ = sched
        .interactive()
        .reduce_deterministic_ranges(
            n_red,
            leaf,
            || 0.0_f64,
            |r, _| red_data[r].iter().copied().sum::<f64>(),
            |a, b| a + b,
        )
        .unwrap();

    let t_idx = Instant::now();
    for _ in 0..red_iters {
        let s = sched
            .interactive()
            .reduce_deterministic_index(
                n_red,
                leaf,
                || 0.0_f64,
                |acc, i, _| acc + red_data[i],
                |a, b| a + b,
            )
            .unwrap();
        black_box(s);
    }
    let us_red_idx = t_idx.elapsed().as_secs_f64() * 1e6 / red_iters as f64;

    let t_rng = Instant::now();
    for _ in 0..red_iters {
        let s = sched
            .interactive()
            .reduce_deterministic_ranges(
                n_red,
                leaf,
                || 0.0_f64,
                |r, _| red_data[r].iter().copied().sum::<f64>(),
                |a, b| a + b,
            )
            .unwrap();
        black_box(s);
    }
    let us_red_rng = t_rng.elapsed().as_secs_f64() * 1e6 / red_iters as f64;

    println!(
        "Deterministic reduce 64K  : index={us_red_idx:.2} us | ranges(0-alloc)={us_red_rng:.2} us ({:.2}x)",
        us_red_idx / us_red_rng.max(1e-6)
    );

    // CR26: Lock-free Chase-Lev `Scope::spawn` throughput (1024 recursive tasks).
    let scope_iters = 50usize;
    let t_scope = Instant::now();
    for _ in 0..scope_iters {
        let sum = AtomicUsize::new(0);
        sched.scope(|s| {
            let sum_ref = &sum;
            for i in 0..256usize {
                s.spawn(move |_| {
                    sum_ref.fetch_add(i, Ordering::Relaxed);
                    for j in 0..3usize {
                        s.spawn(move |_| {
                            sum_ref.fetch_add(j, Ordering::Relaxed);
                        });
                    }
                });
            }
        });
        black_box(sum.load(Ordering::Relaxed));
    }
    let us_scope = t_scope.elapsed().as_secs_f64() * 1e6 / scope_iters as f64;
    println!(
        "Scope::spawn 1024 tasks   : {us_scope:.1} us / scope ({:.1} ns / task)",
        us_scope * 1e3 / 1024.0
    );
}

fn bench_sme2_governor() {
    let gov = Sme2Governor::with_limit(3);
    let iters = 100_000usize;

    let t_uncontended = Instant::now();
    for _ in 0..iters {
        let p = gov.try_acquire().unwrap();
        black_box(&p);
    }
    let ns_uncontended = t_uncontended.elapsed().as_secs_f64() * 1e9 / iters as f64;

    let outer = gov.try_acquire().unwrap();
    let t_reentrant = Instant::now();
    for _ in 0..iters {
        let inner = gov.try_acquire().unwrap();
        black_box(&inner);
    }
    let ns_reentrant = t_reentrant.elapsed().as_secs_f64() * 1e9 / iters as f64;
    drop(outer);

    println!(
        "Sme2Governor acquire/drop : uncontended={ns_uncontended:.1} ns | re-entrant={ns_reentrant:.1} ns"
    );

    let global_gov = Sme2Governor::global();
    let t_global_batch = Instant::now();
    for _ in 0..iters {
        let p = global_gov.try_acquire_for(JobPriority::Batch).unwrap();
        black_box(&p);
    }
    let ns_global_batch = t_global_batch.elapsed().as_secs_f64() * 1e9 / iters as f64;

    let t_global_ui = Instant::now();
    for _ in 0..iters {
        let p = global_gov
            .try_acquire_for(JobPriority::Interactive)
            .unwrap();
        black_box(&p);
    }
    let ns_global_ui = t_global_ui.elapsed().as_secs_f64() * 1e9 / iters as f64;

    println!(
        "Sme2Governor::global()    : batch={ns_global_batch:.1} ns | interactive={ns_global_ui:.1} ns (clusters={})",
        global_gov.cluster_count()
    );

    // CR29: Sme2StreamingRegion outer vs nested + 4-thread single-word vs 4-cluster sharded.
    let t_sr_outer = Instant::now();
    for _ in 0..iters {
        let r = gov.enter_streaming_region();
        black_box(is_sme2_streaming_active());
        drop(r);
    }
    let ns_sr_outer = t_sr_outer.elapsed().as_secs_f64() * 1e9 / iters as f64;

    let outer_sr = gov.enter_streaming_region();
    let t_sr_nested = Instant::now();
    for _ in 0..iters {
        let r = gov.enter_streaming_region();
        black_box(is_sme2_streaming_active());
        drop(r);
    }
    let ns_sr_nested = t_sr_nested.elapsed().as_secs_f64() * 1e9 / iters as f64;
    drop(outer_sr);

    let single_4 = Arc::new(Sme2Governor::with_limit(4));
    let sharded_4 = Arc::new(Sme2Governor::with_cluster_limits(&[1, 1, 1, 1]));
    let cont_iters = 50_000usize;

    let run_4t = |g: &Arc<Sme2Governor>| -> f64 {
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..4 {
                let gg = Arc::clone(g);
                s.spawn(move || {
                    for _ in 0..cont_iters {
                        if let Some(p) = gg.try_acquire() {
                            black_box(&p);
                        }
                    }
                });
            }
        });
        t0.elapsed().as_secs_f64() * 1e9 / (4 * cont_iters) as f64
    };

    let ns_single_4t = run_4t(&single_4);
    let ns_sharded_4t = run_4t(&sharded_4);

    println!(
        "Sme2StreamingRegion       : outer={ns_sr_outer:.1} ns | nested={ns_sr_nested:.1} ns | 4T single={ns_single_4t:.1} ns/op vs sharded(4x1)={ns_sharded_4t:.1} ns/op ({:.2}x)",
        ns_single_4t / ns_sharded_4t.max(1e-6)
    );
}

fn bench_arbiter_preemption(sched: &WorkScheduler) {
    let arbiter = HardwareArbiter::global();
    let stop = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));

    let stop_bg = Arc::clone(&stop);
    let started_bg = Arc::clone(&started);
    let bg = std::thread::spawn(move || {
        let s = WorkScheduler::global();
        let mut buf = vec![1.0_f64; 16_384];
        started_bg.store(true, Ordering::Release);

        while !stop_bg.load(Ordering::Acquire) {
            let _ = s.batch(500).grain(64).for_each_mut(&mut buf, |x, _| {
                let mut v = *x;
                for _ in 0..8 {
                    v = (v * 1.000_000_1).sin() + 1.0;
                }
                *x = v;
            });
        }
        black_box(buf[0]);
    });

    while !started.load(Ordering::Acquire) {
        std::hint::spin_loop();
    }
    std::thread::sleep(Duration::from_millis(5));

    let mut samples_us = Vec::with_capacity(64);
    for _ in 0..64 {
        let t0 = Instant::now();
        let _lease = arbiter.acquire_interactive_lease("bench-ui", Duration::from_millis(20));
        sched
            .interactive()
            .grain(1)
            .for_each_index(16, |i, _| {
                black_box(i * 3);
            })
            .unwrap();
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
        drop(_lease);
        std::thread::sleep(Duration::from_millis(1));
    }

    stop.store(true, Ordering::Release);
    let _ = bg.join();

    samples_us.sort_by(f64::total_cmp);
    let p50 = samples_us[samples_us.len() / 2];
    let p99 = samples_us[(samples_us.len() * 99) / 100];
    let max = *samples_us.last().unwrap_or(&0.0);
    println!(
        "HardwareArbiter preemption: p50={p50:.1} us | p99={p99:.1} us | max={max:.1} us (budget < 250 us)"
    );
}

fn bench_desktop_gpu_yield() {
    HardwareArbiter::install_os_gpu_yield_probe();
    let arbiter = HardwareArbiter::global();

    // Warm up once (loads DXGI/PDH symbols and populates any TTL cache).
    let state = arbiter.desktop_gpu_yield_state();
    black_box(default_os_gpu_yield_probe());

    // Adapt iteration count so slow uncached OS probes complete quickly while < 5 ns cached reads
    // accumulate enough samples for sub-nanosecond precision well within the 75 ms TTL window.
    let probe_t0 = Instant::now();
    for _ in 0..16 {
        black_box(arbiter.desktop_gpu_yield_state());
    }
    let probe_ns = probe_t0.elapsed().as_secs_f64() * 1e9 / 16.0;
    let iters: usize = if probe_ns > 1_000.0 {
        100
    } else if probe_ns > 500.0 {
        50_000
    } else {
        1_000_000
    };

    let t_probe = Instant::now();
    for _ in 0..iters {
        black_box(default_os_gpu_yield_probe());
    }
    let probe_avg_ns = t_probe.elapsed().as_secs_f64() * 1e9 / iters as f64;

    let t_arb = Instant::now();
    for _ in 0..iters {
        black_box(arbiter.desktop_gpu_yield_state());
    }
    let arb_avg_ns = t_arb.elapsed().as_secs_f64() * 1e9 / iters as f64;

    println!(
        "Desktop GPU yield probe   : state={} | default_os_probe={probe_avg_ns:.2} ns | arbiter.desktop_gpu_yield_state()={arb_avg_ns:.2} ns ({iters} iters)",
        state.as_str(),
    );
}

fn bench_metal() {
    let Some(ctx) = MetalContext::global() else {
        println!("Metal benchmark skipped (Metal unavailable or CAULDRUN_DISABLE_METAL=1)");
        return;
    };

    ctx.dispatch_empty_noop().expect("warmup noop");

    let iters = 200usize;
    let t_noop = Instant::now();
    for _ in 0..iters {
        ctx.dispatch_empty_noop().expect("empty noop");
    }
    let us_noop = t_noop.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let pinned_arena = SharedMetalArena::new(ctx).with_purgeable_idle(false);
    let _warm_p = pinned_arena.lease::<f32>(4096).expect("warm pinned lease");
    drop(_warm_p);

    let lease_iters = 50_000usize;
    let t_pinned = Instant::now();
    for _ in 0..lease_iters {
        let lease = pinned_arena.lease::<f32>(4096).expect("pinned lease");
        black_box(lease.as_ptr());
    }
    let ns_pinned = t_pinned.elapsed().as_secs_f64() * 1e9 / lease_iters as f64;

    // Measure O(1) size-class lookup when 32 distinct buffers sit idle in the arena.
    {
        let mut held = Vec::with_capacity(32);
        for k in 1..=32usize {
            held.push(pinned_arena.lease_bytes(k * 16_384).expect("pool fill"));
        }
    }
    let t_pinned_32 = Instant::now();
    for _ in 0..lease_iters {
        let lease = pinned_arena
            .lease::<f32>(4096)
            .expect("O(1) 32-class lease");
        black_box(lease.as_ptr());
    }
    let ns_pinned_32 = t_pinned_32.elapsed().as_secs_f64() * 1e9 / lease_iters as f64;

    let vol_arena = SharedMetalArena::new(ctx);
    let _warm_v = vol_arena.lease::<f32>(4096).expect("warm volatile lease");
    drop(_warm_v);

    let t_vol = Instant::now();
    for _ in 0..lease_iters {
        let lease = vol_arena.lease::<f32>(4096).expect("volatile lease");
        black_box(lease.as_ptr());
    }
    let ns_vol = t_vol.elapsed().as_secs_f64() * 1e9 / lease_iters as f64;

    println!(
        "Metal ({}) : empty_noop={us_noop:.1} us | bf16_wmma={} | SharedMetalArena O(1) pinned={ns_pinned:.1} ns (32-pooled={ns_pinned_32:.1} ns) | purgeable_volatile={ns_vol:.1} ns",
        ctx.device_name(),
        ctx.supports_bf16_wmma(),
    );

    // Measure MetalComputeGraph (ICB) replay vs direct serial batch across 16 passes.
    let shader = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void bump_noop(device float* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
            if (gid == 0) {
                buf[0] += 1.0f;
            }
        }
    "#;
    let pipe = ctx
        .get_or_compile_pipeline("runtime_bench_bump_noop", shader, "bump_noop")
        .expect("compile bump_noop");
    let buf = ctx.alloc_shared::<f32>(64).expect("alloc buf");
    let bindings = [MetalBufferBinding::new(0, &buf)];
    let passes: Vec<MetalDispatchSpec<'_>> = (0..16)
        .map(|i| MetalDispatchSpec {
            pipeline: &pipe,
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_1d(1),
            threadgroup: MtlSize::new_1d(32),
            memory_barrier: i > 0,
        })
        .collect();

    // SAFETY: `pipe` and `buf` outlive `graph` and `bump_noop` only writes `buf[0]` inside `64` floats.
    let graph = unsafe { MetalComputeGraph::new(ctx, &passes).expect("build MetalComputeGraph") };
    let _ = graph.launch_timed().expect("warmup graph");

    let g_iters = 200usize;
    let t_graph = Instant::now();
    let mut gpu_sum_us = 0.0_f64;
    for _ in 0..g_iters {
        let r = graph.launch_timed().expect("graph launch");
        gpu_sum_us += r.gpu_elapsed_s().unwrap_or(0.0) * 1e6;
    }
    let us_graph = t_graph.elapsed().as_secs_f64() * 1e6 / g_iters as f64;
    let us_graph_gpu = gpu_sum_us / g_iters as f64;

    let t_direct = Instant::now();
    for _ in 0..g_iters {
        // SAFETY: Same validated `passes`.
        let _ = unsafe { ctx.execute_batch_timed(&passes).expect("direct batch") };
    }
    let us_direct = t_direct.elapsed().as_secs_f64() * 1e6 / g_iters as f64;

    // Measure pure CPU-side replay encode+commit overhead via `launch_async`.
    let mut cpu_encode_us_sum = 0.0_f64;
    for _ in 0..g_iters {
        let t_enc = Instant::now();
        let flight = graph.launch_async().expect("graph launch_async");
        cpu_encode_us_sum += t_enc.elapsed().as_secs_f64() * 1e6;
        let _ = flight.wait().expect("flight wait");
    }
    let us_graph_cpu_encode = cpu_encode_us_sum / g_iters as f64;

    let mut direct_encode_us_sum = 0.0_f64;
    for _ in 0..g_iters {
        let t_enc = Instant::now();
        // SAFETY: Same validated `passes`.
        let flight = unsafe { ctx.dispatch_batch_async(&passes).expect("direct async") };
        direct_encode_us_sum += t_enc.elapsed().as_secs_f64() * 1e6;
        let _ = flight.wait().expect("direct wait");
    }
    let us_direct_cpu_encode = direct_encode_us_sum / g_iters as f64;

    println!(
        "MetalComputeGraph 16-pass : icb={} | cpu_replay={us_graph_cpu_encode:.2} us (direct_cpu={us_direct_cpu_encode:.2} us) | total={us_graph:.1} us (gpu={us_graph_gpu:.1} us) | direct_total={us_direct:.1} us",
        graph.uses_indirect_command_buffer(),
    );
}

fn bench_numa_locality() {
    let host = WorkScheduler::global();
    let lanes = host.fast_lanes().max(4);
    let half = (lanes / 2).max(1);
    let rem = lanes.saturating_sub(half).max(1);

    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.pin_workers_to_domains = false;
    policy.efficiency_lanes = 0;
    policy.use_ecores_for_coarse_batch = false;
    policy = policy.with_fast_domains(vec![half, rem], vec![0, 1]);

    let sched = WorkScheduler::with_policy(policy);
    let mut data = vec![1.0_f64; 16_384];
    sched.par_first_touch_fill(&mut data, 1.0);

    let iters = 100usize;
    let measure = |loc: LocalityPolicy, buf: &mut [f64]| -> f64 {
        let t0 = Instant::now();
        for _ in 0..iters {
            sched
                .batch(100)
                .fast_only()
                .locality(loc)
                .for_each_mut(buf, |x, _| {
                    *x = (*x * 1.000_000_1) + 0.25;
                })
                .unwrap();
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    let us_dom = measure(LocalityPolicy::LocalDomain, &mut data);
    let us_numa = measure(LocalityPolicy::LocalNuma, &mut data);
    let us_all = measure(LocalityPolicy::AllDomains, &mut data);
    black_box(&data);

    // Measure CCD/L3-domain work-stealing latency (`ns/chunk`) and verify zero cross-CCD leaks
    // under `LocalityPolicy::LocalDomain`.
    let n_chunks = 256usize;
    let steal_iters = 2_000usize;
    let cross_ccd_hits = AtomicUsize::new(0);
    let t_dom_steal = Instant::now();
    for _ in 0..steal_iters {
        sched
            .batch(100)
            .fast_only()
            .locality(LocalityPolicy::LocalDomain)
            .grain(1)
            .for_each_index(n_chunks, |i, ctx| {
                if ctx.lane_id >= half {
                    cross_ccd_hits.fetch_add(1, Ordering::Relaxed);
                }
                black_box(i);
            })
            .unwrap();
    }
    let dom_steal_ns = t_dom_steal.elapsed().as_secs_f64() * 1e9 / (steal_iters * n_chunks) as f64;
    let dom_steal_us = t_dom_steal.elapsed().as_secs_f64() * 1e6 / steal_iters as f64;
    let cross_hits = cross_ccd_hits.load(Ordering::Relaxed);
    assert_eq!(
        cross_hits, 0,
        "LocalDomain must never leak work across CCD/NUMA domains"
    );

    println!(
        "NUMA 2-node locality ({} lanes): LocalDomain={us_dom:.1} us | LocalNuma={us_numa:.1} us | AllDomains={us_all:.1} us",
        sched.fast_lanes()
    );
    println!(
        "CCD LocalDomain 256x1 steal: {dom_steal_us:.2} us / barrier ({dom_steal_ns:.1} ns / chunk, cross_ccd={cross_hits})"
    );
}

fn bench_shm_and_arbiter() {
    let pid = std::process::id() % 100_000;

    // 1. 256 MiB zero-copy ShmBulkArena handoff latency (target < 10 ms).
    const BULK_BYTES: usize = 256 * 1024 * 1024;
    let bulk_name = format!("rb_blk_{pid}");
    let mut bulk_tx = ShmBulkArena::create(&bulk_name, BULK_BYTES).expect("create 256 MiB bulk");
    let bulk_rx = ShmBulkArena::open(&bulk_name, BULK_BYTES).expect("open 256 MiB bulk");
    {
        // Pre-fault pages once so OS commit cost is excluded from steady-state IPC handoff.
        let dst = bulk_tx.payload_mut();
        let mut off = 0usize;
        while off < dst.len() {
            dst[off] = (off >> 12) as u8;
            off += 4096;
        }
        dst[0] = 0x5A;
        dst[BULK_BYTES - 1] = 0xA5;
    }
    let bulk_rounds = 16usize;
    let t_bulk = Instant::now();
    for _ in 0..bulk_rounds {
        let seq = bulk_tx.publish(BULK_BYTES).expect("bulk publish");
        let (got_seq, got_len) = bulk_rx.published();
        debug_assert_eq!(got_seq, seq);
        let view = bulk_rx.payload_slice(got_len).expect("bulk view");
        black_box((view[0], view[BULK_BYTES - 1]));
        bulk_rx.acknowledge(got_seq);
        black_box(bulk_tx.acknowledged_seq());
    }
    let bulk_us = t_bulk.elapsed().as_secs_f64() * 1e6 / bulk_rounds as f64;

    // 2. Sustained 256 MiB SPSC ShmRing streaming throughput (64 KiB frames in 4 MiB ring).
    const STREAM_BYTES: usize = 256 * 1024 * 1024;
    const FRAME_BYTES: usize = 64 * 1024;
    const RING_CAP: usize = 4 * 1024 * 1024;
    const FRAMES: usize = STREAM_BYTES / FRAME_BYTES;
    let ring_name = format!("rb_rng_{pid}");
    let ring_tx = Arc::new(ShmRing::create(&ring_name, RING_CAP).expect("create ShmRing"));
    let ring_rx = Arc::new(ShmRing::open(&ring_name, RING_CAP).expect("open ShmRing"));
    let payload = vec![0x3Cu8; FRAME_BYTES];

    // Warmup both producer and consumer.
    let mut warm_buf = Vec::with_capacity(FRAME_BYTES);
    ring_tx.try_send(0, &payload).expect("warm send");
    ring_rx.try_recv(&mut warm_buf).expect("warm recv");

    let tx_t = Arc::clone(&ring_tx);
    let rx_t = Arc::clone(&ring_rx);
    let t_ring = Instant::now();
    std::thread::scope(|s| {
        let h_rx = s.spawn(move || {
            let mut out = Vec::with_capacity(FRAME_BYTES);
            let mut got = 0usize;
            while got < FRAMES {
                if rx_t.try_recv(&mut out).expect("recv").is_some() {
                    black_box(out[0]);
                    got += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
        });
        for i in 0..FRAMES {
            while tx_t.try_send(i as u32, &payload).is_err() {
                std::hint::spin_loop();
            }
        }
        h_rx.join().expect("ring rx join");
    });
    let ring_ms = t_ring.elapsed().as_secs_f64() * 1e3;
    let ring_gbps = (STREAM_BYTES as f64) / (ring_ms * 1e-3) / 1e9;

    // 3. 4 KB ShmArbiter uncontended check + 8-thread contention across independent cache lines.
    let arb_name = format!("rb_arb_{pid}");
    let arb = Arc::new(ShmArbiter::create_ephemeral(&arb_name).expect("create ShmArbiter"));
    let idle_iters = 500_000usize;
    let t_idle = Instant::now();
    for _ in 0..idle_iters {
        black_box(arb.is_interactive_active());
    }
    let arb_idle_ns = t_idle.elapsed().as_secs_f64() * 1e9 / idle_iters as f64;

    let threads = 8usize;
    let ops_per_thread = 100_000usize;
    let t_cont = Instant::now();
    std::thread::scope(|s| {
        for tid in 0..threads {
            let a = Arc::clone(&arb);
            s.spawn(move || match tid % 4 {
                0 => {
                    for _ in 0..ops_per_thread {
                        black_box(a.is_interactive_active());
                    }
                }
                1 => {
                    for _ in 0..ops_per_thread {
                        a.add_sme2_permits(1);
                        a.sub_sme2_permits(1);
                    }
                }
                2 => {
                    for _ in 0..ops_per_thread {
                        black_box(a.bump_gpu_yield_epoch());
                    }
                }
                _ => {
                    for _ in 0..ops_per_thread {
                        a.add_committed_ram_bytes(4096);
                        a.sub_committed_ram_bytes(4096);
                    }
                }
            });
        }
    });
    let cont_ms = t_cont.elapsed().as_secs_f64() * 1e3;
    let cont_ns_per_op = (cont_ms * 1e6) / (threads * ops_per_thread) as f64;

    println!(
        "SHM IPC (256 MiB)         : BulkArena zero-copy={bulk_us:.2} us (huge_pages={}) | ShmRing 4MiB/64K stream={ring_ms:.2} ms ({ring_gbps:.2} GB/s)",
        bulk_tx.uses_huge_pages()
    );

    // 2b. Sustained 256 MiB bulk burst into a 256 MiB ShmRing (> 96 MiB 3D V-Cache):
    //     temporal memcpy (RFO DRAM traffic) vs AVX-512 non-temporal streaming stores (`vmovntdq`).
    {
        const LARGE_RING_CAP: usize = 256 * 1024 * 1024;
        const LARGE_FRAME: usize = 64 * 1024 * 1024 - 4096; // ~64 MiB bulk frame (> L3/2 = 48 MiB)
        const BULK_BURST_FRAMES: usize = 4; // 4 x ~64 MiB = ~256 MiB total burst > 96 MiB L3
        let lpayload = vec![0x7Du8; LARGE_FRAME];

        let run_bulk_burst = |suffix: &str, force_nt: Option<bool>| -> (bool, f64, f64) {
            let lring_name = format!("rb_{suffix}_{pid}");
            let mut tx_raw =
                ShmRing::create(&lring_name, LARGE_RING_CAP).expect("create 256 MiB ShmRing");
            if let Some(en) = force_nt {
                tx_raw = tx_raw.with_nontemporal_stores(en);
            }
            let nt_active = tx_raw.uses_nontemporal_stores();
            let rx = ShmRing::open(&lring_name, LARGE_RING_CAP).expect("open 256 MiB ShmRing");

            // Pre-fault all 256 MiB pages once so OS page-fault overhead is excluded.
            let mut pf = Vec::with_capacity(LARGE_FRAME);
            for i in 0..BULK_BURST_FRAMES {
                tx_raw.try_send(i as u32, &lpayload).unwrap();
            }
            for _ in 0..BULK_BURST_FRAMES {
                rx.try_recv(&mut pf).unwrap();
            }

            // Measure sustained 256 MiB producer burst across 3 rounds (draining between rounds).
            let mut send_s = 0.0f64;
            const BURST_ROUNDS: usize = 3;
            for r in 0..BURST_ROUNDS {
                let t0 = Instant::now();
                for i in 0..BULK_BURST_FRAMES {
                    tx_raw
                        .try_send((r * BULK_BURST_FRAMES + i) as u32, &lpayload)
                        .unwrap();
                }
                send_s += t0.elapsed().as_secs_f64();
                for _ in 0..BULK_BURST_FRAMES {
                    rx.try_recv(&mut pf).unwrap();
                    black_box(pf[0]);
                }
            }
            let avg_ms = (send_s / BURST_ROUNDS as f64) * 1e3;
            let bytes_per_round = (BULK_BURST_FRAMES * LARGE_FRAME) as f64;
            let gbps = bytes_per_round / (avg_ms * 1e-3) / 1e9;
            (nt_active, avg_ms, gbps)
        };

        let (_, temp_ms, temp_gbps) = run_bulk_burst("tmp", Some(false));
        let (nt_on, nt_ms, nt_gbps) = run_bulk_burst("nt", None);
        println!(
            "SHM Ring 256MiB bulk send : temporal={temp_ms:.2} ms ({temp_gbps:.2} GB/s) | avx512_nt({nt_on})={nt_ms:.2} ms ({nt_gbps:.2} GB/s, {:.2}x)",
            nt_gbps / temp_gbps.max(1e-6),
        );
    }

    println!(
        "ShmArbiter 4 KB page      : idle check={arb_idle_ns:.2} ns | 8T 4-line contention={cont_ns_per_op:.1} ns/op ({cont_ms:.2} ms)"
    );
}

fn bench_hip() {
    let Some(ctx) = HipContext::global() else {
        println!("HIP benchmark skipped (HIP unavailable or CAULDRUN_DISABLE_HIP=1)");
        return;
    };

    println!("HIP device: {}", ctx.info().summary_line());

    let src = r#"
extern "C" __global__ void bench_hip_step(
    float* __restrict__ data,
    unsigned int n,
    float alpha,
    float beta)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        data[gid] = fmaf(data[gid], alpha, beta);
    }
}

extern "C" __global__ void bench_hip_stream_kernel(
    const float* __restrict__ inp,
    float* __restrict__ out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float v = inp[gid];
    #pragma unroll 8
    for (int k = 0; k < 32; ++k) {
        v = fmaf(v, 1.00001f, 0.00002f);
    }
    out[gid] = v;
}
"#;

    let pipes = ctx
        .compile_module_kernels(
            "cauldrun_runtime_bench_hip",
            src,
            &["bench_hip_step", "bench_hip_stream_kernel"],
            &cauldrun::hip::HipCompileOptions::fast_math(),
        )
        .expect("compile bench HIP kernels");
    let step_pipe = &pipes[0];
    let stream_pipe = &pipes[1];

    // 1. Iterative kernel launch overhead: 1000 sequential HipFlight launches vs HipGraphExec replay.
    {
        const STEPS: usize = 1000;
        const ROUNDS: usize = 5;
        let n = 4096usize;
        let n_u32 = n as u32;
        let alpha = 1.000_001f32;
        let beta = 1e-4f32;
        let grid = Dim3::grid_1d_for(n_u32, 256);
        let block = Dim3::new_1d(256);

        let init = vec![1.0f32; n];
        let mut d_seq = ctx.upload_device(&init).expect("upload d_seq");
        let mut d_grp = ctx.upload_device(&init).expect("upload d_grp");

        let mut args_seq = HipKernelArgs::with_capacity(4);
        args_seq
            .push_buffer(&d_seq)
            .push_pod(&n_u32)
            .push_pod(&alpha)
            .push_pod(&beta);

        let mut args_grp = HipKernelArgs::with_capacity(4);
        args_grp
            .push_buffer(&d_grp)
            .push_pod(&n_u32)
            .push_pod(&alpha)
            .push_pod(&beta);

        let flight = ctx.create_flight().expect("bench flight");

        let graph = ctx
            .capture_graph(|cap| {
                for _ in 0..STEPS {
                    // SAFETY: `d_grp` lives across capture and all benchmark replays.
                    unsafe { cap.launch(step_pipe, grid, block, 0, &args_grp)? };
                }
                Ok(())
            })
            .expect("capture 1000-step graph");
        let exec = graph.instantiate().expect("instantiate 1000-step graph");
        exec.upload(&flight).expect("upload 1000-step graph");
        flight.synchronize().unwrap();

        // Warmup both paths once.
        flight.record_start().unwrap();
        for _ in 0..STEPS {
            // SAFETY: `d_seq` lives through `flight.synchronize()`.
            unsafe { flight.launch(step_pipe, grid, block, 0, &args_seq).unwrap() };
        }
        flight.record_end().unwrap();
        flight.synchronize().unwrap();
        // SAFETY: `d_grp` lives through `launch_and_sync`.
        let _ = unsafe { exec.launch_and_sync(&flight).unwrap() };

        // Reset buffers and measure ROUNDS iterations (tracking both CPU enqueue and total wall/GPU).
        d_seq.copy_from_host(&init).unwrap();
        d_grp.copy_from_host(&init).unwrap();

        let mut seq_enq_us_sum = 0.0f64;
        let mut seq_wall_us_sum = 0.0f64;
        let mut seq_gpu_ms_sum = 0.0f64;
        for _ in 0..ROUNDS {
            let t0 = Instant::now();
            flight.record_start().unwrap();
            for _ in 0..STEPS {
                // SAFETY: `d_seq` lives through `flight.synchronize()`.
                unsafe { flight.launch(step_pipe, grid, block, 0, &args_seq).unwrap() };
            }
            flight.record_end().unwrap();
            seq_enq_us_sum += t0.elapsed().as_secs_f64() * 1e6;
            flight.synchronize().unwrap();
            seq_wall_us_sum += t0.elapsed().as_secs_f64() * 1e6;
            seq_gpu_ms_sum += f64::from(flight.elapsed_ms().unwrap());
        }

        let mut grp_enq_us_sum = 0.0f64;
        let mut grp_wall_us_sum = 0.0f64;
        let mut grp_gpu_ms_sum = 0.0f64;
        for _ in 0..ROUNDS {
            let t0 = Instant::now();
            flight.record_start().unwrap();
            // SAFETY: `d_grp` lives through `flight.synchronize()`.
            unsafe { exec.launch(&flight).unwrap() };
            flight.record_end().unwrap();
            grp_enq_us_sum += t0.elapsed().as_secs_f64() * 1e6;
            flight.synchronize().unwrap();
            grp_wall_us_sum += t0.elapsed().as_secs_f64() * 1e6;
            grp_gpu_ms_sum += f64::from(flight.elapsed_ms().unwrap());
        }

        let mut h_seq = vec![0.0f32; n];
        let mut h_grp = vec![0.0f32; n];
        d_seq.copy_to_host(&mut h_seq).unwrap();
        d_grp.copy_to_host(&mut h_grp).unwrap();
        assert_eq!(
            h_seq, h_grp,
            "HipGraphExec replay must match sequential launches"
        );

        let seq_enq_us = seq_enq_us_sum / ROUNDS as f64;
        let seq_wall_us = seq_wall_us_sum / ROUNDS as f64;
        let seq_gpu_ms = seq_gpu_ms_sum / ROUNDS as f64;
        let grp_enq_us = grp_enq_us_sum / ROUNDS as f64;
        let grp_wall_us = grp_wall_us_sum / ROUNDS as f64;
        let grp_gpu_ms = grp_gpu_ms_sum / ROUNDS as f64;
        println!(
            "HIP 1000-launch iterative : HipFlight={seq_enq_us:.1} us CPU enqueue / {seq_wall_us:.1} us wall ({seq_gpu_ms:.3} ms GPU) | HipGraphExec={grp_enq_us:.1} us CPU enqueue / {grp_wall_us:.1} us wall ({grp_gpu_ms:.3} ms GPU) | enqueue={:.2}x wall={:.2}x",
            seq_enq_us / grp_enq_us.max(1e-6),
            seq_wall_us / grp_wall_us.max(1e-6),
        );
    }

    // 2. Streaming throughput: single-stream sync (pageable & pinned) vs 3-stream triple-buffered overlap.
    {
        const BATCHES: usize = 24;
        let elems = 4_194_304usize; // 16 MiB per direction per batch -> 768 MiB total bidirectional
        let bytes = elems * std::mem::size_of::<f32>();
        let n_u32 = elems as u32;
        let grid = Dim3::grid_1d_for(n_u32, 256);
        let block = Dim3::new_1d(256);

        let src_host: Vec<f32> = (0..elems).map(|i| (i as f32) * 1e-5 + 0.5).collect();
        let mut dst_sync_host = vec![0.0f32; elems];

        // Baseline A: single-stream synchronous pageable H2D -> Compute -> D2H.
        let mut d_in = ctx.alloc_device::<f32>(elems).unwrap();
        let d_out = ctx.alloc_device::<f32>(elems).unwrap();
        let mut sync_args = HipKernelArgs::with_capacity(3);
        sync_args
            .push_buffer(&d_in)
            .push_buffer(&d_out)
            .push_pod(&n_u32);
        let sync_flight = ctx.create_flight().unwrap();

        // Warmup sync path.
        d_in.copy_from_host(&src_host).unwrap();
        // SAFETY: Buffers alive through synchronize.
        unsafe {
            sync_flight
                .launch(stream_pipe, grid, block, 0, &sync_args)
                .unwrap();
        }
        sync_flight.synchronize().unwrap();
        d_out.copy_to_host(&mut dst_sync_host).unwrap();

        let t_sync = Instant::now();
        for _ in 0..BATCHES {
            d_in.copy_from_host(&src_host).unwrap();
            // SAFETY: Buffers alive through synchronize.
            unsafe {
                sync_flight
                    .launch(stream_pipe, grid, block, 0, &sync_args)
                    .unwrap();
            }
            sync_flight.synchronize().unwrap();
            d_out.copy_to_host(&mut dst_sync_host).unwrap();
        }
        let sync_wall_ms = t_sync.elapsed().as_secs_f64() * 1e3;
        let total_xfer_bytes = (BATCHES * bytes * 2) as f64;
        let sync_gbps = total_xfer_bytes / (sync_wall_ms * 1e-3) / 1e9;

        // Baseline B: single-stream synchronous pinned-host H2D -> Compute -> D2H.
        let mut p_in_1 = ctx.alloc_pinned::<f32>(elems).unwrap();
        let mut p_out_1 = ctx.alloc_pinned::<f32>(elems).unwrap();
        p_in_1.as_mut_slice::<f32>(elems).copy_from_slice(&src_host);
        // Warmup.
        // SAFETY: Buffers alive through synchronize.
        unsafe {
            sync_flight.upload_async(&p_in_1, &mut d_in, bytes).unwrap();
            sync_flight
                .launch(stream_pipe, grid, block, 0, &sync_args)
                .unwrap();
            sync_flight
                .download_async(&d_out, &mut p_out_1, bytes)
                .unwrap();
        }
        sync_flight.synchronize().unwrap();

        let t_pin1 = Instant::now();
        for _ in 0..BATCHES {
            // SAFETY: Buffers alive through synchronize.
            unsafe {
                sync_flight.upload_async(&p_in_1, &mut d_in, bytes).unwrap();
                sync_flight
                    .launch(stream_pipe, grid, block, 0, &sync_args)
                    .unwrap();
                sync_flight
                    .download_async(&d_out, &mut p_out_1, bytes)
                    .unwrap();
            }
            sync_flight.synchronize().unwrap();
            black_box(p_out_1.as_slice::<f32>(elems)[0]);
        }
        let pin1_wall_ms = t_pin1.elapsed().as_secs_f64() * 1e3;
        let pin1_gbps = total_xfer_bytes / (pin1_wall_ms * 1e-3) / 1e9;

        // Upgraded: 3-stream triple-buffered pinned-host pipeline (opt-in timed & default untimed).
        let mut pipe3 = HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, elems, elems)
            .unwrap()
            .with_timing_events(true)
            .unwrap();
        let _ = pipe3
            .run_batches(
                3,
                |_, pin_in| {
                    pin_in.as_mut_slice::<f32>(elems).copy_from_slice(&src_host);
                    Ok(bytes)
                },
                |_, comp, dev_in, dev_out| {
                    let mut args = HipKernelArgs::with_capacity(3);
                    args.push_buffer(dev_in)
                        .push_buffer(dev_out)
                        .push_pod(&n_u32);
                    // SAFETY: Buffers owned by `pipe3` stay alive through `d2h_done.synchronize()`.
                    unsafe { comp.launch(stream_pipe, grid, block, 0, &args)? };
                    Ok(bytes)
                },
                |_, pin_out, _| {
                    black_box(pin_out.as_slice::<f32>(elems)[0]);
                    Ok(())
                },
            )
            .unwrap();

        let mut check_sample = 0.0f32;
        let tel = pipe3
            .run_batches(
                BATCHES,
                |_, pin_in| {
                    let s = pin_in.as_mut_slice::<f32>(elems);
                    s[0] = src_host[0];
                    s[elems - 1] = src_host[elems - 1];
                    Ok(bytes)
                },
                |_, comp, dev_in, dev_out| {
                    let mut args = HipKernelArgs::with_capacity(3);
                    args.push_buffer(dev_in)
                        .push_buffer(dev_out)
                        .push_pod(&n_u32);
                    // SAFETY: Buffers owned by `pipe3` stay alive through `d2h_done.synchronize()`.
                    unsafe { comp.launch(stream_pipe, grid, block, 0, &args)? };
                    Ok(bytes)
                },
                |_, pin_out, _| {
                    let s = pin_out.as_slice::<f32>(elems);
                    check_sample = s[0];
                    black_box(s[elems - 1]);
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(
            check_sample.to_bits(),
            dst_sync_host[0].to_bits(),
            "triple-buffered pipeline output must match single-stream baseline"
        );

        let mut pipe3_fast =
            HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, elems, elems).unwrap();
        assert!(!pipe3_fast.timing_enabled());
        let _ = pipe3_fast
            .run_batches(
                3,
                |_, pin_in| {
                    pin_in.as_mut_slice::<f32>(elems).copy_from_slice(&src_host);
                    Ok(bytes)
                },
                |_, comp, dev_in, dev_out| {
                    let mut args = HipKernelArgs::with_capacity(3);
                    args.push_buffer(dev_in)
                        .push_buffer(dev_out)
                        .push_pod(&n_u32);
                    // SAFETY: Buffers owned by `pipe3_fast` stay alive through sync.
                    unsafe { comp.launch(stream_pipe, grid, block, 0, &args)? };
                    Ok(bytes)
                },
                |_, pin_out, _| {
                    black_box(pin_out.as_slice::<f32>(elems)[0]);
                    Ok(())
                },
            )
            .unwrap();

        let tel_fast = pipe3_fast
            .run_batches(
                BATCHES,
                |_, pin_in| {
                    let s = pin_in.as_mut_slice::<f32>(elems);
                    s[0] = src_host[0];
                    s[elems - 1] = src_host[elems - 1];
                    Ok(bytes)
                },
                |_, comp, dev_in, dev_out| {
                    let mut args = HipKernelArgs::with_capacity(3);
                    args.push_buffer(dev_in)
                        .push_buffer(dev_out)
                        .push_pod(&n_u32);
                    // SAFETY: Buffers owned by `pipe3_fast` stay alive through sync.
                    unsafe { comp.launch(stream_pipe, grid, block, 0, &args)? };
                    Ok(bytes)
                },
                |_, pin_out, _| {
                    black_box(pin_out.as_slice::<f32>(elems)[0]);
                    Ok(())
                },
            )
            .unwrap();

        println!(
            "HIP streaming ({BATCHES}x16 MiB): 1-stream pageable={sync_wall_ms:.2} ms ({sync_gbps:.2} GB/s) | 1-stream pinned={pin1_wall_ms:.2} ms ({pin1_gbps:.2} GB/s) | 3-stream timed={:.2} ms ({:.2} GB/s, overlap={:.2}x, GPU h2d={:.2}/comp={:.2}/d2h={:.2} ms) | 3-stream untimed={:.2} ms ({:.2} GB/s, {:.2}x vs pageable / {:.2}x vs 1-stream pinned)",
            tel.wall_ms,
            tel.effective_bandwidth_gbps(),
            tel.overlap_speedup(),
            tel.total_h2d_ms,
            tel.total_compute_ms,
            tel.total_d2h_ms,
            tel_fast.wall_ms,
            tel_fast.effective_bandwidth_gbps(),
            sync_wall_ms / tel_fast.wall_ms.max(1e-6),
            pin1_wall_ms / tel_fast.wall_ms.max(1e-6),
        );

        // Realistic host-active streaming: `fill_input` copies 16 MiB host payload into `pinned_in`
        // and `consume_output` reads/reduces 16 MiB from `pinned_out`, exercising decoupled
        // `pinned_in` (`h2d_done`) vs `pinned_out` (`d2h_done`) overlap.
        let mut host_sink = 0.0f32;
        let tel_host = pipe3_fast
            .run_batches(
                BATCHES,
                |_, pin_in| {
                    pin_in.as_mut_slice::<f32>(elems).copy_from_slice(&src_host);
                    Ok(bytes)
                },
                |_, comp, dev_in, dev_out| {
                    let mut args = HipKernelArgs::with_capacity(3);
                    args.push_buffer(dev_in)
                        .push_buffer(dev_out)
                        .push_pod(&n_u32);
                    // SAFETY: Buffers owned by `pipe3_fast` stay alive through sync.
                    unsafe { comp.launch(stream_pipe, grid, block, 0, &args)? };
                    Ok(bytes)
                },
                |_, pin_out, _| {
                    let s = pin_out.as_slice::<f32>(elems);
                    let mut acc = 0.0f32;
                    for chunk in s.as_chunks::<1024>().0 {
                        acc += chunk[0];
                    }
                    host_sink += acc;
                    Ok(())
                },
            )
            .unwrap();
        black_box(host_sink);
        println!(
            "HIP host-fill ({BATCHES}x16 MiB): 3-stream host-copy+reduce={:.2} ms ({:.2} GB/s)",
            tel_host.wall_ms,
            tel_host.effective_bandwidth_gbps(),
        );
    }

    // 3. HipArena steady-state slab lease vs raw hipMalloc/hipFree stall latency (1-size + 64-size churn).
    {
        const RAW_ITERS: usize = 200;
        const ARENA_ITERS: usize = 50_000;
        let alloc_bytes = 65_536usize; // 64 KiB

        // Warmup driver allocator.
        {
            let warmup = ctx.alloc_device_bytes(alloc_bytes).unwrap();
            black_box(warmup.device_addr());
        }

        let t_raw = Instant::now();
        for _ in 0..RAW_ITERS {
            let buf = ctx.alloc_device_bytes(alloc_bytes).unwrap();
            black_box(buf.device_addr());
        }
        let raw_us = t_raw.elapsed().as_secs_f64() * 1e6 / RAW_ITERS as f64;

        let arena = HipArena::new(ctx);
        arena.prewarm_device_bytes(&[alloc_bytes]).unwrap();

        let t_arena = Instant::now();
        for _ in 0..ARENA_ITERS {
            let lease = arena.lease_device_bytes(alloc_bytes).unwrap();
            black_box(lease.device_addr());
        }
        let arena_ns = t_arena.elapsed().as_secs_f64() * 1e9 / ARENA_ITERS as f64;
        let st = arena.stats();
        assert_eq!(st.device_allocations, 1);
        assert_eq!(st.device_reuses, ARENA_ITERS);

        // 64-size multi-class churn: hold 64 distinct sizes concurrently so the pool caches 64 idle
        // buffers across size classes, then churn steady-state lease/drop across all 64 sizes.
        let churn_arena = HipArena::new(ctx);
        let churn_sizes: [usize; 64] = std::array::from_fn(|i| (i + 1) * 4096);
        churn_arena.prewarm_device_bytes(&churn_sizes).unwrap();
        let warm_churn = churn_arena.stats();

        let t_churn = Instant::now();
        for i in 0..ARENA_ITERS {
            let lease = churn_arena.lease_device_bytes(churn_sizes[i & 63]).unwrap();
            black_box(lease.device_addr());
        }
        let churn_ns = t_churn.elapsed().as_secs_f64() * 1e9 / ARENA_ITERS as f64;
        let after_churn = churn_arena.stats();
        assert_eq!(
            after_churn.device_allocations,
            warm_churn.device_allocations
        );
        assert_eq!(after_churn.device_reuses, ARENA_ITERS);

        println!(
            "HIP 64 KiB alloc/free     : raw hipMalloc/hipFree={raw_us:.1} us | HipArena 1-size={arena_ns:.1} ns ({:.0}x faster, 0 stalls) | 64-size churn={churn_ns:.1} ns ({} pooled)",
            (raw_us * 1000.0) / arena_ns.max(1.0),
            after_churn.pooled_device_buffers,
        );
    }

    // 4. HipGraphExec re-instantiation vs in-place `update_kernel_node_params` (< 2 us target).
    if ctx.supports_graph_kernel_param_update() {
        let n = 4096usize;
        let n_u32 = n as u32;
        let alpha1 = 1.001f32;
        let beta1 = 0.25f32;
        let alpha2 = 0.999f32;
        let beta2 = -0.125f32;
        let grid = Dim3::grid_1d_for(n_u32, 256);
        let block = Dim3::new_1d(256);

        let d_a = ctx.alloc_device::<f32>(n).unwrap();
        let d_b = ctx.alloc_device::<f32>(n).unwrap();
        let mut args1 = HipKernelArgs::with_capacity(4);
        args1
            .push_buffer(&d_a)
            .push_pod(&n_u32)
            .push_pod(&alpha1)
            .push_pod(&beta1);
        let mut args2 = HipKernelArgs::with_capacity(4);
        args2
            .push_buffer(&d_b)
            .push_pod(&n_u32)
            .push_pod(&alpha2)
            .push_pod(&beta2);

        let graph = ctx
            .capture_graph(|cap| {
                for _ in 0..32 {
                    // SAFETY: `d_a` lives across capture and benchmark.
                    unsafe { cap.launch(step_pipe, grid, block, 0, &args1)? };
                }
                Ok(())
            })
            .unwrap();
        let mut exec = graph.instantiate().unwrap();
        // Warmup.
        exec.update_kernel_node_params(0, &args2).unwrap();
        exec.update_kernel_node_params(0, &args1).unwrap();

        const UPD_ITERS: usize = 5_000;
        let t_upd = Instant::now();
        for i in 0..UPD_ITERS {
            let target = if i % 2 == 0 { &args2 } else { &args1 };
            exec.update_kernel_node_params(0, target).unwrap();
        }
        let upd_us = t_upd.elapsed().as_secs_f64() * 1e6 / UPD_ITERS as f64;

        const REINST_ITERS: usize = 100;
        let t_reinst = Instant::now();
        for _ in 0..REINST_ITERS {
            let e = graph.instantiate().unwrap();
            black_box(e.node_count());
        }
        let reinst_us = t_reinst.elapsed().as_secs_f64() * 1e6 / REINST_ITERS as f64;

        println!(
            "HIP Graph param mutation  : re-instantiate={reinst_us:.1} us | update_kernel_node_params={upd_us:.3} us ({:.1}x faster)",
            reinst_us / upd_us.max(1e-6)
        );
    }

    // 5. HipPinnedPool 4 KiB-aligned lease vs raw `hipHostMalloc`/`hipHostFree` + SDMA chunking sweep.
    {
        const RAW_PIN_ITERS: usize = 200;
        const POOL_ITERS: usize = 50_000;
        let pin_bytes = 65_536usize;
        {
            let w = ctx.alloc_pinned_bytes(pin_bytes).unwrap();
            black_box(w.as_ptr());
        }
        let t_raw = Instant::now();
        for _ in 0..RAW_PIN_ITERS {
            let p = ctx.alloc_pinned_bytes(pin_bytes).unwrap();
            black_box(p.as_ptr());
        }
        let raw_pin_us = t_raw.elapsed().as_secs_f64() * 1e6 / RAW_PIN_ITERS as f64;

        let ppool = HipPinnedPool::new(ctx);
        ppool.prewarm_bytes(&[pin_bytes]).unwrap();
        let t_pool = Instant::now();
        for _ in 0..POOL_ITERS {
            let lease = ppool.lease_bytes(pin_bytes).unwrap();
            black_box(lease.as_ptr());
        }
        let pool_ns = t_pool.elapsed().as_secs_f64() * 1e9 / POOL_ITERS as f64;
        println!(
            "HIP 64 KiB pinned alloc   : raw hipHostMalloc/Free={raw_pin_us:.1} us | HipPinnedPool 4K lease={pool_ns:.1} ns ({:.0}x faster)",
            (raw_pin_us * 1000.0) / pool_ns.max(1.0)
        );

        // SDMA chunk size sweep on 24 x 16 MiB untimed triple-buffered pipeline (0=monolithic vs 4 MiB vs 8 MiB).
        let elems = 4_194_304usize;
        let bytes = elems * std::mem::size_of::<f32>();
        let n_u32 = elems as u32;
        let grid = Dim3::grid_1d_for(n_u32, 256);
        let block = Dim3::new_1d(256);
        let mut p_sweep = HipTripleBufferedPipeline::for_elements_with_timing::<f32, f32>(
            ctx, elems, elems, false,
        )
        .unwrap();
        let mut args_reused = HipKernelArgs::with_capacity(3);
        let mut chunk_results = Vec::new();
        for &chunk_mb in &[0usize, 4, 8] {
            p_sweep.set_sdma_chunk_bytes(chunk_mb * 1024 * 1024);
            // Warmup 3 batches.
            let _ = p_sweep
                .run_batches(
                    3,
                    |_, _| Ok(bytes),
                    |_, comp, dev_in, dev_out| {
                        args_reused.clear();
                        args_reused
                            .push_buffer(dev_in)
                            .push_buffer(dev_out)
                            .push_pod(&n_u32);
                        // SAFETY: Pipeline buffers stay alive through sync.
                        unsafe { comp.launch(stream_pipe, grid, block, 0, &args_reused)? };
                        Ok(bytes)
                    },
                    |_, pin_out, _| {
                        black_box(pin_out.as_slice::<f32>(elems)[0]);
                        Ok(())
                    },
                )
                .unwrap();
            let tel = p_sweep
                .run_batches(
                    24,
                    |_, _| Ok(bytes),
                    |_, comp, dev_in, dev_out| {
                        args_reused.clear();
                        args_reused
                            .push_buffer(dev_in)
                            .push_buffer(dev_out)
                            .push_pod(&n_u32);
                        // SAFETY: Pipeline buffers stay alive through sync.
                        unsafe { comp.launch(stream_pipe, grid, block, 0, &args_reused)? };
                        Ok(bytes)
                    },
                    |_, pin_out, _| {
                        black_box(pin_out.as_slice::<f32>(elems)[0]);
                        Ok(())
                    },
                )
                .unwrap();
            chunk_results.push((chunk_mb, tel.wall_ms, tel.effective_bandwidth_gbps()));
        }
        println!(
            "HIP SDMA chunk sweep      : mono={:.2} ms ({:.2} GB/s) | 4MiB={:.2} ms ({:.2} GB/s) | 8MiB={:.2} ms ({:.2} GB/s)",
            chunk_results[0].1,
            chunk_results[0].2,
            chunk_results[1].1,
            chunk_results[1].2,
            chunk_results[2].1,
            chunk_results[2].2,
        );
    }

    // 6. Mapped zero-copy status write (`512 B`) vs separate D2H `download_async`.
    if ctx.info().can_map_host_memory {
        let msrc = r#"
extern "C" __global__ void bench_status_write(unsigned long long* __restrict__ out, unsigned int val) {
    unsigned int tid = threadIdx.x;
    if (tid < 64) {
        out[tid] = (unsigned long long)val ^ (unsigned long long)tid;
    }
}
"#;
        let mpipe = ctx
            .get_or_compile_pipeline("cauldrun_bench_status_write", msrc, "bench_status_write")
            .unwrap();
        let flight = ctx.create_flight().unwrap();
        let mapped = PinnedHostBuffer::new_mapped(ctx, 512).unwrap();
        let d_stat = ctx.alloc_device::<u64>(64).unwrap();
        let mut p_stat = ctx.alloc_pinned::<u64>(64).unwrap();
        let mut args_m = HipKernelArgs::with_capacity(2);
        let mut args_d = HipKernelArgs::with_capacity(2);
        let val = 42u32;
        args_m.push_mapped_pinned(&mapped).unwrap().push_pod(&val);
        args_d.push_buffer(&d_stat).push_pod(&val);

        // Warmup.
        // SAFETY: Buffers alive through sync.
        unsafe {
            flight
                .launch(&mpipe, Dim3::new_1d(1), Dim3::new_1d(64), 0, &args_m)
                .unwrap();
        }
        flight.synchronize().unwrap();

        const STAT_ITERS: usize = 400;
        let t_d2h = Instant::now();
        for _ in 0..STAT_ITERS {
            // SAFETY: Buffers alive through sync.
            unsafe {
                flight
                    .launch(&mpipe, Dim3::new_1d(1), Dim3::new_1d(64), 0, &args_d)
                    .unwrap();
                flight.download_async(&d_stat, &mut p_stat, 512).unwrap();
            }
            flight.synchronize().unwrap();
            black_box(p_stat.as_slice::<u64>(64)[0]);
        }
        let d2h_us = t_d2h.elapsed().as_secs_f64() * 1e6 / STAT_ITERS as f64;

        let t_map = Instant::now();
        for _ in 0..STAT_ITERS {
            // SAFETY: Mapped buffer stays alive through sync.
            unsafe {
                flight
                    .launch(&mpipe, Dim3::new_1d(1), Dim3::new_1d(64), 0, &args_m)
                    .unwrap();
            }
            flight.synchronize().unwrap();
            black_box(mapped.as_slice::<u64>(64)[0]);
        }
        let map_us = t_map.elapsed().as_secs_f64() * 1e6 / STAT_ITERS as f64;

        println!(
            "HIP 512 B status readback : kernel+D2H DMA={d2h_us:.2} us | mapped zero-copy={map_us:.2} us ({:.2}x faster)",
            d2h_us / map_us.max(1e-6)
        );
    }

    // 7. RDNA 4 VOPD 2-way ILP `ds_fma2` & `dsc_mul2` vs 1-way `ds_fma` & `dsc_mul` on live gfx1201.
    {
        let mut dsrc = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 3000);
        dsrc.push_str(DS_FLOAT2_HIP_HEADER);
        dsrc.push_str(
            r#"
extern "C" __global__ void bench_ds_fma_1way(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    float2* __restrict__ out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float2 acc = a[gid];
    float2 mul = b[gid];
    float2 bias = ds_make(1.0e-4f, 2.5e-12f);
    #pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        acc = ds_fma(acc, mul, bias);
    }
    out[gid] = acc;
}

extern "C" __global__ void bench_ds_fma_2way_vopd(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    float2* __restrict__ out,
    unsigned int pairs)
{
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    unsigned int i1 = i0 + 1u;
    float2 acc0 = a[i0], mul0 = b[i0];
    float2 acc1 = a[i1], mul1 = b[i1];
    float2 bias = ds_make(1.0e-4f, 2.5e-12f);
    #pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        ds_fma2(acc0, mul0, bias, acc1, mul1, bias, &acc0, &acc1);
    }
    out[i0] = acc0;
    out[i1] = acc1;
}

extern "C" __global__ void bench_dsc_mul_1way(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float4 fa = a[gid], fb = b[gid];
    ds_complex z = dsc_make(ds_make(fa.x, fa.y), ds_make(fa.z, fa.w));
    ds_complex w = dsc_make(ds_make(fb.x, fb.y), ds_make(fb.z, fb.w));
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        z = dsc_mul(z, w);
    }
    float4 o; o.x = z.re.x; o.y = z.re.y; o.z = z.im.x; o.w = z.im.y;
    out[gid] = o;
}

extern "C" __global__ void bench_dsc_mul_2way_vopd(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ out,
    unsigned int pairs)
{
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    unsigned int i1 = i0 + 1u;
    float4 fa0 = a[i0], fb0 = b[i0], fa1 = a[i1], fb1 = b[i1];
    ds_complex z0 = dsc_make(ds_make(fa0.x, fa0.y), ds_make(fa0.z, fa0.w));
    ds_complex w0 = dsc_make(ds_make(fb0.x, fb0.y), ds_make(fb0.z, fb0.w));
    ds_complex z1 = dsc_make(ds_make(fa1.x, fa1.y), ds_make(fa1.z, fa1.w));
    ds_complex w1 = dsc_make(ds_make(fb1.x, fb1.y), ds_make(fb1.z, fb1.w));
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        dsc_mul2(z0, w0, z1, w1, &z0, &z1);
    }
    float4 o0; o0.x = z0.re.x; o0.y = z0.re.y; o0.z = z0.im.x; o0.w = z0.im.y;
    float4 o1; o1.x = z1.re.x; o1.y = z1.re.y; o1.z = z1.im.x; o1.w = z1.im.y;
    out[i0] = o0;
    out[i1] = o1;
}
"#,
        );

        let dp = ctx
            .compile_module_kernels(
                "cauldrun_bench_ds_vopd",
                &dsrc,
                &[
                    "bench_ds_fma_1way",
                    "bench_ds_fma_2way_vopd",
                    "bench_dsc_mul_1way",
                    "bench_dsc_mul_2way_vopd",
                ],
                &HipCompileOptions::strict_ieee(),
            )
            .unwrap();

        let n = 1_048_576usize; // 1M ds_float2 elements
        let pairs = n / 2;
        let ha: Vec<[f32; 2]> = (0..n)
            .map(|i| f64_to_ds(0.5 + (i % 1024) as f64 * 1e-4))
            .collect();
        let hb: Vec<[f32; 2]> = (0..n)
            .map(|i| f64_to_ds(1.0 + (i % 17) as f64 * 1e-6))
            .collect();
        let da = ctx.upload_device(&ha).unwrap();
        let db = ctx.upload_device(&hb).unwrap();
        let dout = ctx.alloc_device::<[f32; 2]>(n).unwrap();
        let flight = ctx.create_flight().unwrap();

        let n_u32 = n as u32;
        let pairs_u32 = pairs as u32;
        let mut a1 = HipKernelArgs::with_capacity(4);
        a1.push_buffer(&da)
            .push_buffer(&db)
            .push_buffer(&dout)
            .push_pod(&n_u32);
        let mut a2 = HipKernelArgs::with_capacity(4);
        a2.push_buffer(&da)
            .push_buffer(&db)
            .push_buffer(&dout)
            .push_pod(&pairs_u32);
        let blk = Dim3::new_1d(256);

        // Warmup.
        // SAFETY: Buffers alive through sync.
        unsafe {
            flight
                .launch(&dp[0], Dim3::grid_1d_for(n_u32, 256), blk, 0, &a1)
                .unwrap();
            flight
                .launch(&dp[1], Dim3::grid_1d_for(pairs_u32, 256), blk, 0, &a2)
                .unwrap();
        }
        flight.synchronize().unwrap();

        const DS_RUNS: usize = 10;
        let mut fma1_ms = 0.0f64;
        let mut fma2_ms = 0.0f64;
        for _ in 0..DS_RUNS {
            flight.record_start().unwrap();
            // SAFETY: Buffers alive through sync.
            unsafe {
                flight
                    .launch(&dp[0], Dim3::grid_1d_for(n_u32, 256), blk, 0, &a1)
                    .unwrap();
            }
            flight.record_end().unwrap();
            fma1_ms += f64::from(flight.elapsed_ms().unwrap());

            flight.record_start().unwrap();
            // SAFETY: Buffers alive through sync.
            unsafe {
                flight
                    .launch(&dp[1], Dim3::grid_1d_for(pairs_u32, 256), blk, 0, &a2)
                    .unwrap();
            }
            flight.record_end().unwrap();
            fma2_ms += f64::from(flight.elapsed_ms().unwrap());
        }
        fma1_ms /= DS_RUNS as f64;
        fma2_ms /= DS_RUNS as f64;

        // Complex `dsc_mul` vs `dsc_mul2` (512K complex elements x 32 iters).
        let cn = 524_288usize;
        let cpairs = cn / 2;
        let hza: Vec<[f32; 4]> = (0..cn)
            .map(|i| c64_to_dsc(0.9999, (i % 1024) as f64 * 1e-5))
            .collect();
        let hzb: Vec<[f32; 4]> = (0..cn)
            .map(|i| c64_to_dsc(0.9998, 1e-4 + (i % 13) as f64 * 1e-6))
            .collect();
        let dza = ctx.upload_device(&hza).unwrap();
        let dzb = ctx.upload_device(&hzb).unwrap();
        let dzout = ctx.alloc_device::<[f32; 4]>(cn).unwrap();
        let cn_u32 = cn as u32;
        let cpairs_u32 = cpairs as u32;
        let mut ca1 = HipKernelArgs::with_capacity(4);
        ca1.push_buffer(&dza)
            .push_buffer(&dzb)
            .push_buffer(&dzout)
            .push_pod(&cn_u32);
        let mut ca2 = HipKernelArgs::with_capacity(4);
        ca2.push_buffer(&dza)
            .push_buffer(&dzb)
            .push_buffer(&dzout)
            .push_pod(&cpairs_u32);

        // SAFETY: Buffers alive through sync.
        unsafe {
            flight
                .launch(&dp[2], Dim3::grid_1d_for(cn_u32, 256), blk, 0, &ca1)
                .unwrap();
            flight
                .launch(&dp[3], Dim3::grid_1d_for(cpairs_u32, 256), blk, 0, &ca2)
                .unwrap();
        }
        flight.synchronize().unwrap();

        let mut c1_ms = 0.0f64;
        let mut c2_ms = 0.0f64;
        for _ in 0..DS_RUNS {
            flight.record_start().unwrap();
            // SAFETY: Buffers alive through sync.
            unsafe {
                flight
                    .launch(&dp[2], Dim3::grid_1d_for(cn_u32, 256), blk, 0, &ca1)
                    .unwrap();
            }
            flight.record_end().unwrap();
            c1_ms += f64::from(flight.elapsed_ms().unwrap());

            flight.record_start().unwrap();
            // SAFETY: Buffers alive through sync.
            unsafe {
                flight
                    .launch(&dp[3], Dim3::grid_1d_for(cpairs_u32, 256), blk, 0, &ca2)
                    .unwrap();
            }
            flight.record_end().unwrap();
            c2_ms += f64::from(flight.elapsed_ms().unwrap());
        }
        c1_ms /= DS_RUNS as f64;
        c2_ms /= DS_RUNS as f64;

        println!(
            "HIP RDNA4 VOPD ds_float2  : vopd_flags={} | ds_fma 1-way={fma1_ms:.3} ms vs ds_fma2={fma2_ms:.3} ms ({:.2}x) | dsc_mul 1-way={c1_ms:.3} ms vs dsc_mul2={c2_ms:.3} ms ({:.2}x)",
            ctx.rdna4_vopd_flags_enabled(),
            fma1_ms / fma2_ms.max(1e-6),
            c1_ms / c2_ms.max(1e-6),
        );
    }
}

fn main() {
    let topo = HardwareTopology::detect();
    let sched = WorkScheduler::global();
    println!(
        "cauldrun runtime_bench on {} (L3 {:.0} MiB)",
        topo.summary_line(),
        HardwareTopology::host_l3_cache_bytes() as f64 / (1024.0 * 1024.0)
    );

    bench_dispatch(sched);
    bench_fission(sched);
    bench_sme2_governor();
    bench_arbiter_preemption(sched);
    bench_desktop_gpu_yield();
    bench_numa_locality();
    bench_shm_and_arbiter();
    bench_metal();
    bench_hip();
}
