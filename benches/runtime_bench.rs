//! Runtime micro-benchmarks for `cauldrun`:
//! - `WorkScheduler` fine-grain & coarse-grain dispatch (`1T` vs `FastPool` vs `FastPool + E-cores`)
//! - `MemStack` lane-fission zero-allocation throughput
//! - `Sme2Governor` uncontended & re-entrant acquire/release latency
//! - Apple Metal empty command-buffer dispatch floor and `SharedMetalArena` lease overhead

use cauldrun::metal::{
    MetalBufferBinding, MetalComputeGraph, MetalContext, MetalDispatchSpec, MtlSize,
    SharedMetalArena,
};
use cauldrun::{
    HardwareArbiter, HardwareTopology, JobPriority, LANE_ALIGN, LocalityPolicy, MemBuffer,
    MemStack, SchedulerPolicy, Sme2Governor, StackReq, WorkScheduler,
};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
    println!(
        "MemStack lane fission ({} lanes): {us:.2} us / barrier",
        exec.lanes()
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
        "Sme2Governor::global()    : batch={ns_global_batch:.1} ns | interactive={ns_global_ui:.1} ns"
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

    let arena = SharedMetalArena::new(ctx);
    let _warm = arena.lease::<f32>(4096).expect("warm lease");
    drop(_warm);

    let lease_iters = 50_000usize;
    let t_lease = Instant::now();
    for _ in 0..lease_iters {
        let lease = arena.lease::<f32>(4096).expect("pooled lease");
        black_box(lease.as_ptr());
    }
    let ns_lease = t_lease.elapsed().as_secs_f64() * 1e9 / lease_iters as f64;

    println!(
        "Metal ({}) : empty_noop={us_noop:.1} us | SharedMetalArena warm lease={ns_lease:.1} ns",
        ctx.device_name()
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

    println!(
        "NUMA 2-node locality ({} lanes): LocalDomain={us_dom:.1} us | LocalNuma={us_numa:.1} us | AllDomains={us_all:.1} us",
        sched.fast_lanes()
    );
}

fn main() {
    let topo = HardwareTopology::detect();
    let sched = WorkScheduler::global();
    println!("cauldrun runtime_bench on {}", topo.summary_line());

    bench_dispatch(sched);
    bench_fission(sched);
    bench_sme2_governor();
    bench_arbiter_preemption(sched);
    bench_numa_locality();
    bench_metal();
}
