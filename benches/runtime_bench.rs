//! Runtime micro-benchmarks for `cauldrun`:
//! - `WorkScheduler` fine-grain & coarse-grain dispatch (`1T` vs `FastPool` vs `FastPool + E-cores`)
//! - `MemStack` lane-fission zero-allocation throughput
//! - `Sme2Governor` uncontended & re-entrant acquire/release latency
//! - Apple Metal empty command-buffer dispatch floor and `SharedMetalArena` lease overhead
//! - AMD HIP (`gfx1201`) before/after benchmarks:
//!   1. `1000` sequential `HipFlight` launches vs `HipGraphExec` replay
//!   2. Single-stream synchronous H2D->Compute->D2H vs `HipTripleBufferedPipeline` 3-stream overlap
//!   3. Raw `hipMalloc`/`hipFree` vs `HipArena` steady-state slab lease latency

use cauldrun::hip::{Dim3, HipArena, HipContext, HipKernelArgs, HipTripleBufferedPipeline};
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

        // Upgraded: 3-stream triple-buffered pinned-host pipeline (with telemetry & untimed).
        let mut pipe3 =
            HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, elems, elems).unwrap();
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

        let mut pipe3_fast = HipTripleBufferedPipeline::for_elements_with_timing::<f32, f32>(
            ctx, elems, elems, false,
        )
        .unwrap();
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
    }

    // 3. HipArena steady-state slab lease vs raw hipMalloc/hipFree stall latency.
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

        println!(
            "HIP 64 KiB alloc/free     : raw hipMalloc/hipFree={raw_us:.1} us | HipArena steady-state={arena_ns:.1} ns ({:.0}x faster, 0 stalls)",
            (raw_us * 1000.0) / arena_ns.max(1.0),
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
    bench_numa_locality();
    bench_metal();
    bench_hip();
}
