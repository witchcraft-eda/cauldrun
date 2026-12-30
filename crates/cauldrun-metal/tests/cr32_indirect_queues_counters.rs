//! CR32 integration suite verifying Zero-CPU-Bubble GPU execution, dual Metal command queues
//! (`Interactive` vs `Batch`) for `120 fps` coexistence, `MTLSharedEvent` cross-queue & zero-spin
//! CPU synchronization, and hardware GPU timestamp counters feeding `RooflineRecorder` with
//! `alloc_count == 0` under live Apple Silicon Metal (including `MTL_DEBUG_LAYER=1`).

use cauldrun_core::accelerator::JobPriority;
use cauldrun_core::compute::ComputeDispatchReceipt;
use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalComputeGraph, MetalContext,
    MetalDispatchIndirectArgs, MetalDispatchSpec, MetalDispatchType, MetalError,
    MetalIndirectDispatchSpec, MetalQueueKind, MtlSize,
};
use cauldrun_scheduler::{HardwareUnit, RooflineConfig, RooflineRecorder};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, RwLock};
use std::time::{Duration, Instant};

struct CountingAllocator;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static FIRST_ALLOC_SIZE: AtomicUsize = AtomicUsize::new(0);
static TEST_GATE: RwLock<()> = RwLock::new(());

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::SeqCst) && ALLOC_COUNT.fetch_add(1, Ordering::SeqCst) == 0 {
            FIRST_ALLOC_SIZE.store(layout.size(), Ordering::SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::SeqCst) {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::SeqCst) {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn cr32_indirect_graph_100_iter_repeat_and_in_place_buffer_update() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void cr32_step_inc(
    device uint* counter [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    counter[gid] += 1u;
}

kernel void cr32_step_inc_const(
    device uint* counter [[buffer(0)]],
    constant uint& delta [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    counter[gid] += delta;
}
"#;
    let pipes = ctx
        .compile_library_kernels(
            "cr32_indirect_repeat_lib",
            msl,
            &["cr32_step_inc", "cr32_step_inc_const"],
        )
        .expect("compile cr32 repeat kernels");

    let n = 4096usize;
    let mut buf_a = ctx.alloc_shared::<u32>(n).expect("alloc buf_a");
    let mut buf_b = ctx.alloc_shared::<u32>(n).expect("alloc buf_b");
    buf_a.as_mut_slice::<u32>(n).fill(0);
    buf_b.as_mut_slice::<u32>(n).fill(0);

    let bind_a = [MetalBufferBinding::new(0, &buf_a)];
    let passes = [MetalDispatchSpec {
        pipeline: &pipes[0],
        buffers: &bind_a,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(n),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];

    // SAFETY: `buf_a`, `buf_b`, and `pipes[0]` outlive `graph`; kernel accesses `0..n` in bounds.
    let graph = unsafe { MetalComputeGraph::new(ctx, &passes) }.expect("build ICB graph");
    assert!(
        graph.uses_indirect_command_buffer(),
        "Apple Silicon MetalComputeGraph should back buffer-only passes with an ICB"
    );

    // Zero-iteration fast path must not mutate `buf_a`.
    let zero_rc = graph.execute_repeat(0).expect("execute_repeat(0)");
    assert_eq!(zero_rc.wall_elapsed_us, 0);

    // Warm up once before timing 100-iteration single-command-buffer replay.
    let _ = graph
        .execute_repeat(1)
        .expect("warmup single ICB iteration");
    drop(graph);

    assert!(buf_a.as_slice::<u32>(n).iter().all(|&v| v == 1));
    buf_a.as_mut_slice::<u32>(n).fill(0);

    let bind_a_fresh = [MetalBufferBinding::new(0, &buf_a)];
    let passes_fresh = [MetalDispatchSpec {
        pipeline: &pipes[0],
        buffers: &bind_a_fresh,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(n),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];

    // SAFETY: `buf_a` and `buf_b` outlive `graph`; exclusive GPU access during replay.
    let mut graph =
        unsafe { MetalComputeGraph::new(ctx, &passes_fresh) }.expect("rebuild ICB graph");

    // 1. Run 100 iterations in a SINGLE MTLCommandBuffer and SINGLE compute encoder (0 mid-loop CPU submits).
    let iterations = 100usize;
    let t0 = Instant::now();
    let receipt = graph
        .execute_repeat(iterations)
        .expect("execute_repeat(100)");
    let wall_ns = t0.elapsed().as_nanos() as f64;

    let per_iter_wall_us = (wall_ns / 1_000.0) / (iterations as f64);
    let gpu_ns = receipt.hardware_gpu_elapsed_ns().unwrap_or(0);
    let per_iter_gpu_us = (gpu_ns as f64 / 1_000.0) / (iterations as f64);
    let host_overhead_per_iter_us =
        ((wall_ns / 1_000.0) - (gpu_ns as f64 / 1_000.0)).max(0.0) / (iterations as f64);

    eprintln!(
        "[CR32 100-Iter ICB Replay] iters={iterations} wall_total={:.1} us ({:.2} us/iter) | gpu_hw={:.1} us ({:.2} us/iter) | amortized_host_overhead={:.2} us/iter | mid_loop_cpu_submits=0",
        wall_ns / 1_000.0,
        per_iter_wall_us,
        gpu_ns as f64 / 1_000.0,
        per_iter_gpu_us,
        host_overhead_per_iter_us,
    );

    // 2. Mutate ICB buffer slot 0 in place to point at `buf_b` without recreating the ICB!
    graph
        .update_pass_buffer(0, 0, &buf_b, 0)
        .expect("in-place ICB buffer slot mutation");

    // Out-of-bounds pass index, binding index, and offset must cleanly return `Err`.
    assert!(matches!(
        graph.update_pass_buffer(1, 0, &buf_b, 0),
        Err(MetalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        graph.update_pass_buffer(0, 1, &buf_b, 0),
        Err(MetalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        graph.update_pass_buffer(0, 0, &buf_b, buf_b.logical_bytes()),
        Err(MetalError::InvalidArgument { .. })
    ));

    let receipt_b = graph
        .execute_repeat_with_priority(100, JobPriority::Interactive)
        .expect("execute_repeat(100) after update_pass_buffer");
    assert!(receipt_b.effective_elapsed_us() < 5_000_000);

    drop(graph);

    assert!(
        buf_a.as_slice::<u32>(n).iter().all(|&v| v == 100),
        "buf_a must record exact 100 increments and remain untouched after buffer swap"
    );
    assert!(
        buf_b.as_slice::<u32>(n).iter().all(|&v| v == 100),
        "buf_b must record exact 100 increments after in-place ICB update_pass_buffer"
    );

    // 3. Fallback graph (uses inline `setBytes`, so no ICB) must reject `update_pass_buffer`
    //    cleanly with `Err` while still executing `execute_repeat` accurately.
    let mut buf_fb = ctx.alloc_shared::<u32>(256).expect("alloc fallback buf");
    buf_fb.as_mut_slice::<u32>(256).fill(0);
    let delta = 2u32;
    let bind_fb = [MetalBufferBinding::new(0, &buf_fb)];
    let bytes_fb = [MetalBytesBinding::from_pod(1, &delta)];
    let fb_passes = [MetalDispatchSpec {
        pipeline: &pipes[1],
        buffers: &bind_fb,
        bytes: &bytes_fb,
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(256),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];

    // SAFETY: `buf_fb` and `delta` outlive `fb_graph`.
    let mut fb_graph = unsafe { MetalComputeGraph::new(ctx, &fb_passes) }.expect("fallback graph");
    assert!(!fb_graph.uses_indirect_command_buffer());
    assert!(matches!(
        fb_graph.update_pass_buffer(0, 0, &buf_b, 0),
        Err(MetalError::InvalidArgument { .. })
    ));

    let _ = fb_graph
        .execute_repeat(10)
        .expect("fallback execute_repeat(10)");
    drop(fb_graph);

    assert!(buf_fb.as_slice::<u32>(256).iter().all(|&v| v == 20));
}

#[test]
fn cr32_gpu_driven_indirect_dispatch_skips_converged_passes_without_cpu_readback() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
struct IndirectArgs {
    uint threadgroups_per_grid[3];
};

kernel void cr32_decide_dispatch(
    device const uint* converged_flag [[buffer(0)]],
    device IndirectArgs* indirect_out [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0) {
        if (converged_flag[0] != 0u) {
            indirect_out[0].threadgroups_per_grid[0] = 0u;
            indirect_out[0].threadgroups_per_grid[1] = 0u;
            indirect_out[0].threadgroups_per_grid[2] = 0u;
        } else {
            indirect_out[0].threadgroups_per_grid[0] = 4u;
            indirect_out[0].threadgroups_per_grid[1] = 1u;
            indirect_out[0].threadgroups_per_grid[2] = 1u;
        }
    }
}

kernel void cr32_work_pass(
    device uint* out [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    out[gid] += 7u;
}
"#;
    let pipes = ctx
        .compile_library_kernels(
            "cr32_indirect_dispatch_lib",
            msl,
            &["cr32_decide_dispatch", "cr32_work_pass"],
        )
        .expect("compile indirect dispatch kernels");

    // `4` threadgroups * `64` threads/group = `256` elements.
    let tg_size = 64usize;
    let n = 4 * tg_size;
    let mut flag_buf = ctx.alloc_shared::<u32>(1).expect("alloc flag_buf");
    let mut args_buf = ctx
        .alloc_shared::<MetalDispatchIndirectArgs>(2)
        .expect("alloc args_buf");
    let mut out_buf = ctx.alloc_shared::<u32>(n).expect("alloc out_buf");
    out_buf.as_mut_slice::<u32>(n).fill(0);

    // Pre-validation must reject misaligned offset and out-of-bounds offset cleanly.
    let bad_align = unsafe {
        ctx.dispatch_indirect(&MetalIndirectDispatchSpec {
            pipeline: &pipes[1],
            buffers: &[MetalBufferBinding::new(0, &out_buf)],
            bytes: &[],
            threadgroup_mem: &[],
            indirect_buffer: &args_buf,
            indirect_buffer_offset: 2,
            threadgroup: MtlSize::new_1d(tg_size),
            memory_barrier: false,
        })
    };
    assert!(matches!(bad_align, Err(MetalError::InvalidArgument { .. })));

    let bad_oob = unsafe {
        ctx.dispatch_indirect(&MetalIndirectDispatchSpec {
            pipeline: &pipes[1],
            buffers: &[MetalBufferBinding::new(0, &out_buf)],
            bytes: &[],
            threadgroup_mem: &[],
            indirect_buffer: &args_buf,
            indirect_buffer_offset: args_buf.logical_bytes(),
            threadgroup: MtlSize::new_1d(tg_size),
            memory_barrier: false,
        })
    };
    assert!(matches!(bad_oob, Err(MetalError::InvalidArgument { .. })));

    // 1. Non-converged (`flag = 0`): GPU writes `(4, 1, 1)` into `args_buf[0]`, then `dispatch_indirect`
    //    executes 4 threadgroups * 64 threads = 256 elements without CPU reading `args_buf`.
    flag_buf.as_mut_slice::<u32>(1)[0] = 0;

    // SAFETY: Valid single-element flag and indirect args buffer.
    unsafe {
        ctx.dispatch_1d(
            &pipes[0],
            &[
                MetalBufferBinding::new(0, &flag_buf),
                MetalBufferBinding::new(1, &args_buf),
            ],
            &[],
            1,
            1,
        )
    }
    .expect("GPU write (4,1,1) indirect args");

    // Do NOT read `args_buf` on CPU before dispatching!
    // SAFETY: `args_buf[0]` holds valid GPU-written `MetalDispatchIndirectArgs` `(4,1,1)`.
    let receipt_active = unsafe {
        ctx.dispatch_indirect(&MetalIndirectDispatchSpec {
            pipeline: &pipes[1],
            buffers: &[MetalBufferBinding::new(0, &out_buf)],
            bytes: &[],
            threadgroup_mem: &[],
            indirect_buffer: &args_buf,
            indirect_buffer_offset: 0,
            threadgroup: MtlSize::new_1d(tg_size),
            memory_barrier: false,
        })
    }
    .expect("dispatch_indirect active (4,1,1)");

    assert!(receipt_active.effective_elapsed_us() < 5_000_000);
    assert!(
        out_buf.as_slice::<u32>(n).iter().all(|&v| v == 7),
        "active indirect dispatch (4,1,1) must update all 256 outputs to 7"
    );
    assert_eq!(
        args_buf.as_slice::<MetalDispatchIndirectArgs>(2)[0],
        MetalDispatchIndirectArgs::new(4, 1, 1)
    );

    // 2. Converged (`flag = 1`): GPU writes `(0, 0, 0)` and consumer runs inside ONE single
    //    `dispatch_indirect_batch` (producer slot 0 = `(1,1,1)` writes slot 1 = `(0,0,0)`,
    //    followed by barrier + consumer reading slot 1) with ZERO CPU readback!
    flag_buf.as_mut_slice::<u32>(1)[0] = 1;
    args_buf.as_mut_slice::<MetalDispatchIndirectArgs>(2)[0] = MetalDispatchIndirectArgs::new_1d(1);
    args_buf.as_mut_slice::<MetalDispatchIndirectArgs>(2)[1] = MetalDispatchIndirectArgs::new_1d(4);

    let slot1_offset = std::mem::size_of::<MetalDispatchIndirectArgs>();
    let decide_bindings = [
        MetalBufferBinding::new(0, &flag_buf),
        MetalBufferBinding::with_offset(1, &args_buf, slot1_offset),
    ];
    let work_bindings = [MetalBufferBinding::new(0, &out_buf)];

    let batch = [
        MetalIndirectDispatchSpec {
            pipeline: &pipes[0],
            buffers: &decide_bindings,
            bytes: &[],
            threadgroup_mem: &[],
            indirect_buffer: &args_buf,
            indirect_buffer_offset: 0,
            threadgroup: MtlSize::new_1d(1),
            memory_barrier: false,
        },
        MetalIndirectDispatchSpec {
            pipeline: &pipes[1],
            buffers: &work_bindings,
            bytes: &[],
            threadgroup_mem: &[],
            indirect_buffer: &args_buf,
            indirect_buffer_offset: slot1_offset,
            threadgroup: MtlSize::new_1d(tg_size),
            memory_barrier: true,
        },
    ];

    // SAFETY: Pass 0 writes `args_buf[1] = (0,0,0)`; memory barrier synchronizes before Pass 1 reads it.
    let _receipt_skipped = unsafe { ctx.dispatch_indirect_batch(&batch) }
        .expect("dispatch_indirect_batch converged skip (0,0,0)");

    assert_eq!(
        args_buf.as_slice::<MetalDispatchIndirectArgs>(2)[1],
        MetalDispatchIndirectArgs::ZERO
    );
    assert!(
        out_buf.as_slice::<u32>(n).iter().all(|&v| v == 7),
        "converged (0,0,0) indirect dispatch must skip completely without modifying out_buf"
    );
}

#[test]
fn cr32_dual_queue_120fps_interactive_coexistence_under_heavy_batch_load() {
    // Exclusive write lock ensures no sibling test submits competing work to `interactive_queue`.
    let _gate = TEST_GATE.write().unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void cr32_heavy_batch(
    device float* data [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    float v = data[gid];
    for (uint k = 0; k < 256u; ++k) {
        v = metal::fma(v, 1.00001f, 0.00002f);
    }
    data[gid] = v;
}

kernel void cr32_interactive_frame(
    device float* dst [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = dst[gid] * 1.001f + 0.5f;
}
"#;
    let pipes = ctx
        .compile_library_kernels(
            "cr32_dual_queue_lib",
            msl,
            &["cr32_heavy_batch", "cr32_interactive_frame"],
        )
        .expect("compile dual-queue kernels");

    let batch_pipe = Arc::clone(&pipes[0]);
    let interactive_pipe = Arc::clone(&pipes[1]);

    // Pre-warm both dedicated queues so pipeline/driver first-use overhead is outside measurement.
    let mut inter_buf = ctx.alloc_shared::<f32>(4096).expect("alloc inter_buf");
    inter_buf.as_mut_slice::<f32>(4096).fill(1.0);
    let inter_bind = [MetalBufferBinding::new(0, &inter_buf)];
    let inter_pass = [MetalDispatchSpec {
        pipeline: &interactive_pipe,
        buffers: &inter_bind,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(4096),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];

    // SAFETY: Exclusive access to `inter_buf` during warmups.
    for _ in 0..4 {
        let _ = unsafe { ctx.dispatch_batch_on_queue(&inter_pass, MetalQueueKind::Interactive) }
            .expect("warmup interactive queue");
    }

    let stop = Arc::new(AtomicBool::new(false));
    let batch_completed = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(Barrier::new(2));

    let stop_bg = Arc::clone(&stop);
    let done_bg = Arc::clone(&batch_completed);
    let barrier_bg = Arc::clone(&start_barrier);

    let bg = std::thread::spawn(move || {
        let batch_n = 131_072usize;
        let mut b0 = ctx.alloc_shared::<f32>(batch_n).expect("alloc batch b0");
        let mut b1 = ctx.alloc_shared::<f32>(batch_n).expect("alloc batch b1");
        let mut b2 = ctx.alloc_shared::<f32>(batch_n).expect("alloc batch b2");
        b0.as_mut_slice::<f32>(batch_n).fill(1.0);
        b1.as_mut_slice::<f32>(batch_n).fill(1.0);
        b2.as_mut_slice::<f32>(batch_n).fill(1.0);

        let bind0 = [MetalBufferBinding::new(0, &b0)];
        let bind1 = [MetalBufferBinding::new(0, &b1)];
        let bind2 = [MetalBufferBinding::new(0, &b2)];

        let p0 = [MetalDispatchSpec {
            pipeline: &batch_pipe,
            buffers: &bind0,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(batch_n),
            threadgroup: MtlSize::new_1d(256),
            memory_barrier: false,
        }];
        let p1 = [MetalDispatchSpec {
            pipeline: &batch_pipe,
            buffers: &bind1,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(batch_n),
            threadgroup: MtlSize::new_1d(256),
            memory_barrier: false,
        }];
        let p2 = [MetalDispatchSpec {
            pipeline: &batch_pipe,
            buffers: &bind2,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(batch_n),
            threadgroup: MtlSize::new_1d(256),
            memory_barrier: false,
        }];

        // Warm batch queue before signaling start barrier.
        let _ = unsafe { ctx.dispatch_batch_on_queue(&p0, MetalQueueKind::Batch) }
            .expect("warmup batch queue");

        barrier_bg.wait();

        // Keep 3 heavy async command buffers continuously saturating `batch_queue`.
        while !stop_bg.load(Ordering::Relaxed) {
            // SAFETY: Disjoint buffers `b0`, `b1`, `b2` remain alive until all 3 flights wait.
            let f0 = unsafe { ctx.dispatch_batch_async_on_queue(&p0, MetalQueueKind::Batch) }
                .expect("batch flight 0");
            let f1 = unsafe { ctx.dispatch_batch_async_on_queue(&p1, MetalQueueKind::Batch) }
                .expect("batch flight 1");
            let f2 = unsafe { ctx.dispatch_batch_async_on_queue(&p2, MetalQueueKind::Batch) }
                .expect("batch flight 2");

            let _ = f0.wait().expect("wait batch 0");
            let _ = f1.wait().expect("wait batch 1");
            let _ = f2.wait().expect("wait batch 2");
            done_bg.fetch_add(3, Ordering::Relaxed);
        }
    });

    start_barrier.wait();

    // Give the batch thread a brief head start to fill `batch_queue`.
    std::thread::sleep(Duration::from_millis(5));

    let samples = 100usize;
    let mut latencies_us = Vec::with_capacity(samples);

    for _ in 0..samples {
        let t0 = Instant::now();
        // SAFETY: Exclusive access to `inter_buf`; routed directly to `interactive_queue`.
        let _receipt =
            unsafe { ctx.execute_batch_with_priority_timed(&inter_pass, JobPriority::Interactive) }
                .expect("interactive dispatch under heavy batch saturation");
        let elapsed_us = t0.elapsed().as_micros() as u64;
        latencies_us.push(elapsed_us);

        // Pace slightly to interleave across many batch submissions (~120 fps cadence sample).
        std::thread::sleep(Duration::from_millis(1));
    }

    stop.store(true, Ordering::Relaxed);
    bg.join().expect("join batch saturation thread");

    let batches_run = batch_completed.load(Ordering::Relaxed);
    assert!(
        batches_run >= 3,
        "background batch thread should have executed heavy batch work (got {batches_run})"
    );

    latencies_us.sort_unstable();
    let p50_us = latencies_us[latencies_us.len() / 2];
    let p95_idx = ((latencies_us.len() * 95).div_ceil(100)).saturating_sub(1);
    let p99_idx = ((latencies_us.len() * 99).div_ceil(100)).saturating_sub(1);
    let p95_us = latencies_us[p95_idx];
    let p99_us = latencies_us[p99_idx];
    let max_us = *latencies_us.last().unwrap();

    eprintln!(
        "[CR32 Dual-Queue Coexistence] batch_passes={batches_run} | interactive_p50={p50_us} us | interactive_p95={p95_us} us | interactive_p99={p99_us} us | interactive_max={max_us} us"
    );

    assert!(
        p99_us < 2_000,
        "Interactive queue p99 latency ({p99_us} us) exceeded 2000 us under heavy Batch queue saturation"
    );
}

#[test]
fn cr32_shared_event_cross_queue_and_zero_spin_cpu_wait() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void cr32_ev_write(
    device uint* buf [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    buf[gid] = gid + 100u;
}

kernel void cr32_ev_double(
    device uint* buf [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    buf[gid] *= 2u;
}
"#;
    let pipes = ctx
        .compile_library_kernels(
            "cr32_shared_event_lib",
            msl,
            &["cr32_ev_write", "cr32_ev_double"],
        )
        .expect("compile shared event kernels");

    let shared_ev = ctx.create_shared_event().expect("create MTLSharedEvent");
    assert_eq!(shared_ev.signaled_value(), 0);

    // 1. Timeout handling on unsignaled value: must return `Ok(false)` cleanly without spinning
    //    or leaking the listener block / dispatch_semaphore!
    let t_to = Instant::now();
    let timed_out = shared_ev
        .wait_until_signaled(999, Duration::from_millis(15))
        .expect("wait_until_signaled timeout");
    let to_elapsed = t_to.elapsed();
    assert!(!timed_out, "unsignaled shared event must return Ok(false)");
    assert!(
        to_elapsed >= Duration::from_millis(10),
        "timeout returned suspiciously early: {to_elapsed:?}"
    );

    // 2. Cross-queue GPU chain:
    //    `batch_queue` runs `cr32_ev_write` and signals `v1 = 1`
    //    `interactive_queue` waits for `v1 = 1`, runs `cr32_ev_double`, and signals `v2 = 2`
    //    CPU blocks without spinning via `wait_until_signaled(2, 2s)`!
    let n = 1024usize;
    let mut buf = ctx.alloc_shared::<u32>(n).expect("alloc shared event buf");
    buf.as_mut_slice::<u32>(n).fill(0);

    let v1 = shared_ev.next_signal_value();
    let v2 = shared_ev.next_signal_value();
    assert_eq!(v1, 1);
    assert_eq!(v2, 2);

    let bind = [MetalBufferBinding::new(0, &buf)];
    let write_pass = [MetalDispatchSpec {
        pipeline: &pipes[0],
        buffers: &bind,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(n),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];
    let double_pass = [MetalDispatchSpec {
        pipeline: &pipes[1],
        buffers: &bind,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(n),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];

    // SAFETY: `f_inter` waits on `v1` signaled by `f_batch` before reading/writing `buf`.
    let f_batch = unsafe {
        ctx.dispatch_batch_async_with_shared_events(
            &write_pass,
            MetalQueueKind::Batch,
            None,
            Some((&shared_ev, v1)),
            MetalDispatchType::Serial,
        )
    }
    .expect("batch queue signal v1");

    // SAFETY: Strictly ordered after `f_batch` via `MTLSharedEvent` value `v1`.
    let f_inter = unsafe {
        ctx.dispatch_batch_async_with_shared_events(
            &double_pass,
            MetalQueueKind::Interactive,
            Some((&shared_ev, v1)),
            Some((&shared_ev, v2)),
            MetalDispatchType::Serial,
        )
    }
    .expect("interactive queue wait v1 signal v2");

    // Zero-spin CPU wait on `v2`!
    let signaled = shared_ev
        .wait_until_signaled(v2, Duration::from_secs(2))
        .expect("wait_until_signaled(v2)");
    assert!(
        signaled,
        "shared event v2 should be signaled by interactive_queue"
    );
    assert!(shared_ev.signaled_value() >= v2);

    let _ = f_batch.wait().expect("wait f_batch");
    let _ = f_inter.wait().expect("wait f_inter");

    for (i, &got) in buf.as_slice::<u32>(n).iter().enumerate() {
        assert_eq!(got, (i as u32 + 100) * 2, "cross-queue mismatch at {i}");
    }

    // 3. CPU -> GPU signaling using standalone `encode_wait` / `encode_signal` + `signal_from_cpu`.
    let v3 = shared_ev.next_signal_value();
    let v4 = shared_ev.next_signal_value();

    // SAFETY: CPU signals `v3` immediately below so the GPU wait always completes.
    let gpu_waiter = unsafe { shared_ev.encode_wait(ctx, MetalQueueKind::Interactive, v3) }
        .expect("encode_wait(v3)");
    let gpu_signaler = shared_ev
        .encode_signal(ctx, MetalQueueKind::Interactive, v4)
        .expect("encode_signal(v4)");

    // Release the GPU wait from the CPU!
    shared_ev.signal_from_cpu(v3);

    assert!(
        shared_ev
            .wait_until_signaled(v4, Duration::from_secs(2))
            .expect("wait_until_signaled(v4)")
    );
    let _ = gpu_waiter.wait().expect("wait gpu_waiter");
    let _ = gpu_signaler.wait().expect("wait gpu_signaler");
    assert!(shared_ev.signaled_value() >= v4);

    // Triggering the earlier timed-out value (`999`) before drop also verifies late-fire block
    // disposal is leak-free and crash-free!
    shared_ev.signal_from_cpu(999);
    assert!(shared_ev.signaled_value() >= 999);
}

#[test]
fn cr32_hardware_gpu_counters_feed_roofline_recorder_with_zero_allocs() {
    // Exclusive write lock ensures no sibling test allocates during the global allocation audit.
    let _gate = TEST_GATE.write().unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let counter_sampling_supported = ctx.supports_timestamp_counter_sampling();

    let msl = r#"
#include <metal_stdlib>
kernel void cr32_roofline_fma(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    float v = a[gid];
    float k = b[gid];
    #pragma unroll 4
    for (uint i = 0; i < 64u; ++i) {
        v = metal::fma(v, k, 0.001f);
    }
    out[gid] = v;
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cr32_roofline_fma", msl, "cr32_roofline_fma")
        .expect("compile cr32_roofline_fma");

    let n = 65_536usize;
    let mut a = ctx.alloc_shared::<f32>(n).expect("alloc a");
    let mut b = ctx.alloc_shared::<f32>(n).expect("alloc b");
    let out = ctx.alloc_shared::<f32>(n).expect("alloc out");
    a.as_mut_slice::<f32>(n).fill(1.25);
    b.as_mut_slice::<f32>(n).fill(0.9999);

    let bindings = [
        MetalBufferBinding::new(0, &a),
        MetalBufferBinding::new(1, &b),
        MetalBufferBinding::new(2, &out),
    ];
    let pass = [MetalDispatchSpec {
        pipeline: &pipe,
        buffers: &bindings,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(n),
        threadgroup: MtlSize::new_1d(256),
        memory_barrier: false,
    }];

    let flops_per_dispatch = (n as u64) * 64 * 2;
    let bytes_per_dispatch = (n as u64) * 12;

    let cfg = RooflineConfig::for_host_defaults().with_gpu_peak_gflops(5_000.0);
    let recorder = RooflineRecorder::with_capacity(cfg, 64);

    // Pre-warm GPU dispatch, counter calibration, and recorder before tracking allocations.
    for _ in 0..3 {
        // SAFETY: Valid 3-buffer FMA kernel with exclusive access.
        let warm_rc = unsafe { ctx.dispatch_batch_on_queue(&pass, MetalQueueKind::Interactive) }
            .expect("warmup GPU counter dispatch");
        let core_rc = ComputeDispatchReceipt::from(warm_rc);
        recorder.record_gpu_receipt(
            "cr32_roofline_fma",
            flops_per_dispatch,
            bytes_per_dispatch,
            &core_rc,
            0,
        );
    }
    recorder.clear();

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    FIRST_ALLOC_SIZE.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.store(true, Ordering::SeqCst);

    let mut nonzero_hw_ns = 0usize;
    let mut last_hw_ns = 0u64;
    let mut last_wall_us = 0u64;

    for _ in 0..8 {
        // SAFETY: Valid 3-buffer FMA kernel with exclusive access.
        let metal_rc = unsafe { ctx.dispatch_batch_on_queue(&pass, MetalQueueKind::Interactive) }
            .expect("steady GPU counter dispatch");
        let core_rc = ComputeDispatchReceipt::from(metal_rc);

        if let Some(hw_ns) = core_rc.hardware_gpu_elapsed_ns() {
            nonzero_hw_ns += 1;
            last_hw_ns = hw_ns;
        }
        last_wall_us = core_rc.wall_elapsed_us;

        recorder.record_gpu_receipt(
            "cr32_roofline_fma",
            flops_per_dispatch,
            bytes_per_dispatch,
            &core_rc,
            0,
        );
    }

    TRACK_ALLOCS.store(false, Ordering::SeqCst);

    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "GPU counter dispatch + RooflineRecorder::record_gpu_receipt allocated on heap (first_size={})",
        FIRST_ALLOC_SIZE.load(Ordering::SeqCst)
    );
    assert_eq!(
        nonzero_hw_ns, 8,
        "every live Apple Silicon Metal dispatch must report non-zero hardware GPU timestamps"
    );

    let report = recorder.report();
    assert_eq!(report.sample_count, 8);
    assert_eq!(report.kernels.len(), 1);
    assert_eq!(report.kernels[0].hardware_unit, HardwareUnit::Gpu);
    assert!(report.achieved_gflops > 0.0);
    assert!(report.achieved_gbps > 0.0);

    eprintln!(
        "[CR32 Hardware GPU Counters] counter_sampling={} | last_gpu_hw_ns={} ns ({:.1} us) | last_wall={} us | achieved={:.1} GFLOP/s, {:.1} GB/s | alloc_count=0",
        counter_sampling_supported,
        last_hw_ns,
        last_hw_ns as f64 / 1_000.0,
        last_wall_us,
        report.achieved_gflops,
        report.achieved_gbps,
    );
}
