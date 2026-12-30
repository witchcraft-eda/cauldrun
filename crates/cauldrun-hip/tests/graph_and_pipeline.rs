//! Live AMD HIP (`gfx1201`) and stub verification for [`HipGraph`], [`HipGraphExec`],
//! cross-stream [`HipEvent`] dependencies, [`HipTripleBufferedPipeline`], and [`HipArena`]
//! zero-stall slab reuse.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_core::compute::ComputeGraph;
use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HIP_PINNED_PAGE_ALIGN, HipArena, HipCompileOptions,
    HipComputeGraph, HipContext, HipError, HipKernelArgs, HipPinnedPool, HipTripleBufferedPipeline,
    PinnedHostBuffer, ds_to_f64, f64_to_ds, hip_disabled_by_env,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

#[test]
fn hip_graph_capture_and_replay_matches_sequential_launches_bit_for_bit() {
    let Some(ctx) = HipContext::global() else {
        assert!(hip_disabled_by_env() || HipContext::devices().is_empty());
        return;
    };

    assert!(
        ctx.supports_graphs(),
        "ROCm 7.2 runtime should export HIP Graph symbols"
    );

    let mut src = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 700);
    src.push_str(DS_FLOAT2_HIP_HEADER);
    src.push_str(
        r#"
extern "C" __global__ void graph_ds_step(
    float2* __restrict__ state,
    const float2* __restrict__ alpha,
    const float2* __restrict__ beta,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    state[gid] = ds_fma(state[gid], alpha[gid], beta[gid]);
}
"#,
    );

    let pipe = ctx
        .compile_module_kernels(
            "cauldrun_hip_graph_ds_step",
            &src,
            &["graph_ds_step"],
            &HipCompileOptions::strict_ieee(),
        )
        .expect("compile graph_ds_step")
        .remove(0);

    let n = 4096usize;
    let n_u32 = n as u32;
    let steps = 50usize;
    let block_x = 256u32;
    let grid = Dim3::grid_1d_for(n_u32, block_x);
    let block = Dim3::new_1d(block_x);

    let mut h_init = vec![[0.0f32; 2]; n];
    let mut h_alpha = vec![[0.0f32; 2]; n];
    let mut h_beta = vec![[0.0f32; 2]; n];
    for i in 0..n {
        h_init[i] = f64_to_ds(0.5 + (i as f64) * 1e-4);
        h_alpha[i] = f64_to_ds(1.0 + 1e-5 + (i % 7) as f64 * 1e-7);
        h_beta[i] = f64_to_ds(2.5e-4 - (i % 11) as f64 * 1e-6);
    }

    let d_alpha = ctx.upload_device(&h_alpha).expect("upload alpha");
    let d_beta = ctx.upload_device(&h_beta).expect("upload beta");
    let mut d_ref = ctx.upload_device(&h_init).expect("upload ref");
    let mut d_graph = ctx.upload_device(&h_init).expect("upload graph");

    let mut ref_args = HipKernelArgs::with_capacity(4);
    ref_args
        .push_buffer(&d_ref)
        .push_buffer(&d_alpha)
        .push_buffer(&d_beta)
        .push_pod(&n_u32);

    let mut graph_args = HipKernelArgs::with_capacity(4);
    graph_args
        .push_buffer(&d_graph)
        .push_buffer(&d_alpha)
        .push_buffer(&d_beta)
        .push_pod(&n_u32);

    let flight = ctx.create_flight().expect("create flight");
    assert!(!flight.is_capturing().expect("is_capturing false"));

    // Reference: 50 direct sequential launches on `flight`.
    for _ in 0..steps {
        // SAFETY: Buffers remain live through `flight.synchronize()`.
        unsafe {
            flight
                .launch(&pipe, grid, block, 0, &ref_args)
                .expect("ref launch");
        }
    }
    flight.synchronize().expect("ref sync");

    // Capture the exact same 50-kernel sequence into a `HipGraph` and instantiate `HipGraphExec`.
    let graph = ctx
        .capture_graph(|cap| {
            assert!(cap.is_capturing().expect("is_capturing during capture"));
            for _ in 0..steps {
                // SAFETY: Buffers stay alive across graph capture and all replays below.
                unsafe {
                    cap.launch(&pipe, grid, block, 0, &graph_args)?;
                }
            }
            Ok(())
        })
        .expect("capture_graph");

    assert_eq!(graph.device_id(), ctx.device_id());
    assert_eq!(graph.node_count(), steps);

    let exec = graph.instantiate().expect("instantiate graph");
    assert_eq!(exec.device_id(), ctx.device_id());
    assert_eq!(exec.node_count(), steps);
    exec.upload(&flight).expect("upload graph");
    flight.synchronize().expect("sync upload");

    // Replay 1x and verify bit-identical output against sequential execution AND < 1e-13 vs f64.
    // SAFETY: `d_graph`, `d_alpha`, `d_beta`, and `pipe` stay alive through `launch_and_sync`.
    let gpu_ms = unsafe { exec.launch_and_sync(&flight) }.expect("launch_and_sync");
    assert!(
        (0.0..50.0).contains(&gpu_ms),
        "unexpected graph GPU duration {gpu_ms} ms"
    );

    let mut out_ref = vec![[0.0f32; 2]; n];
    let mut out_graph = vec![[0.0f32; 2]; n];
    d_ref.copy_to_host(&mut out_ref).expect("download ref");
    d_graph
        .copy_to_host(&mut out_graph)
        .expect("download graph");

    for i in 0..n {
        assert_eq!(
            out_graph[i][0].to_bits(),
            out_ref[i][0].to_bits(),
            "hi bits diverged at {i}"
        );
        assert_eq!(
            out_graph[i][1].to_bits(),
            out_ref[i][1].to_bits(),
            "lo bits diverged at {i}"
        );

        let mut want = ds_to_f64(h_init[i]);
        let a = ds_to_f64(h_alpha[i]);
        let b = ds_to_f64(h_beta[i]);
        for _ in 0..steps {
            want = want * a + b;
        }
        let got = ds_to_f64(out_graph[i]);
        let rel = (got - want).abs() / want.abs().max(1e-30);
        assert!(rel < 1e-13, "ds_float2 graph drift at {i}: rel={rel:.3e}");
    }

    // Replay 4 more times (total 250 steps) and verify repeated `HipGraphExec::launch` works.
    d_ref.copy_from_host(&h_init).expect("reset ref");
    d_graph.copy_from_host(&h_init).expect("reset graph");
    for _ in 0..(steps * 4) {
        // SAFETY: Buffers remain live through synchronize.
        unsafe {
            flight
                .launch(&pipe, grid, block, 0, &ref_args)
                .expect("ref 4x launch");
        }
    }
    flight.synchronize().expect("ref 4x sync");

    for _ in 0..4 {
        // SAFETY: Buffers remain live through `flight.synchronize()`.
        unsafe { exec.launch(&flight) }.expect("graph async launch");
    }
    flight.synchronize().expect("graph 4x sync");

    d_ref.copy_to_host(&mut out_ref).expect("download ref 4x");
    d_graph
        .copy_to_host(&mut out_graph)
        .expect("download graph 4x");
    assert_eq!(out_graph, out_ref);

    // Verify error and panic abort recovery leaves `flight` reusable and not stuck in capture mode.
    let err_res = flight.capture_graph(|cap| {
        // SAFETY: Valid captured launch before returning synthetic error.
        unsafe { cap.launch(&pipe, grid, block, 0, &graph_args)? };
        Err(HipError::InvalidArgument {
            message: "deliberate capture abort".into(),
        })
    });
    assert!(matches!(err_res, Err(HipError::InvalidArgument { .. })));
    assert!(!flight.is_capturing().expect("not capturing after Err"));

    let panic_res = catch_unwind(AssertUnwindSafe(|| {
        let _ = flight.capture_graph(|cap| {
            // SAFETY: Valid captured launch before deliberate panic.
            unsafe { cap.launch(&pipe, grid, block, 0, &graph_args)? };
            panic!("deliberate capture panic");
        });
    }));
    assert!(panic_res.is_err());
    assert!(!flight.is_capturing().expect("not capturing after panic"));

    // Confirm `flight` still captures and replays cleanly after error + panic recovery.
    let recovered = flight
        .capture_graph(|cap| {
            // SAFETY: Valid single-kernel capture after recovery.
            unsafe { cap.launch(&pipe, grid, block, 0, &graph_args) }
        })
        .expect("capture after abort recovery");
    assert_eq!(recovered.node_count(), 1);
    let rec_exec = recovered.instantiate().expect("instantiate recovered");
    // SAFETY: Buffers alive through `launch_and_sync`.
    let _ = unsafe { rec_exec.launch_and_sync(&flight) }.expect("launch recovered");
}

#[test]
fn cross_stream_events_and_triple_buffered_pipeline_overlap_cleanly() {
    let Some(ctx) = HipContext::global() else {
        assert!(matches!(
            HipContext::for_device(0),
            Err(HipError::Unavailable)
        ));
        return;
    };

    let src = r#"
extern "C" __global__ void pipeline_affine_f32(
    const float* __restrict__ inp,
    float* __restrict__ out,
    unsigned int n,
    float scale,
    float bias)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float v = inp[gid];
    // Short ALU chain to exercise concurrent H2D / Compute / D2H overlap while staying < 1 ms.
    #pragma unroll 4
    for (int k = 0; k < 8; ++k) {
        v = fmaf(v, 1.0001f, 0.0002f);
    }
    out[gid] = fmaf(v, scale, bias);
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cauldrun_hip_pipeline_affine", src, "pipeline_affine_f32")
        .expect("compile pipeline_affine_f32");

    // 1. Direct cross-stream `HipEvent` dependency verification (`h2d` -> `compute` -> `d2h`).
    {
        let n = 4096usize;
        let bytes = n * std::mem::size_of::<f32>();
        let h2d = ctx.create_flight().expect("h2d");
        let comp = ctx.create_flight().expect("comp");
        let d2h = ctx.create_flight().expect("d2h");
        let ev_h2d = ctx.create_event(true).expect("ev_h2d");
        let ev_comp = ctx.create_event(true).expect("ev_comp");
        let ev_d2h = ctx.create_event(true).expect("ev_d2h");

        assert_eq!(ev_h2d.device_id(), ctx.device_id());
        assert!(ev_h2d.timing_enabled());

        let mut p_in = ctx.alloc_pinned::<f32>(n).expect("p_in");
        let mut p_out = ctx.alloc_pinned::<f32>(n).expect("p_out");
        for (i, slot) in p_in.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 0.25 - 12.0;
        }
        let mut d_in = ctx.alloc_device::<f32>(n).expect("d_in");
        let d_out = ctx.alloc_device::<f32>(n).expect("d_out");

        let n_u32 = n as u32;
        let scale = 2.0f32;
        let bias = -1.5f32;
        let mut args = HipKernelArgs::with_capacity(5);
        args.push_buffer(&d_in)
            .push_buffer(&d_out)
            .push_pod(&n_u32)
            .push_pod(&scale)
            .push_pod(&bias);
        let grid = Dim3::grid_1d_for(n_u32, 256);
        let block = Dim3::new_1d(256);

        // SAFETY: All pinned and device buffers stay alive until `ev_d2h.synchronize()`.
        unsafe {
            h2d.upload_async(&p_in, &mut d_in, bytes).expect("upload");
            h2d.record_event(&ev_h2d).expect("rec h2d");

            comp.wait_event(&ev_h2d).expect("wait h2d");
            comp.launch(&pipe, grid, block, 0, &args).expect("launch");
            comp.record_event(&ev_comp).expect("rec comp");

            d2h.wait_event(&ev_comp).expect("wait comp");
            d2h.download_async(&d_out, &mut p_out, bytes)
                .expect("download");
            d2h.record_event(&ev_d2h).expect("rec d2h");
        }
        ev_d2h.synchronize().expect("sync d2h");
        assert!(ev_h2d.is_complete().expect("h2d complete"));
        assert!(ev_comp.is_complete().expect("comp complete"));
        assert!(ev_d2h.is_complete().expect("d2h complete"));
        let comp_ms = ev_comp.elapsed_ms_since(&ev_h2d).expect("elapsed");
        assert!(comp_ms.is_finite() && comp_ms >= 0.0);

        let got = p_out.as_slice::<f32>(n);
        for (i, &g) in got.iter().enumerate() {
            let mut v = (i as f32) * 0.25 - 12.0;
            for _ in 0..8 {
                v = v.mul_add(1.0001f32, 0.0002f32);
            }
            let want = v.mul_add(scale, bias);
            assert!(
                (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                "cross-stream mismatch at {i}: got={g} want={want}"
            );
        }
    }

    // 2. Triple-buffered 3-stream pipeline across 16 batches in strict FIFO order.
    // Default constructor keeps GPU timing events disabled (`hipEventDisableTiming`) for throughput.
    let n = 32_768usize;
    let bytes = n * std::mem::size_of::<f32>();
    let batches = 16usize;
    let mut pipeline =
        HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, n, n).expect("create pipeline");
    assert!(!pipeline.timing_enabled());
    assert_eq!(pipeline.slot_count(), 3);
    assert_eq!(pipeline.input_bytes(), bytes);
    assert_eq!(pipeline.output_bytes(), bytes);
    assert_eq!(pipeline.device_id(), ctx.device_id());

    // Zero-batch fast path.
    let empty_tel = pipeline
        .run_batches(0, |_, _| Ok(0), |_, _, _, _| Ok(0), |_, _, _| Ok(()))
        .expect("empty run_batches");
    assert_eq!(empty_tel.batches, 0);

    let n_u32 = n as u32;
    let grid = Dim3::grid_1d_for(n_u32, 256);
    let block = Dim3::new_1d(256);
    let mut seen_order = Vec::with_capacity(batches);
    let consumed_count = std::sync::atomic::AtomicUsize::new(0);
    let mut fill3_before_consume0 = false;

    let tel = pipeline
        .run_batches(
            batches,
            |batch_idx, pinned_in| {
                if batch_idx == 3 && consumed_count.load(std::sync::atomic::Ordering::Relaxed) == 0
                {
                    fill3_before_consume0 = true;
                }
                let slice = pinned_in.as_mut_slice::<f32>(n);
                let offset = (batch_idx as f32) * 0.5;
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = offset + (i as f32) * 1e-3;
                }
                Ok(bytes)
            },
            |batch_idx, compute, dev_in, dev_out| {
                let scale = 1.5f32 + (batch_idx as f32) * 0.1;
                let bias = -0.25f32 * (batch_idx as f32);
                let mut args = HipKernelArgs::with_capacity(5);
                args.push_buffer(dev_in)
                    .push_buffer(dev_out)
                    .push_pod(&n_u32)
                    .push_pod(&scale)
                    .push_pod(&bias);
                // SAFETY: `dev_in` and `dev_out` hold `n` `f32` elements and stay alive through
                // `d2h_done.synchronize()`.
                unsafe {
                    compute.launch(&pipe, grid, block, 0, &args)?;
                }
                Ok(bytes)
            },
            |batch_idx, pinned_out, out_bytes| {
                assert_eq!(out_bytes, bytes);
                consumed_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                seen_order.push(batch_idx);
                let got = pinned_out.as_slice::<f32>(n);
                let offset = (batch_idx as f32) * 0.5;
                let scale = 1.5f32 + (batch_idx as f32) * 0.1;
                let bias = -0.25f32 * (batch_idx as f32);
                for i in [0, 1, 77, n / 2, n - 1] {
                    let mut v = offset + (i as f32) * 1e-3;
                    for _ in 0..8 {
                        v = v.mul_add(1.0001f32, 0.0002f32);
                    }
                    let want = v.mul_add(scale, bias);
                    assert!(
                        (got[i] - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "batch {batch_idx}[{i}]: got={} want={want}",
                        got[i]
                    );
                }
                Ok(())
            },
        )
        .expect("triple-buffered run_batches");

    assert!(
        fill3_before_consume0,
        "decoupled pinned_in must start refilling batch 3 on h2d_done before batch 0 d2h_done/consume_output"
    );
    assert_eq!(seen_order, (0..batches).collect::<Vec<_>>());
    assert_eq!(tel.batches, batches);
    assert_eq!(tel.total_h2d_ms, 0.0);
    assert_eq!(tel.total_compute_ms, 0.0);
    assert_eq!(tel.total_d2h_ms, 0.0);
    assert_eq!(tel.total_h2d_bytes, (batches * bytes) as u64);
    assert_eq!(tel.total_d2h_bytes, (batches * bytes) as u64);
    assert!(tel.wall_ms > 0.0 && tel.wall_ms < 500.0);
    assert!(tel.effective_bandwidth_gbps() > 0.0);

    // 2b. Opt-in timing events via `with_timing_events(true)` / `set_timing_events(false)` toggle.
    let mut timed_pipe = HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, 4096, 4096)
        .expect("create pipeline for opt-in timing")
        .with_timing_events(true)
        .expect("enable timing events");
    assert!(timed_pipe.timing_enabled());
    let timed_bytes = 4096 * std::mem::size_of::<f32>();
    let timed_n_u32 = 4096u32;
    let timed_tel = timed_pipe
        .run_batches(
            6,
            |b, pin_in| {
                pin_in.as_mut_slice::<f32>(4096).fill(1.0 + b as f32);
                Ok(timed_bytes)
            },
            |_, comp, dev_in, dev_out| {
                let scale = 2.0f32;
                let bias = 0.5f32;
                let mut args = HipKernelArgs::with_capacity(5);
                args.push_buffer(dev_in)
                    .push_buffer(dev_out)
                    .push_pod(&timed_n_u32)
                    .push_pod(&scale)
                    .push_pod(&bias);
                // SAFETY: Buffers belong to `timed_pipe` and stay alive through sync.
                unsafe {
                    comp.launch(
                        &pipe,
                        Dim3::grid_1d_for(timed_n_u32, 256),
                        Dim3::new_1d(256),
                        0,
                        &args,
                    )?;
                }
                Ok(timed_bytes)
            },
            |b, pin_out, out_bytes| {
                assert_eq!(out_bytes, timed_bytes);
                assert!(pin_out.as_slice::<f32>(4096)[0] > 2.0 + b as f32);
                Ok(())
            },
        )
        .expect("opt-in timed run_batches");
    assert_eq!(timed_tel.batches, 6);
    assert!(
        timed_tel.total_h2d_ms + timed_tel.total_compute_ms + timed_tel.total_d2h_ms > 0.0,
        "opt-in timed pipeline should collect non-zero GPU stage telemetry"
    );
    timed_pipe
        .set_timing_events(false)
        .expect("disable timing events in place");
    assert!(!timed_pipe.timing_enabled());

    // 3. Verify clean error & panic cleanup leaves the pipeline reusable.
    let err = pipeline.run_batches(
        5,
        |b, _| {
            if b == 2 {
                Err(HipError::InvalidArgument {
                    message: "abort batch 2".into(),
                })
            } else {
                Ok(bytes)
            }
        },
        |_, _, _, _| Ok(bytes),
        |_, _, _| Ok(()),
    );
    assert!(matches!(err, Err(HipError::InvalidArgument { .. })));

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = pipeline.run_batches(
            4,
            |b, _| {
                if b == 1 {
                    panic!("deliberate pipeline panic");
                }
                Ok(bytes)
            },
            |_, _, _, _| Ok(bytes),
            |_, _, _| Ok(()),
        );
    }));
    assert!(panicked.is_err());

    // Confirm pipeline still succeeds after error + panic cleanup.
    let post = pipeline
        .run_batches(
            2,
            |_, _| Ok(bytes),
            |_, _, _, _| Ok(bytes),
            |_, _, _| Ok(()),
        )
        .expect("pipeline reusable after cleanup");
    assert_eq!(post.batches, 2);

    // 4. Verify untimed (`hipEventDisableTiming`) fast-path pipeline mode.
    let mut untimed =
        HipTripleBufferedPipeline::for_elements_with_timing::<f32, f32>(ctx, 1024, 1024, false)
            .expect("create untimed pipeline");
    assert!(!untimed.timing_enabled());
    let u_tel = untimed
        .run_batches(
            6,
            |_, pin_in| {
                pin_in.as_mut_slice::<f32>(1024).fill(1.0);
                Ok(1024 * std::mem::size_of::<f32>())
            },
            |_, comp, dev_in, dev_out| {
                let sz_u32 = 1024u32;
                let scale = 2.0f32;
                let bias = 0.5f32;
                let mut args = HipKernelArgs::with_capacity(5);
                args.push_buffer(dev_in)
                    .push_buffer(dev_out)
                    .push_pod(&sz_u32)
                    .push_pod(&scale)
                    .push_pod(&bias);
                // SAFETY: `dev_in` and `dev_out` hold `1024` `f32` elements and stay alive through sync.
                unsafe {
                    comp.launch(
                        &pipe,
                        Dim3::grid_1d_for(sz_u32, 256),
                        Dim3::new_1d(256),
                        0,
                        &args,
                    )?;
                }
                Ok(1024 * std::mem::size_of::<f32>())
            },
            |_, pin_out, out_bytes| {
                assert_eq!(out_bytes, 1024 * std::mem::size_of::<f32>());
                assert!(pin_out.as_slice::<f32>(1024)[0] > 2.0);
                Ok(())
            },
        )
        .expect("untimed run_batches");
    assert_eq!(u_tel.batches, 6);
    assert_eq!(u_tel.total_h2d_ms, 0.0);
    assert_eq!(u_tel.total_compute_ms, 0.0);
    assert_eq!(u_tel.total_d2h_ms, 0.0);
}

#[test]
fn hip_arena_slab_pooling_eliminates_steady_state_hip_malloc_stalls() {
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let arena = HipArena::new(ctx);
    arena
        .prewarm_device_bytes(&[1024, 4096, 65_536])
        .expect("prewarm device");
    arena
        .prewarm_pinned_bytes(&[1024, 4096])
        .expect("prewarm pinned");

    let warm = arena.stats();
    assert_eq!(warm.device_allocations, 3);
    assert_eq!(warm.pinned_allocations, 2);

    // Varying sizes inside prewarmed power-of-two slabs must incur ZERO new `hipMalloc` calls.
    for iter in 0..200usize {
        let sz = 1025 + (iter * 13) % 3000; // fits inside the 4096-byte slab
        let dev = arena.lease_device_bytes(sz).expect("slab dev lease");
        let pin = arena.lease_pinned_bytes(sz).expect("slab pin lease");
        assert_eq!(dev.logical_bytes(), sz);
        assert!(dev.byte_len() >= 4096);
        assert_eq!(pin.logical_bytes(), sz);
        assert!(pin.byte_len() >= 4096);
    }

    let after = arena.stats();
    assert_eq!(
        after.device_allocations, warm.device_allocations,
        "steady-state slab leases must not trigger hipMalloc"
    );
    assert_eq!(
        after.pinned_allocations, warm.pinned_allocations,
        "steady-state slab leases must not trigger hipHostMalloc"
    );
    assert_eq!(after.device_reuses, 200);
    assert_eq!(after.pinned_reuses, 200);

    // 64-size multi-class churn: hold 64 sizes concurrently, drop to pool, then churn with 0 allocs.
    let churn_arena = HipArena::new(ctx);
    let churn_sizes: [usize; 64] = std::array::from_fn(|i| (i + 1) * 4096);
    churn_arena
        .prewarm_device_bytes(&churn_sizes)
        .expect("prewarm 64 sizes");
    let before_churn = churn_arena.stats();
    assert_eq!(before_churn.pooled_device_buffers, 64);
    for iter in 0..512usize {
        let req = churn_sizes[iter & 63];
        let lease = churn_arena.lease_device_bytes(req).expect("64-size lease");
        assert_eq!(lease.logical_bytes(), req);
        assert!(lease.byte_len() >= req);
    }
    let after_churn = churn_arena.stats();
    assert_eq!(
        after_churn.device_allocations,
        before_churn.device_allocations
    );
    assert_eq!(after_churn.device_reuses, 512);
    churn_arena.set_max_device_idle_bytes(256 * 1024);
    let trimmed = churn_arena.stats();
    assert!(trimmed.device_evictions > 0);
    assert!(trimmed.pooled_device_bytes <= 256 * 1024);
}

#[test]
fn hip_graph_exec_in_place_kernel_param_update_swaps_buffers_and_scalars_without_reinstantiation() {
    let Some(ctx) = HipContext::global() else {
        assert!(hip_disabled_by_env() || HipContext::devices().is_empty());
        return;
    };

    assert!(
        ctx.supports_graph_kernel_param_update(),
        "ROCm 7.2 runtime should export hipGraphExecKernelNodeSetParams"
    );

    let src = r#"
extern "C" __global__ void graph_param_scale_add(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n,
    float scale,
    float bias)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        dst[gid] = fmaf(src[gid], scale, bias);
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline(
            "cauldrun_hip_graph_param_scale_add",
            src,
            "graph_param_scale_add",
        )
        .expect("compile graph_param_scale_add");

    let n = 4096usize;
    let n_u32 = n as u32;
    let grid = Dim3::grid_1d_for(n_u32, 256);
    let block = Dim3::new_1d(256);

    let h_in_a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let h_in_b: Vec<f32> = (0..n).map(|i| (i as f32) * -0.5 + 10.0).collect();
    let d_in_a = ctx.upload_device(&h_in_a).expect("upload a");
    let d_in_b = ctx.upload_device(&h_in_b).expect("upload b");
    let d_mid_a = ctx.alloc_device::<f32>(n).expect("alloc mid_a");
    let d_mid_b = ctx.alloc_device::<f32>(n).expect("alloc mid_b");
    let d_out_a = ctx.alloc_device::<f32>(n).expect("alloc out_a");
    let d_out_b = ctx.alloc_device::<f32>(n).expect("alloc out_b");

    let mut args0 = HipKernelArgs::with_capacity(5);
    args0
        .push_buffer(&d_in_a)
        .push_buffer(&d_mid_a)
        .push_pod(&n_u32)
        .push_pod(&2.0f32)
        .push_pod(&1.5f32);

    let mut args1 = HipKernelArgs::with_capacity(5);
    args1
        .push_buffer(&d_mid_a)
        .push_buffer(&d_out_a)
        .push_pod(&n_u32)
        .push_pod(&3.0f32)
        .push_pod(&-0.5f32);

    let graph = ctx
        .capture_graph(|cap| {
            // SAFETY: Buffers remain live across capture and replays below.
            unsafe {
                cap.launch(&pipe, grid, block, 0, &args0)?;
                cap.launch(&pipe, grid, block, 0, &args1)?;
            }
            Ok(())
        })
        .expect("capture 2-node graph");

    assert_eq!(graph.kernel_node_count(), 2);
    let mut exec = graph.instantiate().expect("instantiate 2-node graph");
    // Drop the source `HipGraph` immediately to verify `HipGraphExec` keeps node handles alive!
    #[allow(clippy::drop_non_drop)]
    drop(graph);

    assert_eq!(exec.kernel_node_count(), 2);
    assert!(exec.supports_kernel_param_update());

    let flight = ctx.create_flight().expect("create flight");
    exec.upload(&flight).expect("upload exec");
    flight.synchronize().expect("sync upload");

    // 1. Run with original captured parameters -> writes `d_out_a`.
    // SAFETY: All referenced buffers remain live through `launch_and_sync`.
    let _ = unsafe { exec.launch_and_sync(&flight) }.expect("launch initial");
    let mut got_a = vec![0.0f32; n];
    d_out_a.copy_to_host(&mut got_a).expect("read out_a");
    for i in [0, 7, 513, n - 1] {
        let want = (h_in_a[i] * 2.0 + 1.5) * 3.0 - 0.5;
        assert!((got_a[i] - want).abs() <= 1e-4 * want.abs().max(1.0));
    }

    // 2. Swap BOTH device pointers AND scalars on both nodes in-place without re-instantiating!
    let mut new_args0 = HipKernelArgs::with_capacity(5);
    new_args0
        .push_buffer(&d_in_b)
        .push_buffer(&d_mid_b)
        .push_pod(&n_u32)
        .push_pod(&-1.25f32)
        .push_pod(&4.0f32);

    let mut new_args1 = HipKernelArgs::with_capacity(5);
    new_args1
        .push_buffer(&d_mid_b)
        .push_buffer(&d_out_b)
        .push_pod(&n_u32)
        .push_pod(&0.5f32)
        .push_pod(&7.25f32);

    exec.update_kernel_node_params(0, &new_args0)
        .expect("update node 0 params");
    exec.update_kernel_node_params(1, &new_args1)
        .expect("update node 1 params");

    // SAFETY: Updated buffers (`d_in_b`, `d_mid_b`, `d_out_b`) stay alive through `launch_and_sync`.
    let _ = unsafe { exec.launch_and_sync(&flight) }.expect("launch mutated");
    let mut got_b = vec![0.0f32; n];
    d_out_b.copy_to_host(&mut got_b).expect("read out_b");
    for i in [0, 7, 513, n - 1] {
        let want = (h_in_b[i] * -1.25 + 4.0) * 0.5 + 7.25;
        assert!(
            (got_b[i] - want).abs() <= 1e-4 * want.abs().max(1.0),
            "mutated graph mismatch at {i}: got={} want={want}",
            got_b[i]
        );
    }

    // 3. Reject out-of-bounds node index and wrong argument count cleanly.
    assert!(matches!(
        exec.update_kernel_node_params(2, &new_args0),
        Err(HipError::InvalidArgument { .. })
    ));
    let mut short_args = HipKernelArgs::with_capacity(2);
    short_args.push_buffer(&d_in_b).push_buffer(&d_mid_b);
    assert!(matches!(
        exec.update_kernel_node_params(0, &short_args),
        Err(HipError::InvalidArgument { .. })
    ));
}

#[test]
fn mapped_zero_copy_pinned_host_buffer_receives_gpu_writes_without_d2h_dma() {
    let Some(ctx) = HipContext::global() else {
        assert!(hip_disabled_by_env() || HipContext::devices().is_empty());
        return;
    };

    if !ctx.info().can_map_host_memory {
        return;
    }

    // Verify regular pinned buffer is NOT mapped and rejected by `push_mapped_pinned`.
    let unmapped = ctx.alloc_pinned::<u64>(64).expect("unmapped pinned");
    assert!(!unmapped.is_mapped());
    assert!(unmapped.device_ptr().is_none());
    assert!(unmapped.device_addr().is_none());
    let mut bad_args = HipKernelArgs::new();
    assert!(matches!(
        bad_args.push_mapped_pinned(&unmapped),
        Err(HipError::InvalidArgument { .. })
    ));

    // Allocate 512 B convergence bitmask (64 x u64) and 8 B scalar norm (f64) as mapped zero-copy.
    let mapped_mask = PinnedHostBuffer::new_mapped(ctx, 512).expect("mapped 512 B mask");
    let mapped_norm = PinnedHostBuffer::new_mapped(ctx, 8).expect("mapped 8 B norm");
    assert!(mapped_mask.is_mapped());
    assert!(mapped_mask.device_ptr().is_some());
    assert!(mapped_mask.device_addr().is_some());
    assert!(mapped_norm.is_mapped());
    assert!(mapped_norm.device_ptr().is_some());

    let src = r#"
extern "C" __global__ void write_mapped_status(
    unsigned long long* __restrict__ bitmask,
    double* __restrict__ norm_out,
    unsigned int iter_id)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < 64) {
        bitmask[tid] = (1ULL << (tid & 63)) ^ (0xA5A50000ULL + (unsigned long long)iter_id);
    }
    if (tid == 0) {
        norm_out[0] = 1.25 * (double)(iter_id + 1) + 0.000125;
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline(
            "cauldrun_hip_write_mapped_status",
            src,
            "write_mapped_status",
        )
        .expect("compile write_mapped_status");

    let flight = ctx.create_flight().expect("create flight");
    let mut args = HipKernelArgs::with_capacity(3);
    for iter in 0..10u32 {
        args.clear();
        args.push_mapped_pinned(&mapped_mask)
            .expect("push mapped mask")
            .push_mapped_pinned(&mapped_norm)
            .expect("push mapped norm")
            .push_pod(&iter);

        // SAFETY: Both mapped buffers stay alive and unread on host until `flight.synchronize()`.
        unsafe {
            flight
                .launch(&pipe, Dim3::new_1d(1), Dim3::new_1d(64), 0, &args)
                .expect("launch write_mapped_status");
        }
        flight.synchronize().expect("sync mapped write");

        // Observe GPU writes directly in host RAM with ZERO `download_async` / `hipMemcpy` call!
        let mask = mapped_mask.as_slice::<u64>(64);
        for (lane, &word) in mask.iter().enumerate() {
            let want = (1u64 << (lane & 63)) ^ (0xA5A5_0000u64 + u64::from(iter));
            assert_eq!(
                word, want,
                "mapped bitmask mismatch iter={iter} lane={lane}"
            );
        }
        let norm = mapped_norm.as_slice::<f64>(1)[0];
        let want_norm = 1.25 * f64::from(iter + 1) + 0.000_125;
        assert!(
            (norm - want_norm).abs() < 1e-12,
            "mapped scalar norm mismatch iter={iter}: got={norm} want={want_norm}"
        );
    }
}

#[test]
fn hip_pinned_pool_4k_slabs_and_sdma_chunked_pipeline_work_live() {
    let Some(ctx) = HipContext::global() else {
        assert!(HipPinnedPool::global().is_none());
        return;
    };

    // 1. 4 KiB-aligned `HipPinnedPool` prewarm, reuse, mapped pool, and LRU eviction.
    let pool = HipPinnedPool::with_max_idle_bytes(ctx, 256 * 1024);
    pool.prewarm_bytes(&[1024, 32 * 1024])
        .expect("prewarm standard pinned pool");
    if ctx.info().can_map_host_memory {
        pool.prewarm_mapped_bytes(&[512])
            .expect("prewarm mapped pinned pool");
    }

    let warm = pool.stats();
    assert_eq!(warm.allocations, 2);
    for iter in 0..100usize {
        let req = 512 + (iter * 19) % 3000;
        let lease = pool.lease_bytes(req).expect("pool lease");
        assert_eq!(lease.logical_bytes(), req);
        assert!(lease.byte_len().is_multiple_of(HIP_PINNED_PAGE_ALIGN));
        assert!((lease.as_ptr() as usize).is_multiple_of(HIP_PINNED_PAGE_ALIGN));
    }
    if ctx.info().can_map_host_memory {
        for _ in 0..50 {
            let mlease = pool.lease_mapped_bytes(512).expect("mapped pool lease");
            assert!(mlease.is_mapped());
            assert!(mlease.device_ptr().is_some());
            assert!(mlease.byte_len().is_multiple_of(HIP_PINNED_PAGE_ALIGN));
        }
    }
    let after = pool.stats();
    assert_eq!(after.allocations, warm.allocations);
    assert_eq!(after.reuses, 100);
    if ctx.info().can_map_host_memory {
        assert_eq!(after.mapped_allocations, warm.mapped_allocations);
        assert_eq!(after.mapped_reuses, 50);
    }
    pool.trim_idle();
    assert_eq!(pool.stats().pooled_bytes, 0);

    // 2. Verify SDMA chunked `HipTripleBufferedPipeline` (`4 MiB` chunks across `12 MiB` batch).
    let src = r#"
extern "C" __global__ void chunk_verify_kernel(
    const unsigned int* __restrict__ inp,
    unsigned int* __restrict__ out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = inp[gid] ^ 0x5A5A5A5Au;
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cauldrun_hip_chunk_verify", src, "chunk_verify_kernel")
        .expect("compile chunk_verify_kernel");

    let elems = 3 * 1024 * 1024; // 12 MiB -> 3 x 4 MiB SDMA chunks
    let bytes = elems * std::mem::size_of::<u32>();
    let n_u32 = elems as u32;
    let grid = Dim3::grid_1d_for(n_u32, 256);
    let block = Dim3::new_1d(256);

    let mut pipeline =
        HipTripleBufferedPipeline::for_elements_with_timing::<u32, u32>(ctx, elems, elems, false)
            .expect("create 12 MiB pipeline")
            .with_sdma_chunk_bytes(4 * 1024 * 1024);
    assert_eq!(pipeline.sdma_chunk_bytes(), 4 * 1024 * 1024);

    let sample_indices = [
        0usize,
        1,
        1024 * 1024 - 1,
        1024 * 1024,
        2 * 1024 * 1024 - 1,
        2 * 1024 * 1024,
        elems - 1,
    ];
    let tel = pipeline
        .run_batches(
            4,
            |b, pin_in| {
                let s = pin_in.as_mut_slice::<u32>(elems);
                for &idx in &sample_indices {
                    s[idx] = (idx as u32).wrapping_add((b as u32) * 17);
                }
                Ok(bytes)
            },
            |_, comp, dev_in, dev_out| {
                let mut args = HipKernelArgs::with_capacity(3);
                args.push_buffer(dev_in)
                    .push_buffer(dev_out)
                    .push_pod(&n_u32);
                // SAFETY: Pipeline buffers stay alive through `d2h_done.synchronize()`.
                unsafe { comp.launch(&pipe, grid, block, 0, &args)? };
                Ok(bytes)
            },
            |b, pin_out, out_bytes| {
                assert_eq!(out_bytes, bytes);
                let s = pin_out.as_slice::<u32>(elems);
                for &idx in &sample_indices {
                    let want = ((idx as u32).wrapping_add((b as u32) * 17)) ^ 0x5A5A_5A5A;
                    assert_eq!(s[idx], want, "SDMA chunk boundary mismatch b={b} idx={idx}");
                }
                Ok(())
            },
        )
        .expect("chunked run_batches");
    assert_eq!(tel.batches, 4);
}

#[test]
fn hip_graph_launch_repeat_and_compute_graph_param_update_report_hardware_ns() {
    let mut empty = HipComputeGraph::empty();
    assert!(!empty.supports_kernel_param_update());
    assert_eq!(empty.launch_repeat(100), Err(HipError::Unavailable));
    assert_eq!(
        empty.update_kernel_node_params(0, &HipKernelArgs::new()),
        Err(HipError::Unavailable)
    );

    let Some(ctx) = HipContext::global() else {
        assert!(hip_disabled_by_env() || HipContext::devices().is_empty());
        return;
    };

    if !ctx.supports_graphs() {
        return;
    }

    let src = r#"
extern "C" __global__ void cr32_repeat_inc(
    unsigned int* __restrict__ data,
    unsigned int n,
    unsigned int step)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        data[gid] += step;
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cr32_hip_repeat_inc", src, "cr32_repeat_inc")
        .expect("compile cr32_repeat_inc");

    let n = 1024usize;
    let n_u32 = n as u32;
    let step1 = 1u32;
    let step2 = 3u32;
    let grid = Dim3::grid_1d_for(n_u32, 256);
    let block = Dim3::new_1d(256);

    let mut d_a = ctx.upload_device(&vec![0u32; n]).expect("upload d_a");
    let mut d_b = ctx.upload_device(&vec![0u32; n]).expect("upload d_b");

    let mut args_a = HipKernelArgs::with_capacity(3);
    args_a.push_buffer(&d_a).push_pod(&n_u32).push_pod(&step1);

    let mut args_b = HipKernelArgs::with_capacity(3);
    args_b.push_buffer(&d_b).push_pod(&n_u32).push_pod(&step2);

    // 1. Direct `HipGraphExec::launch_repeat(100)` with hardware HipEvent timing.
    let graph = ctx
        .capture_graph(|cap| {
            // SAFETY: `d_a` and `pipe` stay alive across capture and replays below.
            unsafe { cap.launch(&pipe, grid, block, 0, &args_a) }
        })
        .expect("capture repeat graph");

    let exec = graph.instantiate().expect("instantiate repeat graph");
    let flight = ctx.create_flight().expect("create flight");
    exec.upload(&flight).expect("upload repeat graph");
    flight.synchronize().expect("sync upload");

    // SAFETY: `d_a` and `pipe` stay alive through `launch_repeat`.
    let zero_ms = unsafe { exec.launch_repeat(&flight, 0) }.expect("launch_repeat(0)");
    assert_eq!(zero_ms, 0.0);

    // SAFETY: `d_a` and `pipe` stay alive through `launch_repeat`.
    let elapsed_ms = unsafe { exec.launch_repeat(&flight, 100) }.expect("launch_repeat(100)");
    assert!(
        elapsed_ms > 0.0 && elapsed_ms < 500.0,
        "unexpected HipGraphExec::launch_repeat elapsed_ms={elapsed_ms}"
    );

    let mut out_a = vec![0u32; n];
    d_a.copy_to_host(&mut out_a).expect("download d_a");
    assert!(out_a.iter().all(|&v| v == 100));

    // 2. `HipComputeGraph::launch_repeat` + `update_kernel_node_params` + hardware `gpu_hardware_ns`.
    d_a.copy_from_host(&vec![0u32; n]).expect("reset d_a");

    // SAFETY: `d_a`, `d_b`, and `pipe` outlive `compute_graph`.
    let mut compute_graph =
        unsafe { HipComputeGraph::from_graph(ctx, &graph) }.expect("build live HipComputeGraph");

    let single_receipt = compute_graph.launch().expect("single ComputeGraph::launch");
    assert!(single_receipt.hardware_gpu_elapsed_ns().is_some());

    let repeat_receipt = compute_graph
        .launch_repeat(99)
        .expect("HipComputeGraph::launch_repeat(99)");
    assert!(
        repeat_receipt.gpu_hardware_ns.is_some_and(|ns| ns > 0),
        "HipComputeGraph::launch_repeat must populate hardware gpu_hardware_ns"
    );

    d_a.copy_to_host(&mut out_a)
        .expect("download d_a after 100");
    assert!(out_a.iter().all(|&v| v == 100));

    if compute_graph.supports_kernel_param_update() {
        compute_graph
            .update_kernel_node_params(0, &args_b)
            .expect("update_kernel_node_params on HipComputeGraph");

        let mutated_receipt = compute_graph
            .launch_repeat(50)
            .expect("HipComputeGraph::launch_repeat(50) after param update");
        assert!(mutated_receipt.gpu_hardware_ns.is_some_and(|ns| ns > 0));

        let mut out_b = vec![0u32; n];
        d_b.copy_to_host(&mut out_b).expect("download d_b");
        assert!(out_b.iter().all(|&v| v == 150));
    }

    #[allow(clippy::drop_non_drop)]
    drop(compute_graph);
    let _ = (&mut d_a, &mut d_b);
}
