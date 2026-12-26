//! Live AMD HIP (`gfx1201`) and stub verification for [`HipGraph`], [`HipGraphExec`],
//! cross-stream [`HipEvent`] dependencies, [`HipTripleBufferedPipeline`], and [`HipArena`]
//! zero-stall slab reuse.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipArena, HipCompileOptions, HipContext, HipError, HipKernelArgs,
    HipTripleBufferedPipeline, ds_to_f64, f64_to_ds, hip_disabled_by_env,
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
    let n = 32_768usize;
    let bytes = n * std::mem::size_of::<f32>();
    let batches = 16usize;
    let mut pipeline =
        HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, n, n).expect("create pipeline");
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

    let tel = pipeline
        .run_batches(
            batches,
            |batch_idx, pinned_in| {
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

    assert_eq!(seen_order, (0..batches).collect::<Vec<_>>());
    assert_eq!(tel.batches, batches);
    assert_eq!(tel.total_h2d_bytes, (batches * bytes) as u64);
    assert_eq!(tel.total_d2h_bytes, (batches * bytes) as u64);
    assert!(tel.wall_ms > 0.0 && tel.wall_ms < 500.0);
    assert!(tel.effective_bandwidth_gbps() > 0.0);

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
}
