//! Demonstrates asynchronous CPU↔GPU overlap using double-buffered [`MetalFlight`] handles
//! over Unified Memory, hardware `GPUStartTime`/`GPUEndTime` receipts, and [`SharedMetalArena`]
//! zero-allocation reuse.

use cauldrun::metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, SharedMetalArena,
    ds_to_f64, f64_to_ds,
};

fn main() {
    let Some(ctx) = MetalContext::global() else {
        println!(
            "Apple Metal unavailable or disabled via CAULDRUN_DISABLE_METAL=1; skipping MetalFlight demo."
        );
        return;
    };

    let mut msl = String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + 512);
    msl.push_str("#include <metal_stdlib>\n");
    msl.push_str(DS_FLOAT2_MSL_HEADER);
    msl.push_str(
        r#"
kernel void ds_rotate_batch(
    device const float2* angles [[buffer(0)]],
    device ds_complex* out_twiddles [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        out_twiddles[gid] = dsc_exp_i(angles[gid]);
    }
}
"#,
    );

    let pipe = ctx
        .compile_library_kernels_with_options(
            "cauldrun_example_metal_flight",
            &msl,
            &["ds_rotate_batch"],
            false,
        )
        .expect("compile ds_rotate_batch")
        .pop()
        .expect("pipeline");

    let arena = SharedMetalArena::new(ctx);
    let n = 4_096usize;
    let n_u32 = n as u32;
    let batches = 6usize;

    // Two disjoint ping-pong slot pairs so the CPU populates/verifies slot B while the GPU
    // executes slot A asynchronously.
    let mut in_a = arena.lease::<[f32; 2]>(n).expect("lease in_a");
    let out_a = arena.lease::<[f32; 4]>(n).expect("lease out_a");
    let mut in_b = arena.lease::<[f32; 2]>(n).expect("lease in_b");
    let out_b = arena.lease::<[f32; 4]>(n).expect("lease out_b");

    let fill_angles = |buf: &mut cauldrun::metal::SharedMetalBuffer, batch: usize| {
        let base = (batch as f64) * 1.25;
        for (i, slot) in buf.as_mut_slice::<[f32; 2]>(n).iter_mut().enumerate() {
            let theta = base + 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
            *slot = f64_to_ds(theta);
        }
    };

    let verify_batch = |in_buf: &cauldrun::metal::SharedMetalBuffer,
                        out_buf: &cauldrun::metal::SharedMetalBuffer| {
        let angles = in_buf.as_slice::<[f32; 2]>(n);
        let twiddles = out_buf.as_slice::<[f32; 4]>(n);
        let mut max_err = 0.0_f64;

        for i in 0..n {
            let theta = ds_to_f64(angles[i]);
            let (want_s, want_c) = theta.sin_cos();
            let got_c = ds_to_f64([twiddles[i][0], twiddles[i][1]]);
            let got_s = ds_to_f64([twiddles[i][2], twiddles[i][3]]);
            max_err = max_err.max((got_c - want_c).hypot(got_s - want_s));
        }

        assert!(max_err < 1e-13, "ds_complex twiddle error {max_err:.3e}");
        max_err
    };

    let mut worst_err = 0.0_f64;
    let mut total_gpu_us = 0u64;

    for pair in 0..(batches / 2) {
        fill_angles(&mut in_a, pair * 2);

        // SAFETY: `in_a` and `out_a` are disjoint `n`-element shared buffers borrowed for `flight_a`.
        let flight_a = unsafe {
            ctx.dispatch_1d_async(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &in_a),
                    MetalBufferBinding::new(1, &out_a),
                ],
                &[MetalBytesBinding::from_pod(2, &n_u32)],
                n,
                0,
            )
        }
        .expect("dispatch slot A async");

        // Overlap CPU preparation of slot B while slot A executes on the GPU.
        fill_angles(&mut in_b, pair * 2 + 1);

        // SAFETY: `in_b` and `out_b` are disjoint from slot A and borrowed for `flight_b`.
        let flight_b = unsafe {
            ctx.dispatch_1d_async(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &in_b),
                    MetalBufferBinding::new(1, &out_b),
                ],
                &[MetalBytesBinding::from_pod(2, &n_u32)],
                n,
                0,
            )
        }
        .expect("dispatch slot B async");

        // Wait on slot A and run FP64 verification on CPU while slot B completes on GPU.
        let receipt_a = flight_a.wait().expect("wait slot A");
        total_gpu_us += receipt_a.effective_elapsed_us();
        worst_err = worst_err.max(verify_batch(&in_a, &out_a));

        let receipt_b = flight_b.wait().expect("wait slot B");
        total_gpu_us += receipt_b.effective_elapsed_us();
        worst_err = worst_err.max(verify_batch(&in_b, &out_b));
    }

    println!(
        "MetalFlight double-buffered {batches}x{n} ds_complex twiddles on {}: total_gpu={total_gpu_us} us, max_err={worst_err:.3e}",
        ctx.device_name()
    );
}
