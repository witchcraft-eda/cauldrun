//! Demonstrates AMD HIP device discovery, `HipArena` LRU pooling, `HipFlight` pinned-host
//! async overlap, and ~48-bit double-single (`DS_FLOAT2_HIP_HEADER`) compute.

use cauldrun::hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipArena, HipCompileOptions, HipContext, HipKernelArgs, ds_to_f64,
    f64_to_ds,
};

fn main() {
    let Some(ctx) = HipContext::global() else {
        println!("AMD HIP unavailable or disabled via CAULDRUN_DISABLE_HIP=1; skipping GPU demo.");
        return;
    };

    println!("HIP device: {}", ctx.info());

    let mut src = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 512);
    src.push_str(DS_FLOAT2_HIP_HEADER);
    src.push_str(
        r#"
extern "C" __global__ void ds_hypotenuse(
    const float2* a,
    const float2* b,
    float2* out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        float2 sum_sq = ds_add(ds_mul(a[gid], a[gid]), ds_mul(b[gid], b[gid]));
        out[gid] = ds_sqrt(sum_sq);
    }
}
"#,
    );

    let pipe = ctx
        .compile_module_kernels(
            "cauldrun_example_hip_ds",
            &src,
            &["ds_hypotenuse"],
            &HipCompileOptions::strict_ieee(),
        )
        .expect("compile HIP kernel")
        .pop()
        .expect("pipeline");

    let arena = HipArena::new(ctx);
    let n = 1_024usize;
    let bytes = n * std::mem::size_of::<[f32; 2]>();
    let mut h_a = arena.lease_pinned::<[f32; 2]>(n).expect("pinned a");
    let mut h_b = arena.lease_pinned::<[f32; 2]>(n).expect("pinned b");
    let mut h_out = arena.lease_pinned::<[f32; 2]>(n).expect("pinned out");

    for i in 0..n {
        let va = 1.0 + (i as f64) * 1.123_456_789_012e-2;
        let vb = 2.0 + (i as f64) * 0.987_654_321_098e-2;
        h_a.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
        h_b.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(vb);
    }

    let mut d_a = arena.lease_device::<[f32; 2]>(n).expect("dev a");
    let mut d_b = arena.lease_device::<[f32; 2]>(n).expect("dev b");
    let d_out = arena.lease_device::<[f32; 2]>(n).expect("dev out");

    let n_u32 = n as u32;
    let mut args = HipKernelArgs::with_capacity(4);
    args.push_buffer(&d_a)
        .push_buffer(&d_b)
        .push_buffer(&d_out)
        .push_pod(&n_u32);

    let flight = ctx.create_flight().expect("create flight");
    let block_x = pipe.recommended_1d_block_size(n);
    flight.record_start().expect("record_start");
    // SAFETY: Buffers remain alive and unaliased through `flight.synchronize()`.
    unsafe {
        flight
            .upload_async(&h_a, &mut d_a, bytes)
            .expect("upload a");
        flight
            .upload_async(&h_b, &mut d_b, bytes)
            .expect("upload b");
        flight
            .launch(
                &pipe,
                Dim3::grid_1d_for(n_u32, block_x),
                Dim3::new_1d(block_x),
                0,
                &args,
            )
            .expect("launch ds_hypotenuse");
        flight
            .download_async(&d_out, &mut h_out, bytes)
            .expect("download out");
    }
    flight.record_end().expect("record_end");
    flight.synchronize().expect("synchronize");

    let gpu_ms = flight.elapsed_ms().unwrap_or(0.0);
    let mut max_rel = 0.0_f64;
    let a_s = h_a.as_slice::<[f32; 2]>(n);
    let b_s = h_b.as_slice::<[f32; 2]>(n);
    let out_s = h_out.as_slice::<[f32; 2]>(n);
    for i in 0..n {
        let want = ds_to_f64(a_s[i]).hypot(ds_to_f64(b_s[i]));
        let got = ds_to_f64(out_s[i]);
        max_rel = max_rel.max((got - want).abs() / want.abs().max(1e-30));
    }

    println!(
        "DS float2 hypot(a, b) max relative error vs f64 = {max_rel:.3e} (GPU flight = {gpu_ms:.3} ms)"
    );
    assert!(max_rel < 1e-13);
}
