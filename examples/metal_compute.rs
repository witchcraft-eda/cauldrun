//! Demonstrates zero-copy 16 KiB `SharedMetalBuffer` / `SharedMetalArena` allocation and
//! ~48-bit double-single (`DS_FLOAT2_MSL_HEADER`) GPU compute on Apple Silicon.

use cauldrun::metal::{
    DS_FLOAT2_MSL_HEADER, METAL_PAGE_ALIGN, MetalBufferBinding, MetalBytesBinding, MetalContext,
    SharedMetalArena, ds_to_f64, f64_to_ds,
};

fn main() {
    let Some(ctx) = MetalContext::global() else {
        println!(
            "Apple Metal unavailable or disabled via CAULDRUN_DISABLE_METAL=1; skipping GPU demo."
        );
        return;
    };

    println!(
        "Metal device: {} (unified_memory={}, max_working_set={} MiB)",
        ctx.device_name(),
        ctx.has_unified_memory(),
        ctx.recommended_max_working_set_size() / (1024 * 1024)
    );

    let mut msl = String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + 512);
    msl.push_str("#include <metal_stdlib>\n");
    msl.push_str(DS_FLOAT2_MSL_HEADER);
    msl.push_str(
        r#"
kernel void ds_hypotenuse(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        float2 sum_sq = ds_add(ds_mul(a[gid], a[gid]), ds_mul(b[gid], b[gid]));
        out[gid] = ds_sqrt(sum_sq);
    }
}
"#,
    );

    let pipe = ctx
        .compile_library_kernels_with_options(
            "cauldrun_example_ds",
            &msl,
            &["ds_hypotenuse"],
            false,
        )
        .expect("compile MSL kernel")
        .pop()
        .expect("pipeline");

    let arena = SharedMetalArena::new(ctx);
    let n = 1_024usize;
    let mut a = arena.lease::<[f32; 2]>(n).expect("lease a");
    let mut b = arena.lease::<[f32; 2]>(n).expect("lease b");
    let out = arena.lease::<[f32; 2]>(n).expect("lease out");

    assert_eq!(a.byte_len() % METAL_PAGE_ALIGN, 0);

    for i in 0..n {
        let va = 1.0 + (i as f64) * 1.123_456_789_012e-2;
        let vb = 2.0 + (i as f64) * 0.987_654_321_098e-2;
        a.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
        b.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(vb);
    }

    let count_u32 = n as u32;
    // SAFETY: Disjoint `n`-element `float2` buffers with exclusive GPU access until return.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &a),
                MetalBufferBinding::new(1, &b),
                MetalBufferBinding::new(2, &out),
            ],
            &[MetalBytesBinding::from_pod(3, &count_u32)],
            n,
            0,
        )
    }
    .expect("dispatch ds_hypotenuse");

    let mut max_rel = 0.0_f64;
    let a_s = a.as_slice::<[f32; 2]>(n);
    let b_s = b.as_slice::<[f32; 2]>(n);
    let out_s = out.as_slice::<[f32; 2]>(n);
    for i in 0..n {
        let xa = ds_to_f64(a_s[i]);
        let xb = ds_to_f64(b_s[i]);
        let want = xa.hypot(xb);
        let got = ds_to_f64(out_s[i]);
        max_rel = max_rel.max((got - want).abs() / want.abs().max(1e-30));
    }

    println!("DS float2 hypot(a, b) max relative error vs f64 = {max_rel:.3e}");
    assert!(max_rel < 1e-13);
}
