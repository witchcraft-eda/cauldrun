//! Live Apple Silicon Metal GPU verification of [`cauldrun_metal::DS_FLOAT2_MSL_HEADER`]
//! arithmetic and transcendentals (`ds_add`, `ds_sub`, `ds_mul`, `ds_div`, `ds_sqrt`,
//! `ds_exp`, `ds_log`) against IEEE-754 `f64`.

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalPipeline,
    SharedMetalArena, ds_to_f64, f64_to_ds,
};
use std::sync::Arc;

fn compile_ds_eval_kernel(ctx: &MetalContext) -> Arc<MetalPipeline> {
    let mut src = String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + 1024);
    src.push_str("#include <metal_stdlib>\n");
    src.push_str(DS_FLOAT2_MSL_HEADER);
    src.push_str(
        r#"
kernel void ds_float2_eval_test(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    float2 x = a[gid];
    float2 y = b[gid];
    float2 r;
    switch (op) {
        case 0: r = ds_add(x, y); break;
        case 1: r = ds_sub(x, y); break;
        case 2: r = ds_mul(x, y); break;
        case 3: r = ds_div(x, y); break;
        case 4: r = ds_sqrt(x); break;
        case 5: r = ds_exp(x); break;
        default: r = ds_log(x); break;
    }
    out[gid] = r;
}
"#,
    );

    ctx.compile_library_kernels_with_options(
        "cauldrun_ds_test",
        &src,
        &["ds_float2_eval_test"],
        false,
    )
    .expect("compile DS_FLOAT2_MSL_HEADER test kernel")
    .pop()
    .expect("compiled pipeline")
}

#[test]
fn ds_float2_math_matches_rust_f64_within_1e13() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let pipe = compile_ds_eval_kernel(ctx);
    let arena = SharedMetalArena::new(ctx);
    let n = 256usize;
    let mut a_buf = arena.lease::<[f32; 2]>(n).expect("a_buf");
    let mut b_buf = arena.lease::<[f32; 2]>(n).expect("b_buf");
    let out_buf = arena.lease::<[f32; 2]>(n).expect("out_buf");

    let mut a_f64 = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let va = 0.05 + 40.0 * t;
        let vb = 1.2345678901234e-2 + 7.5 * (1.0 - t);
        a_f64.push(va);
        a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
        b_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(vb);
    }

    let count_u32 = n as u32;
    for (op, name) in [
        (0u32, "ds_add"),
        (1u32, "ds_sub"),
        (2u32, "ds_mul"),
        (3u32, "ds_div"),
        (4u32, "ds_sqrt"),
        (5u32, "ds_exp"),
        (6u32, "ds_log"),
    ] {
        if op == 5 {
            for (i, input) in a_f64.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = if i == n - 1 { 88.5 } else { -40.0 + 80.0 * t };
                *input = va;
                a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
            }
        } else if op == 6 {
            for (i, input) in a_f64.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = match i {
                    0 => 2.0_f64.powi(127),
                    1 => f64::from(f32::MAX),
                    2 => f64::from(f32::MIN_POSITIVE),
                    3 => 1.0 + 2.0_f64.powi(-30),
                    4 => 1.0 - 2.0_f64.powi(-30),
                    _ => 10.0_f64.powf(-10.0 + 20.0 * t),
                };
                *input = va;
                a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
            }
        }

        // SAFETY: The two inputs and private output each hold `n` `float2` elements.
        unsafe {
            ctx.dispatch_1d(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &out_buf),
                ],
                &[
                    MetalBytesBinding::from_pod(3, &count_u32),
                    MetalBytesBinding::from_pod(4, &op),
                ],
                n,
                0,
            )
        }
        .expect("dispatch ds_float2_eval_test");

        let out_s = out_buf.as_slice::<[f32; 2]>(n);
        let a_s = a_buf.as_slice::<[f32; 2]>(n);
        let b_s = b_buf.as_slice::<[f32; 2]>(n);

        for i in 0..n {
            let got = ds_to_f64(out_s[i]);
            let xa = ds_to_f64(a_s[i]);
            let xb = ds_to_f64(b_s[i]);
            let want = match op {
                0 => xa + xb,
                1 => xa - xb,
                2 => xa * xb,
                3 => xa / xb,
                4 => xa.sqrt(),
                5 => xa.exp(),
                _ => xa.ln(),
            };
            let rel = (got - want).abs() / want.abs().max(1e-30);
            assert!(
                rel < 1e-13,
                "{name}[{i}] (a={xa:.15e}): got={got:.15e} want={want:.15e} rel={rel:.3e}"
            );
        }
    }
}

#[test]
fn ds_mul_handles_infinity_and_overflow_without_nan() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let pipe = compile_ds_eval_kernel(ctx);
    let arena = SharedMetalArena::new(ctx);
    let cases: [([f32; 2], [f32; 2]); 8] = [
        ([f32::INFINITY, 0.0], [2.5, 1e-8]),
        ([f32::NEG_INFINITY, 0.0], [2.5, 0.0]),
        ([f32::INFINITY, 0.0], [-2.5, -1e-8]),
        ([2.5, 1e-8], [f32::INFINITY, 0.0]),
        ([f32::INFINITY, 0.0], [f32::INFINITY, 0.0]),
        ([1e25_f32, 0.0], [1e25_f32, 0.0]),
        ([f32::INFINITY, 0.0], [0.0, 0.0]),
        ([f32::NAN, 0.0], [2.5, 0.0]),
    ];

    let n = cases.len();
    let mut a_buf = arena.lease::<[f32; 2]>(n).expect("a_buf");
    let mut b_buf = arena.lease::<[f32; 2]>(n).expect("b_buf");
    let out_buf = arena.lease::<[f32; 2]>(n).expect("out_buf");
    for (i, &(a, b)) in cases.iter().enumerate() {
        a_buf.as_mut_slice::<[f32; 2]>(n)[i] = a;
        b_buf.as_mut_slice::<[f32; 2]>(n)[i] = b;
    }

    let count_u32 = n as u32;
    let op = 2u32;

    // SAFETY: Buffers hold `n` `float2` elements and `out_buf` is privately leased.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &a_buf),
                MetalBufferBinding::new(1, &b_buf),
                MetalBufferBinding::new(2, &out_buf),
            ],
            &[
                MetalBytesBinding::from_pod(3, &count_u32),
                MetalBytesBinding::from_pod(4, &op),
            ],
            n,
            0,
        )
    }
    .expect("dispatch ds_mul special cases");

    let out = out_buf.as_slice::<[f32; 2]>(n);
    assert_eq!(out[0], [f32::INFINITY, 0.0]);
    assert_eq!(ds_to_f64(out[0]), f64::INFINITY);
    assert_eq!(out[1], [f32::NEG_INFINITY, 0.0]);
    assert_eq!(ds_to_f64(out[1]), f64::NEG_INFINITY);
    assert_eq!(out[2], [f32::NEG_INFINITY, 0.0]);
    assert_eq!(out[3], [f32::INFINITY, 0.0]);
    assert_eq!(out[4], [f32::INFINITY, 0.0]);
    assert_eq!(out[5], [f32::INFINITY, 0.0]);
    assert!(out[6][0].is_nan() && out[6][1] == 0.0);
    assert!(out[7][0].is_nan() && out[7][1] == 0.0);
}
