//! Live AMD HIP GPU verification of [`cauldrun_hip::DS_FLOAT2_HIP_HEADER`] real and complex
//! double-single (`float2(hi, lo)`) arithmetic and transcendentals against IEEE-754 `f64`.
//!
//! Verifies:
//! - Real: `ds_add`, `ds_sub`, `ds_mul`, `ds_div`, `ds_sqrt`, `ds_fma`, `ds_ldexp`, `ds_exp`,
//!   `ds_log`, `ds_sin`, `ds_cos`, `ds_sincos`
//! - Complex: `dsc_add`, `dsc_sub`, `dsc_mul`, `dsc_div`, `dsc_conj`, `dsc_abs`, `dsc_fma`,
//!   `dsc_exp_i`
//!
//! All verified `< 1e-13` relative error vs `f64` on live AMD GPU hardware.

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, HipArena, HipCompileOptions, HipContext, HipKernelArgs, HipPipeline,
    c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds,
};
use std::sync::Arc;

fn compile_ds_kernels(ctx: &HipContext) -> (Arc<HipPipeline>, Arc<HipPipeline>) {
    let mut src = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 2500);
    src.push_str(DS_FLOAT2_HIP_HEADER);
    src.push_str(
        r#"
extern "C" __global__ void ds_real_eval_test(
    const float2* a,
    const float2* b,
    const float2* c,
    float2* out0,
    float2* out1,
    unsigned int n,
    unsigned int op)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float2 x = a[gid];
    float2 y = b[gid];
    float2 z = c[gid];
    float2 r0 = ds_make(0.0f, 0.0f);
    float2 r1 = ds_make(0.0f, 0.0f);
    switch (op) {
        case 0: r0 = ds_add(x, y); break;
        case 1: r0 = ds_sub(x, y); break;
        case 2: r0 = ds_mul(x, y); break;
        case 3: r0 = ds_div(x, y); break;
        case 4: r0 = ds_sqrt(x); break;
        case 5: r0 = ds_fma(x, y, z); break;
        case 6: r0 = ds_ldexp(x, (int)(gid % 17) - 8); break;
        case 7: r0 = ds_exp(x); break;
        case 8: r0 = ds_log(x); break;
        case 9: r0 = ds_sin(x); break;
        case 10: r0 = ds_cos(x); break;
        default: ds_sincos(x, &r0, &r1); break;
    }
    out0[gid] = r0;
    out1[gid] = r1;
}

extern "C" __global__ void ds_complex_eval_test(
    const float4* a,
    const float4* b,
    const float4* c,
    float4* out,
    unsigned int n,
    unsigned int op)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float4 fa = a[gid];
    float4 fb = b[gid];
    float4 fc = c[gid];
    ds_complex za = dsc_make(ds_make(fa.x, fa.y), ds_make(fa.z, fa.w));
    ds_complex zb = dsc_make(ds_make(fb.x, fb.y), ds_make(fb.z, fb.w));
    ds_complex zc = dsc_make(ds_make(fc.x, fc.y), ds_make(fc.z, fc.w));
    ds_complex r;
    switch (op) {
        case 0: r = dsc_add(za, zb); break;
        case 1: r = dsc_sub(za, zb); break;
        case 2: r = dsc_mul(za, zb); break;
        case 3: r = dsc_div(za, zb); break;
        case 4: r = dsc_conj(za); break;
        case 5: r = dsc_make(dsc_abs(za), ds_make(0.0f, 0.0f)); break;
        case 6: r = dsc_fma(za, zb, zc); break;
        default: r = dsc_exp_i(za.re); break;
    }
    float4 res;
    res.x = r.re.x;
    res.y = r.re.y;
    res.z = r.im.x;
    res.w = r.im.y;
    out[gid] = res;
}
"#,
    );

    let mut pipes = ctx
        .compile_module_kernels(
            "cauldrun_hip_ds_test",
            &src,
            &["ds_real_eval_test", "ds_complex_eval_test"],
            &HipCompileOptions::strict_ieee(),
        )
        .expect("compile DS_FLOAT2_HIP_HEADER test kernels");
    let cpipe = pipes.pop().expect("complex pipeline");
    let rpipe = pipes.pop().expect("real pipeline");
    (rpipe, cpipe)
}

#[test]
fn ds_float2_real_math_matches_rust_f64_within_1e13() {
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let (pipe, _) = compile_ds_kernels(ctx);
    let arena = HipArena::new(ctx);
    let n = 256usize;
    let mut d_a = arena.lease_device::<[f32; 2]>(n).expect("d_a");
    let mut d_b = arena.lease_device::<[f32; 2]>(n).expect("d_b");
    let mut d_c = arena.lease_device::<[f32; 2]>(n).expect("d_c");
    let d_out0 = arena.lease_device::<[f32; 2]>(n).expect("d_out0");
    let d_out1 = arena.lease_device::<[f32; 2]>(n).expect("d_out1");

    let mut h_a = vec![[0.0f32; 2]; n];
    let mut h_b = vec![[0.0f32; 2]; n];
    let mut h_c = vec![[0.0f32; 2]; n];
    let mut h_out0 = vec![[0.0f32; 2]; n];
    let mut h_out1 = vec![[0.0f32; 2]; n];

    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        h_a[i] = f64_to_ds(0.05 + 40.0 * t);
        h_b[i] = f64_to_ds(1.2345678901234e-2 + 7.5 * (1.0 - t));
        h_c[i] = f64_to_ds(-3.75 + 9.25 * t);
    }
    d_b.copy_from_host(&h_b).expect("copy b");
    d_c.copy_from_host(&h_c).expect("copy c");

    let n_u32 = n as u32;
    for (op, name) in [
        (0u32, "ds_add"),
        (1u32, "ds_sub"),
        (2u32, "ds_mul"),
        (3u32, "ds_div"),
        (4u32, "ds_sqrt"),
        (5u32, "ds_fma"),
        (6u32, "ds_ldexp"),
        (7u32, "ds_exp"),
        (8u32, "ds_log"),
        (9u32, "ds_sin"),
        (10u32, "ds_cos"),
        (11u32, "ds_sincos"),
    ] {
        if op == 7 {
            for (i, slot) in h_a.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = if i == n - 1 { 88.5 } else { -40.0 + 80.0 * t };
                *slot = f64_to_ds(va);
            }
        } else if op == 8 {
            for (i, slot) in h_a.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = match i {
                    0 => 2.0_f64.powi(127),
                    1 => f64::from(f32::MAX),
                    2 => f64::from(f32::MIN_POSITIVE),
                    3 => 1.0 + 2.0_f64.powi(-30),
                    4 => 1.0 - 2.0_f64.powi(-30),
                    _ => 10.0_f64.powf(-10.0 + 20.0 * t),
                };
                *slot = f64_to_ds(va);
            }
        } else if op >= 9 {
            for (i, slot) in h_a.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = match i {
                    0 => 0.0,
                    1 => std::f64::consts::FRAC_PI_2,
                    2 => std::f64::consts::PI,
                    3 => -3.0 * std::f64::consts::FRAC_PI_2,
                    4 => 1e-7,
                    5 => 100.0 * std::f64::consts::PI + 0.123456789,
                    _ => -50.0 + 100.0 * t,
                };
                *slot = f64_to_ds(va);
            }
        }
        d_a.copy_from_host(&h_a).expect("copy a");

        let mut args = HipKernelArgs::with_capacity(7);
        args.push_buffer(&d_a)
            .push_buffer(&d_b)
            .push_buffer(&d_c)
            .push_buffer(&d_out0)
            .push_buffer(&d_out1)
            .push_pod(&n_u32)
            .push_pod(&op);

        // SAFETY: All device buffers hold `n` `float2` elements matching `ds_real_eval_test`.
        unsafe { ctx.dispatch_1d(&pipe, &args, n_u32, 0, 0) }.expect("dispatch ds_real_eval_test");

        d_out0.copy_to_host(&mut h_out0).expect("read out0");
        if op == 11 {
            d_out1.copy_to_host(&mut h_out1).expect("read out1");
        }

        let mut max_rel_op = 0.0_f64;
        let mut max_rel_cos = 0.0_f64;
        for i in 0..n {
            let xa = ds_to_f64(h_a[i]);
            let xb = ds_to_f64(h_b[i]);
            let xc = ds_to_f64(h_c[i]);
            let got = ds_to_f64(h_out0[i]);
            let want = match op {
                0 => xa + xb,
                1 => xa - xb,
                2 => xa * xb,
                3 => xa / xb,
                4 => xa.sqrt(),
                5 => xa.mul_add(xb, xc),
                6 => xa * 2.0_f64.powi((i as i32 % 17) - 8),
                7 => xa.exp(),
                8 => xa.ln(),
                9 | 11 => xa.sin(),
                _ => xa.cos(),
            };
            // For trig near zeros (sin(pi), cos(pi/2)), measure absolute error against 1.0 scale.
            let denom = if op >= 9 {
                1.0_f64
            } else {
                want.abs().max(1e-30)
            };
            let rel = (got - want).abs() / denom;
            max_rel_op = max_rel_op.max(rel);
            assert!(
                rel < 1e-13,
                "{name}[{i}] (a={xa:.15e}): got={got:.15e} want={want:.15e} err={rel:.3e}"
            );
            if op == 11 {
                let got_c = ds_to_f64(h_out1[i]);
                let want_c = xa.cos();
                let err_c = (got_c - want_c).abs();
                max_rel_cos = max_rel_cos.max(err_c);
                assert!(
                    err_c < 1e-13,
                    "ds_sincos.cos[{i}] (a={xa:.15e}): got={got_c:.15e} want={want_c:.15e} err={err_c:.3e}"
                );
            }
        }
        if op == 11 {
            eprintln!(
                "[ds_real] {name:<10}: max_sin_err={max_rel_op:.3e}, max_cos_err={max_rel_cos:.3e}"
            );
        } else {
            eprintln!("[ds_real] {name:<10}: max_rel_err={max_rel_op:.3e}");
        }
    }
}

#[test]
fn ds_float2_complex_math_matches_rust_f64_within_1e13() {
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let (_, pipe) = compile_ds_kernels(ctx);
    let arena = HipArena::new(ctx);
    let n = 128usize;
    let mut d_a = arena.lease_device::<[f32; 4]>(n).expect("d_a");
    let mut d_b = arena.lease_device::<[f32; 4]>(n).expect("d_b");
    let mut d_c = arena.lease_device::<[f32; 4]>(n).expect("d_c");
    let d_out = arena.lease_device::<[f32; 4]>(n).expect("d_out");

    let mut h_a = vec![[0.0f32; 4]; n];
    let mut h_b = vec![[0.0f32; 4]; n];
    let mut h_c = vec![[0.0f32; 4]; n];
    let mut h_out = vec![[0.0f32; 4]; n];

    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let ar = -12.0 + 25.0 * t;
        let ai = 7.5 - 15.0 * t;
        let br = if i == 0 { 1e20 } else { 0.35 + 4.2 * t };
        let bi = if i == 0 { -2e20 } else { -2.8 + 5.1 * t };
        let cr = 1.1 - 3.3 * t;
        let ci = -0.7 + 2.9 * t;
        h_a[i] = c64_to_dsc(ar, ai);
        h_b[i] = c64_to_dsc(br, bi);
        h_c[i] = c64_to_dsc(cr, ci);
    }
    d_a.copy_from_host(&h_a).expect("copy a");
    d_b.copy_from_host(&h_b).expect("copy b");
    d_c.copy_from_host(&h_c).expect("copy c");

    let n_u32 = n as u32;
    for (op, name) in [
        (0u32, "dsc_add"),
        (1u32, "dsc_sub"),
        (2u32, "dsc_mul"),
        (3u32, "dsc_div"),
        (4u32, "dsc_conj"),
        (5u32, "dsc_abs"),
        (6u32, "dsc_fma"),
        (7u32, "dsc_exp_i"),
    ] {
        let mut args = HipKernelArgs::with_capacity(6);
        args.push_buffer(&d_a)
            .push_buffer(&d_b)
            .push_buffer(&d_c)
            .push_buffer(&d_out)
            .push_pod(&n_u32)
            .push_pod(&op);

        // SAFETY: All device buffers hold `n` `float4` (`ds_complex`) elements.
        unsafe { ctx.dispatch_1d(&pipe, &args, n_u32, 0, 0) }
            .expect("dispatch ds_complex_eval_test");
        d_out.copy_to_host(&mut h_out).expect("read out");

        let mut max_rel_op = 0.0_f64;
        for i in 0..n {
            let (ar, ai) = dsc_to_c64(h_a[i]);
            let (br, bi) = dsc_to_c64(h_b[i]);
            let (cr, ci) = dsc_to_c64(h_c[i]);
            let (gr, gi) = dsc_to_c64(h_out[i]);

            let (wr, wi) = match op {
                0 => (ar + br, ai + bi),
                1 => (ar - br, ai - bi),
                2 => (ar * br - ai * bi, ar * bi + ai * br),
                3 => {
                    if br.abs() >= bi.abs() {
                        let r = bi / br;
                        let den = br + bi * r;
                        ((ar + ai * r) / den, (ai - ar * r) / den)
                    } else {
                        let r = br / bi;
                        let den = bi + br * r;
                        ((ar * r + ai) / den, (ai * r - ar) / den)
                    }
                }
                4 => (ar, -ai),
                5 => (ar.hypot(ai), 0.0),
                6 => (ar * br - ai * bi + cr, ar * bi + ai * br + ci),
                _ => (ar.cos(), ar.sin()),
            };

            let mag = wr.hypot(wi).max(if op == 7 { 1.0 } else { 1e-30 });
            let err = (gr - wr).hypot(gi - wi) / mag;
            max_rel_op = max_rel_op.max(err);
            assert!(
                err < 1e-13,
                "{name}[{i}]: got=({gr:.15e}, {gi:.15e}) want=({wr:.15e}, {wi:.15e}) rel={err:.3e}"
            );
        }
        eprintln!("[ds_cplx] {name:<10}: max_rel_err={max_rel_op:.3e}");
    }
}

#[test]
fn ds_mul_handles_infinity_and_overflow_without_nan() {
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let (pipe, _) = compile_ds_kernels(ctx);
    let arena = HipArena::new(ctx);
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
    let mut d_a = arena.lease_device::<[f32; 2]>(n).expect("d_a");
    let mut d_b = arena.lease_device::<[f32; 2]>(n).expect("d_b");
    let d_c = arena.lease_device::<[f32; 2]>(n).expect("d_c");
    let d_out0 = arena.lease_device::<[f32; 2]>(n).expect("d_out0");
    let d_out1 = arena.lease_device::<[f32; 2]>(n).expect("d_out1");

    let ha: Vec<[f32; 2]> = cases.iter().map(|c| c.0).collect();
    let hb: Vec<[f32; 2]> = cases.iter().map(|c| c.1).collect();
    d_a.copy_from_host(&ha).expect("copy a");
    d_b.copy_from_host(&hb).expect("copy b");

    let n_u32 = n as u32;
    let op = 2u32;
    let mut args = HipKernelArgs::with_capacity(7);
    args.push_buffer(&d_a)
        .push_buffer(&d_b)
        .push_buffer(&d_c)
        .push_buffer(&d_out0)
        .push_buffer(&d_out1)
        .push_pod(&n_u32)
        .push_pod(&op);

    // SAFETY: Buffers hold `n` `float2` elements matching `ds_real_eval_test`.
    unsafe { ctx.dispatch_1d(&pipe, &args, n_u32, 0, 0) }.expect("dispatch ds_mul special cases");

    let mut out = vec![[0.0f32; 2]; n];
    d_out0.copy_to_host(&mut out).expect("read out");
    assert_eq!(out[0], [f32::INFINITY, 0.0]);
    assert_eq!(out[1], [f32::NEG_INFINITY, 0.0]);
    assert_eq!(out[2], [f32::NEG_INFINITY, 0.0]);
    assert_eq!(out[3], [f32::INFINITY, 0.0]);
    assert_eq!(out[4], [f32::INFINITY, 0.0]);
    assert_eq!(out[5], [f32::INFINITY, 0.0]);
    assert!(out[6][0].is_nan() && out[6][1] == 0.0);
    assert!(out[7][0].is_nan() && out[7][1] == 0.0);
}

#[test]
fn ds_float2_vopd_2way_ilp_helpers_match_f64_within_1e13_and_handle_inf() {
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let mut src = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 3000);
    src.push_str(DS_FLOAT2_HIP_HEADER);
    src.push_str(
        r#"
extern "C" __global__ void ds_vopd_add2_test(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    const float2* __restrict__ c,
    float2* __restrict__ out,
    unsigned int pairs)
{
    (void)c;
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    float2 r0, r1;
    ds_add2(a[i0], b[i0], a[i0 + 1u], b[i0 + 1u], &r0, &r1);
    out[i0] = r0;
    out[i0 + 1u] = r1;
}

extern "C" __global__ void ds_vopd_sub2_test(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    const float2* __restrict__ c,
    float2* __restrict__ out,
    unsigned int pairs)
{
    (void)c;
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    float2 r0, r1;
    ds_sub2(a[i0], b[i0], a[i0 + 1u], b[i0 + 1u], &r0, &r1);
    out[i0] = r0;
    out[i0 + 1u] = r1;
}

extern "C" __global__ void ds_vopd_mul2_test(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    const float2* __restrict__ c,
    float2* __restrict__ out,
    unsigned int pairs)
{
    (void)c;
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    float2 r0, r1;
    ds_mul2(a[i0], b[i0], a[i0 + 1u], b[i0 + 1u], &r0, &r1);
    out[i0] = r0;
    out[i0 + 1u] = r1;
}

extern "C" __global__ void ds_vopd_fma2_test(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    const float2* __restrict__ c,
    float2* __restrict__ out,
    unsigned int pairs)
{
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    float2 r0, r1;
    ds_fma2(a[i0], b[i0], c[i0], a[i0 + 1u], b[i0 + 1u], c[i0 + 1u], &r0, &r1);
    out[i0] = r0;
    out[i0 + 1u] = r1;
}

extern "C" __global__ void dsc_vopd_mul2_test(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ out,
    unsigned int pairs)
{
    unsigned int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= pairs) return;
    unsigned int i0 = 2u * pid;
    unsigned int i1 = i0 + 1u;
    float4 fa0 = a[i0], fb0 = b[i0];
    float4 fa1 = a[i1], fb1 = b[i1];
    ds_complex za0 = dsc_make(ds_make(fa0.x, fa0.y), ds_make(fa0.z, fa0.w));
    ds_complex zb0 = dsc_make(ds_make(fb0.x, fb0.y), ds_make(fb0.z, fb0.w));
    ds_complex za1 = dsc_make(ds_make(fa1.x, fa1.y), ds_make(fa1.z, fa1.w));
    ds_complex zb1 = dsc_make(ds_make(fb1.x, fb1.y), ds_make(fb1.z, fb1.w));
    ds_complex r0, r1;
    dsc_mul2(za0, zb0, za1, zb1, &r0, &r1);
    float4 o0; o0.x = r0.re.x; o0.y = r0.re.y; o0.z = r0.im.x; o0.w = r0.im.y;
    float4 o1; o1.x = r1.re.x; o1.y = r1.re.y; o1.z = r1.im.x; o1.w = r1.im.y;
    out[i0] = o0;
    out[i1] = o1;
}
"#,
    );

    let pipes = ctx
        .compile_module_kernels(
            "cauldrun_hip_ds_vopd_test",
            &src,
            &[
                "ds_vopd_add2_test",
                "ds_vopd_sub2_test",
                "ds_vopd_mul2_test",
                "ds_vopd_fma2_test",
                "dsc_vopd_mul2_test",
            ],
            &HipCompileOptions::strict_ieee(),
        )
        .expect("compile VOPD 2-way ILP ds_float2 test kernels");
    if ctx.info().is_rdna4() {
        assert!(
            ctx.rdna4_vopd_flags_enabled(),
            "RDNA 4 hiprtc should accept -mno-wavefrontsize64 and -mllvm -amdgpu-enable-vopd=true"
        );
    }
    let cpipe = &pipes[4];

    let pairs = 256usize;
    let n = pairs * 2;
    let mut h_a = vec![[0.0f32; 2]; n];
    let mut h_b = vec![[0.0f32; 2]; n];
    let mut h_c = vec![[0.0f32; 2]; n];
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        h_a[i] = f64_to_ds(-15.5 + 52.7 * t);
        h_b[i] = f64_to_ds(0.03125 + 9.87654321 * (1.0 - t));
        h_c[i] = f64_to_ds(-4.125 + 11.75 * t);
    }

    let d_a = ctx.upload_device(&h_a).expect("upload a");
    let d_b = ctx.upload_device(&h_b).expect("upload b");
    let d_c = ctx.upload_device(&h_c).expect("upload c");
    let d_out = ctx.alloc_device::<[f32; 2]>(n).expect("alloc out");
    let mut h_out = vec![[0.0f32; 2]; n];

    let pairs_u32 = pairs as u32;
    for (op, name) in [
        (0usize, "ds_add2"),
        (1usize, "ds_sub2"),
        (2usize, "ds_mul2"),
        (3usize, "ds_fma2"),
    ] {
        let mut args = HipKernelArgs::with_capacity(5);
        args.push_buffer(&d_a)
            .push_buffer(&d_b)
            .push_buffer(&d_c)
            .push_buffer(&d_out)
            .push_pod(&pairs_u32);

        // SAFETY: All device buffers hold `n = 2 * pairs` `float2` elements.
        unsafe { ctx.dispatch_1d(&pipes[op], &args, pairs_u32, 0, 0) }
            .expect("dispatch ds_vopd real kernel");
        d_out.copy_to_host(&mut h_out).expect("download out");

        let mut max_rel = 0.0f64;
        for i in 0..n {
            let xa = ds_to_f64(h_a[i]);
            let xb = ds_to_f64(h_b[i]);
            let xc = ds_to_f64(h_c[i]);
            let got = ds_to_f64(h_out[i]);
            let want = match op {
                0 => xa + xb,
                1 => xa - xb,
                2 => xa * xb,
                _ => xa.mul_add(xb, xc),
            };
            let rel = (got - want).abs() / want.abs().max(1e-30);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-13,
                "{name}[{i}]: got={got:.15e} want={want:.15e} rel={rel:.3e}"
            );
        }
        eprintln!("[ds_vopd] {name:<10}: max_rel_err={max_rel:.3e}");
    }

    // Verify `ds_mul2` handles Inf, overflow, and NaN cleanly without corrupting the sibling lane.
    let edge_a: Vec<[f32; 2]> = vec![
        [f32::INFINITY, 0.0],
        f64_to_ds(3.25),
        [1e25_f32, 0.0],
        [f32::INFINITY, 0.0],
    ];
    let edge_b: Vec<[f32; 2]> = vec![[2.5, 1e-8], f64_to_ds(-7.5), [1e25_f32, 0.0], [0.0, 0.0]];
    let de_a = ctx.upload_device(&edge_a).expect("upload edge a");
    let de_b = ctx.upload_device(&edge_b).expect("upload edge b");
    let de_c = ctx.alloc_device::<[f32; 2]>(4).expect("edge c");
    let de_out = ctx.alloc_device::<[f32; 2]>(4).expect("edge out");
    let mut edge_args = HipKernelArgs::with_capacity(5);
    let edge_pairs = 2u32;
    edge_args
        .push_buffer(&de_a)
        .push_buffer(&de_b)
        .push_buffer(&de_c)
        .push_buffer(&de_out)
        .push_pod(&edge_pairs);
    // SAFETY: Edge buffers hold 4 `float2` elements (`edge_pairs = 2`).
    unsafe { ctx.dispatch_1d(&pipes[2], &edge_args, edge_pairs, 32, 0) }
        .expect("dispatch edge mul2");
    let mut edge_got = vec![[0.0f32; 2]; 4];
    de_out.copy_to_host(&mut edge_got).expect("read edge out");
    assert_eq!(edge_got[0], [f32::INFINITY, 0.0]);
    assert!((ds_to_f64(edge_got[1]) - (-24.375)).abs() < 1e-13);
    assert_eq!(edge_got[2], [f32::INFINITY, 0.0]);
    assert!(edge_got[3][0].is_nan() && edge_got[3][1] == 0.0);

    // Verify `dsc_mul2` across 128 independent complex pairs (256 complex numbers).
    let cpairs = 128usize;
    let cn = cpairs * 2;
    let mut h_za = vec![[0.0f32; 4]; cn];
    let mut h_zb = vec![[0.0f32; 4]; cn];
    for i in 0..cn {
        let t = (i as f64) / ((cn - 1) as f64);
        h_za[i] = c64_to_dsc(-11.0 + 23.5 * t, 6.25 - 14.0 * t);
        h_zb[i] = c64_to_dsc(0.45 + 5.75 * t, -3.1 + 6.4 * t);
    }
    let d_za = ctx.upload_device(&h_za).expect("upload za");
    let d_zb = ctx.upload_device(&h_zb).expect("upload zb");
    let d_zout = ctx.alloc_device::<[f32; 4]>(cn).expect("alloc zout");
    let cpairs_u32 = cpairs as u32;
    let mut cargs = HipKernelArgs::with_capacity(4);
    cargs
        .push_buffer(&d_za)
        .push_buffer(&d_zb)
        .push_buffer(&d_zout)
        .push_pod(&cpairs_u32);
    // SAFETY: Buffers hold `cn = 2 * cpairs` `float4` (`ds_complex`) elements.
    unsafe { ctx.dispatch_1d(cpipe, &cargs, cpairs_u32, 0, 0) }.expect("dispatch dsc_vopd_mul2");
    let mut h_zout = vec![[0.0f32; 4]; cn];
    d_zout.copy_to_host(&mut h_zout).expect("read zout");

    let mut max_rel_c = 0.0f64;
    for i in 0..cn {
        let (ar, ai) = dsc_to_c64(h_za[i]);
        let (br, bi) = dsc_to_c64(h_zb[i]);
        let (gr, gi) = dsc_to_c64(h_zout[i]);
        let (wr, wi) = (ar * br - ai * bi, ar * bi + ai * br);
        let rel = (gr - wr).hypot(gi - wi) / wr.hypot(wi).max(1e-30);
        max_rel_c = max_rel_c.max(rel);
        assert!(
            rel < 1e-13,
            "dsc_mul2[{i}]: got=({gr:.15e}, {gi:.15e}) want=({wr:.15e}, {wi:.15e}) rel={rel:.3e}"
        );
    }
    eprintln!("[ds_vopd] dsc_mul2  : max_rel_err={max_rel_c:.3e}");
}
