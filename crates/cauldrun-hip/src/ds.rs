//! Extended-precision ~48-bit double-single (`float2(hi, lo)`) HIP device helper header and
//! host `f64` <-> `[f32; 2]` conversion utilities.
//!
//! Designed for AMD RDNA GPUs (such as Radeon RX 9070 XT / `gfx1201`) where native hardware
//! `FP64` throughput is heavily throttled (~1/16 to 1/64 of `FP32`). Mirrors
//! `cauldrun-metal`'s `DS_FLOAT2_MSL_HEADER` with `-ffp-contract=off` and exact IEEE-754
//! round-to-nearest-even HIP intrinsics (`__fadd_rn`, `__fmul_rn`, `__fmaf_rn`), plus full
//! real trigonometry (`ds_sin`, `ds_cos`, `ds_sincos`) and complex double-single arithmetic
//! (`dsc_add`, `dsc_sub`, `dsc_mul`, `dsc_div`, `dsc_conj`, `dsc_abs`, `dsc_fma`, `dsc_exp_i`).
#![forbid(unsafe_code)]

/// Reusable HIP C++ device header implementing ~`48`-bit double-single (`float2(hi, lo)`)
/// real and complex arithmetic for `hiprtc` kernels.
///
/// Compile with [`crate::HipCompileOptions::strict_ieee()`] (`fast_math = false`, which passes
/// `-ffp-contract=off`) so Knuth `TwoSum` and Dekker `TwoProd` error-free transformations are
/// never collapsed by FMA contraction.
///
/// Exported device types and functions:
/// - Real: `ds_from_f32`, `ds_quick_two_sum`, `ds_two_sum`, `ds_two_prod`, `ds_add`, `ds_sub`,
///   `ds_mul`, `ds_div`, `ds_sqrt`, `ds_fma`, `ds_ldexp`, `ds_exp`, `ds_log`, `ds_sin`, `ds_cos`,
///   `ds_sincos`
/// - RDNA 4 `VOPD` 2-way ILP real/complex pairs: `ds_add2`, `ds_sub2`, `ds_mul2`, `ds_fma2`,
///   `dsc_mul2`
/// - Complex (`struct ds_complex { float2 re; float2 im; }`): `dsc_make`, `dsc_from_f32`,
///   `dsc_add`, `dsc_sub`, `dsc_mul`, `dsc_div`, `dsc_conj`, `dsc_abs`, `dsc_fma`, `dsc_exp_i`
pub const DS_FLOAT2_HIP_HEADER: &str = r#"
// ---- Double-Single (float2(hi, lo), ~48-bit mantissa) extended-precision HIP helpers ----
// Uses exact IEEE-754 float32 rounding (`#pragma clang fp contract(off)` plus explicit
// `__fadd_rn`, `__fmul_rn`, and `__fmaf_rn` intrinsics to guarantee Knuth/Dekker EFTs
// remain exact even under aggressive optimization).
#pragma clang fp contract(off)

__device__ __forceinline__ float2 ds_make(float hi, float lo) {
    float2 v;
    v.x = hi;
    v.y = lo;
    return v;
}

__device__ __forceinline__ float2 ds_from_f32(float a) {
    return ds_make(a, 0.0f);
}

__device__ __forceinline__ float2 ds_neg(float2 a) {
    return ds_make(-a.x, -a.y);
}

__device__ __forceinline__ float2 ds_quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fadd_rn(b, -__fadd_rn(s, -a));
    return ds_make(s, e);
}

__device__ __forceinline__ float2 ds_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float bb = __fadd_rn(s, -a);
    float e = __fadd_rn(__fadd_rn(a, -__fadd_rn(s, -bb)), __fadd_rn(b, -bb));
    return ds_make(s, e);
}

__device__ __forceinline__ float2 ds_two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    if (!isfinite(p)) {
        return ds_make(p, 0.0f);
    }
    float e = __fmaf_rn(a, b, -p);
    return ds_make(p, e);
}

__device__ __forceinline__ float2 ds_add(float2 a, float2 b) {
    float2 s = ds_two_sum(a.x, b.x);
    if (!isfinite(s.x)) {
        return ds_make(s.x, 0.0f);
    }
    float2 t = ds_two_sum(a.y, b.y);
    float c = __fadd_rn(s.y, t.x);
    float2 v = ds_quick_two_sum(s.x, c);
    float w = __fadd_rn(t.y, v.y);
    float2 r = ds_quick_two_sum(v.x, w);
    if (!isfinite(r.x)) {
        return ds_make(r.x, 0.0f);
    }
    return r;
}

__device__ __forceinline__ float2 ds_sub(float2 a, float2 b) {
    return ds_add(a, ds_neg(b));
}

__device__ __forceinline__ float2 ds_mul(float2 a, float2 b) {
    float2 p = ds_two_prod(a.x, b.x);
    if (!isfinite(p.x)) {
        return ds_make(p.x, 0.0f);
    }
    float c = __fmaf_rn(a.x, b.y, __fmaf_rn(a.y, b.x, p.y));
    float2 r = ds_quick_two_sum(p.x, c);
    if (!isfinite(r.x)) {
        return ds_make(r.x, 0.0f);
    }
    return r;
}

__device__ __forceinline__ float2 ds_fma(float2 a, float2 b, float2 c) {
    return ds_add(ds_mul(a, b), c);
}

__device__ __forceinline__ float2 ds_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    if (!isfinite(q1) || b.x == 0.0f) {
        return ds_make(q1, 0.0f);
    }
    float2 r = ds_sub(a, ds_mul(ds_from_f32(q1), b));
    float q2 = r.x / b.x;
    float2 r2 = ds_sub(r, ds_mul(ds_from_f32(q2), b));
    float q3 = r2.x / b.x;
    return ds_add(ds_quick_two_sum(q1, q2), ds_from_f32(q3));
}

__device__ __forceinline__ float2 ds_sqrt(float2 a) {
    if (a.x <= 0.0f || !isfinite(a.x)) {
        return ds_from_f32(sqrtf(a.x));
    }
    float x0 = sqrtf(a.x);
    float2 y = ds_from_f32(x0);
    // One Heron step doubles precision from 24-bit to ~48-bit.
    y = ds_mul(ds_make(0.5f, 0.0f), ds_add(y, ds_div(a, y)));
    return y;
}

__device__ __forceinline__ float2 ds_ldexp(float2 a, int k) {
    return ds_make(ldexpf(a.x, k), ldexpf(a.y, k));
}

// High-precision ~48-bit exp(x) over [-104, +89] via range reduction x = k*ln(2) + r, |r| <= ln(2)/2
__device__ __forceinline__ float2 ds_exp(float2 x) {
    if (isnan(x.x)) {
        return ds_from_f32(x.x);
    }
    if (x.x > 89.0f) {
        return ds_make(__builtin_huge_valf(), 0.0f);
    }
    if (x.x < -104.0f) {
        return ds_make(0.0f, 0.0f);
    }
    // Exact 48-bit split of ln(2) = 0.69314718055994530941723...
    const float2 DS_LN2 = ds_make(6.931471824645996e-01f, -1.904654212131731e-09f);
    float kf = rintf(__fmul_rn(x.x, 1.4426950408889634f));
    int k = (int)kf;
    float2 r = ds_sub(x, ds_mul(ds_from_f32(kf), DS_LN2));

    // Degree-11 Horner polynomial in ds_mul/ds_add with exact 48-bit (hi, lo) factorial terms
    float2 q = ds_make(2.505210794382973e-08f, 4.417623045232668e-16f);
    q = ds_add(ds_mul(q, r), ds_make(2.755731997704921e-07f, -7.575112209172268e-15f));
    q = ds_add(ds_mul(q, r), ds_make(2.755731884018082e-06f, 3.793571224234307e-14f));
    q = ds_add(ds_mul(q, r), ds_make(2.480158764228690e-05f, -3.406996094162508e-13f));
    q = ds_add(ds_mul(q, r), ds_make(1.984127011382952e-04f, -2.725596875330006e-12f));
    q = ds_add(ds_mul(q, r), ds_make(1.388888922519982e-03f, -3.363109444256108e-11f));
    q = ds_add(ds_mul(q, r), ds_make(8.333333767950535e-03f, -4.346172033443393e-10f));
    q = ds_add(ds_mul(q, r), ds_make(4.166666790843010e-02f, -1.241763470237433e-09f));
    q = ds_add(ds_mul(q, r), ds_make(1.666666716337204e-01f, -4.967053879349732e-09f));
    q = ds_add(ds_mul(q, r), ds_make(0.5f, 0.0f));
    float2 r2 = ds_mul(r, r);
    float2 poly = ds_add(ds_make(1.0f, 0.0f), ds_add(r, ds_mul(r2, q)));
    float2 result = ds_ldexp(poly, k);
    return isinf(result.x) ? ds_from_f32(result.x) : result;
}

// High-precision ~48-bit ln(x) for x > 0 via 1 double-single Halley/Newton polish on logf
__device__ __forceinline__ float2 ds_log(float2 x) {
    if (x.x <= 0.0f || !isfinite(x.x)) {
        return ds_from_f32(logf(x.x));
    }
    int k = 0;
    float m_hi = frexpf(x.x, &k);
    float2 m = ds_make(m_hi, ldexpf(x.y, -k));
    if (m_hi < 0.75f) {
        m = ds_ldexp(m, 1);
        k -= 1;
    }
    float2 y = ds_from_f32(logf(m.x));
    float2 ey = ds_exp(y);
    float2 ratio = ds_div(ds_sub(m, ey), ds_add(m, ey));
    float2 log_m = ds_add(y, ds_ldexp(ratio, 1));
    const float2 DS_LN2 = ds_make(6.931471824645996e-01f, -1.904654212131731e-09f);
    return ds_add(log_m, ds_mul(ds_from_f32((float)k), DS_LN2));
}

// High-precision ~48-bit simultaneous sin(x) and cos(x) via 3-part pi/2 Cody-Waite reduction
// and degree-15 / degree-16 Taylor polynomials over |r| <= pi/4.
__device__ __forceinline__ void ds_sincos(float2 x, float2* out_sin, float2* out_cos) {
    if (!isfinite(x.x)) {
        float nan_v = __fadd_rn(x.x, -x.x);
        *out_sin = ds_from_f32(nan_v);
        *out_cos = ds_from_f32(nan_v);
        return;
    }
    // 3-part exact split of pi/2 = 1.57079632679489661923132169163975144... (~72 bits)
    const float PI_2_0 = 1.5707963705062866e+00f;
    const float PI_2_1 = -4.3711388286737929e-08f;
    const float PI_2_2 = -1.7151245063321970e-15f;

    // 2/pi = 0.636619772367581343075535...
    float kf = rintf(__fmul_rn(x.x, 0.636619772367581343f));
    long long k_int = (long long)kf;

    float2 p0 = ds_two_prod(kf, PI_2_0);
    float2 p1 = ds_two_prod(kf, PI_2_1);
    float2 p2 = ds_from_f32(__fmul_rn(kf, PI_2_2));

    float2 r = ds_sub(x, p0);
    r = ds_sub(r, p1);
    r = ds_sub(r, p2);

    float2 r2 = ds_mul(r, r);

    // sin(r) = r * (1 - r^2/3! + r^4/5! - r^6/7! + r^8/9! - r^10/11! + r^12/13! - r^14/15!)
    float2 ps = ds_make(-7.647163731819816e-13f, -1.797535931521936e-20f); // -1/15!
    ps = ds_add(ds_mul(ps, r2), ds_make(1.605904383682161e-10f, 3.774825456196066e-18f));  // +1/13!
    ps = ds_add(ds_mul(ps, r2), ds_make(-2.505210794382973e-08f, -4.417623045232668e-16f)); // -1/11!
    ps = ds_add(ds_mul(ps, r2), ds_make(2.755731884018082e-06f, 3.793571224234307e-14f));   // +1/9!
    ps = ds_add(ds_mul(ps, r2), ds_make(-1.984127011382952e-04f, 2.725596875330006e-12f));  // -1/7!
    ps = ds_add(ds_mul(ps, r2), ds_make(8.333333767950535e-03f, -4.346172033443393e-10f));  // +1/5!
    ps = ds_add(ds_mul(ps, r2), ds_make(-1.666666716337204e-01f, 4.967053879349732e-09f));  // -1/3!
    float2 s = ds_add(r, ds_mul(r, ds_mul(r2, ps)));

    // cos(r) = 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - r^10/10! + r^12/12! - r^14/14! + r^16/16!
    float2 pc = ds_make(4.779477332387385e-14f, 1.123459957201210e-21f);  // +1/16!
    pc = ds_add(ds_mul(pc, r2), ds_make(-1.147074559772972e-11f, -2.696303897282904e-19f)); // -1/14!
    pc = ds_add(ds_mul(pc, r2), ds_make(2.087675698786810e-09f, 4.907273093054886e-17f));   // +1/12!
    pc = ds_add(ds_mul(pc, r2), ds_make(-2.755731997704921e-07f, 7.575112209172268e-15f));  // -1/10!
    pc = ds_add(ds_mul(pc, r2), ds_make(2.480158764228690e-05f, -3.406996094162508e-13f));  // +1/8!
    pc = ds_add(ds_mul(pc, r2), ds_make(-1.388888922519982e-03f, 3.363109444256108e-11f));  // -1/6!
    pc = ds_add(ds_mul(pc, r2), ds_make(4.166666790843010e-02f, -1.241763470237433e-09f));  // +1/4!
    pc = ds_add(ds_mul(pc, r2), ds_make(-0.5f, 0.0f));                                      // -1/2!
    float2 c = ds_add(ds_make(1.0f, 0.0f), ds_mul(r2, pc));

    int q = (int)(k_int & 3LL);
    if (q == 0) {
        *out_sin = s;
        *out_cos = c;
    } else if (q == 1) {
        *out_sin = c;
        *out_cos = ds_neg(s);
    } else if (q == 2) {
        *out_sin = ds_neg(s);
        *out_cos = ds_neg(c);
    } else {
        *out_sin = ds_neg(c);
        *out_cos = s;
    }
}

__device__ __forceinline__ float2 ds_sin(float2 x) {
    float2 s, c;
    ds_sincos(x, &s, &c);
    return s;
}

__device__ __forceinline__ float2 ds_cos(float2 x) {
    float2 s, c;
    ds_sincos(x, &s, &c);
    return c;
}

// ---- Complex Double-Single (ds_complex = { float2 re; float2 im; }) ----

struct ds_complex {
    float2 re;
    float2 im;
};

__device__ __forceinline__ ds_complex dsc_make(float2 re, float2 im) {
    ds_complex z;
    z.re = re;
    z.im = im;
    return z;
}

__device__ __forceinline__ ds_complex dsc_from_f32(float re, float im) {
    return dsc_make(ds_from_f32(re), ds_from_f32(im));
}

__device__ __forceinline__ ds_complex dsc_add(ds_complex a, ds_complex b) {
    return dsc_make(ds_add(a.re, b.re), ds_add(a.im, b.im));
}

__device__ __forceinline__ ds_complex dsc_sub(ds_complex a, ds_complex b) {
    return dsc_make(ds_sub(a.re, b.re), ds_sub(a.im, b.im));
}

__device__ __forceinline__ ds_complex dsc_conj(ds_complex a) {
    return dsc_make(a.re, ds_neg(a.im));
}

__device__ __forceinline__ ds_complex dsc_mul(ds_complex a, ds_complex b) {
    float2 re = ds_sub(ds_mul(a.re, b.re), ds_mul(a.im, b.im));
    float2 im = ds_add(ds_mul(a.re, b.im), ds_mul(a.im, b.re));
    return dsc_make(re, im);
}

__device__ __forceinline__ ds_complex dsc_fma(ds_complex a, ds_complex b, ds_complex c) {
    return dsc_add(dsc_mul(a, b), c);
}

// Overflow-safe Smith's formula for complex double-single division.
__device__ __forceinline__ ds_complex dsc_div(ds_complex a, ds_complex b) {
    if (fabsf(b.re.x) >= fabsf(b.im.x)) {
        if (b.re.x == 0.0f && b.im.x == 0.0f) {
            return dsc_make(ds_div(a.re, b.re), ds_div(a.im, b.re));
        }
        float2 r = ds_div(b.im, b.re);
        float2 den = ds_add(b.re, ds_mul(b.im, r));
        float2 re = ds_div(ds_add(a.re, ds_mul(a.im, r)), den);
        float2 im = ds_div(ds_sub(a.im, ds_mul(a.re, r)), den);
        return dsc_make(re, im);
    } else {
        float2 r = ds_div(b.re, b.im);
        float2 den = ds_add(b.im, ds_mul(b.re, r));
        float2 re = ds_div(ds_add(ds_mul(a.re, r), a.im), den);
        float2 im = ds_div(ds_sub(ds_mul(a.im, r), a.re), den);
        return dsc_make(re, im);
    }
}

// Overflow-safe hypot-style complex magnitude |z| in double-single precision.
__device__ __forceinline__ float2 dsc_abs(ds_complex z) {
    float ax = fabsf(z.re.x);
    float ay = fabsf(z.im.x);
    if (!isfinite(ax) || !isfinite(ay)) {
        if (isinf(ax) || isinf(ay)) {
            return ds_make(__builtin_huge_valf(), 0.0f);
        }
        return ds_from_f32(ax + ay);
    }
    float m = fmaxf(ax, ay);
    if (m == 0.0f) {
        return ds_make(0.0f, 0.0f);
    }
    int exp_m = 0;
    (void)frexpf(m, &exp_m);
    float2 sr = ds_ldexp(z.re, -exp_m);
    float2 si = ds_ldexp(z.im, -exp_m);
    float2 norm = ds_sqrt(ds_add(ds_mul(sr, sr), ds_mul(si, si)));
    return ds_ldexp(norm, exp_m);
}

// Unit complex phasor exp(i * theta) = cos(theta) + i * sin(theta) in ~48-bit precision.
__device__ __forceinline__ ds_complex dsc_exp_i(float2 theta) {
    float2 s, c;
    ds_sincos(theta, &s, &c);
    return dsc_make(c, s);
}

// ---- RDNA 4 (gfx12xx) VOPD Dual-Issue 2-Way ILP Double-Single Primitives ----
// Interleaves two independent ~48-bit double-single operations per wave32 lane with straight-line
// branchless EFTs using strict IEEE-754 `__fadd_rn` / `__fmul_rn` / `__fmaf_rn` intrinsics so
// LLVM's AMDGPU VOPD pass pairs independent FP32 instructions into hardware `v_dual_*_f32`.

__device__ __forceinline__ float2 ds_sanitize_finite_bl(float lead, float2 val) {
    unsigned int lb = __float_as_uint(lead);
    unsigned int vb = __float_as_uint(val.x);
    unsigned int lead_fin = ((lb & 0x7f800000u) != 0x7f800000u) ? 0xffffffffu : 0u;
    unsigned int val_fin = ((vb & 0x7f800000u) != 0x7f800000u) ? 0xffffffffu : 0u;
    unsigned int hi_b = (vb & lead_fin) | (lb & ~lead_fin);
    unsigned int lo_b = __float_as_uint(val.y) & (lead_fin & val_fin);
    return ds_make(__uint_as_float(hi_b), __uint_as_float(lo_b));
}

__device__ __forceinline__ void ds_add2_raw(
    float2 a0,
    float2 b0,
    float2 a1,
    float2 b1,
    float2* out0,
    float2* out1,
    float* lead0,
    float* lead1)
{
    // Interleaved Knuth TwoSum(a.x, b.x) for lanes 0 and 1.
    float s0x = __fadd_rn(a0.x, b0.x);
    float s1x = __fadd_rn(a1.x, b1.x);
    float bb0 = __fadd_rn(s0x, -a0.x);
    float bb1 = __fadd_rn(s1x, -a1.x);
    float d0a = __fadd_rn(s0x, -bb0);
    float d1a = __fadd_rn(s1x, -bb1);
    float e0a = __fadd_rn(a0.x, -d0a);
    float e1a = __fadd_rn(a1.x, -d1a);
    float e0b = __fadd_rn(b0.x, -bb0);
    float e1b = __fadd_rn(b1.x, -bb1);
    float s0y = __fadd_rn(e0a, e0b);
    float s1y = __fadd_rn(e1a, e1b);

    // Interleaved Knuth TwoSum(a.y, b.y) for lanes 0 and 1.
    float t0x = __fadd_rn(a0.y, b0.y);
    float t1x = __fadd_rn(a1.y, b1.y);
    float tb0 = __fadd_rn(t0x, -a0.y);
    float tb1 = __fadd_rn(t1x, -a1.y);
    float td0 = __fadd_rn(t0x, -tb0);
    float td1 = __fadd_rn(t1x, -tb1);
    float te0a = __fadd_rn(a0.y, -td0);
    float te1a = __fadd_rn(a1.y, -td1);
    float te0b = __fadd_rn(b0.y, -tb0);
    float te1b = __fadd_rn(b1.y, -tb1);
    float t0y = __fadd_rn(te0a, te0b);
    float t1y = __fadd_rn(te1a, te1b);

    // Interleaved renormalization (QuickTwoSum x2).
    float c0 = __fadd_rn(s0y, t0x);
    float c1 = __fadd_rn(s1y, t1x);
    float v0x = __fadd_rn(s0x, c0);
    float v1x = __fadd_rn(s1x, c1);
    float v0q = __fadd_rn(v0x, -s0x);
    float v1q = __fadd_rn(v1x, -s1x);
    float v0y = __fadd_rn(c0, -v0q);
    float v1y = __fadd_rn(c1, -v1q);

    float w0 = __fadd_rn(t0y, v0y);
    float w1 = __fadd_rn(t1y, v1y);
    float r0x = __fadd_rn(v0x, w0);
    float r1x = __fadd_rn(v1x, w1);
    float r0q = __fadd_rn(r0x, -v0x);
    float r1q = __fadd_rn(r1x, -v1x);
    float r0y = __fadd_rn(w0, -r0q);
    float r1y = __fadd_rn(w1, -r1q);

    *lead0 = s0x;
    *lead1 = s1x;
    *out0 = ds_make(r0x, r0y);
    *out1 = ds_make(r1x, r1y);
}

__device__ __forceinline__ void ds_mul2_raw(
    float2 a0,
    float2 b0,
    float2 a1,
    float2 b1,
    float2* out0,
    float2* out1,
    float* lead0,
    float* lead1)
{
    // Interleaved Dekker TwoProd(a.x, b.x) + cross-term FMAs + QuickTwoSum.
    float p0x = __fmul_rn(a0.x, b0.x);
    float p1x = __fmul_rn(a1.x, b1.x);
    float p0y = __fmaf_rn(a0.x, b0.x, -p0x);
    float p1y = __fmaf_rn(a1.x, b1.x, -p1x);
    float c0 = __fmaf_rn(a0.y, b0.x, p0y);
    float c1 = __fmaf_rn(a1.y, b1.x, p1y);
    c0 = __fmaf_rn(a0.x, b0.y, c0);
    c1 = __fmaf_rn(a1.x, b1.y, c1);
    float r0x = __fadd_rn(p0x, c0);
    float r1x = __fadd_rn(p1x, c1);
    float q0 = __fadd_rn(r0x, -p0x);
    float q1 = __fadd_rn(r1x, -p1x);
    float r0y = __fadd_rn(c0, -q0);
    float r1y = __fadd_rn(c1, -q1);

    *lead0 = p0x;
    *lead1 = p1x;
    *out0 = ds_make(r0x, r0y);
    *out1 = ds_make(r1x, r1y);
}

__device__ __forceinline__ void ds_add2(
    float2 a0,
    float2 b0,
    float2 a1,
    float2 b1,
    float2* out0,
    float2* out1)
{
    float2 r0, r1;
    float l0, l1;
    ds_add2_raw(a0, b0, a1, b1, &r0, &r1, &l0, &l1);
    *out0 = ds_sanitize_finite_bl(l0, r0);
    *out1 = ds_sanitize_finite_bl(l1, r1);
}

__device__ __forceinline__ void ds_sub2(
    float2 a0,
    float2 b0,
    float2 a1,
    float2 b1,
    float2* out0,
    float2* out1)
{
    ds_add2(a0, ds_neg(b0), a1, ds_neg(b1), out0, out1);
}

__device__ __forceinline__ void ds_mul2(
    float2 a0,
    float2 b0,
    float2 a1,
    float2 b1,
    float2* out0,
    float2* out1)
{
    float2 r0, r1;
    float l0, l1;
    ds_mul2_raw(a0, b0, a1, b1, &r0, &r1, &l0, &l1);
    *out0 = ds_sanitize_finite_bl(l0, r0);
    *out1 = ds_sanitize_finite_bl(l1, r1);
}

__device__ __forceinline__ void ds_fma2(
    float2 a0,
    float2 b0,
    float2 c0,
    float2 a1,
    float2 b1,
    float2 c1,
    float2* out0,
    float2* out1)
{
    float2 p0, p1, r0, r1;
    float lp0, lp1, ls0, ls1;
    ds_mul2_raw(a0, b0, a1, b1, &p0, &p1, &lp0, &lp1);
    ds_add2_raw(p0, c0, p1, c1, &r0, &r1, &ls0, &ls1);
    float f0 = __fadd_rn(lp0, c0.x);
    float f1 = __fadd_rn(lp1, c1.x);
    *out0 = ds_sanitize_finite_bl(f0, r0);
    *out1 = ds_sanitize_finite_bl(f1, r1);
}

__device__ __forceinline__ void dsc_mul2(
    ds_complex a0,
    ds_complex b0,
    ds_complex a1,
    ds_complex b1,
    ds_complex* out0,
    ds_complex* out1)
{
    float2 rr0, rr1, ii0, ii1, ri0, ri1, ir0, ir1;
    float lrr0, lrr1, lii0, lii1, lri0, lri1, lir0, lir1;
    ds_mul2_raw(a0.re, b0.re, a1.re, b1.re, &rr0, &rr1, &lrr0, &lrr1);
    ds_mul2_raw(a0.im, b0.im, a1.im, b1.im, &ii0, &ii1, &lii0, &lii1);
    ds_mul2_raw(a0.re, b0.im, a1.re, b1.im, &ri0, &ri1, &lri0, &lri1);
    ds_mul2_raw(a0.im, b0.re, a1.im, b1.re, &ir0, &ir1, &lir0, &lir1);
    float2 re0, re1, im0, im1;
    float lre0, lre1, lim0, lim1;
    ds_add2_raw(rr0, ds_neg(ii0), rr1, ds_neg(ii1), &re0, &re1, &lre0, &lre1);
    ds_add2_raw(ri0, ir0, ri1, ir1, &im0, &im1, &lim0, &lim1);
    float fre0 = __fadd_rn(lrr0, -lii0);
    float fre1 = __fadd_rn(lrr1, -lii1);
    float fim0 = __fadd_rn(lri0, lir0);
    float fim1 = __fadd_rn(lri1, lir1);
    *out0 = dsc_make(ds_sanitize_finite_bl(fre0, re0), ds_sanitize_finite_bl(fim0, im0));
    *out1 = dsc_make(ds_sanitize_finite_bl(fre1, re1), ds_sanitize_finite_bl(fim1, im1));
}
"#;

pub use cauldrun_core::ds::{
    c64_to_dsc, checked_c64_to_dsc, checked_f64_to_ds, ds_to_f64, dsc_to_c64, f64_to_ds,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::excessive_precision)]
    fn header_constants_match_exact_f64_splits() {
        // Verify pi/2 3-part split accuracy (~72 bits).
        let pi_2 = f64::from(1.5707963705062866e+00_f32)
            + f64::from(-4.3711388286737929e-08_f32)
            + f64::from(-1.7151245063321970e-15_f32);
        assert!(
            (pi_2 - std::f64::consts::FRAC_PI_2).abs() < 1e-15,
            "pi/2 split error: {:e}",
            (pi_2 - std::f64::consts::FRAC_PI_2).abs()
        );

        // Verify factorial reciprocals embedded in ds_sincos/ds_exp match exact f64.
        let terms: &[(u64, [f32; 2])] = &[
            (6, [1.666666716337204e-01_f32, -4.967053879349732e-09_f32]),
            (24, [4.166666790843010e-02_f32, -1.241763470237433e-09_f32]),
            (120, [8.333333767950535e-03_f32, -4.346172033443393e-10_f32]),
            (720, [1.388888922519982e-03_f32, -3.363109444256108e-11_f32]),
            (
                5040,
                [1.984127011382952e-04_f32, -2.725596875330006e-12_f32],
            ),
            (
                40320,
                [2.480158764228690e-05_f32, -3.406996094162508e-13_f32],
            ),
            (
                362880,
                [2.755731884018082e-06_f32, 3.793571224234307e-14_f32],
            ),
            (
                3628800,
                [2.755731997704921e-07_f32, -7.575112209172268e-15_f32],
            ),
            (
                39916800,
                [2.505210794382973e-08_f32, 4.417623045232668e-16_f32],
            ),
        ];
        for &(fact, pair) in terms {
            let want = 1.0 / (fact as f64);
            let got = ds_to_f64(pair);
            let rel = (got - want).abs() / want;
            assert!(rel < 1e-14, "1/{fact}! rel error {rel:e}");
        }
    }
}
