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
"#;

/// Approximate `x` with a HIP `float2` (`[hi, lo]`) retaining ~48 significant bits.
///
/// Overflow produces signed infinity; underflow to zero preserves sign; `NaN` and infinity
/// pass through `hi` with zero residual. Use [`checked_f64_to_ds`] to reject non-finite or
/// out-of-range inputs.
#[inline]
pub fn f64_to_ds(x: f64) -> [f32; 2] {
    let hi = x as f32;
    if !hi.is_finite() {
        return [hi, 0.0];
    }
    if hi == 0.0 {
        return [hi, hi];
    }
    let lo = (x - f64::from(hi)) as f32;
    [hi, lo]
}

/// Return [`f64_to_ds`] if the leading word is finite and a nonzero input does not round to zero.
#[inline]
pub fn checked_f64_to_ds(x: f64) -> Option<[f32; 2]> {
    let ds = f64_to_ds(x);
    (ds[0].is_finite() && (x == 0.0 || ds[0] != 0.0)).then_some(ds)
}

/// Recombine a double-single pair `[hi, lo]` back to `f64`.
#[inline]
pub fn ds_to_f64(ds: [f32; 2]) -> f64 {
    f64::from(ds[0]) + f64::from(ds[1])
}

/// Pack a complex `(re, im)` `f64` pair into a `ds_complex` (`[re_hi, re_lo, im_hi, im_lo]`).
#[inline]
pub fn c64_to_dsc(re: f64, im: f64) -> [f32; 4] {
    let r = f64_to_ds(re);
    let i = f64_to_ds(im);
    [r[0], r[1], i[0], i[1]]
}

/// Unpack a `ds_complex` (`[re_hi, re_lo, im_hi, im_lo]`) back into `(re, im)` `f64`.
#[inline]
pub fn dsc_to_c64(z: [f32; 4]) -> (f64, f64) {
    (ds_to_f64([z[0], z[1]]), ds_to_f64([z[2], z[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_single_split_handles_range_and_special_values() {
        let pi = std::f64::consts::PI;
        let approx = ds_to_f64(checked_f64_to_ds(pi).unwrap());
        assert!((approx - pi).abs() < 1e-14);

        let (re, im) = dsc_to_c64(c64_to_dsc(pi, -std::f64::consts::E));
        assert!((re - pi).abs() < 1e-14);
        assert!((im + std::f64::consts::E).abs() < 1e-14);

        for sign in [1.0, -1.0] {
            for value in [sign * f64::INFINITY, sign * 1e40] {
                assert!(checked_f64_to_ds(value).is_none());
                assert_eq!(ds_to_f64(f64_to_ds(value)), sign * f64::INFINITY);
            }

            assert!(checked_f64_to_ds(sign * 1e-60).is_none());
            assert_eq!(
                ds_to_f64(f64_to_ds(sign * 1e-60)).to_bits(),
                (sign * 0.0).to_bits()
            );
            assert_eq!(
                ds_to_f64(checked_f64_to_ds(sign * 0.0).unwrap()).to_bits(),
                (sign * 0.0).to_bits()
            );
        }

        assert!(checked_f64_to_ds(f64::NAN).is_none());
        assert!(ds_to_f64(f64_to_ds(f64::NAN)).is_nan());
    }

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
