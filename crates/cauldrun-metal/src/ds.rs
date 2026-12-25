//! Extended-precision ~48-bit double-single (`float2(hi, lo)`) MSL device helper header and
//! host `f64` <-> `[f32; 2]` conversion utilities.
//!
//! Shared across domain-specific GPU crates (such as linear-algebra refinement and GPU FFTs)
//! to achieve `< 1e-13` relative accuracy against IEEE-754 `f64` on Apple Silicon GPUs without
//! native FP64 ALUs.
#![forbid(unsafe_code)]

/// Reusable MSL device helper header implementing ~`48`-bit double-single (`float2(hi, lo)`)
/// extended-precision arithmetic (`Knuth TwoSum`, `Dekker/metal::fma TwoProd`, `ds_add`,
/// `ds_sub`, `ds_mul`, `ds_div`, `ds_sqrt`, `ds_exp`, `ds_log`).
///
/// Compile with `fast_math = false` to preserve IEEE-754 rounding in the error-free
/// transformations. Precision extends within the FP32 exponent range; underflow of the
/// low word (including devices flushing subnormals) can reduce accuracy near `f32::MIN_POSITIVE`.
pub const DS_FLOAT2_MSL_HEADER: &str = r#"
// ---- Double-Single (float2(hi, lo), ~48-bit mantissa) extended-precision MSL helpers ----
// Uses exact IEEE-754 float32 rounding (`#pragma clang fp contract(off)` prevents FMA fusion
// from collapsing Knuth/Dekker error-free transformations).
#pragma clang fp contract(off)

inline float2 ds_from_f32(float a) {
    return float2(a, 0.0f);
}

inline float2 ds_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 ds_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 ds_two_prod(float a, float b) {
    float p = a * b;
    if (!metal::isfinite(p)) {
        return float2(p, 0.0f);
    }
    float e = metal::fma(a, b, -p);
    return float2(p, e);
}

inline float2 ds_add(float2 a, float2 b) {
    float2 s = ds_two_sum(a.x, b.x);
    float2 t = ds_two_sum(a.y, b.y);
    float c = s.y + t.x;
    float2 v = ds_quick_two_sum(s.x, c);
    float w = t.y + v.y;
    return ds_quick_two_sum(v.x, w);
}

inline float2 ds_sub(float2 a, float2 b) {
    return ds_add(a, float2(-b.x, -b.y));
}

inline float2 ds_mul(float2 a, float2 b) {
    float2 p = ds_two_prod(a.x, b.x);
    if (!metal::isfinite(p.x)) {
        return float2(p.x, 0.0f);
    }
    float c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p.y));
    float2 r = ds_quick_two_sum(p.x, c);
    if (!metal::isfinite(r.x)) {
        return float2(r.x, 0.0f);
    }
    return r;
}

inline float2 ds_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = ds_sub(a, ds_mul(ds_from_f32(q1), b));
    float q2 = r.x / b.x;
    float2 r2 = ds_sub(r, ds_mul(ds_from_f32(q2), b));
    float q3 = r2.x / b.x;
    return ds_add(ds_quick_two_sum(q1, q2), ds_from_f32(q3));
}

inline float2 ds_sqrt(float2 a) {
    if (a.x <= 0.0f || !metal::isfinite(a.x)) {
        return ds_from_f32(metal::sqrt(a.x));
    }
    float x0 = metal::sqrt(a.x);
    float2 y = ds_from_f32(x0);
    // One Heron step refines the single-precision estimate.
    y = ds_mul(float2(0.5f, 0.0f), ds_add(y, ds_div(a, y)));
    return y;
}

inline float2 ds_ldexp(float2 a, int k) {
    return float2(metal::ldexp(a.x, k), metal::ldexp(a.y, k));
}

// High-precision ~48-bit exp(x) over [-80, +80] via range reduction x = k*ln(2) + r, |r| <= ln(2)/2
inline float2 ds_exp(float2 x) {
    if (metal::isnan(x.x)) {
        return ds_from_f32(x.x);
    }
    if (x.x > 89.0f) {
        return float2(INFINITY, 0.0f);
    }
    if (x.x < -104.0f) {
        return float2(0.0f, 0.0f);
    }
    // Exact 48-bit split of ln(2) = 0.69314718055994530941723...
    const float2 DS_LN2 = float2(6.931471825e-01f, -1.904654212e-09f);
    float kf = metal::rint(x.x * 1.4426950408889634f);
    int k = int(kf);
    float2 r = ds_sub(x, ds_mul(ds_from_f32(kf), DS_LN2));

    // Degree-11 Horner polynomial in ds_mul/ds_add with exact 48-bit (hi, lo) factorial terms
    float2 q = float2(2.505210794e-08f, 4.417623045e-16f);
    q = ds_add(ds_mul(q, r), float2(2.755731998e-07f, -7.575112209e-15f));
    q = ds_add(ds_mul(q, r), float2(2.755731884e-06f, 3.793571224e-14f));
    q = ds_add(ds_mul(q, r), float2(2.480158764e-05f, -3.406996094e-13f));
    q = ds_add(ds_mul(q, r), float2(1.984127011e-04f, -2.725596875e-12f));
    q = ds_add(ds_mul(q, r), float2(1.388888923e-03f, -3.363109444e-11f));
    q = ds_add(ds_mul(q, r), float2(8.333333768e-03f, -4.346172033e-10f));
    q = ds_add(ds_mul(q, r), float2(4.166666791e-02f, -1.241763470e-09f));
    q = ds_add(ds_mul(q, r), float2(1.666666716e-01f, -4.967053879e-09f));
    q = ds_add(ds_mul(q, r), float2(0.5f, 0.0f));
    float2 r2 = ds_mul(r, r);
    float2 poly = ds_add(float2(1.0f, 0.0f), ds_add(r, ds_mul(r2, q)));
    float2 result = ds_ldexp(poly, k);
    return metal::isinf(result.x) ? ds_from_f32(result.x) : result;
}

// High-precision ~48-bit ln(x) for x > 0 via 1 double-single Halley/Newton polish on metal::log
inline float2 ds_log(float2 x) {
    if (x.x <= 0.0f || !metal::isfinite(x.x)) {
        return ds_from_f32(metal::log(x.x));
    }
    // Refine log(m) for 0.75 <= m < 1.5. This keeps exp(y) and the
    // denominator in range, and makes k zero near one to avoid cancellation.
    int k;
    float m_hi = metal::frexp(x.x, k);
    float2 m = float2(m_hi, metal::ldexp(x.y, -k));
    if (m_hi < 0.75f) {
        m = ds_ldexp(m, 1);
        k -= 1;
    }
    float2 y = ds_from_f32(metal::log(m.x));
    float2 ey = ds_exp(y);
    float2 ratio = ds_div(ds_sub(m, ey), ds_add(m, ey));
    float2 log_m = ds_add(y, ds_ldexp(ratio, 1));
    const float2 DS_LN2 = float2(6.931471825e-01f, -1.904654212e-09f);
    return ds_add(log_m, ds_mul(ds_from_f32(float(k)), DS_LN2));
}
"#;

/// Approximate `x` with a Metal `float2` containing a leading `f32` and the rounded residual.
/// The pair typically retains ~48 significant bits, with less precision near FP32 underflow.
///
/// Overflow produces signed infinity. Underflow to zero preserves the sign.
/// Infinity and NaN pass through the leading word with a zero residual.
/// See [`checked_f64_to_ds`] to reject non-finite or out-of-range values.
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
///
/// Allows subnormals and inexact splits while rejecting overflow to infinity, underflow to zero,
/// and `NaN`.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_single_split_handles_range_and_special_values() {
        let pi = std::f64::consts::PI;
        let approx = ds_to_f64(checked_f64_to_ds(pi).unwrap());
        assert!((approx - pi).abs() < 1e-14);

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
}
