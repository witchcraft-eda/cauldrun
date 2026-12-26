//! Portable `#![no_std]`, `#![forbid(unsafe_code)]` host conversion utilities between IEEE-754
//! `f64` / complex `(f64, f64)` and ~48-bit double-single (`[f32; 2]` / `[f32; 4]`) pairs.
//!
//! Shared across both `cauldrun-metal` (`DS_FLOAT2_MSL_HEADER`) and `cauldrun-hip`
//! (`DS_FLOAT2_HIP_HEADER`) so callers targeting Apple Silicon GPUs or AMD RDNA GPUs use one
//! canonical host conversion implementation with zero duplication.
#![forbid(unsafe_code)]

/// Approximate `x` as a double-single pair `[hi, lo]` containing a leading `f32` and the rounded
/// residual. The pair typically retains ~48 significant bits within the normal `f32` exponent
/// range, with reduced precision near `f32` underflow.
///
/// Overflow produces signed infinity (`[±inf, 0.0]`). Underflow to zero preserves sign
/// (`[±0.0, ±0.0]`). Infinity and `NaN` pass through `hi` with a zero residual.
/// See [`checked_f64_to_ds`] to reject non-finite or out-of-range inputs.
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

/// Return [`f64_to_ds`] if the leading word is finite and a nonzero input does not underflow
/// completely to zero.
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

/// Pack a complex `(re, im)` `f64` pair into a double-single complex quad
/// `[re_hi, re_lo, im_hi, im_lo]`.
#[inline]
pub fn c64_to_dsc(re: f64, im: f64) -> [f32; 4] {
    let r = f64_to_ds(re);
    let i = f64_to_ds(im);
    [r[0], r[1], i[0], i[1]]
}

/// Checked variant of [`c64_to_dsc`], returning `None` if either real or imaginary component
/// fails [`checked_f64_to_ds`].
#[inline]
pub fn checked_c64_to_dsc(re: f64, im: f64) -> Option<[f32; 4]> {
    let r = checked_f64_to_ds(re)?;
    let i = checked_f64_to_ds(im)?;
    Some([r[0], r[1], i[0], i[1]])
}

/// Unpack a double-single complex quad `[re_hi, re_lo, im_hi, im_lo]` back into `(re, im)` `f64`.
#[inline]
pub fn dsc_to_c64(z: [f32; 4]) -> (f64, f64) {
    (ds_to_f64([z[0], z[1]]), ds_to_f64([z[2], z[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_single_split_handles_range_complex_and_special_values() {
        let pi = core::f64::consts::PI;
        let e = core::f64::consts::E;

        let approx = ds_to_f64(checked_f64_to_ds(pi).unwrap());
        assert!((approx - pi).abs() < 1e-14);

        let (re, im) = dsc_to_c64(checked_c64_to_dsc(pi, -e).unwrap());
        assert!((re - pi).abs() < 1e-14);
        assert!((im + e).abs() < 1e-14);
        assert_eq!(c64_to_dsc(pi, -e), checked_c64_to_dsc(pi, -e).unwrap());

        for sign in [1.0, -1.0] {
            for value in [sign * f64::INFINITY, sign * 1e40] {
                assert!(checked_f64_to_ds(value).is_none());
                assert!(checked_c64_to_dsc(value, 1.0).is_none());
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
        assert!(checked_c64_to_dsc(0.0, f64::NAN).is_none());
        assert!(ds_to_f64(f64_to_ds(f64::NAN)).is_nan());
    }
}
