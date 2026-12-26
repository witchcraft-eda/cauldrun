//! Cache-line-aligned lane-fission scratch requirements and growable/fixed [`Scratch`] views
//! over [`dyn_stack`].
#![forbid(unsafe_code)]

use core::fmt;
#[cfg(feature = "alloc")]
use dyn_stack::MemBuffer;
use dyn_stack::{MemStack, StackReq};

/// Cache-line alignment (128 bytes for Apple Silicon M-series and x86 spatial prefetchers)
/// enforced between fissured sub-stacks to prevent false sharing.
pub const LANE_ALIGN: usize = 128;

/// Error returned when a fixed or growable [`Scratch`] buffer cannot satisfy a [`StackReq`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ScratchError {
    /// Fixed or growable scratch buffer could not satisfy the required layout.
    #[error(
        "insufficient scratch space: required {required_bytes} bytes, available {available_bytes} bytes"
    )]
    InsufficientScratch {
        /// Minimum bytes required (including alignment padding; `usize::MAX` on layout overflow).
        required_bytes: usize,
        /// Bytes currently available in the buffer or stack.
        available_bytes: usize,
    },
}

/// Compute the [`StackReq`] needed to slice `lanes` disjoint [`LANE_ALIGN`]-byte-aligned
/// sub-stacks where each lane can hold `per_lane`.
///
/// For one lane the stack is passed through unchanged. For multiple lanes
/// the requirement includes padding for any stricter alignment requested by
/// `per_lane`. Use [`MemStack::can_hold`] to check an existing buffer.
#[inline]
pub fn fission_scratch_req_for_lanes(lanes: usize, per_lane: StackReq) -> StackReq {
    if lanes <= 1 {
        return per_lane;
    }

    if per_lane.layout().is_err() {
        return StackReq::OVERFLOW;
    }

    let align = per_lane.align_bytes().max(LANE_ALIGN);
    let extra = align.saturating_sub(LANE_ALIGN);
    let padded = per_lane.size_bytes().saturating_add(extra);
    let lane_bytes = padded
        .checked_next_multiple_of(LANE_ALIGN)
        .unwrap_or(isize::MAX as usize);

    StackReq::new_aligned::<u8>(lane_bytes, LANE_ALIGN).array(lanes)
}

/// Scratch workspace passed separately alongside [`crate::Executor`].
///
/// - [`Scratch::Growable`] (requires the `alloc` feature) wraps `&mut MemBuffer`: entry points
///   automatically grow the buffer if undersized (including from `MemBuffer::new(StackReq::EMPTY)`),
///   and perform **zero heap allocations** on all subsequent warm calls whose [`StackReq`] fits.
/// - [`Scratch::Fixed`] wraps `&mut MemStack`: never allocates on the heap and returns
///   [`ScratchError::InsufficientScratch`] instead of panicking inside `dyn-stack` if undersized.
pub enum Scratch<'a> {
    /// Dynamically growable backing buffer (`0` allocations once warm).
    #[cfg(feature = "alloc")]
    Growable(&'a mut MemBuffer),
    /// Strict zero-allocation pre-sized stack.
    Fixed(&'a mut MemStack),
}

impl fmt::Debug for Scratch<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "alloc")]
            Self::Growable(_) => f.debug_struct("Scratch::Growable").finish_non_exhaustive(),
            Self::Fixed(stack) => f
                .debug_struct("Scratch::Fixed")
                .field("available_bytes", &stack.len_bytes())
                .finish(),
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a> From<&'a mut MemBuffer> for Scratch<'a> {
    #[inline]
    fn from(buf: &'a mut MemBuffer) -> Self {
        Self::Growable(buf)
    }
}

impl<'a> From<&'a mut MemStack> for Scratch<'a> {
    #[inline]
    fn from(stack: &'a mut MemStack) -> Self {
        Self::Fixed(stack)
    }
}

impl Scratch<'_> {
    /// Reborrow `self` with a shorter lifetime for sequential sub-calls.
    #[inline]
    pub fn reborrow(&mut self) -> Scratch<'_> {
        match self {
            #[cfg(feature = "alloc")]
            Self::Growable(buf) => Scratch::Growable(buf),
            Self::Fixed(stack) => Scratch::Fixed(stack),
        }
    }

    /// Return a stack that can hold `req`, growing the buffer if needed.
    ///
    /// A failed growth leaves the original growable buffer intact for smaller requests.
    ///
    /// # Errors
    ///
    /// Returns [`ScratchError::InsufficientScratch`] if `req` overflows layout bounds, if a
    /// [`Scratch::Fixed`] stack is too small after alignment padding, or if allocation fails
    /// when growing a [`Scratch::Growable`] buffer.
    #[inline]
    pub fn try_as_stack(&mut self, req: StackReq) -> Result<&mut MemStack, ScratchError> {
        if req.layout().is_err() {
            let available_bytes = match self {
                #[cfg(feature = "alloc")]
                Self::Growable(buf) => buf.len(),
                Self::Fixed(stack) => stack.len_bytes(),
            };

            return Err(ScratchError::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes,
            });
        }

        match self {
            #[cfg(feature = "alloc")]
            Self::Growable(buf) => {
                if !MemStack::new(buf).can_hold(req) {
                    let prev_len = buf.len();
                    let prev_align = if prev_len == 0 {
                        1
                    } else {
                        (1usize << buf.as_ptr().addr().trailing_zeros()).min(4096)
                    };
                    let grown_req = req.or(StackReq::new_aligned::<u8>(prev_len, prev_align));

                    if grown_req.layout().is_err() {
                        return Err(ScratchError::InsufficientScratch {
                            required_bytes: usize::MAX,
                            available_bytes: prev_len,
                        });
                    }

                    **buf = MemBuffer::try_new(grown_req).map_err(|_| {
                        ScratchError::InsufficientScratch {
                            required_bytes: grown_req.size_bytes(),
                            available_bytes: prev_len,
                        }
                    })?;
                }

                Ok(MemStack::new(buf))
            }
            Self::Fixed(stack) => {
                if !stack.can_hold(req) {
                    let padding = stack.as_ptr().align_offset(req.align_bytes());

                    return Err(ScratchError::InsufficientScratch {
                        required_bytes: req.size_bytes().saturating_add(padding),
                        available_bytes: stack.len_bytes(),
                    });
                }

                Ok(stack)
            }
        }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn fission_preserves_failed_scratch_layouts() {
        let req = fission_scratch_req_for_lanes(4, StackReq::OVERFLOW);

        assert!(req.layout().is_err());
    }

    #[test]
    fn growable_and_fixed_scratch_enforce_contracts() {
        let req_small = StackReq::new_aligned::<f64>(16, LANE_ALIGN);
        let req_large = StackReq::new_aligned::<f64>(256, LANE_ALIGN);

        let mut buf = MemBuffer::new(StackReq::EMPTY);
        let mut scratch = Scratch::from(&mut buf);

        {
            let stack = scratch.try_as_stack(req_small).unwrap();
            assert!(stack.can_hold(req_small));
        }

        {
            let stack = scratch.try_as_stack(req_large).unwrap();
            assert!(stack.can_hold(req_large));
        }

        let mut fixed_buf = MemBuffer::new(req_small);
        let fixed_stack = MemStack::new(&mut fixed_buf);
        let mut fixed = Scratch::from(fixed_stack);

        assert!(fixed.try_as_stack(req_small).is_ok());
        assert!(matches!(
            fixed.try_as_stack(req_large),
            Err(ScratchError::InsufficientScratch { .. })
        ));
    }

    #[test]
    fn short_fixed_stack_reports_alignment_padding() {
        let mut buf = MemBuffer::new(StackReq::new_aligned::<u8>(9, 8));
        let mut scratch = Scratch::Fixed(MemStack::new(&mut buf[1..]));

        let res = scratch.try_as_stack(StackReq::new_aligned::<u8>(8, 8));

        assert!(matches!(
            res,
            Err(ScratchError::InsufficientScratch {
                required_bytes: 15,
                available_bytes: 8,
            })
        ));
    }

    #[test]
    fn overflow_preserves_the_growable_buffer() {
        let req = StackReq::new::<u8>(32);
        let mut buf = MemBuffer::new(req);
        let original = buf.as_ptr();
        let mut scratch = Scratch::Growable(&mut buf);

        let err = scratch.try_as_stack(StackReq::OVERFLOW);

        assert!(matches!(
            err,
            Err(ScratchError::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes: 32,
            })
        ));
        assert_eq!(scratch.try_as_stack(req).unwrap().as_ptr(), original.cast());
    }

    #[test]
    fn growable_scratch_never_shrinks_or_ping_pongs_across_alignment_and_size() {
        let large_low_align = StackReq::new_aligned::<u8>(2048, 8);
        let small_high_align = StackReq::new_aligned::<u8>(64, 512);

        let mut buf = MemBuffer::new(StackReq::EMPTY);
        let mut scratch = Scratch::from(&mut buf);

        // Warm both requirements in either order.
        let _ = scratch.try_as_stack(large_low_align).unwrap();
        let _ = scratch.try_as_stack(small_high_align).unwrap();
        let stable_ptr = scratch.try_as_stack(large_low_align).unwrap().as_ptr();

        // Subsequent alternating calls must reuse the exact same allocation.
        for _ in 0..32 {
            assert_eq!(
                scratch.try_as_stack(small_high_align).unwrap().as_ptr(),
                stable_ptr
            );
            assert_eq!(
                scratch.try_as_stack(large_low_align).unwrap().as_ptr(),
                stable_ptr
            );
        }
    }

    #[test]
    fn exhaustive_fission_alignment_disjointness_and_overflow_bounds() {
        for lanes in [1usize, 2, 3, 4, 6, 8, 16, 32] {
            for align_shift in 0..=10u32 {
                let align = 1usize << align_shift;
                for size in [0usize, 1, 7, 64, 128, 129, 256, 513] {
                    let per_lane = StackReq::new_aligned::<u8>(size, align);
                    let req = fission_scratch_req_for_lanes(lanes, per_lane);

                    assert!(req.layout().is_ok(), "valid layout must not overflow");

                    if lanes == 1 {
                        assert_eq!(req.size_bytes(), per_lane.size_bytes());
                        assert_eq!(req.align_bytes(), per_lane.align_bytes());
                    } else {
                        assert!(req.align_bytes() >= LANE_ALIGN);
                        let lane_stride = req.size_bytes() / lanes;
                        assert_eq!(lane_stride % LANE_ALIGN, 0);
                        assert_eq!(lane_stride * lanes, req.size_bytes());
                        assert!(lane_stride >= size + align.saturating_sub(LANE_ALIGN));
                    }
                }
            }
        }

        // Near-isize::MAX requirements must propagate layout error rather than silently wrapping.
        let near_max = StackReq::new_aligned::<u8>((isize::MAX as usize) - 256, LANE_ALIGN);
        let overflowed = fission_scratch_req_for_lanes(2, near_max);
        assert!(overflowed.layout().is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn verify_fission_alignment_and_disjointness() {
        let lanes: usize = kani::any();
        kani::assume((1..=16).contains(&lanes));

        let align_shift: u32 = kani::any();
        kani::assume(align_shift <= 10);
        let align = 1usize << align_shift;

        let size: usize = kani::any();
        kani::assume(size <= 4096);

        let per_lane = StackReq::new_aligned::<u8>(size, align);
        let total = fission_scratch_req_for_lanes(lanes, per_lane);
        assert!(total.layout().is_ok());

        if lanes == 1 {
            assert_eq!(total.size_bytes(), per_lane.size_bytes());
            assert_eq!(total.align_bytes(), per_lane.align_bytes());
            return;
        }

        assert!(total.align_bytes() >= LANE_ALIGN);
        let stride = total.size_bytes() / lanes;
        assert_eq!(stride % LANE_ALIGN, 0);
        assert_eq!(stride * lanes, total.size_bytes());

        // Worst-case misalignment padding inside any `LANE_ALIGN`-aligned sub-slice for `align`.
        let max_pad = align.saturating_sub(LANE_ALIGN);
        assert!(stride >= size + max_pad);

        // Adjacent lanes `[i * stride, (i + 1) * stride)` are pairwise disjoint and cacheline-aligned.
        let i: usize = kani::any();
        kani::assume(i + 1 < lanes);
        let start_i = i * stride;
        let end_i = start_i + stride;
        let start_next = (i + 1) * stride;
        assert_eq!(start_i % LANE_ALIGN, 0);
        assert_eq!(start_next % LANE_ALIGN, 0);
        assert!(end_i <= start_next);
    }

    #[kani::proof]
    fn verify_fission_overflow_never_wraps_silently() {
        let lanes: usize = kani::any();
        kani::assume((2..=64).contains(&lanes));

        let size: usize = kani::any();
        kani::assume(size >= (isize::MAX as usize) / 2);

        let per_lane = StackReq::new_aligned::<u8>(size, LANE_ALIGN);
        let req = fission_scratch_req_for_lanes(lanes, per_lane);

        // Any valid returned layout must still be strictly >= `lanes * size`.
        if let Ok(layout) = req.layout() {
            assert!(layout.size() >= size);
            assert!(layout.size() / lanes >= size);
        }
    }
}
