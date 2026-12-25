//! Lane boundaries and 128-byte-aligned scratch slicing for [`crate::scheduler::SchedulerPartition`].

use cauldrun_core::{LANE_ALIGN, MemStack};
use std::mem::MaybeUninit;

/// Compute floor(index * lanes / parts) even for a very large partition count.
#[inline]
pub(crate) fn boundary(index: usize, lanes: usize, parts: usize) -> usize {
    ((index as u128 * lanes as u128) / parts as u128) as usize
}

/// Return an aligned prefix with a whole number of cache lines per lane.
/// The zero-length slice is aligned even when the input is empty or too small.
pub(crate) fn lane_storage(stack: &mut MemStack, lanes: usize) -> (&mut [MaybeUninit<u8>], usize) {
    let pad = stack.as_ptr().align_offset(LANE_ALIGN);
    let usable = stack.len_bytes().saturating_sub(pad);
    let stride = (usable / lanes) & !(LANE_ALIGN - 1);
    if stride == 0 {
        let ptr = std::ptr::NonNull::<crate::CachePadded<()>>::dangling();
        // SAFETY: this pointer is non-null and 128-byte aligned. An empty
        // slice never reads or writes a byte, even when shared across lanes.
        return (
            unsafe { std::slice::from_raw_parts_mut(ptr.cast().as_ptr(), 0) },
            0,
        );
    }
    let (buf, _) = stack.make_aligned_uninit::<u8>(lanes * stride, LANE_ALIGN);
    (buf, stride)
}
