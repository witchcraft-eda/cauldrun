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

#[cfg(test)]
mod tests {
    use super::*;
    use cauldrun_core::{MemBuffer, StackReq};

    #[test]
    fn boundary_and_lane_storage_preserve_alignment_and_disjointness() {
        assert_eq!(boundary(0, 100, 7), 0);
        assert_eq!(boundary(7, 100, 7), 100);
        assert_eq!(boundary(1, usize::MAX, 2), usize::MAX / 2);

        let mut prev = 0usize;
        for i in 1..=13 {
            let cur = boundary(i, 97, 13);
            assert!(cur >= prev);
            prev = cur;
        }
        assert_eq!(prev, 97);

        let mut tiny = MemBuffer::new(StackReq::new_aligned::<u8>(64, LANE_ALIGN));
        let tiny_stack = MemStack::new(&mut tiny);
        let (empty, stride) = lane_storage(tiny_stack, 4);
        assert_eq!(stride, 0);
        assert!(empty.is_empty());
        assert_eq!((empty.as_ptr() as usize) % LANE_ALIGN, 0);

        let mut big = MemBuffer::new(StackReq::new_aligned::<u8>(LANE_ALIGN * 8, LANE_ALIGN));
        let big_stack = MemStack::new(&mut big);
        let (buf, stride) = lane_storage(big_stack, 4);
        assert_eq!(stride, LANE_ALIGN * 2);
        assert_eq!(buf.len(), stride * 4);
        assert_eq!((buf.as_ptr() as usize) % LANE_ALIGN, 0);
    }
}
