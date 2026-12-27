//! Device-resident [`HipBuffer`] (`hipMalloc`), page-locked [`PinnedHostBuffer`] (`hipHostMalloc`),
//! [`HipPod`] plain-data marker trait, and zero-dangling [`HipKernelArgs`] parameter packing.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::HipError;
use std::ffi::c_void;

/// Plain data that can be safely copied to/from HIP buffers or passed as scalar kernel arguments.
///
/// # Safety
/// Every bit pattern must be valid, every byte must be initialized (no padding bytes), and the
/// type must contain no references, pointers, or interior mutability. Structs must use a stable
/// layout (`#[repr(C)]`) whose fields all satisfy [`HipPod`].
///
/// ```compile_fail
/// use cauldrun_hip::HipKernelArgs;
/// #[derive(Clone, Copy)]
/// #[repr(C)]
/// struct Padded(u8, u32);
/// let mut args = HipKernelArgs::new();
/// args.push_pod(&Padded(1, 2));
/// ```
/// ```compile_fail
/// use cauldrun_hip::PinnedHostBuffer;
/// fn read(buf: &PinnedHostBuffer) {
///     let _ = buf.as_slice::<std::num::NonZeroU32>(1);
/// }
/// ```
/// ```compile_fail
/// use cauldrun_hip::PinnedHostBuffer;
/// fn write(buf: &mut PinnedHostBuffer) {
///     let _ = buf.as_mut_slice::<bool>(1);
/// }
/// ```
pub unsafe trait HipPod: Copy + 'static {}

macro_rules! hip_scalars {
    ($($t:ty),*) => {$(
        // SAFETY: Primitive integers and floats have no padding or invalid bit patterns.
        unsafe impl HipPod for $t {}
    )*};
}
hip_scalars!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);
// SAFETY: Fixed-size arrays store contiguous `HipPod` elements without trailing padding.
unsafe impl<T: HipPod, const N: usize> HipPod for [T; N] {}

/// Type-safe argument list builder for `hipModuleLaunchKernel`.
///
/// Stores parameter values in an 8-byte-aligned byte buffer and materializes the `void*[]`
/// pointer table on demand inside launch calls, preventing dangling stack pointers.
#[derive(Clone, Debug, Default)]
pub struct HipKernelArgs {
    /// 8-byte-aligned backing storage for all packed argument values (device pointers & PODs).
    storage: Vec<u64>,
    /// Byte offsets into `storage` for each pushed parameter in kernel signature order.
    offsets: Vec<usize>,
    /// Number of 8-byte words backing each pushed parameter (used to bounds-check in-place graph
    /// parameter updates without heap allocation).
    word_lens: Vec<usize>,
}

impl HipKernelArgs {
    /// Create an empty argument list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            storage: Vec::new(),
            offsets: Vec::new(),
            word_lens: Vec::new(),
        }
    }

    /// Create an empty argument list with preallocated parameter slots.
    #[inline]
    pub fn with_capacity(num_args: usize) -> Self {
        Self {
            storage: Vec::with_capacity(num_args),
            offsets: Vec::with_capacity(num_args),
            word_lens: Vec::with_capacity(num_args),
        }
    }

    /// Remove all packed arguments while keeping allocated capacity for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.storage.clear();
        self.offsets.clear();
        self.word_lens.clear();
    }

    /// Number of packed kernel arguments.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Return `true` when no arguments have been pushed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Append a device buffer pointer argument (`device T*`) at byte offset `0`.
    #[inline]
    pub fn push_buffer(&mut self, buf: &HipBuffer) -> &mut Self {
        let addr = buf.device_addr();
        self.push_raw_u64(addr);
        self
    }

    /// Append a device buffer pointer argument shifted by `byte_offset` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if `byte_offset` exceeds `buf.byte_len()`.
    #[inline]
    pub fn push_buffer_offset(
        &mut self,
        buf: &HipBuffer,
        byte_offset: usize,
    ) -> Result<&mut Self, HipError> {
        if byte_offset > buf.byte_len() || (byte_offset > 0 && byte_offset >= buf.logical_bytes()) {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HIP buffer offset {byte_offset} out of bounds (logical_bytes={}, byte_len={})",
                    buf.logical_bytes(),
                    buf.byte_len()
                ),
            });
        }
        let addr = buf
            .device_addr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HIP device pointer offset overflow".into(),
            })?;
        self.push_raw_u64(addr);
        Ok(self)
    }

    /// Append a raw 64-bit device address (for example a null device pointer `0`).
    #[inline]
    pub fn push_device_addr(&mut self, addr: u64) -> &mut Self {
        self.push_raw_u64(addr);
        self
    }

    /// Append a mapped [`PinnedHostBuffer`]'s GPU-visible device address at byte offset `0`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if `buf` was not allocated as mapped zero-copy host
    /// memory (see [`PinnedHostBuffer::new_mapped`]).
    #[inline]
    pub fn push_mapped_pinned(&mut self, buf: &PinnedHostBuffer) -> Result<&mut Self, HipError> {
        let addr = buf.device_addr().ok_or_else(|| HipError::InvalidArgument {
            message: "PinnedHostBuffer is not mapped into GPU device address space".into(),
        })?;
        self.push_raw_u64(addr);
        Ok(self)
    }

    /// Append a mapped [`PinnedHostBuffer`]'s GPU-visible device address shifted by `byte_offset`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if `buf` is not mapped or `byte_offset` is out of bounds.
    #[inline]
    pub fn push_mapped_pinned_offset(
        &mut self,
        buf: &PinnedHostBuffer,
        byte_offset: usize,
    ) -> Result<&mut Self, HipError> {
        let base = buf.device_addr().ok_or_else(|| HipError::InvalidArgument {
            message: "PinnedHostBuffer is not mapped into GPU device address space".into(),
        })?;
        if byte_offset > buf.byte_len() || (byte_offset > 0 && byte_offset >= buf.logical_bytes()) {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "mapped PinnedHostBuffer offset {byte_offset} out of bounds (logical_bytes={}, byte_len={})",
                    buf.logical_bytes(),
                    buf.byte_len()
                ),
            });
        }
        let addr =
            base.checked_add(byte_offset as u64)
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "mapped PinnedHostBuffer device pointer offset overflow".into(),
                })?;
        self.push_raw_u64(addr);
        Ok(self)
    }

    /// Append a plain-data value argument (`u32`, `f32`, `f64`, `[f32; 2]`, `#[repr(C)]` struct).
    #[inline]
    pub fn push_pod<T: HipPod>(&mut self, value: &T) -> &mut Self {
        let size = std::mem::size_of::<T>();
        let words = size.div_ceil(8).max(1);
        let word_offset = self.storage.len();
        self.storage.resize(word_offset + words, 0);
        let dst = self.storage[word_offset..].as_mut_ptr().cast::<u8>();
        let src = (value as *const T).cast::<u8>();
        // SAFETY: `HipPod` guarantees `size` initialized bytes with no padding, and `dst` points
        // into freshly resized exclusive `storage` with at least `size` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, size);
        }
        self.offsets.push(word_offset * 8);
        self.word_lens.push(words);
        self
    }

    #[inline]
    fn push_raw_u64(&mut self, val: u64) {
        let word_offset = self.storage.len();
        self.storage.push(val);
        self.offsets.push(word_offset * 8);
        self.word_lens.push(1);
    }

    #[cfg_attr(
        not(all(any(target_os = "windows", target_os = "linux"), not(miri))),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) fn arg_word_lens(&self) -> &[usize] {
        &self.word_lens
    }

    /// Invoke `f` with a stack-allocated `kernelParams` pointer slice for `<= 16` arguments
    /// (zero heap allocation on the hot launch path), falling back to a heap `Vec` only when a
    /// kernel takes more than 16 arguments.
    #[cfg_attr(
        not(all(any(target_os = "windows", target_os = "linux"), not(miri))),
        allow(dead_code)
    )]
    pub(crate) fn with_param_ptrs<R>(&self, f: impl FnOnce(&mut [*mut c_void]) -> R) -> R {
        const STACK_CAP: usize = 16;
        let base = self.storage.as_ptr().cast::<u8>() as usize;
        let n = self.offsets.len();
        if n <= STACK_CAP {
            let mut stack = [std::ptr::null_mut::<c_void>(); STACK_CAP];
            for (dst, &off) in stack.iter_mut().zip(self.offsets.iter()) {
                *dst = (base + off) as *mut c_void;
            }
            f(&mut stack[..n])
        } else {
            let mut heap: Vec<*mut c_void> = self
                .offsets
                .iter()
                .map(|&off| (base + off) as *mut c_void)
                .collect();
            f(&mut heap)
        }
    }
}

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod imp {
    use super::HipPod;
    use crate::ffi::{RawDeviceBuffer, RawPinnedBuffer};
    use crate::{HipContext, HipError};
    use std::ffi::c_void;

    /// Device-resident GPU memory buffer allocated via `hipMalloc` (aligned to [`crate::HIP_BUFFER_ALIGN`]).
    pub struct HipBuffer {
        inner: RawDeviceBuffer,
        logical_bytes: usize,
    }

    impl HipBuffer {
        #[inline]
        pub(crate) fn from_raw(inner: RawDeviceBuffer, logical_bytes: usize) -> Self {
            assert!(logical_bytes <= inner.byte_len());
            Self {
                inner,
                logical_bytes,
            }
        }

        #[inline]
        pub(crate) fn device_ptr(&self) -> *mut c_void {
            self.inner.device_ptr()
        }

        #[inline]
        pub(crate) fn device_id(&self) -> i32 {
            self.inner.device_id()
        }

        /// Raw 64-bit GPU device virtual address for passing to HIP kernels.
        #[inline]
        pub fn device_addr(&self) -> u64 {
            self.inner.device_ptr() as usize as u64
        }

        /// Allocated capacity in bytes (multiple of [`crate::HIP_BUFFER_ALIGN`]).
        #[inline]
        pub fn byte_len(&self) -> usize {
            self.inner.byte_len()
        }

        /// Requested logical byte length (`<= byte_len()`).
        #[inline]
        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        #[inline]
        pub(crate) fn set_logical_bytes(&mut self, logical_bytes: usize) {
            assert!(logical_bytes <= self.inner.byte_len());
            self.logical_bytes = logical_bytes;
        }

        /// Synchronously upload `data` from host memory into the prefix of this device buffer.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `data` exceeds `logical_bytes`, or
        /// [`HipError::ExecutionFailed`] if `hipMemcpy` fails.
        pub fn copy_from_host<T: HipPod>(&mut self, data: &[T]) -> Result<(), HipError> {
            let need = data
                .len()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipBuffer::copy_from_host byte length overflow".into(),
                })?;
            if need > self.logical_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipBuffer::copy_from_host out of bounds ({need} > {})",
                        self.logical_bytes
                    ),
                });
            }
            if need == 0 {
                return Ok(());
            }
            // SAFETY: `HipPod` guarantees initialized contiguous bytes for `need` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), need) };
            self.inner.copy_from_host(bytes)
        }

        /// Synchronously download the prefix of this device buffer into `dst`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `dst` exceeds `logical_bytes`, or
        /// [`HipError::ExecutionFailed`] if `hipMemcpy` fails.
        pub fn copy_to_host<T: HipPod>(&self, dst: &mut [T]) -> Result<(), HipError> {
            let need = dst
                .len()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipBuffer::copy_to_host byte length overflow".into(),
                })?;
            if need > self.logical_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipBuffer::copy_to_host out of bounds ({need} > {})",
                        self.logical_bytes
                    ),
                });
            }
            if need == 0 {
                return Ok(());
            }
            // SAFETY: `HipPod` permits writing any bit pattern into `dst`'s `need` bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), need) };
            self.inner.copy_to_host(bytes)
        }

        /// Synchronously copy `bytes` from a page-locked [`PinnedHostBuffer`] into this device buffer.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `bytes` exceeds either buffer's `logical_bytes`,
        /// or [`HipError::ExecutionFailed`] if `hipMemcpy` fails.
        pub fn copy_from_pinned(
            &mut self,
            src: &PinnedHostBuffer,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes > src.logical_bytes() || bytes > self.logical_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipBuffer::copy_from_pinned out of bounds (bytes={bytes}, src={}, dst={})",
                        src.logical_bytes(),
                        self.logical_bytes
                    ),
                });
            }
            self.inner.copy_from_host(src.as_slice::<u8>(bytes))
        }

        /// Synchronously copy `bytes` from this device buffer into a page-locked [`PinnedHostBuffer`].
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `bytes` exceeds either buffer's `logical_bytes`,
        /// or [`HipError::ExecutionFailed`] if `hipMemcpy` fails.
        pub fn copy_to_pinned(
            &self,
            dst: &mut PinnedHostBuffer,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes > self.logical_bytes || bytes > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipBuffer::copy_to_pinned out of bounds (bytes={bytes}, src={}, dst={})",
                        self.logical_bytes,
                        dst.logical_bytes()
                    ),
                });
            }
            self.inner.copy_to_host(dst.as_mut_slice::<u8>(bytes))
        }

        /// Zero-fill the entire logical prefix of this device buffer synchronously.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipMemset` fails.
        pub fn zero_fill(&mut self) -> Result<(), HipError> {
            self.inner.zero_fill(self.logical_bytes)
        }
    }

    /// Page-locked host memory buffer allocated via `hipHostMalloc` for fast asynchronous PCIe
    /// DMA transfers overlapped with CPU/GPU compute via [`crate::HipFlight`].
    pub struct PinnedHostBuffer {
        inner: RawPinnedBuffer,
        logical_bytes: usize,
    }

    impl PinnedHostBuffer {
        /// Allocate a zero-copy host-visible, GPU-mapped page-locked buffer (`hipHostMallocMapped`
        /// + `hipHostGetDevicePointer`) with at least `min_bytes` capacity.
        ///
        /// GPU kernels can read or write small control payloads (such as convergence bitmasks or
        /// scalar norms) straight through [`Self::device_ptr`] / [`Self::device_addr`] without a
        /// separate D2H `hipMemcpy` DMA transfer. Host reads observe GPU writes immediately after
        /// the issuing [`crate::HipFlight`] or [`crate::HipEvent`] synchronizes.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if the device or runtime does not support mapped host
        /// memory, [`HipError::InvalidArgument`] on size overflow, [`HipError::AllocationFailed`]
        /// if `hipHostMalloc` fails, or [`HipError::ExecutionFailed`] if `hipHostGetDevicePointer`
        /// fails.
        pub fn new_mapped(ctx: &HipContext, min_bytes: usize) -> Result<Self, HipError> {
            ctx.alloc_mapped_pinned_bytes(min_bytes)
        }

        /// Allocate a zero-copy GPU-mapped [`PinnedHostBuffer`] sized for at least `len` elements
        /// of `T`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates errors
        /// from [`Self::new_mapped`].
        pub fn new_mapped_elements<T: Copy>(
            ctx: &HipContext,
            len: usize,
        ) -> Result<Self, HipError> {
            ctx.alloc_mapped_pinned::<T>(len)
        }

        #[inline]
        pub(crate) fn from_raw(inner: RawPinnedBuffer, logical_bytes: usize) -> Self {
            assert!(logical_bytes <= inner.byte_len());
            Self {
                inner,
                logical_bytes,
            }
        }

        /// Return `true` if this pinned host buffer is mapped into the GPU's device virtual
        /// address space (allocated via [`Self::new_mapped`]).
        #[inline]
        pub fn is_mapped(&self) -> bool {
            self.inner.is_mapped()
        }

        /// GPU-visible device pointer (`hipHostGetDevicePointer`) when allocated via
        /// [`Self::new_mapped`], or `None` for standard host-only pinned buffers.
        #[inline]
        pub fn device_ptr(&self) -> Option<*mut c_void> {
            self.inner.device_ptr()
        }

        /// Raw 64-bit GPU-visible device virtual address when allocated via [`Self::new_mapped`],
        /// or `None` for standard host-only pinned buffers.
        #[inline]
        pub fn device_addr(&self) -> Option<u64> {
            self.inner.device_ptr().map(|p| p as usize as u64)
        }

        /// Allocated capacity in bytes (multiple of [`crate::HIP_BUFFER_ALIGN`]).
        #[inline]
        pub fn byte_len(&self) -> usize {
            self.inner.byte_len()
        }

        /// Requested logical byte length (`<= byte_len()`).
        #[inline]
        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        #[inline]
        pub(crate) fn set_logical_bytes(&mut self, logical_bytes: usize) {
            assert!(logical_bytes <= self.inner.byte_len());
            self.logical_bytes = logical_bytes;
        }

        /// Raw immutable pointer to the pinned host allocation.
        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.inner.as_ptr()
        }

        /// Raw mutable pointer to the pinned host allocation.
        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.inner.as_mut_ptr()
        }

        /// Borrow the first `count` elements of `T` from pinned host memory.
        ///
        /// # Panics
        ///
        /// Panics if `count * size_of::<T>()` exceeds `logical_bytes()` or pointer alignment fails.
        #[inline]
        pub fn as_slice<T: HipPod>(&self, count: usize) -> &[T] {
            let need = count
                .checked_mul(std::mem::size_of::<T>())
                .expect("PinnedHostBuffer slice size overflow");
            assert!(
                need <= self.logical_bytes,
                "PinnedHostBuffer::as_slice out of bounds ({need} > {})",
                self.logical_bytes
            );
            let ptr = self.inner.as_ptr();
            assert!(
                (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
                "PinnedHostBuffer pointer not aligned for T"
            );
            // SAFETY: `ptr` is non-null, aligned, zero-initialized on creation, and valid for
            // `self.byte_len()` bytes; `HipPod` accepts any bit pattern.
            unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), count) }
        }

        /// Mutably borrow the first `count` elements of `T` in pinned host memory.
        ///
        /// # Panics
        ///
        /// Panics if `count * size_of::<T>()` exceeds `logical_bytes()` or pointer alignment fails.
        #[inline]
        pub fn as_mut_slice<T: HipPod>(&mut self, count: usize) -> &mut [T] {
            let need = count
                .checked_mul(std::mem::size_of::<T>())
                .expect("PinnedHostBuffer slice size overflow");
            assert!(
                need <= self.logical_bytes,
                "PinnedHostBuffer::as_mut_slice out of bounds ({need} > {})",
                self.logical_bytes
            );
            let ptr = self.inner.as_mut_ptr();
            assert!(
                (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
                "PinnedHostBuffer pointer not aligned for T"
            );
            // SAFETY: Exclusive `&mut self` guarantees no concurrent host or DMA alias.
            unsafe { std::slice::from_raw_parts_mut(ptr.cast::<T>(), count) }
        }

        /// Copy `data` into the prefix of this pinned buffer after checking bounds and alignment.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `data` exceeds `logical_bytes()` or alignment fails.
        #[inline]
        pub fn write_slice<T: HipPod>(&mut self, data: &[T]) -> Result<(), HipError> {
            let need = data
                .len()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "PinnedHostBuffer::write_slice byte length overflow".into(),
                })?;
            if need > self.logical_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "PinnedHostBuffer::write_slice out of bounds ({need} > {})",
                        self.logical_bytes
                    ),
                });
            }
            if !(self.inner.as_mut_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
                return Err(HipError::InvalidArgument {
                    message: "PinnedHostBuffer pointer not aligned for T".into(),
                });
            }
            if !data.is_empty() {
                self.as_mut_slice::<T>(data.len()).copy_from_slice(data);
            }
            Ok(())
        }
    }
}

#[cfg(not(all(any(target_os = "windows", target_os = "linux"), not(miri))))]
mod imp {
    use super::HipPod;
    use crate::{HipContext, HipError};
    use std::ffi::c_void;

    /// Cross-platform fallback stub for [`HipBuffer`] on targets without HIP.
    pub struct HipBuffer {
        byte_len: usize,
        logical_bytes: usize,
    }

    impl HipBuffer {
        /// Raw 64-bit device address (`0` on stub targets).
        #[inline]
        pub fn device_addr(&self) -> u64 {
            0
        }

        /// Allocated capacity in bytes.
        #[inline]
        pub fn byte_len(&self) -> usize {
            self.byte_len
        }

        /// Requested logical byte length.
        #[inline]
        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        #[inline]
        pub(crate) fn set_logical_bytes(&mut self, logical_bytes: usize) {
            assert!(logical_bytes <= self.byte_len);
            self.logical_bytes = logical_bytes;
        }

        /// Host-to-device copy is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn copy_from_host<T: HipPod>(&mut self, _data: &[T]) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Device-to-host copy is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn copy_to_host<T: HipPod>(&self, _dst: &mut [T]) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Pinned host-to-device copy is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn copy_from_pinned(
            &mut self,
            _src: &PinnedHostBuffer,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Pinned device-to-host copy is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn copy_to_pinned(
            &self,
            _dst: &mut PinnedHostBuffer,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Device zero-fill is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn zero_fill(&mut self) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }
    }

    /// Cross-platform fallback stub for [`PinnedHostBuffer`] on targets without HIP.
    pub struct PinnedHostBuffer {
        buf: Vec<u8>,
        logical_bytes: usize,
    }

    impl PinnedHostBuffer {
        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn new_mapped(_ctx: &HipContext, _min_bytes: usize) -> Result<Self, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn new_mapped_elements<T: Copy>(
            _ctx: &HipContext,
            _len: usize,
        ) -> Result<Self, HipError> {
            Err(HipError::Unavailable)
        }

        /// Return `false` on targets without HIP.
        #[inline]
        pub fn is_mapped(&self) -> bool {
            false
        }

        /// Return `None` on targets without HIP.
        #[inline]
        pub fn device_ptr(&self) -> Option<*mut c_void> {
            None
        }

        /// Return `None` on targets without HIP.
        #[inline]
        pub fn device_addr(&self) -> Option<u64> {
            None
        }

        /// Capacity in bytes.
        #[inline]
        pub fn byte_len(&self) -> usize {
            self.buf.len()
        }

        /// Logical byte length.
        #[inline]
        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        #[inline]
        pub(crate) fn set_logical_bytes(&mut self, logical_bytes: usize) {
            assert!(logical_bytes <= self.buf.len());
            self.logical_bytes = logical_bytes;
        }

        /// Raw immutable pointer.
        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.buf.as_ptr()
        }

        /// Raw mutable pointer.
        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.buf.as_mut_ptr()
        }

        /// View the logical prefix as plain data. Unavailable on targets without HIP.
        #[inline]
        pub fn as_slice<T: HipPod>(&self, _count: usize) -> &[T] {
            unreachable!("PinnedHostBuffer cannot be allocated without HIP")
        }

        /// Mutably view the logical prefix as plain data. Unavailable on targets without HIP.
        #[inline]
        pub fn as_mut_slice<T: HipPod>(&mut self, _count: usize) -> &mut [T] {
            unreachable!("PinnedHostBuffer cannot be allocated without HIP")
        }

        /// Copy `data` into the prefix. Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        #[inline]
        pub fn write_slice<T: HipPod>(&mut self, _data: &[T]) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }
    }
}

pub use imp::{HipBuffer, PinnedHostBuffer};
