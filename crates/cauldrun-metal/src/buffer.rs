//! Typed zero-copy Unified-Memory [`SharedMetalBuffer`], [`MetalPod`] plain-data trait,
//! and compute buffer/bytes binding descriptors.
#![deny(unsafe_op_in_unsafe_fn)]

/// Buffer binding argument for a single Metal compute dispatch.
#[derive(Clone, Copy)]
pub struct MetalBufferBinding<'a> {
    /// Argument index in the Metal kernel signature.
    pub index: usize,
    /// Shared storage bound for this dispatch.
    pub buffer: &'a SharedMetalBuffer,
    /// Byte offset to the start of the bound region.
    pub offset: usize,
}

impl<'a> MetalBufferBinding<'a> {
    /// Bind the entire argument at the given kernel index.
    #[inline]
    pub const fn new(index: usize, buffer: &'a SharedMetalBuffer) -> Self {
        Self {
            index,
            buffer,
            offset: 0,
        }
    }

    /// Bind a region beginning at a byte offset from the buffer base.
    #[inline]
    pub const fn with_offset(index: usize, buffer: &'a SharedMetalBuffer, offset: usize) -> Self {
        Self {
            index,
            buffer,
            offset,
        }
    }
}

/// Plain data that can be read from and written to shared Metal storage.
///
/// # Safety
/// Every bit pattern must be valid, every byte must be initialized (no padding),
/// and the type must contain no references, pointers or interior mutability.
/// Structs must have a stable layout and fields satisfying these same requirements.
///
/// ```compile_fail
/// use cauldrun_metal::MetalBytesBinding;
/// #[derive(Clone, Copy)]
/// #[repr(C)]
/// struct Padded(u8, u32);
/// let _ = MetalBytesBinding::from_pod(0, &Padded(1, 2));
/// ```
/// ```compile_fail
/// use cauldrun_metal::SharedMetalBuffer;
/// fn read(buf: &SharedMetalBuffer) {
///     let _ = buf.as_slice::<std::num::NonZeroU32>(1);
/// }
/// ```
/// ```compile_fail
/// use cauldrun_metal::SharedMetalBuffer;
/// fn write(buf: &mut SharedMetalBuffer) {
///     let _ = buf.as_mut_slice::<bool>(1);
/// }
/// ```
pub unsafe trait MetalPod: Copy + 'static {}

macro_rules! metal_scalars {
    ($($t:ty),*) => {$(
        // SAFETY: Primitive integers and floats have no padding or invalid bit patterns.
        unsafe impl MetalPod for $t {}
    )*};
}
metal_scalars!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);
// SAFETY: Arrays store their elements contiguously with no additional padding.
unsafe impl<T: MetalPod, const N: usize> MetalPod for [T; N] {}

/// Inline constant bytes binding (`setBytes:length:atIndex:`, max `4 KiB` in Metal).
#[derive(Clone, Copy)]
pub struct MetalBytesBinding<'a> {
    /// Argument index in the Metal kernel signature.
    pub index: usize,
    /// Constant data copied into the command encoder.
    pub bytes: &'a [u8],
}

impl<'a> MetalBytesBinding<'a> {
    /// Bind the entire argument at the given kernel index.
    #[inline]
    pub const fn new(index: usize, bytes: &'a [u8]) -> Self {
        Self { index, bytes }
    }

    /// View padding-free plain data as inline constant bytes.
    #[inline]
    pub fn from_pod<T: MetalPod>(index: usize, value: &'a T) -> Self {
        let ptr = (value as *const T).cast::<u8>();
        let len = std::mem::size_of::<T>();
        // SAFETY: `MetalPod` guarantees initialized bytes without padding, and the returned
        // slice lifetime is tied to the shared borrow `value`.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        Self { index, bytes }
    }
}

#[cfg(all(target_vendor = "apple", not(miri)))]
mod imp {
    use super::MetalPod;
    use crate::ffi::RawSharedBuffer;

    /// Page-aligned (`16 KiB`) zero-copy Unified-Memory `MTLBuffer` (`MTLResourceStorageModeShared`).
    pub struct SharedMetalBuffer {
        inner: RawSharedBuffer,
        logical_bytes: usize,
    }

    impl SharedMetalBuffer {
        #[inline]
        pub(crate) fn from_raw(inner: RawSharedBuffer, logical_bytes: usize) -> Self {
            assert!(logical_bytes <= inner.byte_len());
            Self {
                inner,
                logical_bytes,
            }
        }

        #[inline]
        pub(crate) fn raw_buffer(&self) -> &RawSharedBuffer {
            &self.inner
        }

        /// Total page-aligned capacity in bytes (multiple of `16,384`).
        #[inline]
        pub fn byte_len(&self) -> usize {
            self.inner.byte_len()
        }

        /// Requested logical byte length (may be less than `byte_len`).
        #[inline]
        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        #[inline]
        pub(crate) fn set_logical_bytes(&mut self, logical_bytes: usize) {
            assert!(logical_bytes <= self.inner.byte_len());
            self.logical_bytes = logical_bytes;
        }

        /// Raw pointer to the Unified-Memory page-aligned backing storage.
        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.inner.as_ptr()
        }

        /// Mutable raw pointer to the Unified-Memory page-aligned backing storage.
        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.inner.as_mut_ptr()
        }

        /// Borrow the first `count` elements of type `T` directly from Unified Memory (zero copy).
        #[inline]
        pub fn as_slice<T: MetalPod>(&self, count: usize) -> &[T] {
            let need = count
                .checked_mul(std::mem::size_of::<T>())
                .expect("SharedMetalBuffer slice size overflow");
            assert!(
                need <= self.logical_bytes,
                "SharedMetalBuffer::as_slice out of bounds ({need} > {})",
                self.logical_bytes
            );
            let ptr = self.inner.as_ptr();
            assert!(
                (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
                "SharedMetalBuffer pointer not aligned for T"
            );
            // SAFETY: `ptr` is non-null, page-aligned, valid for `self.byte_len()` bytes, and
            // zero-initialized at allocation. `MetalPod` permits every bit pattern.
            unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), count) }
        }

        /// Mutably borrow the first `count` elements of type `T` directly in Unified Memory (zero copy).
        #[inline]
        pub fn as_mut_slice<T: MetalPod>(&mut self, count: usize) -> &mut [T] {
            let need = count
                .checked_mul(std::mem::size_of::<T>())
                .expect("SharedMetalBuffer slice size overflow");
            assert!(
                need <= self.logical_bytes,
                "SharedMetalBuffer::as_mut_slice out of bounds ({need} > {})",
                self.logical_bytes
            );
            let ptr = self.inner.as_mut_ptr();
            assert!(
                (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
                "SharedMetalBuffer pointer not aligned for T"
            );
            // SAFETY: Exclusive `&mut self` guarantees no concurrent CPU or GPU access.
            unsafe { std::slice::from_raw_parts_mut(ptr.cast::<T>(), count) }
        }

        /// Copy `data` into the prefix of this buffer after checking byte capacity and alignment.
        ///
        /// # Errors
        ///
        /// Returns [`crate::MetalError::InvalidArgument`] if `data` exceeds `logical_bytes` or
        /// the buffer pointer is not aligned for `T`.
        #[inline]
        pub fn write_slice<T: MetalPod>(&mut self, data: &[T]) -> Result<(), crate::MetalError> {
            let need = data
                .len()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| crate::MetalError::InvalidArgument {
                    message: "SharedMetalBuffer::write_slice byte length overflow".into(),
                })?;
            if need > self.logical_bytes {
                return Err(crate::MetalError::InvalidArgument {
                    message: format!(
                        "SharedMetalBuffer::write_slice out of bounds ({need} > {})",
                        self.logical_bytes
                    ),
                });
            }
            if !(self.inner.as_mut_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
                return Err(crate::MetalError::InvalidArgument {
                    message: "SharedMetalBuffer pointer not aligned for T".into(),
                });
            }
            if !data.is_empty() {
                self.as_mut_slice::<T>(data.len()).copy_from_slice(data);
            }
            Ok(())
        }
    }
}

#[cfg(not(all(target_vendor = "apple", not(miri))))]
mod imp {
    use super::MetalPod;

    /// Cross-platform fallback stub for [`SharedMetalBuffer`] on non-Apple or Miri targets.
    pub struct SharedMetalBuffer {
        buf: Vec<u8>,
        logical_bytes: usize,
    }

    impl SharedMetalBuffer {
        /// Capacity in bytes, including any page padding.
        #[inline]
        pub fn byte_len(&self) -> usize {
            self.buf.len()
        }

        /// Number of bytes requested by the current owner.
        #[inline]
        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        #[inline]
        pub(crate) fn set_logical_bytes(&mut self, logical_bytes: usize) {
            assert!(logical_bytes <= self.buf.len());
            self.logical_bytes = logical_bytes;
        }

        /// Return a pointer to the start of shared storage.
        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.buf.as_ptr()
        }

        /// Return a mutable pointer to the start of shared storage.
        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.buf.as_mut_ptr()
        }

        /// View the logical prefix as plain data. No buffers can be allocated on this target.
        #[inline]
        pub fn as_slice<T: MetalPod>(&self, _count: usize) -> &[T] {
            unreachable!("SharedMetalBuffer cannot be allocated without Metal")
        }

        /// Borrow the logical prefix mutably. No buffers can be allocated on this target.
        #[inline]
        pub fn as_mut_slice<T: MetalPod>(&mut self, _count: usize) -> &mut [T] {
            unreachable!("SharedMetalBuffer cannot be allocated without Metal")
        }

        /// Copy `data` into the prefix of this buffer. Unavailable on targets without Metal.
        ///
        /// # Errors
        ///
        /// Always returns [`crate::MetalError::Unavailable`].
        #[inline]
        pub fn write_slice<T: MetalPod>(&mut self, _data: &[T]) -> Result<(), crate::MetalError> {
            Err(crate::MetalError::Unavailable)
        }
    }
}

pub use imp::SharedMetalBuffer;
