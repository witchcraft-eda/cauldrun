use super::abi::{
    HIP_HOST_MALLOC_DEFAULT, HIP_HOST_MALLOC_MAPPED, HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS,
};
use super::symbols::HipSymbols;
use crate::HipError;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

// ---- RAII Device Buffer (`hipMalloc`) ----

pub(crate) struct RawDeviceBuffer {
    syms: Arc<HipSymbols>,
    device_id: i32,
    ptr: *mut c_void,
    byte_len: usize,
}

// SAFETY: `RawDeviceBuffer` uniquely owns a `hipMalloc` device allocation; CPU Rust aliasing
// rules (`&` / `&mut`) serialize mutations across threads.
unsafe impl Send for RawDeviceBuffer {}
unsafe impl Sync for RawDeviceBuffer {}

impl RawDeviceBuffer {
    pub(crate) fn alloc(
        syms: &Arc<HipSymbols>,
        device_id: i32,
        aligned_bytes: usize,
    ) -> Result<Self, HipError> {
        syms.ensure_device(device_id)?;
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Valid out-pointer and non-zero `aligned_bytes`.
        let rc = unsafe { (syms.hip_malloc)(&mut dev_ptr, aligned_bytes) };
        if rc != HIP_SUCCESS || dev_ptr.is_null() {
            return Err(HipError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }
        // Zero-initialize device buffer so reads are deterministic and well-defined.
        // SAFETY: `dev_ptr` is uniquely owned and valid for `aligned_bytes` bytes.
        let zrc = unsafe { (syms.hip_memset)(dev_ptr, 0, aligned_bytes) };
        if zrc != HIP_SUCCESS {
            // SAFETY: Release allocation on failure.
            unsafe {
                let _ = (syms.hip_free)(dev_ptr);
            }
            return Err(HipError::ExecutionFailed {
                message: format!("hipMemset zero-init failed: {}", syms.error_string(zrc)),
            });
        }
        // `hipMemset` is asynchronous on stream 0, and `hipStreamNonBlocking` flights do not
        // implicitly wait on stream 0. Synchronize stream 0 before handing out `dev_ptr`.
        // SAFETY: Synchronizes only the legacy null stream on the active device.
        let sync_rc = unsafe { (syms.hip_stream_synchronize)(ptr::null_mut()) };
        if sync_rc != HIP_SUCCESS {
            // SAFETY: Release allocation on failure.
            unsafe {
                let _ = (syms.hip_free)(dev_ptr);
            }
            return Err(HipError::ExecutionFailed {
                message: format!(
                    "hipStreamSynchronize(0) after hipMemset failed: {}",
                    syms.error_string(sync_rc)
                ),
            });
        }
        Ok(Self {
            syms: Arc::clone(syms),
            device_id,
            ptr: dev_ptr,
            byte_len: aligned_bytes,
        })
    }

    #[inline]
    pub(crate) fn device_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub(crate) fn device_id(&self) -> i32 {
        self.device_id
    }

    pub(crate) fn copy_from_host(&mut self, src: &[u8]) -> Result<(), HipError> {
        if src.is_empty() {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `src` is valid for `src.len() <= self.byte_len` bytes, and `&mut self`
        // guarantees exclusive access to the destination device allocation.
        let rc = unsafe {
            (self.syms.hip_memcpy)(
                self.ptr,
                src.as_ptr().cast(),
                src.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        self.syms.check("hipMemcpy(H2D)", rc)?;
        // Small H2D `hipMemcpy` calls may return asynchronously after staging on stream 0;
        // synchronize stream 0 so non-blocking `HipFlight` streams immediately observe data.
        // SAFETY: Synchronizes only the legacy null stream on the active device.
        let sync_rc = unsafe { (self.syms.hip_stream_synchronize)(ptr::null_mut()) };
        self.syms.check("hipStreamSynchronize(0)", sync_rc)
    }

    pub(crate) fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), HipError> {
        if dst.is_empty() {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `dst` is uniquely writable for `dst.len() <= self.byte_len` bytes.
        let rc = unsafe {
            (self.syms.hip_memcpy)(
                dst.as_mut_ptr().cast(),
                self.ptr.cast_const(),
                dst.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        self.syms.check("hipMemcpy(D2H)", rc)
    }

    pub(crate) fn zero_fill(&mut self, bytes: usize) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `bytes <= self.byte_len` and `&mut self` guarantees exclusivity.
        let rc = unsafe { (self.syms.hip_memset)(self.ptr, 0, bytes) };
        self.syms.check("hipMemset", rc)?;
        // SAFETY: Ensure stream-0 memset completes before any non-blocking flight reads `self`.
        let sync_rc = unsafe { (self.syms.hip_stream_synchronize)(ptr::null_mut()) };
        self.syms.check("hipStreamSynchronize(0)", sync_rc)
    }
}

impl Drop for RawDeviceBuffer {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        // SAFETY: `self.ptr` was allocated by `hipMalloc` and is uniquely owned here.
        unsafe {
            let _ = (self.syms.hip_free)(self.ptr);
        }
    }
}

// ---- RAII Pinned Host Buffer (`hipHostMalloc`) ----

pub(crate) struct RawPinnedBuffer {
    syms: Arc<HipSymbols>,
    device_id: i32,
    ptr: *mut u8,
    device_ptr: *mut c_void,
    byte_len: usize,
}

// SAFETY: `RawPinnedBuffer` uniquely owns a page-locked host allocation accessed under Rust's
// `&` / `&mut` aliasing rules; any mapped GPU alias `device_ptr` is immutable for the buffer's
// lifetime and synchronized across host/device boundaries by HIP stream/event barriers.
unsafe impl Send for RawPinnedBuffer {}
unsafe impl Sync for RawPinnedBuffer {}

impl RawPinnedBuffer {
    pub(crate) fn alloc(
        syms: &Arc<HipSymbols>,
        device_id: i32,
        aligned_bytes: usize,
    ) -> Result<Self, HipError> {
        syms.ensure_device(device_id)?;
        let mut host_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Valid out-pointer and non-zero `aligned_bytes`.
        let rc = unsafe {
            (syms.hip_host_malloc)(&mut host_ptr, aligned_bytes, HIP_HOST_MALLOC_DEFAULT)
        };
        if rc != HIP_SUCCESS || host_ptr.is_null() {
            return Err(HipError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }
        let ptr_u8 = host_ptr.cast::<u8>();
        // SAFETY: Newly allocated exclusive pinned host buffer of `aligned_bytes` bytes;
        // zero-initialize so every `HipPod` view observes initialized memory.
        unsafe { ptr_u8.write_bytes(0, aligned_bytes) };
        Ok(Self {
            syms: Arc::clone(syms),
            device_id,
            ptr: ptr_u8,
            device_ptr: ptr::null_mut(),
            byte_len: aligned_bytes,
        })
    }

    pub(crate) fn alloc_mapped(
        syms: &Arc<HipSymbols>,
        device_id: i32,
        aligned_bytes: usize,
    ) -> Result<Self, HipError> {
        let get_dev_ptr = syms
            .hip_host_get_device_pointer
            .ok_or(HipError::Unavailable)?;
        syms.ensure_device(device_id)?;
        let mut host_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Valid out-pointer, non-zero `aligned_bytes`, and `hipHostMallocMapped`.
        let rc =
            unsafe { (syms.hip_host_malloc)(&mut host_ptr, aligned_bytes, HIP_HOST_MALLOC_MAPPED) };
        if rc != HIP_SUCCESS || host_ptr.is_null() {
            return Err(HipError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `host_ptr` was just allocated with `HIP_HOST_MALLOC_MAPPED` on `device_id`,
        // and `flags == 0` per HIP C ABI.
        let drc = unsafe { get_dev_ptr(&mut dev_ptr, host_ptr, 0) };
        if drc != HIP_SUCCESS || dev_ptr.is_null() {
            // SAFETY: Release pinned host allocation on mapping failure.
            unsafe {
                let _ = (syms.hip_host_free)(host_ptr);
            }
            return Err(HipError::ExecutionFailed {
                message: format!(
                    "hipHostGetDevicePointer failed: {} (code {drc})",
                    syms.error_string(drc)
                ),
            });
        }
        let ptr_u8 = host_ptr.cast::<u8>();
        // SAFETY: Newly allocated exclusive mapped host buffer of `aligned_bytes` bytes;
        // zero-initialize so every `HipPod` view observes initialized memory.
        unsafe { ptr_u8.write_bytes(0, aligned_bytes) };
        Ok(Self {
            syms: Arc::clone(syms),
            device_id,
            ptr: ptr_u8,
            device_ptr: dev_ptr,
            byte_len: aligned_bytes,
        })
    }

    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub(crate) fn is_mapped(&self) -> bool {
        !self.device_ptr.is_null()
    }

    #[inline]
    pub(crate) fn device_ptr(&self) -> Option<*mut c_void> {
        if self.device_ptr.is_null() {
            None
        } else {
            Some(self.device_ptr)
        }
    }
}

impl Drop for RawPinnedBuffer {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        // SAFETY: `self.ptr` was allocated by `hipHostMalloc` and is uniquely owned here.
        unsafe {
            let _ = (self.syms.hip_host_free)(self.ptr.cast());
        }
    }
}
