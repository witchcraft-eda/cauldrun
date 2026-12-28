use super::objc::{
    AutoreleasePool, Id, MTL_RESOURCE_STORAGE_MODE_SHARED, MTLCreateSystemDefaultDevice, Sel,
    hot_sel, msg_bool, msg_id, msg_ptr, msg_u64, msg_usize, nsstring_to_string, objc_msgSend,
    objc_release, os_build_version, responds_to_selector, sel,
};
use super::resources::RawSharedBuffer;
use crate::MetalError;

pub(crate) struct DeviceInfo {
    pub(crate) name: String,
    pub(crate) os_build: String,
    pub(crate) unified_memory: bool,
    pub(crate) recommended_max_working_set_bytes: u64,
    pub(crate) max_threadgroup_memory_bytes: usize,
}

/// Retained `MTLDevice` and `MTLCommandQueue` pair.
pub(crate) struct RawDevice {
    pub(super) device: Id,
    pub(super) queue: Id,
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are documented thread-safe in Apple Metal.
unsafe impl Send for RawDevice {}
unsafe impl Sync for RawDevice {}

impl Drop for RawDevice {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: Both `queue` and `device` are `+1` retained Metal objects.
        unsafe {
            objc_release(self.queue);
            objc_release(self.device);
        }
    }
}

impl RawDevice {
    pub(crate) fn system_default() -> Option<(Self, DeviceInfo)> {
        let _pool = AutoreleasePool::push();
        // SAFETY: Calls `Metal.framework`'s C entry point returning `+1` `id<MTLDevice>` or null.
        let device = unsafe { MTLCreateSystemDefaultDevice() };
        if device.is_null() {
            return None;
        }

        // SAFETY: `-[MTLDevice newCommandQueue]` returns `+1` `id<MTLCommandQueue>` or null.
        let queue = unsafe { msg_id(device, sel(b"newCommandQueue\0")) };
        if queue.is_null() {
            unsafe { objc_release(device) };
            return None;
        }

        // SAFETY: Standard read-only `MTLDevice` property selectors, guarded with
        // `respondsToSelector:` for optional/versioned properties so missing selectors
        // never throw an Objective-C `NSInvalidArgumentException`.
        let (name, unified_memory, recommended_max_working_set_bytes, max_threadgroup_memory_bytes) = unsafe {
            let name_ns = msg_id(device, sel(b"name\0"));
            let sel_uma = sel(b"hasUnifiedMemory\0");
            let unified_memory = if responds_to_selector(device, sel_uma) {
                msg_bool(device, sel_uma)
            } else {
                false
            };
            let sel_tg_mem = sel(b"maxThreadgroupMemoryLength\0");
            let max_tg_mem = if responds_to_selector(device, sel_tg_mem) {
                msg_usize(device, sel_tg_mem)
            } else {
                32 * 1024
            };

            (
                nsstring_to_string(name_ns),
                unified_memory,
                msg_u64(device, sel(b"recommendedMaxWorkingSetSize\0")),
                max_tg_mem,
            )
        };

        let os_build = os_build_version();

        Some((
            Self { device, queue },
            DeviceInfo {
                name,
                os_build,
                unified_memory,
                recommended_max_working_set_bytes,
                max_threadgroup_memory_bytes,
            },
        ))
    }

    pub(crate) fn alloc_shared_buffer(
        &self,
        aligned_bytes: usize,
    ) -> Result<RawSharedBuffer, MetalError> {
        let _pool = AutoreleasePool::push();
        if aligned_bytes > isize::MAX as usize {
            return Err(MetalError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }

        let s = hot_sel();
        // SAFETY: `-[MTLDevice newBufferWithLength:options:]` signature is `(Id, Sel, usize, usize) -> Id`.
        let new_buf: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        let raw = unsafe {
            new_buf(
                self.device,
                s.new_buffer_with_length_options,
                aligned_bytes,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if raw.is_null() {
            return Err(MetalError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }

        // SAFETY: `-[MTLBuffer contents]` returns the shared CPU pointer for `StorageModeShared`.
        let ptr = unsafe { msg_ptr(raw, s.contents) }.cast::<u8>();
        if ptr.is_null() || !(ptr as usize).is_multiple_of(cauldrun_core::LANE_ALIGN) {
            unsafe { objc_release(raw) };
            return Err(MetalError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }

        // SAFETY: Freshly allocated exclusively owned `aligned_bytes` region; zero-initialize
        // full page capacity so every `MetalPod` borrow observes initialized memory.
        unsafe { ptr.write_bytes(0, aligned_bytes) };

        Ok(RawSharedBuffer {
            raw,
            ptr,
            byte_len: aligned_bytes,
        })
    }
}
