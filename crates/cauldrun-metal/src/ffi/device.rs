use super::counters::RawCounterPool;
use super::io::{
    RawIoFileHandle, RawIoQueue, create_io_queue as ffi_create_io_queue,
    open_io_file as ffi_open_io_file, supports_io_command_queue as ffi_supports_io_command_queue,
};
use super::objc::{
    AutoreleasePool, Id, MTL_COMMAND_BUFFER_STATUS_ERROR, MTL_GPU_FAMILY_APPLE_7,
    MTL_GPU_FAMILY_APPLE_9, MTLCreateSystemDefaultDevice, Sel, dispatch_queue_create,
    dispatch_release, hot_sel, msg_bool, msg_id, msg_ptr, msg_u64, msg_usize, msg_void,
    nserror_description, nsstring, nsstring_to_string, objc_getClass, objc_msgSend, objc_release,
    os_build_version, responds_to_selector, sel, wait_command_buffer_cooperative,
};
use super::resources::{RawEvent, RawSharedBuffer, RawSharedEvent};
use crate::{MetalError, MetalQueueKind};
use std::path::Path;
use std::sync::Arc;

pub(crate) struct DeviceInfo {
    pub(crate) name: String,
    pub(crate) os_build: String,
    pub(crate) unified_memory: bool,
    pub(crate) recommended_max_working_set_bytes: u64,
    pub(crate) max_threadgroup_memory_bytes: usize,
    pub(crate) supports_fp16_wmma: bool,
    pub(crate) supports_bf16_wmma: bool,
    pub(crate) supports_timestamp_counter_sampling: bool,
}

/// Retained `MTLDevice` paired with dedicated `interactive_queue` and `batch_queue`
/// `MTLCommandQueue` handles, shared event listener, and timestamp counter sample pool.
pub(crate) struct RawDevice {
    pub(super) device: Id,
    pub(super) interactive_queue: Id,
    pub(super) batch_queue: Id,
    pub(super) shared_event_listener: Id,
    pub(super) counter_pool: Option<Arc<RawCounterPool>>,
}

// SAFETY: `MTLDevice`, `MTLCommandQueue`, `MTLSharedEventListener`, and `RawCounterPool` are
// documented thread-safe in Apple Metal.
unsafe impl Send for RawDevice {}
unsafe impl Sync for RawDevice {}

impl Drop for RawDevice {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();

        // Drop counter pool before releasing `device`.
        let _ = self.counter_pool.take();

        // SAFETY: All non-null handles are `+1` retained Objective-C / Metal objects.
        unsafe {
            objc_release(self.shared_event_listener);
            objc_release(self.batch_queue);
            objc_release(self.interactive_queue);
            objc_release(self.device);
        }
    }
}

fn create_shared_event_listener() -> Id {
    // SAFETY: Probes `MTLSharedEventListener` class and constructs one shared listener backed
    // by a dedicated serial GCD queue for zero-spin `MTLSharedEvent` notifications.
    unsafe {
        let cls = objc_getClass(c"MTLSharedEventListener".as_ptr());
        if cls.is_null() {
            return std::ptr::null_mut();
        }

        let allocd = msg_id(cls, sel(b"alloc\0"));
        if allocd.is_null() {
            return std::ptr::null_mut();
        }

        let sel_init_q = sel(b"initWithDispatchQueue:\0");
        let queue = dispatch_queue_create(
            c"com.witchcraft.cauldrun.metal.shared-event".as_ptr(),
            std::ptr::null_mut(),
        );

        if !queue.is_null() && responds_to_selector(allocd, sel_init_q) {
            let fn_init_q: unsafe extern "C" fn(Id, Sel, *mut std::ffi::c_void) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let listener = fn_init_q(allocd, sel_init_q, queue);
            // `MTLSharedEventListener` retains `queue`; release our local creation reference.
            dispatch_release(queue);
            return listener;
        }

        if !queue.is_null() {
            dispatch_release(queue);
        }

        msg_id(allocd, sel(b"init\0"))
    }
}

fn set_queue_label(queue: Id, label: &str) {
    // SAFETY: Best-effort optional `setLabel:` within caller's `AutoreleasePool`.
    unsafe {
        let sel_set_label = sel(b"setLabel:\0");
        if responds_to_selector(queue, sel_set_label)
            && let Ok(ns) = nsstring(label)
        {
            let fn_set: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc_msgSend as *const ());
            fn_set(queue, sel_set_label, ns);
        }
    }
}

impl RawDevice {
    #[inline]
    pub(super) fn queue_for(&self, kind: MetalQueueKind) -> Id {
        match kind {
            MetalQueueKind::Interactive => self.interactive_queue,
            MetalQueueKind::Batch => self.batch_queue,
        }
    }

    pub(crate) fn system_default() -> Option<(Self, DeviceInfo)> {
        let _pool = AutoreleasePool::push();

        // SAFETY: Calls `Metal.framework`'s C entry point returning `+1` `id<MTLDevice>` or null.
        let device = unsafe { MTLCreateSystemDefaultDevice() };
        if device.is_null() {
            return None;
        }

        // SAFETY: `-[MTLDevice newCommandQueue]` returns `+1` `id<MTLCommandQueue>` or null.
        let sel_new_queue = unsafe { sel(b"newCommandQueue\0") };
        let interactive_queue = unsafe { msg_id(device, sel_new_queue) };
        if interactive_queue.is_null() {
            unsafe { objc_release(device) };
            return None;
        }

        // SAFETY: `-[MTLDevice newCommandQueue]` returns `+1` `id<MTLCommandQueue>` or null.
        let batch_queue = unsafe { msg_id(device, sel_new_queue) };
        if batch_queue.is_null() {
            // SAFETY: Releases both owned `+1` handles before returning `None`.
            unsafe {
                objc_release(interactive_queue);
                objc_release(device);
            }
            return None;
        }

        set_queue_label(interactive_queue, "cauldrun.interactive");
        set_queue_label(batch_queue, "cauldrun.batch");

        let shared_event_listener = create_shared_event_listener();
        let counter_pool = RawCounterPool::try_new(device);
        let supports_timestamp_counter_sampling = counter_pool.is_some();

        // SAFETY: Standard read-only `MTLDevice` property selectors, guarded with
        // `respondsToSelector:` for optional/versioned properties so missing selectors
        // never throw an Objective-C `NSInvalidArgumentException`.
        let (
            name,
            unified_memory,
            recommended_max_working_set_bytes,
            max_threadgroup_memory_bytes,
            supports_fp16_wmma,
            supports_bf16_wmma,
        ) = unsafe {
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

            let sel_family = hot_sel().supports_family;
            let (fp16_wmma, bf16_wmma) = if responds_to_selector(device, sel_family) {
                let fn_supports: unsafe extern "C" fn(Id, Sel, isize) -> i8 =
                    std::mem::transmute(objc_msgSend as *const ());
                let has_apple7 = fn_supports(device, sel_family, MTL_GPU_FAMILY_APPLE_7) != 0;
                let has_apple9 = fn_supports(device, sel_family, MTL_GPU_FAMILY_APPLE_9) != 0;
                (has_apple7 || unified_memory, has_apple9)
            } else {
                (unified_memory, false)
            };

            (
                nsstring_to_string(name_ns),
                unified_memory,
                msg_u64(device, sel(b"recommendedMaxWorkingSetSize\0")),
                max_tg_mem,
                fp16_wmma,
                bf16_wmma,
            )
        };

        let os_build = os_build_version();

        Some((
            Self {
                device,
                interactive_queue,
                batch_queue,
                shared_event_listener,
                counter_pool,
            },
            DeviceInfo {
                name,
                os_build,
                unified_memory,
                recommended_max_working_set_bytes,
                max_threadgroup_memory_bytes,
                supports_fp16_wmma,
                supports_bf16_wmma,
                supports_timestamp_counter_sampling,
            },
        ))
    }

    pub(crate) fn alloc_buffer_with_options(
        &self,
        aligned_bytes: usize,
        resource_options: usize,
        is_private: bool,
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
                resource_options,
            )
        };
        if raw.is_null() {
            return Err(MetalError::AllocationFailed {
                bytes: aligned_bytes,
            });
        }

        let ptr = if is_private {
            std::ptr::null_mut()
        } else {
            // SAFETY: `-[MTLBuffer contents]` returns the shared CPU pointer for `StorageModeShared`.
            let p = unsafe { msg_ptr(raw, s.contents) }.cast::<u8>();
            if p.is_null() || !(p as usize).is_multiple_of(cauldrun_core::LANE_ALIGN) {
                unsafe { objc_release(raw) };
                return Err(MetalError::AllocationFailed {
                    bytes: aligned_bytes,
                });
            }

            // SAFETY: Freshly allocated exclusively owned `aligned_bytes` region; zero-initialize
            // full page capacity so every `MetalPod` borrow observes initialized memory.
            unsafe { p.write_bytes(0, aligned_bytes) };
            p
        };

        Ok(RawSharedBuffer {
            raw,
            ptr,
            byte_len: aligned_bytes,
            is_private,
        })
    }

    pub(crate) fn create_event(&self) -> Result<RawEvent, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();

        // SAFETY: Probes optional `newEvent` selector before sending.
        if !unsafe { responds_to_selector(self.device, s.new_event) } {
            return Err(MetalError::Unavailable);
        }

        // SAFETY: `-[MTLDevice newEvent]` returns a `+1` retained `id<MTLEvent>` or null.
        let raw = unsafe { msg_id(self.device, s.new_event) };
        if raw.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "MTLDevice::newEvent returned null".into(),
            });
        }

        Ok(RawEvent { raw })
    }

    pub(crate) fn create_shared_event(&self) -> Result<RawSharedEvent, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();

        // SAFETY: Probes optional `newSharedEvent` selector before sending.
        if !unsafe { responds_to_selector(self.device, s.new_shared_event) } {
            return Err(MetalError::Unavailable);
        }

        // SAFETY: `-[MTLDevice newSharedEvent]` returns a `+1` retained `id<MTLSharedEvent>` or null.
        let raw = unsafe { msg_id(self.device, s.new_shared_event) };
        if raw.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "MTLDevice::newSharedEvent returned null".into(),
            });
        }

        let listener = if self.shared_event_listener.is_null() {
            std::ptr::null_mut()
        } else {
            // SAFETY: Retains `+1` reference to the shared listener owned by `RawDevice`.
            unsafe { msg_id(self.shared_event_listener, s.retain) }
        };

        Ok(RawSharedEvent { raw, listener })
    }

    #[inline]
    pub(crate) fn supports_io_command_queue(&self) -> bool {
        ffi_supports_io_command_queue(self.device)
    }

    pub(crate) fn create_io_queue(&self, raw_priority: isize) -> Result<RawIoQueue, MetalError> {
        ffi_create_io_queue(self.device, raw_priority)
    }

    pub(crate) fn open_io_file(&self, path: &Path) -> Result<RawIoFileHandle, MetalError> {
        ffi_open_io_file(self.device, path)
    }

    pub(crate) fn blit_copy_buffer(
        &self,
        src: &RawSharedBuffer,
        src_offset: usize,
        dst: &RawSharedBuffer,
        dst_offset: usize,
        byte_len: usize,
    ) -> Result<(), MetalError> {
        if byte_len == 0 {
            return Ok(());
        }

        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let queue_kind = MetalQueueKind::from_priority(
            cauldrun_core::accelerator::device_scheduler().priority(),
        );

        // SAFETY: Allocates an autoreleased command buffer and blit encoder within `_pool`.
        let cmd = unsafe { msg_id(self.queue_for(queue_kind), s.cmd_buf_unretained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer for blit copy".into(),
            });
        }

        let blit = unsafe { msg_id(cmd, s.blit_encoder) };
        if blit.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to create MTLBlitCommandEncoder".into(),
            });
        }

        // SAFETY: `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:` takes
        // `(Id, Sel, Id, usize, Id, usize, usize)`; bounds are validated by caller.
        let status = unsafe {
            let fn_copy: unsafe extern "C" fn(Id, Sel, Id, usize, Id, usize, usize) =
                std::mem::transmute(objc_msgSend as *const ());
            fn_copy(
                blit,
                s.copy_from_buffer,
                src.raw,
                src_offset,
                dst.raw,
                dst_offset,
                byte_len,
            );
            msg_void(blit, s.end_encoding);
            msg_void(cmd, s.commit);
            wait_command_buffer_cooperative(cmd);
            msg_usize(cmd, s.status)
        };

        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        Ok(())
    }
}
