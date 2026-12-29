use super::objc::{
    AutoreleasePool, Id, MTL_COMMAND_BUFFER_STATUS_COMPLETED, MTL_COMMAND_BUFFER_STATUS_ERROR,
    OwnedId, Sel, hot_sel, msg_bool, msg_id, msg_usize, nserror_description, objc_msgSend,
    objc_release, query_gpu_timestamps, responds_to_selector, sel, wait_command_buffer_cooperative,
};
use crate::MetalError;
use std::time::Instant;

/// Raw GPU and wall-clock timing collected from a completed `MTLCommandBuffer`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RawTiming {
    pub(crate) gpu_start_s: f64,
    pub(crate) gpu_end_s: f64,
    pub(crate) wall_elapsed_us: u64,
}

/// Retained in-flight `MTLCommandBuffer` committed asynchronously.
///
/// Waiting on drop ensures borrowed resources never outlive the GPU execution window even
/// when a caller returns early or unwinds on panic.
pub(crate) struct RawFlight {
    pub(super) cmd: Id,
    pub(super) submitted_at: Instant,
    pub(super) waited: bool,
}

// SAFETY: `MTLCommandBuffer` status queries, `waitUntilCompleted`, and `release` are
// documented thread-safe in Apple Metal.
unsafe impl Send for RawFlight {}
unsafe impl Sync for RawFlight {}

impl RawFlight {
    #[inline]
    pub(crate) fn is_complete(&self) -> bool {
        // SAFETY: `self.cmd` is a `+1` retained committed `MTLCommandBuffer`.
        let status = unsafe { msg_usize(self.cmd, hot_sel().status) };
        status >= MTL_COMMAND_BUFFER_STATUS_COMPLETED
    }

    pub(crate) fn wait(mut self) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        self.waited = true;

        // SAFETY: Blocks cooperatively until the retained committed command buffer completes.
        unsafe { wait_command_buffer_cooperative(self.cmd) };

        let wall_elapsed_us = self
            .submitted_at
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;

        // SAFETY: Queries completion status and optional error/timestamps on completed cmd.
        let status = unsafe { msg_usize(self.cmd, s.status) };
        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            let message = unsafe { nserror_description(msg_id(self.cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(self.cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            wall_elapsed_us,
        })
    }
}

impl Drop for RawFlight {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        if !self.waited {
            // SAFETY: Drains in-flight GPU work before releasing command buffer or allowing
            // caller-borrowed buffers to drop or be mutated.
            unsafe { wait_command_buffer_cooperative(self.cmd) };
            self.waited = true;
        }
        // SAFETY: Releases the `+1` retained `MTLCommandBuffer`.
        unsafe { objc_release(self.cmd) };
    }
}

/// Retained `MTLLibrary` handle released automatically on drop.
pub(crate) struct RawLibrary {
    pub(super) raw: Id,
}

impl Drop for RawLibrary {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: `self.raw` is a `+1` retained `MTLLibrary`.
        unsafe { objc_release(self.raw) };
    }
}

/// Retained `MTLComputePipelineState` handle and queried threadgroup limits.
pub(crate) struct RawPipeline {
    pub(super) raw: Id,
    pub(crate) max_threads_per_threadgroup: usize,
    pub(crate) thread_execution_width: usize,
    pub(crate) supports_indirect_command_buffers: bool,
}

// SAFETY: `MTLComputePipelineState` is thread-safe and immutable after creation.
unsafe impl Send for RawPipeline {}
unsafe impl Sync for RawPipeline {}

impl RawPipeline {
    pub(super) unsafe fn from_owned_pso(pso: OwnedId) -> Self {
        let raw = pso.into_raw();
        // SAFETY: Queries read-only properties on `MTLComputePipelineState`.
        let (
            max_threads_per_threadgroup,
            thread_execution_width,
            supports_indirect_command_buffers,
        ) = unsafe {
            let sel_icb = sel(b"supportIndirectCommandBuffers\0");
            let icb = if responds_to_selector(raw, sel_icb) {
                msg_bool(raw, sel_icb)
            } else {
                false
            };

            (
                msg_usize(raw, sel(b"maxTotalThreadsPerThreadgroup\0")),
                msg_usize(raw, sel(b"threadExecutionWidth\0")),
                icb,
            )
        };

        Self {
            raw,
            max_threads_per_threadgroup,
            thread_execution_width,
            supports_indirect_command_buffers,
        }
    }
}

/// Retained `MTLIndirectCommandBuffer` pre-encoded with a fixed sequence of compute passes
/// for minimal-host-overhead GPU graph replay (`executeCommandsInBuffer:withRange:`).
pub(crate) struct RawIndirectGraph {
    pub(super) icb: Id,
    pub(super) command_count: usize,
    pub(super) used_buffers: Vec<Id>,
}

// SAFETY: `MTLIndirectCommandBuffer` is immutable once pre-encoded and safe to replay from
// any thread via `MTLComputeCommandEncoder::executeCommandsInBuffer:withRange:`; `used_buffers`
// pointers are kept alive for the `'a` borrow lifetime of the enclosing `MetalComputeGraph<'a>`.
unsafe impl Send for RawIndirectGraph {}
unsafe impl Sync for RawIndirectGraph {}

impl Drop for RawIndirectGraph {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: Releases the `+1` retained `MTLIndirectCommandBuffer`.
        unsafe { objc_release(self.icb) };
    }
}

impl Drop for RawPipeline {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: `self.raw` is a `+1` retained `MTLComputePipelineState`.
        unsafe { objc_release(self.raw) };
    }
}

/// Retained `MTLEvent` handle for cross-command-buffer GPU synchronization.
pub(crate) struct RawEvent {
    pub(super) raw: Id,
}

// SAFETY: `MTLEvent` is thread-safe for signaling and waiting across Metal command buffers.
unsafe impl Send for RawEvent {}
unsafe impl Sync for RawEvent {}

impl Drop for RawEvent {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: Releases the `+1` retained `MTLEvent`.
        unsafe { objc_release(self.raw) };
    }
}

/// Retained `MTLBuffer` (`StorageModeShared` or `StorageModePrivate`) handle and optional
/// Unified-Memory CPU pointer (`null` for `StorageModePrivate`).
pub(crate) struct RawSharedBuffer {
    pub(super) raw: Id,
    pub(super) ptr: *mut u8,
    pub(super) byte_len: usize,
    pub(super) is_private: bool,
}

// SAFETY: `RawSharedBuffer` owns a unique retained `MTLBuffer` whose Unified-Memory pages
// (when shared) are accessible across CPU threads under Rust's `&` / `&mut` aliasing discipline.
unsafe impl Send for RawSharedBuffer {}
unsafe impl Sync for RawSharedBuffer {}

impl RawSharedBuffer {
    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub(crate) fn is_private(&self) -> bool {
        self.is_private
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Transition this buffer's Metal purgeable state (`-[MTLResource setPurgeableState:]`),
    /// returning the prior `MTLPurgeableState` raw value.
    #[inline]
    pub(crate) fn set_purgeable_state(&self, state: usize) -> usize {
        // SAFETY: `-[MTLResource setPurgeableState:]` takes `(Id, Sel, NSUInteger) -> NSUInteger`
        // and does not allocate autoreleased Objective-C objects.
        let fn_set: unsafe extern "C" fn(Id, Sel, usize) -> usize =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { fn_set(self.raw, hot_sel().set_purgeable_state, state) }
    }
}

impl Drop for RawSharedBuffer {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: `self.raw` is a `+1` retained `MTLBuffer`.
        unsafe { objc_release(self.raw) };
    }
}
