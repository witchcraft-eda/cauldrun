use super::counters::CounterSampleLease;
use super::objc::{
    _NSConcreteStackBlock, AutoreleasePool, BLOCK_HAS_COPY_DISPOSE, BLOCK_HAS_SIGNATURE,
    DISPATCH_TIME_FOREVER, DISPATCH_TIME_NOW, Id, MTL_COMMAND_BUFFER_STATUS_COMPLETED,
    MTL_COMMAND_BUFFER_STATUS_ERROR, OwnedId, Sel, dispatch_release, dispatch_retain,
    dispatch_semaphore_create, dispatch_semaphore_signal, dispatch_semaphore_wait, dispatch_time,
    hot_sel, msg_bool, msg_id, msg_u64, msg_usize, nserror_description, objc_msgSend, objc_release,
    query_gpu_timestamps, responds_to_selector, sel, wait_command_buffer_cooperative,
};
use crate::MetalError;
use std::ffi::{c_char, c_void};
use std::time::{Duration, Instant};

/// Raw GPU and wall-clock timing collected from a completed `MTLCommandBuffer`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RawTiming {
    pub(crate) gpu_start_s: f64,
    pub(crate) gpu_end_s: f64,
    pub(crate) gpu_counter_ns: Option<u64>,
    pub(crate) wall_elapsed_us: u64,
}

/// Retained in-flight `MTLCommandBuffer` committed asynchronously.
///
/// Waiting on drop ensures borrowed resources never outlive the GPU execution window even
/// when a caller returns early or unwinds on panic.
pub(crate) struct RawFlight {
    pub(super) cmd: Id,
    pub(super) submitted_at: Instant,
    pub(super) counter_lease: Option<CounterSampleLease>,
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
            let _ = self.counter_lease.take();
            let message = unsafe { nserror_description(msg_id(self.cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        // SAFETY: Command buffer has completed and `_pool` is active on this stack frame.
        let gpu_counter_ns = self
            .counter_lease
            .take()
            .and_then(|lease| unsafe { lease.resolve_ns() });
        // SAFETY: `self.cmd` completed inside active `_pool`.
        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(self.cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            gpu_counter_ns,
            wall_elapsed_us,
        })
    }
}

impl Drop for RawFlight {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();

        if !self.waited {
            // SAFETY: Drains in-flight GPU work before releasing command buffer, returning any
            // counter sample slot, or allowing caller-borrowed buffers to drop or be mutated.
            unsafe { wait_command_buffer_cooperative(self.cmd) };
            self.waited = true;
        }

        // Release counter lease strictly AFTER GPU completion so the slot is never reused early.
        let _ = self.counter_lease.take();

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
    pub(super) max_kernel_buffer_bind_count: usize,
    pub(super) pass_buffers: Vec<Vec<(usize, Id)>>,
    pub(super) used_buffers: Vec<Id>,
}

// SAFETY: `MTLIndirectCommandBuffer` is safe to replay from any thread via
// `MTLComputeCommandEncoder::executeCommandsInBuffer:withRange:`, and in-place mutations take
// `&mut RawIndirectGraph`; buffer pointers are kept alive for the `'a` borrow lifetime of the
// enclosing `MetalComputeGraph<'a>`.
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

/// Clang Objective-C block descriptor matching `BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE`.
#[repr(C)]
struct SharedEventBlockDescriptor {
    reserved: usize,
    size: usize,
    copy: unsafe extern "C" fn(dst: *mut c_void, src: *const c_void),
    dispose: unsafe extern "C" fn(src: *const c_void),
    signature: *const c_char,
}

// SAFETY: Immutable static descriptor containing function pointers and a static C string literal.
unsafe impl Sync for SharedEventBlockDescriptor {}

/// Clang Objective-C stack block layout for `MTLSharedEventNotificationBlock`
/// (`void (^)(id<MTLSharedEvent>, uint64_t)`), capturing a `dispatch_semaphore_t`.
#[repr(C)]
struct SharedEventNotifyBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(block: *mut c_void, event: Id, value: u64),
    descriptor: *const SharedEventBlockDescriptor,
    semaphore: *mut c_void,
}

unsafe extern "C" fn shared_event_block_copy(dst: *mut c_void, src: *const c_void) {
    // SAFETY: `_Block_copy` supplies valid aligned pointers to destination and source blocks.
    unsafe {
        let src_blk = &*src.cast::<SharedEventNotifyBlock>();
        let dst_blk = &mut *dst.cast::<SharedEventNotifyBlock>();
        dst_blk.semaphore = src_blk.semaphore;

        if !dst_blk.semaphore.is_null() {
            dispatch_retain(dst_blk.semaphore);
        }
    }
}

unsafe extern "C" fn shared_event_block_dispose(src: *const c_void) {
    // SAFETY: `_Block_release` supplies a valid pointer to the heap-copied block being freed.
    unsafe {
        let blk = &*src.cast::<SharedEventNotifyBlock>();
        if !blk.semaphore.is_null() {
            dispatch_release(blk.semaphore);
        }
    }
}

unsafe extern "C" fn shared_event_block_invoke(block: *mut c_void, _event: Id, _value: u64) {
    // SAFETY: Metal invokes the heap-copied block while holding its retained semaphore reference.
    unsafe {
        let blk = &*block.cast::<SharedEventNotifyBlock>();
        if !blk.semaphore.is_null() {
            let _ = dispatch_semaphore_signal(blk.semaphore);
        }
    }
}

static SHARED_EVENT_BLOCK_DESCRIPTOR: SharedEventBlockDescriptor = SharedEventBlockDescriptor {
    reserved: 0,
    size: std::mem::size_of::<SharedEventNotifyBlock>(),
    copy: shared_event_block_copy,
    dispose: shared_event_block_dispose,
    signature: c"v24@?0@8Q16".as_ptr(),
};

struct DispatchSemaphoreGuard(*mut c_void);

impl Drop for DispatchSemaphoreGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Releases the caller's owned `+1` reference to `dispatch_semaphore_t`.
            unsafe { dispatch_release(self.0) };
        }
    }
}

/// Retained `MTLSharedEvent` handle paired with a retained `MTLSharedEventListener` for
/// cross-queue GPU synchronization and zero-spin CPU waits.
pub(crate) struct RawSharedEvent {
    pub(super) raw: Id,
    pub(super) listener: Id,
}

// SAFETY: `MTLSharedEvent` and `MTLSharedEventListener` are thread-safe (`NS_SWIFT_SENDABLE`)
// across CPU threads and Metal command queues.
unsafe impl Send for RawSharedEvent {}
unsafe impl Sync for RawSharedEvent {}

impl RawSharedEvent {
    #[inline]
    pub(crate) fn signaled_value(&self) -> u64 {
        // SAFETY: `-[MTLSharedEvent signaledValue]` takes `(Id, Sel) -> u64`.
        unsafe { msg_u64(self.raw, hot_sel().signaled_value) }
    }

    #[inline]
    pub(crate) fn signal_from_cpu(&self, value: u64) {
        // SAFETY: `-[MTLSharedEvent setSignaledValue:]` takes `(Id, Sel, u64) -> ()`.
        let fn_set: unsafe extern "C" fn(Id, Sel, u64) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { fn_set(self.raw, hot_sel().set_signaled_value, value) };
    }

    /// Block the calling thread without spinning until `signaledValue >= value` or `timeout`
    /// elapses, using `MTLSharedEventListener` + `notifyListener:atValue:block:` +
    /// `dispatch_semaphore_wait`.
    pub(crate) fn wait_until_signaled(
        &self,
        value: u64,
        timeout: Duration,
    ) -> Result<bool, MetalError> {
        if self.signaled_value() >= value {
            return Ok(true);
        }

        if timeout.is_zero() {
            return Ok(false);
        }

        let _pool = AutoreleasePool::push();
        let s = hot_sel();

        if !self.listener.is_null() {
            // SAFETY: Creates a semaphore initialized to `0`; `DispatchSemaphoreGuard` guarantees
            // balanced `dispatch_release` on every exit path while `_Block_copy` retains its own
            // reference for the asynchronous listener callback.
            let sem = unsafe { dispatch_semaphore_create(0) };
            if sem.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "dispatch_semaphore_create returned null".into(),
                });
            }
            let _sem_guard = DispatchSemaphoreGuard(sem);

            let mut block = SharedEventNotifyBlock {
                isa: std::ptr::addr_of!(_NSConcreteStackBlock).cast::<c_void>(),
                flags: BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE,
                reserved: 0,
                invoke: shared_event_block_invoke,
                descriptor: std::ptr::addr_of!(SHARED_EVENT_BLOCK_DESCRIPTOR),
                semaphore: sem,
            };

            // SAFETY: `-[MTLSharedEvent notifyListener:atValue:block:]` copies `block` to the
            // heap synchronously before returning, invoking `shared_event_block_copy`.
            unsafe {
                let fn_notify: unsafe extern "C" fn(Id, Sel, Id, u64, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const ());
                fn_notify(
                    self.raw,
                    s.notify_listener,
                    self.listener,
                    value,
                    std::ptr::addr_of_mut!(block).cast::<c_void>(),
                );
            }

            let deadline = if timeout.as_nanos() >= i64::MAX as u128 {
                DISPATCH_TIME_FOREVER
            } else {
                // SAFETY: `timeout.as_nanos() < i64::MAX` fits cleanly in non-negative `i64`.
                unsafe { dispatch_time(DISPATCH_TIME_NOW, timeout.as_nanos() as i64) }
            };

            // SAFETY: Kernel-level zero-spin timed wait on the live semaphore.
            let wait_rc = unsafe { dispatch_semaphore_wait(sem, deadline) };

            return Ok(wait_rc == 0 || self.signaled_value() >= value);
        }

        // Fallback when `MTLSharedEventListener` is unavailable: native macOS 12+ blocking wait.
        // SAFETY: Probes optional `waitUntilSignaledValue:timeoutMS:` selector before sending.
        if unsafe { responds_to_selector(self.raw, s.wait_until_signaled_value_timeout_ms) } {
            let timeout_ms = timeout.as_millis().clamp(1, u128::from(u64::MAX)) as u64;
            // SAFETY: `-[MTLSharedEvent waitUntilSignaledValue:timeoutMS:]` takes `(Id, Sel, u64, u64) -> BOOL (i8)`.
            let fn_wait: unsafe extern "C" fn(Id, Sel, u64, u64) -> i8 =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let ok = unsafe {
                fn_wait(
                    self.raw,
                    s.wait_until_signaled_value_timeout_ms,
                    value,
                    timeout_ms,
                ) != 0
            };

            return Ok(ok || self.signaled_value() >= value);
        }

        Err(MetalError::Unavailable)
    }
}

impl Drop for RawSharedEvent {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();

        // SAFETY: Releases both `+1` retained handles owned by `RawSharedEvent`.
        unsafe {
            objc_release(self.raw);
            objc_release(self.listener);
        }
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
