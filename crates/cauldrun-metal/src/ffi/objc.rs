use crate::MetalError;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;

pub(super) type Id = *mut c_void;
pub(super) type Sel = *mut c_void;
pub(super) type Class = *mut c_void;

pub(crate) const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
pub(crate) const MTL_RESOURCE_STORAGE_MODE_PRIVATE: usize = 2 << 4;
pub(crate) const MTL_RESOURCE_HAZARD_TRACKING_MODE_DEFAULT: usize = 0;
pub(crate) const MTL_RESOURCE_HAZARD_TRACKING_MODE_UNTRACKED: usize = 1 << 8;
pub(crate) const MTL_RESOURCE_HAZARD_TRACKING_MODE_TRACKED: usize = 2 << 8;
pub(crate) const MTL_PURGEABLE_STATE_KEEP_CURRENT: usize = 1;
pub(crate) const MTL_PURGEABLE_STATE_NON_VOLATILE: usize = 2;
pub(crate) const MTL_PURGEABLE_STATE_VOLATILE: usize = 3;
pub(crate) const MTL_PURGEABLE_STATE_EMPTY: usize = 4;
pub(super) const MTL_DISPATCH_TYPE_SERIAL: usize = 0;
pub(super) const MTL_DISPATCH_TYPE_CONCURRENT: usize = 1;
pub(super) const MTL_GPU_FAMILY_APPLE_7: isize = 1007;
pub(super) const MTL_GPU_FAMILY_APPLE_9: isize = 1009;
pub(super) const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
pub(super) const MTL_COMMAND_BUFFER_STATUS_ERROR: usize = 5;
pub(super) const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
pub(super) const MTL_PIPELINE_OPTION_NONE: usize = 0;
pub(super) const MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS: usize = 1 << 2;
pub(super) const MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH: usize = 1 << 5;
pub(super) const MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH_THREADS: usize = 1 << 6;
pub(super) const MTL_RESOURCE_USAGE_READ_WRITE: usize = (1 << 0) | (1 << 1);
pub(super) const MTL_COUNTER_SAMPLING_POINT_AT_STAGE_BOUNDARY: usize = 0;
pub(super) const MTL_COUNTER_SAMPLING_POINT_AT_DISPATCH_BOUNDARY: usize = 2;
pub(super) const MTL_COUNTER_ERROR_VALUE: u64 = u64::MAX;
pub(super) const DISPATCH_TIME_NOW: u64 = 0;
pub(super) const DISPATCH_TIME_FOREVER: u64 = u64::MAX;
pub(super) const BLOCK_HAS_COPY_DISPOSE: i32 = 1 << 25;
pub(super) const BLOCK_HAS_SIGNATURE: i32 = 1 << 30;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NsRange {
    pub(super) location: usize,
    pub(super) length: usize,
}

unsafe extern "C" {
    pub(super) static _NSConcreteStackBlock: [usize; 32];
    pub(super) fn MTLCreateSystemDefaultDevice() -> Id;
    pub(super) fn objc_getClass(name: *const c_char) -> Class;
    fn sel_registerName(name: *const c_char) -> Sel;
    pub(super) fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
    pub(super) fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *mut c_void,
        destructor: *const c_void,
    ) -> *mut c_void;
    pub(super) fn dispatch_retain(object: *mut c_void);
    pub(super) fn dispatch_release(object: *mut c_void);
    pub(super) fn dispatch_semaphore_create(value: isize) -> *mut c_void;
    pub(super) fn dispatch_semaphore_wait(dsema: *mut c_void, timeout: u64) -> isize;
    pub(super) fn dispatch_semaphore_signal(dsema: *mut c_void) -> isize;
    pub(super) fn dispatch_time(when: u64, delta: i64) -> u64;
    pub(super) fn dispatch_queue_create(label: *const c_char, attr: *mut c_void) -> *mut c_void;
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> c_int;
}

/// Scoped Objective-C `@autoreleasepool` guard balanced on the current thread.
pub(super) struct AutoreleasePool(*mut c_void);

impl AutoreleasePool {
    #[inline]
    pub(super) fn push() -> Self {
        // SAFETY: Balanced with `Drop::drop` on the exact same thread stack frame.
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}

impl Drop for AutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: Matches the pool token returned by `objc_autoreleasePoolPush`.
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}

/// RAII guard for a `+1` retained Objective-C object handle inside FFI helper routines.
pub(super) struct OwnedId(pub(super) Id);

impl OwnedId {
    #[inline]
    pub(super) fn as_raw(&self) -> Id {
        self.0
    }

    #[inline]
    pub(super) fn into_raw(mut self) -> Id {
        let raw = self.0;
        self.0 = std::ptr::null_mut();
        raw
    }
}

impl Drop for OwnedId {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: Releases owned `+1` reference when still non-null.
        unsafe { objc_release(self.0) };
    }
}

/// Cached Objective-C selectors for hot Metal dispatch and ICB replay paths,
/// avoiding repeated `sel_registerName` hash lookups on every command buffer.
pub(super) struct HotSelectors {
    pub(super) cmd_buf_unretained: Sel,
    pub(super) cmd_buf_retained: Sel,
    pub(super) compute_encoder: Sel,
    pub(super) compute_encoder_with_dispatch_type: Sel,
    pub(super) blit_encoder: Sel,
    pub(super) copy_from_buffer: Sel,
    pub(super) use_resources: Sel,
    pub(super) exec_icb: Sel,
    pub(super) optimize_icb: Sel,
    pub(super) end_encoding: Sel,
    pub(super) commit: Sel,
    pub(super) wait_until_completed: Sel,
    pub(super) status: Sel,
    pub(super) error: Sel,
    pub(super) retain: Sel,
    pub(super) release: Sel,
    pub(super) gpu_start_time: Sel,
    pub(super) gpu_end_time: Sel,
    pub(super) set_pso: Sel,
    pub(super) set_buf: Sel,
    pub(super) set_bytes: Sel,
    pub(super) set_tgmem: Sel,
    pub(super) barrier: Sel,
    pub(super) disp_threads: Sel,
    pub(super) disp_groups: Sel,
    pub(super) disp_groups_indirect: Sel,
    pub(super) responds_to_selector: Sel,
    pub(super) new_buffer_with_length_options: Sel,
    pub(super) contents: Sel,
    pub(super) set_purgeable_state: Sel,
    pub(super) new_event: Sel,
    pub(super) new_shared_event: Sel,
    pub(super) signaled_value: Sel,
    pub(super) set_signaled_value: Sel,
    pub(super) notify_listener: Sel,
    pub(super) wait_until_signaled_value_timeout_ms: Sel,
    pub(super) encode_signal_event: Sel,
    pub(super) encode_wait_for_event: Sel,
    pub(super) supports_family: Sel,
    pub(super) sample_counters_in_buffer: Sel,
    pub(super) resolve_counter_range: Sel,
    pub(super) compute_encoder_with_descriptor: Sel,
    pub(super) compute_pass_desc_cls: Class,
    pub(super) compute_pass_descriptor: Sel,
    pub(super) set_dispatch_type: Sel,
    pub(super) sample_buffer_attachments: Sel,
    pub(super) object_at_indexed_subscript: Sel,
    pub(super) set_sample_buffer: Sel,
    pub(super) set_start_of_encoder_sample_index: Sel,
    pub(super) set_end_of_encoder_sample_index: Sel,
    pub(super) sample_timestamps: Sel,
    pub(super) data_bytes: Sel,
    pub(super) data_length: Sel,
}

// SAFETY: Objective-C `SEL` pointers are immutable process-wide interned pointers.
unsafe impl Send for HotSelectors {}
unsafe impl Sync for HotSelectors {}

static HOT_SEL: OnceLock<HotSelectors> = OnceLock::new();

#[inline]
pub(super) fn hot_sel() -> &'static HotSelectors {
    HOT_SEL.get_or_init(|| {
        // SAFETY: Every literal is a static NUL-terminated ASCII selector name.
        unsafe {
            HotSelectors {
                cmd_buf_unretained: sel(b"commandBufferWithUnretainedReferences\0"),
                cmd_buf_retained: sel(b"commandBuffer\0"),
                compute_encoder: sel(b"computeCommandEncoder\0"),
                compute_encoder_with_dispatch_type: sel(
                    b"computeCommandEncoderWithDispatchType:\0",
                ),
                blit_encoder: sel(b"blitCommandEncoder\0"),
                copy_from_buffer: sel(
                    b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:\0",
                ),
                use_resources: sel(b"useResources:count:usage:\0"),
                exec_icb: sel(b"executeCommandsInBuffer:withRange:\0"),
                optimize_icb: sel(b"optimizeIndirectCommandBuffer:withRange:\0"),
                end_encoding: sel(b"endEncoding\0"),
                commit: sel(b"commit\0"),
                wait_until_completed: sel(b"waitUntilCompleted\0"),
                status: sel(b"status\0"),
                error: sel(b"error\0"),
                retain: sel(b"retain\0"),
                release: sel(b"release\0"),
                gpu_start_time: sel(b"GPUStartTime\0"),
                gpu_end_time: sel(b"GPUEndTime\0"),
                set_pso: sel(b"setComputePipelineState:\0"),
                set_buf: sel(b"setBuffer:offset:atIndex:\0"),
                set_bytes: sel(b"setBytes:length:atIndex:\0"),
                set_tgmem: sel(b"setThreadgroupMemoryLength:atIndex:\0"),
                barrier: sel(b"memoryBarrierWithScope:\0"),
                disp_threads: sel(b"dispatchThreads:threadsPerThreadgroup:\0"),
                disp_groups: sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
                disp_groups_indirect: sel(
                    b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:\0",
                ),
                responds_to_selector: sel(b"respondsToSelector:\0"),
                new_buffer_with_length_options: sel(b"newBufferWithLength:options:\0"),
                contents: sel(b"contents\0"),
                set_purgeable_state: sel(b"setPurgeableState:\0"),
                new_event: sel(b"newEvent\0"),
                new_shared_event: sel(b"newSharedEvent\0"),
                signaled_value: sel(b"signaledValue\0"),
                set_signaled_value: sel(b"setSignaledValue:\0"),
                notify_listener: sel(b"notifyListener:atValue:block:\0"),
                wait_until_signaled_value_timeout_ms: sel(b"waitUntilSignaledValue:timeoutMS:\0"),
                encode_signal_event: sel(b"encodeSignalEvent:value:\0"),
                encode_wait_for_event: sel(b"encodeWaitForEvent:value:\0"),
                supports_family: sel(b"supportsFamily:\0"),
                sample_counters_in_buffer: sel(b"sampleCountersInBuffer:atSampleIndex:withBarrier:\0"),
                resolve_counter_range: sel(b"resolveCounterRange:\0"),
                compute_encoder_with_descriptor: sel(b"computeCommandEncoderWithDescriptor:\0"),
                compute_pass_desc_cls: objc_getClass(c"MTLComputePassDescriptor".as_ptr()),
                compute_pass_descriptor: sel(b"computePassDescriptor\0"),
                set_dispatch_type: sel(b"setDispatchType:\0"),
                sample_buffer_attachments: sel(b"sampleBufferAttachments\0"),
                object_at_indexed_subscript: sel(b"objectAtIndexedSubscript:\0"),
                set_sample_buffer: sel(b"setSampleBuffer:\0"),
                set_start_of_encoder_sample_index: sel(b"setStartOfEncoderSampleIndex:\0"),
                set_end_of_encoder_sample_index: sel(b"setEndOfEncoderSampleIndex:\0"),
                sample_timestamps: sel(b"sampleTimestamps:gpuTimestamp:\0"),
                data_bytes: sel(b"bytes\0"),
                data_length: sel(b"length\0"),
            }
        }
    })
}

static SUPPORTS_GPU_TIMESTAMPS: OnceLock<bool> = OnceLock::new();

#[inline]
pub(super) unsafe fn sel(name: &[u8]) -> Sel {
    debug_assert!(name.last() == Some(&0));
    // SAFETY: Caller supplies a static NUL-terminated ASCII selector name.
    unsafe { sel_registerName(name.as_ptr().cast::<c_char>()) }
}

#[inline]
pub(super) unsafe fn msg_id(obj: Id, s: Sel) -> Id {
    // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> Id` ABI.
    let f: unsafe extern "C" fn(Id, Sel) -> Id =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
pub(super) unsafe fn msg_void(obj: Id, s: Sel) {
    // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> ()` ABI.
    let f: unsafe extern "C" fn(Id, Sel) =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
pub(super) unsafe fn msg_bool(obj: Id, s: Sel) -> bool {
    // SAFETY: Objective-C `BOOL` is `signed char` (`i8`) on Apple arm64 and x86_64.
    let f: unsafe extern "C" fn(Id, Sel) -> i8 =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) != 0 }
}

#[inline]
pub(super) unsafe fn msg_u64(obj: Id, s: Sel) -> u64 {
    // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> u64` ABI.
    let f: unsafe extern "C" fn(Id, Sel) -> u64 =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
pub(super) unsafe fn msg_usize(obj: Id, s: Sel) -> usize {
    // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> NSUInteger` (`usize`) ABI.
    let f: unsafe extern "C" fn(Id, Sel) -> usize =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
pub(super) unsafe fn msg_f64(obj: Id, s: Sel) -> f64 {
    // SAFETY: `CFTimeInterval` (`double` / `f64`) returns in FP register (`d0` on arm64,
    // `xmm0` on x86_64) via standard non-variadic `objc_msgSend`.
    let f: unsafe extern "C" fn(Id, Sel) -> f64 =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
pub(super) unsafe fn msg_ptr(obj: Id, s: Sel) -> *mut c_void {
    // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> *mut c_void` ABI.
    let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
pub(super) unsafe fn responds_to_selector(obj: Id, target: Sel) -> bool {
    // SAFETY: `-[NSObject respondsToSelector:]` takes `(Id, Sel, Sel) -> BOOL (i8)`.
    let f: unsafe extern "C" fn(Id, Sel, Sel) -> i8 =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, hot_sel().responds_to_selector, target) != 0 }
}

#[inline]
pub(super) unsafe fn objc_release(obj: Id) {
    if !obj.is_null() {
        // SAFETY: Releases one retained Objective-C reference on a non-null object.
        unsafe { msg_void(obj, hot_sel().release) };
    }
}

/// Create an autoreleased `NSString*` from a Rust `&str`. Caller must hold an [`AutoreleasePool`].
pub(super) unsafe fn nsstring(s: &str) -> Result<Id, MetalError> {
    let cstr = CString::new(s).map_err(|_| MetalError::InvalidArgument {
        message: "interior NUL byte in Metal string".into(),
    })?;

    // SAFETY: Queries `NSString` class from Objective-C runtime with a static CStr literal.
    let cls = unsafe { objc_getClass(c"NSString".as_ptr()) };
    if cls.is_null() {
        return Err(MetalError::Unavailable);
    }

    // SAFETY: `+[NSString stringWithUTF8String:]` takes `(Class, Sel, *const c_char) -> Id`.
    let f: unsafe extern "C" fn(Class, Sel, *const c_char) -> Id =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    let ptr = unsafe { f(cls, sel(b"stringWithUTF8String:\0"), cstr.as_ptr()) };
    if ptr.is_null() {
        return Err(MetalError::InvalidArgument {
            message: "failed to construct NSString".into(),
        });
    }

    Ok(ptr)
}

/// Create an autoreleased `NSURL*` from a filesystem path. Caller must hold an [`AutoreleasePool`].
pub(super) unsafe fn file_url_for_path(path: &Path) -> Result<Id, MetalError> {
    let Some(path_str) = path.to_str() else {
        return Err(MetalError::InvalidArgument {
            message: "Metal binary archive path must be valid UTF-8".into(),
        });
    };

    let path_ns = unsafe { nsstring(path_str)? };
    // SAFETY: Queries `NSURL` class from Objective-C runtime.
    let cls = unsafe { objc_getClass(c"NSURL".as_ptr()) };
    if cls.is_null() {
        return Err(MetalError::Unavailable);
    }

    // SAFETY: `+[NSURL fileURLWithPath:]` takes `(Class, Sel, Id) -> Id`.
    let f: unsafe extern "C" fn(Class, Sel, Id) -> Id =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    let url = unsafe { f(cls, sel(b"fileURLWithPath:\0"), path_ns) };
    if url.is_null() {
        return Err(MetalError::InvalidArgument {
            message: "failed to construct NSURL for Metal archive path".into(),
        });
    }

    Ok(url)
}

/// Extract UTF-8 string from an `NSString*` (or empty string if null).
pub(super) unsafe fn nsstring_to_string(ns: Id) -> String {
    if ns.is_null() {
        return String::new();
    }

    // SAFETY: `-[NSString UTF8String]` takes `(Id, Sel) -> *const c_char`.
    let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    let cptr = unsafe { f(ns, sel(b"UTF8String\0")) };
    if cptr.is_null() {
        return String::new();
    }

    // SAFETY: `UTF8String` returns a NUL-terminated buffer valid within the enclosing pool.
    unsafe { CStr::from_ptr(cptr) }
        .to_string_lossy()
        .into_owned()
}

/// Extract localized description from an `NSError*`.
pub(super) unsafe fn nserror_description(err: Id) -> String {
    if err.is_null() {
        return "unknown Metal error".into();
    }

    // SAFETY: `-[NSError localizedDescription]` returns an `NSString*`.
    let desc = unsafe { msg_id(err, sel(b"localizedDescription\0")) };
    let s = unsafe { nsstring_to_string(desc) };
    if s.is_empty() {
        "unknown Metal error".into()
    } else {
        s
    }
}

/// Query the Apple OS build string (`kern.osversion`) used to invalidate binary archives
/// automatically across macOS / Metal compiler upgrades.
pub(super) fn os_build_version() -> String {
    let mut len: usize = 0;
    // SAFETY: Queries required buffer size for `kern.osversion` string.
    let rc = unsafe {
        sysctlbyname(
            c"kern.osversion".as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 || len > 256 {
        return String::new();
    }

    let mut buf = vec![0u8; len];
    // SAFETY: Reads `kern.osversion` into `buf` with bounded length `len`.
    let rc = unsafe {
        sysctlbyname(
            c"kern.osversion".as_ptr(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return String::new();
    }

    if let Some(nul) = buf.iter().position(|&b| b == 0) {
        buf.truncate(nul);
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// Query hardware `GPUStartTime` and `GPUEndTime` (`CFTimeInterval` seconds) from a completed
/// `MTLCommandBuffer`, falling back to `(0.0, 0.0)` if unavailable.
#[inline]
pub(super) unsafe fn query_gpu_timestamps(cmd: Id) -> (f64, f64) {
    let s = hot_sel();
    let supported = *SUPPORTS_GPU_TIMESTAMPS.get_or_init(|| {
        // SAFETY: Probes optional timestamp selectors once per process.
        unsafe {
            responds_to_selector(cmd, s.gpu_start_time) && responds_to_selector(cmd, s.gpu_end_time)
        }
    });

    if supported {
        // SAFETY: Verified `GPUStartTime` and `GPUEndTime` selectors above.
        unsafe { (msg_f64(cmd, s.gpu_start_time), msg_f64(cmd, s.gpu_end_time)) }
    } else {
        (0.0, 0.0)
    }
}

/// Wait for a committed `MTLCommandBuffer` while cooperatively yielding CPU cycles to
/// pending `WorkScheduler` tasks so interactive CPU work never starves behind GPU batches.
#[inline]
pub(super) unsafe fn wait_command_buffer_cooperative(cmd: Id) {
    struct WaitOnDrop(Id);
    impl Drop for WaitOnDrop {
        fn drop(&mut self) {
            // SAFETY: `self.0` was committed; waiting even on unwind keeps borrowed buffers
            // valid until GPU completion.
            unsafe { msg_void(self.0, hot_sel().wait_until_completed) };
        }
    }

    let _wait = WaitOnDrop(cmd);
    if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
        let sel_status = hot_sel().status;
        while unsafe { msg_usize(cmd, sel_status) } < MTL_COMMAND_BUFFER_STATUS_COMPLETED {
            if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                break;
            }
        }
    }
}
