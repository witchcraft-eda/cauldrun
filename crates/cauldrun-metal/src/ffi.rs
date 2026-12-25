//! Quarantined Objective-C and `Metal.framework` FFI layer (`#[cfg(all(target_vendor = "apple", not(miri)))]`).
//!
//! All `unsafe extern "C"` symbols (`MTLCreateSystemDefaultDevice`, `objc_getClass`,
//! `sel_registerName`, `objc_msgSend`, `objc_autoreleasePoolPush`, `objc_autoreleasePoolPop`)
//! and raw Objective-C message sends live exclusively in this module. Sibling modules
//! (`context`, `buffer`, `arena`, `dispatch`) interact only through typed RAII handles.
//!
//! ## Objective-C `objc_msgSend` ABI Invariants
//! `objc_msgSend` is NOT a variadic C function: on arm64 and x86_64 Apple ABIs, every call site
//! MUST transmute `objc_msgSend` to the exact non-variadic `unsafe extern "C" fn(...) -> ...`
//! signature matching `(receiver: id, selector: SEL, ...args) -> Ret`, including struct-by-value
//! parameters such as [`MtlSize`] (`#[repr(C)]` matching Metal's 3-word `MTLSize`).
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(target_vendor = "apple", not(miri)))]
mod apple {
    use super::super::{MetalDispatchSpec, MetalError, MtlSize};
    use std::ffi::{CStr, CString, c_char, c_void};

    type Id = *mut c_void;
    type Sel = *mut c_void;
    type Class = *mut c_void;

    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
    const MTL_COMMAND_BUFFER_STATUS_ERROR: usize = 5;

    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
        fn objc_getClass(name: *const c_char) -> Class;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    /// Scoped Objective-C `@autoreleasepool` guard balanced on the current thread.
    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        #[inline]
        fn push() -> Self {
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

    #[inline]
    unsafe fn sel(name: &[u8]) -> Sel {
        debug_assert!(name.last() == Some(&0));
        // SAFETY: Caller supplies a static NUL-terminated ASCII selector name.
        unsafe { sel_registerName(name.as_ptr().cast::<c_char>()) }
    }

    #[inline]
    unsafe fn msg_id(obj: Id, s: Sel) -> Id {
        // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> Id` ABI.
        let f: unsafe extern "C" fn(Id, Sel) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_void(obj: Id, s: Sel) {
        // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> ()` ABI.
        let f: unsafe extern "C" fn(Id, Sel) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_bool(obj: Id, s: Sel) -> bool {
        // SAFETY: Objective-C `BOOL` is `signed char` (`i8`) on Apple arm64 and x86_64.
        let f: unsafe extern "C" fn(Id, Sel) -> i8 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) != 0 }
    }

    #[inline]
    unsafe fn msg_u64(obj: Id, s: Sel) -> u64 {
        // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> u64` ABI.
        let f: unsafe extern "C" fn(Id, Sel) -> u64 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_usize(obj: Id, s: Sel) -> usize {
        // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> NSUInteger` (`usize`) ABI.
        let f: unsafe extern "C" fn(Id, Sel) -> usize =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_ptr(obj: Id, s: Sel) -> *mut c_void {
        // SAFETY: Transmutes `objc_msgSend` to exact `(Id, Sel) -> *mut c_void` ABI.
        let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn responds_to_selector(obj: Id, target: Sel) -> bool {
        // SAFETY: `-[NSObject respondsToSelector:]` takes `(Id, Sel, Sel) -> BOOL (i8)`.
        let f: unsafe extern "C" fn(Id, Sel, Sel) -> i8 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, sel(b"respondsToSelector:\0"), target) != 0 }
    }

    #[inline]
    unsafe fn objc_release(obj: Id) {
        if !obj.is_null() {
            // SAFETY: Releases one retained Objective-C reference on a non-null object.
            unsafe { msg_void(obj, sel(b"release\0")) };
        }
    }

    /// Create an autoreleased `NSString*` from a Rust `&str`. Caller must hold an [`AutoreleasePool`].
    unsafe fn nsstring(s: &str) -> Result<Id, MetalError> {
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

    /// Extract UTF-8 string from an `NSString*` (or empty string if null).
    unsafe fn nsstring_to_string(ns: Id) -> String {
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
    unsafe fn nserror_description(err: Id) -> String {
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

    /// Wait for a committed `MTLCommandBuffer` while cooperatively yielding CPU cycles to
    /// pending `WorkScheduler` tasks so interactive CPU work never starves behind GPU batches.
    #[inline]
    unsafe fn wait_command_buffer_cooperative(cmd: Id) {
        struct WaitOnDrop(Id);
        impl Drop for WaitOnDrop {
            fn drop(&mut self) {
                // SAFETY: `self.0` was committed inside the enclosing autorelease pool; waiting
                // even on unwind keeps borrowed buffers valid until GPU completion.
                unsafe { msg_void(self.0, sel(b"waitUntilCompleted\0")) };
            }
        }
        let _wait = WaitOnDrop(cmd);
        if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
            // SAFETY: Queries `-[MTLCommandBuffer status]` (`NSUInteger`).
            let sel_status = unsafe { sel(b"status\0") };
            while unsafe { msg_usize(cmd, sel_status) } < MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                    break;
                }
            }
        }
    }

    pub(crate) struct DeviceInfo {
        pub(crate) name: String,
        pub(crate) unified_memory: bool,
        pub(crate) recommended_max_working_set_bytes: u64,
        pub(crate) max_threadgroup_memory_bytes: usize,
    }

    /// Retained `MTLLibrary` handle released automatically on drop.
    pub(crate) struct RawLibrary {
        raw: Id,
    }

    impl Drop for RawLibrary {
        fn drop(&mut self) {
            let _pool = AutoreleasePool::push();
            // SAFETY: `self.raw` is a `+1` retained `MTLLibrary` returned by `newLibraryWithSource`.
            unsafe { objc_release(self.raw) };
        }
    }

    /// Retained `MTLComputePipelineState` handle and queried threadgroup limits.
    pub(crate) struct RawPipeline {
        pub(super) raw: Id,
        pub(crate) max_threads_per_threadgroup: usize,
        pub(crate) thread_execution_width: usize,
    }

    // SAFETY: `MTLComputePipelineState` is thread-safe and immutable after creation.
    unsafe impl Send for RawPipeline {}
    unsafe impl Sync for RawPipeline {}

    impl Drop for RawPipeline {
        fn drop(&mut self) {
            let _pool = AutoreleasePool::push();
            // SAFETY: `self.raw` is a `+1` retained `MTLComputePipelineState`.
            unsafe { objc_release(self.raw) };
        }
    }

    /// Retained `MTLBuffer` (`MTLResourceStorageModeShared`) handle and Unified-Memory pointer.
    pub(crate) struct RawSharedBuffer {
        pub(super) raw: Id,
        ptr: *mut u8,
        byte_len: usize,
    }

    // SAFETY: `RawSharedBuffer` owns a unique retained `MTLBuffer` whose Unified-Memory pages
    // are accessible across CPU threads under Rust's `&` / `&mut` aliasing discipline.
    unsafe impl Send for RawSharedBuffer {}
    unsafe impl Sync for RawSharedBuffer {}

    impl RawSharedBuffer {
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
    }

    impl Drop for RawSharedBuffer {
        fn drop(&mut self) {
            let _pool = AutoreleasePool::push();
            // SAFETY: `self.raw` is a `+1` retained `MTLBuffer`.
            unsafe { objc_release(self.raw) };
        }
    }

    /// Retained `MTLDevice` and `MTLCommandQueue` pair.
    pub(crate) struct RawDevice {
        device: Id,
        queue: Id,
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
            let (
                name,
                unified_memory,
                recommended_max_working_set_bytes,
                max_threadgroup_memory_bytes,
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
                (
                    nsstring_to_string(name_ns),
                    unified_memory,
                    msg_u64(device, sel(b"recommendedMaxWorkingSetSize\0")),
                    max_tg_mem,
                )
            };
            Some((
                Self { device, queue },
                DeviceInfo {
                    name,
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
            // SAFETY: `-[MTLDevice newBufferWithLength:options:]` signature is `(Id, Sel, usize, usize) -> Id`.
            let new_buf: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let raw = unsafe {
                new_buf(
                    self.device,
                    sel(b"newBufferWithLength:options:\0"),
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
            let ptr = unsafe { msg_ptr(raw, sel(b"contents\0")) }.cast::<u8>();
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

        pub(crate) fn compile_library(
            &self,
            kernel_label: &str,
            msl_source: &str,
            fast_math: bool,
        ) -> Result<RawLibrary, MetalError> {
            let _pool = AutoreleasePool::push();
            // SAFETY: `AutoreleasePool` is active on this stack frame.
            let src_ns = unsafe { nsstring(msl_source)? };
            let mut opts_obj: Id = std::ptr::null_mut();
            if !fast_math {
                // SAFETY: Allocates `MTLCompileOptions` and sets `fastMathEnabled = NO` (`0i8`).
                unsafe {
                    let opts_cls = objc_getClass(c"MTLCompileOptions".as_ptr());
                    if !opts_cls.is_null() {
                        let allocd = msg_id(opts_cls, sel(b"alloc\0"));
                        if !allocd.is_null() {
                            opts_obj = msg_id(allocd, sel(b"init\0"));
                            if !opts_obj.is_null() {
                                let set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                                    std::mem::transmute(objc_msgSend as *const ());
                                set_bool(opts_obj, sel(b"setFastMathEnabled:\0"), 0);
                            }
                        }
                    }
                }
            }
            let mut err_obj: Id = std::ptr::null_mut();
            // SAFETY: `-[MTLDevice newLibraryWithSource:options:error:]` takes `(Id, Sel, Id, Id, *mut Id) -> Id`.
            let new_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let lib = unsafe {
                new_lib(
                    self.device,
                    sel(b"newLibraryWithSource:options:error:\0"),
                    src_ns,
                    opts_obj,
                    &mut err_obj,
                )
            };
            unsafe { objc_release(opts_obj) };
            if lib.is_null() {
                let message = unsafe { nserror_description(err_obj) };
                return Err(MetalError::CompileFailed {
                    kernel: kernel_label.into(),
                    message,
                });
            }
            Ok(RawLibrary { raw: lib })
        }

        pub(crate) fn create_compute_pipeline(
            &self,
            lib: &RawLibrary,
            fn_name: &str,
        ) -> Result<RawPipeline, MetalError> {
            let _pool = AutoreleasePool::push();
            // SAFETY: `AutoreleasePool` is active on this stack frame.
            let fn_ns = unsafe { nsstring(fn_name)? };
            // SAFETY: `-[MTLLibrary newFunctionWithName:]` takes `(Id, Sel, Id) -> Id`.
            let new_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let func = unsafe { new_fn(lib.raw, sel(b"newFunctionWithName:\0"), fn_ns) };
            if func.is_null() {
                return Err(MetalError::FunctionNotFound {
                    kernel: fn_name.into(),
                });
            }

            let mut pso_err: Id = std::ptr::null_mut();
            // SAFETY: `-[MTLDevice newComputePipelineStateWithFunction:error:]` takes `(Id, Sel, Id, *mut Id) -> Id`.
            let new_pso: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let raw = unsafe {
                new_pso(
                    self.device,
                    sel(b"newComputePipelineStateWithFunction:error:\0"),
                    func,
                    &mut pso_err,
                )
            };
            unsafe { objc_release(func) };
            if raw.is_null() {
                let message = unsafe { nserror_description(pso_err) };
                return Err(MetalError::CompileFailed {
                    kernel: fn_name.into(),
                    message,
                });
            }

            // SAFETY: Queries read-only `NSUInteger` properties on `MTLComputePipelineState`.
            let (max_threads_per_threadgroup, thread_execution_width) = unsafe {
                (
                    msg_usize(raw, sel(b"maxTotalThreadsPerThreadgroup\0")),
                    msg_usize(raw, sel(b"threadExecutionWidth\0")),
                )
            };
            Ok(RawPipeline {
                raw,
                max_threads_per_threadgroup,
                thread_execution_width,
            })
        }

        pub(crate) fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
            let _pool = AutoreleasePool::push();
            // SAFETY: `commandBufferWithUnretainedReferences` returns an autoreleased `MTLCommandBuffer`.
            let cmd =
                unsafe { msg_id(self.queue, sel(b"commandBufferWithUnretainedReferences\0")) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer".into(),
                });
            }
            // SAFETY: Commits empty command buffer and blocks until GPU completion.
            let status = unsafe {
                msg_void(cmd, sel(b"commit\0"));
                wait_command_buffer_cooperative(cmd);
                msg_usize(cmd, sel(b"status\0"))
            };
            if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
                let message = unsafe { nserror_description(msg_id(cmd, sel(b"error\0"))) };
                return Err(MetalError::ExecutionFailed { message });
            }
            Ok(())
        }

        /// Encode `passes` into a single serial `MTLComputeCommandEncoder` + `MTLCommandBuffer`
        /// and synchronously wait for completion.
        ///
        /// # Safety
        /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
        /// dimensions, and exclusive access to written buffers until return.
        pub(crate) unsafe fn encode_and_wait_passes(
            &self,
            passes: &[MetalDispatchSpec<'_>],
        ) -> Result<(), MetalError> {
            let _pool = AutoreleasePool::push();
            // SAFETY: Allocates an autoreleased command buffer within `_pool`.
            let cmd =
                unsafe { msg_id(self.queue, sel(b"commandBufferWithUnretainedReferences\0")) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer".into(),
                });
            }

            // SAFETY: Look up `MTLComputeCommandEncoder` selectors and transmute `objc_msgSend`
            // to each exact non-variadic Objective-C method signature.
            let (
                sel_enc,
                sel_set_pso,
                sel_set_buf,
                sel_set_bytes,
                sel_set_tgmem,
                sel_disp_threads,
                sel_disp_groups,
                sel_end,
                fn_set_pso,
                fn_set_buf,
                fn_set_bytes,
                fn_set_tgmem,
                fn_dispatch,
            ) = unsafe {
                let fn_set_pso: unsafe extern "C" fn(Id, Sel, Id) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_tgmem: unsafe extern "C" fn(Id, Sel, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
                    std::mem::transmute(objc_msgSend as *const ());
                (
                    sel(b"computeCommandEncoder\0"),
                    sel(b"setComputePipelineState:\0"),
                    sel(b"setBuffer:offset:atIndex:\0"),
                    sel(b"setBytes:length:atIndex:\0"),
                    sel(b"setThreadgroupMemoryLength:atIndex:\0"),
                    sel(b"dispatchThreads:threadsPerThreadgroup:\0"),
                    sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
                    sel(b"endEncoding\0"),
                    fn_set_pso,
                    fn_set_buf,
                    fn_set_bytes,
                    fn_set_tgmem,
                    fn_dispatch,
                )
            };

            // Encode all passes into ONE serial `MTLComputeCommandEncoder` (Apple Metal guarantees
            // sequential memory visibility between consecutive dispatches within a default serial
            // compute encoder without full encoder-teardown GPU pipeline flushes).
            let enc = unsafe { msg_id(cmd, sel_enc) };
            if enc.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to create MTLComputeCommandEncoder".into(),
                });
            }

            let mut last_pso: Id = std::ptr::null_mut();
            for pass in passes {
                let pso_raw = pass.pipeline.raw_pipeline().raw;
                // SAFETY: Caller guarantees valid pipeline, buffer/bytes/threadgroup bindings,
                // and non-zero dispatch dimensions; `cmd` waits synchronously before returning.
                unsafe {
                    if pso_raw != last_pso {
                        fn_set_pso(enc, sel_set_pso, pso_raw);
                        last_pso = pso_raw;
                    }
                    for b in pass.buffers {
                        fn_set_buf(
                            enc,
                            sel_set_buf,
                            b.buffer.raw_buffer().raw,
                            b.offset,
                            b.index,
                        );
                    }
                    for c in pass.bytes {
                        fn_set_bytes(
                            enc,
                            sel_set_bytes,
                            c.bytes.as_ptr().cast(),
                            c.bytes.len(),
                            c.index,
                        );
                    }
                    for &(idx, len) in pass.threadgroup_mem {
                        fn_set_tgmem(enc, sel_set_tgmem, len, idx);
                    }
                    let disp_sel = if pass.dispatch_by_threadgroups {
                        sel_disp_groups
                    } else {
                        sel_disp_threads
                    };
                    fn_dispatch(enc, disp_sel, pass.grid, pass.threadgroup);
                }
            }

            // SAFETY: Finalizes encoder, commits command buffer, and waits until GPU completes.
            let status = unsafe {
                msg_void(enc, sel_end);
                msg_void(cmd, sel(b"commit\0"));
                wait_command_buffer_cooperative(cmd);
                msg_usize(cmd, sel(b"status\0"))
            };
            if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
                let message = unsafe { nserror_description(msg_id(cmd, sel(b"error\0"))) };
                return Err(MetalError::ExecutionFailed { message });
            }
            Ok(())
        }
    }
}

#[cfg(all(target_vendor = "apple", not(miri)))]
pub(super) use apple::{DeviceInfo, RawDevice, RawPipeline, RawSharedBuffer};
