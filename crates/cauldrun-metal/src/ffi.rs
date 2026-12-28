//! Quarantined Objective-C and `Metal.framework` FFI layer (`#[cfg(all(target_vendor = "apple", not(miri)))]`).
//!
//! All `unsafe extern "C"` symbols (`MTLCreateSystemDefaultDevice`, `objc_getClass`,
//! `sel_registerName`, `objc_msgSend`, `objc_autoreleasePoolPush`, `objc_autoreleasePoolPop`,
//! `dispatch_data_create`, `dispatch_release`, `sysctlbyname`) and raw Objective-C message sends
//! live exclusively in this module. Sibling modules (`context`, `buffer`, `arena`, `dispatch`)
//! interact only through typed RAII handles.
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
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::Path;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    type Id = *mut c_void;
    type Sel = *mut c_void;
    type Class = *mut c_void;

    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
    const MTL_COMMAND_BUFFER_STATUS_ERROR: usize = 5;
    const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
    const MTL_PIPELINE_OPTION_NONE: usize = 0;
    const MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS: usize = 1 << 2;
    const MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH: usize = 1 << 5;
    const MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH_THREADS: usize = 1 << 6;
    const MTL_RESOURCE_USAGE_READ_WRITE: usize = (1 << 0) | (1 << 1);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NsRange {
        location: usize,
        length: usize,
    }

    static TMP_ARCHIVE_SEQ: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
        fn objc_getClass(name: *const c_char) -> Class;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
        fn dispatch_data_create(
            buffer: *const c_void,
            size: usize,
            queue: *mut c_void,
            destructor: *const c_void,
        ) -> *mut c_void;
        fn dispatch_release(object: *mut c_void);
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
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

    /// RAII guard for a `+1` retained Objective-C object handle inside FFI helper routines.
    struct OwnedId(Id);

    impl OwnedId {
        #[inline]
        fn as_raw(&self) -> Id {
            self.0
        }

        #[inline]
        fn into_raw(mut self) -> Id {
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
    struct HotSelectors {
        cmd_buf_unretained: Sel,
        cmd_buf_retained: Sel,
        compute_encoder: Sel,
        blit_encoder: Sel,
        use_resources: Sel,
        exec_icb: Sel,
        optimize_icb: Sel,
        end_encoding: Sel,
        commit: Sel,
        wait_until_completed: Sel,
        status: Sel,
        error: Sel,
        retain: Sel,
        release: Sel,
        gpu_start_time: Sel,
        gpu_end_time: Sel,
        set_pso: Sel,
        set_buf: Sel,
        set_bytes: Sel,
        set_tgmem: Sel,
        barrier: Sel,
        disp_threads: Sel,
        disp_groups: Sel,
        responds_to_selector: Sel,
        new_buffer_with_length_options: Sel,
        contents: Sel,
    }

    // SAFETY: Objective-C `SEL` pointers are immutable process-wide interned pointers.
    unsafe impl Send for HotSelectors {}
    unsafe impl Sync for HotSelectors {}

    static HOT_SEL: OnceLock<HotSelectors> = OnceLock::new();

    #[inline]
    fn hot_sel() -> &'static HotSelectors {
        HOT_SEL.get_or_init(|| {
            // SAFETY: Every literal is a static NUL-terminated ASCII selector name.
            unsafe {
                HotSelectors {
                    cmd_buf_unretained: sel(b"commandBufferWithUnretainedReferences\0"),
                    cmd_buf_retained: sel(b"commandBuffer\0"),
                    compute_encoder: sel(b"computeCommandEncoder\0"),
                    blit_encoder: sel(b"blitCommandEncoder\0"),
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
                    responds_to_selector: sel(b"respondsToSelector:\0"),
                    new_buffer_with_length_options: sel(b"newBufferWithLength:options:\0"),
                    contents: sel(b"contents\0"),
                }
            }
        })
    }

    /// Cached Objective-C class and selectors for hardware `MTLIndirectCommandBuffer` construction,
    /// avoiding repeated `sel_registerName` and `objc_getClass` lookups on graph preparation.
    struct IcbSelectors {
        desc_cls: Class,
        alloc: Sel,
        init: Sel,
        set_command_types: Sel,
        set_inherit_pipeline_state: Sel,
        set_inherit_buffers: Sel,
        set_max_kernel_buffer_bind_count: Sel,
        set_max_kernel_threadgroup_memory_bind_count: Sel,
        new_icb: Sel,
        cmd_at_index: Sel,
        set_kernel_buffer: Sel,
        set_barrier: Sel,
        disp_groups: Sel,
        disp_threads: Sel,
    }

    // SAFETY: Objective-C `Class` and `SEL` pointers are immutable process-wide interned pointers.
    unsafe impl Send for IcbSelectors {}
    unsafe impl Sync for IcbSelectors {}

    static ICB_SEL: OnceLock<IcbSelectors> = OnceLock::new();

    #[inline]
    fn icb_sel() -> &'static IcbSelectors {
        ICB_SEL.get_or_init(|| {
            // SAFETY: Every literal is a static NUL-terminated ASCII Objective-C class/selector.
            unsafe {
                IcbSelectors {
                    desc_cls: objc_getClass(c"MTLIndirectCommandBufferDescriptor".as_ptr()),
                    alloc: sel(b"alloc\0"),
                    init: sel(b"init\0"),
                    set_command_types: sel(b"setCommandTypes:\0"),
                    set_inherit_pipeline_state: sel(b"setInheritPipelineState:\0"),
                    set_inherit_buffers: sel(b"setInheritBuffers:\0"),
                    set_max_kernel_buffer_bind_count: sel(b"setMaxKernelBufferBindCount:\0"),
                    set_max_kernel_threadgroup_memory_bind_count: sel(
                        b"setMaxKernelThreadgroupMemoryBindCount:\0",
                    ),
                    new_icb: sel(
                        b"newIndirectCommandBufferWithDescriptor:maxCommandCount:options:\0",
                    ),
                    cmd_at_index: sel(b"indirectComputeCommandAtIndex:\0"),
                    set_kernel_buffer: sel(b"setKernelBuffer:offset:atIndex:\0"),
                    set_barrier: sel(b"setBarrier\0"),
                    disp_groups: sel(b"concurrentDispatchThreadgroups:threadsPerThreadgroup:\0"),
                    disp_threads: sel(b"concurrentDispatchThreads:threadsPerThreadgroup:\0"),
                }
            }
        })
    }

    static SUPPORTS_GPU_TIMESTAMPS: OnceLock<bool> = OnceLock::new();
    static SUPPORTS_MEMORY_BARRIER: OnceLock<bool> = OnceLock::new();
    static SUPPORTS_NEW_ICB: OnceLock<bool> = OnceLock::new();
    static SUPPORTS_MAX_KBUF_BIND: OnceLock<bool> = OnceLock::new();
    static SUPPORTS_MAX_TGMEM_BIND: OnceLock<bool> = OnceLock::new();
    static SUPPORTS_CMD_AT_INDEX: OnceLock<bool> = OnceLock::new();
    static SUPPORTS_OPTIMIZE_ICB: OnceLock<bool> = OnceLock::new();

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
    unsafe fn msg_f64(obj: Id, s: Sel) -> f64 {
        // SAFETY: `CFTimeInterval` (`double` / `f64`) returns in FP register (`d0` on arm64,
        // `xmm0` on x86_64) via standard non-variadic `objc_msgSend`.
        let f: unsafe extern "C" fn(Id, Sel) -> f64 =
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
        unsafe { f(obj, hot_sel().responds_to_selector, target) != 0 }
    }

    #[inline]
    unsafe fn objc_release(obj: Id) {
        if !obj.is_null() {
            // SAFETY: Releases one retained Objective-C reference on a non-null object.
            unsafe { msg_void(obj, hot_sel().release) };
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

    /// Create an autoreleased `NSURL*` from a filesystem path. Caller must hold an [`AutoreleasePool`].
    unsafe fn file_url_for_path(path: &Path) -> Result<Id, MetalError> {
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

    /// Query the Apple OS build string (`kern.osversion`) used to invalidate binary archives
    /// automatically across macOS / Metal compiler upgrades.
    fn os_build_version() -> String {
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
    unsafe fn query_gpu_timestamps(cmd: Id) -> (f64, f64) {
        let s = hot_sel();
        let supported = *SUPPORTS_GPU_TIMESTAMPS.get_or_init(|| {
            // SAFETY: Probes optional timestamp selectors once per process.
            unsafe {
                responds_to_selector(cmd, s.gpu_start_time)
                    && responds_to_selector(cmd, s.gpu_end_time)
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
    unsafe fn wait_command_buffer_cooperative(cmd: Id) {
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

    /// Encode `passes` into one serial `MTLComputeCommandEncoder` on `cmd` and call `endEncoding`.
    ///
    /// # Safety
    /// Caller guarantees valid `cmd` (`MTLCommandBuffer`), shader ABI, bounds, alignment,
    /// non-zero grid/threadgroup dimensions, and buffer lifetimes covering GPU execution.
    unsafe fn encode_passes_into_cmd(
        cmd: Id,
        passes: &[MetalDispatchSpec<'_>],
    ) -> Result<(), MetalError> {
        // SAFETY: Look up `MTLComputeCommandEncoder` selectors and transmute `objc_msgSend`
        // to each exact non-variadic Objective-C method signature.
        let s = hot_sel();
        let (
            sel_enc,
            sel_set_pso,
            sel_set_buf,
            sel_set_bytes,
            sel_set_tgmem,
            sel_barrier,
            sel_disp_threads,
            sel_disp_groups,
            sel_end,
            fn_set_pso,
            fn_set_buf,
            fn_set_bytes,
            fn_set_tgmem,
            fn_barrier,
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
            let fn_barrier: unsafe extern "C" fn(Id, Sel, usize) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
                std::mem::transmute(objc_msgSend as *const ());

            (
                s.compute_encoder,
                s.set_pso,
                s.set_buf,
                s.set_bytes,
                s.set_tgmem,
                s.barrier,
                s.disp_threads,
                s.disp_groups,
                s.end_encoding,
                fn_set_pso,
                fn_set_buf,
                fn_set_bytes,
                fn_set_tgmem,
                fn_barrier,
                fn_dispatch,
            )
        };

        // Encode all passes into ONE serial `MTLComputeCommandEncoder`.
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
            // and non-zero dispatch dimensions.
            unsafe {
                if pass.memory_barrier {
                    let has_memory_barrier = *SUPPORTS_MEMORY_BARRIER.get_or_init(|| {
                        // SAFETY: Probes optional `memoryBarrierWithScope:` selector once per process.
                        responds_to_selector(enc, sel_barrier)
                    });
                    if has_memory_barrier {
                        fn_barrier(enc, sel_barrier, MTL_BARRIER_SCOPE_BUFFERS);
                    }
                }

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

        // SAFETY: Finalizes compute encoder before command buffer commit.
        unsafe { msg_void(enc, sel_end) };
        Ok(())
    }

    pub(crate) struct DeviceInfo {
        pub(crate) name: String,
        pub(crate) os_build: String,
        pub(crate) unified_memory: bool,
        pub(crate) recommended_max_working_set_bytes: u64,
        pub(crate) max_threadgroup_memory_bytes: usize,
    }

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
        cmd: Id,
        submitted_at: Instant,
        waited: bool,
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
        raw: Id,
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
        unsafe fn from_owned_pso(pso: OwnedId) -> Self {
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
        icb: Id,
        command_count: usize,
        used_buffers: Vec<Id>,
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

            let _opts_guard = OwnedId(opts_obj);
            let mut err_obj: Id = std::ptr::null_mut();
            // SAFETY: `-[MTLDevice newLibraryWithSource:options:error:]` takes `(Id, Sel, Id, Id, *mut Id) -> Id`.
            let new_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let lib = unsafe {
                new_lib(
                    self.device,
                    sel(b"newLibraryWithSource:options:error:\0"),
                    src_ns,
                    _opts_guard.as_raw(),
                    &mut err_obj,
                )
            };

            if lib.is_null() {
                let message = unsafe { nserror_description(err_obj) };
                return Err(MetalError::CompileFailed {
                    kernel: kernel_label.into(),
                    message,
                });
            }

            Ok(RawLibrary { raw: lib })
        }

        pub(crate) fn load_library_from_bytes(
            &self,
            kernel_label: &str,
            metallib_bytes: &[u8],
        ) -> Result<RawLibrary, MetalError> {
            if metallib_bytes.is_empty() {
                return Err(MetalError::InvalidArgument {
                    message: "metallib byte buffer must not be empty".into(),
                });
            }

            let _pool = AutoreleasePool::push();

            // SAFETY: `dispatch_data_create` with `NULL` queue and `NULL`
            // (`DISPATCH_DATA_DESTRUCTOR_DEFAULT`) copies `metallib_bytes` into a GCD-managed
            // `dispatch_data_t` object, released immediately after `newLibraryWithData:error:`.
            let data = unsafe {
                dispatch_data_create(
                    metallib_bytes.as_ptr().cast::<c_void>(),
                    metallib_bytes.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                )
            };
            if data.is_null() {
                return Err(MetalError::CompileFailed {
                    kernel: kernel_label.into(),
                    message: "dispatch_data_create returned null".into(),
                });
            }

            let mut err_obj: Id = std::ptr::null_mut();
            // SAFETY: `-[MTLDevice newLibraryWithData:error:]` takes `(Id, Sel, *mut c_void, *mut Id) -> Id`.
            let new_lib: unsafe extern "C" fn(Id, Sel, *mut c_void, *mut Id) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let lib = unsafe {
                new_lib(
                    self.device,
                    sel(b"newLibraryWithData:error:\0"),
                    data,
                    &mut err_obj,
                )
            };
            // SAFETY: Releases the GCD `dispatch_data_t` created above.
            unsafe { dispatch_release(data) };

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
            let func = self.lookup_function(lib, fn_name)?;

            // Prefer `MTLComputePipelineDescriptor` with `supportIndirectCommandBuffers = YES`
            // so compiled pipelines can participate directly in `MTLIndirectCommandBuffer` graphs.
            let pso_desc_cls = unsafe { objc_getClass(c"MTLComputePipelineDescriptor".as_ptr()) };
            let can_use_desc = !pso_desc_cls.is_null()
                && unsafe {
                    responds_to_selector(
                        self.device,
                        sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                    )
                };

            if can_use_desc {
                let (raw, pso_err) = unsafe {
                    let allocd = msg_id(pso_desc_cls, sel(b"alloc\0"));
                    let desc = OwnedId(if allocd.is_null() {
                        std::ptr::null_mut()
                    } else {
                        msg_id(allocd, sel(b"init\0"))
                    });

                    if desc.as_raw().is_null() {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    } else {
                        let fn_set_id: unsafe extern "C" fn(Id, Sel, Id) =
                            std::mem::transmute(objc_msgSend as *const ());
                        let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                            std::mem::transmute(objc_msgSend as *const ());
                        let fn_new_pso_desc: unsafe extern "C" fn(
                            Id,
                            Sel,
                            Id,
                            usize,
                            *mut Id,
                            *mut Id,
                        ) -> Id = std::mem::transmute(objc_msgSend as *const ());

                        fn_set_id(desc.as_raw(), sel(b"setComputeFunction:\0"), func.as_raw());
                        let sel_icb = sel(b"setSupportIndirectCommandBuffers:\0");
                        if responds_to_selector(desc.as_raw(), sel_icb) {
                            fn_set_bool(desc.as_raw(), sel_icb, 1);
                        }

                        let mut err: Id = std::ptr::null_mut();
                        let pso = fn_new_pso_desc(
                            self.device,
                            sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                            desc.as_raw(),
                            MTL_PIPELINE_OPTION_NONE,
                            std::ptr::null_mut(),
                            &mut err,
                        );
                        (pso, err)
                    }
                };

                if !raw.is_null() {
                    return Ok(unsafe { RawPipeline::from_owned_pso(OwnedId(raw)) });
                }

                // If descriptor creation failed on an older GPU, fall through to basic function
                // pipeline creation before returning an error.
                let _ = pso_err;
            }

            let mut pso_err: Id = std::ptr::null_mut();
            // SAFETY: `-[MTLDevice newComputePipelineStateWithFunction:error:]` takes `(Id, Sel, Id, *mut Id) -> Id`.
            let new_pso: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            let raw = unsafe {
                new_pso(
                    self.device,
                    sel(b"newComputePipelineStateWithFunction:error:\0"),
                    func.as_raw(),
                    &mut pso_err,
                )
            };
            if raw.is_null() {
                let message = unsafe { nserror_description(pso_err) };
                return Err(MetalError::CompileFailed {
                    kernel: fn_name.into(),
                    message,
                });
            }

            // SAFETY: `raw` is a newly created `+1` `MTLComputePipelineState`.
            Ok(unsafe { RawPipeline::from_owned_pso(OwnedId(raw)) })
        }

        /// Create compute pipelines for `fn_names` backed by an on-disk `MTLBinaryArchive` at
        /// `archive_path`. Returns `(pipelines, true)` on a verified binary-archive cache hit, or
        /// `(pipelines, false)` when pipelines were compiled and serialized into a fresh archive.
        pub(crate) fn create_compute_pipelines_cached(
            &self,
            lib: &RawLibrary,
            fn_names: &[&str],
            archive_path: &Path,
        ) -> Result<(Vec<RawPipeline>, bool), MetalError> {
            let _pool = AutoreleasePool::push();

            let mut funcs = Vec::with_capacity(fn_names.len());
            for &fn_name in fn_names {
                funcs.push(self.lookup_function(lib, fn_name)?);
            }

            // SAFETY: Probes optional macOS 11+ `MTLBinaryArchive` classes and selectors.
            let (arch_desc_cls, pso_desc_cls, ns_array_cls, supported) = unsafe {
                let arch_desc_cls = objc_getClass(c"MTLBinaryArchiveDescriptor".as_ptr());
                let pso_desc_cls = objc_getClass(c"MTLComputePipelineDescriptor".as_ptr());
                let ns_array_cls = objc_getClass(c"NSArray".as_ptr());
                let has_new_arch = responds_to_selector(
                    self.device,
                    sel(b"newBinaryArchiveWithDescriptor:error:\0"),
                );
                let has_new_pso = responds_to_selector(
                    self.device,
                    sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                );
                let ok = !arch_desc_cls.is_null()
                    && !pso_desc_cls.is_null()
                    && !ns_array_cls.is_null()
                    && has_new_arch
                    && has_new_pso;
                (arch_desc_cls, pso_desc_cls, ns_array_cls, ok)
            };

            if !supported {
                let mut out = Vec::with_capacity(fn_names.len());
                for &fn_name in fn_names {
                    out.push(self.create_compute_pipeline(lib, fn_name)?);
                }
                return Ok((out, false));
            }

            // SAFETY: Transmutes `objc_msgSend` for binary-archive and pipeline-descriptor calls.
            let (
                fn_set_id,
                fn_new_arch,
                fn_array_with_obj,
                fn_new_pso_desc,
                fn_add_fn,
                fn_serialize,
            ) = unsafe {
                let fn_set_id: unsafe extern "C" fn(Id, Sel, Id) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_new_arch: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_array_with_obj: unsafe extern "C" fn(Class, Sel, Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_new_pso_desc: unsafe extern "C" fn(
                    Id,
                    Sel,
                    Id,
                    usize,
                    *mut Id,
                    *mut Id,
                ) -> Id = std::mem::transmute(objc_msgSend as *const ());
                let fn_add_fn: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> i8 =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_serialize: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> i8 =
                    std::mem::transmute(objc_msgSend as *const ());

                (
                    fn_set_id,
                    fn_new_arch,
                    fn_array_with_obj,
                    fn_new_pso_desc,
                    fn_add_fn,
                    fn_serialize,
                )
            };

            // 1. Try loading an existing archive and strictly verifying hits via
            //    `MTLPipelineOptionFailOnBinaryArchiveMiss`.
            if archive_path.is_file()
                && let Ok(url) = unsafe { file_url_for_path(archive_path) }
            {
                let loaded_arch = unsafe {
                    let allocd = msg_id(arch_desc_cls, sel(b"alloc\0"));
                    let desc = OwnedId(if allocd.is_null() {
                        std::ptr::null_mut()
                    } else {
                        msg_id(allocd, sel(b"init\0"))
                    });

                    if !desc.as_raw().is_null() {
                        fn_set_id(desc.as_raw(), sel(b"setUrl:\0"), url);
                        let mut err: Id = std::ptr::null_mut();
                        let arch = fn_new_arch(
                            self.device,
                            sel(b"newBinaryArchiveWithDescriptor:error:\0"),
                            desc.as_raw(),
                            &mut err,
                        );
                        OwnedId(arch)
                    } else {
                        OwnedId(std::ptr::null_mut())
                    }
                };

                if !loaded_arch.as_raw().is_null() {
                    let arch_array = unsafe {
                        fn_array_with_obj(
                            ns_array_cls,
                            sel(b"arrayWithObject:\0"),
                            loaded_arch.as_raw(),
                        )
                    };

                    if !arch_array.is_null() {
                        let mut hit_pipes = Vec::with_capacity(fn_names.len());
                        let mut all_hit = true;

                        for func in &funcs {
                            let pso_raw = unsafe {
                                let allocd = msg_id(pso_desc_cls, sel(b"alloc\0"));
                                let pso_desc = OwnedId(if allocd.is_null() {
                                    std::ptr::null_mut()
                                } else {
                                    msg_id(allocd, sel(b"init\0"))
                                });

                                if pso_desc.as_raw().is_null() {
                                    std::ptr::null_mut()
                                } else {
                                    fn_set_id(
                                        pso_desc.as_raw(),
                                        sel(b"setComputeFunction:\0"),
                                        func.as_raw(),
                                    );
                                    let sel_icb = sel(b"setSupportIndirectCommandBuffers:\0");
                                    if responds_to_selector(pso_desc.as_raw(), sel_icb) {
                                        let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                                            std::mem::transmute(objc_msgSend as *const ());
                                        fn_set_bool(pso_desc.as_raw(), sel_icb, 1);
                                    }
                                    fn_set_id(
                                        pso_desc.as_raw(),
                                        sel(b"setBinaryArchives:\0"),
                                        arch_array,
                                    );
                                    let mut pso_err: Id = std::ptr::null_mut();
                                    fn_new_pso_desc(
                                        self.device,
                                        sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                                        pso_desc.as_raw(),
                                        MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS,
                                        std::ptr::null_mut(),
                                        &mut pso_err,
                                    )
                                }
                            };

                            if pso_raw.is_null() {
                                all_hit = false;
                                break;
                            }

                            hit_pipes
                                .push(unsafe { RawPipeline::from_owned_pso(OwnedId(pso_raw)) });
                        }

                        if all_hit {
                            return Ok((hit_pipes, true));
                        }
                    }
                }
            }

            // 2. Cache miss (or stale/corrupt file): compile pipelines and populate a fresh archive.
            let fresh_arch = unsafe {
                let allocd = msg_id(arch_desc_cls, sel(b"alloc\0"));
                let desc = OwnedId(if allocd.is_null() {
                    std::ptr::null_mut()
                } else {
                    msg_id(allocd, sel(b"init\0"))
                });

                if !desc.as_raw().is_null() {
                    let mut err: Id = std::ptr::null_mut();
                    let arch = fn_new_arch(
                        self.device,
                        sel(b"newBinaryArchiveWithDescriptor:error:\0"),
                        desc.as_raw(),
                        &mut err,
                    );
                    OwnedId(arch)
                } else {
                    OwnedId(std::ptr::null_mut())
                }
            };

            let mut out = Vec::with_capacity(fn_names.len());
            let mut added_any = false;

            for (&fn_name, func) in fn_names.iter().zip(funcs.iter()) {
                let (pso_raw, pso_err) = unsafe {
                    let allocd = msg_id(pso_desc_cls, sel(b"alloc\0"));
                    let pso_desc = OwnedId(if allocd.is_null() {
                        std::ptr::null_mut()
                    } else {
                        msg_id(allocd, sel(b"init\0"))
                    });

                    if pso_desc.as_raw().is_null() {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    } else {
                        fn_set_id(
                            pso_desc.as_raw(),
                            sel(b"setComputeFunction:\0"),
                            func.as_raw(),
                        );
                        let sel_icb = sel(b"setSupportIndirectCommandBuffers:\0");
                        if responds_to_selector(pso_desc.as_raw(), sel_icb) {
                            let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                                std::mem::transmute(objc_msgSend as *const ());
                            fn_set_bool(pso_desc.as_raw(), sel_icb, 1);
                        }

                        if !fresh_arch.as_raw().is_null() {
                            let mut add_err: Id = std::ptr::null_mut();
                            let added = fn_add_fn(
                                fresh_arch.as_raw(),
                                sel(b"addComputePipelineFunctionsWithDescriptor:error:\0"),
                                pso_desc.as_raw(),
                                &mut add_err,
                            );
                            if added != 0 {
                                added_any = true;
                            }
                        }

                        let mut pso_err: Id = std::ptr::null_mut();
                        let pso = fn_new_pso_desc(
                            self.device,
                            sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                            pso_desc.as_raw(),
                            MTL_PIPELINE_OPTION_NONE,
                            std::ptr::null_mut(),
                            &mut pso_err,
                        );
                        (pso, pso_err)
                    }
                };

                if pso_raw.is_null() {
                    let message = unsafe { nserror_description(pso_err) };
                    return Err(MetalError::CompileFailed {
                        kernel: fn_name.into(),
                        message,
                    });
                }

                out.push(unsafe { RawPipeline::from_owned_pso(OwnedId(pso_raw)) });
            }

            // Best-effort atomic serialization into `archive_path` (temp file + rename).
            if added_any
                && !fresh_arch.as_raw().is_null()
                && let Some(parent) = archive_path.parent()
                && std::fs::create_dir_all(parent).is_ok()
            {
                let seq = TMP_ARCHIVE_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp_name = format!(
                    ".{}.tmp.{}.{seq}",
                    archive_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("archive"),
                    std::process::id(),
                );
                let tmp_path = parent.join(tmp_name);

                if let Ok(tmp_url) = unsafe { file_url_for_path(&tmp_path) } {
                    let mut ser_err: Id = std::ptr::null_mut();
                    let ok = unsafe {
                        fn_serialize(
                            fresh_arch.as_raw(),
                            sel(b"serializeToURL:error:\0"),
                            tmp_url,
                            &mut ser_err,
                        ) != 0
                    };

                    if ok {
                        if std::fs::rename(&tmp_path, archive_path).is_err() {
                            let _ = std::fs::remove_file(&tmp_path);
                        }
                    } else {
                        let _ = std::fs::remove_file(&tmp_path);
                    }
                }
            }

            Ok((out, false))
        }

        fn lookup_function(&self, lib: &RawLibrary, fn_name: &str) -> Result<OwnedId, MetalError> {
            // SAFETY: Caller holds an active `AutoreleasePool`.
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

            Ok(OwnedId(func))
        }

        pub(crate) fn dispatch_empty_noop(&self) -> Result<RawTiming, MetalError> {
            let _pool = AutoreleasePool::push();
            let s = hot_sel();
            let t0 = Instant::now();

            // SAFETY: `commandBufferWithUnretainedReferences` returns an autoreleased `MTLCommandBuffer`.
            let cmd = unsafe { msg_id(self.queue, s.cmd_buf_unretained) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer".into(),
                });
            }

            // SAFETY: Commits empty command buffer and blocks until GPU completion.
            let status = unsafe {
                msg_void(cmd, s.commit);
                wait_command_buffer_cooperative(cmd);
                msg_usize(cmd, s.status)
            };
            let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

            if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
                let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
                return Err(MetalError::ExecutionFailed { message });
            }

            let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

            Ok(RawTiming {
                gpu_start_s,
                gpu_end_s,
                wall_elapsed_us,
            })
        }

        /// Encode `passes` into a single serial `MTLComputeCommandEncoder` + `MTLCommandBuffer`
        /// and synchronously wait for completion, returning hardware GPU and wall-clock timings.
        ///
        /// # Safety
        /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
        /// dimensions, and exclusive access to written buffers until return.
        pub(crate) unsafe fn encode_and_wait_passes(
            &self,
            passes: &[MetalDispatchSpec<'_>],
        ) -> Result<RawTiming, MetalError> {
            let _pool = AutoreleasePool::push();
            let s = hot_sel();
            let t0 = Instant::now();

            // SAFETY: Allocates an autoreleased command buffer within `_pool`.
            let cmd = unsafe { msg_id(self.queue, s.cmd_buf_unretained) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer".into(),
                });
            }

            // SAFETY: Caller verified dispatch contracts for all passes.
            unsafe { encode_passes_into_cmd(cmd, passes)? };

            // SAFETY: Commits command buffer and waits until GPU completes.
            let status = unsafe {
                msg_void(cmd, s.commit);
                wait_command_buffer_cooperative(cmd);
                msg_usize(cmd, s.status)
            };
            let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

            if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
                let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
                return Err(MetalError::ExecutionFailed { message });
            }

            let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

            Ok(RawTiming {
                gpu_start_s,
                gpu_end_s,
                wall_elapsed_us,
            })
        }

        /// Attempt to build a pre-encoded `MTLIndirectCommandBuffer` graph for `passes`.
        ///
        /// Returns `Some(RawIndirectGraph)` when the device and every pass support Metal compute
        /// ICBs (non-empty `passes`, no inline `setBytes`, and all pipelines compiled with
        /// `supportIndirectCommandBuffers = YES`), or `None` so callers fall back cleanly to
        /// direct serial command encoding.
        ///
        /// # Safety
        /// Every pipeline and `SharedMetalBuffer` referenced by `passes` must remain alive and
        /// uphold race-free exclusive output access across every subsequent replay of the returned
        /// graph.
        pub(crate) unsafe fn try_build_indirect_graph(
            &self,
            passes: &[MetalDispatchSpec<'_>],
        ) -> Option<RawIndirectGraph> {
            if passes.is_empty() {
                return None;
            }

            let mut cmd_types: usize = 0;
            let mut max_buf_bind: usize = 0;
            let mut max_tgmem_bind: usize = 0;
            let mut used_buffers: Vec<Id> = Vec::new();

            for pass in passes {
                if !pass.bytes.is_empty()
                    || !pass
                        .pipeline
                        .raw_pipeline()
                        .supports_indirect_command_buffers
                {
                    return None;
                }

                cmd_types |= if pass.dispatch_by_threadgroups {
                    MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH
                } else {
                    MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH_THREADS
                };

                for b in pass.buffers {
                    max_buf_bind = max_buf_bind.max(b.index + 1);
                    let raw_buf = b.buffer.raw_buffer().raw;
                    if !used_buffers.contains(&raw_buf) {
                        used_buffers.push(raw_buf);
                    }
                }

                for &(idx, _) in pass.threadgroup_mem {
                    max_tgmem_bind = max_tgmem_bind.max(idx + 1);
                }
            }

            let _pool = AutoreleasePool::push();
            let icb_s = icb_sel();
            let desc_cls = icb_s.desc_cls;

            let supported = !desc_cls.is_null()
                && *SUPPORTS_NEW_ICB.get_or_init(|| {
                    // SAFETY: Probes optional device ICB factory selector once per process.
                    unsafe { responds_to_selector(self.device, icb_s.new_icb) }
                });
            if !supported {
                return None;
            }

            // SAFETY: Allocates descriptor, creates `MTLIndirectCommandBuffer`, and pre-encodes
            // each pass into its indexed `MTLIndirectComputeCommand`.
            let icb = unsafe {
                let allocd = msg_id(desc_cls, icb_s.alloc);
                let desc = OwnedId(if allocd.is_null() {
                    std::ptr::null_mut()
                } else {
                    msg_id(allocd, icb_s.init)
                });
                if desc.as_raw().is_null() {
                    return None;
                }

                let fn_set_usize: unsafe extern "C" fn(Id, Sel, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_new_icb: unsafe extern "C" fn(Id, Sel, Id, usize, usize) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());

                fn_set_usize(desc.as_raw(), icb_s.set_command_types, cmd_types);
                fn_set_bool(desc.as_raw(), icb_s.set_inherit_pipeline_state, 0);
                fn_set_bool(desc.as_raw(), icb_s.set_inherit_buffers, 0);

                let has_max_kbuf = *SUPPORTS_MAX_KBUF_BIND.get_or_init(|| {
                    responds_to_selector(desc.as_raw(), icb_s.set_max_kernel_buffer_bind_count)
                });
                if has_max_kbuf {
                    fn_set_usize(
                        desc.as_raw(),
                        icb_s.set_max_kernel_buffer_bind_count,
                        max_buf_bind.clamp(1, 31),
                    );
                }

                if max_tgmem_bind > 0 {
                    let has_max_tg = *SUPPORTS_MAX_TGMEM_BIND.get_or_init(|| {
                        responds_to_selector(
                            desc.as_raw(),
                            icb_s.set_max_kernel_threadgroup_memory_bind_count,
                        )
                    });
                    if has_max_tg {
                        fn_set_usize(
                            desc.as_raw(),
                            icb_s.set_max_kernel_threadgroup_memory_bind_count,
                            max_tgmem_bind.min(31),
                        );
                    }
                }

                let raw_icb = fn_new_icb(
                    self.device,
                    icb_s.new_icb,
                    desc.as_raw(),
                    passes.len(),
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                );
                if raw_icb.is_null() {
                    return None;
                }

                OwnedId(raw_icb)
            };

            // Pre-encode every compute pass once into the ICB.
            unsafe {
                let fn_cmd_at: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_pso: unsafe extern "C" fn(Id, Sel, Id) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_kbuf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_set_tgmem: unsafe extern "C" fn(Id, Sel, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let fn_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
                    std::mem::transmute(objc_msgSend as *const ());

                let s = hot_sel();
                let has_cmd_at = *SUPPORTS_CMD_AT_INDEX
                    .get_or_init(|| responds_to_selector(icb.as_raw(), icb_s.cmd_at_index));
                if !has_cmd_at {
                    return None;
                }

                for (idx, pass) in passes.iter().enumerate() {
                    let cmd = fn_cmd_at(icb.as_raw(), icb_s.cmd_at_index, idx);
                    if cmd.is_null() {
                        return None;
                    }

                    fn_set_pso(cmd, s.set_pso, pass.pipeline.raw_pipeline().raw);

                    for b in pass.buffers {
                        fn_set_kbuf(
                            cmd,
                            icb_s.set_kernel_buffer,
                            b.buffer.raw_buffer().raw,
                            b.offset,
                            b.index,
                        );
                    }

                    for &(tg_idx, tg_len) in pass.threadgroup_mem {
                        fn_set_tgmem(cmd, s.set_tgmem, tg_len, tg_idx);
                    }

                    if pass.memory_barrier {
                        msg_void(cmd, icb_s.set_barrier);
                    }

                    let disp_sel = if pass.dispatch_by_threadgroups {
                        icb_s.disp_groups
                    } else {
                        icb_s.disp_threads
                    };
                    fn_dispatch(cmd, disp_sel, pass.grid, pass.threadgroup);
                }
            }

            // One-time GPU-side optimization of the pre-encoded ICB so subsequent replays
            // avoid per-commit driver translation stalls on Apple GPUs.
            unsafe {
                let s = hot_sel();
                let opt_cmd = msg_id(self.queue, s.cmd_buf_unretained);
                if !opt_cmd.is_null() {
                    let blit = msg_id(opt_cmd, s.blit_encoder);
                    if !blit.is_null() {
                        let has_opt = *SUPPORTS_OPTIMIZE_ICB
                            .get_or_init(|| responds_to_selector(blit, s.optimize_icb));
                        if has_opt {
                            let fn_opt: unsafe extern "C" fn(Id, Sel, Id, NsRange) =
                                std::mem::transmute(objc_msgSend as *const ());
                            fn_opt(
                                blit,
                                s.optimize_icb,
                                icb.as_raw(),
                                NsRange {
                                    location: 0,
                                    length: passes.len(),
                                },
                            );
                            msg_void(blit, s.end_encoding);
                            msg_void(opt_cmd, s.commit);
                            msg_void(opt_cmd, s.wait_until_completed);
                        } else {
                            msg_void(blit, s.end_encoding);
                        }
                    }
                }
            }

            Some(RawIndirectGraph {
                icb: icb.into_raw(),
                command_count: passes.len(),
                used_buffers,
            })
        }

        #[inline]
        unsafe fn encode_indirect_graph_into_cmd(
            cmd: Id,
            graph: &RawIndirectGraph,
        ) -> Result<(), MetalError> {
            let s = hot_sel();
            // SAFETY: Allocates compute encoder within caller's autorelease pool.
            let enc = unsafe { msg_id(cmd, s.compute_encoder) };
            if enc.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to create MTLComputeCommandEncoder for indirect graph".into(),
                });
            }

            // SAFETY: Declares residency/hazard usage for all referenced buffers in a single
            // batched `useResources:count:usage:` call, then replays the entire pre-encoded ICB.
            unsafe {
                if !graph.used_buffers.is_empty() {
                    let fn_use_res_batch: unsafe extern "C" fn(Id, Sel, *const Id, usize, usize) =
                        std::mem::transmute(objc_msgSend as *const ());
                    fn_use_res_batch(
                        enc,
                        s.use_resources,
                        graph.used_buffers.as_ptr(),
                        graph.used_buffers.len(),
                        MTL_RESOURCE_USAGE_READ_WRITE,
                    );
                }

                let fn_exec_icb: unsafe extern "C" fn(Id, Sel, Id, NsRange) =
                    std::mem::transmute(objc_msgSend as *const ());
                fn_exec_icb(
                    enc,
                    s.exec_icb,
                    graph.icb,
                    NsRange {
                        location: 0,
                        length: graph.command_count,
                    },
                );
                msg_void(enc, s.end_encoding);
            }

            Ok(())
        }

        /// Replay a pre-encoded [`RawIndirectGraph`] in one `executeCommandsInBuffer:withRange:`
        /// call and wait cooperatively for completion, returning hardware GPU & wall-clock timing.
        ///
        /// # Safety
        /// Caller guarantees every resource referenced inside `graph` remains alive and unaliased
        /// on the CPU until return.
        pub(crate) unsafe fn execute_indirect_graph(
            &self,
            graph: &RawIndirectGraph,
        ) -> Result<RawTiming, MetalError> {
            let _pool = AutoreleasePool::push();
            let s = hot_sel();
            let t0 = Instant::now();

            // SAFETY: Allocates an autoreleased command buffer within `_pool`.
            let cmd = unsafe { msg_id(self.queue, s.cmd_buf_unretained) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer for indirect graph".into(),
                });
            }

            // SAFETY: Caller guarantees resource lifetimes for the duration of execution.
            unsafe { Self::encode_indirect_graph_into_cmd(cmd, graph)? };

            // SAFETY: Commits command buffer and waits cooperatively for completion.
            let status = unsafe {
                msg_void(cmd, s.commit);
                wait_command_buffer_cooperative(cmd);
                msg_usize(cmd, s.status)
            };

            let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
                let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
                return Err(MetalError::ExecutionFailed { message });
            }

            let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };
            Ok(RawTiming {
                gpu_start_s,
                gpu_end_s,
                wall_elapsed_us,
            })
        }

        /// Replay a pre-encoded [`RawIndirectGraph`] asynchronously, returning a [`RawFlight`].
        ///
        /// # Safety
        /// Caller guarantees every resource referenced inside `graph` remains alive and unaliased
        /// on the CPU until the returned [`RawFlight`] completes.
        pub(crate) unsafe fn execute_indirect_graph_async(
            &self,
            graph: &RawIndirectGraph,
        ) -> Result<RawFlight, MetalError> {
            let _pool = AutoreleasePool::push();
            let s = hot_sel();
            let submitted_at = Instant::now();

            // SAFETY: Retained command buffer guarantees safety even if caller forgets `RawFlight`.
            let cmd = unsafe { msg_id(self.queue, s.cmd_buf_retained) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer for async indirect graph".into(),
                });
            }

            // SAFETY: Caller guarantees resource lifetimes until flight completion.
            unsafe { Self::encode_indirect_graph_into_cmd(cmd, graph)? };

            // SAFETY: Retain `+1` before committing so `cmd` outlives `_pool`.
            let retained = unsafe { msg_id(cmd, s.retain) };
            unsafe { msg_void(retained, s.commit) };

            Ok(RawFlight {
                cmd: retained,
                submitted_at,
                waited: false,
            })
        }

        /// Encode `passes` into one retained `MTLCommandBuffer`, commit immediately without
        /// blocking, and return a [`RawFlight`] completion handle.
        ///
        /// Uses `-[MTLCommandQueue commandBuffer]` (retained resource references) so even if a
        /// caller leaks the returned [`RawFlight`] via `std::mem::forget`, Metal keeps referenced
        /// buffers and pipelines alive until GPU completion.
        ///
        /// # Safety
        /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
        /// dimensions, and exclusive access to written buffers until the returned [`RawFlight`]
        /// finishes waiting.
        pub(crate) unsafe fn encode_and_commit_async(
            &self,
            passes: &[MetalDispatchSpec<'_>],
        ) -> Result<RawFlight, MetalError> {
            let _pool = AutoreleasePool::push();
            let s = hot_sel();
            let submitted_at = Instant::now();

            // SAFETY: `-[MTLCommandQueue commandBuffer]` returns an autoreleased `MTLCommandBuffer`
            // with retained references to bound buffers and pipelines.
            let cmd = unsafe { msg_id(self.queue, s.cmd_buf_retained) };
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "failed to allocate MTLCommandBuffer".into(),
                });
            }

            if !passes.is_empty() {
                // SAFETY: Caller verified dispatch contracts for all passes.
                unsafe { encode_passes_into_cmd(cmd, passes)? };
            }

            // SAFETY: Retain `+1` before committing so `cmd` outlives `_pool`.
            let retained = unsafe { msg_id(cmd, s.retain) };
            unsafe { msg_void(retained, s.commit) };

            Ok(RawFlight {
                cmd: retained,
                submitted_at,
                waited: false,
            })
        }
    }
}

#[cfg(all(target_vendor = "apple", not(miri)))]
pub(super) use apple::{
    DeviceInfo, RawDevice, RawFlight, RawIndirectGraph, RawPipeline, RawSharedBuffer, RawTiming,
};
