//! Quarantined dynamic C ABI FFI loader for AMD HIP (`amdhip64`) and `hiprtc`.
//!
//! Zero build-time ROCm SDK or `hipcc` dependencies: at runtime on Windows (`LoadLibraryExW`
//! / `GetProcAddress`) and Linux (`dlopen` / `dlsym`), this module probes the installed HIP
//! runtime and `hiprtc` shared libraries. On macOS, Miri, unsupported OSes, or hosts without
//! HIP drivers, initialization cleanly returns `None` without panicking.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod native {
    use crate::HipError;
    use crate::device::HipDeviceInfo;
    use std::cell::Cell;
    use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::Arc;

    pub(crate) const HIP_SUCCESS: c_int = 0;
    pub(crate) const HIP_ERROR_NOT_READY: c_int = 600;
    pub(crate) const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
    pub(crate) const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
    pub(crate) const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
    pub(crate) const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x0;
    pub(crate) const HIP_HOST_MALLOC_MAPPED: c_uint = 0x2;
    pub(crate) const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;
    pub(crate) const HIP_EVENT_DEFAULT: c_uint = 0x0;
    pub(crate) const HIP_EVENT_DISABLE_TIMING: c_uint = 0x02;
    pub(crate) const HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
    pub(crate) const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
    pub(crate) const HIP_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
    pub(crate) const HIP_GRAPH_NODE_TYPE_KERNEL: c_int = 0;

    pub(crate) const HIPRTC_SUCCESS: c_int = 0;

    /// Exact C ABI layout of ROCm `dim3` (`hip_runtime_api.h`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct RawDim3 {
        pub(crate) x: c_uint,
        pub(crate) y: c_uint,
        pub(crate) z: c_uint,
    }

    /// Exact C ABI layout of ROCm `hipKernelNodeParams` (`hip_runtime_api.h`, 64 bytes on 64-bit).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct RawHipKernelNodeParams {
        pub(crate) block_dim: RawDim3,
        pub(crate) extra: *mut *mut c_void,
        pub(crate) func: *mut c_void,
        pub(crate) grid_dim: RawDim3,
        pub(crate) kernel_params: *mut *mut c_void,
        pub(crate) shared_mem_bytes: c_uint,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<RawHipKernelNodeParams>() == 64);

    pub(crate) type HipStream = *mut c_void;
    pub(crate) type HipEvent = *mut c_void;
    pub(crate) type HipModule = *mut c_void;
    pub(crate) type HipFunction = *mut c_void;
    pub(crate) type HipGraphHandle = *mut c_void;
    pub(crate) type HipGraphExecHandle = *mut c_void;
    pub(crate) type HipGraphNodeHandle = *mut c_void;
    type HiprtcProgram = *mut c_void;

    thread_local! {
        static CURRENT_HIP_DEVICE: Cell<Option<i32>> = const { Cell::new(None) };
    }

    /// Exact C ABI layout of ROCm 6.0+/7.x `hipDeviceProp_tR0600` (`hipGetDevicePropertiesR0600`),
    /// with conservative trailing slack bytes for forward minor-version compatibility.
    #[repr(C)]
    struct RawHipDevicePropR0600 {
        name: [c_char; 256],
        uuid: [c_char; 16],
        luid: [c_char; 8],
        luid_device_node_mask: c_uint,
        total_global_mem: usize,
        shared_mem_per_block: usize,
        regs_per_block: c_int,
        warp_size: c_int,
        mem_pitch: usize,
        max_threads_per_block: c_int,
        max_threads_dim: [c_int; 3],
        max_grid_size: [c_int; 3],
        clock_rate: c_int,
        total_const_mem: usize,
        major: c_int,
        minor: c_int,
        texture_alignment: usize,
        texture_pitch_alignment: usize,
        device_overlap: c_int,
        multi_processor_count: c_int,
        kernel_exec_timeout_enabled: c_int,
        integrated: c_int,
        can_map_host_memory: c_int,
        compute_mode: c_int,
        max_texture_1d: c_int,
        max_texture_1d_mipmap: c_int,
        max_texture_1d_linear: c_int,
        max_texture_2d: [c_int; 2],
        max_texture_2d_mipmap: [c_int; 2],
        max_texture_2d_linear: [c_int; 3],
        max_texture_2d_gather: [c_int; 2],
        max_texture_3d: [c_int; 3],
        max_texture_3d_alt: [c_int; 3],
        max_texture_cubemap: c_int,
        max_texture_1d_layered: [c_int; 2],
        max_texture_2d_layered: [c_int; 3],
        max_texture_cubemap_layered: [c_int; 2],
        max_surface_1d: c_int,
        max_surface_2d: [c_int; 2],
        max_surface_3d: [c_int; 3],
        max_surface_1d_layered: [c_int; 2],
        max_surface_2d_layered: [c_int; 3],
        max_surface_cubemap: c_int,
        max_surface_cubemap_layered: [c_int; 2],
        surface_alignment: usize,
        concurrent_kernels: c_int,
        ecc_enabled: c_int,
        pci_bus_id: c_int,
        pci_device_id: c_int,
        pci_domain_id: c_int,
        tcc_driver: c_int,
        async_engine_count: c_int,
        unified_addressing: c_int,
        memory_clock_rate: c_int,
        memory_bus_width: c_int,
        l2_cache_size: c_int,
        persisting_l2_cache_max_size: c_int,
        max_threads_per_multi_processor: c_int,
        stream_priorities_supported: c_int,
        global_l1_cache_supported: c_int,
        local_l1_cache_supported: c_int,
        shared_mem_per_multiprocessor: usize,
        regs_per_multiprocessor: c_int,
        managed_memory: c_int,
        is_multi_gpu_board: c_int,
        multi_gpu_board_group_id: c_int,
        host_native_atomic_supported: c_int,
        single_to_double_precision_perf_ratio: c_int,
        pageable_memory_access: c_int,
        concurrent_managed_access: c_int,
        compute_preemption_supported: c_int,
        can_use_host_pointer_for_registered_mem: c_int,
        cooperative_launch: c_int,
        cooperative_multi_device_launch: c_int,
        shared_mem_per_block_optin: usize,
        pageable_memory_access_uses_host_page_tables: c_int,
        direct_managed_mem_access_from_host: c_int,
        max_blocks_per_multi_processor: c_int,
        access_policy_max_window_size: c_int,
        reserved_shared_mem_per_block: usize,
        host_register_supported: c_int,
        sparse_hip_array_supported: c_int,
        host_register_read_only_supported: c_int,
        timeline_semaphore_interop_supported: c_int,
        memory_pools_supported: c_int,
        gpu_direct_rdma_supported: c_int,
        gpu_direct_rdma_flush_writes_options: c_uint,
        gpu_direct_rdma_writes_ordering: c_int,
        memory_pool_supported_handle_types: c_uint,
        deferred_mapping_hip_array_supported: c_int,
        ipc_event_supported: c_int,
        cluster_launch: c_int,
        unified_function_pointers: c_int,
        reserved: [c_int; 63],
        hip_reserved: [c_int; 32],
        gcn_arch_name: [c_char; 256],
        max_shared_memory_per_multi_processor: usize,
        clock_instruction_rate: c_int,
        arch_bits: c_uint,
        hdp_mem_flush_cntl: *mut c_uint,
        hdp_reg_flush_cntl: *mut c_uint,
        cooperative_multi_device_unmatched_func: c_int,
        cooperative_multi_device_unmatched_grid_dim: c_int,
        cooperative_multi_device_unmatched_block_dim: c_int,
        cooperative_multi_device_unmatched_shared_mem: c_int,
        is_large_bar: c_int,
        asic_revision: c_int,
        _forward_pad: [u8; 256],
    }

    fn c_char_buf_to_string(buf: &[c_char]) -> String {
        let mut bytes = Vec::with_capacity(buf.len());
        for &c in buf {
            if c == 0 {
                break;
            }
            bytes.push(c as u8);
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    // ---- Dynamic shared library handle ----

    struct DynLib {
        handle: *mut c_void,
    }

    // SAFETY: OS shared-library handles (`HMODULE` / `dlopen` handle) are process-wide immutable
    // references once loaded; symbols are resolved via thread-safe `GetProcAddress` / `dlsym`.
    unsafe impl Send for DynLib {}
    unsafe impl Sync for DynLib {}

    #[cfg(target_os = "windows")]
    mod os_dl {
        use super::*;
        use std::os::windows::ffi::OsStrExt;

        const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
        const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

        unsafe extern "system" {
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
            fn LoadLibraryExW(
                lp_lib_file_name: *const u16,
                h_file: *mut c_void,
                dw_flags: u32,
            ) -> *mut c_void;
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
            fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
        }

        pub(super) fn load_path(path: &Path) -> Option<DynLib> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);
            // If loading by absolute path, include its parent directory in the DLL search path
            // so sibling ROCm runtime DLLs (`amd_comgr0702.dll`, `hiprtc-builtins0702.dll`)
            // resolve even when `ROCm\7.x\bin` is not on the process `PATH`.
            let handle = if path.is_absolute() {
                // SAFETY: NUL-terminated UTF-16 path with valid Win32 search flags.
                let h = unsafe {
                    LoadLibraryExW(
                        wide.as_ptr(),
                        ptr::null_mut(),
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                    )
                };
                if !h.is_null() {
                    h
                } else {
                    // SAFETY: Fallback plain `LoadLibraryW` with NUL-terminated UTF-16 path.
                    unsafe { LoadLibraryW(wide.as_ptr()) }
                }
            } else {
                // SAFETY: NUL-terminated UTF-16 module name searched via standard Win32 order.
                unsafe { LoadLibraryW(wide.as_ptr()) }
            };
            if handle.is_null() {
                None
            } else {
                Some(DynLib { handle })
            }
        }

        pub(super) unsafe fn symbol(lib: &DynLib, name: &[u8]) -> Option<*const c_void> {
            debug_assert!(name.last() == Some(&0));
            // SAFETY: `lib.handle` is a valid loaded `HMODULE` and `name` is NUL-terminated ASCII.
            let ptr = unsafe { GetProcAddress(lib.handle, name.as_ptr().cast::<c_char>()) };
            if ptr.is_null() { None } else { Some(ptr) }
        }

        pub(super) unsafe fn close(handle: *mut c_void) {
            if !handle.is_null() {
                // SAFETY: Matches a non-null `HMODULE` returned by `LoadLibraryW`/`LoadLibraryExW`.
                unsafe {
                    let _ = FreeLibrary(handle);
                }
            }
        }

        pub(super) fn rocm_search_dirs() -> Vec<PathBuf> {
            let mut dirs = Vec::new();
            for var in [
                "HIP_PATH",
                "ROCM_PATH",
                "HIP_PATH_72",
                "HIP_PATH_71",
                "HIP_PATH_70",
            ] {
                if let Ok(val) = std::env::var(var) {
                    let p = PathBuf::from(val.trim());
                    let bin = p.join("bin");
                    if bin.is_dir() && !dirs.contains(&bin) {
                        dirs.push(bin);
                    }
                    if p.is_dir() && !dirs.contains(&p) {
                        dirs.push(p);
                    }
                }
            }
            // Probe standard AMD ROCm Windows install root `C:\Program Files\AMD\ROCm\*` sorted
            // newest version first so ROCm 7.2 is preferred over older installations even when
            // `HIP_PATH` is not present in the active shell environment.
            let rocm_root = Path::new(r"C:\Program Files\AMD\ROCm");
            if let Ok(entries) = std::fs::read_dir(rocm_root) {
                let mut versions: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                versions.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
                for ver in versions {
                    let bin = ver.join("bin");
                    if bin.is_dir() && !dirs.contains(&bin) {
                        dirs.push(bin);
                    }
                }
            }
            dirs
        }

        pub(super) fn load_amdhip64() -> Option<DynLib> {
            // Try ROCm bin directories first (to keep amdhip64 and hiprtc versions matched),
            // then System32 / PATH bare names.
            let search_dirs = rocm_search_dirs();
            let bare_names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];
            for dir in &search_dirs {
                for name in bare_names {
                    let cand = dir.join(name);
                    if cand.is_file()
                        && let Some(lib) = load_path(&cand)
                    {
                        return Some(lib);
                    }
                }
            }
            for name in bare_names {
                if let Some(lib) = load_path(Path::new(name)) {
                    return Some(lib);
                }
            }
            None
        }

        pub(super) fn load_hiprtc() -> Option<DynLib> {
            let search_dirs = rocm_search_dirs();
            for dir in &search_dirs {
                // Scan `hiprtc*.dll` excluding `hiprtc-builtins*.dll`, newest version name first.
                if let Ok(entries) = std::fs::read_dir(dir) {
                    let mut cands: Vec<PathBuf> = entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                                return false;
                            };
                            let lower = fname.to_ascii_lowercase();
                            lower.starts_with("hiprtc")
                                && lower.ends_with(".dll")
                                && !lower.contains("builtins")
                        })
                        .collect();
                    cands.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
                    for cand in cands {
                        if let Some(lib) = load_path(&cand) {
                            return Some(lib);
                        }
                    }
                }
            }
            for name in [
                "hiprtc0702.dll",
                "hiprtc0701.dll",
                "hiprtc0700.dll",
                "hiprtc0604.dll",
                "hiprtc0602.dll",
                "hiprtc.dll",
            ] {
                if let Some(lib) = load_path(Path::new(name)) {
                    return Some(lib);
                }
            }
            None
        }
    }

    #[cfg(target_os = "linux")]
    mod os_dl {
        use super::*;

        const RTLD_LAZY: c_int = 1;
        const RTLD_LOCAL: c_int = 0;

        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
        }

        pub(super) fn load_path(path: &Path) -> Option<DynLib> {
            let cpath = CString::new(path.to_string_lossy().as_bytes()).ok()?;
            // SAFETY: NUL-terminated path with `RTLD_LAZY | RTLD_LOCAL`.
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                None
            } else {
                Some(DynLib { handle })
            }
        }

        pub(super) unsafe fn symbol(lib: &DynLib, name: &[u8]) -> Option<*const c_void> {
            debug_assert!(name.last() == Some(&0));
            // SAFETY: `lib.handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
            let ptr = unsafe { dlsym(lib.handle, name.as_ptr().cast::<c_char>()) };
            if ptr.is_null() {
                None
            } else {
                Some(ptr.cast_const())
            }
        }

        pub(super) unsafe fn close(handle: *mut c_void) {
            if !handle.is_null() {
                // SAFETY: Matches a non-null handle returned by `dlopen`.
                unsafe {
                    let _ = dlclose(handle);
                }
            }
        }

        fn rocm_lib_dirs() -> Vec<PathBuf> {
            let mut dirs = Vec::new();
            for var in ["ROCM_PATH", "HIP_PATH"] {
                if let Ok(val) = std::env::var(var) {
                    let p = PathBuf::from(val.trim()).join("lib");
                    if p.is_dir() && !dirs.contains(&p) {
                        dirs.push(p);
                    }
                }
            }
            for default in [
                "/opt/rocm/lib",
                "/opt/rocm/lib64",
                "/usr/lib/x86_64-linux-gnu",
            ] {
                let p = PathBuf::from(default);
                if p.is_dir() && !dirs.contains(&p) {
                    dirs.push(p);
                }
            }
            dirs
        }

        pub(super) fn load_amdhip64() -> Option<DynLib> {
            let names = ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"];
            for name in names {
                if let Some(lib) = load_path(Path::new(name)) {
                    return Some(lib);
                }
            }
            for dir in rocm_lib_dirs() {
                for name in names {
                    let cand = dir.join(name);
                    if cand.is_file()
                        && let Some(lib) = load_path(&cand)
                    {
                        return Some(lib);
                    }
                }
            }
            None
        }

        pub(super) fn load_hiprtc() -> Option<DynLib> {
            let names = ["libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"];
            for name in names {
                if let Some(lib) = load_path(Path::new(name)) {
                    return Some(lib);
                }
            }
            for dir in rocm_lib_dirs() {
                for name in names {
                    let cand = dir.join(name);
                    if cand.is_file()
                        && let Some(lib) = load_path(&cand)
                    {
                        return Some(lib);
                    }
                }
            }
            None
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            // SAFETY: Releases the OS dynamic library handle held uniquely by this `DynLib`.
            unsafe { os_dl::close(self.handle) };
        }
    }

    macro_rules! load_sym {
        ($lib:expr, $name:literal, $ty:ty) => {{
            let raw = unsafe { os_dl::symbol($lib, $name) }?;
            // SAFETY: The symbol name matches the exact C ABI signature `$ty` verified against
            // ROCm `hip_runtime_api.h` / `hiprtc.h`.
            unsafe { std::mem::transmute::<*const c_void, $ty>(raw) }
        }};
    }

    macro_rules! load_opt_sym {
        ($lib:expr, $name:literal, $ty:ty) => {{
            unsafe { os_dl::symbol($lib, $name) }.map(|raw| {
                // SAFETY: The symbol name matches the exact C ABI signature `$ty`.
                unsafe { std::mem::transmute::<*const c_void, $ty>(raw) }
            })
        }};
    }

    /// Dynamically resolved HIP runtime and `hiprtc` function table.
    pub(crate) struct HipSymbols {
        _hip_lib: DynLib,
        _rtc_lib: DynLib,
        hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
        hip_set_device: unsafe extern "C" fn(c_int) -> c_int,
        hip_get_device_properties_r0600:
            unsafe extern "C" fn(*mut RawHipDevicePropR0600, c_int) -> c_int,
        hip_get_error_string: unsafe extern "C" fn(c_int) -> *const c_char,
        hip_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> c_int>,
        hip_device_can_access_peer: Option<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>,
        hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
        hip_free: unsafe extern "C" fn(*mut c_void) -> c_int,
        hip_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
        hip_host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
        hip_host_get_device_pointer:
            Option<unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int>,
        hip_memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
        hip_memcpy_async:
            unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> c_int,
        hip_memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int,
        hip_memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int,
        hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int,
        hip_module_unload: unsafe extern "C" fn(HipModule) -> c_int,
        hip_module_get_function:
            unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int,
        hip_module_launch_kernel: unsafe extern "C" fn(
            HipFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            HipStream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> c_int,
        hip_func_get_attribute:
            Option<unsafe extern "C" fn(*mut c_int, c_int, HipFunction) -> c_int>,
        hip_stream_create_with_flags: unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int,
        hip_stream_destroy: unsafe extern "C" fn(HipStream) -> c_int,
        hip_stream_synchronize: unsafe extern "C" fn(HipStream) -> c_int,
        hip_stream_query: unsafe extern "C" fn(HipStream) -> c_int,
        hip_stream_wait_event: unsafe extern "C" fn(HipStream, HipEvent, c_uint) -> c_int,
        hip_stream_begin_capture: Option<unsafe extern "C" fn(HipStream, c_int) -> c_int>,
        hip_stream_end_capture:
            Option<unsafe extern "C" fn(HipStream, *mut HipGraphHandle) -> c_int>,
        hip_stream_is_capturing: Option<unsafe extern "C" fn(HipStream, *mut c_int) -> c_int>,
        hip_graph_destroy: Option<unsafe extern "C" fn(HipGraphHandle) -> c_int>,
        hip_graph_get_nodes: Option<
            unsafe extern "C" fn(HipGraphHandle, *mut HipGraphNodeHandle, *mut usize) -> c_int,
        >,
        hip_graph_node_get_type:
            Option<unsafe extern "C" fn(HipGraphNodeHandle, *mut c_int) -> c_int>,
        hip_graph_kernel_node_get_params:
            Option<unsafe extern "C" fn(HipGraphNodeHandle, *mut RawHipKernelNodeParams) -> c_int>,
        hip_graph_exec_kernel_node_set_params: Option<
            unsafe extern "C" fn(
                HipGraphExecHandle,
                HipGraphNodeHandle,
                *const RawHipKernelNodeParams,
            ) -> c_int,
        >,
        hip_graph_instantiate: Option<
            unsafe extern "C" fn(
                *mut HipGraphExecHandle,
                HipGraphHandle,
                *mut HipGraphNodeHandle,
                *mut c_char,
                usize,
            ) -> c_int,
        >,
        hip_graph_instantiate_with_flags:
            Option<unsafe extern "C" fn(*mut HipGraphExecHandle, HipGraphHandle, u64) -> c_int>,
        hip_graph_launch: Option<unsafe extern "C" fn(HipGraphExecHandle, HipStream) -> c_int>,
        hip_graph_upload: Option<unsafe extern "C" fn(HipGraphExecHandle, HipStream) -> c_int>,
        hip_graph_exec_destroy: Option<unsafe extern "C" fn(HipGraphExecHandle) -> c_int>,
        hip_event_create_with_flags: unsafe extern "C" fn(*mut HipEvent, c_uint) -> c_int,
        hip_event_destroy: unsafe extern "C" fn(HipEvent) -> c_int,
        hip_event_record: unsafe extern "C" fn(HipEvent, HipStream) -> c_int,
        hip_event_synchronize: unsafe extern "C" fn(HipEvent) -> c_int,
        hip_event_query: unsafe extern "C" fn(HipEvent) -> c_int,
        hip_event_elapsed_time: unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> c_int,
        hip_device_synchronize: unsafe extern "C" fn() -> c_int,

        hiprtc_create_program: unsafe extern "C" fn(
            *mut HiprtcProgram,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int,
        hiprtc_destroy_program: unsafe extern "C" fn(*mut HiprtcProgram) -> c_int,
        hiprtc_compile_program:
            unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int,
        hiprtc_get_program_log_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
        hiprtc_get_program_log: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
        hiprtc_get_code_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
        hiprtc_get_code: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
        hiprtc_get_error_string: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
        hiprtc_version: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int>,
    }

    // SAFETY: All function pointers are process-wide immutable C entry points backed by `_hip_lib`
    // and `_rtc_lib` which outlive every handle via `Arc<HipSymbols>`.
    unsafe impl Send for HipSymbols {}
    unsafe impl Sync for HipSymbols {}

    impl HipSymbols {
        pub(crate) fn load() -> Option<Arc<Self>> {
            let hip_lib = os_dl::load_amdhip64()?;
            let rtc_lib = os_dl::load_hiprtc()?;

            let syms = Self {
                hip_get_device_count: load_sym!(
                    &hip_lib,
                    b"hipGetDeviceCount\0",
                    unsafe extern "C" fn(*mut c_int) -> c_int
                ),
                hip_set_device: load_sym!(
                    &hip_lib,
                    b"hipSetDevice\0",
                    unsafe extern "C" fn(c_int) -> c_int
                ),
                hip_get_device_properties_r0600: load_sym!(
                    &hip_lib,
                    b"hipGetDevicePropertiesR0600\0",
                    unsafe extern "C" fn(*mut RawHipDevicePropR0600, c_int) -> c_int
                ),
                hip_get_error_string: load_sym!(
                    &hip_lib,
                    b"hipGetErrorString\0",
                    unsafe extern "C" fn(c_int) -> *const c_char
                ),
                hip_mem_get_info: load_opt_sym!(
                    &hip_lib,
                    b"hipMemGetInfo\0",
                    unsafe extern "C" fn(*mut usize, *mut usize) -> c_int
                ),
                hip_device_can_access_peer: load_opt_sym!(
                    &hip_lib,
                    b"hipDeviceCanAccessPeer\0",
                    unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int
                ),
                hip_malloc: load_sym!(
                    &hip_lib,
                    b"hipMalloc\0",
                    unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int
                ),
                hip_free: load_sym!(
                    &hip_lib,
                    b"hipFree\0",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                ),
                hip_host_malloc: load_sym!(
                    &hip_lib,
                    b"hipHostMalloc\0",
                    unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int
                ),
                hip_host_free: load_sym!(
                    &hip_lib,
                    b"hipHostFree\0",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                ),
                hip_host_get_device_pointer: load_opt_sym!(
                    &hip_lib,
                    b"hipHostGetDevicePointer\0",
                    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int
                ),
                hip_memcpy: load_sym!(
                    &hip_lib,
                    b"hipMemcpy\0",
                    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int
                ),
                hip_memcpy_async: load_sym!(
                    &hip_lib,
                    b"hipMemcpyAsync\0",
                    unsafe extern "C" fn(
                        *mut c_void,
                        *const c_void,
                        usize,
                        c_int,
                        HipStream,
                    ) -> c_int
                ),
                hip_memset: load_sym!(
                    &hip_lib,
                    b"hipMemset\0",
                    unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int
                ),
                hip_memset_async: load_sym!(
                    &hip_lib,
                    b"hipMemsetAsync\0",
                    unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int
                ),
                hip_module_load_data: load_sym!(
                    &hip_lib,
                    b"hipModuleLoadData\0",
                    unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int
                ),
                hip_module_unload: load_sym!(
                    &hip_lib,
                    b"hipModuleUnload\0",
                    unsafe extern "C" fn(HipModule) -> c_int
                ),
                hip_module_get_function: load_sym!(
                    &hip_lib,
                    b"hipModuleGetFunction\0",
                    unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int
                ),
                hip_module_launch_kernel: load_sym!(
                    &hip_lib,
                    b"hipModuleLaunchKernel\0",
                    unsafe extern "C" fn(
                        HipFunction,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        HipStream,
                        *mut *mut c_void,
                        *mut *mut c_void,
                    ) -> c_int
                ),
                hip_func_get_attribute: load_opt_sym!(
                    &hip_lib,
                    b"hipFuncGetAttribute\0",
                    unsafe extern "C" fn(*mut c_int, c_int, HipFunction) -> c_int
                ),
                hip_stream_create_with_flags: load_sym!(
                    &hip_lib,
                    b"hipStreamCreateWithFlags\0",
                    unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int
                ),
                hip_stream_destroy: load_sym!(
                    &hip_lib,
                    b"hipStreamDestroy\0",
                    unsafe extern "C" fn(HipStream) -> c_int
                ),
                hip_stream_synchronize: load_sym!(
                    &hip_lib,
                    b"hipStreamSynchronize\0",
                    unsafe extern "C" fn(HipStream) -> c_int
                ),
                hip_stream_query: load_sym!(
                    &hip_lib,
                    b"hipStreamQuery\0",
                    unsafe extern "C" fn(HipStream) -> c_int
                ),
                hip_stream_wait_event: load_sym!(
                    &hip_lib,
                    b"hipStreamWaitEvent\0",
                    unsafe extern "C" fn(HipStream, HipEvent, c_uint) -> c_int
                ),
                hip_stream_begin_capture: load_opt_sym!(
                    &hip_lib,
                    b"hipStreamBeginCapture\0",
                    unsafe extern "C" fn(HipStream, c_int) -> c_int
                ),
                hip_stream_end_capture: load_opt_sym!(
                    &hip_lib,
                    b"hipStreamEndCapture\0",
                    unsafe extern "C" fn(HipStream, *mut HipGraphHandle) -> c_int
                ),
                hip_stream_is_capturing: load_opt_sym!(
                    &hip_lib,
                    b"hipStreamIsCapturing\0",
                    unsafe extern "C" fn(HipStream, *mut c_int) -> c_int
                ),
                hip_graph_destroy: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphDestroy\0",
                    unsafe extern "C" fn(HipGraphHandle) -> c_int
                ),
                hip_graph_get_nodes: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphGetNodes\0",
                    unsafe extern "C" fn(
                        HipGraphHandle,
                        *mut HipGraphNodeHandle,
                        *mut usize,
                    ) -> c_int
                ),
                hip_graph_node_get_type: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphNodeGetType\0",
                    unsafe extern "C" fn(HipGraphNodeHandle, *mut c_int) -> c_int
                ),
                hip_graph_kernel_node_get_params: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphKernelNodeGetParams\0",
                    unsafe extern "C" fn(HipGraphNodeHandle, *mut RawHipKernelNodeParams) -> c_int
                ),
                hip_graph_exec_kernel_node_set_params: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphExecKernelNodeSetParams\0",
                    unsafe extern "C" fn(
                        HipGraphExecHandle,
                        HipGraphNodeHandle,
                        *const RawHipKernelNodeParams,
                    ) -> c_int
                ),
                hip_graph_instantiate: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphInstantiate\0",
                    unsafe extern "C" fn(
                        *mut HipGraphExecHandle,
                        HipGraphHandle,
                        *mut HipGraphNodeHandle,
                        *mut c_char,
                        usize,
                    ) -> c_int
                ),
                hip_graph_instantiate_with_flags: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphInstantiateWithFlags\0",
                    unsafe extern "C" fn(*mut HipGraphExecHandle, HipGraphHandle, u64) -> c_int
                ),
                hip_graph_launch: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphLaunch\0",
                    unsafe extern "C" fn(HipGraphExecHandle, HipStream) -> c_int
                ),
                hip_graph_upload: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphUpload\0",
                    unsafe extern "C" fn(HipGraphExecHandle, HipStream) -> c_int
                ),
                hip_graph_exec_destroy: load_opt_sym!(
                    &hip_lib,
                    b"hipGraphExecDestroy\0",
                    unsafe extern "C" fn(HipGraphExecHandle) -> c_int
                ),
                hip_event_create_with_flags: load_sym!(
                    &hip_lib,
                    b"hipEventCreateWithFlags\0",
                    unsafe extern "C" fn(*mut HipEvent, c_uint) -> c_int
                ),
                hip_event_destroy: load_sym!(
                    &hip_lib,
                    b"hipEventDestroy\0",
                    unsafe extern "C" fn(HipEvent) -> c_int
                ),
                hip_event_record: load_sym!(
                    &hip_lib,
                    b"hipEventRecord\0",
                    unsafe extern "C" fn(HipEvent, HipStream) -> c_int
                ),
                hip_event_synchronize: load_sym!(
                    &hip_lib,
                    b"hipEventSynchronize\0",
                    unsafe extern "C" fn(HipEvent) -> c_int
                ),
                hip_event_query: load_sym!(
                    &hip_lib,
                    b"hipEventQuery\0",
                    unsafe extern "C" fn(HipEvent) -> c_int
                ),
                hip_event_elapsed_time: load_sym!(
                    &hip_lib,
                    b"hipEventElapsedTime\0",
                    unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> c_int
                ),
                hip_device_synchronize: load_sym!(
                    &hip_lib,
                    b"hipDeviceSynchronize\0",
                    unsafe extern "C" fn() -> c_int
                ),
                hiprtc_create_program: load_sym!(
                    &rtc_lib,
                    b"hiprtcCreateProgram\0",
                    unsafe extern "C" fn(
                        *mut HiprtcProgram,
                        *const c_char,
                        *const c_char,
                        c_int,
                        *const *const c_char,
                        *const *const c_char,
                    ) -> c_int
                ),
                hiprtc_destroy_program: load_sym!(
                    &rtc_lib,
                    b"hiprtcDestroyProgram\0",
                    unsafe extern "C" fn(*mut HiprtcProgram) -> c_int
                ),
                hiprtc_compile_program: load_sym!(
                    &rtc_lib,
                    b"hiprtcCompileProgram\0",
                    unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int
                ),
                hiprtc_get_program_log_size: load_sym!(
                    &rtc_lib,
                    b"hiprtcGetProgramLogSize\0",
                    unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int
                ),
                hiprtc_get_program_log: load_sym!(
                    &rtc_lib,
                    b"hiprtcGetProgramLog\0",
                    unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int
                ),
                hiprtc_get_code_size: load_sym!(
                    &rtc_lib,
                    b"hiprtcGetCodeSize\0",
                    unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int
                ),
                hiprtc_get_code: load_sym!(
                    &rtc_lib,
                    b"hiprtcGetCode\0",
                    unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int
                ),
                hiprtc_get_error_string: load_opt_sym!(
                    &rtc_lib,
                    b"hiprtcGetErrorString\0",
                    unsafe extern "C" fn(c_int) -> *const c_char
                ),
                hiprtc_version: load_opt_sym!(
                    &rtc_lib,
                    b"hiprtcVersion\0",
                    unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int
                ),
                _hip_lib: hip_lib,
                _rtc_lib: rtc_lib,
            };
            Some(Arc::new(syms))
        }

        pub(crate) fn error_string(&self, code: c_int) -> String {
            // SAFETY: `hipGetErrorString` returns a static NUL-terminated ASCII string.
            let ptr = unsafe { (self.hip_get_error_string)(code) };
            if ptr.is_null() {
                format!("hipError({code})")
            } else {
                // SAFETY: Static C string owned by the loaded HIP library.
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            }
        }

        fn hiprtc_error_string(&self, code: c_int) -> String {
            if let Some(f) = self.hiprtc_get_error_string {
                // SAFETY: `hiprtcGetErrorString` returns a static NUL-terminated string.
                let ptr = unsafe { f(code) };
                if !ptr.is_null() {
                    // SAFETY: Static C string owned by `hiprtc`.
                    return unsafe { CStr::from_ptr(ptr) }
                        .to_string_lossy()
                        .into_owned();
                }
            }
            format!("hiprtcResult({code})")
        }

        pub(crate) fn check(&self, op: &str, code: c_int) -> Result<(), HipError> {
            if code == HIP_SUCCESS {
                Ok(())
            } else {
                Err(HipError::ExecutionFailed {
                    message: format!("{op} failed: {} (code {code})", self.error_string(code)),
                })
            }
        }

        /// Return `true` when all required HIP Graph capture & replay symbols are loaded.
        #[inline]
        pub(crate) fn supports_graphs(&self) -> bool {
            self.hip_stream_begin_capture.is_some()
                && self.hip_stream_end_capture.is_some()
                && self.hip_graph_destroy.is_some()
                && (self.hip_graph_instantiate.is_some()
                    || self.hip_graph_instantiate_with_flags.is_some())
                && self.hip_graph_launch.is_some()
                && self.hip_graph_exec_destroy.is_some()
        }

        /// Return `true` when in-place `HipGraphExec` kernel node parameter mutation symbols are loaded.
        #[inline]
        pub(crate) fn supports_graph_kernel_param_update(&self) -> bool {
            self.supports_graphs()
                && self.hip_graph_get_nodes.is_some()
                && self.hip_graph_node_get_type.is_some()
                && self.hip_graph_kernel_node_get_params.is_some()
                && self.hip_graph_exec_kernel_node_set_params.is_some()
        }

        /// Ensure the calling OS thread's active HIP device is `device_id`.
        #[inline]
        pub(crate) fn ensure_device(&self, device_id: i32) -> Result<(), HipError> {
            let need = CURRENT_HIP_DEVICE.with(|cell| cell.get() != Some(device_id));
            if need {
                // SAFETY: `device_id` was validated against `hipGetDeviceCount`.
                let rc = unsafe { (self.hip_set_device)(device_id as c_int) };
                self.check("hipSetDevice", rc)?;
                CURRENT_HIP_DEVICE.with(|cell| cell.set(Some(device_id)));
            }
            Ok(())
        }

        pub(crate) fn hiprtc_version(&self) -> (i32, i32) {
            if let Some(f) = self.hiprtc_version {
                let mut major: c_int = 0;
                let mut minor: c_int = 0;
                // SAFETY: Valid writable out-pointers.
                if unsafe { f(&mut major, &mut minor) } == HIPRTC_SUCCESS {
                    return (major, minor);
                }
            }
            (0, 0)
        }

        pub(crate) fn enumerate_devices(&self) -> Vec<HipDeviceInfo> {
            let mut count: c_int = 0;
            // SAFETY: Valid writable out-pointer.
            if unsafe { (self.hip_get_device_count)(&mut count) } != HIP_SUCCESS || count <= 0 {
                return Vec::new();
            }
            let mut out = Vec::with_capacity(count as usize);
            for dev in 0..count {
                // SAFETY: `RawHipDevicePropR0600` is plain zeroable C data with trailing slack.
                let mut prop: RawHipDevicePropR0600 = unsafe { std::mem::zeroed() };
                // SAFETY: Valid writable `RawHipDevicePropR0600` buffer and in-range ordinal `dev`.
                let rc = unsafe { (self.hip_get_device_properties_r0600)(&mut prop, dev) };
                if rc != HIP_SUCCESS {
                    continue;
                }
                let name = c_char_buf_to_string(&prop.name);
                let gcn_arch_name = c_char_buf_to_string(&prop.gcn_arch_name);
                out.push(HipDeviceInfo {
                    device_id: dev,
                    name,
                    gcn_arch_name,
                    major: prop.major,
                    minor: prop.minor,
                    wavefront_size: prop.warp_size.max(1) as u32,
                    multi_processor_count: prop.multi_processor_count.max(1) as u32,
                    shared_mem_per_block: prop.shared_mem_per_block,
                    shared_mem_per_multiprocessor: prop
                        .max_shared_memory_per_multi_processor
                        .max(prop.shared_mem_per_multiprocessor),
                    max_threads_per_block: prop.max_threads_per_block.max(1) as u32,
                    max_threads_dim: [
                        prop.max_threads_dim[0].max(1) as u32,
                        prop.max_threads_dim[1].max(1) as u32,
                        prop.max_threads_dim[2].max(1) as u32,
                    ],
                    max_grid_size: [
                        prop.max_grid_size[0].max(1) as u32,
                        prop.max_grid_size[1].max(1) as u32,
                        prop.max_grid_size[2].max(1) as u32,
                    ],
                    total_global_mem: prop.total_global_mem as u64,
                    l2_cache_size: prop.l2_cache_size.max(0) as usize,
                    clock_rate_khz: prop.clock_rate.max(0) as u32,
                    memory_clock_rate_khz: prop.memory_clock_rate.max(0) as u32,
                    memory_bus_width_bits: prop.memory_bus_width.max(0) as u32,
                    integrated: prop.integrated != 0,
                    large_bar: prop.is_large_bar != 0,
                    can_map_host_memory: prop.can_map_host_memory != 0,
                    async_engine_count: prop.async_engine_count.max(0) as u32,
                });
            }
            out
        }

        pub(crate) fn mem_info(&self, device_id: i32) -> Result<(u64, u64), HipError> {
            self.ensure_device(device_id)?;
            let Some(f) = self.hip_mem_get_info else {
                return Err(HipError::Unavailable);
            };
            let mut free: usize = 0;
            let mut total: usize = 0;
            // SAFETY: Valid writable out-pointers after binding `device_id`.
            let rc = unsafe { f(&mut free, &mut total) };
            self.check("hipMemGetInfo", rc)?;
            Ok((free as u64, total as u64))
        }

        pub(crate) fn can_access_peer(
            &self,
            device_id: i32,
            peer_device_id: i32,
        ) -> Result<bool, HipError> {
            if device_id < 0 || peer_device_id < 0 {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "invalid negative HIP device ordinal ({device_id}, {peer_device_id})"
                    ),
                });
            }
            if device_id == peer_device_id {
                return Ok(false);
            }
            let Some(f) = self.hip_device_can_access_peer else {
                return Ok(false);
            };
            let mut can_access: c_int = 0;
            // SAFETY: Valid writable out-pointer and non-negative HIP device ordinals.
            let rc = unsafe { f(&mut can_access, device_id as c_int, peer_device_id as c_int) };
            self.check("hipDeviceCanAccessPeer", rc)?;
            Ok(can_access != 0)
        }

        pub(crate) fn device_synchronize(&self, device_id: i32) -> Result<(), HipError> {
            self.ensure_device(device_id)?;
            // SAFETY: Synchronizes the active device for this thread.
            let rc = unsafe { (self.hip_device_synchronize)() };
            self.check("hipDeviceSynchronize", rc)
        }

        pub(crate) fn compile_hiprtc(
            &self,
            label: &str,
            source: &str,
            options: &[String],
        ) -> Result<Vec<u8>, HipError> {
            let c_src = CString::new(source).map_err(|_| HipError::InvalidArgument {
                message: "interior NUL byte in HIP source".into(),
            })?;
            let c_name =
                CString::new(format!("{label}.hip")).map_err(|_| HipError::InvalidArgument {
                    message: "interior NUL byte in HIP program name".into(),
                })?;
            let c_opts: Vec<CString> = options
                .iter()
                .map(|o| {
                    CString::new(o.as_str()).map_err(|_| HipError::InvalidArgument {
                        message: "interior NUL byte in hiprtc compile option".into(),
                    })
                })
                .collect::<Result<_, _>>()?;
            let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

            let mut prog: HiprtcProgram = ptr::null_mut();
            // SAFETY: Valid NUL-terminated source/name and zero header count.
            let rc = unsafe {
                (self.hiprtc_create_program)(
                    &mut prog,
                    c_src.as_ptr(),
                    c_name.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                )
            };
            if rc != HIPRTC_SUCCESS || prog.is_null() {
                return Err(HipError::CompileFailed {
                    kernel: label.into(),
                    message: format!(
                        "hiprtcCreateProgram failed: {}",
                        self.hiprtc_error_string(rc)
                    ),
                });
            }

            struct ProgGuard<'a> {
                syms: &'a HipSymbols,
                prog: HiprtcProgram,
            }
            impl Drop for ProgGuard<'_> {
                fn drop(&mut self) {
                    // SAFETY: Releases the `hiprtcProgram` created above exactly once.
                    unsafe {
                        let _ = (self.syms.hiprtc_destroy_program)(&mut self.prog);
                    }
                }
            }
            let guard = ProgGuard { syms: self, prog };

            // SAFETY: `guard.prog` is valid and `opt_ptrs` lives for the duration of this call.
            let comp_rc = unsafe {
                (self.hiprtc_compile_program)(
                    guard.prog,
                    opt_ptrs.len() as c_int,
                    if opt_ptrs.is_empty() {
                        ptr::null()
                    } else {
                        opt_ptrs.as_ptr()
                    },
                )
            };
            if comp_rc != HIPRTC_SUCCESS {
                let mut log_size: usize = 0;
                // SAFETY: Valid `hiprtcProgram` and out-pointer.
                let _ = unsafe { (self.hiprtc_get_program_log_size)(guard.prog, &mut log_size) };
                let log = if log_size > 0 {
                    let mut buf = vec![0u8; log_size + 1];
                    // SAFETY: `buf` has at least `log_size` writable bytes.
                    let _ = unsafe {
                        (self.hiprtc_get_program_log)(guard.prog, buf.as_mut_ptr().cast::<c_char>())
                    };
                    while buf.last() == Some(&0) {
                        buf.pop();
                    }
                    String::from_utf8_lossy(&buf).trim().to_string()
                } else {
                    self.hiprtc_error_string(comp_rc)
                };
                return Err(HipError::CompileFailed {
                    kernel: label.into(),
                    message: if log.is_empty() {
                        self.hiprtc_error_string(comp_rc)
                    } else {
                        log
                    },
                });
            }

            let mut code_size: usize = 0;
            // SAFETY: Compilation succeeded; queries code object size.
            let sz_rc = unsafe { (self.hiprtc_get_code_size)(guard.prog, &mut code_size) };
            if sz_rc != HIPRTC_SUCCESS || code_size == 0 {
                return Err(HipError::CompileFailed {
                    kernel: label.into(),
                    message: format!(
                        "hiprtcGetCodeSize failed: {}",
                        self.hiprtc_error_string(sz_rc)
                    ),
                });
            }
            let mut code = vec![0u8; code_size];
            // SAFETY: `code` has exact length `code_size`.
            let get_rc =
                unsafe { (self.hiprtc_get_code)(guard.prog, code.as_mut_ptr().cast::<c_char>()) };
            if get_rc != HIPRTC_SUCCESS {
                return Err(HipError::CompileFailed {
                    kernel: label.into(),
                    message: format!("hiprtcGetCode failed: {}", self.hiprtc_error_string(get_rc)),
                });
            }
            Ok(code)
        }
    }

    // ---- RAII Device Module ----

    pub(crate) struct RawModule {
        syms: Arc<HipSymbols>,
        device_id: i32,
        raw: HipModule,
    }

    // SAFETY: Loaded `hipModule_t` code objects are immutable across host threads once loaded.
    unsafe impl Send for RawModule {}
    unsafe impl Sync for RawModule {}

    impl RawModule {
        pub(crate) fn load_hsaco(
            syms: &Arc<HipSymbols>,
            device_id: i32,
            label: &str,
            hsaco: &[u8],
        ) -> Result<Arc<Self>, HipError> {
            syms.ensure_device(device_id)?;
            let mut module: HipModule = ptr::null_mut();
            // SAFETY: `hsaco` is a valid byte buffer containing a compiled HSACO ELF image.
            let rc = unsafe { (syms.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
            if rc != HIP_SUCCESS || module.is_null() {
                return Err(HipError::CompileFailed {
                    kernel: label.into(),
                    message: format!(
                        "hipModuleLoadData failed: {} (code {rc})",
                        syms.error_string(rc)
                    ),
                });
            }
            Ok(Arc::new(Self {
                syms: Arc::clone(syms),
                device_id,
                raw: module,
            }))
        }

        pub(crate) fn get_function(
            self: &Arc<Self>,
            fn_name: &str,
            default_max_threads: u32,
        ) -> Result<RawFunction, HipError> {
            self.syms.ensure_device(self.device_id)?;
            let c_fn = CString::new(fn_name).map_err(|_| HipError::InvalidArgument {
                message: "interior NUL byte in HIP kernel function name".into(),
            })?;
            let mut func: HipFunction = ptr::null_mut();
            // SAFETY: `self.raw` is a valid loaded `hipModule_t` and `c_fn` is NUL-terminated.
            let rc =
                unsafe { (self.syms.hip_module_get_function)(&mut func, self.raw, c_fn.as_ptr()) };
            if rc != HIP_SUCCESS || func.is_null() {
                return Err(HipError::FunctionNotFound {
                    kernel: fn_name.into(),
                });
            }
            let mut max_threads = default_max_threads as usize;
            if let Some(get_attr) = self.syms.hip_func_get_attribute {
                let mut val: c_int = 0;
                // SAFETY: Valid `hipFunction_t` handle and documented attribute constant `0`.
                if unsafe { get_attr(&mut val, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func) }
                    == HIP_SUCCESS
                    && val > 0
                {
                    max_threads = val as usize;
                }
            }
            Ok(RawFunction {
                _module: Arc::clone(self),
                raw: func,
                max_threads_per_block: max_threads,
                launch_lock: std::sync::Mutex::new(()),
            })
        }
    }

    impl Drop for RawModule {
        fn drop(&mut self) {
            let _ = self.syms.ensure_device(self.device_id);
            // SAFETY: `self.raw` is uniquely owned by this `RawModule` (all `RawFunction`s hold
            // an `Arc<RawModule>` so none can outlive it).
            unsafe {
                let _ = (self.syms.hip_module_unload)(self.raw);
            }
        }
    }

    pub(crate) struct RawFunction {
        _module: Arc<RawModule>,
        pub(crate) raw: HipFunction,
        pub(crate) max_threads_per_block: usize,
        /// Serializes host-side `hipModuleLaunchKernel` argument packing on the same
        /// `hipFunction_t` handle (ROCm CLR mutates internal kernarg staging state per function
        /// during enqueue); does NOT serialize asynchronous GPU execution across streams.
        pub(crate) launch_lock: std::sync::Mutex<()>,
    }

    // SAFETY: `hipFunction_t` is an immutable handle kept alive by `_module: Arc<RawModule>`.
    unsafe impl Send for RawFunction {}
    unsafe impl Sync for RawFunction {}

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
            let rc = unsafe {
                (syms.hip_host_malloc)(&mut host_ptr, aligned_bytes, HIP_HOST_MALLOC_MAPPED)
            };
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

    // ---- RAII Event (`hipEvent_t`) ----

    pub(crate) struct RawEvent {
        syms: Arc<HipSymbols>,
        device_id: i32,
        pub(crate) raw: HipEvent,
        timing_enabled: bool,
    }

    // SAFETY: `hipEvent_t` handles may be recorded, queried, and synchronized across threads.
    unsafe impl Send for RawEvent {}
    unsafe impl Sync for RawEvent {}

    impl RawEvent {
        pub(crate) fn create(
            syms: &Arc<HipSymbols>,
            device_id: i32,
            timing_enabled: bool,
        ) -> Result<Self, HipError> {
            syms.ensure_device(device_id)?;
            let flags = if timing_enabled {
                HIP_EVENT_DEFAULT
            } else {
                HIP_EVENT_DISABLE_TIMING
            };
            let mut ev: HipEvent = ptr::null_mut();
            // SAFETY: Valid out-pointer and documented HIP event flag.
            let rc = unsafe { (syms.hip_event_create_with_flags)(&mut ev, flags) };
            syms.check("hipEventCreateWithFlags", rc)?;
            Ok(Self {
                syms: Arc::clone(syms),
                device_id,
                raw: ev,
                timing_enabled,
            })
        }

        #[inline]
        pub(crate) fn device_id(&self) -> i32 {
            self.device_id
        }

        #[inline]
        pub(crate) fn timing_enabled(&self) -> bool {
            self.timing_enabled
        }

        pub(crate) fn record(&self, stream: HipStream) -> Result<(), HipError> {
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: `self.raw` and `stream` are valid handles for `self.device_id`.
            let rc = unsafe { (self.syms.hip_event_record)(self.raw, stream) };
            self.syms.check("hipEventRecord", rc)
        }

        pub(crate) fn is_complete(&self) -> Result<bool, HipError> {
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: `self.raw` is a valid `hipEvent_t`.
            let rc = unsafe { (self.syms.hip_event_query)(self.raw) };
            if rc == HIP_SUCCESS {
                Ok(true)
            } else if rc == HIP_ERROR_NOT_READY {
                Ok(false)
            } else {
                Err(HipError::ExecutionFailed {
                    message: format!("hipEventQuery failed: {}", self.syms.error_string(rc)),
                })
            }
        }

        pub(crate) fn synchronize(&self) -> Result<(), HipError> {
            self.syms.ensure_device(self.device_id)?;
            if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
                while !self.is_complete()? {
                    if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                        break;
                    }
                }
            }
            // SAFETY: `self.raw` is a valid `hipEvent_t`.
            let rc = unsafe { (self.syms.hip_event_synchronize)(self.raw) };
            self.syms.check("hipEventSynchronize", rc)
        }

        pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, HipError> {
            if !self.timing_enabled || !end.timing_enabled {
                return Err(HipError::InvalidArgument {
                    message: "cannot compute elapsed_ms on events created without timing".into(),
                });
            }
            if self.device_id != end.device_id {
                return Err(HipError::InvalidArgument {
                    message: "cannot compute elapsed_ms across events from different HIP devices"
                        .into(),
                });
            }
            self.syms.ensure_device(self.device_id)?;
            let mut ms: f32 = 0.0;
            // SAFETY: Both events belong to the same device and have timing enabled.
            let rc = unsafe { (self.syms.hip_event_elapsed_time)(&mut ms, self.raw, end.raw) };
            self.syms.check("hipEventElapsedTime", rc)?;
            Ok(ms)
        }
    }

    impl Drop for RawEvent {
        fn drop(&mut self) {
            let _ = self.syms.ensure_device(self.device_id);
            // SAFETY: `self.raw` was allocated by `hipEventCreateWithFlags` and uniquely owned here.
            unsafe {
                let _ = (self.syms.hip_event_destroy)(self.raw);
            }
        }
    }

    // ---- RAII Stream (`hipStream_t`) ----

    pub(crate) struct RawStream {
        syms: Arc<HipSymbols>,
        device_id: i32,
        pub(crate) raw: HipStream,
    }

    // SAFETY: Non-blocking `hipStream_t` handles are thread-safe in HIP runtime.
    unsafe impl Send for RawStream {}
    unsafe impl Sync for RawStream {}

    impl RawStream {
        pub(crate) fn create(syms: &Arc<HipSymbols>, device_id: i32) -> Result<Self, HipError> {
            syms.ensure_device(device_id)?;
            let mut stream: HipStream = ptr::null_mut();
            // SAFETY: Valid out-pointer and `hipStreamNonBlocking`.
            let rc = unsafe {
                (syms.hip_stream_create_with_flags)(&mut stream, HIP_STREAM_NON_BLOCKING)
            };
            syms.check("hipStreamCreateWithFlags", rc)?;
            Ok(Self {
                syms: Arc::clone(syms),
                device_id,
                raw: stream,
            })
        }

        #[inline]
        pub(crate) fn device_id(&self) -> i32 {
            self.device_id
        }

        pub(crate) fn is_complete(&self) -> Result<bool, HipError> {
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: `self.raw` is a valid `hipStream_t`.
            let rc = unsafe { (self.syms.hip_stream_query)(self.raw) };
            if rc == HIP_SUCCESS {
                Ok(true)
            } else if rc == HIP_ERROR_NOT_READY {
                Ok(false)
            } else {
                Err(HipError::ExecutionFailed {
                    message: format!("hipStreamQuery failed: {}", self.syms.error_string(rc)),
                })
            }
        }

        pub(crate) fn synchronize(&self) -> Result<(), HipError> {
            self.syms.ensure_device(self.device_id)?;
            if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
                while !self.is_complete()? {
                    if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                        break;
                    }
                }
            }
            // SAFETY: `self.raw` is a valid `hipStream_t`.
            let rc = unsafe { (self.syms.hip_stream_synchronize)(self.raw) };
            self.syms.check("hipStreamSynchronize", rc)
        }

        pub(crate) fn wait_event(&self, event: &RawEvent) -> Result<(), HipError> {
            if self.device_id != event.device_id {
                return Err(HipError::InvalidArgument {
                    message: "cannot wait on a HipEvent belonging to a different HIP device".into(),
                });
            }
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: Valid stream and event handles; flags must be 0 per HIP spec.
            let rc = unsafe { (self.syms.hip_stream_wait_event)(self.raw, event.raw, 0) };
            self.syms.check("hipStreamWaitEvent", rc)
        }

        pub(crate) fn begin_capture(&self) -> Result<(), HipError> {
            if !self.syms.supports_graphs() {
                return Err(HipError::Unavailable);
            }
            let begin = self
                .syms
                .hip_stream_begin_capture
                .ok_or(HipError::Unavailable)?;
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: `self.raw` is a valid non-blocking `hipStream_t` and thread-local capture
            // mode isolates graph capture to the calling host thread.
            let rc = unsafe { begin(self.raw, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
            self.syms.check("hipStreamBeginCapture", rc)
        }

        pub(crate) fn end_capture(
            &self,
            captured_kernels: Vec<CapturedKernelMeta>,
        ) -> Result<RawGraph, HipError> {
            let end = self
                .syms
                .hip_stream_end_capture
                .ok_or(HipError::Unavailable)?;
            self.syms.ensure_device(self.device_id)?;
            let mut graph: HipGraphHandle = ptr::null_mut();
            // SAFETY: `self.raw` is actively capturing and `graph` is a valid out-pointer.
            let rc = unsafe { end(self.raw, &mut graph) };
            self.syms.check("hipStreamEndCapture", rc)?;
            if graph.is_null() {
                return Err(HipError::ExecutionFailed {
                    message: "hipStreamEndCapture returned a null hipGraph_t".into(),
                });
            }
            let (node_count, kernel_nodes) =
                query_graph_nodes_and_kernels(&self.syms, graph, captured_kernels);
            let inner = Arc::new(RawGraphInner {
                syms: Arc::clone(&self.syms),
                device_id: self.device_id,
                raw: graph,
            });
            Ok(RawGraph {
                inner,
                node_count,
                kernel_nodes,
            })
        }

        pub(crate) fn abort_capture(&self) {
            let Some(end) = self.syms.hip_stream_end_capture else {
                return;
            };
            let _ = self.syms.ensure_device(self.device_id);
            let mut graph: HipGraphHandle = ptr::null_mut();
            // SAFETY: Best-effort termination of an in-progress stream capture on error/unwind.
            let rc = unsafe { end(self.raw, &mut graph) };
            if rc == HIP_SUCCESS
                && !graph.is_null()
                && let Some(destroy) = self.syms.hip_graph_destroy
            {
                // SAFETY: Releases the partial `hipGraph_t` returned by aborted capture.
                unsafe {
                    let _ = destroy(graph);
                }
            }
        }

        pub(crate) fn is_capturing(&self) -> Result<bool, HipError> {
            let Some(query) = self.syms.hip_stream_is_capturing else {
                return Err(HipError::Unavailable);
            };
            self.syms.ensure_device(self.device_id)?;
            let mut status: c_int = 0;
            // SAFETY: `self.raw` is a valid `hipStream_t` and `status` is writable.
            let rc = unsafe { query(self.raw, &mut status) };
            self.syms.check("hipStreamIsCapturing", rc)?;
            Ok(status == HIP_STREAM_CAPTURE_STATUS_ACTIVE)
        }

        /// Pre-upload an instantiated executable graph (`hipGraphUpload`) to the GPU on this stream.
        pub(crate) fn upload_graph(&self, exec: &RawGraphExec) -> Result<(), HipError> {
            if self.device_id != exec.device_id {
                return Err(HipError::InvalidArgument {
                    message: "cannot upload HipGraphExec on a HipFlight from a different device"
                        .into(),
                });
            }
            let Some(upload) = self.syms.hip_graph_upload else {
                // Older HIP runtimes without `hipGraphUpload` upload lazily on first launch.
                return Ok(());
            };
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: `exec.raw` and `self.raw` are valid handles bound to `self.device_id`.
            let rc = unsafe { upload(exec.raw, self.raw) };
            self.syms.check("hipGraphUpload", rc)
        }

        /// Launch an instantiated executable graph (`hipGraphExec_t`) asynchronously on this stream.
        ///
        /// # Safety
        /// Caller must ensure every device/pinned buffer and compiled module referenced by the
        /// captured graph remains alive and race-free until this stream completes.
        pub(crate) unsafe fn launch_graph(&self, exec: &RawGraphExec) -> Result<(), HipError> {
            if self.device_id != exec.device_id {
                return Err(HipError::InvalidArgument {
                    message: "cannot launch HipGraphExec on a HipFlight from a different device"
                        .into(),
                });
            }
            let launch = self.syms.hip_graph_launch.ok_or(HipError::Unavailable)?;
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: `exec.raw` and `self.raw` are valid handles for `self.device_id`; caller
            // guarantees all captured buffer and module lifetimes through stream completion.
            let rc = unsafe { launch(exec.raw, self.raw) };
            self.syms.check("hipGraphLaunch", rc)
        }

        /// Enqueue an asynchronous H2D copy on this stream.
        ///
        /// # Safety
        /// Caller must keep `src` and `dst` alive and unmodified/unaliased until the stream
        /// completes or an event recorded after this copy completes.
        pub(crate) unsafe fn memcpy_h2d_async(
            &self,
            dst: *mut c_void,
            src: *const u8,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes == 0 {
                return Ok(());
            }
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: Caller guarantees valid device `dst` and pinned host `src` for `bytes`.
            let rc = unsafe {
                (self.syms.hip_memcpy_async)(
                    dst,
                    src.cast(),
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    self.raw,
                )
            };
            self.syms.check("hipMemcpyAsync(H2D)", rc)
        }

        /// Enqueue an asynchronous D2H copy on this stream.
        ///
        /// # Safety
        /// Caller must keep `src` and `dst` alive and unaliased until the stream synchronizes.
        pub(crate) unsafe fn memcpy_d2h_async(
            &self,
            dst: *mut u8,
            src: *const c_void,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes == 0 {
                return Ok(());
            }
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: Caller guarantees valid pinned host `dst` and device `src` for `bytes`.
            let rc = unsafe {
                (self.syms.hip_memcpy_async)(
                    dst.cast(),
                    src,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    self.raw,
                )
            };
            self.syms.check("hipMemcpyAsync(D2H)", rc)
        }

        /// Enqueue an asynchronous D2D copy on this stream.
        ///
        /// # Safety
        /// Caller must keep both device buffers alive and disjoint until stream completion.
        pub(crate) unsafe fn memcpy_d2d_async(
            &self,
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes == 0 {
                return Ok(());
            }
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: Caller guarantees valid device buffers for `bytes`.
            let rc = unsafe {
                (self.syms.hip_memcpy_async)(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, self.raw)
            };
            self.syms.check("hipMemcpyAsync(D2D)", rc)
        }

        /// Enqueue an asynchronous device `hipMemsetAsync` zero fill.
        ///
        /// # Safety
        /// Caller must keep `dst` alive and exclusively accessible until stream completion.
        pub(crate) unsafe fn memset_async(
            &self,
            dst: *mut c_void,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes == 0 {
                return Ok(());
            }
            self.syms.ensure_device(self.device_id)?;
            // SAFETY: Caller guarantees `dst` holds at least `bytes` writable device bytes.
            let rc = unsafe { (self.syms.hip_memset_async)(dst, 0, bytes, self.raw) };
            self.syms.check("hipMemsetAsync", rc)
        }

        /// Enqueue a kernel launch via `hipModuleLaunchKernel`.
        ///
        /// # Safety
        /// Caller must match the kernel ABI, parameter pointers, grid/block dimensions, shared
        /// memory size, and buffer lifetimes until stream completion.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn launch_kernel(
            &self,
            func: &RawFunction,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem_bytes: u32,
            kernel_params: &mut [*mut c_void],
        ) -> Result<(), HipError> {
            self.syms.ensure_device(self.device_id)?;
            let params_ptr = if kernel_params.is_empty() {
                ptr::null_mut()
            } else {
                kernel_params.as_mut_ptr()
            };
            let _guard = func.launch_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Caller upholds the kernel ABI, grid/block bounds, and live argument storage
            // across this synchronous enqueue call (HIP copies `kernelParams` before returning).
            let rc = unsafe {
                (self.syms.hip_module_launch_kernel)(
                    func.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_mem_bytes,
                    self.raw,
                    params_ptr,
                    ptr::null_mut(),
                )
            };
            drop(_guard);
            self.syms.check("hipModuleLaunchKernel", rc)
        }
    }

    impl Drop for RawStream {
        fn drop(&mut self) {
            let _ = self.syms.ensure_device(self.device_id);
            // SAFETY: `self.raw` was created by `hipStreamCreateWithFlags` and uniquely owned here.
            unsafe {
                let _ = (self.syms.hip_stream_destroy)(self.raw);
            }
        }
    }

    /// Captured host-side validation metadata for one kernel node recorded during stream capture.
    #[derive(Clone, Debug)]
    pub(crate) struct CapturedKernelMeta {
        pub(crate) arg_word_lens: Vec<usize>,
        pub(crate) max_threads_per_block: usize,
        pub(crate) max_shared_mem_bytes: usize,
        pub(crate) max_threads_dim: [u32; 3],
        pub(crate) max_grid_size: [u32; 3],
    }

    #[derive(Clone)]
    pub(crate) struct KernelNodeEntry {
        node: HipGraphNodeHandle,
        params: RawHipKernelNodeParams,
        meta: Option<CapturedKernelMeta>,
    }

    // SAFETY: `HipGraphNodeHandle` and `RawHipKernelNodeParams::func` are immutable handles backed
    // by `Arc<RawGraphInner>` and loaded `HipModule`s; `kernel_params` / `extra` are always null
    // inside stored `KernelNodeEntry` templates.
    unsafe impl Send for KernelNodeEntry {}
    unsafe impl Sync for KernelNodeEntry {}

    fn query_graph_nodes_and_kernels(
        syms: &HipSymbols,
        graph: HipGraphHandle,
        captured_kernels: Vec<CapturedKernelMeta>,
    ) -> (usize, Vec<KernelNodeEntry>) {
        let Some(get_nodes) = syms.hip_graph_get_nodes else {
            return (0, Vec::new());
        };
        let mut count: usize = 0;
        // SAFETY: Passing `nodes = NULL` queries the total node count in `graph` per HIP C ABI.
        let rc = unsafe { get_nodes(graph, ptr::null_mut(), &mut count) };
        if rc != HIP_SUCCESS || count == 0 {
            return (0, Vec::new());
        }

        let (Some(get_type), Some(get_params)) = (
            syms.hip_graph_node_get_type,
            syms.hip_graph_kernel_node_get_params,
        ) else {
            return (count, Vec::new());
        };

        let mut handles = vec![ptr::null_mut::<c_void>(); count];
        let mut fetched = count;
        // SAFETY: `handles` has exact length `count` for `hipGraphGetNodes`.
        let rc2 = unsafe { get_nodes(graph, handles.as_mut_ptr(), &mut fetched) };
        if rc2 != HIP_SUCCESS {
            return (count, Vec::new());
        }
        handles.truncate(fetched.min(count));

        let mut raw_kernels = Vec::new();
        for node in handles {
            if node.is_null() {
                continue;
            }
            let mut ntype: c_int = -1;
            // SAFETY: Valid `hipGraphNode_t` from `hipGraphGetNodes` and writable out-pointer.
            if unsafe { get_type(node, &mut ntype) } == HIP_SUCCESS
                && ntype == HIP_GRAPH_NODE_TYPE_KERNEL
            {
                // SAFETY: `RawHipKernelNodeParams` is plain C POD filled by `hipGraphKernelNodeGetParams`.
                let mut params: RawHipKernelNodeParams = unsafe { std::mem::zeroed() };
                // SAFETY: `node` was verified as `HIP_GRAPH_NODE_TYPE_KERNEL`.
                if unsafe { get_params(node, &mut params) } == HIP_SUCCESS && !params.func.is_null()
                {
                    params.kernel_params = ptr::null_mut();
                    params.extra = ptr::null_mut();
                    raw_kernels.push((node, params));
                }
            }
        }

        let metas_match = raw_kernels.len() == captured_kernels.len();
        let mut meta_iter = captured_kernels.into_iter();
        let entries = raw_kernels
            .into_iter()
            .map(|(node, params)| KernelNodeEntry {
                node,
                params,
                meta: if metas_match { meta_iter.next() } else { None },
            })
            .collect();
        (count, entries)
    }

    // ---- RAII Captured Graph (`hipGraph_t`) ----

    struct RawGraphInner {
        syms: Arc<HipSymbols>,
        device_id: i32,
        raw: HipGraphHandle,
    }

    // SAFETY: `hipGraph_t` is immutable after `hipStreamEndCapture`; `Arc<RawGraphInner>` keeps
    // both `hipGraph_t` and `Arc<HipSymbols>` alive until all instantiated `RawGraphExec`s drop.
    unsafe impl Send for RawGraphInner {}
    unsafe impl Sync for RawGraphInner {}

    impl Drop for RawGraphInner {
        fn drop(&mut self) {
            let _ = self.syms.ensure_device(self.device_id);
            if let Some(destroy) = self.syms.hip_graph_destroy {
                // SAFETY: `self.raw` was produced by `hipStreamEndCapture` and is uniquely owned
                // by this `RawGraphInner` once its `Arc` strong count reaches zero.
                unsafe {
                    let _ = destroy(self.raw);
                }
            }
        }
    }

    pub(crate) struct RawGraph {
        inner: Arc<RawGraphInner>,
        node_count: usize,
        kernel_nodes: Vec<KernelNodeEntry>,
    }

    impl RawGraph {
        #[inline]
        pub(crate) fn device_id(&self) -> i32 {
            self.inner.device_id
        }

        #[inline]
        pub(crate) fn node_count(&self) -> usize {
            self.node_count
        }

        #[inline]
        pub(crate) fn kernel_node_count(&self) -> usize {
            self.kernel_nodes.len()
        }

        pub(crate) fn instantiate(&self) -> Result<RawGraphExec, HipError> {
            let syms = &self.inner.syms;
            syms.ensure_device(self.inner.device_id)?;
            let mut exec: HipGraphExecHandle = ptr::null_mut();

            if let Some(inst) = syms.hip_graph_instantiate {
                let mut err_node: HipGraphNodeHandle = ptr::null_mut();
                let mut log_buf = [0 as c_char; 256];
                // SAFETY: Valid `hipGraph_t`, writable out-pointers, and 256-byte NUL-safe log buffer.
                let rc = unsafe {
                    inst(
                        &mut exec,
                        self.inner.raw,
                        &mut err_node,
                        log_buf.as_mut_ptr(),
                        log_buf.len(),
                    )
                };
                if rc != HIP_SUCCESS || exec.is_null() {
                    let diag = c_char_buf_to_string(&log_buf);
                    let suffix = if diag.is_empty() {
                        String::new()
                    } else {
                        format!(": {diag}")
                    };
                    return Err(HipError::ExecutionFailed {
                        message: format!(
                            "hipGraphInstantiate failed: {} (code {rc}){suffix}",
                            syms.error_string(rc)
                        ),
                    });
                }
            } else if let Some(inst_flags) = syms.hip_graph_instantiate_with_flags {
                // SAFETY: Valid `hipGraph_t`, writable out-pointer, and flags = 0.
                let rc = unsafe { inst_flags(&mut exec, self.inner.raw, 0) };
                syms.check("hipGraphInstantiateWithFlags", rc)?;
                if exec.is_null() {
                    return Err(HipError::ExecutionFailed {
                        message: "hipGraphInstantiateWithFlags returned a null hipGraphExec_t"
                            .into(),
                    });
                }
            } else {
                return Err(HipError::Unavailable);
            }

            Ok(RawGraphExec {
                _graph: Arc::clone(&self.inner),
                syms: Arc::clone(syms),
                device_id: self.inner.device_id,
                raw: exec,
                node_count: self.node_count,
                kernel_nodes: self.kernel_nodes.clone(),
            })
        }
    }

    // ---- RAII Instantiated Executable Graph (`hipGraphExec_t`) ----

    pub(crate) struct RawGraphExec {
        _graph: Arc<RawGraphInner>,
        syms: Arc<HipSymbols>,
        device_id: i32,
        raw: HipGraphExecHandle,
        node_count: usize,
        kernel_nodes: Vec<KernelNodeEntry>,
    }

    // SAFETY: `hipGraphExec_t` is uniquely owned here and kept alive alongside `_graph` and
    // `Arc<HipSymbols>`; parameter mutation requires `&mut self` while concurrent launches
    // serialize on stream submission per HIP runtime rules.
    unsafe impl Send for RawGraphExec {}
    unsafe impl Sync for RawGraphExec {}

    impl RawGraphExec {
        #[inline]
        pub(crate) fn device_id(&self) -> i32 {
            self.device_id
        }

        #[inline]
        pub(crate) fn node_count(&self) -> usize {
            self.node_count
        }

        #[inline]
        pub(crate) fn kernel_node_count(&self) -> usize {
            self.kernel_nodes.len()
        }

        #[inline]
        pub(crate) fn supports_kernel_param_update(&self) -> bool {
            self.syms.supports_graph_kernel_param_update()
        }

        /// Update a captured kernel node's arguments (and optionally launch geometry) in place via
        /// `hipGraphExecKernelNodeSetParams`, performing zero heap allocations on the success path.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn update_kernel_node_params(
            &mut self,
            kernel_node_index: usize,
            grid_override: Option<[u32; 3]>,
            block_override: Option<[u32; 3]>,
            shared_mem_override: Option<u32>,
            arg_word_lens: &[usize],
            kernel_params: &mut [*mut c_void],
        ) -> Result<(), HipError> {
            let set_params = self
                .syms
                .hip_graph_exec_kernel_node_set_params
                .ok_or(HipError::Unavailable)?;

            let Some(entry) = self.kernel_nodes.get_mut(kernel_node_index) else {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HIP graph kernel node index {kernel_node_index} out of bounds (kernel_nodes={})",
                        self.kernel_nodes.len()
                    ),
                });
            };

            if let Some(ref meta) = entry.meta {
                if arg_word_lens.len() != meta.arg_word_lens.len() {
                    return Err(HipError::InvalidArgument {
                        message: format!(
                            "HIP graph kernel node {kernel_node_index} expects {} args, got {}",
                            meta.arg_word_lens.len(),
                            arg_word_lens.len()
                        ),
                    });
                }
                for (i, (&got_words, &want_words)) in arg_word_lens
                    .iter()
                    .zip(meta.arg_word_lens.iter())
                    .enumerate()
                {
                    if got_words < want_words {
                        return Err(HipError::InvalidArgument {
                            message: format!(
                                "HIP graph kernel node {kernel_node_index} arg {i} word size {got_words} smaller than captured size {want_words}"
                            ),
                        });
                    }
                }
            }

            let grid_dim = match grid_override {
                Some([gx, gy, gz]) => {
                    if gx == 0 || gy == 0 || gz == 0 {
                        return Err(HipError::InvalidArgument {
                            message: "zero HIP graph kernel grid dimension".into(),
                        });
                    }
                    if let Some(ref meta) = entry.meta
                        && (gx > meta.max_grid_size[0]
                            || gy > meta.max_grid_size[1]
                            || gz > meta.max_grid_size[2])
                    {
                        return Err(HipError::InvalidArgument {
                            message: "HIP graph kernel grid exceeds device max".into(),
                        });
                    }
                    RawDim3 {
                        x: gx,
                        y: gy,
                        z: gz,
                    }
                }
                None => entry.params.grid_dim,
            };

            let block_dim = match block_override {
                Some([bx, by, bz]) => {
                    if bx == 0 || by == 0 || bz == 0 {
                        return Err(HipError::InvalidArgument {
                            message: "zero HIP graph kernel block dimension".into(),
                        });
                    }
                    if let Some(ref meta) = entry.meta {
                        if bx > meta.max_threads_dim[0]
                            || by > meta.max_threads_dim[1]
                            || bz > meta.max_threads_dim[2]
                        {
                            return Err(HipError::InvalidArgument {
                                message: "HIP graph kernel block exceeds device max dim".into(),
                            });
                        }
                        let vol = u64::from(bx)
                            .saturating_mul(u64::from(by))
                            .saturating_mul(u64::from(bz));
                        if vol > meta.max_threads_per_block as u64 {
                            return Err(HipError::InvalidArgument {
                                message: "HIP graph kernel block exceeds kernel max threads".into(),
                            });
                        }
                    }
                    RawDim3 {
                        x: bx,
                        y: by,
                        z: bz,
                    }
                }
                None => entry.params.block_dim,
            };

            let shared_mem_bytes = match shared_mem_override {
                Some(lds) => {
                    if let Some(ref meta) = entry.meta
                        && meta.max_shared_mem_bytes > 0
                        && (lds as usize) > meta.max_shared_mem_bytes
                    {
                        return Err(HipError::InvalidArgument {
                            message: "HIP graph kernel dynamic LDS exceeds device max".into(),
                        });
                    }
                    lds
                }
                None => entry.params.shared_mem_bytes,
            };

            self.syms.ensure_device(self.device_id)?;
            let params_ptr = if kernel_params.is_empty() {
                ptr::null_mut()
            } else {
                kernel_params.as_mut_ptr()
            };
            let new_params = RawHipKernelNodeParams {
                block_dim,
                extra: ptr::null_mut(),
                func: entry.params.func,
                grid_dim,
                kernel_params: params_ptr,
                shared_mem_bytes,
            };

            // SAFETY: `self.raw` is a valid `hipGraphExec_t`, `entry.node` is a live kernel node
            // belonging to `_graph` (kept alive by `Arc<RawGraphInner>`), `new_params` matches
            // `hipKernelNodeParams` C ABI, and `kernel_params` points into validated storage alive
            // across this synchronous call (HIP copies parameter values before returning).
            let rc = unsafe { set_params(self.raw, entry.node, &new_params) };
            self.syms.check("hipGraphExecKernelNodeSetParams", rc)?;

            entry.params.grid_dim = grid_dim;
            entry.params.block_dim = block_dim;
            entry.params.shared_mem_bytes = shared_mem_bytes;
            Ok(())
        }
    }

    impl Drop for RawGraphExec {
        fn drop(&mut self) {
            let _ = self.syms.ensure_device(self.device_id);
            if let Some(destroy) = self.syms.hip_graph_exec_destroy {
                // SAFETY: `self.raw` was created by `hipGraphInstantiate*` and is uniquely owned.
                unsafe {
                    let _ = destroy(self.raw);
                }
            }
        }
    }
}

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use native::{
    CapturedKernelMeta, HipSymbols, RawDeviceBuffer, RawEvent, RawFunction, RawGraph, RawGraphExec,
    RawModule, RawPinnedBuffer, RawStream,
};
