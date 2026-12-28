use super::abi::{
    HIP_SUCCESS, HIPRTC_SUCCESS, HipEvent, HipFunction, HipGraphExecHandle, HipGraphHandle,
    HipGraphNodeHandle, HipModule, HipStream, HiprtcProgram, RawHipDevicePropR0600,
    RawHipKernelNodeParams, c_char_buf_to_string,
};
use super::dl::DynLib;
use crate::HipError;
use crate::device::HipDeviceInfo;
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::Arc;

thread_local! {
    static CURRENT_HIP_DEVICE: Cell<Option<i32>> = const { Cell::new(None) };
}

macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($lib).symbol($name) }?;
        // SAFETY: The symbol name matches the exact C ABI signature `$ty` verified against
        // ROCm `hip_runtime_api.h` / `hiprtc.h`.
        unsafe { std::mem::transmute::<*const c_void, $ty>(raw) }
    }};
}

macro_rules! load_opt_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        unsafe { ($lib).symbol($name) }.map(|raw| {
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
    pub(super) hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub(super) hip_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(super) hip_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    pub(super) hip_host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(super) hip_host_get_device_pointer:
        Option<unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int>,
    pub(super) hip_memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    pub(super) hip_memcpy_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> c_int,
    pub(super) hip_memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int,
    pub(super) hip_memset_async:
        unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int,
    pub(super) hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int,
    pub(super) hip_module_unload: unsafe extern "C" fn(HipModule) -> c_int,
    pub(super) hip_module_get_function:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int,
    pub(super) hip_module_launch_kernel: unsafe extern "C" fn(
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
    pub(super) hip_func_get_attribute:
        Option<unsafe extern "C" fn(*mut c_int, c_int, HipFunction) -> c_int>,
    pub(super) hip_stream_create_with_flags: unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int,
    pub(super) hip_stream_destroy: unsafe extern "C" fn(HipStream) -> c_int,
    pub(super) hip_stream_synchronize: unsafe extern "C" fn(HipStream) -> c_int,
    pub(super) hip_stream_query: unsafe extern "C" fn(HipStream) -> c_int,
    pub(super) hip_stream_wait_event: unsafe extern "C" fn(HipStream, HipEvent, c_uint) -> c_int,
    pub(super) hip_stream_begin_capture: Option<unsafe extern "C" fn(HipStream, c_int) -> c_int>,
    pub(super) hip_stream_end_capture:
        Option<unsafe extern "C" fn(HipStream, *mut HipGraphHandle) -> c_int>,
    pub(super) hip_stream_is_capturing:
        Option<unsafe extern "C" fn(HipStream, *mut c_int) -> c_int>,
    pub(super) hip_graph_destroy: Option<unsafe extern "C" fn(HipGraphHandle) -> c_int>,
    pub(super) hip_graph_get_nodes:
        Option<unsafe extern "C" fn(HipGraphHandle, *mut HipGraphNodeHandle, *mut usize) -> c_int>,
    pub(super) hip_graph_node_get_type:
        Option<unsafe extern "C" fn(HipGraphNodeHandle, *mut c_int) -> c_int>,
    pub(super) hip_graph_kernel_node_get_params:
        Option<unsafe extern "C" fn(HipGraphNodeHandle, *mut RawHipKernelNodeParams) -> c_int>,
    pub(super) hip_graph_exec_kernel_node_set_params: Option<
        unsafe extern "C" fn(
            HipGraphExecHandle,
            HipGraphNodeHandle,
            *const RawHipKernelNodeParams,
        ) -> c_int,
    >,
    pub(super) hip_graph_instantiate: Option<
        unsafe extern "C" fn(
            *mut HipGraphExecHandle,
            HipGraphHandle,
            *mut HipGraphNodeHandle,
            *mut c_char,
            usize,
        ) -> c_int,
    >,
    pub(super) hip_graph_instantiate_with_flags:
        Option<unsafe extern "C" fn(*mut HipGraphExecHandle, HipGraphHandle, u64) -> c_int>,
    pub(super) hip_graph_launch:
        Option<unsafe extern "C" fn(HipGraphExecHandle, HipStream) -> c_int>,
    pub(super) hip_graph_upload:
        Option<unsafe extern "C" fn(HipGraphExecHandle, HipStream) -> c_int>,
    pub(super) hip_graph_exec_destroy: Option<unsafe extern "C" fn(HipGraphExecHandle) -> c_int>,
    pub(super) hip_event_create_with_flags: unsafe extern "C" fn(*mut HipEvent, c_uint) -> c_int,
    pub(super) hip_event_destroy: unsafe extern "C" fn(HipEvent) -> c_int,
    pub(super) hip_event_record: unsafe extern "C" fn(HipEvent, HipStream) -> c_int,
    pub(super) hip_event_synchronize: unsafe extern "C" fn(HipEvent) -> c_int,
    pub(super) hip_event_query: unsafe extern "C" fn(HipEvent) -> c_int,
    pub(super) hip_event_elapsed_time: unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> c_int,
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
        let hip_lib = DynLib::load_amdhip64()?;
        let rtc_lib = DynLib::load_hiprtc()?;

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
                unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> c_int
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
                unsafe extern "C" fn(HipGraphHandle, *mut HipGraphNodeHandle, *mut usize) -> c_int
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
