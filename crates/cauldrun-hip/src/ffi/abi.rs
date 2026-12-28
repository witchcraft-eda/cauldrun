use std::ffi::{c_char, c_int, c_uint, c_void};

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
pub(super) type HiprtcProgram = *mut c_void;

/// Exact C ABI layout of ROCm 6.0+/7.x `hipDeviceProp_tR0600` (`hipGetDevicePropertiesR0600`),
/// with conservative trailing slack bytes for forward minor-version compatibility.
#[repr(C)]
pub(super) struct RawHipDevicePropR0600 {
    pub(super) name: [c_char; 256],
    uuid: [c_char; 16],
    luid: [c_char; 8],
    luid_device_node_mask: c_uint,
    pub(super) total_global_mem: usize,
    pub(super) shared_mem_per_block: usize,
    regs_per_block: c_int,
    pub(super) warp_size: c_int,
    mem_pitch: usize,
    pub(super) max_threads_per_block: c_int,
    pub(super) max_threads_dim: [c_int; 3],
    pub(super) max_grid_size: [c_int; 3],
    pub(super) clock_rate: c_int,
    total_const_mem: usize,
    pub(super) major: c_int,
    pub(super) minor: c_int,
    texture_alignment: usize,
    texture_pitch_alignment: usize,
    device_overlap: c_int,
    pub(super) multi_processor_count: c_int,
    kernel_exec_timeout_enabled: c_int,
    pub(super) integrated: c_int,
    pub(super) can_map_host_memory: c_int,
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
    pub(super) async_engine_count: c_int,
    unified_addressing: c_int,
    pub(super) memory_clock_rate: c_int,
    pub(super) memory_bus_width: c_int,
    pub(super) l2_cache_size: c_int,
    persisting_l2_cache_max_size: c_int,
    max_threads_per_multi_processor: c_int,
    stream_priorities_supported: c_int,
    global_l1_cache_supported: c_int,
    local_l1_cache_supported: c_int,
    pub(super) shared_mem_per_multiprocessor: usize,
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
    pub(super) gcn_arch_name: [c_char; 256],
    pub(super) max_shared_memory_per_multi_processor: usize,
    clock_instruction_rate: c_int,
    arch_bits: c_uint,
    hdp_mem_flush_cntl: *mut c_uint,
    hdp_reg_flush_cntl: *mut c_uint,
    cooperative_multi_device_unmatched_func: c_int,
    cooperative_multi_device_unmatched_grid_dim: c_int,
    cooperative_multi_device_unmatched_block_dim: c_int,
    cooperative_multi_device_unmatched_shared_mem: c_int,
    pub(super) is_large_bar: c_int,
    asic_revision: c_int,
    _forward_pad: [u8; 256],
}

pub(super) fn c_char_buf_to_string(buf: &[c_char]) -> String {
    let mut bytes = Vec::with_capacity(buf.len());
    for &c in buf {
        if c == 0 {
            break;
        }
        bytes.push(c as u8);
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}
