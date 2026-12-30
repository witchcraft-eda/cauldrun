//! Topology-aware QoS work-stealing scheduler, hardware coprocessor (`SME2`) permit governor,
//! and interactive [`HardwareArbiter`].
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod arbiter;
pub mod cache;
pub mod calibrate;
pub mod checkpoint;
pub mod idle;
pub mod jit;
pub mod memory;
pub mod ooc;
mod partition;
pub mod policy;
pub mod pool;
pub mod sandbox;
pub mod scheduler;
pub mod shm;
pub mod sme2;
pub mod stream;
pub mod thermal;
pub mod topology;
pub mod trace;
pub mod wisdom;

pub use arbiter::{
    ArbiterMode, ArbiterStatsSnapshot, BatchDispatchLimits, DEFAULT_INTERACTIVE_LEASE_TTL_MS,
    DEFAULT_METAL_SLICE_BUDGET_US, DEFAULT_METAL_SLICE_PACE_US, DesktopGpuYieldGuard,
    DesktopGpuYieldState, HardwareArbiter, InteractiveLease, InteractiveLeaseGuard,
    register_desktop_gpu_yield_probe,
};
pub use cache::{
    CACHE_NS_FFT_WISDOM, CACHE_NS_GFC1, CACHE_NS_GSD1, CACHE_NS_HARDWARE_WISDOM, CACHE_NS_HSACO,
    CACHE_NS_MTL_BINARY_ARCHIVE, CACHE_NS_PV_DAG, CACHE_NS_SYMBOLIC_LU, ChecksumVerifyMode,
    DEFAULT_MMAP_CACHE_MAX_BYTES, DEFAULT_MMAP_CACHE_MAX_ENTRIES,
    DEFAULT_MMAP_CACHE_MAX_WARM_MAPPINGS, MMAP_CACHE_HEADER_BYTES, MMAP_CACHE_MAGIC,
    MMAP_CACHE_VERSION, MmapCacheConfig, MmapCacheEntry, MmapCacheError, MmapCacheStats,
    MmapDiskCache, compute_cache_key,
};
pub use calibrate::{
    GpuCalibrationMetrics, HOST_PROFILE_SCHEMA_VERSION, HostProfile, calibrate_host_cpu,
    calibrate_host_fresh_with_gpu, calibrate_host_fresh_with_metrics, calibrate_host_with_cache,
    calibrate_host_with_metrics_cache, default_host_profile_cache_path,
};
pub use cauldrun_core::{
    CoprocessorThresholds, DeterministicBackend, DeterministicFold, Executor, Fission,
    HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, KernelPreference, LANE_ALIGN,
    MatrixUnitGovernor, MatrixUnitLease, MemBuffer, MemStack, MemoryBudget, MemoryBudgetExceeded,
    MemoryReservation, ParallelBackend, ScratchMode, Sha256, StackReq, WisdomStr,
    fission_scratch_req_for_lanes,
};
pub use checkpoint::{ActiveWorkerGuard, CheckpointHook, PauseBarrier};
pub use idle::{
    DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD, HostIdleTelemetry, classify_gpu_yield_state,
    default_os_gpu_yield_probe, detect_gpu_busy_percent, detect_host_gpu_yield_state,
    detect_linux_rapl_power_limit_uw, parse_linux_gpu_busy_percent, parse_linux_rapl_uw,
    parse_windows_gpu_engine_busy_pct, sample_host_idle_telemetry, system_idle_duration,
};
pub use jit::{
    CodeAllocation, CodeArena, CodeArenaConfig, CodeArenaStats, CodeArenaTracker, CodeRegion,
    DEFAULT_CODE_SLAB_BYTES, JitError,
};
pub use memory::{
    HUGE_PAGE_THRESHOLD_BYTES, NumaBuffer, available_system_memory_bytes, first_touch_chunk_bytes,
    os_page_size, parse_linux_meminfo_available_bytes, system_memory_budget,
};
pub use ooc::{
    DEFAULT_OOC_PAGE_SIZE, DEFAULT_OOC_PREFETCH_QUEUE_DEPTH, DEFAULT_OOC_PREFETCH_WORKERS,
    FileBlockStore, MemoryBlockStore, OOC_PAGE_SIZE_1M, OOC_PAGE_SIZE_64K, OOC_PAGE_SIZE_256K,
    OocBlockStore, OocError, OocPageGuard, OocPageId, OocPageMutGuard, OocPager, OocPagerConfig,
    OocPagerStats,
};
pub use policy::SchedulerPolicy;
pub use pool::{ThreadPool, recommended_performance_lanes};
pub use sandbox::{
    SandboxBackend, SandboxError, SandboxProfile, SandboxedChild, SandboxedCommand,
    confine_current_process, current_sandbox_backend, spawn_sandboxed,
};
pub use scheduler::{
    CachePadded, CancelPolicy, CancelScope, CancelToken, Cancelled, Dispatch, DispatchOptions,
    ExecutionContext, GenerationEpoch, JobPriority, LaneDispatch, LocalityPolicy, MapCancel,
    NoCancel, SchedulerPartition, SchedulerStatsSnapshot, Scope, TaskContext, WorkScheduler,
    current_ambient_cancel, current_ambient_priority, current_execution_context, current_lane_cap,
    current_nested_lane_budget, global_lane_cap, is_ambient_cancelled, is_in_parallel_scope,
    set_global_lane_cap, try_with_current_execution_context, try_yield_one_pending_task,
    with_ambient_context, with_execution_context, with_lane_cap, with_serial_scope,
};
pub use shm::{
    MAX_SHM_NAME_LEN, SHM_PINNED_PAGE_ALIGN, SHM_PINNED_POOL_MAGIC, SHM_PINNED_POOL_VERSION,
    ShmArbiter, ShmBulkArena, ShmPinnedPool, ShmPinnedPoolLayout, ShmPinnedReadGuard,
    ShmPinnedTicket, ShmPinnedWriteGuard, ShmRegion, ShmRing, checked_shm_pinned_pool_layout,
    shared_clock_now_ns,
};
pub use sme2::{
    Sme2Governor, Sme2Permit, Sme2StatsSnapshot, Sme2StreamingRegion, enter_streaming_region,
    enter_streaming_region_with_hooks, is_sme2_streaming_active, sme2_streaming_depth,
    try_enter_streaming_region,
};
pub use stream::{
    BoundedChannel, LatestReader, LatestSlot, LatestWriter, PipelineNode, ProducerNode,
    RawStageNode, StreamPipeline, StreamPipelineOutcome, StreamReceiver, StreamRecvError,
    StreamSendError, StreamSender, StreamTryRecvError, StreamTrySendError, TransformNode,
    bounded_channel, latest_slot,
};
pub use thermal::{
    HostPowerSource, ThermalState, detect_power_source, detect_thermal_state,
    parse_linux_power_supply, parse_linux_thermal_millic,
};
pub use topology::{
    HardwareTopology, LocalityDomain, PerfLevel, PerfTierKind, ThreadQos,
    current_thread_allowed_cpus, pin_current_thread_to_cpus, set_current_thread_qos,
};
pub use trace::{
    HardwareUnit, RooflineBound, RooflineConfig, RooflineKernelSummary, RooflineRecorder,
    RooflineReport, RooflineSample, RooflineSampleMetrics, RooflineScope,
};
pub use wisdom::{
    calibrate_hardware_wisdom, calibrate_hardware_wisdom_with_gpu, default_hardware_wisdom_path,
    detect_cpu_host_fingerprint, detect_host_fingerprint, load_hardware_wisdom,
    load_or_calibrate_hardware_wisdom, load_or_calibrate_hardware_wisdom_with_gpu,
    save_hardware_wisdom_atomic,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
