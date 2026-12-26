#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub use cauldrun_core as core;
pub use cauldrun_core::compute;
pub use cauldrun_core::trace;

#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler as scheduler;

#[cfg(feature = "metal")]
pub use cauldrun_metal as metal;

#[cfg(feature = "hip")]
pub use cauldrun_hip as hip;

#[cfg(feature = "cluster")]
pub use cauldrun_cluster as cluster;

pub use cauldrun_core::{
    Cancelled, ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeDeviceInfo,
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGrid, ComputePipeline,
    CoprocessorThresholds, DeterministicBackend, DeterministicFold, DeviceScheduler, Executor,
    Fission, JobPriority, KernelPreference, LANE_ALIGN, MatrixUnitGovernor, MatrixUnitLease,
    MemBuffer, MemStack, ParallelBackend, Scratch, ScratchError, StackReq,
    fission_scratch_req_for_lanes,
};

#[cfg(feature = "std")]
pub use cauldrun_core::{
    default_matrix_governor, device_scheduler, hip_disabled_by_env, metal_disabled_by_env,
    register_default_matrix_governor, register_device_scheduler, register_metal_uma_probe,
    unified_memory_available,
};

#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::{
    ArbiterMode, ArbiterStatsSnapshot, CachePadded, CancelPolicy, CancelScope, CancelToken,
    DEFAULT_INTERACTIVE_LEASE_TTL_MS, DEFAULT_METAL_SLICE_BUDGET_US, DEFAULT_METAL_SLICE_PACE_US,
    Dispatch, DispatchOptions, GenerationEpoch, HardwareArbiter, HardwareTopology,
    InteractiveLease, InteractiveLeaseGuard, LaneDispatch, LocalityDomain, LocalityPolicy,
    MapCancel, NoCancel, PerfLevel, PerfTierKind, SchedulerPartition, SchedulerPolicy,
    SchedulerStatsSnapshot, Scope, Sme2Governor, Sme2Permit, Sme2StatsSnapshot, TaskContext,
    ThreadPool, ThreadQos, WorkScheduler, current_ambient_cancel, current_ambient_priority,
    current_lane_cap, current_nested_lane_budget, global_lane_cap, is_ambient_cancelled,
    is_in_parallel_scope, pin_current_thread_to_cpus, recommended_performance_lanes,
    set_current_thread_qos, set_global_lane_cap, try_yield_one_pending_task, with_ambient_context,
    with_lane_cap, with_serial_scope,
};

#[cfg(feature = "metal")]
pub use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, METAL_PAGE_ALIGN, MetalArenaStats, MetalBufferBinding, MetalBytesBinding,
    MetalContext, MetalDispatchReceipt, MetalDispatchSpec, MetalError, MetalFlight, MetalPipeline,
    MetalPod, MtlSize, SharedBufferLease, SharedMetalArena, SharedMetalBuffer, align_metal_bytes,
    checked_align_metal_bytes, checked_f64_to_ds, ds_to_f64, f64_to_ds,
};

#[cfg(feature = "hip")]
pub use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HIP_BUFFER_ALIGN, HipArchFamily, HipArena, HipArenaStats,
    HipBuffer, HipBufferLease, HipCacheStats, HipCompileOptions, HipContext, HipDeviceInfo,
    HipError, HipEvent, HipFlight, HipFp64Preference, HipKernelArgs, HipPipeline, HipPod,
    PinnedBufferLease, PinnedHostBuffer, align_hip_bytes, c64_to_dsc, checked_align_hip_bytes,
    dsc_to_c64,
};

#[cfg(all(feature = "hip", not(feature = "metal")))]
pub use cauldrun_hip::{checked_f64_to_ds, ds_to_f64, f64_to_ds};

#[cfg(feature = "cluster")]
pub use cauldrun_cluster::{
    BlobDigest, BlobStore, BlobStoreStats, ChunkProgress, ChunkResult, ChunkSpec,
    ClusterCancelToken, ClusterClient, ClusterError, ClusterJob, ClusterJobReport, ClusterWorker,
    JobLimits, MAX_FRAME_BYTES, RemoteChunkContext, WorkerCapabilities, deterministic_chunk_seed,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_exposes_core_fission_without_default_features() {
        let mut buf = MemBuffer::new(StackReq::new_aligned::<u64>(16, LANE_ALIGN));
        let mut scratch = Scratch::from(&mut buf);
        let stack = scratch
            .try_as_stack(StackReq::new_aligned::<u64>(8, LANE_ALIGN))
            .expect("scratch fits");

        let (a, b) = Executor::Seq.join(stack, |_, _| 21usize, |_, _| 21usize);
        assert_eq!(a + b, 42);
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn facade_scheduler_reexports_work_end_to_end() {
        let sched = WorkScheduler::global();
        let sum = sched
            .auto()
            .reduce_ordered_index(128, 16, || 0usize, |acc, i, _| acc + i, |a, b| a + b)
            .expect("reduction completes");

        assert_eq!(sum, (0..128).sum::<usize>());
    }
}
