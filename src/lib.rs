#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(feature = "scheduler")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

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
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGraph, ComputeGrid,
    ComputePipeline, CoprocessorThresholds, DeterministicBackend, DeterministicFold,
    DeviceScheduler, Executor, Fission, JobPriority, KernelPreference, LANE_ALIGN,
    MatrixUnitGovernor, MatrixUnitLease, MemBuffer, MemStack, MemoryArchitecture, MemoryBudget,
    MemoryBudgetExceeded, MemoryReservation, ParallelBackend, Scratch, ScratchError, StackReq,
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
    ActiveWorkerGuard, ArbiterMode, ArbiterStatsSnapshot, CachePadded, CancelPolicy, CancelScope,
    CancelToken, CheckpointHook, DEFAULT_INTERACTIVE_LEASE_TTL_MS, DEFAULT_METAL_SLICE_BUDGET_US,
    DEFAULT_METAL_SLICE_PACE_US, DesktopGpuYieldGuard, DesktopGpuYieldState, Dispatch,
    DispatchOptions, GenerationEpoch, GpuCalibrationMetrics, HOST_PROFILE_SCHEMA_VERSION,
    HardwareArbiter, HardwareTopology, HostProfile, InteractiveLease, InteractiveLeaseGuard,
    LaneDispatch, LocalityDomain, LocalityPolicy, MapCancel, NoCancel, PauseBarrier, PerfLevel,
    PerfTierKind, SchedulerPartition, SchedulerPolicy, SchedulerStatsSnapshot, Scope, Sme2Governor,
    Sme2Permit, Sme2StatsSnapshot, TaskContext, ThermalState, ThreadPool, ThreadQos, WorkScheduler,
    available_system_memory_bytes, calibrate_host_cpu, calibrate_host_fresh_with_gpu,
    calibrate_host_fresh_with_metrics, calibrate_host_with_cache,
    calibrate_host_with_metrics_cache, current_ambient_cancel, current_ambient_priority,
    current_lane_cap, current_nested_lane_budget, default_host_profile_cache_path,
    detect_thermal_state, global_lane_cap, is_ambient_cancelled, is_in_parallel_scope,
    parse_linux_meminfo_available_bytes, parse_linux_thermal_millic, pin_current_thread_to_cpus,
    recommended_performance_lanes, register_desktop_gpu_yield_probe, set_current_thread_qos,
    set_global_lane_cap, system_memory_budget, try_yield_one_pending_task, with_ambient_context,
    with_lane_cap, with_serial_scope,
};

/// Calibrate (or load from `~/.cache/cauldrun/host_profile.json`) the host's empirical
/// cross-architecture [`HostProfile`], automatically probing live Metal or HIP GPU launch floor
/// and discrete PCIe H2D/D2H bandwidth when available.
///
/// Cache hits return in `< 1 ms` without running microbenchmarks or touching GPU queues.
#[cfg(feature = "scheduler")]
pub fn calibrate_host() -> HostProfile {
    let gpu_name = detected_primary_gpu_name();

    let measure_gpu = || -> GpuCalibrationMetrics {
        #[cfg(feature = "metal")]
        if let Some(ctx) = cauldrun_metal::MetalContext::global() {
            let _ = ctx.sync_noop();
            let mut samples = [0u64; 5];
            for slot in &mut samples {
                *slot = ctx.sync_noop().map_or(0, |r| r.effective_elapsed_us());
            }
            samples.sort_unstable();
            return GpuCalibrationMetrics {
                gpu_name: alloc::string::String::from(ctx.device_name()),
                gpu_launch_floor_us: samples[samples.len() / 2],
                pcie_h2d_gbps_x100: 0,
                pcie_d2h_gbps_x100: 0,
            };
        }

        #[cfg(feature = "hip")]
        if let Some(ctx) = cauldrun_hip::HipContext::global() {
            let info = ctx.device_info();
            let _ = ctx.sync_noop();
            let mut samples = [0u64; 5];
            for slot in &mut samples {
                *slot = ctx.sync_noop().map_or(0, |r| r.effective_elapsed_us());
            }
            samples.sort_unstable();

            let (h2d_x100, d2h_x100) = if !info.unified_memory {
                measure_discrete_pcie_x100(ctx)
            } else {
                (0, 0)
            };

            return GpuCalibrationMetrics {
                gpu_name: info.name,
                gpu_launch_floor_us: samples[samples.len() / 2],
                pcie_h2d_gbps_x100: h2d_x100,
                pcie_d2h_gbps_x100: d2h_x100,
            };
        }

        GpuCalibrationMetrics::default()
    };

    if let Some(path) = default_host_profile_cache_path() {
        calibrate_host_with_metrics_cache(&path, &gpu_name, measure_gpu).0
    } else {
        calibrate_host_fresh_with_metrics(&measure_gpu())
    }
}

#[cfg(all(feature = "scheduler", feature = "hip"))]
fn measure_discrete_pcie_x100(ctx: &cauldrun_hip::HipContext) -> (u64, u64) {
    const PROBE_BYTES: usize = 4 * 1024 * 1024;
    let Ok(mut dev_buf) = ctx.alloc_bytes(PROBE_BYTES) else {
        return (0, 0);
    };
    let mut host = alloc::vec![0x5Au8; PROBE_BYTES];

    let _ = dev_buf.write_bytes(&host);
    let t_h2d = std::time::Instant::now();
    if dev_buf.write_bytes(&host).is_err() {
        return (0, 0);
    }
    let h2d_s = t_h2d.elapsed().as_secs_f64().max(1e-9);

    let t_d2h = std::time::Instant::now();
    if dev_buf.read_bytes(&mut host).is_err() {
        return (0, 0);
    }
    let d2h_s = t_d2h.elapsed().as_secs_f64().max(1e-9);

    let h2d_gbps = (PROBE_BYTES as f64) / h2d_s / 1e9;
    let d2h_gbps = (PROBE_BYTES as f64) / d2h_s / 1e9;
    (
        (h2d_gbps * 100.0).clamp(0.0, u64::MAX as f64) as u64,
        (d2h_gbps * 100.0).clamp(0.0, u64::MAX as f64) as u64,
    )
}

#[cfg(feature = "scheduler")]
fn detected_primary_gpu_name() -> alloc::string::String {
    #[cfg(feature = "metal")]
    if let Some(ctx) = cauldrun_metal::MetalContext::global() {
        return alloc::string::String::from(ctx.device_name());
    }

    #[cfg(feature = "hip")]
    if let Some(ctx) = cauldrun_hip::HipContext::global() {
        return alloc::string::String::from(ctx.device_name());
    }

    alloc::string::String::from("none")
}

#[cfg(feature = "metal")]
pub use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, METAL_PAGE_ALIGN, MetalArenaStats, MetalBufferBinding, MetalBytesBinding,
    MetalComputeGraph, MetalContext, MetalDispatchReceipt, MetalDispatchSpec, MetalError,
    MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedBufferLease, SharedMetalArena,
    SharedMetalBuffer, align_metal_bytes, checked_align_metal_bytes, checked_f64_to_ds, ds_to_f64,
    f64_to_ds,
};

#[cfg(feature = "hip")]
pub use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HIP_BUFFER_ALIGN, HipArchFamily, HipArena, HipArenaStats,
    HipBuffer, HipBufferLease, HipCacheStats, HipCompileOptions, HipComputeGraph, HipContext,
    HipDeviceInfo, HipError, HipEvent, HipFlight, HipFp64Preference, HipKernelArgs, HipPipeline,
    HipPod, PinnedBufferLease, PinnedHostBuffer, align_hip_bytes, c64_to_dsc,
    checked_align_hip_bytes, dsc_to_c64,
};

#[cfg(all(feature = "hip", not(feature = "metal")))]
pub use cauldrun_hip::{checked_f64_to_ds, ds_to_f64, f64_to_ds};

#[cfg(feature = "cluster")]
pub use cauldrun_cluster::{
    ArtifactPolicy, AttestedClaims, AttestedIdentity, BlobDigest, BlobStore, BlobStoreBackend,
    BlobStoreStats, ChunkProgress, ChunkResult, ChunkSpec, ClusterCancelToken, ClusterClient,
    ClusterError, ClusterJob, ClusterJobReport, ClusterWorker, DefaultPolicyEngine,
    EncryptedEnvelope, EnvelopeKey, JobLimits, LabelSelector, LocalCas, MAX_FRAME_BYTES,
    MDNS_SERVICE_TYPE, MdnsAnnouncement, NodeProvisioner, PairingSession, PolicyEngine,
    PoliteWorkstationConfig, ProvisionRequest, ProvisionedNode, PullCoordinator, PullWorker,
    RemoteChunkContext, RetentionPolicy, StaticPeerProvisioner, TargetArtifactKey, TrustRoot,
    WorkerCapabilities, WrappedZoneKey, deterministic_chunk_seed, host_target_triple,
    validate_six_digit_pin,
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
