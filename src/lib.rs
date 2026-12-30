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
pub use cauldrun_core::ds;
pub use cauldrun_core::hash;
pub use cauldrun_core::shm as shm_layout;
pub use cauldrun_core::trace;
pub use cauldrun_core::wasm_workers;
pub use cauldrun_core::wisdom;

#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler as scheduler;
#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::cache;
#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::jit;
#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::ooc;
#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::sandbox;
#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::shm;
#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::stream;

#[cfg(feature = "metal")]
pub use cauldrun_metal as metal;

#[cfg(feature = "hip")]
pub use cauldrun_hip as hip;

#[cfg(feature = "cluster")]
pub use cauldrun_cluster as cluster;
#[cfg(feature = "cluster")]
pub use cauldrun_cluster::simtest;

pub use cauldrun_core::{
    Cancelled, ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeDeviceInfo,
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGraph, ComputeGrid,
    ComputePipeline, CoprocessorThresholds, DeterministicBackend, DeterministicFold,
    DeviceScheduler, Executor, Fission, GpuDeviceSlot, GpuDispatchRequest,
    HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HeterogeneousProfile, HeterogeneousSplit,
    HeterogeneousSplitter, HeterogeneousWorkload, HostFingerprint, InlineWasmDriver, JobPriority,
    KernelPreference, LANE_ALIGN, MatrixUnitGovernor, MatrixUnitLease, MemBuffer, MemStack,
    MemoryArchitecture, MemoryBudget, MemoryBudgetExceeded, MemoryReservation, MultiGpuBalancer,
    ParallelBackend, SHM_ARBITER_MAGIC, SHM_ARBITER_PAGE_BYTES, SHM_ARBITER_VERSION,
    SHM_FRAME_HEADER_BYTES, SHM_HEADER_ALIGN, SHM_HEADER_BYTES, SHM_KIND_BULK, SHM_KIND_RING,
    SHM_MIN_CAPACITY_BYTES, SHM_RING_MAGIC, SHM_RING_VERSION, Scratch, ScratchError, ScratchMode,
    Sha256, ShmArbiterPage, ShmArbiterSnapshot, ShmError, ShmRingHeader, StackReq,
    WASM_HDR_IDX_ACTIVE_WORKERS, WASM_HDR_IDX_CANCEL_FLAG, WASM_HDR_IDX_COMPLETED_TASKS,
    WASM_HDR_IDX_EPOCH, WASM_HDR_IDX_HEAD, WASM_HDR_IDX_MAGIC, WASM_HDR_IDX_SLOT_CAPACITY,
    WASM_HDR_IDX_TAIL, WASM_HDR_IDX_TOTAL_TASKS, WASM_HDR_IDX_VERSION, WASM_HDR_IDX_WORKER_COUNT,
    WASM_SLOT_CLAIMED, WASM_SLOT_DONE, WASM_SLOT_EMPTY, WASM_SLOT_IDX_CLAIMED_BY,
    WASM_SLOT_IDX_END, WASM_SLOT_IDX_EPOCH, WASM_SLOT_IDX_GRAIN, WASM_SLOT_IDX_NEXT_ITEM,
    WASM_SLOT_IDX_START, WASM_SLOT_IDX_STATE, WASM_SLOT_READY, WASM_UNCLAIMED_WORKER,
    WASM_WORKER_CACHELINE_BYTES, WASM_WORKER_RING_MAGIC, WASM_WORKER_RING_VERSION,
    WasmSharedRingHeader, WasmWorkerBackend, WasmWorkerDriver, WasmWorkerRing, WasmWorkerTaskSlot,
    WisdomStr, c64_to_dsc, checked_c64_to_dsc, checked_f64_to_ds, ds_to_f64, dsc_to_c64, f64_to_ds,
    fission_scratch_req_for_lanes,
};

#[cfg(feature = "std")]
pub use cauldrun_core::{
    Sme2StreamingRegion, default_matrix_governor, device_scheduler, enter_streaming_region,
    enter_streaming_region_with_hooks, hip_disabled_by_env, is_sme2_streaming_active,
    isolated_by_env, metal_disabled_by_env, register_default_matrix_governor,
    register_device_scheduler, register_metal_uma_probe, sme2_streaming_depth,
    try_enter_streaming_region, unified_memory_available,
};

#[cfg(feature = "scheduler")]
pub use cauldrun_scheduler::{
    ActiveWorkerGuard, ArbiterMode, ArbiterStatsSnapshot, BoundedChannel, CACHE_NS_FFT_WISDOM,
    CACHE_NS_GFC1, CACHE_NS_GSD1, CACHE_NS_HARDWARE_WISDOM, CACHE_NS_HSACO,
    CACHE_NS_MTL_BINARY_ARCHIVE, CACHE_NS_PV_DAG, CACHE_NS_SYMBOLIC_LU, CachePadded, CancelPolicy,
    CancelScope, CancelToken, CheckpointHook, ChecksumVerifyMode, CodeAllocation, CodeArena,
    CodeArenaConfig, CodeArenaStats, CodeArenaTracker, CodeRegion, DEFAULT_CODE_SLAB_BYTES,
    DEFAULT_INTERACTIVE_LEASE_TTL_MS, DEFAULT_METAL_SLICE_BUDGET_US, DEFAULT_METAL_SLICE_PACE_US,
    DEFAULT_MMAP_CACHE_MAX_BYTES, DEFAULT_MMAP_CACHE_MAX_ENTRIES,
    DEFAULT_MMAP_CACHE_MAX_WARM_MAPPINGS, DEFAULT_OOC_PAGE_SIZE, DEFAULT_OOC_PREFETCH_QUEUE_DEPTH,
    DEFAULT_OOC_PREFETCH_WORKERS, DEFAULT_WORKSTATION_ACTIVE_IDLE_THRESHOLD, DesktopGpuYieldGuard,
    DesktopGpuYieldState, Dispatch, DispatchOptions, ExecutionContext, FileBlockStore,
    GenerationEpoch, GpuCalibrationMetrics, HOST_PROFILE_SCHEMA_VERSION, HUGE_PAGE_THRESHOLD_BYTES,
    HardwareArbiter, HardwareTopology, HardwareUnit, HostIdleTelemetry, HostPowerSource,
    HostProfile, InteractiveLease, InteractiveLeaseGuard, JitError, LaneDispatch, LatestReader,
    LatestSlot, LatestWriter, LocalityDomain, LocalityPolicy, MAX_SHM_NAME_LEN,
    MMAP_CACHE_HEADER_BYTES, MMAP_CACHE_MAGIC, MMAP_CACHE_VERSION, MapCancel, MemoryBlockStore,
    MmapCacheConfig, MmapCacheEntry, MmapCacheError, MmapCacheStats, MmapDiskCache, NoCancel,
    NumaBuffer, OOC_PAGE_SIZE_1M, OOC_PAGE_SIZE_64K, OOC_PAGE_SIZE_256K, OocBlockStore, OocError,
    OocPageGuard, OocPageId, OocPageMutGuard, OocPager, OocPagerConfig, OocPagerStats,
    PauseBarrier, PerfLevel, PerfTierKind, PipelineNode, ProducerNode, RawStageNode, RooflineBound,
    RooflineConfig, RooflineKernelSummary, RooflineRecorder, RooflineReport, RooflineSample,
    RooflineSampleMetrics, RooflineScope, SHM_PINNED_PAGE_ALIGN, SHM_PINNED_POOL_MAGIC,
    SHM_PINNED_POOL_VERSION, SandboxBackend, SandboxError, SandboxProfile, SandboxedChild,
    SandboxedCommand, SchedulerPartition, SchedulerPolicy, SchedulerStatsSnapshot, Scope,
    ShmArbiter, ShmBulkArena, ShmPinnedPool, ShmPinnedPoolLayout, ShmPinnedReadGuard,
    ShmPinnedTicket, ShmPinnedWriteGuard, ShmRegion, ShmRing, Sme2Governor, Sme2Permit,
    Sme2StatsSnapshot, StreamPipeline, StreamPipelineOutcome, StreamReceiver, StreamRecvError,
    StreamSendError, StreamSender, StreamTryRecvError, StreamTrySendError, TaskContext,
    ThermalState, ThreadPool, ThreadQos, TransformNode, WorkScheduler,
    available_system_memory_bytes, bounded_channel, calibrate_hardware_wisdom,
    calibrate_hardware_wisdom_with_gpu, calibrate_host_cpu, calibrate_host_fresh_with_gpu,
    calibrate_host_fresh_with_metrics, calibrate_host_with_cache,
    calibrate_host_with_metrics_cache, checked_shm_pinned_pool_layout, classify_gpu_yield_state,
    compute_cache_key, confine_current_process, current_ambient_cancel, current_ambient_priority,
    current_execution_context, current_lane_cap, current_nested_lane_budget,
    current_sandbox_backend, current_thread_allowed_cpus, default_hardware_wisdom_path,
    default_host_profile_cache_path, default_os_gpu_yield_probe, detect_cpu_host_fingerprint,
    detect_gpu_busy_percent, detect_host_fingerprint, detect_host_gpu_yield_state,
    detect_linux_rapl_power_limit_uw, detect_power_source, detect_thermal_state,
    first_touch_chunk_bytes, global_lane_cap, is_ambient_cancelled, is_in_parallel_scope,
    latest_slot, load_hardware_wisdom, load_or_calibrate_hardware_wisdom,
    load_or_calibrate_hardware_wisdom_with_gpu, os_page_size, parse_linux_gpu_busy_percent,
    parse_linux_meminfo_available_bytes, parse_linux_power_supply, parse_linux_rapl_uw,
    parse_linux_thermal_millic, parse_windows_gpu_engine_busy_pct, pin_current_thread_to_cpus,
    recommended_performance_lanes, register_desktop_gpu_yield_probe, sample_host_idle_telemetry,
    save_hardware_wisdom_atomic, set_current_thread_qos, set_global_lane_cap, shared_clock_now_ns,
    spawn_sandboxed, system_idle_duration, system_memory_budget,
    try_with_current_execution_context, try_yield_one_pending_task, with_ambient_context,
    with_execution_context, with_lane_cap, with_serial_scope,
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

#[cfg(feature = "scheduler")]
fn detected_primary_gpu_is_uma() -> bool {
    #[cfg(feature = "metal")]
    if cauldrun_metal::MetalContext::global().is_some() {
        return true;
    }

    #[cfg(feature = "hip")]
    if let Some(ctx) = cauldrun_hip::HipContext::global() {
        return ctx.device_info().unified_memory;
    }

    cfg!(target_vendor = "apple")
}

/// Load or calibrate the host's unified [`HardwareWisdom`] profile at `~/.witchcraft/hw_wisdom.json`
/// (or `CAULDRUN_HW_WISDOM_PATH`), probing the live Metal or HIP GPU identity automatically.
///
/// Cache hits return in `< 1 ms`; cold calibration completes in `< 300 ms`.
#[cfg(feature = "scheduler")]
pub fn load_or_calibrate_host_wisdom() -> HardwareWisdom {
    let sched = WorkScheduler::global();
    let gpu_name = detected_primary_gpu_name();
    let gpu_is_uma = detected_primary_gpu_is_uma();

    if let Some(path) = default_hardware_wisdom_path() {
        load_or_calibrate_hardware_wisdom_with_gpu(sched, &path, &gpu_name, gpu_is_uma).0
    } else {
        calibrate_hardware_wisdom_with_gpu(sched, &gpu_name, gpu_is_uma)
    }
}

#[cfg(feature = "metal")]
pub use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, METAL_PAGE_ALIGN, MetalArenaStats, MetalBufferBinding,
    MetalBufferOptions, MetalBytesBinding, MetalComputeGraph, MetalContext,
    MetalDispatchIndirectArgs, MetalDispatchReceipt, MetalDispatchSpec, MetalDispatchType,
    MetalError, MetalEvent, MetalFlight, MetalHazardTrackingMode, MetalIndirectDispatchSpec,
    MetalIoFileHandle, MetalIoLoadRange, MetalIoPriority, MetalIoQueue, MetalIoStats,
    MetalPipeline, MetalPod, MetalPurgeableState, MetalQueueKind, MetalSharedEvent,
    MetalStorageMode, MtlSize, SharedBufferLease, SharedMetalArena, SharedMetalBuffer,
    align_metal_bytes, checked_align_metal_bytes,
};

#[cfg(feature = "hip")]
pub use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HIP_BUFFER_ALIGN, HIP_PINNED_PAGE_ALIGN, HipArchFamily, HipArena,
    HipArenaStats, HipBuffer, HipBufferLease, HipCacheStats, HipCompileOptions, HipComputeGraph,
    HipContext, HipDeviceInfo, HipError, HipEvent, HipFlight, HipFp64Preference, HipGraph,
    HipGraphExec, HipKernelArgs, HipMultiGpuBalancer, HipPeerLink, HipPinnedPool,
    HipPinnedPoolLease, HipPinnedPoolStats, HipPipeline, HipPipelineTelemetry, HipPod,
    HipTripleBufferedPipeline, PinnedBufferLease, PinnedHostBuffer, align_hip_bytes,
    checked_align_hip_bytes, estimate_hip_throughput_weight, receipt_from_hip_ms,
};

#[cfg(feature = "cluster")]
pub use cauldrun_cluster::{
    ATTESTED_CLAIMS_OID, AdaptiveDagAction, AdaptiveDagReport, AdaptiveWaveSnapshot,
    ArtifactPolicy, AttestedClaims, AttestedIdentity, BlobDigest, BlobStore, BlobStoreBackend,
    BlobStoreStats, CHUNKED_MANIFEST_MAGIC, CasGcReport, CertRevocationList, ChunkProgress,
    ChunkRef, ChunkResult, ChunkSpec, ChunkedBlobManifest, ClusterCancelToken, ClusterClient,
    ClusterError, ClusterJob, ClusterJobReport, ClusterRoutingOptions, ClusterWorker,
    CostTierPolicy, DEFAULT_SIM_BASE_EPOCH_S, DagBranchDecision, DagExecutionReport, DagExecutor,
    DagNode, DagNodeOutput, DagNodeReceipt, DagSpec, DefaultPolicyEngine, DeltaSyncReport,
    ENV_SANDBOX_ROLE, ENV_SHM_BULK_BYTES, ENV_SHM_BULK_NAME, ENV_SHM_RING_NAME, EncryptedEnvelope,
    EnvelopeKey, FastCdcConfig, FleetPacingMode, JobLimits, LabelSelector, LocalCas,
    MAX_FRAME_BYTES, MDNS_MULTICAST_V4, MDNS_PORT, MDNS_SERVICE_TYPE, MdnsAnnouncement,
    MdnsBrowser, MdnsResponder, NodeProvisioner, NodeTlsIdentity, OsPowerThermalProbe,
    PairingClient, PairingGrant, PairingServer, PairingSession, PanelCacheStats, PanelKey,
    PanelLease, PeerHardwareSummary, PolicyEngine, PoliteWorkstationConfig, PowerSource,
    PowerThermalHysteresis, PowerThermalHysteresisConfig, PowerThermalProbe, PowerThermalSnapshot,
    ProvisionRequest, ProvisionedNode, PullCoordinator, PullWorker, RemoteChunkContext,
    ResumableUpload, RetentionPolicy, STREAM_CHUNK_BYTES, ServiceTemplateKind,
    SimAdaptiveDagRunReport, SimClock, SimCluster, SimDagRunReport, SimFaultEvent, SimFaultKind,
    SimFaultProfile, SimRng, SimWorkerSpec, SimulatedPowerThermalProbe, SingleTransferPanelBuffer,
    Spake2CoordinatorExchange, Spake2WorkerHandshake, StaticPeerProvisioner, StragglerPolicy,
    TargetArtifactKey, TaskReceiptCache, ThermalPressure, TrustRoot, WorkerCapabilities,
    WorkerCliAction, WorkerDaemonConfig, WorkerSandboxPolicy, WorkerSandboxRole, WorkloadAffinity,
    WrappedZoneKey, aead_open, aead_seal, build_coordinator_server_config,
    build_worker_client_config, canonical_policy_digest, chunk_slice, compress_chunk,
    compute_dag_action_key, decode_mdns_response, decode_power_thermal_labels, decompress_chunk,
    deterministic_chunk_seed, diff_missing_chunks, encode_mdns_query, encode_mdns_response,
    encode_power_thermal_labels, extract_claims_from_cert_der, fill_random,
    fuzz_decode_encrypted_envelope, fuzz_decode_mdns_packet, fuzz_decode_wire_frame,
    fuzz_parse_pairing_uri, host_target_triple, is_mdns_service_query, parse_worker_cli_args,
    random_bytes_32, random_nonce, reassemble_from_chunks, render_service_template,
    tls_crypto_provider, validate_six_digit_pin, worker_cli_help,
};

#[cfg(feature = "http-cas")]
pub use cauldrun_cluster::{HttpPresignedCas, PresignedUrlProvider, StaticPrefixUrlProvider};

/// Build a [`PoliteWorkstationConfig`] wired directly to the local host's OS memory budget,
/// live [`HardwareArbiter`] desktop GPU-yield / thermal probes, and optional [`PauseBarrier`].
#[cfg(all(feature = "scheduler", feature = "cluster"))]
pub fn polite_workstation_config_from_arbiter(
    memory_fraction: f64,
    fallback_memory_bytes: u64,
    pause_barrier: Option<std::sync::Arc<PauseBarrier>>,
) -> PoliteWorkstationConfig {
    let budget = system_memory_budget(memory_fraction, fallback_memory_bytes);
    let pause_probe = pause_barrier.map(|barrier| {
        std::sync::Arc::new(move || barrier.is_pause_requested())
            as std::sync::Arc<dyn Fn() -> bool + Send + Sync>
    });

    PoliteWorkstationConfig {
        memory_budget: Some(std::sync::Arc::new(budget)),
        default_chunk_memory_bytes: 0,
        gpu_yield_probe: Some(std::sync::Arc::new(|| {
            HardwareArbiter::global().should_yield_discrete_gpu(JobPriority::Batch)
        })),
        pause_probe,
        yield_poll_interval: std::time::Duration::from_millis(25),
    }
}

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

        let wisdom = calibrate_hardware_wisdom(sched);
        let cfg = RooflineConfig::from_wisdom(&wisdom);
        let recorder = RooflineRecorder::with_capacity(cfg, 16);
        recorder.record(RooflineSample::new(
            "facade_smoke",
            1_000,
            1_000,
            100,
            HardwareUnit::CpuSimd,
        ));
        assert_eq!(recorder.report().sample_count, 1);
    }

    #[cfg(feature = "cluster")]
    #[test]
    fn facade_cluster_cr23_cr25_reexports_work() {
        let cfg = FastCdcConfig::fine_grained();
        let manifest = chunk_slice(b"cauldrun-facade-fastcdc-check", &cfg).expect("chunk_slice");
        assert_eq!(manifest.total_bytes, 29);

        let panel_buf = SingleTransferPanelBuffer::with_capacity(4);
        let lease = panel_buf
            .get_or_fetch(PanelKey::new(1, 1), 1, || Ok::<_, ()>(std::vec![1u8, 2, 3]))
            .expect("panel lease");
        assert_eq!(lease.as_slice(), &[1, 2, 3]);
        drop(lease);
        assert_eq!(panel_buf.resident_panels(), 0);

        let probe = SimulatedPowerThermalProbe::new(PowerThermalSnapshot::ac_nominal(0));
        assert_eq!(probe.sample().power_source, PowerSource::AcLine);

        let routing = ClusterRoutingOptions::default().with_affinity(WorkloadAffinity::Sme2Matrix);
        assert_eq!(routing.workload_affinity, WorkloadAffinity::Sme2Matrix);
        let policy = WorkerSandboxPolicy::strict_worker();
        assert_eq!(policy.role(), WorkerSandboxRole::ClusterWorker);
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn facade_v04_runtime_reexports_work() {
        let ctx = ExecutionContext::interactive().into_arc();
        let sched = WorkScheduler::global();

        let winner = with_execution_context(&ctx, || {
            sched
                .with_context(&ctx)
                .race(32, |i, _| (i == 17).then_some(i * 2))
        });

        assert_eq!(winner, Some((17, 34)));

        let (writer, reader) = latest_slot::<u32>();
        writer.publish(1);
        writer.publish(42);
        assert_eq!(reader.take_latest().map(|(_, v)| v), Some(42));

        let _backend = current_sandbox_backend();
        let _jit_ok = CodeArena::is_supported();
    }
}
