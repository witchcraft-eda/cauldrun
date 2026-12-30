//! [`cauldrun_core::compute`] zero-overhead trait implementations for AMD HIP/ROCm.
#![forbid(unsafe_code)]

pub use crate::graph::HipComputeGraph;
use crate::{
    HipArchFamily, HipArena, HipBuffer, HipBufferLease, HipContext, HipDeviceInfo, HipError,
    HipFlight, HipPipeline,
};
use cauldrun_core::compute::{
    ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeDeviceInfo,
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGraph, ComputePipeline,
    GpuDeviceSlot, GpuDispatchRequest, MemoryArchitecture, MultiGpuBalancer,
};
use std::time::Instant;

#[inline]
pub(crate) fn gpu_ms_to_hardware_ns(gpu_ms: f32) -> Option<u64> {
    if gpu_ms.is_finite() && gpu_ms > 0.0 {
        let ns = (f64::from(gpu_ms) * 1e6).round();
        Some(ns.clamp(1.0, u64::MAX as f64) as u64)
    } else {
        None
    }
}

/// Construct a [`ComputeDispatchReceipt`] from a hardware `hipEventElapsedTime` duration in
/// milliseconds and measured host wall-clock latency in microseconds.
#[inline]
pub fn receipt_from_hip_ms(gpu_ms: f32, wall_elapsed_us: u64) -> ComputeDispatchReceipt {
    let gpu_end_s = if gpu_ms.is_finite() && gpu_ms >= 0.0 {
        f64::from(gpu_ms) * 1e-3
    } else {
        0.0
    };

    ComputeDispatchReceipt {
        gpu_start_s: 0.0,
        gpu_end_s,
        gpu_hardware_ns: gpu_ms_to_hardware_ns(gpu_ms),
        wall_elapsed_us,
    }
}

impl ComputeGraph for HipComputeGraph {
    #[inline]
    fn pass_count(&self) -> usize {
        HipComputeGraph::pass_count(self)
    }

    fn launch(&self) -> Result<ComputeDispatchReceipt, ComputeError> {
        let t0 = Instant::now();
        let gpu_ms = self.launch_live().map_err(ComputeError::from)?;
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        Ok(receipt_from_hip_ms(gpu_ms, wall_elapsed_us))
    }
}

impl From<HipError> for ComputeError {
    fn from(err: HipError) -> Self {
        match err {
            HipError::Unavailable => Self::Unavailable,
            HipError::AllocationFailed { bytes } => Self::AllocationFailed { bytes },
            HipError::CompileFailed { kernel, message } => Self::CompileFailed { kernel, message },
            HipError::FunctionNotFound { kernel } => Self::FunctionNotFound { kernel },
            HipError::ExecutionFailed { message } => Self::ExecutionFailed { message },
            HipError::InvalidArgument { message } => Self::InvalidArgument { message },
        }
    }
}

impl ComputeBuffer for HipBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        HipBuffer::byte_len(self)
    }

    #[inline]
    fn logical_bytes(&self) -> usize {
        HipBuffer::logical_bytes(self)
    }

    #[inline]
    fn is_unified_memory(&self) -> bool {
        false
    }

    #[inline]
    fn read_bytes(&self, dst: &mut [u8]) -> Result<(), ComputeError> {
        self.copy_to_host::<u8>(dst).map_err(ComputeError::from)
    }

    #[inline]
    fn write_bytes(&mut self, src: &[u8]) -> Result<(), ComputeError> {
        self.copy_from_host::<u8>(src).map_err(ComputeError::from)
    }
}

impl ComputePipeline for HipPipeline {
    #[inline]
    fn max_threads_per_group(&self) -> usize {
        self.max_threads_per_block()
    }

    #[inline]
    fn warp_or_simd_width(&self) -> usize {
        self.wavefront_size()
    }

    #[inline]
    fn recommended_1d_group(&self, total_threads: usize) -> usize {
        self.recommended_1d_block_size(total_threads) as usize
    }
}

impl ComputeFlight for HipFlight {
    #[inline]
    fn is_complete(&self) -> Result<bool, ComputeError> {
        HipFlight::is_complete(self).map_err(ComputeError::from)
    }

    fn wait(self) -> Result<ComputeDispatchReceipt, ComputeError> {
        let t0 = Instant::now();
        self.synchronize().map_err(ComputeError::from)?;
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        let gpu_ms = self
            .elapsed_ms()
            .ok()
            .filter(|ms| ms.is_finite() && *ms >= 0.0)
            .unwrap_or(0.0);

        Ok(receipt_from_hip_ms(gpu_ms, wall_elapsed_us))
    }
}

impl ComputeArena for HipArena {
    type Buffer = HipBuffer;
    type Lease<'a> = HipBufferLease<'a>;

    #[inline]
    fn lease_bytes(&self, min_bytes: usize) -> Result<Self::Lease<'_>, ComputeError> {
        self.lease_device_bytes(min_bytes)
            .map_err(ComputeError::from)
    }

    #[inline]
    fn pooled_bytes(&self) -> usize {
        self.stats().pooled_device_bytes
    }

    #[inline]
    fn max_pooled_bytes(&self) -> usize {
        self.max_device_idle_bytes()
    }

    #[inline]
    fn set_max_pooled_bytes(&self, max_bytes: usize) {
        self.set_max_device_idle_bytes(max_bytes);
    }

    #[inline]
    fn trim_idle(&self) {
        HipArena::trim_idle(self);
    }
}

impl ComputeDevice for HipContext {
    type Buffer = HipBuffer;
    type Pipeline = HipPipeline;
    type Flight<'a> = HipFlight;
    type Graph<'a> = HipComputeGraph;

    fn device_info(&self) -> ComputeDeviceInfo {
        let info = self.info();
        let native_fp64 = info.prefers_native_fp64();
        let unified = info.integrated;

        ComputeDeviceInfo {
            backend: ComputeBackendKind::Hip,
            name: info.name.clone(),
            memory_architecture: if unified {
                MemoryArchitecture::Unified
            } else {
                MemoryArchitecture::Discrete
            },
            unified_memory: unified,
            native_fp64,
            native_fp64_ratio: info.estimated_fp64_to_fp32_ratio(),
            fp16_wmma: info.supports_wmma_f16() || info.is_cdna(),
            bf16_wmma: info.supports_wmma_f16() || info.is_cdna(),
            wave_size: info.wavefront_size,
            lds_bytes_per_group: info.shared_mem_per_block,
            vram_bytes: info.total_global_mem,
            max_working_set_bytes: info.total_global_mem,
            pcie_bandwidth_hint_gbps: if unified { 0.0 } else { 32.0 },
        }
    }

    #[inline]
    fn alloc_bytes(&self, min_bytes: usize) -> Result<Self::Buffer, ComputeError> {
        self.alloc_device_bytes(min_bytes)
            .map_err(ComputeError::from)
    }

    fn sync_noop(&self) -> Result<ComputeDispatchReceipt, ComputeError> {
        let t0 = Instant::now();
        self.dispatch_empty_noop().map_err(ComputeError::from)?;
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        Ok(ComputeDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s: 0.0,
            gpu_hardware_ns: None,
            wall_elapsed_us,
        })
    }
}

/// Directed peer-to-peer memory access link between two live HIP device ordinals, probed via
/// `hipDeviceCanAccessPeer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HipPeerLink {
    /// Source HIP device ordinal.
    pub src_device_id: i32,
    /// Destination HIP device ordinal.
    pub dst_device_id: i32,
    /// Whether `hipDeviceCanAccessPeer(src, dst)` reported direct peer-to-peer DMA support.
    pub can_access_peer: bool,
}

/// Estimate a positive relative compute throughput weight (`>= 0.01`) for a [`HipDeviceInfo`]
/// from its multiprocessor count, peak shader clock, architecture family, and discrete vs.
/// integrated status.
#[inline]
pub fn estimate_hip_throughput_weight(info: &HipDeviceInfo) -> f64 {
    let mps = f64::from(info.multi_processor_count.max(1));
    let clock_ghz = if info.clock_rate_khz > 0 {
        f64::from(info.clock_rate_khz) / 1_000_000.0
    } else {
        1.0
    };
    let arch_factor = match info.arch_family() {
        HipArchFamily::Cdna => 1.5,
        HipArchFamily::Rdna => 1.0,
        HipArchFamily::Other => 0.5,
    };
    let discrete_factor = if info.integrated { 0.25 } else { 1.0 };
    (mps * clock_ghz * arch_factor * discrete_factor).max(0.01)
}

/// Live AMD HIP multi-GPU load balancer binding [`MultiGpuBalancer`] directly to
/// [`HipContext::all_devices`], live `hipMemGetInfo` free-VRAM telemetry, and
/// `hipDeviceCanAccessPeer` peer-to-peer topology discovery.
///
/// On non-HIP hosts (macOS, Miri) or when `CAULDRUN_DISABLE_HIP=1` is set, [`Self::discover`]
/// cleanly returns an empty balancer without erroring.
pub struct HipMultiGpuBalancer {
    contexts: Vec<HipContext>,
    balancer: MultiGpuBalancer,
    peer_links: Vec<HipPeerLink>,
}

impl HipMultiGpuBalancer {
    /// Discover every available AMD HIP GPU via [`HipContext::all_devices`], probe live free VRAM
    /// via `hipMemGetInfo`, and probe directed peer-to-peer DMA access via `hipDeviceCanAccessPeer`.
    pub fn discover() -> Self {
        Self::from_contexts(HipContext::all_devices())
    }

    /// Construct a [`HipMultiGpuBalancer`] from an explicit list of live [`HipContext`] handles,
    /// seeding each [`GpuDeviceSlot`] with live `hipMemGetInfo` headroom and probing pairwise
    /// `hipDeviceCanAccessPeer` links.
    pub fn from_contexts(contexts: Vec<HipContext>) -> Self {
        let mut slots = Vec::with_capacity(contexts.len());
        for ctx in &contexts {
            let mut slot = GpuDeviceSlot::new(
                ctx.device_id().max(0) as usize,
                ctx.device_info(),
                estimate_hip_throughput_weight(ctx.info()),
            );
            match ctx.mem_info() {
                Ok((free, _total)) => {
                    slot.free_vram_bytes = free;
                    slot.healthy = true;
                }
                Err(HipError::Unavailable) => {
                    // Runtime does not export `hipMemGetInfo`; retain static `total_global_mem`.
                }
                Err(_) => {
                    slot.healthy = false;
                }
            }
            slots.push(slot);
        }

        let mut peer_links = Vec::new();
        for src in &contexts {
            let src_id = src.device_id();
            for dst in &contexts {
                let dst_id = dst.device_id();
                if src_id == dst_id {
                    continue;
                }
                let can_access_peer = src.can_access_peer(dst_id).unwrap_or(false);
                peer_links.push(HipPeerLink {
                    src_device_id: src_id,
                    dst_device_id: dst_id,
                    can_access_peer,
                });
            }
        }

        Self {
            contexts,
            balancer: MultiGpuBalancer::new(slots),
            peer_links,
        }
    }

    /// Number of managed live HIP GPUs (`0` when HIP is disabled or unavailable).
    #[inline]
    pub fn len(&self) -> usize {
        self.contexts.len()
    }

    /// Return `true` when no live HIP GPUs were discovered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.contexts.is_empty()
    }

    /// Borrow all managed live [`HipContext`] handles.
    #[inline]
    pub fn contexts(&self) -> &[HipContext] {
        &self.contexts
    }

    /// Look up the live [`HipContext`] matching `device_id`.
    #[inline]
    pub fn context_for(&self, device_id: usize) -> Option<&HipContext> {
        let ord = i32::try_from(device_id).ok()?;
        self.contexts.iter().find(|c| c.device_id() == ord)
    }

    /// Borrow the underlying backend-neutral [`MultiGpuBalancer`].
    #[inline]
    pub fn balancer(&self) -> &MultiGpuBalancer {
        &self.balancer
    }

    /// Mutably borrow the underlying backend-neutral [`MultiGpuBalancer`].
    #[inline]
    pub fn balancer_mut(&mut self) -> &mut MultiGpuBalancer {
        &mut self.balancer
    }

    /// Consume this wrapper and return the populated [`MultiGpuBalancer`].
    #[inline]
    pub fn into_balancer(self) -> MultiGpuBalancer {
        self.balancer
    }

    /// Borrow all probed directed `hipDeviceCanAccessPeer` links between distinct managed GPUs.
    #[inline]
    pub fn peer_links(&self) -> &[HipPeerLink] {
        &self.peer_links
    }

    /// Return `true` if `src_device_id` can directly access `dst_device_id` via peer-to-peer DMA.
    #[inline]
    pub fn can_access_peer(&self, src_device_id: usize, dst_device_id: usize) -> bool {
        let (Ok(src), Ok(dst)) = (i32::try_from(src_device_id), i32::try_from(dst_device_id))
        else {
            return false;
        };
        self.peer_links
            .iter()
            .find(|l| l.src_device_id == src && l.dst_device_id == dst)
            .is_some_and(|l| l.can_access_peer)
    }

    /// Re-query live `hipMemGetInfo` on every managed GPU and refresh its tracked free VRAM and
    /// health status inside [`MultiGpuBalancer`].
    pub fn refresh_vram(&mut self) {
        for ctx in &self.contexts {
            let id = ctx.device_id().max(0) as usize;
            match ctx.mem_info() {
                Ok((free, _total)) => {
                    self.balancer.update_free_vram(id, free);
                    self.balancer.set_device_healthy(id, true);
                }
                Err(HipError::Unavailable) => {}
                Err(_) => {
                    self.balancer.set_device_healthy(id, false);
                }
            }
        }
    }

    /// Select the highest-scoring eligible HIP `device_id` for `req` without modifying counters.
    #[inline]
    pub fn select_best_device(&self, req: &GpuDispatchRequest) -> Option<usize> {
        self.balancer.select_best_device(req)
    }

    /// Acquire the best eligible HIP GPU for `req`, incrementing `in_flight_jobs` and deducting
    /// `reserve_vram_bytes` from tracked free VRAM.
    #[inline]
    pub fn acquire_device(
        &mut self,
        req: &GpuDispatchRequest,
        reserve_vram_bytes: u64,
    ) -> Option<usize> {
        self.balancer.acquire_device(req, reserve_vram_bytes)
    }

    /// Release one completed job on `device_id`, restoring `released_vram_bytes`.
    #[inline]
    pub fn release_device(&mut self, device_id: usize, released_vram_bytes: u64) {
        self.balancer.release_device(device_id, released_vram_bytes);
    }

    /// Partition `total_units` proportionally across all eligible live HIP GPUs.
    #[inline]
    pub fn partition_work_units(
        &self,
        total_units: usize,
        req: &GpuDispatchRequest,
    ) -> Vec<(usize, usize)> {
        self.balancer.partition_work_units(total_units, req)
    }
}

impl std::fmt::Debug for HipMultiGpuBalancer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipMultiGpuBalancer")
            .field("device_count", &self.contexts.len())
            .field("balancer", &self.balancer)
            .field("peer_links", &self.peer_links)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_compute_device<D: ComputeDevice>() {}
    fn assert_compute_arena<A: ComputeArena>() {}
    fn assert_compute_pipeline<P: ComputePipeline>() {}
    fn assert_compute_flight<F: ComputeFlight>() {}
    fn assert_compute_graph<G: ComputeGraph>() {}

    #[test]
    fn hip_types_implement_compute_traits_and_error_mapping() {
        assert_compute_device::<HipContext>();
        assert_compute_arena::<HipArena>();
        assert_compute_pipeline::<HipPipeline>();
        assert_compute_flight::<HipFlight>();
        assert_compute_graph::<HipComputeGraph>();
        let mut empty = HipComputeGraph::empty();
        assert!(empty.is_empty());
        assert!(!empty.is_live());
        assert!(!empty.supports_kernel_param_update());
        assert_eq!(empty.kernel_node_count(), 0);
        assert_eq!(empty.launch(), Err(ComputeError::Unavailable));
        assert_eq!(empty.launch_repeat(10), Err(HipError::Unavailable));
        assert_eq!(
            empty.update_kernel_node_params(0, &crate::HipKernelArgs::new()),
            Err(HipError::Unavailable)
        );

        let receipt = receipt_from_hip_ms(0.25, 400);
        assert_eq!(receipt.gpu_hardware_ns, Some(250_000));
        assert_eq!(receipt.hardware_gpu_elapsed_ns(), Some(250_000));
        assert_eq!(receipt.gpu_elapsed_us(), Some(250));
        assert_eq!(receipt_from_hip_ms(0.0, 100).gpu_hardware_ns, None);
        assert_eq!(receipt_from_hip_ms(f32::NAN, 100).gpu_hardware_ns, None);

        assert_eq!(
            ComputeError::from(HipError::Unavailable),
            ComputeError::Unavailable
        );
        assert_eq!(
            ComputeError::from(HipError::AllocationFailed { bytes: 512 }),
            ComputeError::AllocationFailed { bytes: 512 }
        );
        assert_eq!(
            ComputeError::from(HipError::FunctionNotFound { kernel: "k".into() }),
            ComputeError::FunctionNotFound { kernel: "k".into() }
        );

        if let Some(ctx) = HipContext::global() {
            let info = ctx.device_info();
            assert_eq!(info.backend, ComputeBackendKind::Hip);
            assert!(!info.unified_memory);
            assert!(info.max_working_set_bytes > 0);

            let mut buf = ctx.alloc_bytes(256).expect("alloc hip bytes");
            assert!(!buf.is_unified_memory());
            assert!(buf.as_unified_bytes().is_none());

            let payload = [0x5Au8; 256];
            buf.write_bytes(&payload).expect("write hip bytes");

            let mut back = [0u8; 256];
            buf.read_bytes(&mut back).expect("read hip bytes");
            assert_eq!(back, payload);
        }
    }
}
