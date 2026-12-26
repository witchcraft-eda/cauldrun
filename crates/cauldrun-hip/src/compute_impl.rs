//! [`cauldrun_core::compute`] zero-overhead trait implementations for AMD HIP/ROCm.
#![forbid(unsafe_code)]

use crate::{HipArena, HipBuffer, HipBufferLease, HipContext, HipError, HipFlight, HipPipeline};
use cauldrun_core::compute::{
    ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeDeviceInfo,
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGraph, ComputePipeline,
    MemoryArchitecture,
};
use std::time::Instant;

/// Replayable HIP compute command graph handle (seam for `hipStreamBeginCapture` / `hipGraphLaunch`).
#[derive(Debug)]
pub struct HipComputeGraph {
    pass_count: usize,
}

impl HipComputeGraph {
    /// Construct an empty placeholder [`HipComputeGraph`] (populated by live HIP stream capture).
    #[inline]
    pub const fn empty() -> Self {
        Self { pass_count: 0 }
    }

    /// Number of compute passes recorded in this graph.
    #[inline]
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }
}

impl ComputeGraph for HipComputeGraph {
    #[inline]
    fn pass_count(&self) -> usize {
        self.pass_count
    }

    fn launch(&self) -> Result<ComputeDispatchReceipt, ComputeError> {
        Err(ComputeError::Unavailable)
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

        let gpu_end_s = self
            .elapsed_ms()
            .ok()
            .filter(|ms| ms.is_finite() && *ms >= 0.0)
            .map_or(0.0, |ms| f64::from(ms) * 1e-3);

        Ok(ComputeDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s,
            wall_elapsed_us,
        })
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
            native_fp64_ratio: if native_fp64 { 0.5 } else { 1.0 / 32.0 },
            fp16_wmma: info.is_rdna() || info.is_cdna(),
            bf16_wmma: info.is_rdna() || info.is_cdna(),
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
            wall_elapsed_us,
        })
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
        assert!(HipComputeGraph::empty().is_empty());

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
