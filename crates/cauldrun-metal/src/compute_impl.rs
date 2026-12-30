//! [`cauldrun_core::compute`] zero-overhead trait implementations for Apple Metal.
#![forbid(unsafe_code)]

use crate::{
    MetalComputeGraph, MetalContext, MetalDispatchReceipt, MetalError, MetalFlight, MetalPipeline,
    SharedBufferLease, SharedMetalArena, SharedMetalBuffer,
};
use cauldrun_core::compute::{
    ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeDeviceInfo,
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGraph, ComputePipeline,
    MemoryArchitecture,
};

impl From<MetalError> for ComputeError {
    fn from(err: MetalError) -> Self {
        match err {
            MetalError::Unavailable => Self::Unavailable,
            MetalError::AllocationFailed { bytes } => Self::AllocationFailed { bytes },
            MetalError::CompileFailed { kernel, message } => {
                Self::CompileFailed { kernel, message }
            }
            MetalError::FunctionNotFound { kernel } => Self::FunctionNotFound { kernel },
            MetalError::ExecutionFailed { message } => Self::ExecutionFailed { message },
            MetalError::InvalidArgument { message } => Self::InvalidArgument { message },
        }
    }
}

impl From<MetalDispatchReceipt> for ComputeDispatchReceipt {
    #[inline]
    fn from(receipt: MetalDispatchReceipt) -> Self {
        Self {
            gpu_start_s: receipt.gpu_start_s,
            gpu_end_s: receipt.gpu_end_s,
            gpu_hardware_ns: receipt.hardware_gpu_elapsed_ns(),
            wall_elapsed_us: receipt.wall_elapsed_us,
        }
    }
}

impl ComputeBuffer for SharedMetalBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        SharedMetalBuffer::byte_len(self)
    }

    #[inline]
    fn logical_bytes(&self) -> usize {
        SharedMetalBuffer::logical_bytes(self)
    }

    #[inline]
    fn is_unified_memory(&self) -> bool {
        cfg!(all(target_vendor = "apple", not(miri))) && self.is_cpu_accessible()
    }

    #[inline]
    fn as_unified_bytes(&self) -> Option<&[u8]> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.is_cpu_accessible()
                .then(|| self.as_slice::<u8>(self.logical_bytes()))
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            None
        }
    }

    #[inline]
    fn as_unified_bytes_mut(&mut self) -> Option<&mut [u8]> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            if !self.is_cpu_accessible() {
                return None;
            }
            let len = self.logical_bytes();
            Some(self.as_mut_slice::<u8>(len))
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            None
        }
    }

    fn read_bytes(&self, dst: &mut [u8]) -> Result<(), ComputeError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            if !self.is_cpu_accessible() {
                return Err(ComputeError::InvalidArgument {
                    message: "cannot read CPU bytes directly from StorageModePrivate buffer".into(),
                });
            }

            if dst.len() > self.logical_bytes() {
                return Err(ComputeError::InvalidArgument {
                    message: format!(
                        "SharedMetalBuffer::read_bytes out of bounds ({} > {})",
                        dst.len(),
                        self.logical_bytes()
                    ),
                });
            }

            if !dst.is_empty() {
                dst.copy_from_slice(self.as_slice::<u8>(dst.len()));
            }

            Ok(())
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = dst;
            Err(ComputeError::Unavailable)
        }
    }

    fn write_bytes(&mut self, src: &[u8]) -> Result<(), ComputeError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.write_slice(src).map_err(ComputeError::from)
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = src;
            Err(ComputeError::Unavailable)
        }
    }
}

impl ComputePipeline for MetalPipeline {
    #[inline]
    fn max_threads_per_group(&self) -> usize {
        self.max_threads_per_threadgroup()
    }

    #[inline]
    fn warp_or_simd_width(&self) -> usize {
        self.thread_execution_width()
    }

    #[inline]
    fn recommended_1d_group(&self, total_threads: usize) -> usize {
        self.recommended_1d_threadgroup(total_threads)
    }
}

impl ComputeFlight for MetalFlight<'_> {
    #[inline]
    fn is_complete(&self) -> Result<bool, ComputeError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            Ok(MetalFlight::is_complete(self))
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            Err(ComputeError::Unavailable)
        }
    }

    #[inline]
    fn wait(self) -> Result<ComputeDispatchReceipt, ComputeError> {
        MetalFlight::wait(self)
            .map(ComputeDispatchReceipt::from)
            .map_err(ComputeError::from)
    }
}

impl ComputeGraph for MetalComputeGraph<'_> {
    #[inline]
    fn pass_count(&self) -> usize {
        MetalComputeGraph::pass_count(self)
    }

    #[inline]
    fn launch(&self) -> Result<ComputeDispatchReceipt, ComputeError> {
        self.launch_timed()
            .map(ComputeDispatchReceipt::from)
            .map_err(ComputeError::from)
    }
}

impl ComputeArena for SharedMetalArena {
    type Buffer = SharedMetalBuffer;
    type Lease<'a> = SharedBufferLease<'a>;

    #[inline]
    fn lease_bytes(&self, min_bytes: usize) -> Result<Self::Lease<'_>, ComputeError> {
        SharedMetalArena::lease_bytes(self, min_bytes).map_err(ComputeError::from)
    }

    #[inline]
    fn pooled_bytes(&self) -> usize {
        self.stats().pooled_bytes
    }

    #[inline]
    fn max_pooled_bytes(&self) -> usize {
        SharedMetalArena::max_pooled_bytes(self)
    }

    #[inline]
    fn set_max_pooled_bytes(&self, max_bytes: usize) {
        SharedMetalArena::set_max_pooled_bytes(self, max_bytes);
    }

    #[inline]
    fn trim_idle(&self) {
        SharedMetalArena::trim_idle(self);
    }
}

impl ComputeDevice for MetalContext {
    type Buffer = SharedMetalBuffer;
    type Pipeline = MetalPipeline;
    type Flight<'a> = MetalFlight<'a>;
    type Graph<'a> = MetalComputeGraph<'a>;

    fn device_info(&self) -> ComputeDeviceInfo {
        let unified = self.has_unified_memory();
        let ws = self.recommended_max_working_set_size();

        ComputeDeviceInfo {
            backend: ComputeBackendKind::Metal,
            name: self.device_name().to_owned(),
            memory_architecture: if unified {
                MemoryArchitecture::Unified
            } else {
                MemoryArchitecture::Discrete
            },
            unified_memory: unified,
            native_fp64: false,
            native_fp64_ratio: 0.0,
            fp16_wmma: self.supports_fp16_wmma(),
            bf16_wmma: self.supports_bf16_wmma(),
            wave_size: 32,
            lds_bytes_per_group: self.max_threadgroup_memory_bytes(),
            vram_bytes: ws,
            max_working_set_bytes: ws,
            pcie_bandwidth_hint_gbps: if unified { 0.0 } else { 32.0 },
        }
    }

    #[inline]
    fn alloc_bytes(&self, min_bytes: usize) -> Result<Self::Buffer, ComputeError> {
        self.alloc_shared_bytes(min_bytes)
            .map_err(ComputeError::from)
    }

    #[inline]
    fn sync_noop(&self) -> Result<ComputeDispatchReceipt, ComputeError> {
        self.dispatch_empty_noop_timed()
            .map(ComputeDispatchReceipt::from)
            .map_err(ComputeError::from)
    }
}
