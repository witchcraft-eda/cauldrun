//! Backend-neutral, zero-overhead GPU compute traits ([`ComputeDevice`], [`ComputeBuffer`],
//! [`ComputePipeline`], [`ComputeFlight`], [`ComputeGraph`], and [`ComputeArena`]).
//!
//! Designed to unify Apple Metal (`cauldrun-metal`, zero-copy Unified Memory) and AMD HIP/ROCm
//! (`cauldrun-hip`, explicit discrete VRAM + pinned-host DMA streams), as well as future Vulkan
//! or CUDA backends, without introducing dynamic-dispatch overhead or weakening Metal's zero-copy
//! UMA fast paths.
#![forbid(unsafe_code)]

use alloc::string::String;
use core::ops::{Deref, DerefMut};

/// Physical host↔device memory architecture reported by [`ComputeDeviceInfo`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryArchitecture {
    /// CPU and GPU share coherent physical memory (e.g., Apple Silicon UMA or integrated APUs);
    /// zero-copy host slices avoid explicit PCIe staging transfers.
    Unified,
    /// Dedicated device VRAM separated from host RAM across an interconnect (e.g., PCIe discrete
    /// Radeon/Instinct/GeForce GPUs); benefits from pinned-host DMA staging and stream overlap.
    Discrete,
}

impl MemoryArchitecture {
    /// Stable lowercase identifier for diagnostics, profile caches, and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unified => "unified",
            Self::Discrete => "discrete",
        }
    }

    /// Return `true` when CPU and GPU share physical Unified Memory.
    #[inline]
    pub const fn is_unified(self) -> bool {
        matches!(self, Self::Unified)
    }
}

/// Accelerator runtime backend kind reported by [`ComputeDeviceInfo`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComputeBackendKind {
    /// Apple Metal compute runtime (`cauldrun-metal`).
    Metal,
    /// AMD HIP / ROCm compute runtime (`cauldrun-hip`).
    Hip,
    /// Vulkan compute runtime (reserved for future crates).
    Vulkan,
    /// NVIDIA CUDA compute runtime (reserved for future crates).
    Cuda,
}

impl ComputeBackendKind {
    /// Stable lowercase identifier for diagnostics, cache keys, and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Hip => "hip",
            Self::Vulkan => "vulkan",
            Self::Cuda => "cuda",
        }
    }
}

/// Backend-neutral error type returned by [`ComputeDevice`] and related traits.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ComputeError {
    /// Target compute backend is unavailable on this host or disabled via environment override.
    #[error("compute backend unavailable or disabled")]
    Unavailable,

    /// Device or shared buffer allocation failed.
    #[error("compute buffer allocation failed ({bytes} bytes)")]
    AllocationFailed {
        /// Requested capacity in bytes (possibly after backend page/cacheline alignment).
        bytes: usize,
    },

    /// Runtime shader/kernel compilation or pipeline creation failed.
    #[error("compute kernel compile/pipeline failed for `{kernel}`: {message}")]
    CompileFailed {
        /// Name or label of the kernel or module being compiled.
        kernel: String,
        /// Backend compiler or loader diagnostic message.
        message: String,
    },

    /// Requested kernel entry-point symbol was not found inside the compiled module.
    #[error("compute kernel function `{kernel}` not found")]
    FunctionNotFound {
        /// Missing entry-point symbol name.
        kernel: String,
    },

    /// Queue submission, DMA transfer, or device execution failed.
    #[error("compute execution failed: {message}")]
    ExecutionFailed {
        /// Backend runtime diagnostic message.
        message: String,
    },

    /// Invalid launch geometry, buffer slice bounds, alignment, or argument value.
    #[error("invalid compute argument: {message}")]
    InvalidArgument {
        /// Human-readable description of the invalid argument.
        message: String,
    },
}

/// Static hardware capabilities, memory architecture, and precision characteristics of a [`ComputeDevice`].
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeDeviceInfo {
    /// Backend runtime family (`Metal`, `Hip`, etc.).
    pub backend: ComputeBackendKind,
    /// Human-readable hardware device name.
    pub name: String,
    /// Physical memory architecture (`Unified` vs. `Discrete` VRAM).
    pub memory_architecture: MemoryArchitecture,
    /// `true` when CPU and GPU share coherent physical Unified Memory (`as_unified_bytes` returns `Some`).
    pub unified_memory: bool,
    /// `true` when full- or half-rate native hardware `FP64` is preferred over ~48-bit `ds_float2`.
    pub native_fp64: bool,
    /// Hardware native `FP64`-to-`FP32` throughput ratio (`0.0` when absent, `~0.03125` on RDNA,
    /// `0.5`–`1.0` on datacenter CDNA).
    pub native_fp64_ratio: f32,
    /// `true` if hardware `FP16` matrix/WMMA/simdgroup_matrix acceleration is supported.
    pub fp16_wmma: bool,
    /// `true` if hardware `BF16` matrix/WMMA acceleration is supported.
    pub bf16_wmma: bool,
    /// Hardware SIMD-group / wavefront / warp width (`32` on Metal & RDNA, `64` on CDNA).
    pub wave_size: u32,
    /// Local data share / threadgroup shared memory capacity per workgroup in bytes.
    pub lds_bytes_per_group: usize,
    /// Total device VRAM or unified memory pool size in bytes (`0` if unknown).
    pub vram_bytes: u64,
    /// Recommended working-set or total device VRAM capacity in bytes (`0` if unknown).
    pub max_working_set_bytes: u64,
    /// Advisory unidirectional PCIe / interconnect bandwidth hint in GB/s (`0.0` for zero-copy UMA).
    pub pcie_bandwidth_hint_gbps: f32,
}

impl ComputeDeviceInfo {
    /// Return `true` when callers should prefer ~48-bit double-single (`ds_float2`) GPU kernels
    /// paired with host `FP64` polish rather than native hardware `FP64`.
    #[inline]
    pub fn prefers_double_single(&self) -> bool {
        !self.native_fp64 && self.native_fp64_ratio < 0.25
    }
}

/// Backend-neutral 3D compute dispatch grid or workgroup extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeGrid {
    /// Extent along the X axis.
    pub width: usize,
    /// Extent along the Y axis.
    pub height: usize,
    /// Extent along the Z axis.
    pub depth: usize,
}

impl ComputeGrid {
    /// Construct a 1D extent `(width, 1, 1)`.
    #[inline]
    pub const fn new_1d(width: usize) -> Self {
        Self {
            width,
            height: 1,
            depth: 1,
        }
    }

    /// Construct a 2D extent `(width, height, 1)`.
    #[inline]
    pub const fn new_2d(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            depth: 1,
        }
    }

    /// Construct a 3D extent `(width, height, depth)`.
    #[inline]
    pub const fn new_3d(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    /// Total element volume `width * height * depth`, or `None` on overflow.
    #[inline]
    pub const fn checked_volume(self) -> Option<usize> {
        match self.width.checked_mul(self.height) {
            Some(xy) => xy.checked_mul(self.depth),
            None => None,
        }
    }
}

/// Hardware GPU and host wall-clock timing receipt returned when a compute submission finishes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComputeDispatchReceipt {
    /// Hardware GPU start timestamp in seconds (or `0.0` when backend reports relative deltas only).
    pub gpu_start_s: f64,
    /// Hardware GPU end timestamp in seconds (or relative elapsed seconds when `gpu_start_s == 0.0`).
    pub gpu_end_s: f64,
    /// Host wall-clock duration from submission to completion in microseconds.
    pub wall_elapsed_us: u64,
}

impl ComputeDispatchReceipt {
    /// Hardware GPU execution duration in seconds, if valid timestamps or event deltas were reported.
    #[inline]
    pub fn gpu_elapsed_s(&self) -> Option<f64> {
        let valid_absolute = self.gpu_start_s > 0.0 && self.gpu_end_s >= self.gpu_start_s;
        let valid_relative = self.gpu_start_s == 0.0 && self.gpu_end_s > 0.0;

        if valid_absolute || valid_relative {
            let delta = self.gpu_end_s - self.gpu_start_s;
            delta.is_finite().then_some(delta)
        } else {
            None
        }
    }

    /// Hardware GPU execution duration in microseconds, if valid timestamps were reported.
    #[inline]
    pub fn gpu_elapsed_us(&self) -> Option<u64> {
        self.gpu_elapsed_s().map(|s| {
            let us = s * 1e6 + 0.5;
            us.clamp(0.0, u64::MAX as f64) as u64
        })
    }

    /// Best-available execution duration in microseconds: prefers non-zero hardware GPU
    /// timestamps and falls back to `wall_elapsed_us` when timestamps are unavailable.
    #[inline]
    pub fn effective_elapsed_us(&self) -> u64 {
        self.gpu_elapsed_us()
            .filter(|&us| us > 0)
            .unwrap_or(self.wall_elapsed_us)
    }
}

/// Backend-neutral device or Unified-Memory compute buffer.
pub trait ComputeBuffer {
    /// Physical allocated capacity in bytes (aligned to backend page or cacheline granularity).
    fn byte_len(&self) -> usize;

    /// Logical byte length requested by the owner (`<= byte_len()`).
    fn logical_bytes(&self) -> usize;

    /// `true` if the CPU can access this buffer directly without explicit DMA staging copies.
    fn is_unified_memory(&self) -> bool;

    /// Borrow the logical prefix directly as a host byte slice when backed by Unified Memory.
    ///
    /// Discrete-VRAM backends return `None`; callers can fall back to [`Self::read_bytes`].
    #[inline]
    fn as_unified_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Mutably borrow the logical prefix directly as a host byte slice when backed by Unified Memory.
    ///
    /// Discrete-VRAM backends return `None`; callers can fall back to [`Self::write_bytes`].
    #[inline]
    fn as_unified_bytes_mut(&mut self) -> Option<&mut [u8]> {
        None
    }

    /// Copy the first `dst.len()` bytes from this compute buffer into host slice `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidArgument`] if `dst.len() > self.logical_bytes()`,
    /// [`ComputeError::Unavailable`] on stub targets, or [`ComputeError::ExecutionFailed`] if
    /// a device-to-host transfer fails.
    fn read_bytes(&self, dst: &mut [u8]) -> Result<(), ComputeError>;

    /// Copy `src` bytes into the prefix of this compute buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidArgument`] if `src.len() > self.logical_bytes()`,
    /// [`ComputeError::Unavailable`] on stub targets, or [`ComputeError::ExecutionFailed`] if
    /// a host-to-device transfer fails.
    fn write_bytes(&mut self, src: &[u8]) -> Result<(), ComputeError>;
}

/// Backend-neutral compiled compute kernel pipeline metadata.
pub trait ComputePipeline {
    /// Maximum total threads permitted in a single workgroup / threadgroup / block.
    fn max_threads_per_group(&self) -> usize;

    /// Hardware SIMD-group / wavefront / warp width (`32` on Apple Metal & AMD RDNA, `64` on CDNA).
    fn warp_or_simd_width(&self) -> usize;

    /// Recommended 1D workgroup width (`<= max_threads_per_group`, aligned to SIMD/wavefront width).
    fn recommended_1d_group(&self, total_threads: usize) -> usize;
}

/// Backend-neutral handle to an in-flight asynchronous GPU submission or stream.
pub trait ComputeFlight {
    /// Non-blocking query returning `true` once all queued operations have finished.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::Unavailable`] on stub targets or [`ComputeError::ExecutionFailed`]
    /// if polling the backend fails.
    fn is_complete(&self) -> Result<bool, ComputeError>;

    /// Cooperatively wait for completion and return hardware/wall timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::Unavailable`] on stub targets or [`ComputeError::ExecutionFailed`]
    /// if GPU execution or synchronization fails.
    fn wait(self) -> Result<ComputeDispatchReceipt, ComputeError>;
}

/// Backend-neutral pre-validated replayable compute command graph (cutting repeated launch
/// overhead across iterative AMG, Newton-Raphson, and multi-pass FFT loops).
pub trait ComputeGraph {
    /// Number of compute passes encoded in this graph.
    fn pass_count(&self) -> usize;

    /// Return `true` when no passes are recorded in this graph.
    #[inline]
    fn is_empty(&self) -> bool {
        self.pass_count() == 0
    }

    /// Execute the entire recorded pass sequence and return its hardware/wall timing receipt.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::Unavailable`] on stub targets or [`ComputeError::ExecutionFailed`]
    /// if graph submission or completion fails.
    fn launch(&self) -> Result<ComputeDispatchReceipt, ComputeError>;
}

/// Backend-neutral LRU-budgeted pool of reusable [`ComputeBuffer`] leases.
pub trait ComputeArena {
    /// Concrete buffer type managed by this arena.
    type Buffer: ComputeBuffer;

    /// RAII lease handle returning its buffer to the pool on `Drop`.
    type Lease<'a>: Deref<Target = Self::Buffer> + DerefMut
    where
        Self: 'a;

    /// Lease a buffer with at least `min_bytes` logical capacity, reusing an idle pooled buffer
    /// when possible.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidArgument`] on size overflow,
    /// [`ComputeError::AllocationFailed`] if allocation fails, or [`ComputeError::Unavailable`]
    /// on stub targets.
    fn lease_bytes(&self, min_bytes: usize) -> Result<Self::Lease<'_>, ComputeError>;

    /// Total idle bytes currently retained in this arena's pool.
    fn pooled_bytes(&self) -> usize;

    /// Maximum idle pooled bytes retained before LRU eviction triggers.
    fn max_pooled_bytes(&self) -> usize;

    /// Update the idle pooled byte ceiling, immediately evicting least-recently-used idle buffers
    /// if the current pool exceeds `max_bytes`.
    fn set_max_pooled_bytes(&self, max_bytes: usize);

    /// Release all currently idle pooled buffers back to the underlying compute device.
    fn trim_idle(&self);
}

/// Backend-neutral compute device root providing capability queries, buffer allocation,
/// and minimal synchronization roundtrips.
pub trait ComputeDevice {
    /// Buffer type allocated by this device.
    type Buffer: ComputeBuffer;

    /// Compiled kernel pipeline type owned by this device.
    type Pipeline: ComputePipeline;

    /// Asynchronous flight handle produced by this device.
    type Flight<'a>: ComputeFlight
    where
        Self: 'a;

    /// Replayable command-graph handle produced by this device.
    type Graph<'a>: ComputeGraph
    where
        Self: 'a;

    /// Return static hardware capabilities, UMA status, and native `FP64` preference.
    fn device_info(&self) -> ComputeDeviceInfo;

    /// Allocate a compute buffer with at least `min_bytes` logical capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidArgument`] on overflow,
    /// [`ComputeError::AllocationFailed`] if allocation fails, or [`ComputeError::Unavailable`]
    /// on stub targets.
    fn alloc_bytes(&self, min_bytes: usize) -> Result<Self::Buffer, ComputeError>;

    /// Submit a minimal empty synchronization roundtrip to measure backend dispatch floor.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::Unavailable`] on stub targets or [`ComputeError::ExecutionFailed`]
    /// if submission or synchronization fails.
    fn sync_noop(&self) -> Result<ComputeDispatchReceipt, ComputeError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_grid_and_backend_kind_behave_consistently() {
        assert_eq!(ComputeBackendKind::Metal.as_str(), "metal");
        assert_eq!(ComputeBackendKind::Hip.as_str(), "hip");
        assert_eq!(ComputeBackendKind::Vulkan.as_str(), "vulkan");
        assert_eq!(ComputeBackendKind::Cuda.as_str(), "cuda");

        assert_eq!(MemoryArchitecture::Unified.as_str(), "unified");
        assert!(MemoryArchitecture::Unified.is_unified());
        assert_eq!(MemoryArchitecture::Discrete.as_str(), "discrete");
        assert!(!MemoryArchitecture::Discrete.is_unified());

        assert_eq!(ComputeGrid::new_1d(128).checked_volume(), Some(128));
        assert_eq!(ComputeGrid::new_2d(16, 8).checked_volume(), Some(128));
        assert_eq!(ComputeGrid::new_3d(4, 8, 4).checked_volume(), Some(128));
        assert_eq!(ComputeGrid::new_2d(usize::MAX, 2).checked_volume(), None);
    }

    #[test]
    fn compute_dispatch_receipt_handles_absolute_relative_and_missing_timestamps() {
        let missing = ComputeDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s: 0.0,
            wall_elapsed_us: 42,
        };
        assert_eq!(missing.gpu_elapsed_s(), None);
        assert_eq!(missing.gpu_elapsed_us(), None);
        assert_eq!(missing.effective_elapsed_us(), 42);

        let absolute = ComputeDispatchReceipt {
            gpu_start_s: 120.5,
            gpu_end_s: 120.500_25,
            wall_elapsed_us: 900,
        };
        assert!((absolute.gpu_elapsed_s().unwrap() - 250e-6).abs() < 1e-12);
        assert_eq!(absolute.gpu_elapsed_us(), Some(250));
        assert_eq!(absolute.effective_elapsed_us(), 250);

        let relative = ComputeDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s: 0.000_18,
            wall_elapsed_us: 500,
        };
        assert!((relative.gpu_elapsed_s().unwrap() - 180e-6).abs() < 1e-12);
        assert_eq!(relative.gpu_elapsed_us(), Some(180));
        assert_eq!(relative.effective_elapsed_us(), 180);

        let inverted = ComputeDispatchReceipt {
            gpu_start_s: 5.0,
            gpu_end_s: 4.0,
            wall_elapsed_us: 77,
        };
        assert_eq!(inverted.gpu_elapsed_s(), None);
        assert_eq!(inverted.effective_elapsed_us(), 77);
    }
}
