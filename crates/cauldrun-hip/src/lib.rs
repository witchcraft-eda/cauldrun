//! Dynamic-FFI AMD HIP/ROCm compute runtime, runtime `hiprtc` compiler with SHA-256 on-disk
//! HSACO cache, asynchronous pinned-host [`HipFlight`] pipelines, LRU buffer arena, and ~48-bit
//! double-single (`float2`) HIP math primitives.
//!
//! All raw `amdhip64` / `hiprtc` dynamic library symbols live strictly inside `ffi`. Zero
//! build-time `hipcc` or ROCm C++ SDK headers are required: [`HipContext::global`] returns
//! `None` on macOS, Miri, non-GPU hosts, `docs.rs`, and when `CAULDRUN_DISABLE_HIP=1` is set.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod arena;
mod buffer;
mod cache;
mod compute_impl;
mod context;
mod device;
pub mod ds;
mod ffi;
mod flight;
mod graph;
mod pipeline;

pub use arena::{
    HIP_PINNED_PAGE_ALIGN, HipArena, HipArenaStats, HipBufferLease, HipPinnedPool,
    HipPinnedPoolLease, HipPinnedPoolStats, PinnedBufferLease,
};
pub use buffer::{HipBuffer, HipKernelArgs, HipPod, PinnedHostBuffer};
pub use cauldrun_core::accelerator::hip_disabled_by_env;
pub use cauldrun_core::compute::ComputeDispatchReceipt;
pub use compute_impl::{
    HipComputeGraph, HipMultiGpuBalancer, HipPeerLink, estimate_hip_throughput_weight,
    receipt_from_hip_ms,
};
pub use context::HipContext;
pub use device::{HipArchFamily, HipDeviceInfo, HipFp64Preference};
pub use ds::{
    DS_FLOAT2_HIP_HEADER, c64_to_dsc, checked_c64_to_dsc, checked_f64_to_ds, ds_to_f64, dsc_to_c64,
    f64_to_ds,
};
pub use flight::{HipEvent, HipFlight, HipPipelineTelemetry, HipTripleBufferedPipeline};
pub use graph::{HipGraph, HipGraphExec};
pub use pipeline::{Dim3, HipCacheStats, HipCompileOptions, HipPipeline};

/// Device/pinned buffer allocation granularity (`256` bytes, matching AMD GPU cacheline & DMA alignment).
pub const HIP_BUFFER_ALIGN: usize = 256;

/// Errors returned by the dynamic-FFI AMD HIP compute runtime.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HipError {
    /// AMD HIP or `hiprtc` is unavailable on this host/target or disabled via `CAULDRUN_DISABLE_HIP=1`.
    #[error("AMD HIP GPU unavailable or disabled")]
    Unavailable,

    /// Device (`hipMalloc`) or pinned host (`hipHostMalloc`) memory allocation failed.
    #[error("HIP buffer allocation failed ({bytes} bytes)")]
    AllocationFailed {
        /// Requested capacity after alignment rounding, in bytes.
        bytes: usize,
    },

    /// Runtime `hiprtc` compilation or `hipModuleLoadData` failed.
    #[error("HIP kernel compile/load failed for `{kernel}`: {message}")]
    CompileFailed {
        /// Name or label of the kernel module being compiled.
        kernel: String,
        /// Diagnostic from `hiprtc` or the HIP module loader.
        message: String,
    },

    /// Entry-point function name was not found inside the compiled HSACO module.
    #[error("HIP kernel function `{kernel}` not found in module")]
    FunctionNotFound {
        /// Requested `extern "C"` kernel symbol.
        kernel: String,
    },

    /// Stream, event, memory transfer, or kernel launch failed on the GPU.
    #[error("HIP execution failed: {message}")]
    ExecutionFailed {
        /// Diagnostic from the HIP runtime.
        message: String,
    },

    /// Invalid launch geometry, buffer bounds, alignment, or argument value.
    #[error("invalid HIP argument: {message}")]
    InvalidArgument {
        /// Explanation of the invalid argument.
        message: String,
    },
}

/// Round `bytes` up to a non-zero multiple of [`HIP_BUFFER_ALIGN`] (`256` bytes).
///
/// # Panics
///
/// Panics if the rounded value overflows `usize`. Use [`checked_align_hip_bytes`] for untrusted sizes.
#[inline]
pub const fn align_hip_bytes(bytes: usize) -> usize {
    checked_align_hip_bytes(bytes).expect("HIP buffer alignment overflow")
}

/// Return the nonzero [`HIP_BUFFER_ALIGN`]-rounded size, or `None` if it overflows `usize`.
#[inline]
pub const fn checked_align_hip_bytes(bytes: usize) -> Option<usize> {
    let min = if bytes == 0 { 1 } else { bytes };
    min.checked_next_multiple_of(HIP_BUFFER_ALIGN)
}

pub(crate) fn allocation_size(bytes: usize) -> Result<usize, HipError> {
    checked_align_hip_bytes(bytes)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| HipError::InvalidArgument {
            message: "aligned HIP allocation exceeds addressable size".into(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_hip_bytes_rounds_to_256_bytes() {
        assert_eq!(align_hip_bytes(0), HIP_BUFFER_ALIGN);
        assert_eq!(align_hip_bytes(1), HIP_BUFFER_ALIGN);
        assert_eq!(align_hip_bytes(256), 256);
        assert_eq!(align_hip_bytes(257), 512);

        let last = usize::MAX & !(HIP_BUFFER_ALIGN - 1);
        assert_eq!(checked_align_hip_bytes(last), Some(last));
        assert_eq!(checked_align_hip_bytes(last + 1), None);
        assert!(matches!(
            allocation_size(usize::MAX),
            Err(HipError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn disable_hip_env_subprocess_returns_unavailable() {
        if hip_disabled_by_env() {
            assert!(HipContext::global().is_none());
            assert!(!HipContext::is_available());
            assert!(HipContext::devices().is_empty());
            assert!(HipContext::all_devices().is_empty());
            assert!(HipMultiGpuBalancer::discover().is_empty());
            assert!(HipArena::global().is_none());
            assert!(matches!(
                HipContext::for_device(0),
                Err(HipError::Unavailable)
            ));
            return;
        }

        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(&exe)
            .env("CAULDRUN_DISABLE_HIP", "1")
            .args([
                "--exact",
                "tests::disable_hip_env_subprocess_returns_unavailable",
            ])
            .status()
            .expect("spawn child test with CAULDRUN_DISABLE_HIP=1");

        assert!(
            status.success(),
            "CAULDRUN_DISABLE_HIP=1 subprocess check failed"
        );
    }

    #[test]
    fn hip_probe_smoke_kernel_and_async_flight_overlap() {
        let Some(ctx) = HipContext::global() else {
            return;
        };

        let info = ctx.info();
        assert!(!info.name.is_empty());
        assert!(!info.gcn_arch_name.is_empty());
        assert!(info.total_global_mem > 0);
        assert!(info.wavefront_size == 32 || info.wavefront_size == 64);

        let (free, total) = ctx.mem_info().expect("mem_info");
        assert!(total > 0 && free <= total);

        ctx.dispatch_empty_noop()
            .expect("empty HIP sync noop should complete");

        let src = r#"
extern "C" __global__ void hip_smoke_fma(
    const float* a,
    const float* b,
    float* out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = fmaf(a[gid], 2.5f, b[gid]);
    }
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("hip_smoke_fma", src, "hip_smoke_fma")
            .expect("compile hip_smoke_fma");
        // Second lookup must hit in-memory cache.
        let before_hits = ctx.cache_stats().memory_hits;
        let _pipe2 = ctx
            .get_or_compile_pipeline("hip_smoke_fma", src, "hip_smoke_fma")
            .expect("cached hip_smoke_fma");
        assert!(ctx.cache_stats().memory_hits > before_hits);

        let n = 4096usize;
        let bytes = n * std::mem::size_of::<f32>();
        let mut h_a = ctx.alloc_pinned::<f32>(n).expect("pinned a");
        let mut h_b = ctx.alloc_pinned::<f32>(n).expect("pinned b");
        let mut h_out = ctx.alloc_pinned::<f32>(n).expect("pinned out");

        for i in 0..n {
            h_a.as_mut_slice::<f32>(n)[i] = (i as f32) * 0.5 - 10.0;
            h_b.as_mut_slice::<f32>(n)[i] = (i as f32) * 0.25 + 3.0;
        }

        let mut d_a = ctx.alloc_device::<f32>(n).expect("dev a");
        let mut d_b = ctx.alloc_device::<f32>(n).expect("dev b");
        let d_out = ctx.alloc_device::<f32>(n).expect("dev out");

        let flight = ctx.create_flight().expect("create flight");
        let mut args = HipKernelArgs::with_capacity(4);
        let n_u32 = n as u32;
        args.push_buffer(&d_a)
            .push_buffer(&d_b)
            .push_buffer(&d_out)
            .push_pod(&n_u32);

        let block_x = pipe.recommended_1d_block_size(n);
        let grid = Dim3::grid_1d_for(n_u32, block_x);
        let block = Dim3::new_1d(block_x);

        flight.record_start().expect("record_start");
        // SAFETY: All pinned and device buffers remain alive and unaliased through `synchronize()`.
        unsafe {
            flight
                .upload_async(&h_a, &mut d_a, bytes)
                .expect("upload a");
            flight
                .upload_async(&h_b, &mut d_b, bytes)
                .expect("upload b");
            flight.launch(&pipe, grid, block, 0, &args).expect("launch");
            flight
                .download_async(&d_out, &mut h_out, bytes)
                .expect("download out");
        }
        flight.record_end().expect("record_end");
        flight.synchronize().expect("synchronize");

        let elapsed_ms = flight.elapsed_ms().expect("elapsed_ms");
        assert!(
            (0.0..50.0).contains(&elapsed_ms),
            "unexpected GPU elapsed_ms={elapsed_ms}"
        );

        let got = h_out.as_slice::<f32>(n);
        let a_s = h_a.as_slice::<f32>(n);
        let b_s = h_b.as_slice::<f32>(n);
        for i in 0..n {
            let want = a_s[i].mul_add(2.5f32, b_s[i]);
            assert!(
                (got[i] - want).abs() <= 1e-5 * want.abs().max(1.0),
                "mismatch at {i}: got={} want={want}",
                got[i]
            );
        }
    }

    #[test]
    fn hip_arena_reuses_and_evicts_lru_buffers() {
        let Some(ctx) = HipContext::global() else {
            return;
        };
        // Small idle limit (`2048` bytes) to exercise deterministic LRU eviction.
        let arena = HipArena::with_limits(ctx, 2048, 2048);

        {
            let lease = arena.lease_device_bytes(256).expect("dev lease 1");
            assert_eq!(lease.logical_bytes(), 256);
            assert_eq!(lease.byte_len(), 256);
        }
        for _ in 0..50 {
            let lease = arena.lease_device_bytes(200).expect("dev reuse");
            assert_eq!(lease.logical_bytes(), 200);
        }
        let st = arena.stats();
        assert_eq!(st.device_allocations, 1);
        assert_eq!(st.device_reuses, 50);

        // Allocate pinned buffers exceeding idle limit so LRU evicts oldest.
        {
            let p1 = arena.lease_pinned_bytes(1024).expect("p1");
            let p2 = arena.lease_pinned_bytes(1024).expect("p2");
            let p3 = arena.lease_pinned_bytes(1024).expect("p3");
            drop(p1);
            drop(p2);
            drop(p3);
        }
        let st2 = arena.stats();
        assert!(st2.pinned_evictions >= 1);
        assert!(st2.pooled_pinned_bytes <= 2048);

        arena.trim_idle();
        let st3 = arena.stats();
        assert_eq!(st3.pooled_device_buffers, 0);
        assert_eq!(st3.pooled_pinned_buffers, 0);
    }

    #[test]
    fn launch_prevalidation_rejects_invalid_geometry_and_lds() {
        let Some(ctx) = HipContext::global() else {
            return;
        };
        let src = r#"
extern "C" __global__ void noop_hip(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 1.0f;
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("noop_hip_validate", src, "noop_hip")
            .expect("compile noop_hip");
        let buf = ctx.alloc_device::<f32>(16).expect("alloc buf");
        let mut args = HipKernelArgs::new();
        args.push_buffer(&buf);

        // Zero grid
        let err = unsafe { ctx.launch_sync(&pipe, Dim3::new_1d(0), Dim3::new_1d(1), 0, &args) };
        assert!(matches!(err, Err(HipError::InvalidArgument { .. })));

        // Oversized block
        let err = unsafe {
            ctx.launch_sync(
                &pipe,
                Dim3::new_1d(1),
                Dim3::new_1d((pipe.max_threads_per_block() + 1) as u32),
                0,
                &args,
            )
        };
        assert!(matches!(err, Err(HipError::InvalidArgument { .. })));

        // Oversized LDS
        let err = unsafe {
            ctx.launch_sync(&pipe, Dim3::new_1d(1), Dim3::new_1d(32), 1024 * 1024, &args)
        };
        assert!(matches!(err, Err(HipError::InvalidArgument { .. })));

        // Out-of-bounds buffer offset
        let mut bad_args = HipKernelArgs::new();
        assert!(matches!(
            bad_args.push_buffer_offset(&buf, buf.byte_len() + 4),
            Err(HipError::InvalidArgument { .. })
        ));
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
