//! Pure-Rust zero-copy Unified-Memory Apple Metal compute runtime and ~48-bit double-single
//! (`float2`) MSL primitives.
//!
//! All Objective-C / Metal framework bindings live strictly inside `ffi`. Shared buffers use
//! 16 KiB VM pages that the CPU and GPU access directly without copies.
//!
//! [`MetalContext::global`] returns `None` on non-Apple targets, under Miri, when no Metal
//! device is available, or when `CAULDRUN_DISABLE_METAL=1` is set.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod arena;
mod buffer;
mod compute_impl;
mod context;
mod dispatch;
pub mod ds;
mod ffi;
mod io;

pub use arena::{MetalArenaStats, SharedBufferLease, SharedMetalArena};
pub use buffer::{
    MetalBufferBinding, MetalBufferOptions, MetalBytesBinding, MetalHazardTrackingMode, MetalPod,
    MetalPurgeableState, MetalStorageMode, SharedMetalBuffer,
};
pub use cauldrun_core::accelerator::{JobPriority, metal_disabled_by_env};
pub use cauldrun_core::compute::ComputeDispatchReceipt;
pub use context::{MetalContext, MetalPipeline};
pub use dispatch::{
    MetalComputeGraph, MetalDispatchIndirectArgs, MetalDispatchReceipt, MetalDispatchSpec,
    MetalDispatchType, MetalEvent, MetalFlight, MetalIndirectDispatchSpec, MetalQueueKind,
    MetalSharedEvent, MtlSize,
};
pub use ds::{
    DS_FLOAT2_MSL_HEADER, c64_to_dsc, checked_c64_to_dsc, checked_f64_to_ds, ds_to_f64, dsc_to_c64,
    f64_to_ds,
};
pub use io::{MetalIoFileHandle, MetalIoLoadRange, MetalIoPriority, MetalIoQueue, MetalIoStats};

/// Apple Silicon VM page alignment (`16 KiB`) enforced for all `MTLResourceStorageModeShared` allocations.
pub const METAL_PAGE_ALIGN: usize = 16_384;

/// Errors returned by the pure-Rust Metal compute runtime.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MetalError {
    /// Metal is unavailable on this target/host or disabled via `CAULDRUN_DISABLE_METAL=1`.
    #[error("Metal GPU unavailable or disabled")]
    Unavailable,

    /// `newBufferWithLength:options:` returned null or an unaligned pointer.
    #[error("Metal shared buffer allocation failed ({bytes} bytes)")]
    AllocationFailed {
        /// Requested capacity after page rounding, in bytes.
        bytes: usize,
    },

    /// MSL shader compilation or pipeline state creation failed.
    #[error("Metal MSL compile/pipeline failed for `{kernel}`: {message}")]
    CompileFailed {
        /// Name of the kernel or library being compiled.
        kernel: String,
        /// Diagnostic from the Metal compiler.
        message: String,
    },

    /// Kernel function name was not found inside the compiled Metal library.
    #[error("Metal kernel function `{kernel}` not found in library")]
    FunctionNotFound {
        /// Requested entry point.
        kernel: String,
    },

    /// Command buffer creation or execution failed on the GPU.
    #[error("Metal execution failed: {message}")]
    ExecutionFailed {
        /// Diagnostic from command submission or completion.
        message: String,
    },

    /// Invalid dispatch dimensions or buffer/slice bounds.
    #[error("invalid Metal argument: {message}")]
    InvalidArgument {
        /// Explanation of the invalid argument or size.
        message: String,
    },
}

/// Round `bytes` up to a non-zero multiple of [`METAL_PAGE_ALIGN`] (`16 KiB`).
///
/// # Panics
///
/// Panics if the rounded value exceeds `usize::MAX`. Use
/// [`checked_align_metal_bytes`] for sizes derived from user input.
#[inline]
pub const fn align_metal_bytes(bytes: usize) -> usize {
    checked_align_metal_bytes(bytes).expect("Metal page alignment overflow")
}

/// Return the nonzero page-rounded size, or `None` if it overflows `usize`.
#[inline]
pub const fn checked_align_metal_bytes(bytes: usize) -> Option<usize> {
    let min = if bytes == 0 { 1 } else { bytes };
    min.checked_next_multiple_of(METAL_PAGE_ALIGN)
}

fn allocation_size(bytes: usize) -> Result<usize, MetalError> {
    checked_align_metal_bytes(bytes)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "page-aligned Metal allocation exceeds addressable size".into(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cauldrun_core::accelerator::{DeviceScheduler, JobPriority};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    #[test]
    fn align_metal_bytes_rounds_to_16kib_pages() {
        assert_eq!(align_metal_bytes(0), METAL_PAGE_ALIGN);
        assert_eq!(align_metal_bytes(1), METAL_PAGE_ALIGN);
        assert_eq!(align_metal_bytes(16_384), 16_384);
        assert_eq!(align_metal_bytes(16_385), 32_768);
        assert_eq!(align_metal_bytes(65_536), 65_536);

        let last = usize::MAX & !(METAL_PAGE_ALIGN - 1);
        assert_eq!(checked_align_metal_bytes(last), Some(last));
        assert_eq!(checked_align_metal_bytes(last + 1), None);
        assert_eq!(checked_align_metal_bytes(usize::MAX), None);
        assert!(matches!(
            allocation_size(usize::MAX),
            Err(MetalError::InvalidArgument { .. })
        ));
        assert!(allocation_size(isize::MAX as usize).is_err());
    }

    #[test]
    fn metal_probe_smoke_zero_copy_roundtrip() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        assert!(!ctx.device_name().is_empty());
        assert!(ctx.recommended_max_working_set_size() > 0);
        ctx.dispatch_empty_noop()
            .expect("empty Metal command buffer should complete");

        let n: usize = 1024;
        let mut a = ctx.alloc_shared::<f32>(n).expect("alloc a");
        let mut b = ctx.alloc_shared::<f32>(n).expect("alloc b");
        let out = ctx.alloc_shared::<f32>(n).expect("alloc out");

        assert_eq!(a.byte_len() % METAL_PAGE_ALIGN, 0);
        assert_eq!((a.as_ptr() as usize) % cauldrun_core::LANE_ALIGN, 0);

        for (i, slot) in a.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 1.5 - 3.0;
        }
        for (i, slot) in b.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 0.25 + 2.0;
        }

        let msl = r#"
#include <metal_stdlib>
kernel void metal_smoke_fma(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        out[gid] = metal::fma(a[gid], 2.5f, b[gid]);
    }
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("metal_smoke_fma", msl, "metal_smoke_fma")
            .expect("compile smoke MSL kernel");
        let count_u32 = n as u32;

        // SAFETY: Three distinct n-element buffers, with no CPU aliases during execution.
        unsafe {
            ctx.dispatch_1d(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &a),
                    MetalBufferBinding::new(1, &b),
                    MetalBufferBinding::new(2, &out),
                ],
                &[MetalBytesBinding::from_pod(3, &count_u32)],
                n,
                0,
            )
        }
        .expect("dispatch smoke kernel");

        let got = out.as_slice::<f32>(n);
        let a_s = a.as_slice::<f32>(n);
        let b_s = b.as_slice::<f32>(n);
        for i in 0..n {
            let expected = a_s[i].mul_add(2.5f32, b_s[i]);
            assert!(
                (got[i] - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "mismatch at {i}: got {} expected {expected}",
                got[i]
            );
        }
    }

    #[test]
    fn disable_metal_env_subprocess_returns_unavailable() {
        if metal_disabled_by_env() {
            assert!(MetalContext::global().is_none());
            assert!(!MetalContext::is_available());
            assert!(SharedMetalArena::global().is_none());
            assert!(!cauldrun_core::accelerator::unified_memory_available());
            return;
        }

        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(&exe)
            .env("CAULDRUN_DISABLE_METAL", "1")
            .args([
                "--exact",
                "tests::disable_metal_env_subprocess_returns_unavailable",
            ])
            .status()
            .expect("spawn child test with CAULDRUN_DISABLE_METAL=1");

        assert!(
            status.success(),
            "CAULDRUN_DISABLE_METAL=1 subprocess check failed"
        );
    }

    #[test]
    fn shared_arena_lease_bytes_enforces_exact_logical_bytes_and_zero_extra_allocs() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let arena = SharedMetalArena::new(ctx);

        {
            let mut lease = arena.lease_bytes(64).expect("cold lease 64B");
            assert_eq!(lease.logical_bytes(), 64);
            assert_eq!(lease.byte_len(), METAL_PAGE_ALIGN);
            assert_eq!(lease.as_mut_slice::<f32>(16).len(), 16);
            assert_eq!(lease.as_slice::<f32>(16).len(), 16);

            let oob = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = lease.as_slice::<f32>(17);
            }));
            assert!(oob.is_err(), "as_slice beyond logical_bytes must panic");
        }

        for _ in 0..100 {
            let mut lease = arena.lease_bytes(32).expect("warm lease 32B");
            assert_eq!(lease.logical_bytes(), 32);
            assert_eq!(lease.byte_len(), METAL_PAGE_ALIGN);
            assert_eq!(lease.as_mut_slice::<f32>(8).len(), 8);
        }

        let st = arena.stats();
        assert_eq!(st.total_allocations, 1);
        assert_eq!(st.total_reuses, 100);
    }

    #[test]
    fn dispatch_prevalidation_rejects_invalid_arguments_without_exceptions() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        let msl = r#"
#include <metal_stdlib>
kernel void noop_kernel(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) { out[0] = 1.0f; }
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("noop_kernel_validate", msl, "noop_kernel")
            .expect("compile noop kernel");
        let buf = ctx.alloc_shared::<f32>(16).expect("alloc buf");

        // 1. Zero grid dimension.
        let zero_grid = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &[MetalBufferBinding::new(0, &buf)],
                bytes: &[],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(0),
                threadgroup: MtlSize::new_1d(1),
                memory_barrier: false,
            }])
        };
        assert!(matches!(zero_grid, Err(MetalError::InvalidArgument { .. })));

        // 2. Oversized threadgroup exceeding pipeline limit.
        let oversized_tg = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &[MetalBufferBinding::new(0, &buf)],
                bytes: &[],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(pipe.max_threads_per_threadgroup() + 1),
                memory_barrier: false,
            }])
        };
        assert!(matches!(
            oversized_tg,
            Err(MetalError::InvalidArgument { .. })
        ));

        // 3. Out-of-bounds buffer offset.
        let oob_offset = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &[MetalBufferBinding::with_offset(0, &buf, buf.byte_len())],
                bytes: &[],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(1),
                threadgroup: MtlSize::new_1d(1),
                memory_barrier: false,
            }])
        };
        assert!(matches!(
            oob_offset,
            Err(MetalError::InvalidArgument { .. })
        ));

        // 4. Oversized setBytes (> 4096 bytes).
        let big_bytes = [0u8; 4097];
        let oversized_bytes = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &[MetalBufferBinding::new(0, &buf)],
                bytes: &[MetalBytesBinding::new(1, &big_bytes)],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(1),
                threadgroup: MtlSize::new_1d(1),
                memory_barrier: false,
            }])
        };
        assert!(matches!(
            oversized_bytes,
            Err(MetalError::InvalidArgument { .. })
        ));

        // 5. Misaligned threadgroup memory length (not a multiple of 16 bytes).
        let unaligned_tgmem = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &[MetalBufferBinding::new(0, &buf)],
                bytes: &[],
                threadgroup_mem: &[(0, 12)],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(1),
                threadgroup: MtlSize::new_1d(1),
                memory_barrier: false,
            }])
        };
        assert!(matches!(
            unaligned_tgmem,
            Err(MetalError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn interactive_lease_timeslices_multi_pass_dispatch_and_accounts_slices() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        struct CountingSlicedScheduler {
            slices: AtomicU64,
            unchunked: AtomicU64,
            paced: AtomicU64,
        }

        impl DeviceScheduler for CountingSlicedScheduler {
            fn slice_budget(&self, priority: JobPriority) -> Option<Duration> {
                matches!(priority, JobPriority::Batch).then_some(Duration::from_micros(250))
            }

            fn record_unchunked(&self) {
                self.unchunked.fetch_add(1, Ordering::Relaxed);
            }

            fn record_slice(&self, _elapsed_us: u64) {
                self.slices.fetch_add(1, Ordering::Relaxed);
            }

            fn pace(&self, _priority: JobPriority, _elapsed: Duration) {
                self.paced.fetch_add(1, Ordering::Relaxed);
            }
        }

        let msl = r#"
#include <metal_stdlib>
kernel void inc_kernel(device float* data [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    data[gid] += 1.0f;
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("inc_kernel_slice_test", msl, "inc_kernel")
            .expect("compile inc_kernel");
        let n = 256usize;
        let mut buf = ctx.alloc_shared::<f32>(n).expect("alloc buf");
        buf.as_mut_slice::<f32>(n).fill(0.0);

        let bindings = [MetalBufferBinding::new(0, &buf)];
        let pass = MetalDispatchSpec {
            pipeline: &pipe,
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: false,
        };
        let passes = [pass, pass, pass, pass];
        let sched = CountingSlicedScheduler {
            slices: AtomicU64::new(0),
            unchunked: AtomicU64::new(0),
            paced: AtomicU64::new(0),
        };

        // SAFETY: Valid single-buffer passes with exclusive access during execution.
        unsafe { ctx.execute_batch_with_arbiter(&passes, JobPriority::Batch, &sched) }
            .expect("time-sliced multi-pass batch");

        assert!(
            buf.as_slice::<f32>(n)
                .iter()
                .all(|&v| (v - 4.0).abs() < 1e-6)
        );
        assert!(
            sched.slices.load(Ordering::Relaxed) >= 1,
            "sliced batch must record at least one slice"
        );
        assert_eq!(sched.unchunked.load(Ordering::Relaxed), 0);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
