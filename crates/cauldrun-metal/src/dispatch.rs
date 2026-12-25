//! Metal compute command-batch dispatch, [`MtlSize`], [`MetalDispatchSpec`], and
//! [`cauldrun_core::accelerator::DeviceScheduler`] interactive-lease GPU time-slicing.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{MetalBufferBinding, MetalBytesBinding, MetalContext, MetalError, MetalPipeline};

/// Maximum inline constant payload accepted by `-[MTLComputeCommandEncoder setBytes:length:atIndex:]`.
const MAX_SET_BYTES_LEN: usize = 4096;
/// Required byte alignment for `-[MTLComputeCommandEncoder setThreadgroupMemoryLength:atIndex:]`.
const THREADGROUP_MEM_ALIGN: usize = 16;
/// Maximum argument table slot count (`0..31`) in Metal compute encoders.
const MAX_BUFFER_ARG_INDEX: usize = 31;

/// Validate Metal compute dispatch parameters on the Rust side before invoking `objc_msgSend`
/// so invalid arguments return `Err(MetalError::InvalidArgument)` instead of throwing an
/// Objective-C `NSException` across `extern "C"`.
#[cfg_attr(not(all(target_vendor = "apple", not(miri))), allow(dead_code))]
fn validate_dispatch_pass(
    pass: &MetalDispatchSpec<'_>,
    max_threadgroup_mem_bytes: usize,
) -> Result<(), MetalError> {
    if pass.grid.width == 0
        || pass.grid.height == 0
        || pass.grid.depth == 0
        || pass.threadgroup.width == 0
        || pass.threadgroup.height == 0
        || pass.threadgroup.depth == 0
    {
        return Err(MetalError::InvalidArgument {
            message: "zero Metal dispatch dimension".into(),
        });
    }
    let tg_threads = pass
        .threadgroup
        .width
        .checked_mul(pass.threadgroup.height)
        .and_then(|xy| xy.checked_mul(pass.threadgroup.depth))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "Metal threadgroup size overflow".into(),
        })?;
    let max_tg = pass.pipeline.max_threads_per_threadgroup();
    if tg_threads > max_tg {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "Metal threadgroup size {tg_threads} exceeds pipeline maximum {max_tg}"
            ),
        });
    }
    for b in pass.buffers {
        if b.index >= MAX_BUFFER_ARG_INDEX {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal buffer index {} exceeds argument table limit {MAX_BUFFER_ARG_INDEX}",
                    b.index
                ),
            });
        }
        if b.offset >= b.buffer.byte_len() || (b.offset > 0 && b.offset >= b.buffer.logical_bytes())
        {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal buffer offset {} out of bounds (logical_bytes={}, byte_len={})",
                    b.offset,
                    b.buffer.logical_bytes(),
                    b.buffer.byte_len()
                ),
            });
        }
    }
    for c in pass.bytes {
        if c.index >= MAX_BUFFER_ARG_INDEX {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal inline bytes index {} exceeds argument table limit {MAX_BUFFER_ARG_INDEX}",
                    c.index
                ),
            });
        }
        if c.bytes.is_empty() || c.bytes.len() > MAX_SET_BYTES_LEN {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal setBytes length {} must be in 1..={MAX_SET_BYTES_LEN}",
                    c.bytes.len()
                ),
            });
        }
    }
    let mut total_tg_mem = 0usize;
    for &(idx, len) in pass.threadgroup_mem {
        if idx >= MAX_BUFFER_ARG_INDEX {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal threadgroup memory index {idx} exceeds argument table limit {MAX_BUFFER_ARG_INDEX}"
                ),
            });
        }
        if !len.is_multiple_of(THREADGROUP_MEM_ALIGN) {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal threadgroup memory length {len} must be a multiple of {THREADGROUP_MEM_ALIGN}"
                ),
            });
        }
        total_tg_mem =
            total_tg_mem
                .checked_add(len)
                .ok_or_else(|| MetalError::InvalidArgument {
                    message: "Metal threadgroup memory total length overflow".into(),
                })?;
        if max_threadgroup_mem_bytes > 0 && total_tg_mem > max_threadgroup_mem_bytes {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "Metal threadgroup memory {total_tg_mem} bytes exceeds device maximum {max_threadgroup_mem_bytes}"
                ),
            });
        }
    }
    Ok(())
}

/// 3D grid or threadgroup size matching Metal's `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtlSize {
    /// Extent along the x axis.
    pub width: usize,
    /// Extent along the y axis.
    pub height: usize,
    /// Extent along the z axis.
    pub depth: usize,
}

impl MtlSize {
    /// Build a one-dimensional size with unit height and depth.
    #[inline]
    pub const fn new_1d(width: usize) -> Self {
        Self {
            width,
            height: 1,
            depth: 1,
        }
    }

    /// Build a two-dimensional size with unit depth.
    #[inline]
    pub const fn new_2d(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            depth: 1,
        }
    }
}

/// One compute pass recorded into a Metal command batch. Raw dispatch requires
/// the caller to verify the shader contract and exclusive access to outputs.
///
/// ```compile_fail
/// use cauldrun_metal::{MetalContext, MetalDispatchSpec};
/// fn unchecked(ctx: &MetalContext, passes: &[MetalDispatchSpec<'_>]) {
///     ctx.execute_batch(passes).unwrap();
/// }
/// ```
#[derive(Clone, Copy)]
pub struct MetalDispatchSpec<'a> {
    /// Compiled kernel executed by this pass.
    pub pipeline: &'a MetalPipeline,
    /// Shared buffer arguments referenced by this pass.
    pub buffers: &'a [MetalBufferBinding<'a>],
    /// Inline constant arguments copied into the command encoder.
    pub bytes: &'a [MetalBytesBinding<'a>],
    /// Optional threadgroup shared memory allocations `(index, length_bytes)`.
    pub threadgroup_mem: &'a [(usize, usize)],
    /// If `true`, `grid` is threadgroup count (`dispatchThreadgroups`); if `false`, exact thread count (`dispatchThreads`).
    pub dispatch_by_threadgroups: bool,
    /// Grid dimensions in the units selected by `dispatch_by_threadgroups`.
    pub grid: MtlSize,
    /// Number of threads along each axis of a single group.
    pub threadgroup: MtlSize,
}

#[cfg(all(target_vendor = "apple", not(miri)))]
impl MetalContext {
    /// Submit an empty command buffer and wait for completion (measures raw dispatch floor).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::ExecutionFailed`] if command buffer submission or completion fails.
    pub fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
        self.raw_device().dispatch_empty_noop()
    }

    /// Encode and synchronously execute a sequence of compute passes, automatically honoring
    /// [`cauldrun_core::accelerator::device_scheduler()`]'s interactive lease
    /// GPU time-slicing policy.
    ///
    /// - When unleased or running at `JobPriority::Interactive`, ALL passes execute in ONE
    ///   serial `MTLComputeCommandEncoder` + ONE `MTLCommandBuffer` (amortizing the ~`25–45 µs`
    ///   submission floor with zero extra overhead).
    /// - When running at `JobPriority::Batch` while an interactive client holds an active
    ///   interactive lease, passes are adaptively partitioned into `<= 2.0 ms`
    ///   GPU command-buffer slices with cooperative inter-slice pacing so interactive frames
    ///   never starve.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch(&self, passes: &[MetalDispatchSpec<'_>]) -> Result<(), MetalError> {
        let prio = cauldrun_core::accelerator::device_scheduler().priority();
        // SAFETY: The caller upholds the dispatch contract for every pass.
        unsafe { self.execute_batch_with_priority(passes, prio) }
    }

    /// Execute `passes` under explicit [`cauldrun_core::accelerator::JobPriority`] using the global arbiter.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_priority(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        priority: cauldrun_core::accelerator::JobPriority,
    ) -> Result<(), MetalError> {
        // SAFETY: The caller upholds the dispatch contract for every pass.
        unsafe {
            self.execute_batch_with_arbiter(
                passes,
                priority,
                cauldrun_core::accelerator::device_scheduler(),
            )
        }
    }

    /// Execute `passes` under explicit [`cauldrun_core::accelerator::JobPriority`] and [`cauldrun_core::accelerator::DeviceScheduler`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_arbiter(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        priority: cauldrun_core::accelerator::JobPriority,
        arbiter: &dyn cauldrun_core::accelerator::DeviceScheduler,
    ) -> Result<(), MetalError> {
        if passes.is_empty() {
            return self.dispatch_empty_noop();
        }
        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        if arbiter.slice_budget(priority).is_none() {
            // SAFETY: Caller verified shader ABI, non-zero dimensions, and exclusive output buffers.
            unsafe { self.raw_device().encode_and_wait_passes(passes)? };
            arbiter.record_unchunked();
            return Ok(());
        }

        // Active `InteractiveLease` + `JobPriority::Batch`: partition passes adaptively into
        // `<= 2.0 ms` GPU command buffers with brief cooperative inter-slice pacing.
        let mut idx = 0usize;
        let mut est_pass_us = 0u64;
        while idx < passes.len() {
            let remaining = passes.len() - idx;
            let Some(budget) = arbiter.slice_budget(priority) else {
                // Lease expired or released mid-batch -> immediately coalesce remaining passes.
                // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
                unsafe { self.raw_device().encode_and_wait_passes(&passes[idx..])? };
                arbiter.record_unchunked();
                break;
            };
            let target_us = ((budget.as_micros() as u64) * 3 / 4).max(250);
            let chunk_len = target_us
                .checked_div(est_pass_us)
                .map_or(1, |passes| (passes as usize).clamp(1, remaining));
            let t0 = std::time::Instant::now();
            // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
            unsafe {
                self.raw_device()
                    .encode_and_wait_passes(&passes[idx..idx + chunk_len])?
            };
            let elapsed = t0.elapsed();
            let elapsed_us = elapsed.as_micros().min(u64::MAX as u128) as u64;
            arbiter.record_slice(elapsed_us);
            let per_pass = (elapsed_us / chunk_len as u64).max(1);
            est_pass_us = if est_pass_us == 0 {
                per_pass
            } else {
                (est_pass_us + per_pass) / 2
            };
            idx += chunk_len;
            if idx < passes.len() {
                arbiter.pace(priority, elapsed);
            }
        }
        Ok(())
    }

    /// Convenience 1D single-pass dispatch (`dispatchThreads:threadsPerThreadgroup:`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn dispatch_1d(
        &self,
        pipeline: &MetalPipeline,
        buffers: &[MetalBufferBinding<'_>],
        bytes: &[MetalBytesBinding<'_>],
        grid_threads: usize,
        threadgroup_threads: usize,
    ) -> Result<(), MetalError> {
        let tg = if threadgroup_threads == 0 {
            pipeline.recommended_1d_threadgroup(grid_threads)
        } else {
            threadgroup_threads.min(pipeline.max_threads_per_threadgroup())
        };
        // SAFETY: The caller guarantees valid bindings and exclusive outputs.
        unsafe {
            self.execute_batch(&[MetalDispatchSpec {
                pipeline,
                buffers,
                bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(grid_threads),
                threadgroup: MtlSize::new_1d(tg.max(1)),
            }])
        }
    }
}

#[cfg(not(all(target_vendor = "apple", not(miri))))]
impl MetalContext {
    /// Empty dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    pub fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Priority batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_priority(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _priority: cauldrun_core::accelerator::JobPriority,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Arbiter-scheduled batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_arbiter(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _priority: cauldrun_core::accelerator::JobPriority,
        _arbiter: &dyn cauldrun_core::accelerator::DeviceScheduler,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// 1D dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn dispatch_1d(
        &self,
        _pipeline: &MetalPipeline,
        _buffers: &[MetalBufferBinding<'_>],
        _bytes: &[MetalBytesBinding<'_>],
        _grid_threads: usize,
        _threadgroup_threads: usize,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execute_batch_validates_set_bytes_tgmem_threadgroup_and_buffer_offsets() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        let msl = r#"
#include <metal_stdlib>
kernel void dummy_copy(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        y[gid] = x[gid];
    }
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("dispatch_validate_dummy_copy", msl, "dummy_copy")
            .expect("compile dummy_copy");
        let buf_x = ctx.alloc_shared::<f32>(16).expect("alloc x");
        let buf_y = ctx.alloc_shared::<f32>(16).expect("alloc y");
        let count_u32 = 16u32;
        let valid_buffers = [
            MetalBufferBinding::new(0, &buf_x),
            MetalBufferBinding::new(1, &buf_y),
        ];
        let valid_bytes = [MetalBytesBinding::from_pod(2, &count_u32)];

        // 1. setBytes > 4096 bytes must fail before objc_msgSend.
        let oversized_bytes = vec![0u8; MAX_SET_BYTES_LEN + 1];
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &valid_buffers,
                bytes: &[MetalBytesBinding::new(2, &oversized_bytes)],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(16),
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));

        // 2. Empty setBytes must fail before objc_msgSend.
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &valid_buffers,
                bytes: &[MetalBytesBinding::new(2, &[])],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(16),
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));

        // 3. Unaligned threadgroup_mem (not a multiple of 16 bytes) must fail.
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &valid_buffers,
                bytes: &valid_bytes,
                threadgroup_mem: &[(0, 12)],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(16),
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));

        // 4. Oversized threadgroup_mem exceeding device maximum must fail.
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &valid_buffers,
                bytes: &valid_bytes,
                threadgroup_mem: &[(0, 1024 * 1024)],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(16),
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));

        // 5. Threadgroup volume exceeding pipeline max_threads_per_threadgroup must fail.
        let max_tg = pipe.max_threads_per_threadgroup();
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &valid_buffers,
                bytes: &valid_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(max_tg + 1),
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));

        // 6. 3D threadgroup product exceeding pipeline max must fail.
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &valid_buffers,
                bytes: &valid_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize {
                    width: 32,
                    height: 32,
                    depth: 2,
                },
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));

        // 7. Out-of-bounds buffer offsets (at logical_bytes or byte_len) must fail.
        for bad_offset in [
            buf_x.logical_bytes(),
            buf_x.byte_len(),
            buf_x.byte_len() + 16,
        ] {
            let err = unsafe {
                ctx.execute_batch(&[MetalDispatchSpec {
                    pipeline: &pipe,
                    buffers: &[
                        MetalBufferBinding::with_offset(0, &buf_x, bad_offset),
                        MetalBufferBinding::new(1, &buf_y),
                    ],
                    bytes: &valid_bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(16),
                    threadgroup: MtlSize::new_1d(16),
                }])
            }
            .unwrap_err();
            assert!(matches!(err, MetalError::InvalidArgument { .. }));
        }

        // 8. Argument index out of Metal's 31-slot table must fail.
        let err = unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &pipe,
                buffers: &[
                    MetalBufferBinding::new(MAX_BUFFER_ARG_INDEX, &buf_x),
                    MetalBufferBinding::new(1, &buf_y),
                ],
                bytes: &valid_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(16),
                threadgroup: MtlSize::new_1d(16),
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));
    }
}
