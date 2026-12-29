//! Metal compute command-batch dispatch, [`MtlSize`], [`MetalDispatchSpec`],
//! [`MetalDispatchReceipt`], asynchronous [`MetalFlight`], and
//! [`cauldrun_core::accelerator::DeviceScheduler`] interactive-lease GPU time-slicing.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{MetalBufferBinding, MetalBytesBinding, MetalContext, MetalError, MetalPipeline};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

/// Compute command-encoder dispatch concurrency mode (`MTLDispatchType`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalDispatchType {
    /// Execute encoded compute passes strictly in submission order (`MTLDispatchTypeSerial`).
    #[default]
    Serial,
    /// Allow independent compute passes inside one encoder to overlap on the GPU
    /// (`MTLDispatchTypeConcurrent`), synchronized explicitly via `memory_barrier: true`.
    Concurrent,
}

/// GPU-side cross-command-buffer synchronization event (`id<MTLEvent>`).
///
/// Created via [`MetalContext::create_event`] and passed to
/// [`MetalContext::dispatch_batch_async_with_events`] to chain dependent GPU submissions
/// without waiting on the CPU between command buffers.
pub struct MetalEvent {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    inner: crate::ffi::RawEvent,
    next_value: AtomicU64,
}

impl std::fmt::Debug for MetalEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalEvent")
            .field("last_value", &self.last_signaled_value())
            .finish()
    }
}

impl MetalEvent {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    #[inline]
    pub(crate) fn from_raw(inner: crate::ffi::RawEvent) -> Self {
        Self {
            inner,
            next_value: AtomicU64::new(0),
        }
    }

    #[cfg(all(target_vendor = "apple", not(miri)))]
    #[inline]
    pub(crate) fn raw_event(&self) -> &crate::ffi::RawEvent {
        &self.inner
    }

    /// Atomically allocate the next monotonic non-zero signal value (`1, 2, 3, ...`) for
    /// coordinating dependent command buffers on this event.
    #[inline]
    pub fn next_signal_value(&self) -> u64 {
        self.next_value
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
    }

    /// Return the most recent monotonic signal value handed out by [`Self::next_signal_value`]
    /// (`0` if none has been allocated yet).
    #[inline]
    pub fn last_signaled_value(&self) -> u64 {
        self.next_value.load(Ordering::Relaxed)
    }
}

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

/// Hardware GPU and wall-clock timing receipt returned after a Metal command buffer finishes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MetalDispatchReceipt {
    /// Hardware GPU start timestamp in seconds (`MTLCommandBuffer.GPUStartTime`), or `0.0`.
    pub gpu_start_s: f64,
    /// Hardware GPU end timestamp in seconds (`MTLCommandBuffer.GPUEndTime`), or `0.0`.
    pub gpu_end_s: f64,
    /// Host wall-clock duration from command submission to completion in microseconds.
    pub wall_elapsed_us: u64,
}

impl MetalDispatchReceipt {
    /// Hardware GPU execution duration in seconds, if valid timestamps were reported.
    #[inline]
    pub fn gpu_elapsed_s(&self) -> Option<f64> {
        if self.gpu_start_s > 0.0 && self.gpu_end_s >= self.gpu_start_s {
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
            let us = (s * 1e6).round();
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
    /// If `true`, emit `memoryBarrierWithScope:MTLBarrierScopeBuffers` before dispatching this
    /// pass inside the current serial compute command encoder.
    pub memory_barrier: bool,
}

impl<'a> MetalDispatchSpec<'a> {
    /// Return a copy of this dispatch spec with an intra-encoder buffer memory barrier enabled.
    #[inline]
    pub const fn with_memory_barrier(mut self) -> Self {
        self.memory_barrier = true;
        self
    }
}

/// Pre-validated replayable multi-pass Metal compute graph borrowing its context, pipelines,
/// and buffers for `'a`.
///
/// Validates every pass's geometry, bindings, inline byte lengths, and threadgroup memory limits
/// once at construction. When the Apple GPU and passes support Metal compute Indirect Command
/// Buffers (`MTLIndirectCommandBuffer`), all passes are pre-encoded once into a GPU-resident
/// ICB and replayed in a single `executeCommandsInBuffer:withRange:` call on every
/// [`Self::launch_timed`] invocation; passes using inline `setBytes` seamlessly fall back to
/// single-encoder serial dispatch.
pub struct MetalComputeGraph<'a> {
    ctx: &'a MetalContext,
    passes: Vec<MetalDispatchSpec<'a>>,
    #[cfg(all(target_vendor = "apple", not(miri)))]
    indirect: Option<crate::ffi::RawIndirectGraph>,
}

impl<'a> MetalComputeGraph<'a> {
    /// Pre-validate `passes` and construct a replayable [`MetalComputeGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if any pass violates dispatch pre-validation rules,
    /// or [`MetalError::Unavailable`] on non-Apple / Miri targets.
    ///
    /// # Safety
    /// Every pass in `passes` must uphold shader ABI, buffer bounds, alignment, and race-free
    /// exclusive output access across every subsequent [`Self::launch_timed`] invocation until
    /// this graph is dropped.
    pub unsafe fn new(
        ctx: &'a MetalContext,
        passes: &[MetalDispatchSpec<'a>],
    ) -> Result<Self, MetalError> {
        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = (ctx, passes);
            Err(MetalError::Unavailable)
        }

        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            let max_tg_mem = ctx.max_threadgroup_memory_bytes();
            for pass in passes {
                validate_dispatch_pass(pass, max_tg_mem)?;
            }

            // SAFETY: Caller guarantees buffer/pipeline lifetimes for `'a` and valid shader ABI.
            let indirect = unsafe { ctx.raw_device().try_build_indirect_graph(passes) };

            Ok(Self {
                ctx,
                passes: passes.to_vec(),
                indirect,
            })
        }
    }

    /// Number of compute passes encoded in this graph.
    #[inline]
    pub fn pass_count(&self) -> usize {
        self.passes.len()
    }

    /// Return `true` when this graph replays through a pre-encoded `MTLIndirectCommandBuffer`.
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.indirect.is_some()
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            false
        }
    }

    /// Execute the entire recorded pass sequence (via pre-encoded `MTLIndirectCommandBuffer`
    /// replay when unleased or interactive, or time-sliced serial encoding under batch leases)
    /// and return hardware/wall timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or [`MetalError::ExecutionFailed`]
    /// if GPU submission or completion fails.
    pub fn launch_timed(&self) -> Result<MetalDispatchReceipt, MetalError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            let arbiter = cauldrun_core::accelerator::device_scheduler();
            let prio = arbiter.priority();
            if let Some(ref icb) = self.indirect
                && arbiter.slice_budget(prio).is_none()
            {
                // SAFETY: `MetalComputeGraph::new` validated every pass and holds borrows for `'a`.
                let timing = unsafe { self.ctx.raw_device().execute_indirect_graph(icb)? };
                let receipt = MetalDispatchReceipt {
                    gpu_start_s: timing.gpu_start_s,
                    gpu_end_s: timing.gpu_end_s,
                    wall_elapsed_us: timing.wall_elapsed_us,
                };
                cauldrun_core::trace::record_gpu_slice(
                    receipt.gpu_start_s,
                    receipt.gpu_end_s,
                    receipt.effective_elapsed_us(),
                    false,
                );
                arbiter.record_unchunked();
                return Ok(receipt);
            }
        }

        // SAFETY: `MetalComputeGraph::new` validated every pass and the caller established the
        // shader ABI / exclusive-access invariant for the lifetime `'a` of this graph.
        unsafe { self.ctx.execute_batch_timed(&self.passes) }
    }

    /// Replay the recorded compute graph asynchronously, returning a [`MetalFlight`] handle
    /// that keeps this graph (and its borrowed buffers/pipelines) alive until completion.
    ///
    /// Uses the pre-encoded `MTLIndirectCommandBuffer` when available, otherwise falls back
    /// to direct serial encoding into a single retained command buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or [`MetalError::ExecutionFailed`]
    /// if GPU submission fails.
    pub fn launch_async(&self) -> Result<MetalFlight<'_>, MetalError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            if let Some(ref icb) = self.indirect {
                // SAFETY: `MetalComputeGraph::new` validated every pass and `&self` borrows `'a`
                // for the duration of the returned `MetalFlight<'_>`.
                let inner = unsafe { self.ctx.raw_device().execute_indirect_graph_async(icb)? };
                return Ok(MetalFlight {
                    inner,
                    _borrow: PhantomData,
                });
            }

            // SAFETY: Same validated passes borrowed by `&self`.
            let inner = unsafe {
                self.ctx
                    .raw_device()
                    .encode_and_commit_async(&self.passes)?
            };
            Ok(MetalFlight {
                inner,
                _borrow: PhantomData,
            })
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            Err(MetalError::Unavailable)
        }
    }
}

/// RAII handle to an asynchronously committed Metal command buffer.
///
/// While a [`MetalFlight`] is live, every pipeline and [`crate::SharedMetalBuffer`] bound to it
/// remains immutably borrowed for `'a`, preventing concurrent CPU mutation or premature deallocation
/// while the GPU executes. Dropping a [`MetalFlight`] without calling [`Self::wait`] still waits
/// for GPU completion before releasing the command buffer, making early returns and unwinds sound.
///
/// ```compile_fail
/// use cauldrun_metal::{MetalBufferBinding, MetalContext, MetalPipeline, SharedMetalBuffer};
///
/// fn cannot_mutate_while_in_flight(
///     ctx: &MetalContext,
///     pipe: &MetalPipeline,
///     buf: &mut SharedMetalBuffer,
/// ) {
///     let flight = unsafe {
///         ctx.dispatch_1d_async(pipe, &[MetalBufferBinding::new(0, buf)], &[], 64, 64)
///     }.unwrap();
///     // Must fail to compile: `buf` is still borrowed by `flight`.
///     let _ = buf.as_mut_slice::<f32>(64);
///     let _ = flight.wait();
/// }
/// ```
pub struct MetalFlight<'a> {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    inner: crate::ffi::RawFlight,
    _borrow: PhantomData<&'a ()>,
}

impl MetalFlight<'_> {
    /// Non-blocking check returning `true` once the GPU command buffer has finished executing.
    #[inline]
    pub fn is_complete(&self) -> bool {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.inner.is_complete()
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            true
        }
    }

    /// Block cooperatively until the GPU command buffer completes and return its timing receipt.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::ExecutionFailed`] if the GPU command buffer failed during execution,
    /// or [`MetalError::Unavailable`] on non-Apple targets.
    pub fn wait(self) -> Result<MetalDispatchReceipt, MetalError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            let timing = self.inner.wait()?;
            let receipt = MetalDispatchReceipt {
                gpu_start_s: timing.gpu_start_s,
                gpu_end_s: timing.gpu_end_s,
                wall_elapsed_us: timing.wall_elapsed_us,
            };
            cauldrun_core::trace::record_gpu_slice(
                receipt.gpu_start_s,
                receipt.gpu_end_s,
                receipt.effective_elapsed_us(),
                false,
            );
            Ok(receipt)
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            Err(MetalError::Unavailable)
        }
    }
}

#[cfg(not(all(target_vendor = "apple", not(miri))))]
impl Drop for MetalFlight<'_> {
    #[inline]
    fn drop(&mut self) {}
}

#[cfg(all(target_vendor = "apple", not(miri)))]
impl MetalContext {
    fn receipt_from_raw(timing: crate::ffi::RawTiming) -> MetalDispatchReceipt {
        MetalDispatchReceipt {
            gpu_start_s: timing.gpu_start_s,
            gpu_end_s: timing.gpu_end_s,
            wall_elapsed_us: timing.wall_elapsed_us,
        }
    }

    /// Submit an empty command buffer and wait for completion (measures raw dispatch floor).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::ExecutionFailed`] if command buffer submission or completion fails.
    pub fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
        let _ = self.dispatch_empty_noop_timed()?;
        Ok(())
    }

    /// Submit an empty command buffer, wait for completion, and return its timing receipt.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::ExecutionFailed`] if command buffer submission or completion fails.
    pub fn dispatch_empty_noop_timed(&self) -> Result<MetalDispatchReceipt, MetalError> {
        let timing = self.raw_device().dispatch_empty_noop()?;
        Ok(Self::receipt_from_raw(timing))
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

    /// Encode and synchronously execute a sequence of compute passes, returning a hardware
    /// GPU + wall-clock [`MetalDispatchReceipt`].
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
    pub unsafe fn execute_batch_timed(
        &self,
        passes: &[MetalDispatchSpec<'_>],
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let prio = cauldrun_core::accelerator::device_scheduler().priority();
        // SAFETY: The caller upholds the dispatch contract for every pass.
        unsafe {
            self.execute_batch_with_arbiter_timed(
                passes,
                prio,
                cauldrun_core::accelerator::device_scheduler(),
            )
        }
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
        // SAFETY: The caller upholds the dispatch contract for every pass.
        let _ = unsafe { self.execute_batch_with_arbiter_timed(passes, priority, arbiter)? };
        Ok(())
    }

    /// Execute `passes` under explicit [`cauldrun_core::accelerator::JobPriority`] and
    /// [`cauldrun_core::accelerator::DeviceScheduler`], returning aggregated hardware GPU and
    /// wall-clock timing telemetry.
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
    pub unsafe fn execute_batch_with_arbiter_timed(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        priority: cauldrun_core::accelerator::JobPriority,
        arbiter: &dyn cauldrun_core::accelerator::DeviceScheduler,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        if passes.is_empty() {
            let timing = self.raw_device().dispatch_empty_noop()?;
            return Ok(Self::receipt_from_raw(timing));
        }

        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        if arbiter.slice_budget(priority).is_none() {
            // SAFETY: Caller verified shader ABI, non-zero dimensions, and exclusive output buffers.
            let timing = unsafe { self.raw_device().encode_and_wait_passes(passes)? };
            let receipt = Self::receipt_from_raw(timing);
            cauldrun_core::trace::record_gpu_slice(
                receipt.gpu_start_s,
                receipt.gpu_end_s,
                receipt.effective_elapsed_us(),
                false,
            );
            arbiter.record_unchunked();
            return Ok(receipt);
        }

        // Active `InteractiveLease` + `JobPriority::Batch`: partition passes adaptively into
        // `<= 2.0 ms` GPU command buffers using hardware GPU timestamps for slice telemetry.
        let mut idx = 0usize;
        let mut est_pass_us = 0u64;
        let mut agg_gpu_start = 0.0_f64;
        let mut agg_gpu_end = 0.0_f64;
        let mut agg_wall_us = 0u64;

        while idx < passes.len() {
            let remaining = passes.len() - idx;
            let Some(budget) = arbiter.slice_budget(priority) else {
                // Lease expired or released mid-batch -> immediately coalesce remaining passes.
                // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
                let timing = unsafe { self.raw_device().encode_and_wait_passes(&passes[idx..])? };
                let receipt = Self::receipt_from_raw(timing);
                if agg_gpu_start == 0.0 && receipt.gpu_start_s > 0.0 {
                    agg_gpu_start = receipt.gpu_start_s;
                }
                if receipt.gpu_end_s > agg_gpu_end {
                    agg_gpu_end = receipt.gpu_end_s;
                }
                agg_wall_us = agg_wall_us.saturating_add(receipt.wall_elapsed_us);
                arbiter.record_unchunked();
                break;
            };

            let target_us = ((budget.as_micros() as u64) * 3 / 4).max(250);
            let chunk_len = target_us
                .checked_div(est_pass_us)
                .map_or(1, |count| (count as usize).clamp(1, remaining));

            // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
            let timing = unsafe {
                self.raw_device()
                    .encode_and_wait_passes(&passes[idx..idx + chunk_len])?
            };
            let receipt = Self::receipt_from_raw(timing);

            if agg_gpu_start == 0.0 && receipt.gpu_start_s > 0.0 {
                agg_gpu_start = receipt.gpu_start_s;
            }
            if receipt.gpu_end_s > agg_gpu_end {
                agg_gpu_end = receipt.gpu_end_s;
            }
            agg_wall_us = agg_wall_us.saturating_add(receipt.wall_elapsed_us);

            // Wire hardware GPU slice duration directly into arbiter telemetry (falling back to
            // wall clock only when hardware timestamps are zero/unavailable).
            let elapsed_us = receipt.effective_elapsed_us();
            cauldrun_core::trace::record_gpu_slice(
                receipt.gpu_start_s,
                receipt.gpu_end_s,
                elapsed_us,
                true,
            );
            arbiter.record_slice(elapsed_us);

            let per_pass = (elapsed_us / chunk_len as u64).max(1);
            est_pass_us = if est_pass_us == 0 {
                per_pass
            } else {
                (est_pass_us + per_pass) / 2
            };

            idx += chunk_len;
            if idx < passes.len() {
                arbiter.pace(priority, std::time::Duration::from_micros(elapsed_us));
            }
        }

        Ok(MetalDispatchReceipt {
            gpu_start_s: agg_gpu_start,
            gpu_end_s: agg_gpu_end,
            wall_elapsed_us: agg_wall_us,
        })
    }

    /// Encode and commit a sequence of compute passes asynchronously, returning a [`MetalFlight`]
    /// handle that keeps all bound pipelines and buffers borrowed until completion.
    ///
    /// Enables CPU↔GPU overlap (such as double-buffered CPU `FP64` verification on batch `k` while
    /// the GPU computes batch `k + 1` over Unified Memory).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if command buffer creation or encoding fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and no conflicting concurrent writes across
    /// overlapping flights until the returned [`MetalFlight`] completes.
    pub unsafe fn dispatch_batch_async<'a>(
        &'a self,
        passes: &[MetalDispatchSpec<'a>],
    ) -> Result<MetalFlight<'a>, MetalError> {
        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        // SAFETY: Caller verified shader ABI, dimensions, and exclusive output access until wait.
        let inner = unsafe { self.raw_device().encode_and_commit_async(passes)? };
        Ok(MetalFlight {
            inner,
            _borrow: PhantomData,
        })
    }

    /// Encode and synchronously execute `passes` using a concurrent compute command encoder
    /// (`MTLDispatchTypeConcurrent`), overlapping independent passes on the Apple GPU while
    /// honoring `pass.memory_barrier` between dependent stages.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Caller must uphold shader ABI, buffer bounds, alignment, non-zero dimensions, and
    /// race-free concurrent accesses (placing `memory_barrier: true` between dependent writes
    /// and reads) until return.
    pub unsafe fn execute_batch_concurrent(
        &self,
        passes: &[MetalDispatchSpec<'_>],
    ) -> Result<MetalDispatchReceipt, MetalError> {
        if passes.is_empty() {
            let timing = self.raw_device().dispatch_empty_noop()?;
            return Ok(Self::receipt_from_raw(timing));
        }

        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        // SAFETY: Caller verified shader ABI and race-free concurrent execution contract.
        let timing = unsafe {
            self.raw_device()
                .encode_and_wait_passes_with_type(passes, true)?
        };
        let receipt = Self::receipt_from_raw(timing);
        cauldrun_core::trace::record_gpu_slice(
            receipt.gpu_start_s,
            receipt.gpu_end_s,
            receipt.effective_elapsed_us(),
            false,
        );
        Ok(receipt)
    }

    /// Encode and commit `passes` asynchronously using a concurrent compute command encoder
    /// (`MTLDispatchTypeConcurrent`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if command buffer submission fails.
    ///
    /// # Safety
    /// Caller must uphold shader ABI, buffer bounds, race-free concurrent accesses, and keep
    /// all referenced resources alive until the returned [`MetalFlight`] completes.
    pub unsafe fn dispatch_batch_concurrent_async<'a>(
        &'a self,
        passes: &[MetalDispatchSpec<'a>],
    ) -> Result<MetalFlight<'a>, MetalError> {
        // SAFETY: Caller upholds concurrent dispatch safety until `MetalFlight::wait`.
        unsafe {
            self.dispatch_batch_async_with_events(passes, None, None, MetalDispatchType::Concurrent)
        }
    }

    /// Encode optional `MTLEvent` wait (`wait_event`), `passes` (with serial or concurrent
    /// `dispatch_type`), and optional `MTLEvent` signal (`signal_event`) into one asynchronous
    /// command buffer, returning a [`MetalFlight`] borrowing all referenced resources.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails,
    /// [`MetalError::Unavailable`] if `MTLEvent` encoding is unsupported, or
    /// [`MetalError::ExecutionFailed`] if command buffer creation fails.
    ///
    /// # Safety
    /// Caller must uphold shader ABI, buffer bounds, race-free execution across ordered events
    /// (ensuring any awaited `wait_event` value will be signaled to avoid GPU deadlock), and keep
    /// all bound resources alive until completion.
    pub unsafe fn dispatch_batch_async_with_events<'a>(
        &'a self,
        passes: &[MetalDispatchSpec<'a>],
        wait_event: Option<(&'a MetalEvent, u64)>,
        signal_event: Option<(&'a MetalEvent, u64)>,
        dispatch_type: MetalDispatchType,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        let wait_raw = wait_event.map(|(ev, val)| (ev.raw_event(), val));
        let signal_raw = signal_event.map(|(ev, val)| (ev.raw_event(), val));
        let concurrent = matches!(dispatch_type, MetalDispatchType::Concurrent);

        // SAFETY: Caller verified dispatch contracts and event ordering until completion.
        let inner = unsafe {
            self.raw_device()
                .encode_and_commit_async_with_events(passes, wait_raw, signal_raw, concurrent)?
        };
        Ok(MetalFlight {
            inner,
            _borrow: PhantomData,
        })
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
                memory_barrier: false,
            }])
        }
    }

    /// Convenience asynchronous 1D single-pass dispatch returning a [`MetalFlight`].
    ///
    /// Unlike [`Self::dispatch_batch_async`], the outer `buffers` slice and `bytes` slice may be
    /// temporary because inline bytes are copied during encoding, while every bound
    /// [`crate::SharedMetalBuffer`] inside `buffers` remains borrowed for `'a` until the returned
    /// [`MetalFlight`] completes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to written buffers until
    /// the returned [`MetalFlight`] completes.
    pub unsafe fn dispatch_1d_async<'a>(
        &'a self,
        pipeline: &'a MetalPipeline,
        buffers: &[MetalBufferBinding<'a>],
        bytes: &[MetalBytesBinding<'_>],
        grid_threads: usize,
        threadgroup_threads: usize,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let tg = if threadgroup_threads == 0 {
            pipeline.recommended_1d_threadgroup(grid_threads)
        } else {
            threadgroup_threads.min(pipeline.max_threads_per_threadgroup())
        };

        let pass = MetalDispatchSpec {
            pipeline,
            buffers,
            bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(grid_threads),
            threadgroup: MtlSize::new_1d(tg.max(1)),
            memory_barrier: false,
        };
        validate_dispatch_pass(&pass, self.max_threadgroup_memory_bytes())?;

        // SAFETY: Encoding copies all buffer handles, inline bytes, and pipeline pointers into the
        // committed command buffer before return; `'a` ties `MetalFlight` to `self`, `pipeline`,
        // and every `SharedMetalBuffer` referenced by `buffers`.
        let inner = unsafe { self.raw_device().encode_and_commit_async(&[pass])? };
        Ok(MetalFlight {
            inner,
            _borrow: PhantomData,
        })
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

    /// Timed empty dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    pub fn dispatch_empty_noop_timed(&self) -> Result<MetalDispatchReceipt, MetalError> {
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

    /// Timed batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_timed(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
    ) -> Result<MetalDispatchReceipt, MetalError> {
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

    /// Timed arbiter-scheduled batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_arbiter_timed(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _priority: cauldrun_core::accelerator::JobPriority,
        _arbiter: &dyn cauldrun_core::accelerator::DeviceScheduler,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Asynchronous batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to written buffers until
    /// completion.
    pub unsafe fn dispatch_batch_async<'a>(
        &'a self,
        _passes: &[MetalDispatchSpec<'a>],
    ) -> Result<MetalFlight<'a>, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Concurrent batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn execute_batch_concurrent(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
    ) -> Result<MetalDispatchReceipt, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Asynchronous concurrent batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn dispatch_batch_concurrent_async<'a>(
        &'a self,
        _passes: &[MetalDispatchSpec<'a>],
    ) -> Result<MetalFlight<'a>, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Event-synchronized asynchronous batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn dispatch_batch_async_with_events<'a>(
        &'a self,
        _passes: &[MetalDispatchSpec<'a>],
        _wait_event: Option<(&'a MetalEvent, u64)>,
        _signal_event: Option<(&'a MetalEvent, u64)>,
        _dispatch_type: MetalDispatchType,
    ) -> Result<MetalFlight<'a>, MetalError> {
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

    /// Asynchronous 1D dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to written buffers until
    /// completion.
    pub unsafe fn dispatch_1d_async<'a>(
        &'a self,
        _pipeline: &'a MetalPipeline,
        _buffers: &[MetalBufferBinding<'a>],
        _bytes: &[MetalBytesBinding<'_>],
        _grid_threads: usize,
        _threadgroup_threads: usize,
    ) -> Result<MetalFlight<'a>, MetalError> {
        Err(MetalError::Unavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_prefers_hardware_timestamps_and_falls_back_cleanly() {
        let with_gpu = MetalDispatchReceipt {
            gpu_start_s: 100.001_000,
            gpu_end_s: 100.001_250,
            wall_elapsed_us: 900,
        };
        assert_eq!(with_gpu.gpu_elapsed_us(), Some(250));
        assert_eq!(with_gpu.effective_elapsed_us(), 250);

        let no_gpu = MetalDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s: 0.0,
            wall_elapsed_us: 42,
        };
        assert_eq!(no_gpu.gpu_elapsed_s(), None);
        assert_eq!(no_gpu.gpu_elapsed_us(), None);
        assert_eq!(no_gpu.effective_elapsed_us(), 42);
    }

    #[test]
    fn metal_dispatch_emits_gpu_slice_trace_when_trace_feature_enabled() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        let msl = r#"
#include <metal_stdlib>
kernel void trace_noop(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) { out[0] = 42.0f; }
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("cr09_trace_noop", msl, "trace_noop")
            .expect("compile trace_noop");
        let buf = ctx.alloc_shared::<f32>(16).expect("alloc buf");

        cauldrun_core::trace::reset_trace();
        let flight = unsafe {
            ctx.dispatch_1d_async(&pipe, &[MetalBufferBinding::new(0, &buf)], &[], 16, 16)
        }
        .expect("async trace dispatch");
        let _receipt = flight.wait().expect("wait async trace dispatch");

        let events = cauldrun_core::trace::snapshot_trace_events();
        if cauldrun_core::trace::trace_enabled() {
            assert!(
                events
                    .iter()
                    .any(|e| e.kind == cauldrun_core::trace::TraceEventKind::GpuSlice),
                "expected GpuSlice trace event when trace feature is enabled"
            );
        } else {
            assert!(events.is_empty());
        }
    }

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
                memory_barrier: false,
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
                memory_barrier: false,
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
                memory_barrier: false,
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
                memory_barrier: false,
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
                memory_barrier: false,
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
                memory_barrier: false,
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
                    memory_barrier: false,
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
                memory_barrier: false,
            }])
        }
        .unwrap_err();
        assert!(matches!(err, MetalError::InvalidArgument { .. }));
    }
}
