//! Metal compute command-batch dispatch, [`MtlSize`], [`MetalQueueKind`], [`MetalDispatchSpec`],
//! GPU-driven indirect dispatch ([`MetalDispatchIndirectArgs`], [`MetalIndirectDispatchSpec`]),
//! [`MetalDispatchReceipt`], [`MetalEvent`], [`MetalSharedEvent`], asynchronous [`MetalFlight`],
//! replayable [`MetalComputeGraph`], and [`cauldrun_core::accelerator::DeviceScheduler`]
//! interactive-lease GPU time-slicing.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalError, MetalPipeline, MetalPod,
    SharedMetalBuffer,
};
use cauldrun_core::accelerator::JobPriority;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Dedicated Metal hardware command queue lane separating low-latency interactive work from
/// heavy background compute batches.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalQueueKind {
    /// Dedicated low-latency command queue serving `JobPriority::Interactive` dispatches.
    Interactive,
    /// Dedicated throughput command queue serving `JobPriority::Batch` background compute.
    #[default]
    Batch,
}

impl MetalQueueKind {
    /// Map scheduler [`JobPriority`] to its dedicated Metal hardware command queue.
    #[inline]
    pub const fn from_priority(priority: JobPriority) -> Self {
        match priority {
            JobPriority::Interactive => Self::Interactive,
            JobPriority::Batch => Self::Batch,
        }
    }

    /// Map this Metal hardware command queue back to its corresponding scheduler [`JobPriority`].
    #[inline]
    pub const fn to_priority(self) -> JobPriority {
        match self {
            Self::Interactive => JobPriority::Interactive,
            Self::Batch => JobPriority::Batch,
        }
    }

    /// Stable lowercase queue label for diagnostics and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Batch => "batch",
        }
    }
}

/// GPU-writable indirect threadgroup dispatch arguments matching Metal's
/// `MTLDispatchThreadgroupsIndirectArguments` (`uint32_t threadgroupsPerGrid[3]`).
///
/// A GPU kernel may write [`Self::ZERO`] (`[0, 0, 0]`) to skip converged compute passes entirely
/// on the GPU with zero CPU readback.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MetalDispatchIndirectArgs {
    /// Threadgroup grid dimensions `[x, y, z]` (`threadgroupsPerGrid[3]`).
    pub threadgroups_per_grid: [u32; 3],
}

impl MetalDispatchIndirectArgs {
    /// Zero threadgroup grid `[0, 0, 0]`, causing Metal to skip the indirect dispatch on the GPU.
    pub const ZERO: Self = Self {
        threadgroups_per_grid: [0, 0, 0],
    };

    /// Construct 3D indirect threadgroup grid counts `(x, y, z)`.
    #[inline]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self {
            threadgroups_per_grid: [x, y, z],
        }
    }

    /// Construct 1D indirect threadgroup grid counts `(x, 1, 1)`.
    #[inline]
    pub const fn new_1d(x: u32) -> Self {
        Self {
            threadgroups_per_grid: [x, 1, 1],
        }
    }

    /// Construct 2D indirect threadgroup grid counts `(x, y, 1)`.
    #[inline]
    pub const fn new_2d(x: u32, y: u32) -> Self {
        Self {
            threadgroups_per_grid: [x, y, 1],
        }
    }
}

// SAFETY: `MetalDispatchIndirectArgs` is `#[repr(C)]` containing solely `[u32; 3]` with no
// padding, no invalid bit patterns, no pointers, and no interior mutability.
unsafe impl MetalPod for MetalDispatchIndirectArgs {}

/// One GPU-driven indirect compute pass (`dispatchThreadgroupsWithIndirectBuffer:`).
#[derive(Clone, Copy)]
pub struct MetalIndirectDispatchSpec<'a> {
    /// Compiled kernel executed by this pass.
    pub pipeline: &'a MetalPipeline,
    /// Shared or private buffer arguments bound to this pass.
    pub buffers: &'a [MetalBufferBinding<'a>],
    /// Inline constant arguments copied into the command encoder.
    pub bytes: &'a [MetalBytesBinding<'a>],
    /// Optional threadgroup shared memory allocations `(index, length_bytes)`.
    pub threadgroup_mem: &'a [(usize, usize)],
    /// Buffer containing a [`MetalDispatchIndirectArgs`] struct at `indirect_buffer_offset`.
    pub indirect_buffer: &'a SharedMetalBuffer,
    /// Byte offset into `indirect_buffer` (must be `4`-byte aligned and leave `>= 12` bytes).
    pub indirect_buffer_offset: usize,
    /// Number of threads along each axis of a single threadgroup.
    pub threadgroup: MtlSize,
    /// If `true`, emit `memoryBarrierWithScope:MTLBarrierScopeBuffers` before dispatching this
    /// pass inside the current compute command encoder.
    pub memory_barrier: bool,
}

impl<'a> MetalIndirectDispatchSpec<'a> {
    /// Return a copy of this indirect dispatch spec with an intra-encoder buffer memory barrier.
    #[inline]
    pub const fn with_memory_barrier(mut self) -> Self {
        self.memory_barrier = true;
        self
    }
}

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

/// Cross-queue GPU↔GPU and zero-spin CPU↔GPU synchronization event (`id<MTLSharedEvent>`).
///
/// Created via [`MetalContext::create_shared_event`]. Supports signaling and waiting across
/// dedicated [`MetalQueueKind::Interactive`] and [`MetalQueueKind::Batch`] queues as well as
/// kernel-blocking CPU waits via `MTLSharedEventListener` + `dispatch_semaphore`.
pub struct MetalSharedEvent {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    inner: crate::ffi::RawSharedEvent,
    next_value: AtomicU64,
}

impl std::fmt::Debug for MetalSharedEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalSharedEvent")
            .field("signaled_value", &self.signaled_value())
            .field("last_allocated_value", &self.last_allocated_value())
            .finish()
    }
}

impl MetalSharedEvent {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    #[inline]
    pub(crate) fn from_raw(inner: crate::ffi::RawSharedEvent) -> Self {
        Self {
            inner,
            next_value: AtomicU64::new(0),
        }
    }

    #[cfg(all(target_vendor = "apple", not(miri)))]
    #[inline]
    pub(crate) fn raw_shared_event(&self) -> &crate::ffi::RawSharedEvent {
        &self.inner
    }

    /// Return the current monotonically signaled value observed on the CPU
    /// (`-[MTLSharedEvent signaledValue]`).
    #[inline]
    pub fn signaled_value(&self) -> u64 {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.inner.signaled_value()
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            0
        }
    }

    /// Advance this event's signaled value from the CPU (`-[MTLSharedEvent setSignaledValue:]`),
    /// immediately unblocking any waiting GPU command buffers or CPU waiters for `<= value`.
    #[inline]
    pub fn signal_from_cpu(&self, value: u64) {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.inner.signal_from_cpu(value);
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = value;
        }
    }

    /// Atomically allocate the next monotonic non-zero signal value (`1, 2, 3, ...`).
    #[inline]
    pub fn next_signal_value(&self) -> u64 {
        self.next_value
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
    }

    /// Return the most recent monotonic value handed out by [`Self::next_signal_value`]
    /// (`0` if none has been allocated yet).
    #[inline]
    pub fn last_allocated_value(&self) -> u64 {
        self.next_value.load(Ordering::Relaxed)
    }

    /// Block the calling CPU thread without spinning until [`Self::signaled_value`] reaches at
    /// least `value` or `timeout` elapses.
    ///
    /// Returns `Ok(true)` if the event reached `value` before the deadline, or `Ok(false)` on
    /// timeout. Uses `MTLSharedEventListener` (`notifyListener:atValue:block:`) backed by a
    /// kernel `dispatch_semaphore_t` so waiting CPU cores consume zero spin cycles.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or if shared event wait is
    /// unsupported, or [`MetalError::ExecutionFailed`] if semaphore allocation fails.
    pub fn wait_until_signaled(&self, value: u64, timeout: Duration) -> Result<bool, MetalError> {
        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            self.inner.wait_until_signaled(value, timeout)
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = (value, timeout);
            Err(MetalError::Unavailable)
        }
    }

    /// Encode `encodeSignalEvent:value:` onto a command buffer on `queue_kind` and commit
    /// asynchronously, returning a [`MetalFlight`] tracking completion.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or if event encoding is
    /// unsupported, or [`MetalError::ExecutionFailed`] if command buffer allocation fails.
    pub fn encode_signal<'a>(
        &'a self,
        ctx: &'a MetalContext,
        queue_kind: MetalQueueKind,
        value: u64,
    ) -> Result<MetalFlight<'a>, MetalError> {
        // SAFETY: Empty pass slice with valid shared event signal only.
        unsafe {
            ctx.dispatch_batch_async_with_shared_events(
                &[],
                queue_kind,
                None,
                Some((self, value)),
                MetalDispatchType::Serial,
            )
        }
    }

    /// Encode `encodeWaitForEvent:value:` onto a command buffer on `queue_kind` and commit
    /// asynchronously, returning a [`MetalFlight`] tracking completion.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or if event encoding is
    /// unsupported, or [`MetalError::ExecutionFailed`] if command buffer allocation fails.
    ///
    /// # Safety
    /// Caller must guarantee that `value` will be signaled (from the CPU or another Metal queue)
    /// so the GPU command buffer wait does not stall or time out.
    pub unsafe fn encode_wait<'a>(
        &'a self,
        ctx: &'a MetalContext,
        queue_kind: MetalQueueKind,
        value: u64,
    ) -> Result<MetalFlight<'a>, MetalError> {
        // SAFETY: Empty pass slice; caller guarantees `value` will be signaled.
        unsafe {
            ctx.dispatch_batch_async_with_shared_events(
                &[],
                queue_kind,
                Some((self, value)),
                None,
                MetalDispatchType::Serial,
            )
        }
    }
}

/// Maximum inline constant payload accepted by `-[MTLComputeCommandEncoder setBytes:length:atIndex:]`.
const MAX_SET_BYTES_LEN: usize = 4096;
/// Required byte alignment for `-[MTLComputeCommandEncoder setThreadgroupMemoryLength:atIndex:]`.
const THREADGROUP_MEM_ALIGN: usize = 16;
/// Maximum argument table slot count (`0..31`) in Metal compute encoders.
const MAX_BUFFER_ARG_INDEX: usize = 31;
/// Required byte alignment for `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:`.
#[cfg_attr(not(all(target_vendor = "apple", not(miri))), allow(dead_code))]
const INDIRECT_ARGS_ALIGN: usize = 4;

#[cfg_attr(not(all(target_vendor = "apple", not(miri))), allow(dead_code))]
fn validate_common_bindings(
    pipeline: &MetalPipeline,
    buffers: &[MetalBufferBinding<'_>],
    bytes: &[MetalBytesBinding<'_>],
    threadgroup_mem: &[(usize, usize)],
    threadgroup: MtlSize,
    max_threadgroup_mem_bytes: usize,
) -> Result<(), MetalError> {
    if threadgroup.width == 0 || threadgroup.height == 0 || threadgroup.depth == 0 {
        return Err(MetalError::InvalidArgument {
            message: "zero Metal threadgroup dimension".into(),
        });
    }

    let tg_threads = threadgroup
        .width
        .checked_mul(threadgroup.height)
        .and_then(|xy| xy.checked_mul(threadgroup.depth))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "Metal threadgroup size overflow".into(),
        })?;
    let max_tg = pipeline.max_threads_per_threadgroup();
    if tg_threads > max_tg {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "Metal threadgroup size {tg_threads} exceeds pipeline maximum {max_tg}"
            ),
        });
    }

    for b in buffers {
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

    for c in bytes {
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
    for &(idx, len) in threadgroup_mem {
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

/// Validate Metal compute dispatch parameters on the Rust side before invoking `objc_msgSend`
/// so invalid arguments return `Err(MetalError::InvalidArgument)` instead of throwing an
/// Objective-C `NSException` across `extern "C"`.
#[cfg_attr(not(all(target_vendor = "apple", not(miri))), allow(dead_code))]
fn validate_dispatch_pass(
    pass: &MetalDispatchSpec<'_>,
    max_threadgroup_mem_bytes: usize,
) -> Result<(), MetalError> {
    if pass.grid.width == 0 || pass.grid.height == 0 || pass.grid.depth == 0 {
        return Err(MetalError::InvalidArgument {
            message: "zero Metal dispatch dimension".into(),
        });
    }

    validate_common_bindings(
        pass.pipeline,
        pass.buffers,
        pass.bytes,
        pass.threadgroup_mem,
        pass.threadgroup,
        max_threadgroup_mem_bytes,
    )
}

/// Validate GPU-driven indirect dispatch parameters before invoking `objc_msgSend`.
#[cfg_attr(not(all(target_vendor = "apple", not(miri))), allow(dead_code))]
fn validate_indirect_dispatch_pass(
    pass: &MetalIndirectDispatchSpec<'_>,
    max_threadgroup_mem_bytes: usize,
) -> Result<(), MetalError> {
    if !pass
        .indirect_buffer_offset
        .is_multiple_of(INDIRECT_ARGS_ALIGN)
    {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "Metal indirect buffer offset {} must be {INDIRECT_ARGS_ALIGN}-byte aligned",
                pass.indirect_buffer_offset
            ),
        });
    }

    let args_bytes = std::mem::size_of::<MetalDispatchIndirectArgs>();
    let end = pass
        .indirect_buffer_offset
        .checked_add(args_bytes)
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "Metal indirect buffer range overflow".into(),
        })?;
    if end > pass.indirect_buffer.logical_bytes() || end > pass.indirect_buffer.byte_len() {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "Metal indirect buffer range {}..{end} out of bounds (logical_bytes={}, byte_len={})",
                pass.indirect_buffer_offset,
                pass.indirect_buffer.logical_bytes(),
                pass.indirect_buffer.byte_len()
            ),
        });
    }

    validate_common_bindings(
        pass.pipeline,
        pass.buffers,
        pass.bytes,
        pass.threadgroup_mem,
        pass.threadgroup,
        max_threadgroup_mem_bytes,
    )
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
    /// Hardware GPU execution duration in nanoseconds from `MTLCounterSampleBuffer` timestamp
    /// sampling (falling back to `GPUStartTime`/`GPUEndTime`), or `None` when unavailable.
    pub gpu_hardware_ns: Option<u64>,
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

    /// Hardware GPU execution duration in nanoseconds, preferring `MTLCounterSampleBuffer`
    /// hardware timestamp counters (`gpu_hardware_ns`) and falling back to
    /// `GPUStartTime`/`GPUEndTime`.
    #[inline]
    pub fn hardware_gpu_elapsed_ns(&self) -> Option<u64> {
        if let Some(ns) = self.gpu_hardware_ns
            && ns > 0
        {
            return Some(ns);
        }

        self.gpu_elapsed_s().and_then(|s| {
            if s > 0.0 {
                let ns = (s * 1e9).round();
                Some(ns.clamp(1.0, u64::MAX as f64) as u64)
            } else {
                None
            }
        })
    }

    /// Hardware GPU execution duration in microseconds, if valid timestamps were reported.
    #[inline]
    pub fn gpu_elapsed_us(&self) -> Option<u64> {
        if let Some(s) = self.gpu_elapsed_s() {
            let us = (s * 1e6).round();
            return Some(us.clamp(0.0, u64::MAX as f64) as u64);
        }

        self.gpu_hardware_ns
            .map(|ns| ns.saturating_add(500) / 1_000)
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

#[cfg(all(target_vendor = "apple", not(miri)))]
#[inline]
fn receipt_from_raw(timing: crate::ffi::RawTiming) -> MetalDispatchReceipt {
    let gpu_hardware_ns = timing.gpu_counter_ns.filter(|&ns| ns > 0).or_else(|| {
        if timing.gpu_start_s > 0.0 && timing.gpu_end_s > timing.gpu_start_s {
            let delta = timing.gpu_end_s - timing.gpu_start_s;
            if delta.is_finite() && delta > 0.0 {
                let ns = (delta * 1e9).round();
                Some(ns.clamp(1.0, u64::MAX as f64) as u64)
            } else {
                None
            }
        } else {
            None
        }
    });

    MetalDispatchReceipt {
        gpu_start_s: timing.gpu_start_s,
        gpu_end_s: timing.gpu_end_s,
        gpu_hardware_ns,
        wall_elapsed_us: timing.wall_elapsed_us,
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
    #[cfg_attr(not(all(target_vendor = "apple", not(miri))), allow(dead_code))]
    ctx: &'a MetalContext,
    passes: Vec<MetalDispatchSpec<'a>>,
    #[cfg(all(target_vendor = "apple", not(miri)))]
    pass_buffers: Vec<Vec<MetalBufferBinding<'a>>>,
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
    /// exclusive output access across every subsequent [`Self::launch_timed`] or
    /// [`Self::execute_repeat`] invocation until this graph is dropped.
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

            let pass_buffers = passes.iter().map(|p| p.buffers.to_vec()).collect();
            // SAFETY: Caller guarantees buffer/pipeline lifetimes for `'a` and valid shader ABI.
            let indirect = unsafe { ctx.raw_device().try_build_indirect_graph(passes) };

            Ok(Self {
                ctx,
                passes: passes.to_vec(),
                pass_buffers,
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

    #[cfg(all(target_vendor = "apple", not(miri)))]
    fn materialized_passes(&self) -> Vec<MetalDispatchSpec<'_>> {
        self.passes
            .iter()
            .zip(self.pass_buffers.iter())
            .map(|(pass, bufs)| MetalDispatchSpec {
                pipeline: pass.pipeline,
                buffers: bufs.as_slice(),
                bytes: pass.bytes,
                threadgroup_mem: pass.threadgroup_mem,
                dispatch_by_threadgroups: pass.dispatch_by_threadgroups,
                grid: pass.grid,
                threadgroup: pass.threadgroup,
                memory_barrier: pass.memory_barrier,
            })
            .collect()
    }

    /// Mutate buffer binding `(pass_index, binding_index)` inside this graph's pre-encoded
    /// `MTLIndirectCommandBuffer` in place without recreating the ICB, also keeping fallback
    /// metadata synchronized.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets, [`MetalError::InvalidArgument`]
    /// if this graph is using the fallback direct-encoding path (no ICB), `pass_index`,
    /// `binding_index`, or `offset` is out of bounds, or [`MetalError::ExecutionFailed`] if the
    /// Metal indirect command slot cannot be fetched.
    pub fn update_pass_buffer(
        &mut self,
        pass_index: usize,
        binding_index: usize,
        buffer: &'a SharedMetalBuffer,
        offset: usize,
    ) -> Result<(), MetalError> {
        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = (pass_index, binding_index, buffer, offset);
            Err(MetalError::Unavailable)
        }

        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            let Some(ref mut icb) = self.indirect else {
                return Err(MetalError::InvalidArgument {
                    message: "MetalComputeGraph::update_pass_buffer requires an MTLIndirectCommandBuffer (graph is on fallback path)".into(),
                });
            };

            if pass_index >= self.passes.len() {
                return Err(MetalError::InvalidArgument {
                    message: format!(
                        "MetalComputeGraph pass_index {pass_index} out of bounds (passes={})",
                        self.passes.len()
                    ),
                });
            }

            if binding_index >= MAX_BUFFER_ARG_INDEX {
                return Err(MetalError::InvalidArgument {
                    message: format!(
                        "Metal buffer index {binding_index} exceeds argument table limit {MAX_BUFFER_ARG_INDEX}"
                    ),
                });
            }

            if offset >= buffer.byte_len() || (offset > 0 && offset >= buffer.logical_bytes()) {
                return Err(MetalError::InvalidArgument {
                    message: format!(
                        "Metal buffer offset {offset} out of bounds (logical_bytes={}, byte_len={})",
                        buffer.logical_bytes(),
                        buffer.byte_len()
                    ),
                });
            }

            self.ctx.raw_device().update_indirect_graph_buffer(
                icb,
                pass_index,
                binding_index,
                buffer.raw_buffer(),
                offset,
            )?;

            // Mirror the updated binding into `pass_buffers` so any fallback path stays consistent.
            let binding = MetalBufferBinding::with_offset(binding_index, buffer, offset);
            let slots = &mut self.pass_buffers[pass_index];
            if let Some(existing) = slots.iter_mut().find(|b| b.index == binding_index) {
                *existing = binding;
            } else {
                slots.push(binding);
            }

            Ok(())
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
            let queue_kind = MetalQueueKind::from_priority(prio);

            if let Some(ref icb) = self.indirect
                && arbiter.slice_budget(prio).is_none()
            {
                // SAFETY: `MetalComputeGraph::new` validated every pass and holds borrows for `'a`.
                let timing = unsafe {
                    self.ctx
                        .raw_device()
                        .execute_indirect_graph_repeat_on_queue(icb, 1, queue_kind)?
                };
                let receipt = receipt_from_raw(timing);
                cauldrun_core::trace::record_gpu_slice(
                    receipt.gpu_start_s,
                    receipt.gpu_end_s,
                    receipt.effective_elapsed_us(),
                    false,
                );
                arbiter.record_unchunked();
                return Ok(receipt);
            }

            let materialized = self.materialized_passes();
            // SAFETY: `MetalComputeGraph::new` validated every pass and `pass_buffers` mirrors
            // all validated mutations for `'a`.
            unsafe {
                self.ctx
                    .execute_batch_with_arbiter_timed(&materialized, prio, arbiter)
            }
        }

        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            Err(MetalError::Unavailable)
        }
    }

    /// Launch a single timed replay of this graph on the dedicated queue corresponding to
    /// `priority`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or [`MetalError::ExecutionFailed`]
    /// if GPU submission or execution fails.
    #[inline]
    pub fn launch_with_priority_timed(
        &self,
        priority: JobPriority,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        self.execute_repeat_with_priority(1, priority)
    }

    /// Encode `iterations` consecutive replays of this graph separated by GPU compute memory
    /// barriers inside a **single** `MTLCommandBuffer` and **single** compute command encoder
    /// (zero mid-loop CPU submits), routing according to the ambient scheduler priority.
    ///
    /// Returns a zeroed [`MetalDispatchReceipt`] without submitting when `iterations == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or [`MetalError::ExecutionFailed`]
    /// if GPU submission or execution fails.
    pub fn execute_repeat(&self, iterations: usize) -> Result<MetalDispatchReceipt, MetalError> {
        let prio = cauldrun_core::accelerator::device_scheduler().priority();
        self.execute_repeat_with_priority(iterations, prio)
    }

    /// Encode `iterations` consecutive replays of this graph separated by GPU compute memory
    /// barriers inside a **single** `MTLCommandBuffer` and **single** compute command encoder on
    /// the dedicated queue corresponding to `priority`.
    ///
    /// Returns a zeroed [`MetalDispatchReceipt`] without submitting when `iterations == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] on non-Apple targets or [`MetalError::ExecutionFailed`]
    /// if GPU submission or execution fails.
    pub fn execute_repeat_with_priority(
        &self,
        iterations: usize,
        priority: JobPriority,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        #[cfg(not(all(target_vendor = "apple", not(miri))))]
        {
            let _ = (iterations, priority);
            Err(MetalError::Unavailable)
        }

        #[cfg(all(target_vendor = "apple", not(miri)))]
        {
            if iterations == 0 {
                return Ok(MetalDispatchReceipt::default());
            }

            let arbiter = cauldrun_core::accelerator::device_scheduler();
            let queue_kind = MetalQueueKind::from_priority(priority);

            let timing = if let Some(ref icb) = self.indirect {
                // SAFETY: `MetalComputeGraph::new` validated every pass and holds borrows for `'a`.
                unsafe {
                    self.ctx
                        .raw_device()
                        .execute_indirect_graph_repeat_on_queue(icb, iterations, queue_kind)?
                }
            } else {
                let materialized = self.materialized_passes();
                // SAFETY: `MetalComputeGraph::new` validated every pass and holds borrows for `'a`.
                unsafe {
                    self.ctx
                        .raw_device()
                        .encode_and_wait_passes_repeat_on_queue(
                            &materialized,
                            iterations,
                            queue_kind,
                            false,
                        )?
                }
            };

            let receipt = receipt_from_raw(timing);
            cauldrun_core::trace::record_gpu_slice(
                receipt.gpu_start_s,
                receipt.gpu_end_s,
                receipt.effective_elapsed_us(),
                false,
            );
            arbiter.record_unchunked();

            Ok(receipt)
        }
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
            let queue_kind = MetalQueueKind::from_priority(
                cauldrun_core::accelerator::device_scheduler().priority(),
            );

            if let Some(ref icb) = self.indirect {
                // SAFETY: `MetalComputeGraph::new` validated every pass and `&self` borrows `'a`
                // for the duration of the returned `MetalFlight<'_>`.
                let inner = unsafe {
                    self.ctx
                        .raw_device()
                        .execute_indirect_graph_async_on_queue(icb, queue_kind)?
                };
                return Ok(MetalFlight {
                    inner,
                    _borrow: PhantomData,
                });
            }

            let materialized = self.materialized_passes();
            // SAFETY: Same validated passes borrowed by `&self`.
            let inner = unsafe {
                self.ctx
                    .raw_device()
                    .encode_and_commit_async_with_raw_events(
                        &materialized,
                        queue_kind,
                        None,
                        None,
                        false,
                    )?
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
            let receipt = receipt_from_raw(timing);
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
    /// Submit an empty command buffer and wait for completion (measures raw dispatch floor).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::ExecutionFailed`] if command buffer submission or completion fails.
    pub fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
        let _ = self.dispatch_empty_noop_timed()?;
        Ok(())
    }

    /// Submit an empty command buffer on the interactive queue, wait for completion, and return
    /// its timing receipt.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::ExecutionFailed`] if command buffer submission or completion fails.
    pub fn dispatch_empty_noop_timed(&self) -> Result<MetalDispatchReceipt, MetalError> {
        let timing = self
            .raw_device()
            .dispatch_empty_noop_on_queue(MetalQueueKind::Interactive)?;
        Ok(receipt_from_raw(timing))
    }

    /// Execute `passes` synchronously on an explicit dedicated hardware command queue
    /// ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]) without batch time-slicing.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to written buffers until
    /// return.
    pub unsafe fn dispatch_batch_on_queue(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        if passes.is_empty() {
            let timing = self.raw_device().dispatch_empty_noop_on_queue(queue_kind)?;
            return Ok(receipt_from_raw(timing));
        }

        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        // SAFETY: Caller verified shader ABI, non-zero dimensions, and exclusive output buffers.
        let timing = unsafe {
            self.raw_device()
                .encode_and_wait_passes_on_queue(passes, queue_kind, false)?
        };
        let receipt = receipt_from_raw(timing);
        cauldrun_core::trace::record_gpu_slice(
            receipt.gpu_start_s,
            receipt.gpu_end_s,
            receipt.effective_elapsed_us(),
            false,
        );

        Ok(receipt)
    }

    /// Encode and commit `passes` asynchronously on an explicit dedicated hardware command queue
    /// ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]), returning a [`MetalFlight`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if command buffer submission fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and keep all bound resources alive until the
    /// returned [`MetalFlight`] completes.
    pub unsafe fn dispatch_batch_async_on_queue<'a>(
        &'a self,
        passes: &[MetalDispatchSpec<'a>],
        queue_kind: MetalQueueKind,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        // SAFETY: Caller verified shader ABI, dimensions, and exclusive output access until wait.
        let inner = unsafe {
            self.raw_device()
                .encode_and_commit_async_with_raw_events(passes, queue_kind, None, None, false)?
        };

        Ok(MetalFlight {
            inner,
            _borrow: PhantomData,
        })
    }

    /// Encode and synchronously execute a single GPU-driven indirect compute pass
    /// (`dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`).
    ///
    /// GPU kernels can write `[0, 0, 0]` into [`MetalDispatchIndirectArgs`] to skip converged
    /// passes completely on the GPU without any CPU readback.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if indirect buffer offset/bounds or bindings fail
    /// pre-validation, or [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, indirect argument buffer layout, and
    /// threadgroup dimensions, and maintain exclusive access to written buffers until return.
    pub unsafe fn dispatch_indirect(
        &self,
        spec: &MetalIndirectDispatchSpec<'_>,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        // SAFETY: Caller upholds indirect dispatch contract for `spec`.
        unsafe { self.dispatch_indirect_batch(std::slice::from_ref(spec)) }
    }

    /// Encode and synchronously execute a batch of GPU-driven indirect compute passes inside ONE
    /// `MTLCommandBuffer` and ONE `MTLComputeCommandEncoder` (routing by ambient scheduler priority).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if any pass fails pre-validation, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, indirect argument buffer layouts, and
    /// threadgroup dimensions, and maintain exclusive access to written buffers until return.
    pub unsafe fn dispatch_indirect_batch(
        &self,
        passes: &[MetalIndirectDispatchSpec<'_>],
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let queue_kind = MetalQueueKind::from_priority(
            cauldrun_core::accelerator::device_scheduler().priority(),
        );
        // SAFETY: Caller upholds indirect dispatch contract for all `passes`.
        unsafe { self.dispatch_indirect_batch_on_queue(passes, queue_kind) }
    }

    /// Encode and synchronously execute a batch of GPU-driven indirect compute passes on an
    /// explicit dedicated command queue (`Interactive` or `Batch`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if any pass fails pre-validation, or
    /// [`MetalError::ExecutionFailed`] if GPU submission or execution fails.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, indirect argument buffer layouts, and
    /// threadgroup dimensions, and maintain exclusive access to written buffers until return.
    pub unsafe fn dispatch_indirect_batch_on_queue(
        &self,
        passes: &[MetalIndirectDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        if passes.is_empty() {
            let timing = self.raw_device().dispatch_empty_noop_on_queue(queue_kind)?;
            return Ok(receipt_from_raw(timing));
        }

        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_indirect_dispatch_pass(pass, max_tg_mem)?;
        }

        // SAFETY: Caller verified indirect dispatch contracts for every pass.
        let timing = unsafe {
            self.raw_device()
                .encode_and_wait_indirect_passes_on_queue(passes, queue_kind)?
        };
        let receipt = receipt_from_raw(timing);
        cauldrun_core::trace::record_gpu_slice(
            receipt.gpu_start_s,
            receipt.gpu_end_s,
            receipt.effective_elapsed_us(),
            false,
        );

        Ok(receipt)
    }

    /// Encode and synchronously execute a sequence of compute passes, automatically routing
    /// `JobPriority::Interactive` to the interactive queue and `JobPriority::Batch` to the batch
    /// queue while honoring [`cauldrun_core::accelerator::device_scheduler()`]'s interactive-lease
    /// GPU time-slicing policy.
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

    /// Execute `passes` under explicit [`cauldrun_core::accelerator::JobPriority`] using the global
    /// arbiter, routing `Interactive` to `interactive_queue` and `Batch` to `batch_queue`.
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
        priority: JobPriority,
    ) -> Result<(), MetalError> {
        // SAFETY: The caller upholds the dispatch contract for every pass.
        let _ = unsafe { self.execute_batch_with_priority_timed(passes, priority)? };
        Ok(())
    }

    /// Execute `passes` under explicit [`cauldrun_core::accelerator::JobPriority`] using the global
    /// arbiter, returning hardware GPU + wall-clock timing telemetry.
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
    pub unsafe fn execute_batch_with_priority_timed(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        priority: JobPriority,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        // SAFETY: The caller upholds the dispatch contract for every pass.
        unsafe {
            self.execute_batch_with_arbiter_timed(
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
        priority: JobPriority,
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
        priority: JobPriority,
        arbiter: &dyn cauldrun_core::accelerator::DeviceScheduler,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let queue_kind = MetalQueueKind::from_priority(priority);

        if passes.is_empty() {
            let timing = self.raw_device().dispatch_empty_noop_on_queue(queue_kind)?;
            return Ok(receipt_from_raw(timing));
        }

        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        if arbiter.slice_budget(priority).is_none() {
            // SAFETY: Caller verified shader ABI, non-zero dimensions, and exclusive output buffers.
            let timing = unsafe {
                self.raw_device()
                    .encode_and_wait_passes_on_queue(passes, queue_kind, false)?
            };
            let receipt = receipt_from_raw(timing);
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
        let mut agg_hw_ns = 0u64;
        let mut has_hw_ns = false;
        let mut agg_wall_us = 0u64;

        while idx < passes.len() {
            let remaining = passes.len() - idx;
            let Some(budget) = arbiter.slice_budget(priority) else {
                // Lease expired or released mid-batch -> immediately coalesce remaining passes.
                // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
                let timing = unsafe {
                    self.raw_device().encode_and_wait_passes_on_queue(
                        &passes[idx..],
                        queue_kind,
                        false,
                    )?
                };
                let receipt = receipt_from_raw(timing);
                if agg_gpu_start == 0.0 && receipt.gpu_start_s > 0.0 {
                    agg_gpu_start = receipt.gpu_start_s;
                }
                if receipt.gpu_end_s > agg_gpu_end {
                    agg_gpu_end = receipt.gpu_end_s;
                }
                if let Some(ns) = receipt.hardware_gpu_elapsed_ns() {
                    agg_hw_ns = agg_hw_ns.saturating_add(ns);
                    has_hw_ns = true;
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
                self.raw_device().encode_and_wait_passes_on_queue(
                    &passes[idx..idx + chunk_len],
                    queue_kind,
                    false,
                )?
            };
            let receipt = receipt_from_raw(timing);

            if agg_gpu_start == 0.0 && receipt.gpu_start_s > 0.0 {
                agg_gpu_start = receipt.gpu_start_s;
            }
            if receipt.gpu_end_s > agg_gpu_end {
                agg_gpu_end = receipt.gpu_end_s;
            }
            if let Some(ns) = receipt.hardware_gpu_elapsed_ns() {
                agg_hw_ns = agg_hw_ns.saturating_add(ns);
                has_hw_ns = true;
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
            gpu_hardware_ns: has_hw_ns.then_some(agg_hw_ns),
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
        let queue_kind = MetalQueueKind::from_priority(
            cauldrun_core::accelerator::device_scheduler().priority(),
        );
        // SAFETY: Caller verified shader ABI, dimensions, and exclusive output access until wait.
        unsafe { self.dispatch_batch_async_on_queue(passes, queue_kind) }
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
        let queue_kind = MetalQueueKind::from_priority(
            cauldrun_core::accelerator::device_scheduler().priority(),
        );

        if passes.is_empty() {
            let timing = self.raw_device().dispatch_empty_noop_on_queue(queue_kind)?;
            return Ok(receipt_from_raw(timing));
        }

        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        // SAFETY: Caller verified shader ABI and race-free concurrent execution contract.
        let timing = unsafe {
            self.raw_device()
                .encode_and_wait_passes_on_queue(passes, queue_kind, true)?
        };
        let receipt = receipt_from_raw(timing);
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

        let queue_kind = MetalQueueKind::from_priority(
            cauldrun_core::accelerator::device_scheduler().priority(),
        );
        let wait_raw = wait_event.map(|(ev, val)| (ev.raw_event(), val));
        let signal_raw = signal_event.map(|(ev, val)| (ev.raw_event(), val));
        let concurrent = matches!(dispatch_type, MetalDispatchType::Concurrent);

        // SAFETY: Caller verified dispatch contracts and event ordering until completion.
        let inner = unsafe {
            self.raw_device().encode_and_commit_async_with_events(
                passes, queue_kind, wait_raw, signal_raw, concurrent,
            )?
        };
        Ok(MetalFlight {
            inner,
            _borrow: PhantomData,
        })
    }

    /// Encode optional [`MetalSharedEvent`] wait, `passes` (serial or concurrent), and optional
    /// [`MetalSharedEvent`] signal into one asynchronous command buffer on an explicit dedicated
    /// `queue_kind` (`Interactive` or `Batch`), returning a [`MetalFlight`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if pre-dispatch validation fails,
    /// [`MetalError::Unavailable`] if event encoding is unsupported, or
    /// [`MetalError::ExecutionFailed`] if command buffer creation fails.
    ///
    /// # Safety
    /// Caller must uphold shader ABI, buffer bounds, race-free execution across queues and events
    /// (ensuring any awaited `wait_event` value will be signaled), and keep all bound resources
    /// alive until the returned [`MetalFlight`] completes.
    pub unsafe fn dispatch_batch_async_with_shared_events<'a>(
        &'a self,
        passes: &[MetalDispatchSpec<'a>],
        queue_kind: MetalQueueKind,
        wait_event: Option<(&'a MetalSharedEvent, u64)>,
        signal_event: Option<(&'a MetalSharedEvent, u64)>,
        dispatch_type: MetalDispatchType,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let max_tg_mem = self.max_threadgroup_memory_bytes();
        for pass in passes {
            validate_dispatch_pass(pass, max_tg_mem)?;
        }

        let wait_raw = wait_event.map(|(ev, val)| (ev.raw_shared_event(), val));
        let signal_raw = signal_event.map(|(ev, val)| (ev.raw_shared_event(), val));
        let concurrent = matches!(dispatch_type, MetalDispatchType::Concurrent);

        // SAFETY: Caller verified dispatch contracts and cross-queue shared-event ordering.
        let inner = unsafe {
            self.raw_device()
                .encode_and_commit_async_with_shared_events(
                    passes, queue_kind, wait_raw, signal_raw, concurrent,
                )?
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

        let queue_kind = MetalQueueKind::from_priority(
            cauldrun_core::accelerator::device_scheduler().priority(),
        );

        // SAFETY: Encoding copies all buffer handles, inline bytes, and pipeline pointers into the
        // committed command buffer before return; `'a` ties `MetalFlight` to `self`, `pipeline`,
        // and every `SharedMetalBuffer` referenced by `buffers`.
        let inner = unsafe {
            self.raw_device().encode_and_commit_async_with_raw_events(
                &[pass],
                queue_kind,
                None,
                None,
                false,
            )?
        };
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

    /// Queue-routed batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn dispatch_batch_on_queue(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Asynchronous queue-routed batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn dispatch_batch_async_on_queue<'a>(
        &'a self,
        _passes: &[MetalDispatchSpec<'a>],
        _queue_kind: MetalQueueKind,
    ) -> Result<MetalFlight<'a>, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Indirect dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, indirect argument layout, and buffer bounds.
    pub unsafe fn dispatch_indirect(
        &self,
        _spec: &MetalIndirectDispatchSpec<'_>,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Indirect batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, indirect argument layouts, and buffer bounds.
    pub unsafe fn dispatch_indirect_batch(
        &self,
        _passes: &[MetalIndirectDispatchSpec<'_>],
    ) -> Result<MetalDispatchReceipt, MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Queue-routed indirect batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, indirect argument layouts, and buffer bounds.
    pub unsafe fn dispatch_indirect_batch_on_queue(
        &self,
        _passes: &[MetalIndirectDispatchSpec<'_>],
        _queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalError> {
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
        _priority: JobPriority,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// Timed priority batch execution is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn execute_batch_with_priority_timed(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _priority: JobPriority,
    ) -> Result<MetalDispatchReceipt, MetalError> {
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
        _priority: JobPriority,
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
        _priority: JobPriority,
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

    /// Shared-event-synchronized asynchronous batch dispatch is unavailable on this target.
    ///
    /// # Errors
    ///
    /// Always returns [`MetalError::Unavailable`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    pub unsafe fn dispatch_batch_async_with_shared_events<'a>(
        &'a self,
        _passes: &[MetalDispatchSpec<'a>],
        _queue_kind: MetalQueueKind,
        _wait_event: Option<(&'a MetalSharedEvent, u64)>,
        _signal_event: Option<(&'a MetalSharedEvent, u64)>,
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
            gpu_hardware_ns: Some(248_500),
            wall_elapsed_us: 900,
        };

        assert_eq!(with_gpu.gpu_elapsed_us(), Some(250));
        assert_eq!(with_gpu.hardware_gpu_elapsed_ns(), Some(248_500));
        assert_eq!(with_gpu.effective_elapsed_us(), 250);

        let fallback_to_start_end = MetalDispatchReceipt {
            gpu_start_s: 100.001_000,
            gpu_end_s: 100.001_250,
            gpu_hardware_ns: None,
            wall_elapsed_us: 900,
        };

        assert_eq!(
            fallback_to_start_end.hardware_gpu_elapsed_ns(),
            Some(250_000)
        );

        let no_gpu = MetalDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s: 0.0,
            gpu_hardware_ns: None,
            wall_elapsed_us: 42,
        };

        assert_eq!(no_gpu.gpu_elapsed_s(), None);
        assert_eq!(no_gpu.gpu_elapsed_us(), None);
        assert_eq!(no_gpu.hardware_gpu_elapsed_ns(), None);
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
