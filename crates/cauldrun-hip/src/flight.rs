//! Asynchronous HIP execution flight ([`HipFlight`]) wrapping a non-blocking `hipStream_t`
//! and timing `hipEvent_t` pair, plus [`HipTripleBufferedPipeline`] for 3-stream overlapped
//! H2D / compute / D2H execution with pinned-host staging slots and `hipEventElapsedTime` telemetry.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::{
    Dim3, HipBuffer, HipContext, HipError, HipGraph, HipKernelArgs, HipPipeline, PinnedHostBuffer,
};
use std::time::Instant;

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod imp {
    use super::*;
    use crate::device::HipDeviceInfo;
    use crate::ffi::{HipSymbols, RawEvent, RawStream};
    use std::sync::Arc;

    /// Standalone HIP event handle (`hipEvent_t`) for cross-stream synchronization or timing.
    pub struct HipEvent {
        raw: RawEvent,
    }

    impl HipEvent {
        pub(crate) fn create(
            syms: &Arc<HipSymbols>,
            device_id: i32,
            timing_enabled: bool,
        ) -> Result<Self, HipError> {
            Ok(Self {
                raw: RawEvent::create(syms, device_id, timing_enabled)?,
            })
        }

        #[inline]
        pub(crate) fn raw(&self) -> &RawEvent {
            &self.raw
        }

        /// Device ordinal this event belongs to.
        #[inline]
        pub fn device_id(&self) -> i32 {
            self.raw.device_id()
        }

        /// Return `true` if GPU timing timestamps are enabled on this event.
        #[inline]
        pub fn timing_enabled(&self) -> bool {
            self.raw.timing_enabled()
        }

        /// Return `true` if all preceding operations up to this recorded event have completed.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipEventQuery` reports an error.
        pub fn is_complete(&self) -> Result<bool, HipError> {
            self.raw.is_complete()
        }

        /// Block until this recorded event completes (cooperatively yielding if inside a scheduler scope).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipEventSynchronize` fails.
        pub fn synchronize(&self) -> Result<(), HipError> {
            self.raw.synchronize()
        }

        /// Return GPU elapsed time in milliseconds between `self` (start) and `end`.
        ///
        /// Both events must have been created with timing enabled and completed prior to calling.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if timing is disabled, or
        /// [`HipError::ExecutionFailed`] if `hipEventElapsedTime` fails.
        pub fn elapsed_ms_since(&self, start: &Self) -> Result<f32, HipError> {
            start.raw.elapsed_ms(&self.raw)
        }
    }

    /// Dedicated non-blocking HIP stream paired with timing start/end events for overlapped
    /// pinned-host DMA transfers, GPU compute kernels, and concurrent Zen 5 CPU polish.
    pub struct HipFlight {
        syms: Arc<HipSymbols>,
        stream: RawStream,
        start_event: RawEvent,
        end_event: RawEvent,
        max_shared_mem_bytes: usize,
        max_threads_dim: [u32; 3],
        max_grid_size: [u32; 3],
    }

    impl HipFlight {
        pub(crate) fn create(
            syms: &Arc<HipSymbols>,
            info: &HipDeviceInfo,
        ) -> Result<Self, HipError> {
            let stream = RawStream::create(syms, info.device_id)?;
            let start_event = RawEvent::create(syms, info.device_id, true)?;
            let end_event = RawEvent::create(syms, info.device_id, true)?;
            Ok(Self {
                syms: Arc::clone(syms),
                stream,
                start_event,
                end_event,
                max_shared_mem_bytes: info.shared_mem_per_block,
                max_threads_dim: info.max_threads_dim,
                max_grid_size: info.max_grid_size,
            })
        }

        pub(crate) fn create_event(&self, timing_enabled: bool) -> Result<HipEvent, HipError> {
            HipEvent::create(&self.syms, self.stream.device_id(), timing_enabled)
        }

        /// Device ordinal this flight executes on.
        #[inline]
        pub fn device_id(&self) -> i32 {
            self.stream.device_id()
        }

        #[inline]
        pub(crate) fn raw_stream(&self) -> &RawStream {
            &self.stream
        }

        /// Return `true` if this stream is currently in an active HIP Graph capture sequence.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if `hipStreamIsCapturing` is unavailable, or
        /// [`HipError::ExecutionFailed`] if the query fails.
        pub fn is_capturing(&self) -> Result<bool, HipError> {
            self.stream.is_capturing()
        }

        /// Capture a sequence of asynchronous operations enqueued onto this stream into a
        /// replayable [`HipGraph`] using `hipStreamCaptureModeThreadLocal`.
        ///
        /// If `f` returns an error or panics, stream capture is automatically aborted so this
        /// flight is never left stuck in capturing state.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if HIP Graph capture is unsupported, propagates any
        /// error returned by `f`, or returns [`HipError::ExecutionFailed`] if stream capture fails.
        pub fn capture_graph<F>(&self, f: F) -> Result<HipGraph, HipError>
        where
            F: FnOnce(&Self) -> Result<(), HipError>,
        {
            crate::graph::capture_on_flight(self, f)
        }

        /// Record the flight's built-in start timing event on this stream.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipEventRecord` fails.
        pub fn record_start(&self) -> Result<(), HipError> {
            self.start_event.record(self.stream.raw)
        }

        /// Record the flight's built-in end timing event on this stream.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipEventRecord` fails.
        pub fn record_end(&self) -> Result<(), HipError> {
            self.end_event.record(self.stream.raw)
        }

        /// Record an external [`HipEvent`] at the current position in this stream.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `event` belongs to a different device, or
        /// [`HipError::ExecutionFailed`] if `hipEventRecord` fails.
        pub fn record_event(&self, event: &HipEvent) -> Result<(), HipError> {
            if event.device_id() != self.device_id() {
                return Err(HipError::InvalidArgument {
                    message: "cannot record a HipEvent belonging to a different HIP device".into(),
                });
            }
            event.raw().record(self.stream.raw)
        }

        /// Make all future work on this stream wait until `event` completes on the GPU.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `event` belongs to a different device, or
        /// [`HipError::ExecutionFailed`] if `hipStreamWaitEvent` fails.
        pub fn wait_event(&self, event: &HipEvent) -> Result<(), HipError> {
            self.stream.wait_event(event.raw())
        }

        /// Enqueue an asynchronous pinned-host-to-device copy (`hipMemcpyAsync`).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `bytes` exceeds either buffer's logical size,
        /// or [`HipError::ExecutionFailed`] if enqueueing fails.
        ///
        /// # Safety
        /// Both `src` and `dst` must remain alive and unmutated on the host until this flight
        /// synchronizes (or a subsequent recorded event completes).
        pub unsafe fn upload_async(
            &self,
            src: &PinnedHostBuffer,
            dst: &mut HipBuffer,
            bytes: usize,
        ) -> Result<(), HipError> {
            // SAFETY: Zero offsets preserve the exact caller contract.
            unsafe { self.upload_async_offset(src, 0, dst, 0, bytes) }
        }

        /// Enqueue an asynchronous pinned-host-to-device copy (`hipMemcpyAsync`) at explicit byte
        /// offsets `src_offset` and `dst_offset` (used for chunked SDMA streaming).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if either slice range exceeds logical capacity or
        /// belongs to another device, or [`HipError::ExecutionFailed`] if enqueueing fails.
        ///
        /// # Safety
        /// Both `src` and `dst` must remain alive and unmutated on the host until this flight
        /// synchronizes (or a subsequent recorded event completes).
        pub unsafe fn upload_async_offset(
            &self,
            src: &PinnedHostBuffer,
            src_offset: usize,
            dst: &mut HipBuffer,
            dst_offset: usize,
            bytes: usize,
        ) -> Result<(), HipError> {
            let src_end =
                src_offset
                    .checked_add(bytes)
                    .ok_or_else(|| HipError::InvalidArgument {
                        message: "HipFlight::upload_async_offset source range overflow".into(),
                    })?;
            let dst_end =
                dst_offset
                    .checked_add(bytes)
                    .ok_or_else(|| HipError::InvalidArgument {
                        message: "HipFlight::upload_async_offset destination range overflow".into(),
                    })?;
            if src_end > src.logical_bytes() || dst_end > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFlight::upload_async_offset out of bounds (src={src_offset}+{bytes} > {}, dst={dst_offset}+{bytes} > {})",
                        src.logical_bytes(),
                        dst.logical_bytes()
                    ),
                });
            }
            if dst.device_id() != self.stream.device_id() {
                return Err(HipError::InvalidArgument {
                    message: "HipFlight::upload_async buffer belongs to a different HIP device"
                        .into(),
                });
            }
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Both byte ranges were bounds-checked against `logical_bytes <= byte_len`;
            // caller guarantees buffer lifetime until synchronize.
            unsafe {
                let dst_ptr = dst.device_ptr().byte_add(dst_offset);
                let src_ptr = src.as_ptr().add(src_offset);
                self.stream.memcpy_h2d_async(dst_ptr, src_ptr, bytes)
            }
        }

        /// Enqueue an asynchronous device-to-pinned-host copy (`hipMemcpyAsync`).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `bytes` exceeds either buffer's logical size,
        /// or [`HipError::ExecutionFailed`] if enqueueing fails.
        ///
        /// # Safety
        /// Both `src` and `dst` must remain alive and unread/unmutated on the host until this
        /// flight synchronizes (or a subsequent recorded event completes).
        pub unsafe fn download_async(
            &self,
            src: &HipBuffer,
            dst: &mut PinnedHostBuffer,
            bytes: usize,
        ) -> Result<(), HipError> {
            // SAFETY: Zero offsets preserve the exact caller contract.
            unsafe { self.download_async_offset(src, 0, dst, 0, bytes) }
        }

        /// Enqueue an asynchronous device-to-pinned-host copy (`hipMemcpyAsync`) at explicit byte
        /// offsets `src_offset` and `dst_offset` (used for chunked SDMA streaming).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if either slice range exceeds logical capacity or
        /// belongs to another device, or [`HipError::ExecutionFailed`] if enqueueing fails.
        ///
        /// # Safety
        /// Both `src` and `dst` must remain alive and unread/unmutated on the host until this
        /// flight synchronizes (or a subsequent recorded event completes).
        pub unsafe fn download_async_offset(
            &self,
            src: &HipBuffer,
            src_offset: usize,
            dst: &mut PinnedHostBuffer,
            dst_offset: usize,
            bytes: usize,
        ) -> Result<(), HipError> {
            let src_end =
                src_offset
                    .checked_add(bytes)
                    .ok_or_else(|| HipError::InvalidArgument {
                        message: "HipFlight::download_async_offset source range overflow".into(),
                    })?;
            let dst_end =
                dst_offset
                    .checked_add(bytes)
                    .ok_or_else(|| HipError::InvalidArgument {
                        message: "HipFlight::download_async_offset destination range overflow"
                            .into(),
                    })?;
            if src_end > src.logical_bytes() || dst_end > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFlight::download_async_offset out of bounds (src={src_offset}+{bytes} > {}, dst={dst_offset}+{bytes} > {})",
                        src.logical_bytes(),
                        dst.logical_bytes()
                    ),
                });
            }
            if src.device_id() != self.stream.device_id() {
                return Err(HipError::InvalidArgument {
                    message: "HipFlight::download_async buffer belongs to a different HIP device"
                        .into(),
                });
            }
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Both byte ranges were bounds-checked against `logical_bytes <= byte_len`;
            // caller guarantees buffer lifetime until synchronize.
            unsafe {
                let dst_ptr = dst.as_mut_ptr().add(dst_offset);
                let src_ptr = src.device_ptr().byte_add(src_offset);
                self.stream.memcpy_d2h_async(dst_ptr, src_ptr, bytes)
            }
        }

        /// Enqueue an asynchronous device-to-device copy (`hipMemcpyAsync`).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `bytes` exceeds either buffer's logical size,
        /// or [`HipError::ExecutionFailed`] if enqueueing fails.
        ///
        /// # Safety
        /// Both `src` and `dst` must remain alive and non-overlapping until stream completion.
        pub unsafe fn copy_device_async(
            &self,
            src: &HipBuffer,
            dst: &mut HipBuffer,
            bytes: usize,
        ) -> Result<(), HipError> {
            if bytes > src.logical_bytes() || bytes > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFlight::copy_device_async out of bounds (bytes={bytes}, src={}, dst={})",
                        src.logical_bytes(),
                        dst.logical_bytes()
                    ),
                });
            }
            // SAFETY: Bounds verified above; caller upholds lifetime and non-overlap.
            unsafe {
                self.stream
                    .memcpy_d2d_async(dst.device_ptr(), src.device_ptr(), bytes)
            }
        }

        /// Enqueue an asynchronous device zero-fill (`hipMemsetAsync`).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `bytes > dst.logical_bytes()`, or
        /// [`HipError::ExecutionFailed`] if enqueueing fails.
        ///
        /// # Safety
        /// `dst` must remain alive and unaliased until stream completion.
        pub unsafe fn zero_async(&self, dst: &mut HipBuffer, bytes: usize) -> Result<(), HipError> {
            if bytes > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFlight::zero_async out of bounds ({bytes} > {})",
                        dst.logical_bytes()
                    ),
                });
            }
            // SAFETY: Bounds verified above; caller upholds lifetime until synchronize.
            unsafe { self.stream.memset_async(dst.device_ptr(), bytes) }
        }

        /// Validate launch geometry and enqueue a HIP kernel on this flight's stream.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on zero/oversized grid, block, or LDS sizes, or
        /// [`HipError::ExecutionFailed`] if `hipModuleLaunchKernel` fails.
        ///
        /// # Safety
        /// Caller must match the kernel parameter ABI and keep every referenced device buffer
        /// alive and race-free until this flight synchronizes.
        pub unsafe fn launch(
            &self,
            pipeline: &HipPipeline,
            grid: Dim3,
            block: Dim3,
            shared_mem_bytes: u32,
            args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            if grid.x == 0
                || grid.y == 0
                || grid.z == 0
                || block.x == 0
                || block.y == 0
                || block.z == 0
            {
                return Err(HipError::InvalidArgument {
                    message: "zero HIP launch grid or block dimension".into(),
                });
            }
            if grid.x > self.max_grid_size[0]
                || grid.y > self.max_grid_size[1]
                || grid.z > self.max_grid_size[2]
            {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HIP grid ({}, {}, {}) exceeds device max ({}, {}, {})",
                        grid.x,
                        grid.y,
                        grid.z,
                        self.max_grid_size[0],
                        self.max_grid_size[1],
                        self.max_grid_size[2]
                    ),
                });
            }
            if block.x > self.max_threads_dim[0]
                || block.y > self.max_threads_dim[1]
                || block.z > self.max_threads_dim[2]
            {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HIP block ({}, {}, {}) exceeds device max dim ({}, {}, {})",
                        block.x,
                        block.y,
                        block.z,
                        self.max_threads_dim[0],
                        self.max_threads_dim[1],
                        self.max_threads_dim[2]
                    ),
                });
            }
            let block_vol = block
                .checked_volume()
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HIP block volume overflow".into(),
                })?;
            let max_blk = pipeline.max_threads_per_block() as u64;
            if block_vol > max_blk {
                return Err(HipError::InvalidArgument {
                    message: format!("HIP block size {block_vol} exceeds kernel maximum {max_blk}"),
                });
            }
            if self.max_shared_mem_bytes > 0
                && (shared_mem_bytes as usize) > self.max_shared_mem_bytes
            {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HIP dynamic LDS {shared_mem_bytes} bytes exceeds device maximum {}",
                        self.max_shared_mem_bytes
                    ),
                });
            }

            // SAFETY: Geometry and LDS validated above; `param_ptrs` points into `args` which
            // remains alive across `hipModuleLaunchKernel`. Caller guarantees kernel ABI safety.
            args.with_param_ptrs(|param_ptrs| unsafe {
                self.stream.launch_kernel(
                    pipeline.raw_function(),
                    [grid.x, grid.y, grid.z],
                    [block.x, block.y, block.z],
                    shared_mem_bytes,
                    param_ptrs,
                )
            })?;
            let stream_addr = self.stream.raw as usize;
            if crate::graph::is_capture_recording_for(stream_addr) {
                crate::graph::record_captured_kernel_launch(
                    stream_addr,
                    crate::ffi::CapturedKernelMeta {
                        arg_word_lens: args.arg_word_lens().to_vec(),
                        max_threads_per_block: pipeline.max_threads_per_block(),
                        max_shared_mem_bytes: self.max_shared_mem_bytes,
                        max_threads_dim: self.max_threads_dim,
                        max_grid_size: self.max_grid_size,
                    },
                );
            }
            Ok(())
        }

        /// Non-blocking check whether all operations enqueued on this flight have completed.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipStreamQuery` fails.
        pub fn is_complete(&self) -> Result<bool, HipError> {
            self.stream.is_complete()
        }

        /// Block until all operations enqueued on this flight complete.
        ///
        /// Cooperatively yields to [`cauldrun_core::accelerator::device_scheduler`] when called
        /// inside a parallel scheduler scope.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipStreamSynchronize` fails.
        pub fn synchronize(&self) -> Result<(), HipError> {
            self.stream.synchronize()
        }

        /// Return GPU elapsed time in milliseconds between the last [`Self::record_start`] and
        /// [`Self::record_end`] calls on this flight (synchronizes the end event first).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if the events have not been recorded or elapsed
        /// time query fails.
        pub fn elapsed_ms(&self) -> Result<f32, HipError> {
            self.end_event.synchronize()?;
            self.start_event.elapsed_ms(&self.end_event)
        }
    }
}

#[cfg(not(all(any(target_os = "windows", target_os = "linux"), not(miri))))]
mod imp {
    use super::*;

    /// Cross-platform fallback stub for [`HipEvent`] on targets without HIP.
    pub struct HipEvent;

    impl HipEvent {
        /// Device ordinal (`-1` on stub targets).
        #[inline]
        pub fn device_id(&self) -> i32 {
            -1
        }

        /// Return `false` on stub targets.
        #[inline]
        pub fn timing_enabled(&self) -> bool {
            false
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn is_complete(&self) -> Result<bool, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn synchronize(&self) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn elapsed_ms_since(&self, _start: &Self) -> Result<f32, HipError> {
            Err(HipError::Unavailable)
        }
    }

    /// Cross-platform fallback stub for [`HipFlight`] on targets without HIP.
    pub struct HipFlight;

    impl HipFlight {
        pub(crate) fn create_event(&self, _timing_enabled: bool) -> Result<HipEvent, HipError> {
            Err(HipError::Unavailable)
        }

        /// Device ordinal (`-1` on stub targets).
        #[inline]
        pub fn device_id(&self) -> i32 {
            -1
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn is_capturing(&self) -> Result<bool, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn capture_graph<F>(&self, _f: F) -> Result<HipGraph, HipError>
        where
            F: FnOnce(&Self) -> Result<(), HipError>,
        {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn record_start(&self) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn record_end(&self) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn record_event(&self, _event: &HipEvent) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn wait_event(&self, _event: &HipEvent) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Buffer lifetimes must outlive the stream transfer when HIP is active.
        pub unsafe fn upload_async(
            &self,
            _src: &PinnedHostBuffer,
            _dst: &mut HipBuffer,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Buffer lifetimes must outlive the stream transfer when HIP is active.
        pub unsafe fn upload_async_offset(
            &self,
            _src: &PinnedHostBuffer,
            _src_offset: usize,
            _dst: &mut HipBuffer,
            _dst_offset: usize,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Buffer lifetimes must outlive the stream transfer when HIP is active.
        pub unsafe fn download_async(
            &self,
            _src: &HipBuffer,
            _dst: &mut PinnedHostBuffer,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Buffer lifetimes must outlive the stream transfer when HIP is active.
        pub unsafe fn download_async_offset(
            &self,
            _src: &HipBuffer,
            _src_offset: usize,
            _dst: &mut PinnedHostBuffer,
            _dst_offset: usize,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Buffer lifetimes must outlive the stream transfer when HIP is active.
        pub unsafe fn copy_device_async(
            &self,
            _src: &HipBuffer,
            _dst: &mut HipBuffer,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Buffer lifetimes must outlive the stream operation when HIP is active.
        pub unsafe fn zero_async(
            &self,
            _dst: &mut HipBuffer,
            _bytes: usize,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Kernel ABI and buffer lifetimes must be upheld when HIP is active.
        pub unsafe fn launch(
            &self,
            _pipeline: &HipPipeline,
            _grid: Dim3,
            _block: Dim3,
            _shared_mem_bytes: u32,
            _args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn is_complete(&self) -> Result<bool, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn synchronize(&self) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn elapsed_ms(&self) -> Result<f32, HipError> {
            Err(HipError::Unavailable)
        }
    }
}

pub use imp::{HipEvent, HipFlight};

/// Aggregated GPU stage timing and throughput telemetry returned by
/// [`HipTripleBufferedPipeline::run_batches`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HipPipelineTelemetry {
    /// Number of batches completed through the pipeline.
    pub batches: usize,
    /// Cumulative H2D DMA time across all batches via `hipEventElapsedTime`, in milliseconds.
    pub total_h2d_ms: f64,
    /// Cumulative compute stream time across all batches via `hipEventElapsedTime`, in milliseconds.
    pub total_compute_ms: f64,
    /// Cumulative D2H DMA time across all batches via `hipEventElapsedTime`, in milliseconds.
    pub total_d2h_ms: f64,
    /// End-to-end host wall-clock duration across all batches (including overlap), in milliseconds.
    pub wall_ms: f64,
    /// Total H2D bytes transferred across all batches.
    pub total_h2d_bytes: u64,
    /// Total D2H bytes transferred across all batches.
    pub total_d2h_bytes: u64,
}

impl HipPipelineTelemetry {
    /// Ratio of serialized stage GPU time `(total_h2d_ms + total_compute_ms + total_d2h_ms)` to
    /// end-to-end `wall_ms` (`> 1.0` indicates live multi-stream H2D/compute/D2H overlap).
    #[inline]
    pub fn overlap_speedup(&self) -> f64 {
        if self.wall_ms > 0.0 {
            (self.total_h2d_ms + self.total_compute_ms + self.total_d2h_ms) / self.wall_ms
        } else {
            0.0
        }
    }

    /// Effective bidirectional PCIe transfer rate (`(H2D + D2H) bytes / wall_s`) in GB/s.
    #[inline]
    pub fn effective_bandwidth_gbps(&self) -> f64 {
        if self.wall_ms > 0.0 {
            let total_bytes = (self.total_h2d_bytes + self.total_d2h_bytes) as f64;
            total_bytes / (self.wall_ms * 1e-3) / 1e9
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct InFlightBatch {
    batch_idx: usize,
    in_bytes: usize,
    out_bytes: usize,
    h2d_timing_recorded: bool,
}

struct PipelineSlot {
    pinned_in: PinnedHostBuffer,
    pinned_out: PinnedHostBuffer,
    dev_in: HipBuffer,
    dev_out: HipBuffer,
    h2d_start: Option<HipEvent>,
    h2d_done: HipEvent,
    /// Ping-pong spare event so re-recording H2D completion for batch `b + SLOTS` never
    /// mutates the event handle still referenced by batch `b`'s compute stream wait.
    h2d_done_spare: HipEvent,
    compute_start: Option<HipEvent>,
    compute_done: HipEvent,
    d2h_start: Option<HipEvent>,
    d2h_done: HipEvent,
    in_flight: Option<InFlightBatch>,
}

/// Triple-buffered 3-stream (`h2d` / `compute` / `d2h`) pinned-host HIP execution pipeline.
///
/// Overlaps PCIe Host-to-Device DMA uploads, GPU kernel execution, PCIe Device-to-Host DMA
/// downloads, and host CPU preparation/post-processing across `3` pre-allocated pinned-host and
/// VRAM staging slots synchronized strictly through hardware cross-stream [`HipEvent`] barriers
/// (`hipEventRecord` + `hipStreamWaitEvent`).
///
/// `pinned_in` slot reuse is decoupled from `pinned_out` consumption: host input preparation and
/// subsequent H2D DMA submission gate only on `h2d_done` (and GPU-side `compute_done` for `dev_in`),
/// allowing the host to refill `pinned_in` and feed the H2D SDMA engine before the earlier batch's
/// D2H download finishes. Per-stage `hipEventElapsedTime` timing events are opt-in (default off
/// on the hot throughput path; enable via [`Self::with_timing_events`] or [`Self::with_timing`]).
pub struct HipTripleBufferedPipeline {
    slots: [PipelineSlot; Self::SLOTS],
    h2d: HipFlight,
    compute: HipFlight,
    d2h: HipFlight,
    input_bytes: usize,
    output_bytes: usize,
    sdma_chunk_bytes: usize,
    timing_enabled: bool,
}

impl HipTripleBufferedPipeline {
    /// Number of ring-buffered staging slots (`3` for concurrent H2D, Compute, and D2H stages).
    pub const SLOTS: usize = 3;

    /// Default SDMA PCIe chunk size (`8 MiB`) balancing command-queue pipelining and dual-engine
    /// H2D/D2H overlap across PCIe Gen4/Gen5 x16 links.
    pub const DEFAULT_SDMA_CHUNK_BYTES: usize = 8 * 1024 * 1024;

    /// Allocate a triple-buffered 3-stream pipeline with `input_bytes` input staging capacity and
    /// `output_bytes` output staging capacity per slot.
    ///
    /// Per-stage GPU timing events (`hipEventRecord` + `hipEventElapsedTime`) are **disabled by
    /// default** (`hipEventDisableTiming`) for maximum streaming throughput; call
    /// [`Self::with_timing_events`] (or [`Self::with_timing`]) to opt in to stage GPU timings.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is unavailable, [`HipError::InvalidArgument`] on
    /// size overflow, [`HipError::AllocationFailed`] if VRAM or pinned host allocation fails, or
    /// [`HipError::ExecutionFailed`] if stream or event creation fails.
    pub fn new(
        ctx: &HipContext,
        input_bytes: usize,
        output_bytes: usize,
    ) -> Result<Self, HipError> {
        Self::with_timing(ctx, input_bytes, output_bytes, false)
    }

    /// Allocate a triple-buffered 3-stream pipeline with explicit GPU event timing control.
    ///
    /// Passing `timing_enabled = false` creates cross-stream barrier events with
    /// `hipEventDisableTiming` and skips per-stage timestamp events to minimize driver overhead on
    /// latency-sensitive streaming loops.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] if HIP is unavailable, [`HipError::InvalidArgument`] on
    /// size overflow, [`HipError::AllocationFailed`] if VRAM or pinned host allocation fails, or
    /// [`HipError::ExecutionFailed`] if stream or event creation fails.
    pub fn with_timing(
        ctx: &HipContext,
        input_bytes: usize,
        output_bytes: usize,
        timing_enabled: bool,
    ) -> Result<Self, HipError> {
        let h2d = ctx.create_flight()?;
        let compute = ctx.create_flight()?;
        let d2h = ctx.create_flight()?;

        let page_align = |bytes: usize| -> Result<usize, HipError> {
            let min = bytes.max(1);
            min.checked_next_multiple_of(crate::HIP_PINNED_PAGE_ALIGN)
                .filter(|&sz| sz <= isize::MAX as usize)
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipTripleBufferedPipeline 4 KiB-aligned staging size overflow".into(),
                })
        };
        let pinned_in_cap = page_align(input_bytes)?;
        let pinned_out_cap = page_align(output_bytes)?;

        let make_slot = || -> Result<PipelineSlot, HipError> {
            let mut pinned_in = ctx.alloc_pinned_bytes(pinned_in_cap)?;
            pinned_in.set_logical_bytes(input_bytes);
            let mut pinned_out = ctx.alloc_pinned_bytes(pinned_out_cap)?;
            pinned_out.set_logical_bytes(output_bytes);
            Ok(PipelineSlot {
                pinned_in,
                pinned_out,
                dev_in: ctx.alloc_device_bytes(input_bytes)?,
                dev_out: ctx.alloc_device_bytes(output_bytes)?,
                h2d_start: if timing_enabled {
                    Some(ctx.create_event(true)?)
                } else {
                    None
                },
                h2d_done: ctx.create_event(timing_enabled)?,
                h2d_done_spare: ctx.create_event(timing_enabled)?,
                compute_start: if timing_enabled {
                    Some(ctx.create_event(true)?)
                } else {
                    None
                },
                compute_done: ctx.create_event(timing_enabled)?,
                d2h_start: if timing_enabled {
                    Some(ctx.create_event(true)?)
                } else {
                    None
                },
                d2h_done: ctx.create_event(timing_enabled)?,
                in_flight: None,
            })
        };

        let slots = [make_slot()?, make_slot()?, make_slot()?];
        Ok(Self {
            slots,
            h2d,
            compute,
            d2h,
            input_bytes,
            output_bytes,
            sdma_chunk_bytes: Self::DEFAULT_SDMA_CHUNK_BYTES,
            timing_enabled,
        })
    }

    /// Allocate a triple-buffered 3-stream pipeline sized for `in_len` elements of `In` and
    /// `out_len` elements of `Out` per staging slot, with GPU stage timing disabled by default.
    ///
    /// Call [`Self::with_timing_events`] or [`Self::for_elements_with_timing`] to enable per-stage
    /// `hipEventElapsedTime` telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates errors from
    /// [`Self::with_timing`].
    pub fn for_elements<In: Copy, Out: Copy>(
        ctx: &HipContext,
        in_len: usize,
        out_len: usize,
    ) -> Result<Self, HipError> {
        Self::for_elements_with_timing::<In, Out>(ctx, in_len, out_len, false)
    }

    /// Allocate a triple-buffered 3-stream pipeline sized for `in_len` elements of `In` and
    /// `out_len` elements of `Out` per staging slot, with explicit GPU event timing control.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates errors from
    /// [`Self::with_timing`].
    pub fn for_elements_with_timing<In: Copy, Out: Copy>(
        ctx: &HipContext,
        in_len: usize,
        out_len: usize,
        timing_enabled: bool,
    ) -> Result<Self, HipError> {
        let input_bytes = in_len
            .checked_mul(std::mem::size_of::<In>())
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipTripleBufferedPipeline input element count overflow".into(),
            })?;
        let output_bytes = out_len
            .checked_mul(std::mem::size_of::<Out>())
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipTripleBufferedPipeline output element count overflow".into(),
            })?;
        Self::with_timing(ctx, input_bytes, output_bytes, timing_enabled)
    }

    /// Return `true` when per-stage `hipEventElapsedTime` timing events are enabled.
    #[inline]
    pub const fn timing_enabled(&self) -> bool {
        self.timing_enabled
    }

    /// Opt in (or out) of per-stage GPU timing events (`hipEventRecord` + `hipEventElapsedTime`).
    ///
    /// When `enabled == false`, all internal cross-stream barrier events use
    /// `hipEventDisableTiming` and stage timing queries are skipped on the hot path.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::ExecutionFailed`] or [`HipError::Unavailable`] if recreating HIP events
    /// fails.
    pub fn with_timing_events(mut self, enabled: bool) -> Result<Self, HipError> {
        self.set_timing_events(enabled)?;
        Ok(self)
    }

    /// Enable or disable per-stage GPU timing events in place.
    ///
    /// Switching between timed and untimed modes recreates the pipeline's internal [`HipEvent`]
    /// handles atomically so `hipEventDisableTiming` is active whenever `enabled == false`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::ExecutionFailed`] or [`HipError::Unavailable`] if recreating HIP events
    /// fails.
    pub fn set_timing_events(&mut self, enabled: bool) -> Result<(), HipError> {
        if self.timing_enabled == enabled {
            return Ok(());
        }
        let mut rebuilt = Vec::with_capacity(Self::SLOTS);
        for _ in 0..Self::SLOTS {
            rebuilt.push((
                if enabled {
                    Some(self.h2d.create_event(true)?)
                } else {
                    None
                },
                self.h2d.create_event(enabled)?,
                self.h2d.create_event(enabled)?,
                if enabled {
                    Some(self.compute.create_event(true)?)
                } else {
                    None
                },
                self.compute.create_event(enabled)?,
                if enabled {
                    Some(self.d2h.create_event(true)?)
                } else {
                    None
                },
                self.d2h.create_event(enabled)?,
            ));
        }
        for (slot, (h2d_s, h2d_d, h2d_sp, comp_s, comp_d, d2h_s, d2h_d)) in
            self.slots.iter_mut().zip(rebuilt)
        {
            slot.h2d_start = h2d_s;
            slot.h2d_done = h2d_d;
            slot.h2d_done_spare = h2d_sp;
            slot.compute_start = comp_s;
            slot.compute_done = comp_d;
            slot.d2h_start = d2h_s;
            slot.d2h_done = d2h_d;
        }
        self.timing_enabled = enabled;
        Ok(())
    }

    /// Configured SDMA transfer chunk size in bytes (`0` disables chunking and submits monolithic
    /// per-batch DMAs; defaults to [`Self::DEFAULT_SDMA_CHUNK_BYTES`]).
    #[inline]
    pub const fn sdma_chunk_bytes(&self) -> usize {
        self.sdma_chunk_bytes
    }

    /// Configure the SDMA transfer chunk size in bytes (`0` disables chunking; values such as
    /// `4 MiB`–`8 MiB` keep dual SDMA engines fed across PCIe Gen5 x16 links).
    #[must_use]
    #[inline]
    pub const fn with_sdma_chunk_bytes(mut self, chunk_bytes: usize) -> Self {
        self.sdma_chunk_bytes = chunk_bytes;
        self
    }

    /// Update the SDMA transfer chunk size in bytes in place (`0` disables chunking).
    #[inline]
    pub fn set_sdma_chunk_bytes(&mut self, chunk_bytes: usize) {
        self.sdma_chunk_bytes = chunk_bytes;
    }

    /// Number of staging slots (`3`).
    #[inline]
    pub const fn slot_count(&self) -> usize {
        Self::SLOTS
    }

    /// Logical input staging capacity per slot in bytes.
    #[inline]
    pub const fn input_bytes(&self) -> usize {
        self.input_bytes
    }

    /// Logical output staging capacity per slot in bytes.
    #[inline]
    pub const fn output_bytes(&self) -> usize {
        self.output_bytes
    }

    /// Zero-based HIP device ordinal bound to this pipeline.
    #[inline]
    pub fn device_id(&self) -> i32 {
        self.compute.device_id()
    }

    /// Dedicated Host-to-Device DMA upload stream.
    #[inline]
    pub fn h2d_flight(&self) -> &HipFlight {
        &self.h2d
    }

    /// Dedicated GPU compute execution stream.
    #[inline]
    pub fn compute_flight(&self) -> &HipFlight {
        &self.compute
    }

    /// Dedicated Device-to-Host DMA download stream.
    #[inline]
    pub fn d2h_flight(&self) -> &HipFlight {
        &self.d2h
    }

    /// Synchronize all three internal streams (`h2d`, `compute`, `d2h`).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::ExecutionFailed`] if synchronizing any stream fails.
    pub fn synchronize_all(&self) -> Result<(), HipError> {
        let r1 = self.h2d.synchronize();
        let r2 = self.compute.synchronize();
        let r3 = self.d2h.synchronize();
        r1?;
        r2?;
        r3
    }

    /// Execute `batch_count` overlapped H2D -> Compute -> D2H batches across the 3 staging slots
    /// and 3 non-blocking streams, returning aggregated `hipEventElapsedTime` and wall telemetry.
    ///
    /// - `fill_input(batch_idx, pinned_in)` fills host input data and returns the byte count to
    ///   upload (`<= self.input_bytes()`).
    /// - `enqueue_compute(batch_idx, compute_flight, dev_in, dev_out)` enqueues compute kernels
    ///   (or a [`crate::HipGraphExec`] launch) on `compute_flight` and returns the byte count to
    ///   download (`<= self.output_bytes()`).
    /// - `consume_output(batch_idx, pinned_out, out_bytes)` observes each completed batch's
    ///   downloaded result in strict FIFO order (`0..batch_count`) while subsequent batches remain
    ///   in flight on the GPU.
    ///
    /// If any callback returns an error or panics, all three streams are synchronized before
    /// returning so no in-flight DMA can alias freed or reused buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] if a callback returns a byte length exceeding slot
    /// capacity, propagates any error from callbacks, or returns [`HipError::ExecutionFailed`] if
    /// stream, event, or DMA operations fail.
    pub fn run_batches<FIn, FComp, FOut>(
        &mut self,
        batch_count: usize,
        fill_input: FIn,
        enqueue_compute: FComp,
        consume_output: FOut,
    ) -> Result<HipPipelineTelemetry, HipError>
    where
        FIn: FnMut(usize, &mut PinnedHostBuffer) -> Result<usize, HipError>,
        FComp: FnMut(usize, &HipFlight, &HipBuffer, &mut HipBuffer) -> Result<usize, HipError>,
        FOut: FnMut(usize, &PinnedHostBuffer, usize) -> Result<(), HipError>,
    {
        if batch_count == 0 {
            return Ok(HipPipelineTelemetry::default());
        }

        struct CleanupGuard<'a> {
            pipe: &'a mut HipTripleBufferedPipeline,
            armed: bool,
        }

        impl Drop for CleanupGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self.pipe.synchronize_all();
                    for slot in &mut self.pipe.slots {
                        slot.in_flight = None;
                    }
                }
            }
        }

        let mut guard = CleanupGuard {
            pipe: self,
            armed: true,
        };
        let res =
            guard
                .pipe
                .run_batches_inner(batch_count, fill_input, enqueue_compute, consume_output);
        if res.is_ok() {
            guard.armed = false;
        }
        res
    }

    fn harvest_h2d_timing(slot: &mut PipelineSlot, telemetry: &mut HipPipelineTelemetry) {
        if let Some(ref mut meta) = slot.in_flight
            && !meta.h2d_timing_recorded
        {
            if let Some(ref start) = slot.h2d_start
                && let Ok(ms) = slot.h2d_done.elapsed_ms_since(start)
                && ms.is_finite()
                && ms >= 0.0
            {
                telemetry.total_h2d_ms += f64::from(ms);
            }
            meta.h2d_timing_recorded = true;
        }
    }

    fn drain_slot<FOut>(
        slot: &mut PipelineSlot,
        timing_enabled: bool,
        telemetry: &mut HipPipelineTelemetry,
        consume_output: &mut FOut,
    ) -> Result<(), HipError>
    where
        FOut: FnMut(usize, &PinnedHostBuffer, usize) -> Result<(), HipError>,
    {
        let Some(meta) = slot.in_flight.take() else {
            return Ok(());
        };
        slot.d2h_done.synchronize()?;

        if timing_enabled {
            if !meta.h2d_timing_recorded
                && let Some(ref start) = slot.h2d_start
                && let Ok(ms) = slot.h2d_done.elapsed_ms_since(start)
                && ms.is_finite()
                && ms >= 0.0
            {
                telemetry.total_h2d_ms += f64::from(ms);
            }
            if let Some(ref start) = slot.compute_start
                && let Ok(ms) = slot.compute_done.elapsed_ms_since(start)
                && ms.is_finite()
                && ms >= 0.0
            {
                telemetry.total_compute_ms += f64::from(ms);
            }
            if let Some(ref start) = slot.d2h_start
                && let Ok(ms) = slot.d2h_done.elapsed_ms_since(start)
                && ms.is_finite()
                && ms >= 0.0
            {
                telemetry.total_d2h_ms += f64::from(ms);
            }
        }
        telemetry.batches += 1;
        telemetry.total_h2d_bytes = telemetry
            .total_h2d_bytes
            .saturating_add(meta.in_bytes as u64);
        telemetry.total_d2h_bytes = telemetry
            .total_d2h_bytes
            .saturating_add(meta.out_bytes as u64);

        consume_output(meta.batch_idx, &slot.pinned_out, meta.out_bytes)
    }

    fn run_batches_inner<FIn, FComp, FOut>(
        &mut self,
        batch_count: usize,
        mut fill_input: FIn,
        mut enqueue_compute: FComp,
        mut consume_output: FOut,
    ) -> Result<HipPipelineTelemetry, HipError>
    where
        FIn: FnMut(usize, &mut PinnedHostBuffer) -> Result<usize, HipError>,
        FComp: FnMut(usize, &HipFlight, &HipBuffer, &mut HipBuffer) -> Result<usize, HipError>,
        FOut: FnMut(usize, &PinnedHostBuffer, usize) -> Result<(), HipError>,
    {
        let mut telemetry = HipPipelineTelemetry::default();
        let wall_t0 = Instant::now();
        let timing_enabled = self.timing_enabled;
        let chunk_sz = self.sdma_chunk_bytes;

        for batch_idx in 0..batch_count {
            let slot_idx = batch_idx % Self::SLOTS;
            let slot = &mut self.slots[slot_idx];
            let had_in_flight = slot.in_flight.is_some();

            // Decoupled `pinned_in` reuse: synchronize ONLY `h2d_done` so the host can begin
            // refilling `pinned_in` as soon as the prior batch's H2D finishes rather than waiting
            // for `compute` and `d2h_done` to drain first.
            if had_in_flight {
                slot.h2d_done.synchronize()?;
                if timing_enabled {
                    Self::harvest_h2d_timing(slot, &mut telemetry);
                }
            }

            let in_bytes = fill_input(batch_idx, &mut slot.pinned_in)?;
            if in_bytes > self.input_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipTripleBufferedPipeline H2D size {in_bytes} exceeds slot capacity {}",
                        self.input_bytes
                    ),
                });
            }

            // Stage 1: H2D pinned DMA upload on `h2d` stream (chunked for dual-engine SDMA overlap).
            // Gate `slot.dev_in` reuse on GPU-side `compute_done` (zero CPU wait!) so H2D for
            // `batch_idx` overlaps directly with D2H and `consume_output` of `batch_idx - SLOTS`.
            if had_in_flight {
                self.h2d.wait_event(&slot.compute_done)?;
                std::mem::swap(&mut slot.h2d_done, &mut slot.h2d_done_spare);
            }
            if timing_enabled && let Some(ref start) = slot.h2d_start {
                self.h2d.record_event(start)?;
            }
            if chunk_sz > 0 && in_bytes > chunk_sz {
                let mut off = 0usize;
                while off < in_bytes {
                    let take = (in_bytes - off).min(chunk_sz);
                    // SAFETY: `slot.pinned_in` is idle after `h2d_done.synchronize()`, `slot.dev_in`
                    // is gated by GPU-side `compute_done` (and `CleanupGuard` on error/unwind), and
                    // offsets are bounds-checked above.
                    unsafe {
                        self.h2d.upload_async_offset(
                            &slot.pinned_in,
                            off,
                            &mut slot.dev_in,
                            off,
                            take,
                        )?;
                    }
                    off += take;
                }
            } else {
                // SAFETY: `slot.pinned_in` is idle after `h2d_done.synchronize()`, `slot.dev_in` is
                // gated by GPU-side `compute_done` (and `CleanupGuard` on error/unwind), and bounds
                // are verified above.
                unsafe {
                    self.h2d
                        .upload_async(&slot.pinned_in, &mut slot.dev_in, in_bytes)?;
                }
            }
            self.h2d.record_event(&slot.h2d_done)?;

            // Decoupled `pinned_out` consumption: gate strictly on `d2h_done` so the previous
            // batch's output is observed in FIFO order while the next batch's H2D is already active.
            if had_in_flight {
                Self::drain_slot(slot, timing_enabled, &mut telemetry, &mut consume_output)?;
            }

            // Stage 2: GPU compute on `compute` stream waiting strictly on `h2d_done`.
            // `slot.dev_out` is idle because `drain_slot` synchronized `d2h_done` above.
            self.compute.wait_event(&slot.h2d_done)?;
            if timing_enabled && let Some(ref start) = slot.compute_start {
                self.compute.record_event(start)?;
            }
            let out_bytes =
                enqueue_compute(batch_idx, &self.compute, &slot.dev_in, &mut slot.dev_out)?;
            if out_bytes > self.output_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipTripleBufferedPipeline D2H size {out_bytes} exceeds slot capacity {}",
                        self.output_bytes
                    ),
                });
            }
            self.compute.record_event(&slot.compute_done)?;

            // Stage 3: D2H pinned DMA download on `d2h` stream waiting strictly on `compute_done`.
            self.d2h.wait_event(&slot.compute_done)?;
            if timing_enabled && let Some(ref start) = slot.d2h_start {
                self.d2h.record_event(start)?;
            }
            if chunk_sz > 0 && out_bytes > chunk_sz {
                let mut off = 0usize;
                while off < out_bytes {
                    let take = (out_bytes - off).min(chunk_sz);
                    // SAFETY: `slot.dev_out` and `slot.pinned_out` are owned by `self`, remain
                    // untouched on the host until `slot.d2h_done.synchronize()`, and offsets are in bounds.
                    unsafe {
                        self.d2h.download_async_offset(
                            &slot.dev_out,
                            off,
                            &mut slot.pinned_out,
                            off,
                            take,
                        )?;
                    }
                    off += take;
                }
            } else {
                // SAFETY: `slot.dev_out` and `slot.pinned_out` are owned by `self`, remain untouched
                // on the host until `slot.d2h_done.synchronize()`, and bounds are verified.
                unsafe {
                    self.d2h
                        .download_async(&slot.dev_out, &mut slot.pinned_out, out_bytes)?;
                }
            }
            self.d2h.record_event(&slot.d2h_done)?;

            slot.in_flight = Some(InFlightBatch {
                batch_idx,
                in_bytes,
                out_bytes,
                h2d_timing_recorded: false,
            });
        }

        // Drain the final up-to-3 in-flight batches in strict FIFO submission order.
        let first_tail = batch_count.saturating_sub(Self::SLOTS);
        for tail_batch in first_tail..batch_count {
            let slot_idx = tail_batch % Self::SLOTS;
            Self::drain_slot(
                &mut self.slots[slot_idx],
                timing_enabled,
                &mut telemetry,
                &mut consume_output,
            )?;
        }

        telemetry.wall_ms = wall_t0.elapsed().as_secs_f64() * 1e3;
        Ok(telemetry)
    }
}

impl Drop for HipTripleBufferedPipeline {
    fn drop(&mut self) {
        let _ = self.synchronize_all();
    }
}
