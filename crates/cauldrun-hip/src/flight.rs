//! Asynchronous HIP execution flight ([`HipFlight`]) wrapping a non-blocking `hipStream_t`
//! and timing `hipEvent_t` pair for overlapped H2D / kernel / D2H / Zen 5 CPU execution.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::{Dim3, HipBuffer, HipError, HipKernelArgs, HipPipeline, PinnedHostBuffer};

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
                stream,
                start_event,
                end_event,
                max_shared_mem_bytes: info.shared_mem_per_block,
                max_threads_dim: info.max_threads_dim,
                max_grid_size: info.max_grid_size,
            })
        }

        /// Device ordinal this flight executes on.
        #[inline]
        pub fn device_id(&self) -> i32 {
            self.stream.device_id()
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
        /// Returns [`HipError::ExecutionFailed`] if `hipEventRecord` fails.
        pub fn record_event(&self, event: &HipEvent) -> Result<(), HipError> {
            event.raw().record(self.stream.raw)
        }

        /// Make all future work on this stream wait until `event` completes on the GPU.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipStreamWaitEvent` fails.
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
            if bytes > src.logical_bytes() || bytes > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFlight::upload_async out of bounds (bytes={bytes}, src={}, dst={})",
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
            // SAFETY: Bounds verified above; caller guarantees buffer lifetime until synchronize.
            unsafe {
                self.stream
                    .memcpy_h2d_async(dst.device_ptr(), src.as_ptr(), bytes)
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
            if bytes > src.logical_bytes() || bytes > dst.logical_bytes() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFlight::download_async out of bounds (bytes={bytes}, src={}, dst={})",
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
            // SAFETY: Bounds verified above; caller guarantees buffer lifetime until synchronize.
            unsafe {
                self.stream
                    .memcpy_d2h_async(dst.as_mut_ptr(), src.device_ptr(), bytes)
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

            let mut param_ptrs = args.as_param_ptrs();
            // SAFETY: Geometry and LDS validated above; `param_ptrs` points into `args` which
            // remains alive across `hipModuleLaunchKernel`. Caller guarantees kernel ABI safety.
            unsafe {
                self.stream.launch_kernel(
                    pipeline.raw_function(),
                    [grid.x, grid.y, grid.z],
                    [block.x, block.y, block.z],
                    shared_mem_bytes,
                    &mut param_ptrs,
                )
            }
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
