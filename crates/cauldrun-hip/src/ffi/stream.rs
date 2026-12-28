use super::abi::{
    HIP_ERROR_NOT_READY, HIP_EVENT_DEFAULT, HIP_EVENT_DISABLE_TIMING, HIP_MEMCPY_DEVICE_TO_DEVICE,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    HIP_STREAM_CAPTURE_STATUS_ACTIVE, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS, HipEvent,
    HipGraphHandle, HipStream,
};
use super::graph::{CapturedKernelMeta, RawGraph, RawGraphExec};
use super::module::RawFunction;
use super::symbols::HipSymbols;
use crate::HipError;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::Arc;

// ---- RAII Event (`hipEvent_t`) ----

pub(crate) struct RawEvent {
    syms: Arc<HipSymbols>,
    device_id: i32,
    pub(crate) raw: HipEvent,
    timing_enabled: bool,
}

// SAFETY: `hipEvent_t` handles may be recorded, queried, and synchronized across threads.
unsafe impl Send for RawEvent {}
unsafe impl Sync for RawEvent {}

impl RawEvent {
    pub(crate) fn create(
        syms: &Arc<HipSymbols>,
        device_id: i32,
        timing_enabled: bool,
    ) -> Result<Self, HipError> {
        syms.ensure_device(device_id)?;
        let flags = if timing_enabled {
            HIP_EVENT_DEFAULT
        } else {
            HIP_EVENT_DISABLE_TIMING
        };
        let mut ev: HipEvent = ptr::null_mut();
        // SAFETY: Valid out-pointer and documented HIP event flag.
        let rc = unsafe { (syms.hip_event_create_with_flags)(&mut ev, flags) };
        syms.check("hipEventCreateWithFlags", rc)?;
        Ok(Self {
            syms: Arc::clone(syms),
            device_id,
            raw: ev,
            timing_enabled,
        })
    }

    #[inline]
    pub(crate) fn device_id(&self) -> i32 {
        self.device_id
    }

    #[inline]
    pub(crate) fn timing_enabled(&self) -> bool {
        self.timing_enabled
    }

    pub(crate) fn record(&self, stream: HipStream) -> Result<(), HipError> {
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `self.raw` and `stream` are valid handles for `self.device_id`.
        let rc = unsafe { (self.syms.hip_event_record)(self.raw, stream) };
        self.syms.check("hipEventRecord", rc)
    }

    pub(crate) fn is_complete(&self) -> Result<bool, HipError> {
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `self.raw` is a valid `hipEvent_t`.
        let rc = unsafe { (self.syms.hip_event_query)(self.raw) };
        if rc == HIP_SUCCESS {
            Ok(true)
        } else if rc == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(HipError::ExecutionFailed {
                message: format!("hipEventQuery failed: {}", self.syms.error_string(rc)),
            })
        }
    }

    pub(crate) fn synchronize(&self) -> Result<(), HipError> {
        self.syms.ensure_device(self.device_id)?;
        if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
            while !self.is_complete()? {
                if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                    break;
                }
            }
        }
        // SAFETY: `self.raw` is a valid `hipEvent_t`.
        let rc = unsafe { (self.syms.hip_event_synchronize)(self.raw) };
        self.syms.check("hipEventSynchronize", rc)
    }

    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, HipError> {
        if !self.timing_enabled || !end.timing_enabled {
            return Err(HipError::InvalidArgument {
                message: "cannot compute elapsed_ms on events created without timing".into(),
            });
        }
        if self.device_id != end.device_id {
            return Err(HipError::InvalidArgument {
                message: "cannot compute elapsed_ms across events from different HIP devices"
                    .into(),
            });
        }
        self.syms.ensure_device(self.device_id)?;
        let mut ms: f32 = 0.0;
        // SAFETY: Both events belong to the same device and have timing enabled.
        let rc = unsafe { (self.syms.hip_event_elapsed_time)(&mut ms, self.raw, end.raw) };
        self.syms.check("hipEventElapsedTime", rc)?;
        Ok(ms)
    }
}

impl Drop for RawEvent {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        // SAFETY: `self.raw` was allocated by `hipEventCreateWithFlags` and uniquely owned here.
        unsafe {
            let _ = (self.syms.hip_event_destroy)(self.raw);
        }
    }
}

// ---- RAII Stream (`hipStream_t`) ----

pub(crate) struct RawStream {
    syms: Arc<HipSymbols>,
    device_id: i32,
    pub(crate) raw: HipStream,
}

// SAFETY: Non-blocking `hipStream_t` handles are thread-safe in HIP runtime.
unsafe impl Send for RawStream {}
unsafe impl Sync for RawStream {}

impl RawStream {
    pub(crate) fn create(syms: &Arc<HipSymbols>, device_id: i32) -> Result<Self, HipError> {
        syms.ensure_device(device_id)?;
        let mut stream: HipStream = ptr::null_mut();
        // SAFETY: Valid out-pointer and `hipStreamNonBlocking`.
        let rc =
            unsafe { (syms.hip_stream_create_with_flags)(&mut stream, HIP_STREAM_NON_BLOCKING) };
        syms.check("hipStreamCreateWithFlags", rc)?;
        Ok(Self {
            syms: Arc::clone(syms),
            device_id,
            raw: stream,
        })
    }

    #[inline]
    pub(crate) fn device_id(&self) -> i32 {
        self.device_id
    }

    pub(crate) fn is_complete(&self) -> Result<bool, HipError> {
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `self.raw` is a valid `hipStream_t`.
        let rc = unsafe { (self.syms.hip_stream_query)(self.raw) };
        if rc == HIP_SUCCESS {
            Ok(true)
        } else if rc == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(HipError::ExecutionFailed {
                message: format!("hipStreamQuery failed: {}", self.syms.error_string(rc)),
            })
        }
    }

    pub(crate) fn synchronize(&self) -> Result<(), HipError> {
        self.syms.ensure_device(self.device_id)?;
        if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
            while !self.is_complete()? {
                if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                    break;
                }
            }
        }
        // SAFETY: `self.raw` is a valid `hipStream_t`.
        let rc = unsafe { (self.syms.hip_stream_synchronize)(self.raw) };
        self.syms.check("hipStreamSynchronize", rc)
    }

    pub(crate) fn wait_event(&self, event: &RawEvent) -> Result<(), HipError> {
        if self.device_id != event.device_id {
            return Err(HipError::InvalidArgument {
                message: "cannot wait on a HipEvent belonging to a different HIP device".into(),
            });
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: Valid stream and event handles; flags must be 0 per HIP spec.
        let rc = unsafe { (self.syms.hip_stream_wait_event)(self.raw, event.raw, 0) };
        self.syms.check("hipStreamWaitEvent", rc)
    }

    pub(crate) fn begin_capture(&self) -> Result<(), HipError> {
        if !self.syms.supports_graphs() {
            return Err(HipError::Unavailable);
        }
        let begin = self
            .syms
            .hip_stream_begin_capture
            .ok_or(HipError::Unavailable)?;
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `self.raw` is a valid non-blocking `hipStream_t` and thread-local capture
        // mode isolates graph capture to the calling host thread.
        let rc = unsafe { begin(self.raw, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        self.syms.check("hipStreamBeginCapture", rc)
    }

    pub(crate) fn end_capture(
        &self,
        captured_kernels: Vec<CapturedKernelMeta>,
    ) -> Result<RawGraph, HipError> {
        let end = self
            .syms
            .hip_stream_end_capture
            .ok_or(HipError::Unavailable)?;
        self.syms.ensure_device(self.device_id)?;
        let mut graph: HipGraphHandle = ptr::null_mut();
        // SAFETY: `self.raw` is actively capturing and `graph` is a valid out-pointer.
        let rc = unsafe { end(self.raw, &mut graph) };
        self.syms.check("hipStreamEndCapture", rc)?;
        if graph.is_null() {
            return Err(HipError::ExecutionFailed {
                message: "hipStreamEndCapture returned a null hipGraph_t".into(),
            });
        }
        Ok(RawGraph::from_captured(
            &self.syms,
            self.device_id,
            graph,
            captured_kernels,
        ))
    }

    pub(crate) fn abort_capture(&self) {
        let Some(end) = self.syms.hip_stream_end_capture else {
            return;
        };
        let _ = self.syms.ensure_device(self.device_id);
        let mut graph: HipGraphHandle = ptr::null_mut();
        // SAFETY: Best-effort termination of an in-progress stream capture on error/unwind.
        let rc = unsafe { end(self.raw, &mut graph) };
        if rc == HIP_SUCCESS
            && !graph.is_null()
            && let Some(destroy) = self.syms.hip_graph_destroy
        {
            // SAFETY: Releases the partial `hipGraph_t` returned by aborted capture.
            unsafe {
                let _ = destroy(graph);
            }
        }
    }

    pub(crate) fn is_capturing(&self) -> Result<bool, HipError> {
        let Some(query) = self.syms.hip_stream_is_capturing else {
            return Err(HipError::Unavailable);
        };
        self.syms.ensure_device(self.device_id)?;
        let mut status: c_int = 0;
        // SAFETY: `self.raw` is a valid `hipStream_t` and `status` is writable.
        let rc = unsafe { query(self.raw, &mut status) };
        self.syms.check("hipStreamIsCapturing", rc)?;
        Ok(status == HIP_STREAM_CAPTURE_STATUS_ACTIVE)
    }

    /// Pre-upload an instantiated executable graph (`hipGraphUpload`) to the GPU on this stream.
    pub(crate) fn upload_graph(&self, exec: &RawGraphExec) -> Result<(), HipError> {
        if self.device_id != exec.device_id {
            return Err(HipError::InvalidArgument {
                message: "cannot upload HipGraphExec on a HipFlight from a different device".into(),
            });
        }
        let Some(upload) = self.syms.hip_graph_upload else {
            // Older HIP runtimes without `hipGraphUpload` upload lazily on first launch.
            return Ok(());
        };
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `exec.raw` and `self.raw` are valid handles bound to `self.device_id`.
        let rc = unsafe { upload(exec.raw, self.raw) };
        self.syms.check("hipGraphUpload", rc)
    }

    /// Launch an instantiated executable graph (`hipGraphExec_t`) asynchronously on this stream.
    ///
    /// # Safety
    /// Caller must ensure every device/pinned buffer and compiled module referenced by the
    /// captured graph remains alive and race-free until this stream completes.
    pub(crate) unsafe fn launch_graph(&self, exec: &RawGraphExec) -> Result<(), HipError> {
        if self.device_id != exec.device_id {
            return Err(HipError::InvalidArgument {
                message: "cannot launch HipGraphExec on a HipFlight from a different device".into(),
            });
        }
        let launch = self.syms.hip_graph_launch.ok_or(HipError::Unavailable)?;
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: `exec.raw` and `self.raw` are valid handles for `self.device_id`; caller
        // guarantees all captured buffer and module lifetimes through stream completion.
        let rc = unsafe { launch(exec.raw, self.raw) };
        self.syms.check("hipGraphLaunch", rc)
    }

    /// Enqueue an asynchronous H2D copy on this stream.
    ///
    /// # Safety
    /// Caller must keep `src` and `dst` alive and unmodified/unaliased until the stream
    /// completes or an event recorded after this copy completes.
    pub(crate) unsafe fn memcpy_h2d_async(
        &self,
        dst: *mut c_void,
        src: *const u8,
        bytes: usize,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: Caller guarantees valid device `dst` and pinned host `src` for `bytes`.
        let rc = unsafe {
            (self.syms.hip_memcpy_async)(
                dst,
                src.cast(),
                bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
                self.raw,
            )
        };
        self.syms.check("hipMemcpyAsync(H2D)", rc)
    }

    /// Enqueue an asynchronous D2H copy on this stream.
    ///
    /// # Safety
    /// Caller must keep `src` and `dst` alive and unaliased until the stream synchronizes.
    pub(crate) unsafe fn memcpy_d2h_async(
        &self,
        dst: *mut u8,
        src: *const c_void,
        bytes: usize,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: Caller guarantees valid pinned host `dst` and device `src` for `bytes`.
        let rc = unsafe {
            (self.syms.hip_memcpy_async)(
                dst.cast(),
                src,
                bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
                self.raw,
            )
        };
        self.syms.check("hipMemcpyAsync(D2H)", rc)
    }

    /// Enqueue an asynchronous D2D copy on this stream.
    ///
    /// # Safety
    /// Caller must keep both device buffers alive and disjoint until stream completion.
    pub(crate) unsafe fn memcpy_d2d_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: Caller guarantees valid device buffers for `bytes`.
        let rc = unsafe {
            (self.syms.hip_memcpy_async)(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, self.raw)
        };
        self.syms.check("hipMemcpyAsync(D2D)", rc)
    }

    /// Enqueue an asynchronous device `hipMemsetAsync` zero fill.
    ///
    /// # Safety
    /// Caller must keep `dst` alive and exclusively accessible until stream completion.
    pub(crate) unsafe fn memset_async(
        &self,
        dst: *mut c_void,
        bytes: usize,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        self.syms.ensure_device(self.device_id)?;
        // SAFETY: Caller guarantees `dst` holds at least `bytes` writable device bytes.
        let rc = unsafe { (self.syms.hip_memset_async)(dst, 0, bytes, self.raw) };
        self.syms.check("hipMemsetAsync", rc)
    }

    /// Enqueue a kernel launch via `hipModuleLaunchKernel`.
    ///
    /// # Safety
    /// Caller must match the kernel ABI, parameter pointers, grid/block dimensions, shared
    /// memory size, and buffer lifetimes until stream completion.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_kernel(
        &self,
        func: &RawFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        self.syms.ensure_device(self.device_id)?;
        let params_ptr = if kernel_params.is_empty() {
            ptr::null_mut()
        } else {
            kernel_params.as_mut_ptr()
        };
        let _guard = func.launch_lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Caller upholds the kernel ABI, grid/block bounds, and live argument storage
        // across this synchronous enqueue call (HIP copies `kernelParams` before returning).
        let rc = unsafe {
            (self.syms.hip_module_launch_kernel)(
                func.raw,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                self.raw,
                params_ptr,
                ptr::null_mut(),
            )
        };
        drop(_guard);
        self.syms.check("hipModuleLaunchKernel", rc)
    }
}

impl Drop for RawStream {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        // SAFETY: `self.raw` was created by `hipStreamCreateWithFlags` and uniquely owned here.
        unsafe {
            let _ = (self.syms.hip_stream_destroy)(self.raw);
        }
    }
}
