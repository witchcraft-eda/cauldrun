use super::device::RawDevice;
use super::objc::{
    AutoreleasePool, Id, MTL_BARRIER_SCOPE_BUFFERS, MTL_COMMAND_BUFFER_STATUS_ERROR,
    MTL_DISPATCH_TYPE_CONCURRENT, MTL_DISPATCH_TYPE_SERIAL, Sel, hot_sel, msg_id, msg_usize,
    msg_void, nserror_description, objc_msgSend, query_gpu_timestamps, responds_to_selector,
    wait_command_buffer_cooperative,
};
use super::resources::{RawEvent, RawFlight, RawTiming};
use crate::{MetalDispatchSpec, MetalError, MtlSize};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

static SUPPORTS_MEMORY_BARRIER: OnceLock<bool> = OnceLock::new();
static SUPPORTS_DISPATCH_TYPE: OnceLock<bool> = OnceLock::new();
static SUPPORTS_EVENTS: OnceLock<bool> = OnceLock::new();

/// Encode `passes` into one serial or concurrent `MTLComputeCommandEncoder` on `cmd` and call
/// `endEncoding`.
///
/// # Safety
/// Caller guarantees valid `cmd` (`MTLCommandBuffer`), shader ABI, bounds, alignment,
/// non-zero grid/threadgroup dimensions, and buffer lifetimes covering GPU execution.
unsafe fn encode_passes_into_cmd(
    cmd: Id,
    passes: &[MetalDispatchSpec<'_>],
    concurrent: bool,
) -> Result<(), MetalError> {
    // SAFETY: Look up `MTLComputeCommandEncoder` selectors and transmute `objc_msgSend`
    // to each exact non-variadic Objective-C method signature.
    let s = hot_sel();
    let (
        sel_set_pso,
        sel_set_buf,
        sel_set_bytes,
        sel_set_tgmem,
        sel_barrier,
        sel_disp_threads,
        sel_disp_groups,
        sel_end,
        fn_set_pso,
        fn_set_buf,
        fn_set_bytes,
        fn_set_tgmem,
        fn_barrier,
        fn_dispatch,
    ) = unsafe {
        let fn_set_pso: unsafe extern "C" fn(Id, Sel, Id) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_tgmem: unsafe extern "C" fn(Id, Sel, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_barrier: unsafe extern "C" fn(Id, Sel, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
            std::mem::transmute(objc_msgSend as *const ());

        (
            s.set_pso,
            s.set_buf,
            s.set_bytes,
            s.set_tgmem,
            s.barrier,
            s.disp_threads,
            s.disp_groups,
            s.end_encoding,
            fn_set_pso,
            fn_set_buf,
            fn_set_bytes,
            fn_set_tgmem,
            fn_barrier,
            fn_dispatch,
        )
    };

    // Encode all passes into ONE serial or concurrent `MTLComputeCommandEncoder`.
    let enc = if concurrent {
        let has_disp_type = *SUPPORTS_DISPATCH_TYPE.get_or_init(|| {
            // SAFETY: Probes optional `computeCommandEncoderWithDispatchType:` selector once.
            unsafe { responds_to_selector(cmd, s.compute_encoder_with_dispatch_type) }
        });

        if has_disp_type {
            // SAFETY: `computeCommandEncoderWithDispatchType:` takes `(Id, Sel, usize) -> Id`.
            let fn_enc: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            unsafe {
                fn_enc(
                    cmd,
                    s.compute_encoder_with_dispatch_type,
                    MTL_DISPATCH_TYPE_CONCURRENT,
                )
            }
        } else {
            unsafe { msg_id(cmd, s.compute_encoder) }
        }
    } else {
        let _ = MTL_DISPATCH_TYPE_SERIAL;
        unsafe { msg_id(cmd, s.compute_encoder) }
    };

    if enc.is_null() {
        return Err(MetalError::ExecutionFailed {
            message: "failed to create MTLComputeCommandEncoder".into(),
        });
    }

    let mut last_pso: Id = std::ptr::null_mut();

    for pass in passes {
        let pso_raw = pass.pipeline.raw_pipeline().raw;

        // SAFETY: Caller guarantees valid pipeline, buffer/bytes/threadgroup bindings,
        // and non-zero dispatch dimensions.
        unsafe {
            if pass.memory_barrier {
                let has_memory_barrier = *SUPPORTS_MEMORY_BARRIER.get_or_init(|| {
                    // SAFETY: Probes optional `memoryBarrierWithScope:` selector once per process.
                    responds_to_selector(enc, sel_barrier)
                });
                if has_memory_barrier {
                    fn_barrier(enc, sel_barrier, MTL_BARRIER_SCOPE_BUFFERS);
                }
            }

            if pso_raw != last_pso {
                fn_set_pso(enc, sel_set_pso, pso_raw);
                last_pso = pso_raw;
            }

            for b in pass.buffers {
                fn_set_buf(
                    enc,
                    sel_set_buf,
                    b.buffer.raw_buffer().raw,
                    b.offset,
                    b.index,
                );
            }

            for c in pass.bytes {
                fn_set_bytes(
                    enc,
                    sel_set_bytes,
                    c.bytes.as_ptr().cast(),
                    c.bytes.len(),
                    c.index,
                );
            }

            for &(idx, len) in pass.threadgroup_mem {
                fn_set_tgmem(enc, sel_set_tgmem, len, idx);
            }

            let disp_sel = if pass.dispatch_by_threadgroups {
                sel_disp_groups
            } else {
                sel_disp_threads
            };
            fn_dispatch(enc, disp_sel, pass.grid, pass.threadgroup);
        }
    }

    // SAFETY: Finalizes compute encoder before command buffer commit.
    unsafe { msg_void(enc, sel_end) };
    Ok(())
}

impl RawDevice {
    pub(crate) fn dispatch_empty_noop(&self) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let t0 = Instant::now();

        // SAFETY: `commandBufferWithUnretainedReferences` returns an autoreleased `MTLCommandBuffer`.
        let cmd = unsafe { msg_id(self.queue, s.cmd_buf_unretained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer".into(),
            });
        }

        // SAFETY: Commits empty command buffer and blocks until GPU completion.
        let status = unsafe {
            msg_void(cmd, s.commit);
            wait_command_buffer_cooperative(cmd);
            msg_usize(cmd, s.status)
        };
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            wall_elapsed_us,
        })
    }

    /// Encode `passes` into a single serial `MTLComputeCommandEncoder` + `MTLCommandBuffer`
    /// and synchronously wait for completion, returning hardware GPU and wall-clock timings.
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, and exclusive access to written buffers until return.
    pub(crate) unsafe fn encode_and_wait_passes(
        &self,
        passes: &[MetalDispatchSpec<'_>],
    ) -> Result<RawTiming, MetalError> {
        // SAFETY: Caller verified dispatch contracts for all passes.
        unsafe { self.encode_and_wait_passes_with_type(passes, false) }
    }

    /// Encode `passes` into a single serial or concurrent (`MTLDispatchTypeConcurrent`)
    /// `MTLComputeCommandEncoder` + `MTLCommandBuffer` and synchronously wait for completion.
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, race-free concurrent accesses (using `memory_barrier` between dependent passes),
    /// and exclusive access to written buffers until return.
    pub(crate) unsafe fn encode_and_wait_passes_with_type(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        concurrent: bool,
    ) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let t0 = Instant::now();

        // SAFETY: Allocates an autoreleased command buffer within `_pool`.
        let cmd = unsafe { msg_id(self.queue, s.cmd_buf_unretained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer".into(),
            });
        }

        // SAFETY: Caller verified dispatch contracts for all passes.
        unsafe { encode_passes_into_cmd(cmd, passes, concurrent)? };

        // SAFETY: Commits command buffer and waits until GPU completes.
        let status = unsafe {
            msg_void(cmd, s.commit);
            wait_command_buffer_cooperative(cmd);
            msg_usize(cmd, s.status)
        };
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            wall_elapsed_us,
        })
    }

    /// Encode `passes` into one retained `MTLCommandBuffer`, commit immediately without
    /// blocking, and return a [`RawFlight`] completion handle.
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, and exclusive access to written buffers until the returned [`RawFlight`]
    /// finishes waiting.
    pub(crate) unsafe fn encode_and_commit_async(
        &self,
        passes: &[MetalDispatchSpec<'_>],
    ) -> Result<RawFlight, MetalError> {
        // SAFETY: Caller verified dispatch contracts for all passes.
        unsafe { self.encode_and_commit_async_with_events(passes, None, None, false) }
    }

    /// Encode optional `encodeWaitForEvent:value:`, `passes` (serial or concurrent encoder),
    /// and optional `encodeSignalEvent:value:` into one retained `MTLCommandBuffer`, commit
    /// immediately without blocking, and return a [`RawFlight`].
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, event ordering (avoiding GPU deadlocks), and exclusive access to written
    /// buffers until the returned [`RawFlight`] finishes waiting.
    pub(crate) unsafe fn encode_and_commit_async_with_events(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        wait_event: Option<(&RawEvent, u64)>,
        signal_event: Option<(&RawEvent, u64)>,
        concurrent: bool,
    ) -> Result<RawFlight, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let submitted_at = Instant::now();

        // SAFETY: `-[MTLCommandQueue commandBuffer]` returns an autoreleased `MTLCommandBuffer`
        // with retained references to bound buffers, events, and pipelines.
        let cmd = unsafe { msg_id(self.queue, s.cmd_buf_retained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer".into(),
            });
        }

        if wait_event.is_some() || signal_event.is_some() {
            let has_events = *SUPPORTS_EVENTS.get_or_init(|| {
                // SAFETY: Probes optional `encodeWaitForEvent:value:` and `encodeSignalEvent:value:`.
                unsafe {
                    responds_to_selector(cmd, s.encode_wait_for_event)
                        && responds_to_selector(cmd, s.encode_signal_event)
                }
            });
            if !has_events {
                return Err(MetalError::Unavailable);
            }
        }

        // SAFETY: `encodeWaitForEvent:value:` is encoded BEFORE opening any compute encoder.
        if let Some((ev, val)) = wait_event {
            let fn_wait: unsafe extern "C" fn(Id, Sel, Id, u64) =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            unsafe { fn_wait(cmd, s.encode_wait_for_event, ev.raw, val) };
        }

        if !passes.is_empty() {
            // SAFETY: Caller verified dispatch contracts for all passes.
            unsafe { encode_passes_into_cmd(cmd, passes, concurrent)? };
        }

        // SAFETY: `encodeSignalEvent:value:` is encoded AFTER `endEncoding` and BEFORE `commit`.
        if let Some((ev, val)) = signal_event {
            let fn_sig: unsafe extern "C" fn(Id, Sel, Id, u64) =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            unsafe { fn_sig(cmd, s.encode_signal_event, ev.raw, val) };
        }

        // SAFETY: Retain `+1` before committing so `cmd` outlives `_pool`.
        let retained = unsafe { msg_id(cmd, s.retain) };
        unsafe { msg_void(retained, s.commit) };

        Ok(RawFlight {
            cmd: retained,
            submitted_at,
            waited: false,
        })
    }
}
