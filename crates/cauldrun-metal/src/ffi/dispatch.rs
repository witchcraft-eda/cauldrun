use super::counters::{CounterSampleLease, RawCounterPool};
use super::device::RawDevice;
use super::objc::{
    AutoreleasePool, Id, MTL_BARRIER_SCOPE_BUFFERS, MTL_COMMAND_BUFFER_STATUS_ERROR,
    MTL_DISPATCH_TYPE_CONCURRENT, MTL_DISPATCH_TYPE_SERIAL, Sel, hot_sel, msg_id, msg_usize,
    msg_void, nserror_description, objc_msgSend, query_gpu_timestamps, responds_to_selector,
    wait_command_buffer_cooperative,
};
use super::resources::{RawEvent, RawFlight, RawSharedEvent, RawTiming};
use crate::{MetalDispatchSpec, MetalError, MetalIndirectDispatchSpec, MetalQueueKind, MtlSize};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

static SUPPORTS_MEMORY_BARRIER: OnceLock<bool> = OnceLock::new();
static SUPPORTS_DISPATCH_TYPE: OnceLock<bool> = OnceLock::new();
static SUPPORTS_EVENTS: OnceLock<bool> = OnceLock::new();

/// Create a compute command encoder on `cmd`, attaching `counter_lease` if present.
///
/// # Safety
/// Caller holds an active [`AutoreleasePool`] and supplies a valid uncommitted `MTLCommandBuffer`.
pub(super) unsafe fn open_compute_encoder(
    cmd: Id,
    concurrent: bool,
    counter_lease: Option<&CounterSampleLease>,
) -> Result<Id, MetalError> {
    let s = hot_sel();

    if let Some(lease) = counter_lease {
        // SAFETY: Caller holds an active autorelease pool and valid command buffer.
        let enc = unsafe { lease.create_compute_encoder(cmd, concurrent) };
        if !enc.is_null() {
            return Ok(enc);
        }
    }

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
            // SAFETY: Allocates serial compute encoder within caller's autorelease pool.
            unsafe { msg_id(cmd, s.compute_encoder) }
        }
    } else {
        let _ = MTL_DISPATCH_TYPE_SERIAL;
        // SAFETY: Allocates serial compute encoder within caller's autorelease pool.
        unsafe { msg_id(cmd, s.compute_encoder) }
    };

    if enc.is_null() {
        return Err(MetalError::ExecutionFailed {
            message: "failed to create MTLComputeCommandEncoder".into(),
        });
    }

    Ok(enc)
}

/// Emit `memoryBarrierWithScope:MTLBarrierScopeBuffers` on `enc` if supported.
///
/// # Safety
/// `enc` must be a valid active `MTLComputeCommandEncoder`.
#[inline]
pub(super) unsafe fn encode_buffer_memory_barrier(enc: Id) {
    let sel_barrier = hot_sel().barrier;
    let has_memory_barrier = *SUPPORTS_MEMORY_BARRIER.get_or_init(|| {
        // SAFETY: Probes optional `memoryBarrierWithScope:` selector once per process.
        unsafe { responds_to_selector(enc, sel_barrier) }
    });

    if has_memory_barrier {
        // SAFETY: `-[MTLComputeCommandEncoder memoryBarrierWithScope:]` takes `(Id, Sel, usize)`.
        let fn_barrier: unsafe extern "C" fn(Id, Sel, usize) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { fn_barrier(enc, sel_barrier, MTL_BARRIER_SCOPE_BUFFERS) };
    }
}

/// Encode `passes` repeated `iterations` times into one serial or concurrent
/// `MTLComputeCommandEncoder` on `cmd` (inserting a GPU buffer memory barrier between iterations)
/// and call `endEncoding`.
///
/// # Safety
/// Caller guarantees valid `cmd` (`MTLCommandBuffer`), active [`AutoreleasePool`], shader ABI,
/// bounds, alignment, non-zero grid/threadgroup dimensions, and buffer lifetimes covering GPU
/// execution.
unsafe fn encode_passes_into_cmd(
    cmd: Id,
    passes: &[MetalDispatchSpec<'_>],
    iterations: usize,
    concurrent: bool,
    counter_lease: Option<&CounterSampleLease>,
) -> Result<(), MetalError> {
    let s = hot_sel();
    // SAFETY: Transmutes `objc_msgSend` to each exact non-variadic Objective-C method signature.
    let (fn_set_pso, fn_set_buf, fn_set_bytes, fn_set_tgmem, fn_dispatch) = unsafe {
        let fn_set_pso: unsafe extern "C" fn(Id, Sel, Id) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_tgmem: unsafe extern "C" fn(Id, Sel, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
            std::mem::transmute(objc_msgSend as *const ());

        (
            fn_set_pso,
            fn_set_buf,
            fn_set_bytes,
            fn_set_tgmem,
            fn_dispatch,
        )
    };

    // SAFETY: Caller holds an active autorelease pool and valid command buffer.
    let enc = unsafe { open_compute_encoder(cmd, concurrent, counter_lease)? };
    let mut last_pso: Id = std::ptr::null_mut();

    for iter in 0..iterations {
        if iter > 0 {
            // SAFETY: `enc` is an active compute encoder.
            unsafe { encode_buffer_memory_barrier(enc) };
        }

        for pass in passes {
            let pso_raw = pass.pipeline.raw_pipeline().raw;

            // SAFETY: Caller guarantees valid pipeline, buffer/bytes/threadgroup bindings,
            // and non-zero dispatch dimensions.
            unsafe {
                if pass.memory_barrier {
                    encode_buffer_memory_barrier(enc);
                }

                if pso_raw != last_pso {
                    fn_set_pso(enc, s.set_pso, pso_raw);
                    last_pso = pso_raw;
                }

                for b in pass.buffers {
                    fn_set_buf(enc, s.set_buf, b.buffer.raw_buffer().raw, b.offset, b.index);
                }

                for c in pass.bytes {
                    fn_set_bytes(
                        enc,
                        s.set_bytes,
                        c.bytes.as_ptr().cast(),
                        c.bytes.len(),
                        c.index,
                    );
                }

                for &(idx, len) in pass.threadgroup_mem {
                    fn_set_tgmem(enc, s.set_tgmem, len, idx);
                }

                let disp_sel = if pass.dispatch_by_threadgroups {
                    s.disp_groups
                } else {
                    s.disp_threads
                };
                fn_dispatch(enc, disp_sel, pass.grid, pass.threadgroup);
            }
        }
    }

    if let Some(lease) = counter_lease {
        // SAFETY: `enc` is still open before `endEncoding`.
        unsafe { lease.finish_compute_encoder(enc) };
    }

    // SAFETY: Finalizes compute encoder before command buffer commit.
    unsafe { msg_void(enc, s.end_encoding) };
    Ok(())
}

/// Encode GPU-driven indirect dispatch passes (`dispatchThreadgroupsWithIndirectBuffer:`) into
/// one serial `MTLComputeCommandEncoder` on `cmd`.
///
/// # Safety
/// Caller guarantees valid `cmd`, active [`AutoreleasePool`], valid indirect buffers and offsets,
/// shader ABI, and buffer lifetimes covering GPU execution.
unsafe fn encode_indirect_passes_into_cmd(
    cmd: Id,
    passes: &[MetalIndirectDispatchSpec<'_>],
    counter_lease: Option<&CounterSampleLease>,
) -> Result<(), MetalError> {
    let s = hot_sel();
    // SAFETY: Transmutes `objc_msgSend` to each exact non-variadic Objective-C method signature.
    let (fn_set_pso, fn_set_buf, fn_set_bytes, fn_set_tgmem, fn_disp_indirect) = unsafe {
        let fn_set_pso: unsafe extern "C" fn(Id, Sel, Id) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_set_tgmem: unsafe extern "C" fn(Id, Sel, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        let fn_disp_indirect: unsafe extern "C" fn(Id, Sel, Id, usize, MtlSize) =
            std::mem::transmute(objc_msgSend as *const ());

        (
            fn_set_pso,
            fn_set_buf,
            fn_set_bytes,
            fn_set_tgmem,
            fn_disp_indirect,
        )
    };

    // SAFETY: Caller holds an active autorelease pool and valid command buffer.
    let enc = unsafe { open_compute_encoder(cmd, false, counter_lease)? };
    let mut last_pso: Id = std::ptr::null_mut();

    for pass in passes {
        let pso_raw = pass.pipeline.raw_pipeline().raw;

        // SAFETY: Caller validated indirect buffer offset/bounds, threadgroup size, and bindings.
        unsafe {
            if pass.memory_barrier {
                encode_buffer_memory_barrier(enc);
            }

            if pso_raw != last_pso {
                fn_set_pso(enc, s.set_pso, pso_raw);
                last_pso = pso_raw;
            }

            for b in pass.buffers {
                fn_set_buf(enc, s.set_buf, b.buffer.raw_buffer().raw, b.offset, b.index);
            }

            for c in pass.bytes {
                fn_set_bytes(
                    enc,
                    s.set_bytes,
                    c.bytes.as_ptr().cast(),
                    c.bytes.len(),
                    c.index,
                );
            }

            for &(idx, len) in pass.threadgroup_mem {
                fn_set_tgmem(enc, s.set_tgmem, len, idx);
            }

            fn_disp_indirect(
                enc,
                s.disp_groups_indirect,
                pass.indirect_buffer.raw_buffer().raw,
                pass.indirect_buffer_offset,
                pass.threadgroup,
            );
        }
    }

    if let Some(lease) = counter_lease {
        // SAFETY: `enc` is still open before `endEncoding`.
        unsafe { lease.finish_compute_encoder(enc) };
    }

    // SAFETY: Finalizes compute encoder before command buffer commit.
    unsafe { msg_void(enc, s.end_encoding) };
    Ok(())
}

impl RawDevice {
    pub(crate) fn dispatch_empty_noop_on_queue(
        &self,
        queue_kind: MetalQueueKind,
    ) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let t0 = Instant::now();

        // SAFETY: `commandBufferWithUnretainedReferences` returns an autoreleased `MTLCommandBuffer`.
        let cmd = unsafe { msg_id(self.queue_for(queue_kind), s.cmd_buf_unretained) };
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
            // SAFETY: `cmd` completed with error status inside active `_pool`.
            let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        // SAFETY: `cmd` completed inside active `_pool`.
        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            gpu_counter_ns: None,
            wall_elapsed_us,
        })
    }

    /// Encode `passes` repeated `iterations` times into a single serial or concurrent
    /// `MTLComputeCommandEncoder` + `MTLCommandBuffer` on `queue_kind` and synchronously wait
    /// for completion, returning hardware counter/timestamp and wall-clock timings.
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, race-free concurrent accesses, and exclusive access to written buffers until
    /// return.
    pub(crate) unsafe fn encode_and_wait_passes_repeat_on_queue(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        iterations: usize,
        queue_kind: MetalQueueKind,
        concurrent: bool,
    ) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let t0 = Instant::now();

        // SAFETY: Allocates an autoreleased command buffer on the selected dedicated queue.
        let cmd = unsafe { msg_id(self.queue_for(queue_kind), s.cmd_buf_unretained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer".into(),
            });
        }

        let counter_lease = self
            .counter_pool
            .as_ref()
            .and_then(RawCounterPool::try_acquire);

        // SAFETY: Caller verified dispatch contracts for all passes.
        unsafe {
            encode_passes_into_cmd(cmd, passes, iterations, concurrent, counter_lease.as_ref())?
        };

        // SAFETY: Commits command buffer and waits until GPU completes.
        let status = unsafe {
            msg_void(cmd, s.commit);
            wait_command_buffer_cooperative(cmd);
            msg_usize(cmd, s.status)
        };
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            drop(counter_lease);
            // SAFETY: `cmd` completed with error status inside active `_pool`.
            let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        // SAFETY: Command buffer finished and `_pool` is active.
        let gpu_counter_ns = counter_lease
            .as_ref()
            .and_then(|lease| unsafe { lease.resolve_ns() });
        drop(counter_lease);

        // SAFETY: `cmd` completed inside active `_pool`.
        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            gpu_counter_ns,
            wall_elapsed_us,
        })
    }

    /// Encode `passes` into a single serial or concurrent `MTLComputeCommandEncoder` +
    /// `MTLCommandBuffer` on `queue_kind` and synchronously wait for completion.
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, race-free concurrent accesses, and exclusive access to written buffers until
    /// return.
    pub(crate) unsafe fn encode_and_wait_passes_on_queue(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
        concurrent: bool,
    ) -> Result<RawTiming, MetalError> {
        // SAFETY: Caller verified dispatch contracts for all passes.
        unsafe { self.encode_and_wait_passes_repeat_on_queue(passes, 1, queue_kind, concurrent) }
    }

    /// Encode GPU-driven indirect dispatch passes (`dispatchThreadgroupsWithIndirectBuffer:`)
    /// into one serial `MTLComputeCommandEncoder` on `queue_kind` and wait for completion.
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, indirect argument buffer layout/bounds, threadgroup
    /// dimensions, and exclusive access to written buffers until return.
    pub(crate) unsafe fn encode_and_wait_indirect_passes_on_queue(
        &self,
        passes: &[MetalIndirectDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
    ) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let t0 = Instant::now();

        // SAFETY: Allocates an autoreleased command buffer on the selected dedicated queue.
        let cmd = unsafe { msg_id(self.queue_for(queue_kind), s.cmd_buf_unretained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer for indirect dispatch".into(),
            });
        }

        let counter_lease = self
            .counter_pool
            .as_ref()
            .and_then(RawCounterPool::try_acquire);

        // SAFETY: Caller validated indirect dispatch specs and resource lifetimes.
        unsafe { encode_indirect_passes_into_cmd(cmd, passes, counter_lease.as_ref())? };

        // SAFETY: Commits command buffer and waits cooperatively until GPU completes.
        let status = unsafe {
            msg_void(cmd, s.commit);
            wait_command_buffer_cooperative(cmd);
            msg_usize(cmd, s.status)
        };
        let wall_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            drop(counter_lease);
            // SAFETY: `cmd` completed with error status inside active `_pool`.
            let message = unsafe { nserror_description(msg_id(cmd, s.error)) };
            return Err(MetalError::ExecutionFailed { message });
        }

        // SAFETY: Command buffer finished and `_pool` is active.
        let gpu_counter_ns = counter_lease
            .as_ref()
            .and_then(|lease| unsafe { lease.resolve_ns() });
        drop(counter_lease);

        // SAFETY: `cmd` completed inside active `_pool`.
        let (gpu_start_s, gpu_end_s) = unsafe { query_gpu_timestamps(cmd) };

        Ok(RawTiming {
            gpu_start_s,
            gpu_end_s,
            gpu_counter_ns,
            wall_elapsed_us,
        })
    }

    /// Encode optional `RawEvent` wait/signal around `passes` on `queue_kind`.
    ///
    /// # Safety
    /// Same safety invariants as [`Self::encode_and_commit_async_with_raw_events`].
    pub(crate) unsafe fn encode_and_commit_async_with_events(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
        wait_event: Option<(&RawEvent, u64)>,
        signal_event: Option<(&RawEvent, u64)>,
        concurrent: bool,
    ) -> Result<RawFlight, MetalError> {
        // SAFETY: Both `RawEvent` handles are live `id<MTLEvent>` objects.
        unsafe {
            self.encode_and_commit_async_with_raw_events(
                passes,
                queue_kind,
                wait_event.map(|(ev, val)| (ev.raw, val)),
                signal_event.map(|(ev, val)| (ev.raw, val)),
                concurrent,
            )
        }
    }

    /// Encode optional `RawSharedEvent` wait/signal around `passes` on `queue_kind`.
    ///
    /// # Safety
    /// Same safety invariants as [`Self::encode_and_commit_async_with_raw_events`].
    pub(crate) unsafe fn encode_and_commit_async_with_shared_events(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
        wait_event: Option<(&RawSharedEvent, u64)>,
        signal_event: Option<(&RawSharedEvent, u64)>,
        concurrent: bool,
    ) -> Result<RawFlight, MetalError> {
        // SAFETY: `MTLSharedEvent` conforms to `MTLEvent` and both handles are live.
        unsafe {
            self.encode_and_commit_async_with_raw_events(
                passes,
                queue_kind,
                wait_event.map(|(ev, val)| (ev.raw, val)),
                signal_event.map(|(ev, val)| (ev.raw, val)),
                concurrent,
            )
        }
    }

    /// Encode optional `encodeWaitForEvent:value:`, `passes` (serial or concurrent encoder),
    /// and optional `encodeSignalEvent:value:` into one retained `MTLCommandBuffer` on
    /// `queue_kind`, commit immediately without blocking, and return a [`RawFlight`].
    ///
    /// Accepts either `id<MTLEvent>` or `id<MTLSharedEvent>` handles (`MTLSharedEvent` conforms
    /// to `MTLEvent`).
    ///
    /// # Safety
    /// Caller must uphold the shader ABI, buffer bounds, alignment, non-zero grid/threadgroup
    /// dimensions, event ordering (avoiding GPU deadlocks), valid event object pointers, and
    /// exclusive access to written buffers until the returned [`RawFlight`] finishes waiting.
    pub(crate) unsafe fn encode_and_commit_async_with_raw_events(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        queue_kind: MetalQueueKind,
        wait_event: Option<(Id, u64)>,
        signal_event: Option<(Id, u64)>,
        concurrent: bool,
    ) -> Result<RawFlight, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let submitted_at = Instant::now();

        // SAFETY: `-[MTLCommandQueue commandBuffer]` returns an autoreleased `MTLCommandBuffer`
        // with retained references to bound buffers, events, and pipelines.
        let cmd = unsafe { msg_id(self.queue_for(queue_kind), s.cmd_buf_retained) };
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
        if let Some((ev_raw, val)) = wait_event {
            let fn_wait: unsafe extern "C" fn(Id, Sel, Id, u64) =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            unsafe { fn_wait(cmd, s.encode_wait_for_event, ev_raw, val) };
        }

        let counter_lease = if passes.is_empty() {
            None
        } else {
            let lease = self
                .counter_pool
                .as_ref()
                .and_then(RawCounterPool::try_acquire);
            // SAFETY: Caller verified dispatch contracts for all passes.
            unsafe { encode_passes_into_cmd(cmd, passes, 1, concurrent, lease.as_ref())? };
            lease
        };

        // SAFETY: `encodeSignalEvent:value:` is encoded AFTER `endEncoding` and BEFORE `commit`.
        if let Some((ev_raw, val)) = signal_event {
            let fn_sig: unsafe extern "C" fn(Id, Sel, Id, u64) =
                unsafe { std::mem::transmute(objc_msgSend as *const ()) };
            unsafe { fn_sig(cmd, s.encode_signal_event, ev_raw, val) };
        }

        // SAFETY: Retain `+1` before committing so `cmd` outlives `_pool`.
        let retained = unsafe { msg_id(cmd, s.retain) };
        unsafe { msg_void(retained, s.commit) };

        Ok(RawFlight {
            cmd: retained,
            submitted_at,
            counter_lease,
            waited: false,
        })
    }
}
