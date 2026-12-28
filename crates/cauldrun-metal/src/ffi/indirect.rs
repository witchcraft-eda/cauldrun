use super::device::RawDevice;
use super::objc::{
    AutoreleasePool, Class, Id, MTL_COMMAND_BUFFER_STATUS_ERROR,
    MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH,
    MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH_THREADS, MTL_RESOURCE_STORAGE_MODE_SHARED,
    MTL_RESOURCE_USAGE_READ_WRITE, NsRange, OwnedId, Sel, hot_sel, msg_id, msg_usize, msg_void,
    nserror_description, objc_getClass, objc_msgSend, query_gpu_timestamps, responds_to_selector,
    sel, wait_command_buffer_cooperative,
};
use super::resources::{RawFlight, RawIndirectGraph, RawTiming};
use crate::{MetalDispatchSpec, MetalError, MtlSize};
use std::sync::OnceLock;
use std::time::Instant;

/// Cached Objective-C class and selectors for hardware `MTLIndirectCommandBuffer` construction,
/// avoiding repeated `sel_registerName` and `objc_getClass` lookups on graph preparation.
struct IcbSelectors {
    desc_cls: Class,
    alloc: Sel,
    init: Sel,
    set_command_types: Sel,
    set_inherit_pipeline_state: Sel,
    set_inherit_buffers: Sel,
    set_max_kernel_buffer_bind_count: Sel,
    set_max_kernel_threadgroup_memory_bind_count: Sel,
    new_icb: Sel,
    cmd_at_index: Sel,
    set_kernel_buffer: Sel,
    set_barrier: Sel,
    disp_groups: Sel,
    disp_threads: Sel,
}

// SAFETY: Objective-C `Class` and `SEL` pointers are immutable process-wide interned pointers.
unsafe impl Send for IcbSelectors {}
unsafe impl Sync for IcbSelectors {}

static ICB_SEL: OnceLock<IcbSelectors> = OnceLock::new();

#[inline]
fn icb_sel() -> &'static IcbSelectors {
    ICB_SEL.get_or_init(|| {
        // SAFETY: Every literal is a static NUL-terminated ASCII Objective-C class/selector.
        unsafe {
            IcbSelectors {
                desc_cls: objc_getClass(c"MTLIndirectCommandBufferDescriptor".as_ptr()),
                alloc: sel(b"alloc\0"),
                init: sel(b"init\0"),
                set_command_types: sel(b"setCommandTypes:\0"),
                set_inherit_pipeline_state: sel(b"setInheritPipelineState:\0"),
                set_inherit_buffers: sel(b"setInheritBuffers:\0"),
                set_max_kernel_buffer_bind_count: sel(b"setMaxKernelBufferBindCount:\0"),
                set_max_kernel_threadgroup_memory_bind_count: sel(
                    b"setMaxKernelThreadgroupMemoryBindCount:\0",
                ),
                new_icb: sel(b"newIndirectCommandBufferWithDescriptor:maxCommandCount:options:\0"),
                cmd_at_index: sel(b"indirectComputeCommandAtIndex:\0"),
                set_kernel_buffer: sel(b"setKernelBuffer:offset:atIndex:\0"),
                set_barrier: sel(b"setBarrier\0"),
                disp_groups: sel(b"concurrentDispatchThreadgroups:threadsPerThreadgroup:\0"),
                disp_threads: sel(b"concurrentDispatchThreads:threadsPerThreadgroup:\0"),
            }
        }
    })
}

static SUPPORTS_NEW_ICB: OnceLock<bool> = OnceLock::new();
static SUPPORTS_MAX_KBUF_BIND: OnceLock<bool> = OnceLock::new();
static SUPPORTS_MAX_TGMEM_BIND: OnceLock<bool> = OnceLock::new();
static SUPPORTS_CMD_AT_INDEX: OnceLock<bool> = OnceLock::new();
static SUPPORTS_OPTIMIZE_ICB: OnceLock<bool> = OnceLock::new();

impl RawDevice {
    /// Attempt to build a pre-encoded `MTLIndirectCommandBuffer` graph for `passes`.
    ///
    /// Returns `Some(RawIndirectGraph)` when the device and every pass support Metal compute
    /// ICBs (non-empty `passes`, no inline `setBytes`, and all pipelines compiled with
    /// `supportIndirectCommandBuffers = YES`), or `None` so callers fall back cleanly to
    /// direct serial command encoding.
    ///
    /// # Safety
    /// Every pipeline and `SharedMetalBuffer` referenced by `passes` must remain alive and
    /// uphold race-free exclusive output access across every subsequent replay of the returned
    /// graph.
    pub(crate) unsafe fn try_build_indirect_graph(
        &self,
        passes: &[MetalDispatchSpec<'_>],
    ) -> Option<RawIndirectGraph> {
        if passes.is_empty() {
            return None;
        }

        let mut cmd_types: usize = 0;
        let mut max_buf_bind: usize = 0;
        let mut max_tgmem_bind: usize = 0;
        let mut used_buffers: Vec<Id> = Vec::new();

        for pass in passes {
            if !pass.bytes.is_empty()
                || !pass
                    .pipeline
                    .raw_pipeline()
                    .supports_indirect_command_buffers
            {
                return None;
            }

            cmd_types |= if pass.dispatch_by_threadgroups {
                MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH
            } else {
                MTL_INDIRECT_COMMAND_TYPE_CONCURRENT_DISPATCH_THREADS
            };

            for b in pass.buffers {
                max_buf_bind = max_buf_bind.max(b.index + 1);
                let raw_buf = b.buffer.raw_buffer().raw;
                if !used_buffers.contains(&raw_buf) {
                    used_buffers.push(raw_buf);
                }
            }

            for &(idx, _) in pass.threadgroup_mem {
                max_tgmem_bind = max_tgmem_bind.max(idx + 1);
            }
        }

        let _pool = AutoreleasePool::push();
        let icb_s = icb_sel();
        let desc_cls = icb_s.desc_cls;

        let supported = !desc_cls.is_null()
            && *SUPPORTS_NEW_ICB.get_or_init(|| {
                // SAFETY: Probes optional device ICB factory selector once per process.
                unsafe { responds_to_selector(self.device, icb_s.new_icb) }
            });
        if !supported {
            return None;
        }

        // SAFETY: Allocates descriptor, creates `MTLIndirectCommandBuffer`, and pre-encodes
        // each pass into its indexed `MTLIndirectComputeCommand`.
        let icb = unsafe {
            let allocd = msg_id(desc_cls, icb_s.alloc);
            let desc = OwnedId(if allocd.is_null() {
                std::ptr::null_mut()
            } else {
                msg_id(allocd, icb_s.init)
            });
            if desc.as_raw().is_null() {
                return None;
            }

            let fn_set_usize: unsafe extern "C" fn(Id, Sel, usize) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_new_icb: unsafe extern "C" fn(Id, Sel, Id, usize, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const ());

            fn_set_usize(desc.as_raw(), icb_s.set_command_types, cmd_types);
            fn_set_bool(desc.as_raw(), icb_s.set_inherit_pipeline_state, 0);
            fn_set_bool(desc.as_raw(), icb_s.set_inherit_buffers, 0);

            let has_max_kbuf = *SUPPORTS_MAX_KBUF_BIND.get_or_init(|| {
                responds_to_selector(desc.as_raw(), icb_s.set_max_kernel_buffer_bind_count)
            });
            if has_max_kbuf {
                fn_set_usize(
                    desc.as_raw(),
                    icb_s.set_max_kernel_buffer_bind_count,
                    max_buf_bind.clamp(1, 31),
                );
            }

            if max_tgmem_bind > 0 {
                let has_max_tg = *SUPPORTS_MAX_TGMEM_BIND.get_or_init(|| {
                    responds_to_selector(
                        desc.as_raw(),
                        icb_s.set_max_kernel_threadgroup_memory_bind_count,
                    )
                });
                if has_max_tg {
                    fn_set_usize(
                        desc.as_raw(),
                        icb_s.set_max_kernel_threadgroup_memory_bind_count,
                        max_tgmem_bind.min(31),
                    );
                }
            }

            let raw_icb = fn_new_icb(
                self.device,
                icb_s.new_icb,
                desc.as_raw(),
                passes.len(),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            );
            if raw_icb.is_null() {
                return None;
            }

            OwnedId(raw_icb)
        };

        // Pre-encode every compute pass once into the ICB.
        unsafe {
            let fn_cmd_at: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_set_pso: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_set_kbuf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_set_tgmem: unsafe extern "C" fn(Id, Sel, usize, usize) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
                std::mem::transmute(objc_msgSend as *const ());

            let s = hot_sel();
            let has_cmd_at = *SUPPORTS_CMD_AT_INDEX
                .get_or_init(|| responds_to_selector(icb.as_raw(), icb_s.cmd_at_index));
            if !has_cmd_at {
                return None;
            }

            for (idx, pass) in passes.iter().enumerate() {
                let cmd = fn_cmd_at(icb.as_raw(), icb_s.cmd_at_index, idx);
                if cmd.is_null() {
                    return None;
                }

                fn_set_pso(cmd, s.set_pso, pass.pipeline.raw_pipeline().raw);

                for b in pass.buffers {
                    fn_set_kbuf(
                        cmd,
                        icb_s.set_kernel_buffer,
                        b.buffer.raw_buffer().raw,
                        b.offset,
                        b.index,
                    );
                }

                for &(tg_idx, tg_len) in pass.threadgroup_mem {
                    fn_set_tgmem(cmd, s.set_tgmem, tg_len, tg_idx);
                }

                if pass.memory_barrier {
                    msg_void(cmd, icb_s.set_barrier);
                }

                let disp_sel = if pass.dispatch_by_threadgroups {
                    icb_s.disp_groups
                } else {
                    icb_s.disp_threads
                };
                fn_dispatch(cmd, disp_sel, pass.grid, pass.threadgroup);
            }
        }

        // One-time GPU-side optimization of the pre-encoded ICB so subsequent replays
        // avoid per-commit driver translation stalls on Apple GPUs.
        unsafe {
            let s = hot_sel();
            let opt_cmd = msg_id(self.queue, s.cmd_buf_unretained);
            if !opt_cmd.is_null() {
                let blit = msg_id(opt_cmd, s.blit_encoder);
                if !blit.is_null() {
                    let has_opt = *SUPPORTS_OPTIMIZE_ICB
                        .get_or_init(|| responds_to_selector(blit, s.optimize_icb));
                    if has_opt {
                        let fn_opt: unsafe extern "C" fn(Id, Sel, Id, NsRange) =
                            std::mem::transmute(objc_msgSend as *const ());
                        fn_opt(
                            blit,
                            s.optimize_icb,
                            icb.as_raw(),
                            NsRange {
                                location: 0,
                                length: passes.len(),
                            },
                        );
                        msg_void(blit, s.end_encoding);
                        msg_void(opt_cmd, s.commit);
                        msg_void(opt_cmd, s.wait_until_completed);
                    } else {
                        msg_void(blit, s.end_encoding);
                    }
                }
            }
        }

        Some(RawIndirectGraph {
            icb: icb.into_raw(),
            command_count: passes.len(),
            used_buffers,
        })
    }

    #[inline]
    unsafe fn encode_indirect_graph_into_cmd(
        cmd: Id,
        graph: &RawIndirectGraph,
    ) -> Result<(), MetalError> {
        let s = hot_sel();
        // SAFETY: Allocates compute encoder within caller's autorelease pool.
        let enc = unsafe { msg_id(cmd, s.compute_encoder) };
        if enc.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to create MTLComputeCommandEncoder for indirect graph".into(),
            });
        }

        // SAFETY: Declares residency/hazard usage for all referenced buffers in a single
        // batched `useResources:count:usage:` call, then replays the entire pre-encoded ICB.
        unsafe {
            if !graph.used_buffers.is_empty() {
                let fn_use_res_batch: unsafe extern "C" fn(Id, Sel, *const Id, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                fn_use_res_batch(
                    enc,
                    s.use_resources,
                    graph.used_buffers.as_ptr(),
                    graph.used_buffers.len(),
                    MTL_RESOURCE_USAGE_READ_WRITE,
                );
            }

            let fn_exec_icb: unsafe extern "C" fn(Id, Sel, Id, NsRange) =
                std::mem::transmute(objc_msgSend as *const ());
            fn_exec_icb(
                enc,
                s.exec_icb,
                graph.icb,
                NsRange {
                    location: 0,
                    length: graph.command_count,
                },
            );
            msg_void(enc, s.end_encoding);
        }

        Ok(())
    }

    /// Replay a pre-encoded [`RawIndirectGraph`] in one `executeCommandsInBuffer:withRange:`
    /// call and wait cooperatively for completion, returning hardware GPU & wall-clock timing.
    ///
    /// # Safety
    /// Caller guarantees every resource referenced inside `graph` remains alive and unaliased
    /// on the CPU until return.
    pub(crate) unsafe fn execute_indirect_graph(
        &self,
        graph: &RawIndirectGraph,
    ) -> Result<RawTiming, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let t0 = Instant::now();

        // SAFETY: Allocates an autoreleased command buffer within `_pool`.
        let cmd = unsafe { msg_id(self.queue, s.cmd_buf_unretained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer for indirect graph".into(),
            });
        }

        // SAFETY: Caller guarantees resource lifetimes for the duration of execution.
        unsafe { Self::encode_indirect_graph_into_cmd(cmd, graph)? };

        // SAFETY: Commits command buffer and waits cooperatively for completion.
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

    /// Replay a pre-encoded [`RawIndirectGraph`] asynchronously, returning a [`RawFlight`].
    ///
    /// # Safety
    /// Caller guarantees every resource referenced inside `graph` remains alive and unaliased
    /// on the CPU until the returned [`RawFlight`] completes.
    pub(crate) unsafe fn execute_indirect_graph_async(
        &self,
        graph: &RawIndirectGraph,
    ) -> Result<RawFlight, MetalError> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();
        let submitted_at = Instant::now();

        // SAFETY: Retained command buffer guarantees safety even if caller forgets `RawFlight`.
        let cmd = unsafe { msg_id(self.queue, s.cmd_buf_retained) };
        if cmd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "failed to allocate MTLCommandBuffer for async indirect graph".into(),
            });
        }

        // SAFETY: Caller guarantees resource lifetimes until flight completion.
        unsafe { Self::encode_indirect_graph_into_cmd(cmd, graph)? };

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
