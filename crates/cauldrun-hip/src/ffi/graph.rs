use super::abi::{
    HIP_GRAPH_NODE_TYPE_KERNEL, HIP_SUCCESS, HipGraphExecHandle, HipGraphHandle,
    HipGraphNodeHandle, RawDim3, RawHipKernelNodeParams, c_char_buf_to_string,
};
use super::symbols::HipSymbols;
use crate::HipError;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Arc;

/// Captured host-side validation metadata for one kernel node recorded during stream capture.
#[derive(Clone, Debug)]
pub(crate) struct CapturedKernelMeta {
    pub(crate) arg_word_lens: Vec<usize>,
    pub(crate) max_threads_per_block: usize,
    pub(crate) max_shared_mem_bytes: usize,
    pub(crate) max_threads_dim: [u32; 3],
    pub(crate) max_grid_size: [u32; 3],
}

#[derive(Clone)]
pub(crate) struct KernelNodeEntry {
    node: HipGraphNodeHandle,
    params: RawHipKernelNodeParams,
    meta: Option<CapturedKernelMeta>,
}

// SAFETY: `HipGraphNodeHandle` and `RawHipKernelNodeParams::func` are immutable handles backed
// by `Arc<RawGraphInner>` and loaded `HipModule`s; `kernel_params` / `extra` are always null
// inside stored `KernelNodeEntry` templates.
unsafe impl Send for KernelNodeEntry {}
unsafe impl Sync for KernelNodeEntry {}

fn query_graph_nodes_and_kernels(
    syms: &HipSymbols,
    graph: HipGraphHandle,
    captured_kernels: Vec<CapturedKernelMeta>,
) -> (usize, Vec<KernelNodeEntry>) {
    let Some(get_nodes) = syms.hip_graph_get_nodes else {
        return (0, Vec::new());
    };
    let mut count: usize = 0;
    // SAFETY: Passing `nodes = NULL` queries the total node count in `graph` per HIP C ABI.
    let rc = unsafe { get_nodes(graph, ptr::null_mut(), &mut count) };
    if rc != HIP_SUCCESS || count == 0 {
        return (0, Vec::new());
    }

    let (Some(get_type), Some(get_params)) = (
        syms.hip_graph_node_get_type,
        syms.hip_graph_kernel_node_get_params,
    ) else {
        return (count, Vec::new());
    };

    let mut handles = vec![ptr::null_mut::<c_void>(); count];
    let mut fetched = count;
    // SAFETY: `handles` has exact length `count` for `hipGraphGetNodes`.
    let rc2 = unsafe { get_nodes(graph, handles.as_mut_ptr(), &mut fetched) };
    if rc2 != HIP_SUCCESS {
        return (count, Vec::new());
    }
    handles.truncate(fetched.min(count));

    let mut raw_kernels = Vec::new();
    for node in handles {
        if node.is_null() {
            continue;
        }
        let mut ntype: c_int = -1;
        // SAFETY: Valid `hipGraphNode_t` from `hipGraphGetNodes` and writable out-pointer.
        if unsafe { get_type(node, &mut ntype) } == HIP_SUCCESS
            && ntype == HIP_GRAPH_NODE_TYPE_KERNEL
        {
            // SAFETY: `RawHipKernelNodeParams` is plain C POD filled by `hipGraphKernelNodeGetParams`.
            let mut params: RawHipKernelNodeParams = unsafe { std::mem::zeroed() };
            // SAFETY: `node` was verified as `HIP_GRAPH_NODE_TYPE_KERNEL`.
            if unsafe { get_params(node, &mut params) } == HIP_SUCCESS && !params.func.is_null() {
                params.kernel_params = ptr::null_mut();
                params.extra = ptr::null_mut();
                raw_kernels.push((node, params));
            }
        }
    }

    let metas_match = raw_kernels.len() == captured_kernels.len();
    let mut meta_iter = captured_kernels.into_iter();
    let entries = raw_kernels
        .into_iter()
        .map(|(node, params)| KernelNodeEntry {
            node,
            params,
            meta: if metas_match { meta_iter.next() } else { None },
        })
        .collect();
    (count, entries)
}

// ---- RAII Captured Graph (`hipGraph_t`) ----

struct RawGraphInner {
    syms: Arc<HipSymbols>,
    device_id: i32,
    raw: HipGraphHandle,
}

// SAFETY: `hipGraph_t` is immutable after `hipStreamEndCapture`; `Arc<RawGraphInner>` keeps
// both `hipGraph_t` and `Arc<HipSymbols>` alive until all instantiated `RawGraphExec`s drop.
unsafe impl Send for RawGraphInner {}
unsafe impl Sync for RawGraphInner {}

impl Drop for RawGraphInner {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        if let Some(destroy) = self.syms.hip_graph_destroy {
            // SAFETY: `self.raw` was produced by `hipStreamEndCapture` and is uniquely owned
            // by this `RawGraphInner` once its `Arc` strong count reaches zero.
            unsafe {
                let _ = destroy(self.raw);
            }
        }
    }
}

pub(crate) struct RawGraph {
    inner: Arc<RawGraphInner>,
    node_count: usize,
    kernel_nodes: Vec<KernelNodeEntry>,
}

impl RawGraph {
    pub(super) fn from_captured(
        syms: &Arc<HipSymbols>,
        device_id: i32,
        raw: HipGraphHandle,
        captured_kernels: Vec<CapturedKernelMeta>,
    ) -> Self {
        let (node_count, kernel_nodes) = query_graph_nodes_and_kernels(syms, raw, captured_kernels);
        let inner = Arc::new(RawGraphInner {
            syms: Arc::clone(syms),
            device_id,
            raw,
        });

        Self {
            inner,
            node_count,
            kernel_nodes,
        }
    }

    #[inline]
    pub(crate) fn device_id(&self) -> i32 {
        self.inner.device_id
    }

    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.node_count
    }

    #[inline]
    pub(crate) fn kernel_node_count(&self) -> usize {
        self.kernel_nodes.len()
    }

    pub(crate) fn instantiate(&self) -> Result<RawGraphExec, HipError> {
        let syms = &self.inner.syms;
        syms.ensure_device(self.inner.device_id)?;
        let mut exec: HipGraphExecHandle = ptr::null_mut();

        if let Some(inst) = syms.hip_graph_instantiate {
            let mut err_node: HipGraphNodeHandle = ptr::null_mut();
            let mut log_buf = [0 as c_char; 256];
            // SAFETY: Valid `hipGraph_t`, writable out-pointers, and 256-byte NUL-safe log buffer.
            let rc = unsafe {
                inst(
                    &mut exec,
                    self.inner.raw,
                    &mut err_node,
                    log_buf.as_mut_ptr(),
                    log_buf.len(),
                )
            };
            if rc != HIP_SUCCESS || exec.is_null() {
                let diag = c_char_buf_to_string(&log_buf);
                let suffix = if diag.is_empty() {
                    String::new()
                } else {
                    format!(": {diag}")
                };
                return Err(HipError::ExecutionFailed {
                    message: format!(
                        "hipGraphInstantiate failed: {} (code {rc}){suffix}",
                        syms.error_string(rc)
                    ),
                });
            }
        } else if let Some(inst_flags) = syms.hip_graph_instantiate_with_flags {
            // SAFETY: Valid `hipGraph_t`, writable out-pointer, and flags = 0.
            let rc = unsafe { inst_flags(&mut exec, self.inner.raw, 0) };
            syms.check("hipGraphInstantiateWithFlags", rc)?;
            if exec.is_null() {
                return Err(HipError::ExecutionFailed {
                    message: "hipGraphInstantiateWithFlags returned a null hipGraphExec_t".into(),
                });
            }
        } else {
            return Err(HipError::Unavailable);
        }

        Ok(RawGraphExec {
            _graph: Arc::clone(&self.inner),
            syms: Arc::clone(syms),
            device_id: self.inner.device_id,
            raw: exec,
            node_count: self.node_count,
            kernel_nodes: self.kernel_nodes.clone(),
        })
    }
}

// ---- RAII Instantiated Executable Graph (`hipGraphExec_t`) ----

pub(crate) struct RawGraphExec {
    _graph: Arc<RawGraphInner>,
    syms: Arc<HipSymbols>,
    pub(super) device_id: i32,
    pub(super) raw: HipGraphExecHandle,
    node_count: usize,
    kernel_nodes: Vec<KernelNodeEntry>,
}

// SAFETY: `hipGraphExec_t` is uniquely owned here and kept alive alongside `_graph` and
// `Arc<HipSymbols>`; parameter mutation requires `&mut self` while concurrent launches
// serialize on stream submission per HIP runtime rules.
unsafe impl Send for RawGraphExec {}
unsafe impl Sync for RawGraphExec {}

impl RawGraphExec {
    #[inline]
    pub(crate) fn device_id(&self) -> i32 {
        self.device_id
    }

    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.node_count
    }

    #[inline]
    pub(crate) fn kernel_node_count(&self) -> usize {
        self.kernel_nodes.len()
    }

    #[inline]
    pub(crate) fn supports_kernel_param_update(&self) -> bool {
        self.syms.supports_graph_kernel_param_update()
    }

    /// Update a captured kernel node's arguments (and optionally launch geometry) in place via
    /// `hipGraphExecKernelNodeSetParams`, performing zero heap allocations on the success path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_kernel_node_params(
        &mut self,
        kernel_node_index: usize,
        grid_override: Option<[u32; 3]>,
        block_override: Option<[u32; 3]>,
        shared_mem_override: Option<u32>,
        arg_word_lens: &[usize],
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        let set_params = self
            .syms
            .hip_graph_exec_kernel_node_set_params
            .ok_or(HipError::Unavailable)?;

        let Some(entry) = self.kernel_nodes.get_mut(kernel_node_index) else {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HIP graph kernel node index {kernel_node_index} out of bounds (kernel_nodes={})",
                    self.kernel_nodes.len()
                ),
            });
        };

        if let Some(ref meta) = entry.meta {
            if arg_word_lens.len() != meta.arg_word_lens.len() {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HIP graph kernel node {kernel_node_index} expects {} args, got {}",
                        meta.arg_word_lens.len(),
                        arg_word_lens.len()
                    ),
                });
            }
            for (i, (&got_words, &want_words)) in arg_word_lens
                .iter()
                .zip(meta.arg_word_lens.iter())
                .enumerate()
            {
                if got_words < want_words {
                    return Err(HipError::InvalidArgument {
                        message: format!(
                            "HIP graph kernel node {kernel_node_index} arg {i} word size {got_words} smaller than captured size {want_words}"
                        ),
                    });
                }
            }
        }

        let grid_dim = match grid_override {
            Some([gx, gy, gz]) => {
                if gx == 0 || gy == 0 || gz == 0 {
                    return Err(HipError::InvalidArgument {
                        message: "zero HIP graph kernel grid dimension".into(),
                    });
                }
                if let Some(ref meta) = entry.meta
                    && (gx > meta.max_grid_size[0]
                        || gy > meta.max_grid_size[1]
                        || gz > meta.max_grid_size[2])
                {
                    return Err(HipError::InvalidArgument {
                        message: "HIP graph kernel grid exceeds device max".into(),
                    });
                }
                RawDim3 {
                    x: gx,
                    y: gy,
                    z: gz,
                }
            }
            None => entry.params.grid_dim,
        };

        let block_dim = match block_override {
            Some([bx, by, bz]) => {
                if bx == 0 || by == 0 || bz == 0 {
                    return Err(HipError::InvalidArgument {
                        message: "zero HIP graph kernel block dimension".into(),
                    });
                }
                if let Some(ref meta) = entry.meta {
                    if bx > meta.max_threads_dim[0]
                        || by > meta.max_threads_dim[1]
                        || bz > meta.max_threads_dim[2]
                    {
                        return Err(HipError::InvalidArgument {
                            message: "HIP graph kernel block exceeds device max dim".into(),
                        });
                    }
                    let vol = u64::from(bx)
                        .saturating_mul(u64::from(by))
                        .saturating_mul(u64::from(bz));
                    if vol > meta.max_threads_per_block as u64 {
                        return Err(HipError::InvalidArgument {
                            message: "HIP graph kernel block exceeds kernel max threads".into(),
                        });
                    }
                }
                RawDim3 {
                    x: bx,
                    y: by,
                    z: bz,
                }
            }
            None => entry.params.block_dim,
        };

        let shared_mem_bytes = match shared_mem_override {
            Some(lds) => {
                if let Some(ref meta) = entry.meta
                    && meta.max_shared_mem_bytes > 0
                    && (lds as usize) > meta.max_shared_mem_bytes
                {
                    return Err(HipError::InvalidArgument {
                        message: "HIP graph kernel dynamic LDS exceeds device max".into(),
                    });
                }
                lds
            }
            None => entry.params.shared_mem_bytes,
        };

        self.syms.ensure_device(self.device_id)?;
        let params_ptr = if kernel_params.is_empty() {
            ptr::null_mut()
        } else {
            kernel_params.as_mut_ptr()
        };
        let new_params = RawHipKernelNodeParams {
            block_dim,
            extra: ptr::null_mut(),
            func: entry.params.func,
            grid_dim,
            kernel_params: params_ptr,
            shared_mem_bytes,
        };

        // SAFETY: `self.raw` is a valid `hipGraphExec_t`, `entry.node` is a live kernel node
        // belonging to `_graph` (kept alive by `Arc<RawGraphInner>`), `new_params` matches
        // `hipKernelNodeParams` C ABI, and `kernel_params` points into validated storage alive
        // across this synchronous call (HIP copies parameter values before returning).
        let rc = unsafe { set_params(self.raw, entry.node, &new_params) };
        self.syms.check("hipGraphExecKernelNodeSetParams", rc)?;

        entry.params.grid_dim = grid_dim;
        entry.params.block_dim = block_dim;
        entry.params.shared_mem_bytes = shared_mem_bytes;
        Ok(())
    }
}

impl Drop for RawGraphExec {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        if let Some(destroy) = self.syms.hip_graph_exec_destroy {
            // SAFETY: `self.raw` was created by `hipGraphInstantiate*` and is uniquely owned.
            unsafe {
                let _ = destroy(self.raw);
            }
        }
    }
}
