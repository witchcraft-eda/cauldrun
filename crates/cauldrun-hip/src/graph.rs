//! Captured HIP command graphs ([`HipGraph`]) and instantiated replayable executables
//! ([`HipGraphExec`]) eliminating per-kernel CPU dispatch overhead across iterative GPU loops.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::{Dim3, HipError, HipFlight, HipKernelArgs};

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod imp {
    use super::*;
    use crate::ffi::{CapturedKernelMeta, RawGraph, RawGraphExec, RawStream};
    use std::cell::RefCell;
    use std::fmt;

    thread_local! {
        static CAPTURE_KERNELS: RefCell<Option<(usize, Vec<CapturedKernelMeta>)>> =
            const { RefCell::new(None) };
    }

    #[inline]
    pub(crate) fn is_capture_recording_for(stream_addr: usize) -> bool {
        CAPTURE_KERNELS.with(|slot| {
            slot.borrow()
                .as_ref()
                .is_some_and(|(addr, _)| *addr == stream_addr)
        })
    }

    pub(crate) fn record_captured_kernel_launch(stream_addr: usize, meta: CapturedKernelMeta) {
        CAPTURE_KERNELS.with(|slot| {
            if let Some((addr, ref mut vec)) = *slot.borrow_mut()
                && addr == stream_addr
            {
                vec.push(meta);
            }
        });
    }

    struct CaptureGuard<'a> {
        stream: &'a RawStream,
        prev_recorder: Option<(usize, Vec<CapturedKernelMeta>)>,
        active: bool,
    }

    impl Drop for CaptureGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                self.stream.abort_capture();
            }
            let prev = self.prev_recorder.take();
            CAPTURE_KERNELS.with(|slot| {
                *slot.borrow_mut() = prev;
            });
        }
    }

    pub(crate) fn capture_on_flight<F>(flight: &HipFlight, f: F) -> Result<HipGraph, HipError>
    where
        F: FnOnce(&HipFlight) -> Result<(), HipError>,
    {
        let stream = flight.raw_stream();
        stream.begin_capture()?;
        let stream_addr = stream.raw as usize;
        let prev_recorder =
            CAPTURE_KERNELS.with(|slot| slot.borrow_mut().replace((stream_addr, Vec::new())));
        let mut guard = CaptureGuard {
            stream,
            prev_recorder,
            active: true,
        };
        f(flight)?;
        guard.active = false;
        let prev = guard.prev_recorder.take();
        let captured_kernels = CAPTURE_KERNELS
            .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), prev))
            .map(|(_, vec)| vec)
            .unwrap_or_default();
        let raw = stream.end_capture(captured_kernels)?;
        Ok(HipGraph { raw })
    }

    /// Captured HIP command graph (`hipGraph_t`) produced by [`crate::HipContext::capture_graph`]
    /// or [`HipFlight::capture_graph`].
    ///
    /// Instantiate once via [`HipGraph::instantiate`] to obtain a replayable [`HipGraphExec`]
    /// that replays all captured kernels and asynchronous memory operations in a single runtime call.
    pub struct HipGraph {
        raw: RawGraph,
    }

    impl HipGraph {
        /// Zero-based HIP device ordinal this graph was captured on.
        #[inline]
        pub fn device_id(&self) -> i32 {
            self.raw.device_id()
        }

        /// Number of nodes captured in this graph (reported by `hipGraphGetNodes`).
        #[inline]
        pub fn node_count(&self) -> usize {
            self.raw.node_count()
        }

        /// Number of GPU kernel nodes captured in this graph (selectable by zero-based index for
        /// [`HipGraphExec::update_kernel_node_params`]).
        #[inline]
        pub fn kernel_node_count(&self) -> usize {
            self.raw.kernel_node_count()
        }

        /// Instantiate this captured graph into a replayable executable [`HipGraphExec`].
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if HIP Graph instantiation symbols are unavailable,
        /// or [`HipError::ExecutionFailed`] if `hipGraphInstantiate` fails.
        pub fn instantiate(&self) -> Result<HipGraphExec, HipError> {
            Ok(HipGraphExec {
                raw: self.raw.instantiate()?,
            })
        }
    }

    impl fmt::Debug for HipGraph {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("HipGraph")
                .field("device_id", &self.device_id())
                .field("node_count", &self.node_count())
                .finish()
        }
    }

    /// Instantiated executable HIP command graph (`hipGraphExec_t`) ready for low-overhead replay
    /// across iterative GPU workloads.
    pub struct HipGraphExec {
        raw: RawGraphExec,
    }

    impl HipGraphExec {
        /// Zero-based HIP device ordinal this executable graph targets.
        #[inline]
        pub fn device_id(&self) -> i32 {
            self.raw.device_id()
        }

        /// Number of nodes in the instantiated graph.
        #[inline]
        pub fn node_count(&self) -> usize {
            self.raw.node_count()
        }

        /// Number of GPU kernel nodes in the instantiated graph.
        #[inline]
        pub fn kernel_node_count(&self) -> usize {
            self.raw.kernel_node_count()
        }

        /// Return `true` when in-place kernel parameter mutation
        /// (`hipGraphExecKernelNodeSetParams`) is supported by the loaded HIP runtime.
        #[inline]
        pub fn supports_kernel_param_update(&self) -> bool {
            self.raw.supports_kernel_param_update()
        }

        /// Mutate the kernel argument list of kernel node `kernel_node_index` (zero-based capture
        /// order) in place via `hipGraphExecKernelNodeSetParams`, without re-instantiating the
        /// graph and with zero Rust heap allocations (typically `< 2 µs`).
        ///
        /// Preserves the node's captured `grid`, `block`, and dynamic `shared_mem_bytes` geometry.
        /// Updated device addresses and scalar arguments take effect on subsequent [`Self::launch`]
        /// calls; callers remain responsible for keeping any referenced buffers alive and
        /// race-free when invoking `unsafe fn launch`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if `hipGraphExecKernelNodeSetParams` is unavailable,
        /// [`HipError::InvalidArgument`] if `kernel_node_index` is out of bounds or `args` does
        /// not match the captured kernel's parameter count/word widths, or
        /// [`HipError::ExecutionFailed`] if the HIP runtime rejects the update.
        pub fn update_kernel_node_params(
            &mut self,
            kernel_node_index: usize,
            args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            args.with_param_ptrs(|param_ptrs| {
                self.raw.update_kernel_node_params(
                    kernel_node_index,
                    None,
                    None,
                    None,
                    args.arg_word_lens(),
                    param_ptrs,
                )
            })
        }

        /// Mutate the launch geometry (`grid`, `block`, `shared_mem_bytes`) and kernel argument
        /// list (`args`) of kernel node `kernel_node_index` in place via
        /// `hipGraphExecKernelNodeSetParams`, without re-instantiating the graph.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if `hipGraphExecKernelNodeSetParams` is unavailable,
        /// [`HipError::InvalidArgument`] if `kernel_node_index`, geometry, LDS size, or `args`
        /// fails validation, or [`HipError::ExecutionFailed`] if the HIP runtime rejects the
        /// update.
        pub fn update_kernel_node_launch_params(
            &mut self,
            kernel_node_index: usize,
            grid: Dim3,
            block: Dim3,
            shared_mem_bytes: u32,
            args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            args.with_param_ptrs(|param_ptrs| {
                self.raw.update_kernel_node_params(
                    kernel_node_index,
                    Some([grid.x, grid.y, grid.z]),
                    Some([block.x, block.y, block.z]),
                    Some(shared_mem_bytes),
                    args.arg_word_lens(),
                    param_ptrs,
                )
            })
        }

        /// Pre-upload this executable graph to the GPU via `hipGraphUpload` on `flight` so the
        /// first [`Self::launch`] avoids lazy upload latency.
        ///
        /// On older HIP runtimes without `hipGraphUpload`, this is a clean no-op.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `flight` belongs to a different device, or
        /// [`HipError::ExecutionFailed`] if `hipGraphUpload` fails.
        pub fn upload(&self, flight: &HipFlight) -> Result<(), HipError> {
            flight.raw_stream().upload_graph(&self.raw)
        }

        /// Enqueue an asynchronous replay of this graph onto `flight` (`hipGraphLaunch`).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `flight` belongs to a different device,
        /// [`HipError::Unavailable`] if graph launch is unavailable, or
        /// [`HipError::ExecutionFailed`] if `hipGraphLaunch` fails.
        ///
        /// # Safety
        /// Every device buffer, mapped/pinned host buffer, and compiled pipeline referenced when
        /// the source [`HipGraph`] was captured (or subsequently bound via
        /// [`Self::update_kernel_node_params`]) must remain alive and free of data races until
        /// `flight` completes.
        pub unsafe fn launch(&self, flight: &HipFlight) -> Result<(), HipError> {
            // SAFETY: Caller guarantees lifetime and race-freedom of all captured buffers and
            // compiled kernels through `flight` completion.
            unsafe { flight.raw_stream().launch_graph(&self.raw) }
        }

        /// Launch this graph onto `flight`, bracket it with GPU timing events, synchronize
        /// `flight`, and return the GPU elapsed execution time in milliseconds.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] if `flight` belongs to a different device, or
        /// [`HipError::ExecutionFailed`] if event recording, launch, synchronization, or timing
        /// query fails.
        ///
        /// # Safety
        /// Every device buffer, pinned host buffer, and compiled pipeline referenced when the
        /// source [`HipGraph`] was captured must remain alive and free of data races until this
        /// call returns.
        pub unsafe fn launch_and_sync(&self, flight: &HipFlight) -> Result<f32, HipError> {
            if self.device_id() != flight.device_id() {
                return Err(HipError::InvalidArgument {
                    message: "cannot launch HipGraphExec on a HipFlight from a different device"
                        .into(),
                });
            }
            flight.record_start()?;
            // SAFETY: Caller upholds lifetime and exclusivity of all captured resources through
            // `flight.synchronize()` below.
            let launch_res = unsafe { self.launch(flight) };
            if let Err(err) = launch_res {
                let _ = flight.synchronize();
                return Err(err);
            }
            flight.record_end()?;
            flight.synchronize()?;
            flight.elapsed_ms()
        }
    }

    impl fmt::Debug for HipGraphExec {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("HipGraphExec")
                .field("device_id", &self.device_id())
                .field("node_count", &self.node_count())
                .finish()
        }
    }
}

#[cfg(not(all(any(target_os = "windows", target_os = "linux"), not(miri))))]
mod imp {
    use super::*;

    /// Cross-platform fallback stub for [`HipGraph`] on targets without HIP.
    #[derive(Debug)]
    pub struct HipGraph;

    impl HipGraph {
        /// Device ordinal (`-1` on stub targets).
        #[inline]
        pub fn device_id(&self) -> i32 {
            -1
        }

        /// Number of captured nodes (`0` on stub targets).
        #[inline]
        pub fn node_count(&self) -> usize {
            0
        }

        /// Number of captured kernel nodes (`0` on stub targets).
        #[inline]
        pub fn kernel_node_count(&self) -> usize {
            0
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn instantiate(&self) -> Result<HipGraphExec, HipError> {
            Err(HipError::Unavailable)
        }
    }

    /// Cross-platform fallback stub for [`HipGraphExec`] on targets without HIP.
    #[derive(Debug)]
    pub struct HipGraphExec;

    impl HipGraphExec {
        /// Device ordinal (`-1` on stub targets).
        #[inline]
        pub fn device_id(&self) -> i32 {
            -1
        }

        /// Number of instantiated nodes (`0` on stub targets).
        #[inline]
        pub fn node_count(&self) -> usize {
            0
        }

        /// Number of instantiated kernel nodes (`0` on stub targets).
        #[inline]
        pub fn kernel_node_count(&self) -> usize {
            0
        }

        /// Return `false` on stub targets.
        #[inline]
        pub fn supports_kernel_param_update(&self) -> bool {
            false
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn update_kernel_node_params(
            &mut self,
            _kernel_node_index: usize,
            _args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn update_kernel_node_launch_params(
            &mut self,
            _kernel_node_index: usize,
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
        pub fn upload(&self, _flight: &HipFlight) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Captured buffer and pipeline lifetimes must be upheld when HIP is active.
        pub unsafe fn launch(&self, _flight: &HipFlight) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        ///
        /// # Safety
        /// Captured buffer and pipeline lifetimes must be upheld when HIP is active.
        pub unsafe fn launch_and_sync(&self, _flight: &HipFlight) -> Result<f32, HipError> {
            Err(HipError::Unavailable)
        }
    }
}

pub use imp::{HipGraph, HipGraphExec};
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use imp::{capture_on_flight, is_capture_recording_for, record_captured_kernel_launch};
