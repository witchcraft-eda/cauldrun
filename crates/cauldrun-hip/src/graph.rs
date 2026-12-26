//! Captured HIP command graphs ([`HipGraph`]) and instantiated replayable executables
//! ([`HipGraphExec`]) eliminating per-kernel CPU dispatch overhead across iterative GPU loops.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::{HipError, HipFlight};

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod imp {
    use super::*;
    use crate::ffi::{RawGraph, RawGraphExec, RawStream};
    use std::fmt;

    struct CaptureGuard<'a> {
        stream: &'a RawStream,
        active: bool,
    }

    impl Drop for CaptureGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                self.stream.abort_capture();
            }
        }
    }

    pub(crate) fn capture_on_flight<F>(flight: &HipFlight, f: F) -> Result<HipGraph, HipError>
    where
        F: FnOnce(&HipFlight) -> Result<(), HipError>,
    {
        let stream = flight.raw_stream();
        stream.begin_capture()?;
        let mut guard = CaptureGuard {
            stream,
            active: true,
        };
        f(flight)?;
        guard.active = false;
        let raw = stream.end_capture()?;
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
        /// Every device buffer, pinned host buffer, and compiled pipeline referenced when the
        /// source [`HipGraph`] was captured must remain alive and free of data races until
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

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use imp::capture_on_flight;
pub use imp::{HipGraph, HipGraphExec};
