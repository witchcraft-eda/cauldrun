//! Singleton [`HipContext`], runtime `hiprtc` compiler with in-memory & SHA-256 on-disk HSACO
//! cache, buffer allocation, and reusable [`HipFlight`] dispatch helpers.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::device::{HipDeviceInfo, HipFp64Preference};
use crate::{
    Dim3, HipBuffer, HipCacheStats, HipCompileOptions, HipError, HipEvent, HipFlight, HipGraph,
    HipKernelArgs, HipPipeline, HipPod, HipTripleBufferedPipeline, PinnedHostBuffer,
};
use std::sync::Arc;

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod imp {
    use super::*;
    use crate::allocation_size;
    use crate::cache::{default_cache_dir, hsaco_cache_key, read_cached_hsaco, write_cached_hsaco};
    use crate::ffi::{HipSymbols, RawDeviceBuffer, RawModule, RawPinnedBuffer};
    use cauldrun_core::accelerator::hip_disabled_by_env;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock, RwLock};

    const RDNA4_VOPD_UNKNOWN: u8 = 0;
    const RDNA4_VOPD_SUPPORTED: u8 = 1;
    const RDNA4_VOPD_UNSUPPORTED: u8 = 2;

    type PipelineKey = (String, String); // (hsaco_sha256, fn_name)

    static HIP_SYMBOLS: OnceLock<Option<Arc<HipSymbols>>> = OnceLock::new();
    static HIP_SINGLETON: OnceLock<Option<HipContext>> = OnceLock::new();

    fn load_symbols() -> Option<&'static Arc<HipSymbols>> {
        if hip_disabled_by_env() {
            return None;
        }
        HIP_SYMBOLS.get_or_init(HipSymbols::load).as_ref()
    }

    /// Runtime AMD HIP compute device context, `hiprtc` module cache (memory + SHA-256 disk
    /// HSACO cache), and reusable asynchronous flight pool.
    pub struct HipContext {
        syms: Arc<HipSymbols>,
        info: HipDeviceInfo,
        hiprtc_version: (i32, i32),
        cache_dir: Option<PathBuf>,
        pipelines: RwLock<HashMap<PipelineKey, Arc<HipPipeline>>>,
        sync_flights: Mutex<Vec<HipFlight>>,
        rdna4_vopd_state: AtomicU8,
        memory_hits: AtomicUsize,
        disk_hits: AtomicUsize,
        compilations: AtomicUsize,
    }

    impl HipContext {
        /// Enumerate all available AMD HIP devices (empty if disabled via `CAULDRUN_DISABLE_HIP=1`
        /// or no HIP runtime is installed).
        pub fn devices() -> Vec<HipDeviceInfo> {
            let Some(syms) = load_symbols() else {
                return Vec::new();
            };
            syms.enumerate_devices()
        }

        /// Open a live [`HipContext`] for every available AMD HIP device on this host in
        /// ascending device-ordinal order.
        ///
        /// Returns an empty `Vec` cleanly when `CAULDRUN_DISABLE_HIP=1` is set, on non-HIP hosts
        /// (macOS, Miri), or when no AMD HIP runtime is installed.
        pub fn all_devices() -> Vec<Self> {
            let Some(syms) = load_symbols() else {
                return Vec::new();
            };
            let mut out = Vec::new();
            for info in syms.enumerate_devices() {
                if let Ok(ctx) = Self::from_parts(Arc::clone(syms), info) {
                    out.push(ctx);
                }
            }
            out
        }

        /// Return the global default [`HipContext`] if AMD HIP + `hiprtc` are available and not
        /// disabled via `CAULDRUN_DISABLE_HIP=1`.
        ///
        /// Selects `CAULDRUN_HIP_DEVICE` when set; otherwise prefers the highest-capability
        /// discrete GPU (avoiding integrated iGPUs when a discrete Radeon/Instinct card is present).
        #[inline]
        pub fn global() -> Option<&'static Self> {
            if hip_disabled_by_env() {
                return None;
            }
            HIP_SINGLETON.get_or_init(Self::init_default).as_ref()
        }

        /// Return `true` when AMD HIP compute is available and enabled.
        #[inline]
        pub fn is_available() -> bool {
            Self::global().is_some()
        }

        /// Open an explicit [`HipContext`] targeting device ordinal `device_id`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] when HIP is disabled or missing, or
        /// [`HipError::InvalidArgument`] if `device_id` does not match an enumerated GPU.
        pub fn for_device(device_id: i32) -> Result<Self, HipError> {
            let syms = load_symbols().ok_or(HipError::Unavailable)?;
            let devices = syms.enumerate_devices();
            let info = devices
                .into_iter()
                .find(|d| d.device_id == device_id)
                .ok_or_else(|| HipError::InvalidArgument {
                    message: format!("HIP device ordinal {device_id} not found"),
                })?;
            Self::from_parts(Arc::clone(syms), info)
        }

        fn init_default() -> Option<Self> {
            let syms = load_symbols()?;
            let devices = syms.enumerate_devices();
            if devices.is_empty() {
                return None;
            }
            let chosen = if let Ok(raw) = std::env::var("CAULDRUN_HIP_DEVICE")
                && let Ok(ord) = raw.trim().parse::<i32>()
            {
                devices.into_iter().find(|d| d.device_id == ord)?
            } else {
                devices
                    .into_iter()
                    .max_by_key(HipDeviceInfo::selection_score)?
            };
            Self::from_parts(Arc::clone(syms), chosen).ok()
        }

        fn from_parts(syms: Arc<HipSymbols>, info: HipDeviceInfo) -> Result<Self, HipError> {
            syms.ensure_device(info.device_id)?;
            let hiprtc_version = syms.hiprtc_version();
            let rdna4_state = if info.is_rdna4() {
                RDNA4_VOPD_UNKNOWN
            } else {
                RDNA4_VOPD_UNSUPPORTED
            };
            Ok(Self {
                syms,
                info,
                hiprtc_version,
                cache_dir: default_cache_dir(),
                pipelines: RwLock::new(HashMap::new()),
                sync_flights: Mutex::new(Vec::new()),
                rdna4_vopd_state: AtomicU8::new(rdna4_state),
                memory_hits: AtomicUsize::new(0),
                disk_hits: AtomicUsize::new(0),
                compilations: AtomicUsize::new(0),
            })
        }

        /// Queried device hardware properties and FP64/RDNA/CDNA heuristics.
        #[inline]
        pub fn info(&self) -> &HipDeviceInfo {
            &self.info
        }

        /// Zero-based HIP device ordinal bound to this context.
        #[inline]
        pub fn device_id(&self) -> i32 {
            self.info.device_id
        }

        /// Human-readable GPU name.
        #[inline]
        pub fn device_name(&self) -> &str {
            &self.info.name
        }

        /// Raw `gcnArchName` string (e.g. `"gfx1201"` or `"gfx942:sramecc+:xnack-"`).
        #[inline]
        pub fn gcn_arch_name(&self) -> &str {
            &self.info.gcn_arch_name
        }

        /// Base `gfxXXXX` architecture target passed to `hiprtc`.
        #[inline]
        pub fn base_arch(&self) -> &str {
            self.info.base_arch()
        }

        /// Return `true` when this device prefers native hardware `FP64` (CDNA) over `ds_float2` (RDNA).
        #[inline]
        pub fn prefers_native_fp64(&self) -> bool {
            self.info.prefers_native_fp64()
        }

        /// Return the recommended high-precision mode for this GPU.
        #[inline]
        pub fn fp64_preference(&self) -> HipFp64Preference {
            self.info.fp64_preference()
        }

        /// Query `(free_bytes, total_bytes)` of VRAM currently available on this device.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] or [`HipError::ExecutionFailed`] on query failure.
        pub fn mem_info(&self) -> Result<(u64, u64), HipError> {
            self.syms.mem_info(self.info.device_id)
        }

        /// Query `hipDeviceCanAccessPeer` to determine whether this GPU can directly access
        /// memory resident on `peer_device_id` over PCIe/xGMI peer-to-peer DMA.
        ///
        /// Returns `Ok(false)` when `peer_device_id == self.device_id()`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on negative ordinals or
        /// [`HipError::ExecutionFailed`] if `hipDeviceCanAccessPeer` fails.
        pub fn can_access_peer(&self, peer_device_id: i32) -> Result<bool, HipError> {
            self.syms
                .can_access_peer(self.info.device_id, peer_device_id)
        }

        /// Block until all outstanding work on this device completes.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipDeviceSynchronize` fails.
        pub fn device_synchronize(&self) -> Result<(), HipError> {
            self.syms.device_synchronize(self.info.device_id)
        }

        /// Snapshot pipeline cache hit / disk-hit / compile telemetry.
        #[inline]
        pub fn cache_stats(&self) -> HipCacheStats {
            HipCacheStats {
                memory_hits: self.memory_hits.load(Ordering::Relaxed),
                disk_hits: self.disk_hits.load(Ordering::Relaxed),
                compilations: self.compilations.load(Ordering::Relaxed),
            }
        }

        /// Allocate a device-resident [`HipBuffer`] (`hipMalloc`) with at least `min_bytes` capacity.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on overflow or [`HipError::AllocationFailed`]
        /// if `hipMalloc` fails.
        pub fn alloc_device_bytes(&self, min_bytes: usize) -> Result<HipBuffer, HipError> {
            let aligned = allocation_size(min_bytes)?;
            let raw = RawDeviceBuffer::alloc(&self.syms, self.info.device_id, aligned)?;
            Ok(HipBuffer::from_raw(raw, min_bytes))
        }

        /// Allocate a device-resident [`HipBuffer`] sized for at least `len` elements of `T`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on overflow or [`HipError::AllocationFailed`]
        /// if `hipMalloc` fails.
        pub fn alloc_device<T: Copy>(&self, len: usize) -> Result<HipBuffer, HipError> {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                HipError::InvalidArgument {
                    message: "HipContext::alloc_device element count overflow".into(),
                }
            })?;
            self.alloc_device_bytes(bytes)
        }

        /// Allocate a device buffer and synchronously upload `data` into it.
        ///
        /// Empty slices allocate a minimal zero-initialized buffer so callers can bind the handle
        /// unconditionally.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`], [`HipError::AllocationFailed`], or
        /// [`HipError::ExecutionFailed`] if allocation or upload fails.
        pub fn upload_device<T: HipPod>(&self, data: &[T]) -> Result<HipBuffer, HipError> {
            let mut buf = self.alloc_device::<T>(data.len().max(1))?;
            if !data.is_empty() {
                buf.copy_from_host(data)?;
            }
            Ok(buf)
        }

        /// Allocate a page-locked [`PinnedHostBuffer`] (`hipHostMalloc`) with at least `min_bytes`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on overflow or [`HipError::AllocationFailed`]
        /// if `hipHostMalloc` fails.
        pub fn alloc_pinned_bytes(&self, min_bytes: usize) -> Result<PinnedHostBuffer, HipError> {
            let aligned = allocation_size(min_bytes)?;
            let raw = RawPinnedBuffer::alloc(&self.syms, self.info.device_id, aligned)?;
            Ok(PinnedHostBuffer::from_raw(raw, min_bytes))
        }

        /// Allocate a page-locked [`PinnedHostBuffer`] sized for at least `len` elements of `T`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on overflow or [`HipError::AllocationFailed`]
        /// if `hipHostMalloc` fails.
        pub fn alloc_pinned<T: Copy>(&self, len: usize) -> Result<PinnedHostBuffer, HipError> {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                HipError::InvalidArgument {
                    message: "HipContext::alloc_pinned element count overflow".into(),
                }
            })?;
            self.alloc_pinned_bytes(bytes)
        }

        /// Allocate a zero-copy GPU-mapped [`PinnedHostBuffer`] (`hipHostMallocMapped` +
        /// `hipHostGetDevicePointer`) with at least `min_bytes` capacity.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if the device or runtime does not support mapped host
        /// memory, [`HipError::InvalidArgument`] on overflow, [`HipError::AllocationFailed`] if
        /// `hipHostMalloc` fails, or [`HipError::ExecutionFailed`] if `hipHostGetDevicePointer`
        /// fails.
        pub fn alloc_mapped_pinned_bytes(
            &self,
            min_bytes: usize,
        ) -> Result<PinnedHostBuffer, HipError> {
            if !self.info.can_map_host_memory {
                return Err(HipError::Unavailable);
            }
            let aligned = allocation_size(min_bytes)?;
            let raw = RawPinnedBuffer::alloc_mapped(&self.syms, self.info.device_id, aligned)?;
            Ok(PinnedHostBuffer::from_raw(raw, min_bytes))
        }

        /// Allocate a zero-copy GPU-mapped [`PinnedHostBuffer`] sized for at least `len` elements
        /// of `T`.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on overflow, or propagates errors from
        /// [`Self::alloc_mapped_pinned_bytes`].
        pub fn alloc_mapped_pinned<T: Copy>(
            &self,
            len: usize,
        ) -> Result<PinnedHostBuffer, HipError> {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                HipError::InvalidArgument {
                    message: "HipContext::alloc_mapped_pinned element count overflow".into(),
                }
            })?;
            self.alloc_mapped_pinned_bytes(bytes)
        }

        /// Create a new asynchronous [`HipFlight`] (dedicated non-blocking `hipStream_t` + timing
        /// `hipEvent_t` pair) bound to this device.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if stream or event creation fails.
        pub fn create_flight(&self) -> Result<HipFlight, HipError> {
            HipFlight::create(&self.syms, &self.info)
        }

        /// Create a standalone [`HipEvent`] bound to this device.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if `hipEventCreateWithFlags` fails.
        pub fn create_event(&self, timing_enabled: bool) -> Result<HipEvent, HipError> {
            HipEvent::create(&self.syms, self.info.device_id, timing_enabled)
        }

        /// Return `true` when HIP Graph capture and replay (`hipStreamBeginCapture` /
        /// `hipGraphInstantiate` / `hipGraphLaunch`) are supported by the loaded HIP runtime.
        #[inline]
        pub fn supports_graphs(&self) -> bool {
            self.syms.supports_graphs()
        }

        /// Return `true` when in-place [`crate::HipGraphExec::update_kernel_node_params`]
        /// (`hipGraphExecKernelNodeSetParams`) is supported by the loaded HIP runtime.
        #[inline]
        pub fn supports_graph_kernel_param_update(&self) -> bool {
            self.syms.supports_graph_kernel_param_update()
        }

        /// Return `true` when RDNA 4 (`gfx12*`) `hiprtc` wave32 + `VOPD` compiler flags are
        /// active for this context.
        #[inline]
        pub fn rdna4_vopd_flags_enabled(&self) -> bool {
            self.info.is_rdna4()
                && self.rdna4_vopd_state.load(Ordering::Relaxed) != RDNA4_VOPD_UNSUPPORTED
        }

        /// Capture asynchronous operations enqueued by `f` onto a dedicated non-blocking capture
        /// stream (`hipStreamCaptureModeThreadLocal`) into a replayable [`HipGraph`].
        ///
        /// Call [`HipGraph::instantiate`] on the returned graph to obtain a [`crate::HipGraphExec`]
        /// for low-overhead iterative replay.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::Unavailable`] if HIP Graph capture is unsupported, propagates any
        /// error from `f`, or returns [`HipError::ExecutionFailed`] if stream creation or capture
        /// fails.
        pub fn capture_graph<F>(&self, f: F) -> Result<HipGraph, HipError>
        where
            F: FnOnce(&HipFlight) -> Result<(), HipError>,
        {
            if !self.syms.supports_graphs() {
                return Err(HipError::Unavailable);
            }
            let capture_flight = self.create_flight()?;
            capture_flight.capture_graph(f)
        }

        /// Create a triple-buffered 3-stream (`h2d` / `compute` / `d2h`) pinned-host staging
        /// pipeline bound to this device.
        ///
        /// # Errors
        ///
        /// Propagates allocation or stream/event creation errors from
        /// [`HipTripleBufferedPipeline::new`].
        pub fn create_triple_buffered_pipeline(
            &self,
            input_bytes: usize,
            output_bytes: usize,
        ) -> Result<HipTripleBufferedPipeline, HipError> {
            HipTripleBufferedPipeline::new(self, input_bytes, output_bytes)
        }

        /// Compile (or retrieve from memory / SHA-256 disk HSACO cache) a single `extern "C"`
        /// kernel entry point from HIP C++ source with default [`HipCompileOptions::fast_math`].
        ///
        /// # Errors
        ///
        /// Returns [`HipError::CompileFailed`] or [`HipError::FunctionNotFound`] if `hiprtc`
        /// compilation or symbol resolution fails.
        pub fn get_or_compile_pipeline(
            &self,
            label: &str,
            hip_source: &str,
            fn_name: &str,
        ) -> Result<Arc<HipPipeline>, HipError> {
            let mut list = self.compile_module_kernels(
                label,
                hip_source,
                &[fn_name],
                &HipCompileOptions::fast_math(),
            )?;
            Ok(list.remove(0))
        }

        /// Compile (or retrieve from memory / SHA-256 disk HSACO cache) multiple `extern "C"`
        /// kernel entry points from one shared HIP C++ source unit with explicit compile options.
        ///
        /// Pass [`HipCompileOptions::strict_ieee`] when compiling kernels using
        /// [`crate::DS_FLOAT2_HIP_HEADER`].
        ///
        /// # Errors
        ///
        /// Returns [`HipError::CompileFailed`] or [`HipError::FunctionNotFound`] if compilation
        /// or entry-point lookup fails.
        pub fn compile_module_kernels(
            &self,
            label: &str,
            hip_source: &str,
            fn_names: &[&str],
            options: &HipCompileOptions,
        ) -> Result<Vec<Arc<HipPipeline>>, HipError> {
            let rdna4_state = self.rdna4_vopd_state.load(Ordering::Relaxed);
            let try_rdna4 = self.info.is_rdna4() && rdna4_state != RDNA4_VOPD_UNSUPPORTED;
            let mut flags = options.to_hiprtc_flags_with_rdna4(self.info.base_arch(), try_rdna4);
            let mut sha = hsaco_cache_key(
                self.info.base_arch(),
                self.hiprtc_version,
                &flags,
                hip_source,
            );

            if let Ok(guard) = self.pipelines.read() {
                let mut cached = Vec::with_capacity(fn_names.len());
                let mut all_hit = true;
                for &name in fn_names {
                    let key = (sha.clone(), name.to_owned());
                    if let Some(p) = guard.get(&key) {
                        cached.push(Arc::clone(p));
                    } else {
                        all_hit = false;
                        break;
                    }
                }
                if all_hit {
                    self.memory_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(cached);
                }
            }

            // Probe SHA-256 on-disk HSACO cache before invoking `hiprtc`.
            let module = if let Some(ref dir) = self.cache_dir
                && let Some(cached_hsaco) = read_cached_hsaco(dir, &sha)
                && let Ok(loaded) =
                    RawModule::load_hsaco(&self.syms, self.info.device_id, label, &cached_hsaco)
            {
                if try_rdna4 && rdna4_state == RDNA4_VOPD_UNKNOWN {
                    self.rdna4_vopd_state
                        .store(RDNA4_VOPD_SUPPORTED, Ordering::Relaxed);
                }
                self.disk_hits.fetch_add(1, Ordering::Relaxed);
                loaded
            } else {
                let hsaco = match self.syms.compile_hiprtc(label, hip_source, &flags) {
                    Ok(code) => {
                        if try_rdna4 && rdna4_state == RDNA4_VOPD_UNKNOWN {
                            self.rdna4_vopd_state
                                .store(RDNA4_VOPD_SUPPORTED, Ordering::Relaxed);
                        }
                        code
                    }
                    Err(err) if try_rdna4 => {
                        // Gracefully omit optional RDNA 4 flags if an older driver/hiprtc rejects them.
                        let fallback_flags =
                            options.to_hiprtc_flags_with_rdna4(self.info.base_arch(), false);
                        if fallback_flags != flags {
                            match self.syms.compile_hiprtc(label, hip_source, &fallback_flags) {
                                Ok(code) => {
                                    self.rdna4_vopd_state
                                        .store(RDNA4_VOPD_UNSUPPORTED, Ordering::Relaxed);
                                    flags = fallback_flags;
                                    sha = hsaco_cache_key(
                                        self.info.base_arch(),
                                        self.hiprtc_version,
                                        &flags,
                                        hip_source,
                                    );
                                    code
                                }
                                Err(_) => return Err(err),
                            }
                        } else {
                            return Err(err);
                        }
                    }
                    Err(err) => return Err(err),
                };
                if let Some(ref dir) = self.cache_dir {
                    write_cached_hsaco(dir, &sha, &hsaco);
                }
                self.compilations.fetch_add(1, Ordering::Relaxed);
                RawModule::load_hsaco(&self.syms, self.info.device_id, label, &hsaco)?
            };

            let mut out = Vec::with_capacity(fn_names.len());
            for &name in fn_names {
                let func = module.get_function(name, self.info.max_threads_per_block)?;
                out.push(Arc::new(HipPipeline::new(
                    func,
                    self.info.wavefront_size,
                    name.to_owned(),
                )));
            }

            if let Ok(mut guard) = self.pipelines.write() {
                for (&name, pipe) in fn_names.iter().zip(out.iter_mut()) {
                    let key = (sha.clone(), name.to_owned());
                    let entry = guard.entry(key).or_insert_with(|| Arc::clone(pipe));
                    *pipe = Arc::clone(entry);
                }
            }
            Ok(out)
        }

        fn borrow_sync_flight(&self) -> Result<HipFlight, HipError> {
            if let Ok(mut pool) = self.sync_flights.lock()
                && let Some(f) = pool.pop()
            {
                return Ok(f);
            }
            self.create_flight()
        }

        fn return_sync_flight(&self, flight: HipFlight) {
            if let Ok(mut pool) = self.sync_flights.lock()
                && pool.len() < 8
            {
                pool.push(flight);
            }
        }

        /// Submit an empty event/stream synchronization roundtrip (measures raw HIP dispatch floor).
        ///
        /// # Errors
        ///
        /// Returns [`HipError::ExecutionFailed`] if stream/event synchronization fails.
        pub fn dispatch_empty_noop(&self) -> Result<(), HipError> {
            let flight = self.borrow_sync_flight()?;
            let res = (|| -> Result<(), HipError> {
                flight.record_start()?;
                flight.record_end()?;
                flight.synchronize()
            })();
            self.return_sync_flight(flight);
            res
        }

        /// Synchronously launch a single 1D HIP kernel (`total_threads` logical work-items) on a
        /// pooled internal stream, returning once GPU execution completes.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on invalid dimensions or
        /// [`HipError::ExecutionFailed`] if launch or synchronization fails.
        ///
        /// # Safety
        /// Caller must match the kernel parameter ABI and guarantee exclusive access to written
        /// device buffers until return.
        pub unsafe fn dispatch_1d(
            &self,
            pipeline: &HipPipeline,
            args: &HipKernelArgs,
            total_threads: u32,
            block_threads: u32,
            shared_mem_bytes: u32,
        ) -> Result<(), HipError> {
            if total_threads == 0 {
                return Err(HipError::InvalidArgument {
                    message: "zero total_threads in HipContext::dispatch_1d".into(),
                });
            }
            let block_x = if block_threads == 0 {
                pipeline.recommended_1d_block_size(total_threads as usize)
            } else {
                block_threads
            };
            let grid = Dim3::grid_1d_for(total_threads, block_x);
            let block = Dim3::new_1d(block_x);
            // SAFETY: Caller guarantees kernel ABI and buffer exclusivity.
            unsafe { self.launch_sync(pipeline, grid, block, shared_mem_bytes, args) }
        }

        /// Synchronously launch a 3D HIP kernel on a pooled internal stream and wait for completion.
        ///
        /// # Errors
        ///
        /// Returns [`HipError::InvalidArgument`] on invalid geometry/LDS or
        /// [`HipError::ExecutionFailed`] if launch or synchronization fails.
        ///
        /// # Safety
        /// Caller must match the kernel parameter ABI and guarantee exclusive access to written
        /// device buffers until return.
        pub unsafe fn launch_sync(
            &self,
            pipeline: &HipPipeline,
            grid: Dim3,
            block: Dim3,
            shared_mem_bytes: u32,
            args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            let flight = self.borrow_sync_flight()?;
            // SAFETY: Caller guarantees kernel ABI and buffer lifetimes through `synchronize()`.
            let launch_res =
                unsafe { flight.launch(pipeline, grid, block, shared_mem_bytes, args) };
            let sync_res = flight.synchronize();
            self.return_sync_flight(flight);
            launch_res?;
            sync_res
        }
    }
}

#[cfg(not(all(any(target_os = "windows", target_os = "linux"), not(miri))))]
mod imp {
    use super::*;

    /// Cross-platform fallback stub for [`HipContext`] on targets without HIP (macOS, Miri, docs.rs).
    pub struct HipContext {
        info: HipDeviceInfo,
    }

    impl HipContext {
        /// Return an empty device list on targets without HIP.
        #[inline]
        pub fn devices() -> Vec<HipDeviceInfo> {
            Vec::new()
        }

        /// Return an empty context list on targets without HIP.
        #[inline]
        pub fn all_devices() -> Vec<Self> {
            Vec::new()
        }

        /// Return `None` on targets without HIP.
        #[inline]
        pub fn global() -> Option<&'static Self> {
            None
        }

        /// Return `false` on targets without HIP.
        #[inline]
        pub fn is_available() -> bool {
            false
        }

        /// Always returns [`HipError::Unavailable`] on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn for_device(_device_id: i32) -> Result<Self, HipError> {
            Err(HipError::Unavailable)
        }

        /// Device info stub.
        #[inline]
        pub fn info(&self) -> &HipDeviceInfo {
            &self.info
        }

        /// Device ordinal (`-1` on stub targets).
        #[inline]
        pub fn device_id(&self) -> i32 {
            -1
        }

        /// Device name (`""` on stub targets).
        #[inline]
        pub fn device_name(&self) -> &str {
            ""
        }

        /// GCN architecture name (`""` on stub targets).
        #[inline]
        pub fn gcn_arch_name(&self) -> &str {
            ""
        }

        /// Base architecture target (`""` on stub targets).
        #[inline]
        pub fn base_arch(&self) -> &str {
            ""
        }

        /// Native FP64 preference (`false` on stub targets).
        #[inline]
        pub fn prefers_native_fp64(&self) -> bool {
            false
        }

        /// Recommended FP64 preference (`DoubleSingle` on stub targets).
        #[inline]
        pub fn fp64_preference(&self) -> HipFp64Preference {
            HipFp64Preference::DoubleSingle
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn mem_info(&self) -> Result<(u64, u64), HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn can_access_peer(&self, _peer_device_id: i32) -> Result<bool, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn device_synchronize(&self) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }

        /// Empty cache stats on stub targets.
        #[inline]
        pub fn cache_stats(&self) -> HipCacheStats {
            HipCacheStats::default()
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn alloc_device_bytes(&self, _min_bytes: usize) -> Result<HipBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn alloc_device<T: Copy>(&self, _len: usize) -> Result<HipBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn upload_device<T: HipPod>(&self, _data: &[T]) -> Result<HipBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn alloc_pinned_bytes(&self, _min_bytes: usize) -> Result<PinnedHostBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn alloc_pinned<T: Copy>(&self, _len: usize) -> Result<PinnedHostBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn alloc_mapped_pinned_bytes(
            &self,
            _min_bytes: usize,
        ) -> Result<PinnedHostBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn alloc_mapped_pinned<T: Copy>(
            &self,
            _len: usize,
        ) -> Result<PinnedHostBuffer, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn create_flight(&self) -> Result<HipFlight, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn create_event(&self, _timing_enabled: bool) -> Result<HipEvent, HipError> {
            Err(HipError::Unavailable)
        }

        /// Return `false` on targets without HIP.
        #[inline]
        pub fn supports_graphs(&self) -> bool {
            false
        }

        /// Return `false` on targets without HIP.
        #[inline]
        pub fn supports_graph_kernel_param_update(&self) -> bool {
            false
        }

        /// Return `false` on targets without HIP.
        #[inline]
        pub fn rdna4_vopd_flags_enabled(&self) -> bool {
            false
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn capture_graph<F>(&self, _f: F) -> Result<HipGraph, HipError>
        where
            F: FnOnce(&HipFlight) -> Result<(), HipError>,
        {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn create_triple_buffered_pipeline(
            &self,
            _input_bytes: usize,
            _output_bytes: usize,
        ) -> Result<HipTripleBufferedPipeline, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn get_or_compile_pipeline(
            &self,
            _label: &str,
            _hip_source: &str,
            _fn_name: &str,
        ) -> Result<Arc<HipPipeline>, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn compile_module_kernels(
            &self,
            _label: &str,
            _hip_source: &str,
            _fn_names: &[&str],
            _options: &HipCompileOptions,
        ) -> Result<Vec<Arc<HipPipeline>>, HipError> {
            Err(HipError::Unavailable)
        }

        /// Unavailable on targets without HIP.
        ///
        /// # Errors
        ///
        /// Always returns [`HipError::Unavailable`].
        pub fn dispatch_empty_noop(&self) -> Result<(), HipError> {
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
        pub unsafe fn dispatch_1d(
            &self,
            _pipeline: &HipPipeline,
            _args: &HipKernelArgs,
            _total_threads: u32,
            _block_threads: u32,
            _shared_mem_bytes: u32,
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
        pub unsafe fn launch_sync(
            &self,
            _pipeline: &HipPipeline,
            _grid: Dim3,
            _block: Dim3,
            _shared_mem_bytes: u32,
            _args: &HipKernelArgs,
        ) -> Result<(), HipError> {
            Err(HipError::Unavailable)
        }
    }
}

pub use imp::HipContext;
