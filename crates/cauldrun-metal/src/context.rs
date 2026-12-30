//! Singleton [`MetalContext`], MSL pipeline compilation cache (in-memory and optional on-disk
//! `MTLBinaryArchive`), precompiled `.metallib` loader, and [`MetalPipeline`] handles.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{
    MetalBufferOptions, MetalError, MetalEvent, MetalIoFileHandle, MetalIoPriority, MetalIoQueue,
    MetalPod, MetalSharedEvent, SharedMetalBuffer,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(all(target_vendor = "apple", not(miri)))]
mod imp {
    use super::*;
    use crate::ffi::{DeviceInfo, RawDevice, RawPipeline};
    use crate::{allocation_size, metal_disabled_by_env};
    use cauldrun_core::hash::Sha256;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{OnceLock, RwLock};

    type PipelineKey = (String, Arc<str>, String, bool);

    /// Cached compiled `MTLComputePipelineState` handle.
    pub struct MetalPipeline {
        inner: RawPipeline,
    }

    impl MetalPipeline {
        #[inline]
        pub(crate) fn raw_pipeline(&self) -> &RawPipeline {
            &self.inner
        }

        /// Maximum number of threads in one group for this pipeline.
        #[inline]
        pub fn max_threads_per_threadgroup(&self) -> usize {
            self.inner.max_threads_per_threadgroup
        }

        /// Number of threads executing together in a SIMD group.
        #[inline]
        pub fn thread_execution_width(&self) -> usize {
            self.inner.thread_execution_width
        }

        /// Choose a valid 1D threadgroup width (`<= max_threads_per_threadgroup`, multiple of SIMD width).
        #[inline]
        pub fn recommended_1d_threadgroup(&self, total_threads: usize) -> usize {
            let max_tg = self.inner.max_threads_per_threadgroup.clamp(1, 256);
            let simd = self.inner.thread_execution_width.max(32);

            if total_threads <= simd {
                simd.min(max_tg)
            } else if total_threads <= max_tg {
                let rounded = total_threads.div_ceil(simd) * simd;
                rounded.min(max_tg)
            } else {
                max_tg
            }
        }
    }

    impl std::fmt::Debug for MetalPipeline {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MetalPipeline")
                .field(
                    "max_threads_per_threadgroup",
                    &self.inner.max_threads_per_threadgroup,
                )
                .field("thread_execution_width", &self.inner.thread_execution_width)
                .finish()
        }
    }

    /// Global singleton Metal device, command queue, and pipeline cache.
    pub struct MetalContext {
        raw: RawDevice,
        info: DeviceInfo,
        pipelines: RwLock<HashMap<PipelineKey, Arc<MetalPipeline>>>,
        binary_archive_dir: RwLock<Option<PathBuf>>,
        binary_archive_hits: AtomicU64,
        binary_archive_misses: AtomicU64,
    }

    static METAL_SINGLETON: OnceLock<Option<MetalContext>> = OnceLock::new();

    impl MetalContext {
        fn probe_uma() -> bool {
            if metal_disabled_by_env() {
                return false;
            }
            METAL_SINGLETON
                .get_or_init(Self::init_device)
                .as_ref()
                .is_some_and(Self::has_unified_memory)
        }

        /// Return the global Metal context if Apple Metal is available and not disabled by
        /// `CAULDRUN_DISABLE_METAL=1`.
        #[inline]
        pub fn global() -> Option<&'static Self> {
            // Always register the UMA probe (even when Metal is disabled by env or
            // `MTLCreateSystemDefaultDevice()` returns null on headless macOS VMs) so
            // `cauldrun_core::accelerator::unified_memory_available()` accurately reports `false`.
            cauldrun_core::accelerator::register_metal_uma_probe(Self::probe_uma);
            if metal_disabled_by_env() {
                return None;
            }
            METAL_SINGLETON.get_or_init(Self::init_device).as_ref()
        }

        /// True if Metal GPU execution is available and enabled.
        #[inline]
        pub fn is_available() -> bool {
            Self::global().is_some()
        }

        fn init_device() -> Option<Self> {
            let (raw, info) = RawDevice::system_default()?;
            let env_cache = std::env::var_os("CAULDRUN_METAL_CACHE_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from);

            Some(Self {
                raw,
                info,
                pipelines: RwLock::new(HashMap::new()),
                binary_archive_dir: RwLock::new(env_cache),
                binary_archive_hits: AtomicU64::new(0),
                binary_archive_misses: AtomicU64::new(0),
            })
        }

        #[inline]
        pub(crate) fn raw_device(&self) -> &RawDevice {
            &self.raw
        }

        /// Name reported by the selected device.
        #[inline]
        pub fn device_name(&self) -> &str {
            &self.info.name
        }

        /// Whether the device shares physical memory with the CPU.
        #[inline]
        pub fn has_unified_memory(&self) -> bool {
            self.info.unified_memory
        }

        /// Recommended working-set limit in bytes reported by the device.
        #[inline]
        pub fn recommended_max_working_set_size(&self) -> u64 {
            self.info.recommended_max_working_set_bytes
        }

        /// Whether the device supports hardware `FP16` simdgroup matrix (`WMMA`) operations.
        #[inline]
        pub fn supports_fp16_wmma(&self) -> bool {
            self.info.supports_fp16_wmma
        }

        /// Whether the device supports hardware `BF16` simdgroup matrix (`WMMA`) operations
        /// (`MTLGPUFamilyApple9` / Apple M3+ silicon).
        #[inline]
        pub fn supports_bf16_wmma(&self) -> bool {
            self.info.supports_bf16_wmma
        }

        /// Whether the device supports hardware GPU timestamp counter sampling via
        /// `MTLCounterSampleBuffer` (`MTLCommonCounterSetTimestamp`).
        #[inline]
        pub fn supports_timestamp_counter_sampling(&self) -> bool {
            self.info.supports_timestamp_counter_sampling
        }

        /// Whether the device supports Apple's `MTLIOCommandQueue` direct NVMe-to-Metal DMA API
        /// (`macOS 13+` / Apple Silicon).
        #[inline]
        pub fn supports_io_command_queue(&self) -> bool {
            self.raw.supports_io_command_queue()
        }

        /// Create a new [`MetalIoQueue`] (`MTLIOCommandQueue`) for direct NVMe-to-Metal DMA loads
        /// into [`SharedMetalBuffer`] memory with zero CPU bounce copies.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::Unavailable`] on systems lacking `MTLIOCommandQueue`, or
        /// [`MetalError::ExecutionFailed`] if Apple Metal rejects queue creation.
        pub fn create_io_queue(
            &self,
            priority: MetalIoPriority,
        ) -> Result<MetalIoQueue, MetalError> {
            let raw = self.raw.create_io_queue(priority.to_raw())?;
            Ok(MetalIoQueue::from_raw(raw, priority))
        }

        /// Open a raw on-disk file as a [`MetalIoFileHandle`] (`MTLIOFileHandle`) for direct DMA
        /// reads on a [`MetalIoQueue`].
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::Unavailable`] on systems lacking `MTLIOCommandQueue`,
        /// [`MetalError::InvalidArgument`] if `path` does not exist or is not a regular file, or
        /// [`MetalError::ExecutionFailed`] if Metal cannot open the file handle.
        pub fn open_io_file(&self, path: &Path) -> Result<MetalIoFileHandle, MetalError> {
            if !self.supports_io_command_queue() {
                return Err(MetalError::Unavailable);
            }

            let meta = std::fs::metadata(path).map_err(|err| MetalError::InvalidArgument {
                message: format!("cannot stat Metal IO file `{}`: {err}", path.display()),
            })?;

            if !meta.is_file() {
                return Err(MetalError::InvalidArgument {
                    message: format!("Metal IO path `{}` is not a regular file", path.display()),
                });
            }

            let raw = self.raw.open_io_file(path)?;
            Ok(MetalIoFileHandle::from_raw(
                raw,
                path.to_path_buf(),
                meta.len(),
            ))
        }

        #[inline]
        pub(crate) fn max_threadgroup_memory_bytes(&self) -> usize {
            self.info.max_threadgroup_memory_bytes
        }

        /// Configure (or disable with `None`) the default directory used for persistent on-disk
        /// `MTLBinaryArchive` pipeline caching.
        ///
        /// Defaults to the value of `CAULDRUN_METAL_CACHE_DIR` if set at initialization.
        pub fn set_binary_archive_cache_dir(&self, dir: Option<PathBuf>) {
            let mut guard = self
                .binary_archive_dir
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *guard = dir;
        }

        /// Return the configured persistent `MTLBinaryArchive` cache directory, if any.
        pub fn binary_archive_cache_dir(&self) -> Option<PathBuf> {
            let guard = self
                .binary_archive_dir
                .read()
                .unwrap_or_else(|e| e.into_inner());
            guard.clone()
        }

        /// Total number of on-disk `MTLBinaryArchive` hits observed on this context.
        #[inline]
        pub fn binary_archive_hits(&self) -> u64 {
            self.binary_archive_hits.load(Ordering::Relaxed)
        }

        /// Total number of on-disk `MTLBinaryArchive` misses (cold compiles) on this context.
        #[inline]
        pub fn binary_archive_misses(&self) -> u64 {
            self.binary_archive_misses.load(Ordering::Relaxed)
        }

        fn binary_archive_path(
            &self,
            cache_dir: &Path,
            msl_source: &str,
            fn_names: &[&str],
            fast_math: bool,
        ) -> PathBuf {
            let mut sorted: Vec<&str> = fn_names.to_vec();
            sorted.sort_unstable();

            let mut h = Sha256::new();
            h.update_len_prefixed(b"cauldrun-metal-binarchive-v1");
            h.update_len_prefixed(self.info.name.as_bytes());
            h.update_len_prefixed(self.info.os_build.as_bytes());
            h.update(&[u8::from(fast_math)]);
            h.update_len_prefixed(msl_source.as_bytes());

            for name in sorted {
                h.update_len_prefixed(name.as_bytes());
            }

            let hex = h.finalize_hex();
            cache_dir.join(format!("{hex}.metallib.archive"))
        }

        /// Allocate a `16 KiB`-page-aligned `MTLResourceStorageModeShared` buffer.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] on size overflow or
        /// [`MetalError::AllocationFailed`] if Metal fails to allocate the buffer.
        pub fn alloc_shared_bytes(
            &self,
            min_bytes: usize,
        ) -> Result<SharedMetalBuffer, MetalError> {
            self.alloc_buffer_with_options(min_bytes, MetalBufferOptions::shared())
        }

        /// Allocate a `16 KiB`-page-aligned Metal buffer with explicit [`MetalBufferOptions`]
        /// (`StorageModeShared` or `StorageModePrivate`, and `Default` / `Untracked` / `Tracked`
        /// hazard tracking).
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] on size overflow or
        /// [`MetalError::AllocationFailed`] if Metal fails to allocate the buffer.
        pub fn alloc_buffer_with_options(
            &self,
            min_bytes: usize,
            options: MetalBufferOptions,
        ) -> Result<SharedMetalBuffer, MetalError> {
            let aligned = allocation_size(min_bytes)?;
            let is_private = matches!(options.storage_mode, crate::MetalStorageMode::Private);
            let raw_buf = self.raw.alloc_buffer_with_options(
                aligned,
                options.to_raw_options(),
                is_private,
            )?;
            Ok(SharedMetalBuffer::from_raw(raw_buf, min_bytes, options))
        }

        /// Allocate a `16 KiB`-page-aligned `StorageModeShared` buffer with
        /// `MTLResourceHazardTrackingModeUntracked`.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] on size overflow or
        /// [`MetalError::AllocationFailed`] if allocation fails.
        pub fn alloc_shared_untracked_bytes(
            &self,
            min_bytes: usize,
        ) -> Result<SharedMetalBuffer, MetalError> {
            self.alloc_buffer_with_options(min_bytes, MetalBufferOptions::shared_untracked())
        }

        /// Allocate a `16 KiB`-page-aligned `MTLResourceStorageModePrivate` GPU-only buffer.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] on size overflow or
        /// [`MetalError::AllocationFailed`] if allocation fails.
        pub fn alloc_private_bytes(
            &self,
            min_bytes: usize,
        ) -> Result<SharedMetalBuffer, MetalError> {
            self.alloc_buffer_with_options(min_bytes, MetalBufferOptions::private())
        }

        /// Allocate a `16 KiB`-page-aligned `MTLResourceStorageModePrivate` GPU-only buffer
        /// sized for at least `len` elements of `T`.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] on byte-length overflow or
        /// [`MetalError::AllocationFailed`] if allocation fails.
        pub fn alloc_private<T: Copy>(&self, len: usize) -> Result<SharedMetalBuffer, MetalError> {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                MetalError::InvalidArgument {
                    message: "private allocation element count overflow".into(),
                }
            })?;
            self.alloc_private_bytes(bytes)
        }

        /// Create a new [`MetalEvent`] (`id<MTLEvent>`) for GPU-side cross-command-buffer
        /// synchronization without CPU roundtrips.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::Unavailable`] if `MTLEvent` is unsupported or
        /// [`MetalError::ExecutionFailed`] if event creation fails.
        pub fn create_event(&self) -> Result<MetalEvent, MetalError> {
            let raw = self.raw.create_event()?;
            Ok(MetalEvent::from_raw(raw))
        }

        /// Create a new [`MetalSharedEvent`] (`id<MTLSharedEvent>`) supporting cross-queue
        /// GPU↔GPU and zero-spin CPU↔GPU synchronization.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::Unavailable`] if `MTLSharedEvent` is unsupported or
        /// [`MetalError::ExecutionFailed`] if shared event creation fails.
        pub fn create_shared_event(&self) -> Result<MetalSharedEvent, MetalError> {
            let raw = self.raw.create_shared_event()?;
            Ok(MetalSharedEvent::from_raw(raw))
        }

        /// Copy `byte_len` bytes between any two Metal buffers (including `Shared <-> Private`)
        /// via a synchronous `MTLBlitCommandEncoder` command buffer.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] if the source or destination ranges exceed
        /// buffer capacity, or [`MetalError::ExecutionFailed`] if the blit command buffer fails.
        pub fn blit_copy(
            &self,
            src: &SharedMetalBuffer,
            src_offset: usize,
            dst: &SharedMetalBuffer,
            dst_offset: usize,
            byte_len: usize,
        ) -> Result<(), MetalError> {
            let src_end =
                src_offset
                    .checked_add(byte_len)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "blit_copy source range overflow".into(),
                    })?;
            let dst_end =
                dst_offset
                    .checked_add(byte_len)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "blit_copy destination range overflow".into(),
                    })?;

            if src_end > src.byte_len() || dst_end > dst.byte_len() {
                return Err(MetalError::InvalidArgument {
                    message: format!(
                        "blit_copy range out of bounds (src_end={src_end}/{} dst_end={dst_end}/{})",
                        src.byte_len(),
                        dst.byte_len()
                    ),
                });
            }

            self.raw.blit_copy_buffer(
                src.raw_buffer(),
                src_offset,
                dst.raw_buffer(),
                dst_offset,
                byte_len,
            )
        }

        /// Allocate a `16 KiB`-page-aligned shared buffer sized for at least `len` elements of `T`.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] on byte-length overflow or propagates errors
        /// from [`Self::alloc_shared_bytes`].
        pub fn alloc_shared<T: Copy>(&self, len: usize) -> Result<SharedMetalBuffer, MetalError> {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                MetalError::InvalidArgument {
                    message: "allocation element count overflow".into(),
                }
            })?;
            self.alloc_shared_bytes(bytes)
        }

        /// Allocate a `16 KiB`-page-aligned shared buffer and copy `data` into it.
        ///
        /// Empty slices still allocate a minimal zero-initialized buffer so callers can bind the
        /// returned handle unconditionally to Metal compute arguments.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] or [`MetalError::AllocationFailed`] if
        /// allocation or copying fails.
        pub fn upload_shared<T: MetalPod>(
            &self,
            data: &[T],
        ) -> Result<SharedMetalBuffer, MetalError> {
            let mut buf = self.alloc_shared::<T>(data.len().max(1))?;
            if !data.is_empty() {
                buf.write_slice(data)?;
            }
            Ok(buf)
        }

        /// Compile (or fetch from cache) a Metal compute pipeline from inline MSL source.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::CompileFailed`] or [`MetalError::FunctionNotFound`] if the MSL
        /// library or compute pipeline state cannot be compiled.
        pub fn get_or_compile_pipeline(
            &self,
            cache_key: &str,
            msl_source: &str,
            fn_name: &str,
        ) -> Result<Arc<MetalPipeline>, MetalError> {
            let mut pipes =
                self.compile_library_kernels_with_options(cache_key, msl_source, &[fn_name], true)?;
            Ok(pipes.pop().expect("single requested kernel"))
        }

        /// Compile (or fetch from cache) multiple kernel entry points from ONE shared MSL library
        /// source (minimizing `newLibraryWithSource` invocations), with `fast_math = true`.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::CompileFailed`] or [`MetalError::FunctionNotFound`] if compilation
        /// or kernel lookup fails.
        pub fn compile_library_kernels(
            &self,
            cache_prefix: &str,
            msl_source: &str,
            fn_names: &[&str],
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            self.compile_library_kernels_with_options(cache_prefix, msl_source, fn_names, true)
        }

        /// Compile (or fetch from cache) multiple kernel entry points from ONE shared MSL library
        /// source with explicit `MTLCompileOptions.fastMathEnabled` control (`fast_math = false`
        /// preserves strict IEEE-754 rounding required by Knuth/Dekker `ds_float2` transforms).
        ///
        /// Automatically uses the persistent `MTLBinaryArchive` cache directory configured via
        /// [`Self::set_binary_archive_cache_dir`] or `CAULDRUN_METAL_CACHE_DIR` when present.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::CompileFailed`] or [`MetalError::FunctionNotFound`] if compilation
        /// or kernel lookup fails.
        pub fn compile_library_kernels_with_options(
            &self,
            cache_prefix: &str,
            msl_source: &str,
            fn_names: &[&str],
            fast_math: bool,
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            if let Some(dir) = self.binary_archive_cache_dir() {
                return self.compile_library_kernels_cached(
                    &dir,
                    cache_prefix,
                    msl_source,
                    fn_names,
                    fast_math,
                );
            }

            self.compile_library_kernels_inner(None, cache_prefix, msl_source, fn_names, fast_math)
        }

        /// Compile (or fetch from in-memory cache or on-disk `MTLBinaryArchive` under `cache_dir`)
        /// multiple kernel entry points from ONE shared MSL library source.
        ///
        /// Archive files are keyed by a deterministic SHA-256 digest of `(device_name, os_build,
        /// fast_math, msl_source, sorted fn_names)` and written atomically via temp-file rename.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::CompileFailed`] or [`MetalError::FunctionNotFound`] if compilation
        /// or kernel lookup fails.
        pub fn compile_library_kernels_cached(
            &self,
            cache_dir: &Path,
            cache_prefix: &str,
            msl_source: &str,
            fn_names: &[&str],
            fast_math: bool,
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            self.compile_library_kernels_inner(
                Some(cache_dir),
                cache_prefix,
                msl_source,
                fn_names,
                fast_math,
            )
        }

        fn compile_library_kernels_inner(
            &self,
            cache_dir: Option<&Path>,
            cache_prefix: &str,
            msl_source: &str,
            fn_names: &[&str],
            fast_math: bool,
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            let source: Arc<str> = Arc::from(msl_source);
            let key_for = |name: &str| {
                (
                    cache_prefix.to_owned(),
                    Arc::clone(&source),
                    name.to_owned(),
                    fast_math,
                )
            };

            if let Ok(guard) = self.pipelines.read() {
                let mut cached = Vec::with_capacity(fn_names.len());
                let mut all_hit = true;

                for &name in fn_names {
                    let key = key_for(name);
                    if let Some(p) = guard.get(&key) {
                        cached.push(Arc::clone(p));
                    } else {
                        all_hit = false;
                        break;
                    }
                }

                if all_hit {
                    return Ok(cached);
                }
            }

            let lib = self
                .raw
                .compile_library(cache_prefix, msl_source, fast_math)?;

            let mut out = Vec::with_capacity(fn_names.len());
            if let Some(dir) = cache_dir {
                let archive_path = self.binary_archive_path(dir, msl_source, fn_names, fast_math);
                let (raw_pipes, hit) =
                    self.raw
                        .create_compute_pipelines_cached(&lib, fn_names, &archive_path)?;

                if hit {
                    self.binary_archive_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.binary_archive_misses.fetch_add(1, Ordering::Relaxed);
                }

                for raw_pipe in raw_pipes {
                    out.push(Arc::new(MetalPipeline { inner: raw_pipe }));
                }
            } else {
                for &fn_name in fn_names {
                    let raw_pipe = self.raw.create_compute_pipeline(&lib, fn_name)?;
                    out.push(Arc::new(MetalPipeline { inner: raw_pipe }));
                }
            }

            if let Ok(mut guard) = self.pipelines.write() {
                for (&fn_name, pipe) in fn_names.iter().zip(out.iter_mut()) {
                    let key = key_for(fn_name);
                    let entry = guard.entry(key).or_insert_with(|| Arc::clone(pipe));
                    *pipe = Arc::clone(entry);
                }
            }

            Ok(out)
        }

        /// Load compute pipelines from a precompiled Apple `.metallib` binary payload.
        ///
        /// Loaded pipelines are cached in memory by `(cache_prefix, sha256(metallib_bytes), fn_name)`.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] if `metallib_bytes` is empty, or
        /// [`MetalError::CompileFailed`] / [`MetalError::FunctionNotFound`] if the binary library
        /// cannot be loaded or an entry point is missing.
        pub fn load_metallib_bytes(
            &self,
            cache_prefix: &str,
            metallib_bytes: &[u8],
            fn_names: &[&str],
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            if metallib_bytes.is_empty() {
                return Err(MetalError::InvalidArgument {
                    message: "metallib byte buffer must not be empty".into(),
                });
            }

            let mut h = Sha256::new();
            h.update_len_prefixed(b"cauldrun-metallib-v1");
            h.update(metallib_bytes);
            let digest: Arc<str> = Arc::from(h.finalize_hex());

            let key_for = |name: &str| {
                (
                    cache_prefix.to_owned(),
                    Arc::clone(&digest),
                    name.to_owned(),
                    true,
                )
            };

            if let Ok(guard) = self.pipelines.read() {
                let mut cached = Vec::with_capacity(fn_names.len());
                let mut all_hit = true;

                for &name in fn_names {
                    let key = key_for(name);
                    if let Some(p) = guard.get(&key) {
                        cached.push(Arc::clone(p));
                    } else {
                        all_hit = false;
                        break;
                    }
                }

                if all_hit {
                    return Ok(cached);
                }
            }

            let lib = self
                .raw
                .load_library_from_bytes(cache_prefix, metallib_bytes)?;

            let mut out = Vec::with_capacity(fn_names.len());
            for &fn_name in fn_names {
                let raw_pipe = self.raw.create_compute_pipeline(&lib, fn_name)?;
                out.push(Arc::new(MetalPipeline { inner: raw_pipe }));
            }

            if let Ok(mut guard) = self.pipelines.write() {
                for (&fn_name, pipe) in fn_names.iter().zip(out.iter_mut()) {
                    let key = key_for(fn_name);
                    let entry = guard.entry(key).or_insert_with(|| Arc::clone(pipe));
                    *pipe = Arc::clone(entry);
                }
            }

            Ok(out)
        }
    }
}

#[cfg(not(all(target_vendor = "apple", not(miri))))]
mod imp {
    use super::*;

    /// Cross-platform fallback stub for [`MetalPipeline`] on non-Apple or Miri targets.
    #[derive(Debug)]
    pub struct MetalPipeline;

    impl MetalPipeline {
        /// Maximum number of threads in one group for this pipeline.
        #[inline]
        pub fn max_threads_per_threadgroup(&self) -> usize {
            0
        }

        /// Number of threads executing together in a SIMD group.
        #[inline]
        pub fn thread_execution_width(&self) -> usize {
            0
        }

        /// Return a single lane on targets without Metal.
        #[inline]
        pub fn recommended_1d_threadgroup(&self, _total_threads: usize) -> usize {
            1
        }
    }

    /// Cross-platform fallback stub for [`MetalContext`] on non-Apple or Miri targets.
    pub struct MetalContext;

    impl MetalContext {
        /// Return `None` on targets without Metal.
        #[inline]
        pub fn global() -> Option<&'static Self> {
            cauldrun_core::accelerator::register_metal_uma_probe(|| false);
            None
        }

        /// Return `false` on targets without Metal.
        #[inline]
        pub fn is_available() -> bool {
            false
        }

        /// Name reported by the selected device.
        #[inline]
        pub fn device_name(&self) -> &str {
            ""
        }

        /// Whether the device shares physical memory with the CPU.
        #[inline]
        pub fn has_unified_memory(&self) -> bool {
            false
        }

        /// Recommended working-set limit in bytes reported by the device.
        #[inline]
        pub fn recommended_max_working_set_size(&self) -> u64 {
            0
        }

        /// Return `false` on targets without Metal.
        #[inline]
        pub fn supports_fp16_wmma(&self) -> bool {
            false
        }

        /// Return `false` on targets without Metal.
        #[inline]
        pub fn supports_bf16_wmma(&self) -> bool {
            false
        }

        /// Return `false` on targets without Metal.
        #[inline]
        pub fn supports_timestamp_counter_sampling(&self) -> bool {
            false
        }

        /// Return `false` on targets without Metal.
        #[inline]
        pub fn supports_io_command_queue(&self) -> bool {
            false
        }

        /// Direct Metal I/O queue creation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn create_io_queue(
            &self,
            _priority: MetalIoPriority,
        ) -> Result<MetalIoQueue, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Direct Metal I/O file opening is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn open_io_file(&self, _path: &Path) -> Result<MetalIoFileHandle, MetalError> {
            Err(MetalError::Unavailable)
        }

        #[inline]
        pub(crate) fn max_threadgroup_memory_bytes(&self) -> usize {
            0
        }

        /// No-op on targets without Metal.
        pub fn set_binary_archive_cache_dir(&self, _dir: Option<PathBuf>) {}

        /// Always returns `None` on targets without Metal.
        pub fn binary_archive_cache_dir(&self) -> Option<PathBuf> {
            None
        }

        /// Always returns `0` on targets without Metal.
        #[inline]
        pub fn binary_archive_hits(&self) -> u64 {
            0
        }

        /// Always returns `0` on targets without Metal.
        #[inline]
        pub fn binary_archive_misses(&self) -> u64 {
            0
        }

        /// Byte-buffer allocation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn alloc_shared_bytes(
            &self,
            _min_bytes: usize,
        ) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Option-configured buffer allocation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn alloc_buffer_with_options(
            &self,
            _min_bytes: usize,
            _options: MetalBufferOptions,
        ) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Untracked shared buffer allocation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn alloc_shared_untracked_bytes(
            &self,
            _min_bytes: usize,
        ) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Private buffer allocation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn alloc_private_bytes(
            &self,
            _min_bytes: usize,
        ) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Typed private buffer allocation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn alloc_private<T: Copy>(&self, _len: usize) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Event creation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn create_event(&self) -> Result<MetalEvent, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Shared event creation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn create_shared_event(&self) -> Result<MetalSharedEvent, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Blit copy is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn blit_copy(
            &self,
            _src: &SharedMetalBuffer,
            _src_offset: usize,
            _dst: &SharedMetalBuffer,
            _dst_offset: usize,
            _byte_len: usize,
        ) -> Result<(), MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Typed buffer allocation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn alloc_shared<T: Copy>(&self, _len: usize) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Typed buffer upload is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn upload_shared<T: MetalPod>(
            &self,
            _data: &[T],
        ) -> Result<SharedMetalBuffer, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Pipeline compilation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn get_or_compile_pipeline(
            &self,
            _cache_key: &str,
            _msl_source: &str,
            _fn_name: &str,
        ) -> Result<Arc<MetalPipeline>, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Library compilation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn compile_library_kernels(
            &self,
            _cache_prefix: &str,
            _msl_source: &str,
            _fn_names: &[&str],
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Library compilation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn compile_library_kernels_with_options(
            &self,
            _cache_prefix: &str,
            _msl_source: &str,
            _fn_names: &[&str],
            _fast_math: bool,
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Cached library compilation is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn compile_library_kernels_cached(
            &self,
            _cache_dir: &Path,
            _cache_prefix: &str,
            _msl_source: &str,
            _fn_names: &[&str],
            _fast_math: bool,
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Precompiled `.metallib` loading is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn load_metallib_bytes(
            &self,
            _cache_prefix: &str,
            _metallib_bytes: &[u8],
            _fn_names: &[&str],
        ) -> Result<Vec<Arc<MetalPipeline>>, MetalError> {
            Err(MetalError::Unavailable)
        }
    }
}

pub use imp::{MetalContext, MetalPipeline};
