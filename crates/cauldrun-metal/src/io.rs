//! Direct NVMe-to-Metal Unified Memory DMA via Apple's `MTLIOCommandQueue` ([`MetalIoQueue`],
//! [`MetalIoFileHandle`], [`MetalIoPriority`], [`MetalIoLoadRange`], [`MetalIoStats`]).
//!
//! Loads binary file slices straight from NVMe storage into [`SharedMetalBuffer`] memory with
//! zero intermediate CPU bounce buffers. On non-Apple targets, under Miri, or on older macOS
//! versions lacking `MTLIOCommandQueue`, all constructors gracefully return
//! [`MetalError::Unavailable`].
#![deny(unsafe_op_in_unsafe_fn)]

use crate::{MetalError, SharedMetalBuffer};
use std::path::{Path, PathBuf};

/// Priority hint configured on a [`MetalIoQueue`] (`MTLIOPriority`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalIoPriority {
    /// High-priority I/O scheduling (`MTLIOPriorityHigh`).
    High,
    /// Standard default I/O scheduling (`MTLIOPriorityNormal`).
    #[default]
    Normal,
    /// Background low-priority I/O scheduling (`MTLIOPriorityLow`).
    Low,
}

impl MetalIoPriority {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    #[inline]
    pub(crate) const fn to_raw(self) -> isize {
        use crate::ffi::{MTL_IO_PRIORITY_HIGH, MTL_IO_PRIORITY_LOW, MTL_IO_PRIORITY_NORMAL};

        match self {
            Self::High => MTL_IO_PRIORITY_HIGH,
            Self::Normal => MTL_IO_PRIORITY_NORMAL,
            Self::Low => MTL_IO_PRIORITY_LOW,
        }
    }
}

/// Single byte-range load specification for batched [`MetalIoQueue::load_ranges_into_shared_buffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalIoLoadRange {
    /// Byte offset inside the source [`MetalIoFileHandle`].
    pub file_offset: u64,
    /// Byte offset inside the destination [`SharedMetalBuffer`].
    pub dst_offset: usize,
    /// Number of bytes to DMA-load from storage into the Metal buffer.
    pub byte_len: usize,
}

impl MetalIoLoadRange {
    /// Construct a [`MetalIoLoadRange`] copying `byte_len` bytes from `file_offset` into
    /// `dst_offset`.
    #[inline]
    pub const fn new(file_offset: u64, dst_offset: usize, byte_len: usize) -> Self {
        Self {
            file_offset,
            dst_offset,
            byte_len,
        }
    }
}

/// Cumulative telemetry snapshot recorded by a [`MetalIoQueue`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalIoStats {
    /// Total `MTLIOCommandBuffer` submissions completed.
    pub commands_submitted: u64,
    /// Total individual non-empty `loadBuffer:` range operations completed.
    pub load_ops: u64,
    /// Total bytes transferred directly from storage into Metal buffers.
    pub bytes_loaded: u64,
    /// Cumulative wall-clock time spent across completed DMA submissions, in microseconds.
    pub total_elapsed_us: u64,
}

impl MetalIoStats {
    /// Compute the observed effective aggregate DMA throughput in `GB/s` (`10^9` bytes/sec),
    /// returning `0.0` if no time or bytes have been recorded.
    #[inline]
    pub fn average_bandwidth_gbps(&self) -> f64 {
        if self.bytes_loaded == 0 || self.total_elapsed_us == 0 {
            return 0.0;
        }

        let secs = (self.total_elapsed_us as f64) * 1e-6;
        (self.bytes_loaded as f64) / secs / 1e9
    }
}

#[cfg(all(target_vendor = "apple", not(miri)))]
mod imp {
    use super::*;
    use crate::ffi::{RawIoFileHandle, RawIoLoadRange, RawIoQueue};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    #[derive(Default)]
    struct AtomicIoStats {
        commands_submitted: AtomicU64,
        load_ops: AtomicU64,
        bytes_loaded: AtomicU64,
        total_elapsed_us: AtomicU64,
    }

    impl AtomicIoStats {
        fn record(&self, load_ops: u64, bytes_loaded: u64, elapsed_us: u64) {
            self.commands_submitted.fetch_add(1, Ordering::Relaxed);
            self.load_ops.fetch_add(load_ops, Ordering::Relaxed);
            self.bytes_loaded.fetch_add(bytes_loaded, Ordering::Relaxed);
            self.total_elapsed_us
                .fetch_add(elapsed_us, Ordering::Relaxed);
        }

        fn snapshot(&self) -> MetalIoStats {
            MetalIoStats {
                commands_submitted: self.commands_submitted.load(Ordering::Relaxed),
                load_ops: self.load_ops.load(Ordering::Relaxed),
                bytes_loaded: self.bytes_loaded.load(Ordering::Relaxed),
                total_elapsed_us: self.total_elapsed_us.load(Ordering::Relaxed),
            }
        }
    }

    /// Open Metal I/O file handle (`id<MTLIOFileHandle>`) backing zero-bounce NVMe DMA reads.
    pub struct MetalIoFileHandle {
        raw: RawIoFileHandle,
        path: PathBuf,
        file_len: u64,
    }

    impl std::fmt::Debug for MetalIoFileHandle {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MetalIoFileHandle")
                .field("path", &self.path)
                .field("file_len", &self.file_len)
                .finish()
        }
    }

    impl MetalIoFileHandle {
        pub(crate) fn from_raw(raw: RawIoFileHandle, path: PathBuf, file_len: u64) -> Self {
            Self {
                raw,
                path,
                file_len,
            }
        }

        #[inline]
        pub(crate) fn raw_handle(&self) -> &RawIoFileHandle {
            &self.raw
        }

        /// Filesystem path opened by this handle.
        #[inline]
        pub fn path(&self) -> &Path {
            &self.path
        }

        /// File size in bytes observed when this handle was opened.
        #[inline]
        pub const fn file_len(&self) -> u64 {
            self.file_len
        }
    }

    /// Apple Metal `MTLIOCommandQueue` handle streaming bytes directly from NVMe into
    /// [`SharedMetalBuffer`] memory with zero CPU bounce copies.
    pub struct MetalIoQueue {
        raw: RawIoQueue,
        priority: MetalIoPriority,
        stats: AtomicIoStats,
    }

    impl std::fmt::Debug for MetalIoQueue {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MetalIoQueue")
                .field("priority", &self.priority)
                .field("stats", &self.stats())
                .finish()
        }
    }

    impl MetalIoQueue {
        pub(crate) fn from_raw(raw: RawIoQueue, priority: MetalIoPriority) -> Self {
            Self {
                raw,
                priority,
                stats: AtomicIoStats::default(),
            }
        }

        /// Priority configured for this Metal I/O queue.
        #[inline]
        pub const fn priority(&self) -> MetalIoPriority {
            self.priority
        }

        /// Capture a cumulative [`MetalIoStats`] snapshot for this queue.
        #[inline]
        pub fn stats(&self) -> MetalIoStats {
            self.stats.snapshot()
        }

        /// DMA-load `byte_len` bytes directly from `file` at `file_offset` into `dst` at
        /// `dst_offset` with zero CPU bounce copies, waiting synchronously for completion.
        ///
        /// Taking `&mut SharedMetalBuffer` enforces exclusive ownership while the NVMe DMA engine
        /// writes into the buffer's pages.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] if the source or destination byte ranges
        /// overflow or exceed `file.file_len()` / `dst.logical_bytes()`, or
        /// [`MetalError::ExecutionFailed`] if the `MTLIOCommandBuffer` fails.
        pub fn load_into_shared_buffer(
            &self,
            file: &MetalIoFileHandle,
            file_offset: u64,
            dst: &mut SharedMetalBuffer,
            dst_offset: usize,
            byte_len: usize,
        ) -> Result<(), MetalError> {
            let range = MetalIoLoadRange {
                file_offset,
                dst_offset,
                byte_len,
            };
            let _ = self.load_ranges_into_shared_buffer(file, dst, &[range])?;
            Ok(())
        }

        /// Encode a batch of non-overlapping file-to-buffer DMA ranges into a single
        /// `MTLIOCommandBuffer`, commit once, and wait for completion.
        ///
        /// Returns the total number of bytes loaded across all ranges.
        ///
        /// # Errors
        ///
        /// Returns [`MetalError::InvalidArgument`] if any range exceeds `file.file_len()` or
        /// `dst.logical_bytes()`, or [`MetalError::ExecutionFailed`] if the DMA transfer fails.
        pub fn load_ranges_into_shared_buffer(
            &self,
            file: &MetalIoFileHandle,
            dst: &mut SharedMetalBuffer,
            ranges: &[MetalIoLoadRange],
        ) -> Result<usize, MetalError> {
            const INLINE_CAP: usize = 16;

            let mut inline_buf = [RawIoLoadRange {
                file_offset: 0,
                dst_offset: 0,
                byte_len: 0,
            }; INLINE_CAP];
            let mut inline_len = 0usize;
            let mut heap_buf: Vec<RawIoLoadRange> = Vec::new();
            let use_heap = ranges.len() > INLINE_CAP;

            if use_heap {
                heap_buf.reserve(ranges.len());
            }

            let mut total_bytes: usize = 0;

            for range in ranges {
                let file_end = range
                    .file_offset
                    .checked_add(range.byte_len as u64)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "MetalIoQueue file range overflow".into(),
                    })?;

                if file_end > file.file_len() {
                    return Err(MetalError::InvalidArgument {
                        message: format!(
                            "MetalIoQueue file read out of bounds ({file_end} > {})",
                            file.file_len()
                        ),
                    });
                }

                let dst_end = range
                    .dst_offset
                    .checked_add(range.byte_len)
                    .ok_or_else(|| MetalError::InvalidArgument {
                        message: "MetalIoQueue destination range overflow".into(),
                    })?;

                if dst_end > dst.logical_bytes() {
                    return Err(MetalError::InvalidArgument {
                        message: format!(
                            "MetalIoQueue destination buffer out of bounds ({dst_end} > {})",
                            dst.logical_bytes()
                        ),
                    });
                }

                let file_off_usize = usize::try_from(range.file_offset).map_err(|_| {
                    MetalError::InvalidArgument {
                        message: "MetalIoQueue file offset exceeds platform usize".into(),
                    }
                })?;

                if range.byte_len == 0 {
                    continue;
                }

                total_bytes = total_bytes.checked_add(range.byte_len).ok_or_else(|| {
                    MetalError::InvalidArgument {
                        message: "MetalIoQueue total batch byte length overflow".into(),
                    }
                })?;

                let raw_range = RawIoLoadRange {
                    file_offset: file_off_usize,
                    dst_offset: range.dst_offset,
                    byte_len: range.byte_len,
                };

                if use_heap {
                    heap_buf.push(raw_range);
                } else {
                    inline_buf[inline_len] = raw_range;
                    inline_len += 1;
                }
            }

            let slice: &[RawIoLoadRange] = if use_heap {
                &heap_buf
            } else {
                &inline_buf[..inline_len]
            };

            if slice.is_empty() {
                return Ok(0);
            }

            let t0 = Instant::now();
            self.raw
                .load_ranges_into_buffer(file.raw_handle(), dst.raw_buffer_mut(), slice)?;
            let elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

            self.stats
                .record(slice.len() as u64, total_bytes as u64, elapsed_us);

            Ok(total_bytes)
        }
    }
}

#[cfg(not(all(target_vendor = "apple", not(miri))))]
mod imp {
    use super::*;

    /// Cross-platform fallback stub for [`MetalIoFileHandle`] on non-Apple or Miri targets.
    #[derive(Debug)]
    pub struct MetalIoFileHandle {
        path: PathBuf,
        file_len: u64,
    }

    impl MetalIoFileHandle {
        /// Filesystem path opened by this handle.
        #[inline]
        pub fn path(&self) -> &Path {
            &self.path
        }

        /// File size in bytes observed when this handle was opened.
        #[inline]
        pub const fn file_len(&self) -> u64 {
            self.file_len
        }
    }

    /// Cross-platform fallback stub for [`MetalIoQueue`] on non-Apple or Miri targets.
    #[derive(Debug)]
    pub struct MetalIoQueue {
        priority: MetalIoPriority,
    }

    impl MetalIoQueue {
        /// Priority configured for this Metal I/O queue.
        #[inline]
        pub const fn priority(&self) -> MetalIoPriority {
            self.priority
        }

        /// Return zeroed telemetry on targets without Metal.
        #[inline]
        pub fn stats(&self) -> MetalIoStats {
            MetalIoStats::default()
        }

        /// Direct Metal I/O loading is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn load_into_shared_buffer(
            &self,
            _file: &MetalIoFileHandle,
            _file_offset: u64,
            _dst: &mut SharedMetalBuffer,
            _dst_offset: usize,
            _byte_len: usize,
        ) -> Result<(), MetalError> {
            Err(MetalError::Unavailable)
        }

        /// Batched direct Metal I/O loading is unavailable on this target.
        ///
        /// # Errors
        ///
        /// Always returns [`MetalError::Unavailable`].
        pub fn load_ranges_into_shared_buffer(
            &self,
            _file: &MetalIoFileHandle,
            _dst: &mut SharedMetalBuffer,
            _ranges: &[MetalIoLoadRange],
        ) -> Result<usize, MetalError> {
            Err(MetalError::Unavailable)
        }
    }
}

pub use imp::{MetalIoFileHandle, MetalIoQueue};
