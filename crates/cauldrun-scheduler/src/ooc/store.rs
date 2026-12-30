//! Block storage trait ([`OocBlockStore`]), zero-dependency OS positional [`FileBlockStore`],
//! deterministic latency-injectable [`MemoryBlockStore`], [`OocPageId`], and [`OocError`].
#![deny(unsafe_op_in_unsafe_fn)]

use super::platform;
use cauldrun_core::MemoryBudgetExceeded;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Logical page identifier addressed by an [`super::OocPager`] and its [`OocBlockStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OocPageId(pub u64);

impl OocPageId {
    /// Construct a page identifier from a raw zero-based page index.
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the underlying zero-based page index.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Return the exact byte offset (`self.0 * page_size`) in a flat block store, or `None` on
    /// `u64` overflow.
    #[inline]
    pub const fn byte_offset(self, page_size: usize) -> Option<u64> {
        self.0.checked_mul(page_size as u64)
    }
}

/// Errors returned by [`super::OocPager`] and [`OocBlockStore`] operations.
#[non_exhaustive]
#[derive(Debug)]
pub enum OocError {
    /// Invalid pager or block-store configuration parameter.
    InvalidConfig {
        /// Human-readable description of the configuration error.
        message: String,
    },

    /// Every resident frame in the pager is currently pinned and no additional [`cauldrun_core::MemoryBudget`]
    /// headroom is available to load another page.
    AllPagesPinned {
        /// Number of resident frames simultaneously pinned when eviction was attempted.
        resident_pages: usize,
    },

    /// `cauldrun_core::MemoryBudget` rejected a frame reservation and the pager had no unpinned
    /// resident frames left to evict.
    BudgetExceeded(MemoryBudgetExceeded),

    /// Caller buffer or pager `page_size` did not match the backing [`OocBlockStore::page_size`].
    PageSizeMismatch {
        /// Expected page size in bytes.
        expected: usize,
        /// Actual buffer or configured page size in bytes.
        actual: usize,
    },

    /// Requested page index exceeds the fixed bounds of a finite backing store.
    PageOutOfRange {
        /// Out-of-bounds page identifier.
        page_id: OocPageId,
        /// Maximum valid page count (`0..page_count`).
        page_count: usize,
    },

    /// Underlying filesystem or block-store I/O failure.
    Io {
        /// Label identifying the failing I/O operation.
        operation: &'static str,
        /// Underlying OS error.
        source: io::Error,
    },
}

impl fmt::Display for OocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { message } => write!(f, "invalid OocPager config: {message}"),
            Self::AllPagesPinned { resident_pages } => write!(
                f,
                "cannot load page: all {resident_pages} resident pages are currently pinned"
            ),
            Self::BudgetExceeded(err) => write!(f, "OocPager memory budget exceeded: {err}"),
            Self::PageSizeMismatch { expected, actual } => write!(
                f,
                "OocPager page size mismatch: expected {expected} bytes, got {actual} bytes"
            ),
            Self::PageOutOfRange {
                page_id,
                page_count,
            } => write!(
                f,
                "OocPageId({}) out of range for store with {page_count} pages",
                page_id.0
            ),
            Self::Io { operation, source } => {
                write!(f, "OocBlockStore I/O error during {operation}: {source}")
            }
        }
    }
}

impl std::error::Error for OocError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::BudgetExceeded(err) => Some(err),
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Fixed-page-size backing block store powering an [`super::OocPager`].
///
/// Implementations must be safe to call concurrently from foreground demand-miss threads and
/// background prefetch worker threads, and should avoid steady-state heap allocations inside
/// [`Self::read_page`], [`Self::write_page`], and [`Self::flush`].
pub trait OocBlockStore: Send + Sync {
    /// Fixed byte size of every page in this store (`> 0`).
    fn page_size(&self) -> usize;

    /// Read the full contents of `page_id` into `dst` (`dst.len() == self.page_size()`).
    ///
    /// # Errors
    ///
    /// Returns [`OocError::PageSizeMismatch`], [`OocError::PageOutOfRange`], or [`OocError::Io`]
    /// if the page cannot be read.
    fn read_page(&self, page_id: OocPageId, dst: &mut [u8]) -> Result<(), OocError>;

    /// Persist `src` (`src.len() == self.page_size()`) to `page_id`.
    ///
    /// # Errors
    ///
    /// Returns [`OocError::PageSizeMismatch`], [`OocError::PageOutOfRange`], or [`OocError::Io`]
    /// if the page cannot be written.
    fn write_page(&self, page_id: OocPageId, src: &[u8]) -> Result<(), OocError>;

    /// Flush buffered writes to durable backing storage.
    ///
    /// # Errors
    ///
    /// Returns [`OocError::Io`] if syncing the backing store fails.
    fn flush(&self) -> Result<(), OocError>;

    /// Optional best-effort hint that `page_id` will be read soon (e.g. `F_RDADVISE` /
    /// `posix_fadvise(POSIX_FADV_WILLNEED)`).
    #[inline]
    fn advise_prefetch(&self, _page_id: OocPageId) {}
}

/// Zero-dependency OS positional-I/O [`OocBlockStore`] backed by a regular file (`pread`/`pwrite`
/// + `F_NOCACHE`/`F_RDADVISE`/`posix_fadvise` on Unix; `seek_read`/`seek_write` on Windows).
///
/// Reading past the current file length zero-fills the remaining bytes of the page (sparse
/// demand-zero paging); dirty writebacks extend the file at `page_id * page_size`.
pub struct FileBlockStore {
    file: File,
    page_size: usize,
    bypass_os_cache: bool,
    #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
    io_lock: std::sync::Mutex<()>,
    reads: AtomicU64,
    writes: AtomicU64,
    flushes: AtomicU64,
}

impl fmt::Debug for FileBlockStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileBlockStore")
            .field("page_size", &self.page_size)
            .field("bypass_os_cache", &self.bypass_os_cache)
            .field("reads", &self.read_count())
            .field("writes", &self.write_count())
            .field("flushes", &self.flush_count())
            .finish()
    }
}

impl FileBlockStore {
    /// Open or create a read-write [`FileBlockStore`] at `path` with `page_size` bytes per page
    /// and OS page-cache caching enabled (with random-access / read-ahead advisory hints).
    ///
    /// # Errors
    ///
    /// Returns [`OocError::InvalidConfig`] if `page_size == 0`, or [`OocError::Io`] if opening
    /// `path` fails.
    pub fn open(path: &Path, page_size: usize) -> Result<Self, OocError> {
        Self::open_with_options(path, page_size, false)
    }

    /// Open or create a read-write [`FileBlockStore`] at `path` with explicit OS page-cache
    /// bypass control (`F_NOCACHE` on macOS, `POSIX_FADV_DONTNEED` on Linux).
    ///
    /// # Errors
    ///
    /// Returns [`OocError::InvalidConfig`] if `page_size == 0`, or [`OocError::Io`] if opening
    /// `path` fails.
    pub fn open_with_options(
        path: &Path,
        page_size: usize,
        bypass_os_cache: bool,
    ) -> Result<Self, OocError> {
        if page_size == 0 {
            return Err(OocError::InvalidConfig {
                message: "FileBlockStore page_size must be non-zero".into(),
            });
        }

        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|source| OocError::Io {
                operation: "open",
                source,
            })?;

        Self::from_file(file, page_size, bypass_os_cache)
    }

    /// Wrap an already-open [`File`] as a [`FileBlockStore`].
    ///
    /// # Errors
    ///
    /// Returns [`OocError::InvalidConfig`] if `page_size == 0`.
    pub fn from_file(
        file: File,
        page_size: usize,
        bypass_os_cache: bool,
    ) -> Result<Self, OocError> {
        if page_size == 0 {
            return Err(OocError::InvalidConfig {
                message: "FileBlockStore page_size must be non-zero".into(),
            });
        }

        platform::apply_file_cache_hints(&file, bypass_os_cache);

        Ok(Self {
            file,
            page_size,
            bypass_os_cache,
            #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
            io_lock: std::sync::Mutex::new(()),
            reads: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
        })
    }

    /// Total page reads executed through this store.
    #[inline]
    pub fn read_count(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }

    /// Total page writes executed through this store.
    #[inline]
    pub fn write_count(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    /// Total [`OocBlockStore::flush`] syncs executed through this store.
    #[inline]
    pub fn flush_count(&self) -> u64 {
        self.flushes.load(Ordering::Relaxed)
    }
}

impl OocBlockStore for FileBlockStore {
    #[inline]
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn read_page(&self, page_id: OocPageId, dst: &mut [u8]) -> Result<(), OocError> {
        if dst.len() != self.page_size {
            return Err(OocError::PageSizeMismatch {
                expected: self.page_size,
                actual: dst.len(),
            });
        }

        let offset = page_id
            .byte_offset(self.page_size)
            .ok_or_else(|| OocError::Io {
                operation: "read_page",
                source: io::Error::new(io::ErrorKind::InvalidInput, "page byte offset overflow"),
            })?;

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        let _guard = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());

        platform::read_exact_or_zero_at(&self.file, offset, dst).map_err(|source| {
            OocError::Io {
                operation: "read_page",
                source,
            }
        })?;

        self.reads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn write_page(&self, page_id: OocPageId, src: &[u8]) -> Result<(), OocError> {
        if src.len() != self.page_size {
            return Err(OocError::PageSizeMismatch {
                expected: self.page_size,
                actual: src.len(),
            });
        }

        let offset = page_id
            .byte_offset(self.page_size)
            .ok_or_else(|| OocError::Io {
                operation: "write_page",
                source: io::Error::new(io::ErrorKind::InvalidInput, "page byte offset overflow"),
            })?;

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        let _guard = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());

        platform::write_all_at(&self.file, offset, src).map_err(|source| OocError::Io {
            operation: "write_page",
            source,
        })?;

        self.writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn flush(&self) -> Result<(), OocError> {
        self.file.sync_data().map_err(|source| OocError::Io {
            operation: "flush",
            source,
        })?;

        self.flushes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn advise_prefetch(&self, page_id: OocPageId) {
        if !self.bypass_os_cache
            && let Some(offset) = page_id.byte_offset(self.page_size)
        {
            platform::advise_willneed(&self.file, offset, self.page_size);
        }
    }
}

/// Deterministic, latency-injectable, pre-allocated in-memory [`OocBlockStore`] for unit tests,
/// counting-allocator verification, and prefetch overlap benchmarks.
///
/// Allocates its full backing buffer (`page_count * page_size` bytes) once in [`Self::new`] so
/// steady-state `read_page`, `write_page`, and `flush` perform **0** heap allocations.
pub struct MemoryBlockStore {
    page_size: usize,
    page_count: usize,
    data: RwLock<Box<[u8]>>,
    read_latency_us: AtomicU64,
    write_latency_us: AtomicU64,
    reads: AtomicU64,
    writes: AtomicU64,
    flushes: AtomicU64,
}

impl fmt::Debug for MemoryBlockStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryBlockStore")
            .field("page_size", &self.page_size)
            .field("page_count", &self.page_count)
            .field(
                "read_latency_us",
                &self.read_latency_us.load(Ordering::Relaxed),
            )
            .field(
                "write_latency_us",
                &self.write_latency_us.load(Ordering::Relaxed),
            )
            .field("reads", &self.read_count())
            .field("writes", &self.write_count())
            .field("flushes", &self.flush_count())
            .finish()
    }
}

impl MemoryBlockStore {
    /// Allocate a zero-initialized [`MemoryBlockStore`] holding `page_count` pages of `page_size`
    /// bytes each with zero injected latency.
    ///
    /// # Errors
    ///
    /// Returns [`OocError::InvalidConfig`] if `page_size == 0`, `page_count == 0`, or
    /// `page_size * page_count` overflows `usize`.
    pub fn new(page_size: usize, page_count: usize) -> Result<Self, OocError> {
        Self::with_latency(page_size, page_count, Duration::ZERO, Duration::ZERO)
    }

    /// Allocate a [`MemoryBlockStore`] with deterministic injected read and write latencies
    /// (slept outside the backing lock so concurrent prefetch threads truly overlap I/O).
    ///
    /// # Errors
    ///
    /// Returns [`OocError::InvalidConfig`] if `page_size == 0`, `page_count == 0`, or total size
    /// overflows `usize`.
    pub fn with_latency(
        page_size: usize,
        page_count: usize,
        read_latency: Duration,
        write_latency: Duration,
    ) -> Result<Self, OocError> {
        if page_size == 0 || page_count == 0 {
            return Err(OocError::InvalidConfig {
                message: "MemoryBlockStore page_size and page_count must be non-zero".into(),
            });
        }

        let total = page_size
            .checked_mul(page_count)
            .ok_or_else(|| OocError::InvalidConfig {
                message: "MemoryBlockStore total byte size overflow".into(),
            })?;

        Ok(Self {
            page_size,
            page_count,
            data: RwLock::new(vec![0u8; total].into_boxed_slice()),
            read_latency_us: AtomicU64::new(read_latency.as_micros().min(u64::MAX as u128) as u64),
            write_latency_us: AtomicU64::new(write_latency.as_micros().min(u64::MAX as u128) as u64),
            reads: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
        })
    }

    /// Dynamically adjust the injected read latency.
    #[inline]
    pub fn set_read_latency(&self, latency: Duration) {
        self.read_latency_us.store(
            latency.as_micros().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }

    /// Dynamically adjust the injected write latency.
    #[inline]
    pub fn set_write_latency(&self, latency: Duration) {
        self.write_latency_us.store(
            latency.as_micros().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }

    /// Total fixed page count supported by this store (`0..page_count`).
    #[inline]
    pub const fn page_count(&self) -> usize {
        self.page_count
    }

    /// Pre-populate `page_id` directly before benchmarking without incurring injected latency or
    /// incrementing [`Self::write_count`].
    ///
    /// # Errors
    ///
    /// Returns [`OocError::PageSizeMismatch`] or [`OocError::PageOutOfRange`] on invalid input.
    pub fn seed_page(&self, page_id: OocPageId, src: &[u8]) -> Result<(), OocError> {
        if src.len() != self.page_size {
            return Err(OocError::PageSizeMismatch {
                expected: self.page_size,
                actual: src.len(),
            });
        }

        let range = self.page_byte_range(page_id)?;
        let mut guard = self.data.write().unwrap_or_else(|e| e.into_inner());
        guard[range].copy_from_slice(src);
        Ok(())
    }

    /// Copy the current backing bytes of `page_id` directly for test verification without
    /// incurring injected latency or incrementing [`Self::read_count`].
    ///
    /// # Errors
    ///
    /// Returns [`OocError::PageOutOfRange`] if `page_id` exceeds `self.page_count()`.
    pub fn snapshot_page(&self, page_id: OocPageId) -> Result<Vec<u8>, OocError> {
        let range = self.page_byte_range(page_id)?;
        let guard = self.data.read().unwrap_or_else(|e| e.into_inner());
        Ok(guard[range].to_vec())
    }

    /// Total [`OocBlockStore::read_page`] operations executed.
    #[inline]
    pub fn read_count(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }

    /// Total [`OocBlockStore::write_page`] operations executed.
    #[inline]
    pub fn write_count(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    /// Total [`OocBlockStore::flush`] operations executed.
    #[inline]
    pub fn flush_count(&self) -> u64 {
        self.flushes.load(Ordering::Relaxed)
    }

    #[inline]
    fn page_byte_range(&self, page_id: OocPageId) -> Result<std::ops::Range<usize>, OocError> {
        let idx = usize::try_from(page_id.0).map_err(|_| OocError::PageOutOfRange {
            page_id,
            page_count: self.page_count,
        })?;

        if idx >= self.page_count {
            return Err(OocError::PageOutOfRange {
                page_id,
                page_count: self.page_count,
            });
        }

        let start = idx * self.page_size;
        Ok(start..(start + self.page_size))
    }
}

impl OocBlockStore for MemoryBlockStore {
    #[inline]
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn read_page(&self, page_id: OocPageId, dst: &mut [u8]) -> Result<(), OocError> {
        if dst.len() != self.page_size {
            return Err(OocError::PageSizeMismatch {
                expected: self.page_size,
                actual: dst.len(),
            });
        }

        let range = self.page_byte_range(page_id)?;

        // Sleep outside the lock so concurrent prefetch threads truly overlap I/O latency.
        let delay_us = self.read_latency_us.load(Ordering::Relaxed);
        if delay_us > 0 {
            std::thread::sleep(Duration::from_micros(delay_us));
        }

        let guard = self.data.read().unwrap_or_else(|e| e.into_inner());
        dst.copy_from_slice(&guard[range]);
        drop(guard);

        self.reads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn write_page(&self, page_id: OocPageId, src: &[u8]) -> Result<(), OocError> {
        if src.len() != self.page_size {
            return Err(OocError::PageSizeMismatch {
                expected: self.page_size,
                actual: src.len(),
            });
        }

        let range = self.page_byte_range(page_id)?;

        let delay_us = self.write_latency_us.load(Ordering::Relaxed);
        if delay_us > 0 {
            std::thread::sleep(Duration::from_micros(delay_us));
        }

        let mut guard = self.data.write().unwrap_or_else(|e| e.into_inner());
        guard[range].copy_from_slice(src);
        drop(guard);

        self.writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn flush(&self) -> Result<(), OocError> {
        self.flushes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
