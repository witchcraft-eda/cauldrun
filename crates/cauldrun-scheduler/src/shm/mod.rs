//! Cross-platform zero-copy local shared-memory IPC arena ([`ShmRegion`], [`ShmRing`], and
//! [`ShmBulkArena`]) for high-bandwidth same-host process isolation without loopback TCP copies.
//!
//! - **macOS & Linux:** POSIX `shm_open` / `ftruncate` / `mmap(MAP_SHARED)` / `munmap` /
//!   `shm_unlink` (zero external dependencies; enforces POSIX macOS `<= 30`-byte segment names).
//! - **Windows:** Win32 `CreateFileMappingW` / `OpenFileMappingW` / `MapViewOfFile` /
//!   `UnmapViewOfFile` / `CloseHandle`.
//! - **Miri:** Safe in-process registry backing for strict-provenance verification.
#![deny(unsafe_op_in_unsafe_fn)]

mod arbiter;
mod bulk;
mod pinned;
#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
mod platform_miri;
#[cfg(all(unix, not(miri)))]
mod platform_unix;
#[cfg(all(target_os = "windows", not(miri)))]
mod platform_windows;
mod ring;

#[cfg(test)]
mod tests;

pub use arbiter::{ShmArbiter, shared_clock_now_ns};
pub use bulk::ShmBulkArena;
pub use pinned::{
    SHM_PINNED_PAGE_ALIGN, SHM_PINNED_POOL_MAGIC, SHM_PINNED_POOL_VERSION, ShmPinnedPool,
    ShmPinnedPoolLayout, ShmPinnedReadGuard, ShmPinnedTicket, ShmPinnedWriteGuard,
    checked_shm_pinned_pool_layout,
};
pub use ring::ShmRing;

use cauldrun_core::shm::{
    SHM_ARBITER_PAGE_BYTES, SHM_HEADER_BYTES, ShmArbiterPage, ShmError, ShmRingHeader,
};
#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
use platform_miri::PlatformShm;
#[cfg(all(unix, not(miri)))]
use platform_unix::PlatformShm;
#[cfg(all(target_os = "windows", not(miri)))]
use platform_windows::PlatformShm;

/// Maximum sanitized shared-memory identifier length (`28` ASCII bytes, leaving room for a
/// leading `/` within macOS's `PSHMNAMLEN = 31` limit).
pub const MAX_SHM_NAME_LEN: usize = 28;

/// Minimum mapping size (`2 MiB`) at which `ShmBulkArena` / `ShmRegion` requests OS huge-page
/// or prefault VM advice (`MADV_HUGEPAGE` on Linux; best-effort `MADV_WILLNEED` prefault on
/// macOS; best-effort `SEC_LARGE_PAGES` / `FILE_MAP_LARGE_PAGES` fallback on Windows).
#[cfg(all(
    any(target_os = "linux", target_os = "macos", target_os = "windows"),
    not(miri)
))]
const SHM_HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

fn validate_shm_name(name: &str) -> Result<String, ShmError> {
    let trimmed = name.trim_start_matches('/');
    if trimmed.is_empty()
        || trimmed.len() > MAX_SHM_NAME_LEN
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(ShmError::InvalidArgument {
            message: format!(
                "SHM name `{name}` must be 1..={MAX_SHM_NAME_LEN} ASCII [A-Za-z0-9._-] chars"
            ),
        });
    }

    Ok(trimmed.to_owned())
}

/// Raw OS-backed cross-process shared-memory mapping with RAII unmapping and owner cleanup.
pub struct ShmRegion {
    name: String,
    byte_len: usize,
    owner: bool,
    inner: PlatformShm,
}

// SAFETY: The mapped shared-memory region has a stable process-wide virtual address for the
// lifetime of `ShmRegion`; concurrent access to atomic headers/rings is synchronized by
// `ShmRing` / `ShmBulkArena` invariants.
unsafe impl Send for ShmRegion {}
// SAFETY: Concurrent shared references synchronize strictly via atomic `ShmRingHeader` cursors.
unsafe impl Sync for ShmRegion {}

impl ShmRegion {
    /// Create a brand-new OS shared-memory segment named `name` with `byte_len` zero-initialized
    /// bytes. The creating [`ShmRegion`] owns the segment and unlinks it automatically on `Drop`.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `name` or `byte_len` is invalid, or
    /// [`ShmError::OsError`] if OS shared-memory creation/mapping fails.
    pub fn create(name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0".into(),
            });
        }

        let inner = PlatformShm::create(&clean, byte_len)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: true,
            inner,
        })
    }

    /// Open an existing OS shared-memory segment previously created by another process (or the
    /// same process) with `byte_len` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `name` or `byte_len` is invalid, or
    /// [`ShmError::OsError`] if the segment does not exist or cannot be mapped.
    pub fn open(name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0".into(),
            });
        }

        let inner = PlatformShm::open(&clean, byte_len)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: false,
            inner,
        })
    }

    pub(super) fn create_aligned(
        name: &str,
        byte_len: usize,
        align: usize,
    ) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 || align == 0 || !align.is_power_of_two() {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0 and align must be a power of two".into(),
            });
        }

        let inner = PlatformShm::create_aligned(&clean, byte_len, align)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: true,
            inner,
        })
    }

    pub(super) fn open_aligned(
        name: &str,
        byte_len: usize,
        align: usize,
    ) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 || align == 0 || !align.is_power_of_two() {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0 and align must be a power of two".into(),
            });
        }

        let inner = PlatformShm::open_aligned(&clean, byte_len, align)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: false,
            inner,
        })
    }

    fn open_or_create(name: &str, byte_len: usize, unlink_on_drop: bool) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0".into(),
            });
        }

        let inner = PlatformShm::open_or_create(&clean, byte_len, unlink_on_drop)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: unlink_on_drop,
            inner,
        })
    }

    /// Sanitized shared-memory identifier passed to peer processes for [`Self::open`].
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Total mapped size in bytes.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Return `true` if this handle created the segment and will unlink it on `Drop`.
    #[inline]
    pub const fn is_owner(&self) -> bool {
        self.owner
    }

    /// Return `true` if OS `2 MiB` huge pages were applied or advised for this mapping
    /// (`MADV_HUGEPAGE` succeeded on Linux, or `SEC_LARGE_PAGES` / `FILE_MAP_LARGE_PAGES`
    /// succeeded on Windows). On macOS, `>= 2 MiB` mappings still apply best-effort
    /// `madvise(..., MADV_WILLNEED)` prefaulting while reporting `false` because XNU `shm_open`
    /// `MAP_SHARED` mappings do not back with 2 MiB superpages.
    #[inline]
    pub const fn uses_huge_pages(&self) -> bool {
        self.inner.uses_huge_pages()
    }

    /// Borrow the full mapped region as an immutable byte slice (caller must ensure no concurrent
    /// unsynchronized mutation from another process).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `inner.as_ptr()` is valid for `self.byte_len` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.inner.as_ptr(), self.byte_len) }
    }

    /// Mutably borrow the full mapped region (caller must ensure exclusive access while writing).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `inner.as_mut_ptr()` is valid for `self.byte_len` writable bytes and `&mut self`
        // guarantees no Rust aliases exist in this process.
        unsafe { std::slice::from_raw_parts_mut(self.inner.as_mut_ptr(), self.byte_len) }
    }

    #[inline]
    fn header(&self) -> &ShmRingHeader {
        debug_assert!(self.byte_len >= SHM_HEADER_BYTES);
        // SAFETY: OS `mmap` / `MapViewOfFile` returns page-aligned (>= 4096 B) pointers, which
        // strictly satisfy `align_of::<ShmRingHeader>() == 64`, and `byte_len >= 192`.
        unsafe { &*self.inner.as_ptr().cast::<ShmRingHeader>() }
    }

    #[inline]
    fn arbiter_page(&self) -> &ShmArbiterPage {
        debug_assert!(self.byte_len >= SHM_ARBITER_PAGE_BYTES);
        // SAFETY: OS `mmap` / `MapViewOfFile` (and Miri's 64-byte aligned backing) strictly
        // satisfy `align_of::<ShmArbiterPage>() == 64`, and `byte_len >= 4096`.
        unsafe { &*self.inner.as_ptr().cast::<ShmArbiterPage>() }
    }

    #[inline]
    pub(super) fn raw_ptr(&self) -> *const u8 {
        self.inner.as_ptr()
    }

    #[inline]
    pub(super) fn raw_mut_ptr(&self) -> *mut u8 {
        self.inner.as_mut_ptr()
    }

    #[inline]
    fn data_ptr(&self) -> *mut u8 {
        // SAFETY: `self.byte_len > SHM_HEADER_BYTES` is enforced by callers (`ShmRing` /
        // `ShmBulkArena`).
        unsafe { self.inner.as_mut_ptr().add(SHM_HEADER_BYTES) }
    }
}

impl std::fmt::Debug for ShmRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmRegion")
            .field("name", &self.name)
            .field("byte_len", &self.byte_len)
            .field("owner", &self.owner)
            .finish()
    }
}
