//! Zero-dependency OS positional I/O (`pread`/`pwrite` on Unix, `seek_read`/`seek_write` on
//! Windows), kernel page-cache hints (`F_NOCACHE`/`F_RDADVISE` on macOS, `posix_fadvise` on
//! Linux), and page-aligned frame slab storage for [`super::OocPager`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::File;
use std::io;
use std::ptr::NonNull;

/// Alignment (`4096` bytes) enforced for the pre-allocated out-of-core frame slab so every frame
/// starts on an OS-page / DMA-friendly boundary (when `page_size` is a multiple of `4096`, or
/// at least cache-line aligned otherwise).
pub(super) const SLAB_ALIGN: usize = 4096;

/// Contiguous pre-allocated, OS-page-aligned backing slab owning `frame_count * page_size` bytes.
///
/// Stores a raw [`NonNull<u8>`] pointer rather than a Rust `Vec<u8>` so concurrent threads may
/// hold disjoint `&[u8]` / `&mut [u8]` slot slices strictly mediated by [`super::OocPager`]'s
/// lock-guarded slot state machine without creating whole-slab aliasing references.
pub(super) struct AlignedSlab {
    ptr: NonNull<u8>,
    layout: Layout,
    frame_count: usize,
    page_size: usize,
}

// SAFETY: `AlignedSlab` owns a unique heap allocation; concurrent access to disjoint frame slots
// is synchronized by `OocPager`'s mutex-governed pin/loading/evicting invariants.
unsafe impl Send for AlignedSlab {}
// SAFETY: Disjoint frame slots are accessed under exclusive/shared pin discipline enforced by
// `OocPager`.
unsafe impl Sync for AlignedSlab {}

impl AlignedSlab {
    pub(super) fn new(frame_count: usize, page_size: usize) -> Result<Self, &'static str> {
        if frame_count == 0 || page_size == 0 {
            return Err("frame_count and page_size must be non-zero");
        }

        let total_bytes = frame_count
            .checked_mul(page_size)
            .ok_or("frame slab total byte size overflow")?;

        if total_bytes > isize::MAX as usize {
            return Err("frame slab exceeds addressable memory");
        }

        let layout = Layout::from_size_align(total_bytes, SLAB_ALIGN)
            .map_err(|_| "invalid frame slab memory layout")?;

        // SAFETY: `layout.size() > 0` and `SLAB_ALIGN` is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout);
        };

        Ok(Self {
            ptr,
            layout,
            frame_count,
            page_size,
        })
    }

    #[inline]
    pub(super) fn frame_count(&self) -> usize {
        self.frame_count
    }

    #[inline]
    pub(super) fn page_size(&self) -> usize {
        self.page_size
    }

    /// Borrow slot `slot_idx` immutably.
    ///
    /// # Safety
    ///
    /// - `slot_idx < self.frame_count()`
    /// - No thread may hold a mutable reference to slot `slot_idx` for the duration of the
    ///   returned borrow.
    #[inline]
    pub(super) unsafe fn slot_slice(&self, slot_idx: usize) -> &[u8] {
        debug_assert!(slot_idx < self.frame_count);

        let offset = slot_idx * self.page_size;

        // SAFETY: `offset + self.page_size <= self.layout.size()` and caller enforces no
        // concurrent mutable borrow of this slot.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(offset), self.page_size) }
    }

    /// Borrow slot `slot_idx` mutably.
    ///
    /// # Safety
    ///
    /// - `slot_idx < self.frame_count()`
    /// - No other thread may hold any shared or mutable reference to slot `slot_idx` for the
    ///   duration of the returned borrow.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn slot_slice_mut(&self, slot_idx: usize) -> &mut [u8] {
        debug_assert!(slot_idx < self.frame_count);

        let offset = slot_idx * self.page_size;

        // SAFETY: `offset + self.page_size <= self.layout.size()` and caller enforces exclusive
        // ownership of slot `slot_idx`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(offset), self.page_size) }
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.layout` match the exact `alloc_zeroed` call in `new`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Apply best-effort OS page-cache advisory hints to `file` (never fails on unsupported FS).
pub(super) fn apply_file_cache_hints(file: &File, bypass_os_cache: bool) {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;

        const F_NOCACHE: c_int = 48;

        unsafe extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }

        if bypass_os_cache {
            // SAFETY: `file.as_raw_fd()` is an open file descriptor; `F_NOCACHE` takes one `c_int`.
            unsafe {
                let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1 as c_int);
            }
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;

        const POSIX_FADV_RANDOM: c_int = 1;
        const POSIX_FADV_DONTNEED: c_int = 4;

        unsafe extern "C" {
            fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
        }

        let advice = if bypass_os_cache {
            POSIX_FADV_DONTNEED
        } else {
            POSIX_FADV_RANDOM
        };

        // SAFETY: `file.as_raw_fd()` is an open descriptor; `(0, 0)` applies advice to the file.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, advice);
        }
    }

    #[cfg(not(any(
        all(target_vendor = "apple", not(miri)),
        all(target_os = "linux", not(miri))
    )))]
    {
        let _ = (file, bypass_os_cache);
    }
}

/// Issue a best-effort asynchronous OS read-ahead hint (`F_RDADVISE` on macOS,
/// `POSIX_FADV_WILLNEED` on Linux) for `[offset, offset + len)`.
pub(super) fn advise_willneed(file: &File, offset: u64, len: usize) {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;

        const F_RDADVISE: c_int = 44;

        #[repr(C)]
        struct Radvisory {
            ra_offset: i64,
            ra_count: c_int,
        }

        unsafe extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }

        if let (Ok(ra_offset), Ok(ra_count)) = (i64::try_from(offset), c_int::try_from(len)) {
            let adv = Radvisory {
                ra_offset,
                ra_count,
            };

            // SAFETY: `file.as_raw_fd()` is open and `&adv` matches Apple's `struct radvisory`.
            unsafe {
                let _ = fcntl(file.as_raw_fd(), F_RDADVISE, &adv as *const Radvisory);
            }
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;

        const POSIX_FADV_WILLNEED: c_int = 3;

        unsafe extern "C" {
            fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
        }

        if let (Ok(off), Ok(length)) = (i64::try_from(offset), i64::try_from(len)) {
            // SAFETY: `file.as_raw_fd()` is an open descriptor and `(off, length)` are valid.
            unsafe {
                let _ = posix_fadvise(file.as_raw_fd(), off, length, POSIX_FADV_WILLNEED);
            }
        }
    }

    #[cfg(not(any(
        all(target_vendor = "apple", not(miri)),
        all(target_os = "linux", not(miri))
    )))]
    {
        let _ = (file, offset, len);
    }
}

/// Positional read from `file` at `offset` filling `dst`, zero-filling any tail bytes past EOF.
///
/// Performs zero heap allocations and does not mutate the OS file cursor on Unix or Windows.
#[cfg(all(unix, not(miri)))]
pub(super) fn read_exact_or_zero_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;

    let mut done = 0usize;

    while done < dst.len() {
        let pos = offset.checked_add(done as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "file read offset overflow")
        })?;

        match file.read_at(&mut dst[done..], pos) {
            Ok(0) => {
                dst[done..].fill(0);
                break;
            }
            Ok(n) => done += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Positional write of all bytes in `src` to `file` at `offset`.
///
/// Performs zero heap allocations and does not mutate the OS file cursor on Unix or Windows.
#[cfg(all(unix, not(miri)))]
pub(super) fn write_all_at(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;

    let mut done = 0usize;

    while done < src.len() {
        let pos = offset.checked_add(done as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "file write offset overflow")
        })?;

        match file.write_at(&src[done..], pos) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole page to FileBlockStore",
                ));
            }
            Ok(n) => done += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Positional read on Windows via `seek_read`, zero-filling past EOF.
#[cfg(all(target_os = "windows", not(miri)))]
pub(super) fn read_exact_or_zero_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    let mut done = 0usize;

    while done < dst.len() {
        let pos = offset.checked_add(done as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "file read offset overflow")
        })?;

        match file.seek_read(&mut dst[done..], pos) {
            Ok(0) => {
                dst[done..].fill(0);
                break;
            }
            Ok(n) => done += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Positional write on Windows via `seek_write`.
#[cfg(all(target_os = "windows", not(miri)))]
pub(super) fn write_all_at(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    let mut done = 0usize;

    while done < src.len() {
        let pos = offset.checked_add(done as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "file write offset overflow")
        })?;

        match file.seek_write(&src[done..], pos) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole page to FileBlockStore",
                ));
            }
            Ok(n) => done += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Portable fallback positional read under Miri or non-Unix/Windows targets.
#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
pub(super) fn read_exact_or_zero_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};

    let mut handle = file;
    handle.seek(SeekFrom::Start(offset))?;

    let mut done = 0usize;
    while done < dst.len() {
        match handle.read(&mut dst[done..]) {
            Ok(0) => {
                dst[done..].fill(0);
                break;
            }
            Ok(n) => done += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Portable fallback positional write under Miri or non-Unix/Windows targets.
#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
pub(super) fn write_all_at(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};

    let mut handle = file;
    handle.seek(SeekFrom::Start(offset))?;
    handle.write_all(src)
}
