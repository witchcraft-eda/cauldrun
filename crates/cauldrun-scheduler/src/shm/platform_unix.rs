//! POSIX (`shm_open` / `mmap`) shared-memory platform backend.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_core::shm::ShmError;
use std::time::Duration;

pub(super) struct PlatformShm {
    ptr: *mut u8,
    len: usize,
    fd: i32,
    unlink_name: Option<std::ffi::CString>,
    huge_pages: bool,
}

#[cfg(all(target_os = "linux", not(miri)))]
fn advise_unix_bulk_pages(ptr: *mut std::ffi::c_void, byte_len: usize) -> bool {
    if byte_len < super::SHM_HUGE_PAGE_BYTES {
        return false;
    }

    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    unsafe extern "C" {
        fn madvise(
            addr: *mut std::ffi::c_void,
            length: usize,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }

    // SAFETY: `ptr` was returned page-aligned by `mmap` with mapped length `byte_len`;
    // `MADV_HUGEPAGE` is strictly advisory and never invalidates the mapping on failure.
    unsafe { madvise(ptr, byte_len, MADV_HUGEPAGE) == 0 }
}

#[cfg(all(target_os = "macos", not(miri)))]
fn advise_unix_bulk_pages(ptr: *mut std::ffi::c_void, byte_len: usize) -> bool {
    if byte_len < super::SHM_HUGE_PAGE_BYTES {
        return false;
    }

    // XNU restricts `VM_FLAGS_SUPERPAGE_SIZE_2MB` to `MAP_ANON` (not `MAP_SHARED` `shm_open`
    // file-backed descriptors, and unsupported on arm64). Best-effort `MADV_WILLNEED` prefaults
    // and advises keeping `>= 2 MiB` bulk arenas resident without failing mapping creation.
    const MADV_WILLNEED: std::ffi::c_int = 3;
    unsafe extern "C" {
        fn madvise(
            addr: *mut std::ffi::c_void,
            length: usize,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }

    // SAFETY: `ptr` was returned page-aligned by `mmap` with mapped length `byte_len`;
    // `MADV_WILLNEED` is strictly advisory and never invalidates the mapping on failure.
    let _ = unsafe { madvise(ptr, byte_len, MADV_WILLNEED) };
    false
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos")), not(miri)))]
#[inline]
fn advise_unix_bulk_pages(_ptr: *mut std::ffi::c_void, _byte_len: usize) -> bool {
    false
}

impl PlatformShm {
    pub(super) fn create(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        Self::open_inner(clean_name, byte_len, true, true)
    }

    pub(super) fn open(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        Self::open_inner(clean_name, byte_len, false, false)
    }

    pub(super) fn open_or_create(
        clean_name: &str,
        byte_len: usize,
        unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        use std::ffi::{CString, c_char, c_int, c_uint, c_void};
        use std::mem::ManuallyDrop;
        use std::os::fd::FromRawFd;

        match Self::open_inner(clean_name, byte_len, true, unlink_on_drop) {
            Ok(created) => return Ok(created),
            Err(_) => {
                // Fall through to open an already-existing segment (typical path once created).
            }
        }

        #[cfg(target_os = "macos")]
        const O_RDWR: c_int = 0x0002;
        #[cfg(target_os = "linux")]
        const O_RDWR: c_int = 0o2;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_RDWR: c_int = 0x0002;

        const PROT_READ: c_int = 0x1;
        const PROT_WRITE: c_int = 0x2;
        const MAP_SHARED: c_int = 0x1;

        #[cfg_attr(target_os = "linux", link(name = "rt"))]
        unsafe extern "C" {
            fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
            fn ftruncate(fd: c_int, length: i64) -> c_int;
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
            fn close(fd: c_int) -> c_int;
        }

        let posix_name =
            CString::new(format!("/{clean_name}")).map_err(|_| ShmError::InvalidArgument {
                message: "SHM name contains interior NUL".into(),
            })?;

        // SAFETY: `posix_name` is NUL-terminated; opening existing segment read-write.
        let fd = unsafe { shm_open(posix_name.as_ptr(), O_RDWR, 0o600 as c_uint) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("shm_open(`/{clean_name}`) failed: {err}"),
            });
        }

        // Wait briefly if a concurrent creator opened with `O_CREAT | O_EXCL` and has not yet
        // finished `ftruncate(fd, byte_len)`.
        let mut observed_len = 0u64;
        for _ in 0..50 {
            // SAFETY: Borrow `fd` without taking ownership (`ManuallyDrop`) solely to query `fstat`.
            let borrowed = ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(fd) });
            if let Ok(meta) = borrowed.metadata() {
                observed_len = meta.len();
                if observed_len >= byte_len as u64 {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }

        if observed_len < byte_len as u64
            && let Ok(len_i64) = i64::try_from(byte_len)
        {
            // SAFETY: Attempt recovery resize if a prior creator exited before `ftruncate`.
            let _ = unsafe { ftruncate(fd, len_i64) };
        }

        // SAFETY: Mapping `byte_len` bytes from offset 0 of valid shared-memory `fd`.
        let mapped = unsafe {
            mmap(
                std::ptr::null_mut(),
                byte_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };

        let map_failed = (!0usize) as *mut c_void;
        if mapped.is_null() || mapped == map_failed {
            let err = std::io::Error::last_os_error();
            // SAFETY: Close `fd` on mapping error.
            unsafe {
                close(fd);
            }
            return Err(ShmError::OsError {
                message: format!("mmap(`/{clean_name}`, {byte_len}) failed: {err}"),
            });
        }

        let huge_pages = advise_unix_bulk_pages(mapped, byte_len);

        Ok(Self {
            ptr: mapped.cast::<u8>(),
            len: byte_len,
            fd,
            unlink_name: unlink_on_drop.then_some(posix_name),
            huge_pages,
        })
    }

    fn open_inner(
        clean_name: &str,
        byte_len: usize,
        create: bool,
        unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        use std::ffi::{CString, c_char, c_int, c_uint, c_void};

        #[cfg(target_os = "macos")]
        const O_RDWR: c_int = 0x0002;
        #[cfg(target_os = "macos")]
        const O_CREAT: c_int = 0x0200;
        #[cfg(target_os = "macos")]
        const O_EXCL: c_int = 0x0800;

        #[cfg(target_os = "linux")]
        const O_RDWR: c_int = 0o2;
        #[cfg(target_os = "linux")]
        const O_CREAT: c_int = 0o100;
        #[cfg(target_os = "linux")]
        const O_EXCL: c_int = 0o200;

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_RDWR: c_int = 0x0002;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_CREAT: c_int = 0x0200;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_EXCL: c_int = 0x0800;

        const PROT_READ: c_int = 0x1;
        const PROT_WRITE: c_int = 0x2;
        const MAP_SHARED: c_int = 0x1;

        #[cfg_attr(target_os = "linux", link(name = "rt"))]
        unsafe extern "C" {
            // Variadic declaration matches POSIX `int shm_open(const char *, int, ...)` — critical
            // on aarch64-apple-darwin where variadic args pass on the stack rather than registers.
            fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
            fn shm_unlink(name: *const c_char) -> c_int;
            fn ftruncate(fd: c_int, length: i64) -> c_int;
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
            fn close(fd: c_int) -> c_int;
        }

        let posix_name =
            CString::new(format!("/{clean_name}")).map_err(|_| ShmError::InvalidArgument {
                message: "SHM name contains interior NUL".into(),
            })?;

        let oflag = if create {
            O_CREAT | O_EXCL | O_RDWR
        } else {
            O_RDWR
        };

        // SAFETY: `posix_name` is a valid NUL-terminated C string; `0o600` passed as `c_uint`
        // matching POSIX `mode_t` promotion rules in variadic `shm_open`.
        let fd = unsafe { shm_open(posix_name.as_ptr(), oflag, 0o600 as c_uint) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("shm_open(`/{clean_name}`) failed: {err}"),
            });
        }

        if create {
            let len_i64 = i64::try_from(byte_len).map_err(|_| {
                // SAFETY: Clean up fd and unlinked segment on overflow error.
                unsafe {
                    close(fd);
                    shm_unlink(posix_name.as_ptr());
                }
                ShmError::InvalidArgument {
                    message: "SHM byte_len overflows off_t".into(),
                }
            })?;

            // SAFETY: `fd` is an open writable shared-memory descriptor.
            if unsafe { ftruncate(fd, len_i64) } != 0 {
                let err = std::io::Error::last_os_error();
                // SAFETY: Clean up fd and unlinked segment on error.
                unsafe {
                    close(fd);
                    shm_unlink(posix_name.as_ptr());
                }
                return Err(ShmError::OsError {
                    message: format!("ftruncate(`/{clean_name}`, {byte_len}) failed: {err}"),
                });
            }
        }

        // SAFETY: Mapping `byte_len` bytes from offset 0 of valid shared-memory `fd`.
        let mapped = unsafe {
            mmap(
                std::ptr::null_mut(),
                byte_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };

        let map_failed = (!0usize) as *mut c_void;
        if mapped.is_null() || mapped == map_failed {
            let err = std::io::Error::last_os_error();
            // SAFETY: Clean up fd and unlinked segment on mapping failure.
            unsafe {
                close(fd);
                if create {
                    shm_unlink(posix_name.as_ptr());
                }
            }
            return Err(ShmError::OsError {
                message: format!("mmap(`/{clean_name}`, {byte_len}) failed: {err}"),
            });
        }

        let huge_pages = advise_unix_bulk_pages(mapped, byte_len);

        Ok(Self {
            ptr: mapped.cast::<u8>(),
            len: byte_len,
            fd,
            unlink_name: (create && unlink_on_drop).then_some(posix_name),
            huge_pages,
        })
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub(super) fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub(super) const fn uses_huge_pages(&self) -> bool {
        self.huge_pages
    }
}

impl Drop for PlatformShm {
    fn drop(&mut self) {
        use std::ffi::{c_char, c_int, c_void};

        #[cfg_attr(target_os = "linux", link(name = "rt"))]
        unsafe extern "C" {
            fn munmap(addr: *mut c_void, len: usize) -> c_int;
            fn close(fd: c_int) -> c_int;
            fn shm_unlink(name: *const c_char) -> c_int;
        }

        // SAFETY: `ptr` / `len` came directly from `mmap`, `fd` from `shm_open`, and
        // `unlink_name` is only set for the owning creator handle.
        unsafe {
            munmap(self.ptr.cast::<c_void>(), self.len);
            close(self.fd);
            if let Some(ref name) = self.unlink_name {
                shm_unlink(name.as_ptr());
            }
        }
    }
}
