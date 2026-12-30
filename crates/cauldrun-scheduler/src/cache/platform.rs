//! Platform primitives for [`super::MmapDiskCache`]: read-only zero-copy `mmap`, cross-process
//! advisory file locks (`flock` on Unix, `LockFileEx` on Windows), and file identity tracking.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fs::{File, Metadata, OpenOptions};
use std::io;
use std::path::Path;
use std::time::UNIX_EPOCH;

/// Snapshot of a file's on-disk identity used to detect atomic replacements or in-place mutations
/// before reusing a verified in-process `mmap` view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    len: u64,
    mtime_nanos: u128,
    #[cfg(unix)]
    ctime_nanos: u128,
}

impl FileIdentity {
    pub(super) fn from_metadata(meta: &Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;

            let m_sec = u128::try_from(meta.mtime()).unwrap_or(0);
            let m_nsec = u128::try_from(meta.mtime_nsec()).unwrap_or(0);
            let c_sec = u128::try_from(meta.ctime()).unwrap_or(0);
            let c_nsec = u128::try_from(meta.ctime_nsec()).unwrap_or(0);

            Self {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.size(),
                mtime_nanos: m_sec.saturating_mul(1_000_000_000).saturating_add(m_nsec),
                ctime_nanos: c_sec.saturating_mul(1_000_000_000).saturating_add(c_nsec),
            }
        }

        #[cfg(not(unix))]
        {
            Self {
                len: meta.len(),
                mtime_nanos: metadata_mtime_nanos(meta),
            }
        }
    }

    #[inline]
    pub(super) const fn mtime_nanos(&self) -> u128 {
        self.mtime_nanos
    }

    /// Return `true` if `self` and `other` refer to the exact same underlying inode (or same
    /// file size + modification time on non-Unix hosts).
    #[inline]
    pub(super) const fn same_inode(&self, other: &Self) -> bool {
        #[cfg(unix)]
        {
            self.dev == other.dev && self.ino == other.ino
        }

        #[cfg(not(unix))]
        {
            self.len == other.len && self.mtime_nanos == other.mtime_nanos
        }
    }
}

#[cfg_attr(unix, allow(dead_code))]
pub(super) fn metadata_mtime_nanos(meta: &Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos())
}

/// Cross-process exclusive advisory file lock guard (`flock` on Unix, `LockFileEx` on Windows,
/// in-process lock under Miri).
pub(super) struct FileLockGuard {
    #[cfg(all(unix, not(miri)))]
    file: File,
    #[cfg(all(target_os = "windows", not(miri)))]
    file: File,
    #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
    lock: std::sync::Arc<MiriPathLock>,
}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
struct MiriPathLock {
    locked: std::sync::Mutex<bool>,
    cv: std::sync::Condvar,
}

impl FileLockGuard {
    pub(super) fn lock_exclusive(path: &Path) -> io::Result<Self> {
        #[cfg(all(unix, not(miri)))]
        {
            use std::ffi::c_int;
            use std::os::fd::AsRawFd;

            const LOCK_EX: c_int = 2;

            unsafe extern "C" {
                fn flock(fd: c_int, operation: c_int) -> c_int;
            }

            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(path)?;

            loop {
                // SAFETY: `file.as_raw_fd()` is a live open file descriptor owned by `file`.
                let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
                if rc == 0 {
                    return Ok(Self { file });
                }

                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }

        #[cfg(all(target_os = "windows", not(miri)))]
        {
            use std::ffi::c_void;
            use std::os::windows::io::AsRawHandle;

            const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;

            #[repr(C)]
            struct Overlapped {
                internal: usize,
                internal_high: usize,
                offset: u32,
                offset_high: u32,
                h_event: *mut c_void,
            }

            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn LockFileEx(
                    h_file: *mut c_void,
                    dw_flags: u32,
                    dw_reserved: u32,
                    n_bytes_low: u32,
                    n_bytes_high: u32,
                    lp_overlapped: *mut Overlapped,
                ) -> i32;
            }

            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(path)?;

            let mut overlapped = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: std::ptr::null_mut(),
            };

            // SAFETY: `file.as_raw_handle()` is a valid open Win32 file handle and `overlapped`
            // is zero-initialized on the stack for a synchronous blocking lock.
            let ok = unsafe {
                LockFileEx(
                    file.as_raw_handle(),
                    LOCKFILE_EXCLUSIVE_LOCK,
                    0,
                    u32::MAX,
                    u32::MAX,
                    &mut overlapped,
                )
            };

            if ok == 0 {
                return Err(io::Error::last_os_error());
            }

            Ok(Self { file })
        }

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        {
            use std::collections::HashMap;
            use std::path::PathBuf;
            use std::sync::{Arc, Condvar, Mutex, OnceLock};

            static LOCK_TABLE: OnceLock<Mutex<HashMap<PathBuf, Arc<MiriPathLock>>>> =
                OnceLock::new();

            let _ = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(path)?;

            let key = path.to_path_buf();
            let lock = {
                let table = LOCK_TABLE.get_or_init(|| Mutex::new(HashMap::new()));
                let mut guard = table.lock().unwrap_or_else(|e| e.into_inner());
                Arc::clone(guard.entry(key).or_insert_with(|| {
                    Arc::new(MiriPathLock {
                        locked: Mutex::new(false),
                        cv: Condvar::new(),
                    })
                }))
            };

            let mut held = lock.locked.lock().unwrap_or_else(|e| e.into_inner());
            while *held {
                held = lock.cv.wait(held).unwrap_or_else(|e| e.into_inner());
            }
            *held = true;
            drop(held);

            Ok(Self { lock })
        }
    }
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        #[cfg(all(unix, not(miri)))]
        {
            use std::ffi::c_int;
            use std::os::fd::AsRawFd;

            const LOCK_UN: c_int = 8;

            unsafe extern "C" {
                fn flock(fd: c_int, operation: c_int) -> c_int;
            }

            // SAFETY: `self.file` is still open and holds the advisory `flock` acquired above.
            unsafe {
                let _ = flock(self.file.as_raw_fd(), LOCK_UN);
            }
        }

        #[cfg(all(target_os = "windows", not(miri)))]
        {
            use std::ffi::c_void;
            use std::os::windows::io::AsRawHandle;

            #[repr(C)]
            struct Overlapped {
                internal: usize,
                internal_high: usize,
                offset: u32,
                offset_high: u32,
                h_event: *mut c_void,
            }

            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn UnlockFileEx(
                    h_file: *mut c_void,
                    dw_reserved: u32,
                    n_bytes_low: u32,
                    n_bytes_high: u32,
                    lp_overlapped: *mut Overlapped,
                ) -> i32;
            }

            let mut overlapped = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: std::ptr::null_mut(),
            };

            // SAFETY: `self.file` is still open and holds the byte-range lock acquired above.
            unsafe {
                let _ = UnlockFileEx(
                    self.file.as_raw_handle(),
                    0,
                    u32::MAX,
                    u32::MAX,
                    &mut overlapped,
                );
            }
        }

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        {
            let mut held = self.lock.locked.lock().unwrap_or_else(|e| e.into_inner());
            *held = false;
            self.lock.cv.notify_one();
        }
    }
}

/// Read-only memory-mapped file backing (POSIX `mmap`, Win32 `MapViewOfFile`, or portable heap
/// buffer under Miri).
pub(super) struct MmapBacking {
    #[cfg(all(unix, not(miri)))]
    ptr: *const u8,
    #[cfg(all(unix, not(miri)))]
    len: usize,

    #[cfg(all(target_os = "windows", not(miri)))]
    ptr: *const u8,
    #[cfg(all(target_os = "windows", not(miri)))]
    len: usize,

    #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
    bytes: Box<[u8]>,
}

// SAFETY: `MmapBacking` owns an immutable read-only OS mapping (or immutable `Box<[u8]>`).
unsafe impl Send for MmapBacking {}
// SAFETY: Concurrent shared reads of immutable mapped bytes are data-race free.
unsafe impl Sync for MmapBacking {}

impl MmapBacking {
    pub(super) fn map_readonly(file: &File, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot mmap zero-length cache file",
            ));
        }

        #[cfg(all(unix, not(miri)))]
        {
            use std::ffi::{c_int, c_void};
            use std::os::fd::AsRawFd;

            const PROT_READ: c_int = 0x1;
            const MAP_PRIVATE: c_int = 0x2;

            unsafe extern "C" {
                fn mmap(
                    addr: *mut c_void,
                    len: usize,
                    prot: c_int,
                    flags: c_int,
                    fd: c_int,
                    offset: i64,
                ) -> *mut c_void;
            }

            // SAFETY: Mapping `len` readable bytes from offset 0 of valid read-only `file`.
            let mapped = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };

            let map_failed = (!0usize) as *mut c_void;
            if mapped.is_null() || mapped == map_failed {
                return Err(io::Error::last_os_error());
            }

            Ok(Self {
                ptr: mapped.cast::<u8>().cast_const(),
                len,
            })
        }

        #[cfg(all(target_os = "windows", not(miri)))]
        {
            use std::ffi::c_void;
            use std::os::windows::io::AsRawHandle;

            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;

            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CreateFileMappingW(
                    h_file: *mut c_void,
                    attrs: *mut c_void,
                    protect: u32,
                    max_high: u32,
                    max_low: u32,
                    name: *const u16,
                ) -> *mut c_void;
                fn MapViewOfFile(
                    h_map: *mut c_void,
                    access: u32,
                    off_high: u32,
                    off_low: u32,
                    bytes: usize,
                ) -> *mut c_void;
                fn CloseHandle(h: *mut c_void) -> i32;
            }

            // SAFETY: `file.as_raw_handle()` is a valid read-only file handle.
            let mapping = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle(),
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }

            // SAFETY: `mapping` is a valid read-only section object covering `len` bytes.
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };

            // Close the section handle immediately; the mapped view keeps it alive in the kernel.
            // SAFETY: `mapping` was returned by `CreateFileMappingW`.
            unsafe {
                CloseHandle(mapping);
            }

            if view.is_null() {
                return Err(io::Error::last_os_error());
            }

            Ok(Self {
                ptr: view.cast::<u8>().cast_const(),
                len,
            })
        }

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        {
            use std::io::{Read, Seek, SeekFrom};

            let mut cloned = file.try_clone()?;
            cloned.seek(SeekFrom::Start(0))?;

            let mut buf = Vec::with_capacity(len);
            cloned.read_to_end(&mut buf)?;

            Ok(Self {
                bytes: buf.into_boxed_slice(),
            })
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        #[cfg(any(all(unix, not(miri)), all(target_os = "windows", not(miri))))]
        {
            // SAFETY: `self.ptr` points to `self.len` immutable mapped bytes valid until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        {
            &self.bytes
        }
    }

    #[inline]
    pub(super) const fn is_mmap_backed(&self) -> bool {
        cfg!(any(
            all(unix, not(miri)),
            all(target_os = "windows", not(miri))
        ))
    }
}

impl Drop for MmapBacking {
    fn drop(&mut self) {
        #[cfg(all(unix, not(miri)))]
        {
            use std::ffi::{c_int, c_void};

            unsafe extern "C" {
                fn munmap(addr: *mut c_void, len: usize) -> c_int;
            }

            // SAFETY: `self.ptr` and `self.len` were returned directly by `mmap`.
            unsafe {
                munmap(self.ptr.cast_mut().cast::<c_void>(), self.len);
            }
        }

        #[cfg(all(target_os = "windows", not(miri)))]
        {
            use std::ffi::c_void;

            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn UnmapViewOfFile(base: *const c_void) -> i32;
            }

            // SAFETY: `self.ptr` was returned directly by `MapViewOfFile`.
            unsafe {
                UnmapViewOfFile(self.ptr.cast::<c_void>());
            }
        }
    }
}
