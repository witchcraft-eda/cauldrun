//! Win32 (`CreateFileMappingW` / `MapViewOfFile`) shared-memory platform backend.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_core::shm::ShmError;

pub(super) struct PlatformShm {
    ptr: *mut u8,
    handle: *mut std::ffi::c_void,
    huge_pages: bool,
}

impl PlatformShm {
    pub(super) fn open_or_create(
        clean_name: &str,
        byte_len: usize,
        _unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        // Windows `CreateFileMappingW` atomically opens an existing mapping or creates a new one.
        Self::create(clean_name, byte_len)
    }

    pub(super) fn create_aligned(
        clean_name: &str,
        byte_len: usize,
        align: usize,
    ) -> Result<Self, ShmError> {
        // Win32 `MapViewOfFile` base addresses are guaranteed 64 KiB aligned (`>= 16 KiB`).
        if !align.is_power_of_two() || align > 65_536 {
            return Err(ShmError::InvalidArgument {
                message: format!("unsupported Windows SHM alignment {align}"),
            });
        }
        Self::create(clean_name, byte_len)
    }

    pub(super) fn open_aligned(
        clean_name: &str,
        byte_len: usize,
        align: usize,
    ) -> Result<Self, ShmError> {
        if !align.is_power_of_two() || align > 65_536 {
            return Err(ShmError::InvalidArgument {
                message: format!("unsupported Windows SHM alignment {align}"),
            });
        }
        Self::open(clean_name, byte_len)
    }

    pub(super) fn create(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        use std::ffi::c_void;

        const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
        const PAGE_READWRITE: u32 = 0x04;
        const SEC_COMMIT: u32 = 0x0800_0000;
        const SEC_LARGE_PAGES: u32 = 0x8000_0000;
        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        const FILE_MAP_LARGE_PAGES: u32 = 0x2000_0000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLargePageMinimum() -> usize;
            fn CreateFileMappingW(
                hfile: *mut c_void,
                attrs: *mut c_void,
                protect: u32,
                max_high: u32,
                max_low: u32,
                name: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                hmap: *mut c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut c_void;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        let wide: Vec<u16> = format!("Local\\{clean_name}")
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        // Best-effort 2 MiB large pages (`SEC_LARGE_PAGES` / `MEM_LARGE_PAGES` equivalent for
        // shared file mappings) when `byte_len >= 2 MiB` and the host grants `SeLockMemoryPrivilege`.
        if byte_len >= super::SHM_HUGE_PAGE_BYTES {
            // SAFETY: Read-only Win32 query returning the OS large-page size (2 MiB on x86_64) or 0.
            let lp_min = unsafe { GetLargePageMinimum() };
            if lp_min >= super::SHM_HUGE_PAGE_BYTES
                && lp_min.is_power_of_two()
                && let Some(rounded) = byte_len.checked_next_multiple_of(lp_min)
            {
                let r_u64 = rounded as u64;
                let r_high = (r_u64 >> 32) as u32;
                let r_low = (r_u64 & 0xFFFF_FFFF) as u32;
                // SAFETY: Valid UTF-16 NUL-terminated mapping name and pagefile-backed large-page section.
                let lp_handle = unsafe {
                    CreateFileMappingW(
                        INVALID_HANDLE_VALUE,
                        std::ptr::null_mut(),
                        PAGE_READWRITE | SEC_COMMIT | SEC_LARGE_PAGES,
                        r_high,
                        r_low,
                        wide.as_ptr(),
                    )
                };
                if !lp_handle.is_null() {
                    // SAFETY: Valid large-page file-mapping handle; maps full large-page section.
                    let lp_ptr = unsafe {
                        MapViewOfFile(
                            lp_handle,
                            FILE_MAP_ALL_ACCESS | FILE_MAP_LARGE_PAGES,
                            0,
                            0,
                            rounded,
                        )
                    };
                    if !lp_ptr.is_null() {
                        return Ok(Self {
                            ptr: lp_ptr.cast::<u8>(),
                            handle: lp_handle,
                            huge_pages: true,
                        });
                    }
                    // SAFETY: Clean up handle before falling back to standard 4 KiB pages.
                    unsafe {
                        CloseHandle(lp_handle);
                    }
                }
            }
        }

        let len_u64 = byte_len as u64;
        let high = (len_u64 >> 32) as u32;
        let low = (len_u64 & 0xFFFF_FFFF) as u32;

        // SAFETY: Valid UTF-16 NUL-terminated mapping name and pagefile-backed handle.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                high,
                low,
                wide.as_ptr(),
            )
        };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("CreateFileMappingW failed: {err}"),
            });
        }

        // SAFETY: Valid file-mapping handle.
        let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, byte_len) };
        if ptr.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(ShmError::OsError {
                message: format!("MapViewOfFile failed: {err}"),
            });
        }

        Ok(Self {
            ptr: ptr.cast::<u8>(),
            handle,
            huge_pages: false,
        })
    }

    pub(super) fn open(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        use std::ffi::c_void;

        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        const FILE_MAP_LARGE_PAGES: u32 = 0x2000_0000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
            fn MapViewOfFile(
                hmap: *mut c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut c_void;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        let wide: Vec<u16> = format!("Local\\{clean_name}")
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        // SAFETY: Valid UTF-16 NUL-terminated mapping name.
        let handle = unsafe { OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, wide.as_ptr()) };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("OpenFileMappingW failed: {err}"),
            });
        }

        if byte_len >= super::SHM_HUGE_PAGE_BYTES {
            // SAFETY: Best-effort large-page view matching a `SEC_LARGE_PAGES` creator; falls back
            // cleanly to standard `MapViewOfFile` when the creator used 4 KiB pages.
            let lp_ptr = unsafe {
                MapViewOfFile(handle, FILE_MAP_ALL_ACCESS | FILE_MAP_LARGE_PAGES, 0, 0, 0)
            };
            if !lp_ptr.is_null() {
                return Ok(Self {
                    ptr: lp_ptr.cast::<u8>(),
                    handle,
                    huge_pages: true,
                });
            }
        }

        // SAFETY: Valid file-mapping handle.
        let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, byte_len) };
        if ptr.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(ShmError::OsError {
                message: format!("MapViewOfFile failed: {err}"),
            });
        }

        Ok(Self {
            ptr: ptr.cast::<u8>(),
            handle,
            huge_pages: false,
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
        use std::ffi::c_void;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn UnmapViewOfFile(base: *const c_void) -> i32;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        // SAFETY: `ptr` came from `MapViewOfFile` and `handle` from `Create/OpenFileMappingW`.
        unsafe {
            UnmapViewOfFile(self.ptr.cast::<c_void>());
            CloseHandle(self.handle);
        }
    }
}
