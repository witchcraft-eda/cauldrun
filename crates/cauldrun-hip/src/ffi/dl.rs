#[cfg(target_os = "linux")]
use std::ffi::CString;
use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
#[cfg(target_os = "windows")]
use std::ptr;

// ---- Dynamic shared library handle ----

pub(super) struct DynLib {
    handle: *mut c_void,
}

// SAFETY: OS shared-library handles (`HMODULE` / `dlopen` handle) are process-wide immutable
// references once loaded; symbols are resolved via thread-safe `GetProcAddress` / `dlsym`.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

#[cfg(target_os = "windows")]
mod os_dl {
    use super::*;
    use std::os::windows::ffi::OsStrExt;

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    }

    pub(super) fn load_path(path: &Path) -> Option<DynLib> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        // If loading by absolute path, include its parent directory in the DLL search path
        // so sibling ROCm runtime DLLs (`amd_comgr0702.dll`, `hiprtc-builtins0702.dll`)
        // resolve even when `ROCm\7.x\bin` is not on the process `PATH`.
        let handle = if path.is_absolute() {
            // SAFETY: NUL-terminated UTF-16 path with valid Win32 search flags.
            let h = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
            };
            if !h.is_null() {
                h
            } else {
                // SAFETY: Fallback plain `LoadLibraryW` with NUL-terminated UTF-16 path.
                unsafe { LoadLibraryW(wide.as_ptr()) }
            }
        } else {
            // SAFETY: NUL-terminated UTF-16 module name searched via standard Win32 order.
            unsafe { LoadLibraryW(wide.as_ptr()) }
        };
        if handle.is_null() {
            None
        } else {
            Some(DynLib { handle })
        }
    }

    pub(super) unsafe fn symbol(lib: &DynLib, name: &[u8]) -> Option<*const c_void> {
        debug_assert!(name.last() == Some(&0));
        // SAFETY: `lib.handle` is a valid loaded `HMODULE` and `name` is NUL-terminated ASCII.
        let ptr = unsafe { GetProcAddress(lib.handle, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() { None } else { Some(ptr) }
    }

    pub(super) unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: Matches a non-null `HMODULE` returned by `LoadLibraryW`/`LoadLibraryExW`.
            unsafe {
                let _ = FreeLibrary(handle);
            }
        }
    }

    pub(super) fn rocm_search_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        for var in [
            "HIP_PATH",
            "ROCM_PATH",
            "HIP_PATH_72",
            "HIP_PATH_71",
            "HIP_PATH_70",
        ] {
            if let Ok(val) = std::env::var(var) {
                let p = PathBuf::from(val.trim());
                let bin = p.join("bin");
                if bin.is_dir() && !dirs.contains(&bin) {
                    dirs.push(bin);
                }
                if p.is_dir() && !dirs.contains(&p) {
                    dirs.push(p);
                }
            }
        }
        // Probe standard AMD ROCm Windows install root `C:\Program Files\AMD\ROCm\*` sorted
        // newest version first so ROCm 7.2 is preferred over older installations even when
        // `HIP_PATH` is not present in the active shell environment.
        let rocm_root = Path::new(r"C:\Program Files\AMD\ROCm");
        if let Ok(entries) = std::fs::read_dir(rocm_root) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            versions.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
            for ver in versions {
                let bin = ver.join("bin");
                if bin.is_dir() && !dirs.contains(&bin) {
                    dirs.push(bin);
                }
            }
        }
        dirs
    }

    pub(super) fn load_amdhip64() -> Option<DynLib> {
        // Try ROCm bin directories first (to keep amdhip64 and hiprtc versions matched),
        // then System32 / PATH bare names.
        let search_dirs = rocm_search_dirs();
        let bare_names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];
        for dir in &search_dirs {
            for name in bare_names {
                let cand = dir.join(name);
                if cand.is_file()
                    && let Some(lib) = load_path(&cand)
                {
                    return Some(lib);
                }
            }
        }
        for name in bare_names {
            if let Some(lib) = load_path(Path::new(name)) {
                return Some(lib);
            }
        }
        None
    }

    pub(super) fn load_hiprtc() -> Option<DynLib> {
        let search_dirs = rocm_search_dirs();
        for dir in &search_dirs {
            // Scan `hiprtc*.dll` excluding `hiprtc-builtins*.dll`, newest version name first.
            if let Ok(entries) = std::fs::read_dir(dir) {
                let mut cands: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                            return false;
                        };
                        let lower = fname.to_ascii_lowercase();
                        lower.starts_with("hiprtc")
                            && lower.ends_with(".dll")
                            && !lower.contains("builtins")
                    })
                    .collect();
                cands.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
                for cand in cands {
                    if let Some(lib) = load_path(&cand) {
                        return Some(lib);
                    }
                }
            }
        }
        for name in [
            "hiprtc0702.dll",
            "hiprtc0701.dll",
            "hiprtc0700.dll",
            "hiprtc0604.dll",
            "hiprtc0602.dll",
            "hiprtc.dll",
        ] {
            if let Some(lib) = load_path(Path::new(name)) {
                return Some(lib);
            }
        }
        None
    }
}

#[cfg(target_os = "linux")]
mod os_dl {
    use super::*;

    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub(super) fn load_path(path: &Path) -> Option<DynLib> {
        let cpath = CString::new(path.to_string_lossy().as_bytes()).ok()?;
        // SAFETY: NUL-terminated path with `RTLD_LAZY | RTLD_LOCAL`.
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if handle.is_null() {
            None
        } else {
            Some(DynLib { handle })
        }
    }

    pub(super) unsafe fn symbol(lib: &DynLib, name: &[u8]) -> Option<*const c_void> {
        debug_assert!(name.last() == Some(&0));
        // SAFETY: `lib.handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
        let ptr = unsafe { dlsym(lib.handle, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            None
        } else {
            Some(ptr.cast_const())
        }
    }

    pub(super) unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: Matches a non-null handle returned by `dlopen`.
            unsafe {
                let _ = dlclose(handle);
            }
        }
    }

    fn rocm_lib_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        for var in ["ROCM_PATH", "HIP_PATH"] {
            if let Ok(val) = std::env::var(var) {
                let p = PathBuf::from(val.trim()).join("lib");
                if p.is_dir() && !dirs.contains(&p) {
                    dirs.push(p);
                }
            }
        }
        for default in [
            "/opt/rocm/lib",
            "/opt/rocm/lib64",
            "/usr/lib/x86_64-linux-gnu",
        ] {
            let p = PathBuf::from(default);
            if p.is_dir() && !dirs.contains(&p) {
                dirs.push(p);
            }
        }
        dirs
    }

    pub(super) fn load_amdhip64() -> Option<DynLib> {
        let names = ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"];
        for name in names {
            if let Some(lib) = load_path(Path::new(name)) {
                return Some(lib);
            }
        }
        for dir in rocm_lib_dirs() {
            for name in names {
                let cand = dir.join(name);
                if cand.is_file()
                    && let Some(lib) = load_path(&cand)
                {
                    return Some(lib);
                }
            }
        }
        None
    }

    pub(super) fn load_hiprtc() -> Option<DynLib> {
        let names = ["libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"];
        for name in names {
            if let Some(lib) = load_path(Path::new(name)) {
                return Some(lib);
            }
        }
        for dir in rocm_lib_dirs() {
            for name in names {
                let cand = dir.join(name);
                if cand.is_file()
                    && let Some(lib) = load_path(&cand)
                {
                    return Some(lib);
                }
            }
        }
        None
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        // SAFETY: Releases the OS dynamic library handle held uniquely by this `DynLib`.
        unsafe { os_dl::close(self.handle) };
    }
}

impl DynLib {
    pub(super) fn load_amdhip64() -> Option<Self> {
        os_dl::load_amdhip64()
    }

    pub(super) fn load_hiprtc() -> Option<Self> {
        os_dl::load_hiprtc()
    }

    pub(super) unsafe fn symbol(&self, name: &[u8]) -> Option<*const c_void> {
        // SAFETY: Caller supplies a static NUL-terminated ASCII symbol name for this loaded library.
        unsafe { os_dl::symbol(self, name) }
    }
}
