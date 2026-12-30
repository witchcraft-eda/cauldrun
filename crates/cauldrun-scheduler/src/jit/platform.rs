//! Platform-specific W^X executable memory slab backends for [`super::CodeArena`].
//!
//! - **macOS (`aarch64` & `x86_64`):** `MAP_JIT` with leading/trailing `PROT_NONE` guard pages,
//!   per-thread `pthread_jit_write_protect_np` W^X toggling on Apple Silicon (`aarch64`),
//!   page-granular `mprotect` W^X on `x86_64`, and `sys_icache_invalidate`.
//! - **Linux (`aarch64` & `x86_64`):** `mmap(PROT_NONE)` + interior `mprotect(PROT_READ |
//!   PROT_WRITE)` with `PROT_NONE` guard pages, `mprotect(PROT_READ | PROT_EXEC)` on seal, and
//!   explicit instruction-cache invalidation (`dc cvau`/`ic ivau`/`dsb ish`/`isb` on `aarch64`,
//!   `SeqCst` fence on `x86_64`).
//! - **Windows (`aarch64` & `x86_64`):** `VirtualAlloc` reservation with `PAGE_NOACCESS` guard
//!   pages and `PAGE_READWRITE` interior, `VirtualProtect(PAGE_EXECUTE_READ)` on seal, and
//!   `FlushInstructionCache`.
//! - **iOS/iPadOS, `wasm32`, Miri, and unsupported targets:** returns [`super::JitError::Unavailable`].
#![deny(unsafe_op_in_unsafe_fn)]

use super::JitError;

/// Check whether the current host target supports W^X JIT code allocation.
#[inline]
pub(super) const fn is_jit_supported() -> bool {
    cfg!(all(
        any(
            target_os = "macos",
            target_os = "linux",
            target_os = "windows"
        ),
        any(target_arch = "aarch64", target_arch = "x86_64"),
        not(miri)
    ))
}

#[cfg(all(
    target_os = "macos",
    any(target_arch = "aarch64", target_arch = "x86_64"),
    not(miri)
))]
mod imp {
    use super::JitError;
    use crate::memory::os_page_size;
    use std::ffi::{c_int, c_void};

    const PROT_NONE: c_int = 0x0;
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const PROT_EXEC: c_int = 0x4;

    const MAP_PRIVATE: c_int = 0x0002;
    const MAP_FIXED: c_int = 0x0010;
    const MAP_JIT: c_int = 0x0800;
    const MAP_ANON: c_int = 0x1000;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn sys_icache_invalidate(start: *mut c_void, len: usize);

        #[cfg(target_arch = "aarch64")]
        fn pthread_jit_write_protect_supported_np() -> c_int;
        #[cfg(target_arch = "aarch64")]
        fn pthread_jit_write_protect_np(enabled: c_int);
    }

    #[inline]
    fn has_per_thread_jit_write_protect() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: Thread-safe read-only Darwin libc capability query.
            unsafe { pthread_jit_write_protect_supported_np() != 0 }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    pub(in crate::jit) struct PlatformWriteGuard {
        aprr_active: bool,
    }

    impl Drop for PlatformWriteGuard {
        fn drop(&mut self) {
            if self.aprr_active {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: Restores per-thread Apple Silicon APRR write-protection (`RX`)
                // unconditionally, including across panic unwinds.
                unsafe {
                    pthread_jit_write_protect_np(1);
                }
            }
        }
    }

    pub(in crate::jit) struct PlatformSlab {
        usable_ptr: *mut u8,
        usable_bytes: usize,
        page_size: usize,
        uses_aprr: bool,
        lead_guard: Option<*mut u8>,
        trail_guard: Option<*mut u8>,
        contiguous_base: Option<(*mut u8, usize)>,
    }

    // SAFETY: The underlying virtual mapping has a stable process-wide address and is synchronized
    // by `CodeArena` locking and W^X state transitions.
    unsafe impl Send for PlatformSlab {}
    // SAFETY: Sealed code slices are strictly immutable (`RX`) and concurrent writes target
    // disjoint reserved subranges.
    unsafe impl Sync for PlatformSlab {}

    impl PlatformSlab {
        pub(in crate::jit) fn allocate(requested_bytes: usize) -> Result<Self, JitError> {
            let page_size = os_page_size();
            let usable_bytes = requested_bytes
                .max(page_size)
                .checked_next_multiple_of(page_size)
                .ok_or_else(|| JitError::InvalidArgument {
                    message: format!("slab size {requested_bytes} overflows page alignment"),
                })?;

            let total_len = page_size
                .checked_mul(2)
                .and_then(|guards| guards.checked_add(usable_bytes))
                .ok_or_else(|| JitError::InvalidArgument {
                    message: format!("slab size {usable_bytes} + guard pages overflows usize"),
                })?;

            let uses_aprr = has_per_thread_jit_write_protect();
            let map_failed = (!0usize) as *mut c_void;

            // Strategy 1 (macOS x86_64 / non-APRR): reserve `[guard | usable | guard]` as
            // `PROT_NONE`, then `MAP_FIXED` the interior as `PROT_READ | PROT_WRITE`.
            if !uses_aprr {
                // SAFETY: Anonymous `PROT_NONE` virtual reservation of `total_len` bytes.
                let base = unsafe {
                    mmap(
                        std::ptr::null_mut(),
                        total_len,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANON,
                        -1,
                        0,
                    )
                };

                if !base.is_null() && base != map_failed {
                    // SAFETY: `base` spans `page_size + usable_bytes + page_size`.
                    let interior = unsafe { base.cast::<u8>().add(page_size).cast::<c_void>() };
                    // SAFETY: Replaces interior of our `PROT_NONE` reservation with writable pages.
                    let mapped = unsafe {
                        mmap(
                            interior,
                            usable_bytes,
                            PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON | MAP_FIXED,
                            -1,
                            0,
                        )
                    };

                    if !mapped.is_null() && mapped != map_failed {
                        return Ok(Self {
                            usable_ptr: mapped.cast::<u8>(),
                            usable_bytes,
                            page_size,
                            uses_aprr: false,
                            lead_guard: None,
                            trail_guard: None,
                            contiguous_base: Some((base.cast::<u8>(), total_len)),
                        });
                    }

                    // SAFETY: Clean up Strategy 1 reservation on failure.
                    unsafe {
                        munmap(base, total_len);
                    }
                }
            }

            // Strategy 2 (Apple Silicon `MAP_JIT` + APRR): allocate `[lead | usable | trail]` in
            // XNU's `MAP_JIT` submap, then protect or carve out the leading/trailing guard pages.
            let jit_prot = if uses_aprr {
                PROT_READ | PROT_WRITE | PROT_EXEC
            } else {
                PROT_READ | PROT_WRITE
            };

            // SAFETY: Anonymous `MAP_JIT` allocation of `total_len` page-aligned bytes.
            let jit_base = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    total_len,
                    jit_prot,
                    MAP_PRIVATE | MAP_ANON | MAP_JIT,
                    -1,
                    0,
                )
            };

            if jit_base.is_null() || jit_base == map_failed {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("mmap MAP_JIT ({total_len} bytes) failed: {err}"),
                });
            }

            // SAFETY: `jit_base` spans `page_size + usable_bytes + page_size`.
            let (usable_ptr, trailing_ptr) = unsafe {
                let base_u8 = jit_base.cast::<u8>();
                (
                    base_u8.add(page_size),
                    base_u8.add(page_size + usable_bytes),
                )
            };

            // First try marking leading/trailing pages `PROT_NONE` in place.
            // SAFETY: Both guard ranges are page-aligned and strictly inside `jit_base..+total_len`.
            let mp_ok = unsafe {
                mprotect(jit_base, page_size, PROT_NONE) == 0
                    && mprotect(trailing_ptr.cast::<c_void>(), page_size, PROT_NONE) == 0
            };

            if mp_ok {
                return Ok(Self {
                    usable_ptr,
                    usable_bytes,
                    page_size,
                    uses_aprr,
                    lead_guard: None,
                    trail_guard: None,
                    contiguous_base: Some((jit_base.cast::<u8>(), total_len)),
                });
            }

            // On Apple Silicon XNU (hardened runtime / APRR `MAP_JIT` submap), `mprotect` on
            // `MAP_JIT` pages returns `EACCES`. Unmap the leading and trailing guard pages to
            // establish hardware fault-on-access virtual guard pages around `usable_ptr`, and
            // best-effort claim them with `PROT_NONE` if the kernel allows.
            // SAFETY: Leading and trailing pages are page-aligned subranges of `jit_base`.
            let unmap_ok = unsafe {
                munmap(jit_base, page_size) == 0
                    && munmap(trailing_ptr.cast::<c_void>(), page_size) == 0
            };

            if !unmap_ok {
                let err = std::io::Error::last_os_error();
                // SAFETY: Release any remaining mapping on error.
                unsafe {
                    munmap(jit_base, total_len);
                }
                return Err(JitError::OsError {
                    message: format!("failed to carve MAP_JIT guard pages: {err}"),
                });
            }

            // Best-effort non-`MAP_FIXED` `PROT_NONE` guard placement in the carved slots; if the
            // kernel places the mapping elsewhere (outside the JIT submap), unmap the probe and
            // rely on the unmapped 1-page virtual holes (smaller than any `>= 3`-page slab).
            let lead_guard = try_claim_guard_page(jit_base.cast::<u8>(), page_size);
            let trail_guard = try_claim_guard_page(trailing_ptr, page_size);

            Ok(Self {
                usable_ptr,
                usable_bytes,
                page_size,
                uses_aprr,
                lead_guard,
                trail_guard,
                contiguous_base: None,
            })
        }

        #[inline]
        pub(in crate::jit) const fn usable_ptr(&self) -> *mut u8 {
            self.usable_ptr
        }

        #[inline]
        pub(in crate::jit) const fn usable_bytes(&self) -> usize {
            self.usable_bytes
        }

        #[inline]
        pub(in crate::jit) const fn page_size(&self) -> usize {
            self.page_size
        }

        #[inline]
        pub(in crate::jit) const fn uses_per_thread_wx(&self) -> bool {
            self.uses_aprr
        }

        #[inline]
        pub(in crate::jit) fn begin_write(&self) -> PlatformWriteGuard {
            if self.uses_aprr {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: Temporarily enables thread-local JIT write permission (`RW`, non-exec)
                // on Apple Silicon; `PlatformWriteGuard::drop` unconditionally restores `RX`.
                unsafe {
                    pthread_jit_write_protect_np(0);
                }
            }

            PlatformWriteGuard {
                aprr_active: self.uses_aprr,
            }
        }

        pub(in crate::jit) fn seal_range(
            &self,
            code_ptr: *mut u8,
            code_len: usize,
            page_start: *mut u8,
            page_len: usize,
            write_guard: PlatformWriteGuard,
        ) -> Result<(), JitError> {
            if self.uses_aprr {
                // SAFETY: `code_ptr..code_ptr + code_len` lies inside `self.usable_ptr` and was
                // just written by the caller; flush I-cache before dropping `write_guard`.
                unsafe {
                    sys_icache_invalidate(code_ptr.cast::<c_void>(), code_len);
                }

                drop(write_guard);
                return Ok(());
            }

            drop(write_guard);

            // SAFETY: `[page_start, page_start + page_len)` is page-aligned and strictly inside
            // this slab's writable interior; transitions `RW -> RX` so it is never `RWX`.
            let rc =
                unsafe { mprotect(page_start.cast::<c_void>(), page_len, PROT_READ | PROT_EXEC) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("mprotect PROT_READ|PROT_EXEC failed: {err}"),
                });
            }

            // SAFETY: Flush instruction cache over the sealed executable bytes.
            unsafe {
                sys_icache_invalidate(code_ptr.cast::<c_void>(), code_len);
            }

            Ok(())
        }

        pub(in crate::jit) fn reset_for_reuse(&self) -> Result<(), JitError> {
            if self.uses_aprr {
                return Ok(());
            }

            // SAFETY: Caller guarantees zero live allocations exist in this slab; transitions
            // interior pages back from `RX` to `RW` (never `RWX`) prior to reuse.
            let rc = unsafe {
                mprotect(
                    self.usable_ptr.cast::<c_void>(),
                    self.usable_bytes,
                    PROT_READ | PROT_WRITE,
                )
            };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("mprotect PROT_READ|PROT_WRITE reset failed: {err}"),
                });
            }

            Ok(())
        }
    }

    impl Drop for PlatformSlab {
        fn drop(&mut self) {
            if let Some((base, total_len)) = self.contiguous_base {
                // SAFETY: `base` and `total_len` cover the entire contiguous guard+usable+guard
                // mapping owned by this slab.
                unsafe {
                    munmap(base.cast::<c_void>(), total_len);
                }
                return;
            }

            // SAFETY: Each non-`None` pointer was individually returned by `mmap` for this slab.
            unsafe {
                munmap(self.usable_ptr.cast::<c_void>(), self.usable_bytes);
                if let Some(lead) = self.lead_guard {
                    munmap(lead.cast::<c_void>(), self.page_size);
                }
                if let Some(trail) = self.trail_guard {
                    munmap(trail.cast::<c_void>(), self.page_size);
                }
            }
        }
    }

    fn try_claim_guard_page(target: *mut u8, page_size: usize) -> Option<*mut u8> {
        let map_failed = (!0usize) as *mut c_void;

        // SAFETY: Non-`MAP_FIXED` address hint requesting a `PROT_NONE` guard page; cannot
        // overwrite any existing mapping.
        let got = unsafe {
            mmap(
                target.cast::<c_void>(),
                page_size,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };

        if got.is_null() || got == map_failed {
            return None;
        }

        if got.cast::<u8>() == target {
            Some(target)
        } else {
            // SAFETY: Kernel placed the mapping at a different address; release it cleanly.
            unsafe {
                munmap(got, page_size);
            }
            None
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64"),
    not(miri)
))]
mod imp {
    use super::JitError;
    use crate::memory::os_page_size;
    use std::ffi::{c_int, c_void};

    const PROT_NONE: c_int = 0x0;
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const PROT_EXEC: c_int = 0x4;

    const MAP_PRIVATE: c_int = 0x02;
    const MAP_ANONYMOUS: c_int = 0x20;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    }

    pub(in crate::jit) struct PlatformWriteGuard;

    pub(in crate::jit) struct PlatformSlab {
        base: *mut u8,
        total_len: usize,
        usable_ptr: *mut u8,
        usable_bytes: usize,
        page_size: usize,
    }

    // SAFETY: Virtual mapping address is process-wide and synchronized by `CodeArena`.
    unsafe impl Send for PlatformSlab {}
    // SAFETY: Sealed pages are immutable (`RX`) and concurrent writes target disjoint pages.
    unsafe impl Sync for PlatformSlab {}

    #[cfg(target_arch = "aarch64")]
    unsafe fn flush_icache_linux(start: *const u8, len: usize) {
        if len == 0 {
            return;
        }

        let ctr: usize;
        // SAFETY: `ctr_el0` is readable from EL0 on Linux aarch64 and reports cache line sizes.
        unsafe {
            std::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        }

        let dline = 4usize << ((ctr >> 16) & 0xf);
        let iline = 4usize << (ctr & 0xf);
        let start_addr = start.addr();
        let end_addr = start_addr.saturating_add(len);

        let mut addr = start_addr & !(dline - 1);
        while addr < end_addr {
            // SAFETY: `addr` points inside a readable mapped page of the sealed code slab.
            unsafe {
                std::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags));
            }
            addr = addr.saturating_add(dline);
        }

        // SAFETY: Ensure data cache clean completes before instruction cache invalidation.
        unsafe {
            std::arch::asm!("dsb ish", options(nostack, preserves_flags));
        }

        let mut iaddr = start_addr & !(iline - 1);
        while iaddr < end_addr {
            // SAFETY: `iaddr` points inside a readable/executable mapped page of the code slab.
            unsafe {
                std::arch::asm!("ic ivau, {}", in(reg) iaddr, options(nostack, preserves_flags));
            }
            iaddr = iaddr.saturating_add(iline);
        }

        // SAFETY: Complete I-cache invalidation and synchronize the instruction pipeline.
        unsafe {
            std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn flush_icache_linux(_start: *const u8, _len: usize) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    impl PlatformSlab {
        pub(in crate::jit) fn allocate(requested_bytes: usize) -> Result<Self, JitError> {
            let page_size = os_page_size();
            let usable_bytes = requested_bytes
                .max(page_size)
                .checked_next_multiple_of(page_size)
                .ok_or_else(|| JitError::InvalidArgument {
                    message: format!("slab size {requested_bytes} overflows page alignment"),
                })?;

            let total_len = page_size
                .checked_mul(2)
                .and_then(|guards| guards.checked_add(usable_bytes))
                .ok_or_else(|| JitError::InvalidArgument {
                    message: format!("slab size {usable_bytes} + guard pages overflows usize"),
                })?;

            let map_failed = (!0usize) as *mut c_void;

            // SAFETY: Reserve leading guard, usable interior, and trailing guard as `PROT_NONE`.
            let base = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    total_len,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };

            if base.is_null() || base == map_failed {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("mmap ({total_len} bytes) failed: {err}"),
                });
            }

            // SAFETY: `usable_ptr` is page-aligned and strictly inside `base..base + total_len`.
            let usable_ptr = unsafe { base.cast::<u8>().add(page_size) };
            let rc = unsafe {
                mprotect(
                    usable_ptr.cast::<c_void>(),
                    usable_bytes,
                    PROT_READ | PROT_WRITE,
                )
            };

            if rc != 0 {
                let err = std::io::Error::last_os_error();
                // SAFETY: Unmap failed reservation cleanly.
                unsafe {
                    munmap(base, total_len);
                }
                return Err(JitError::OsError {
                    message: format!("mprotect PROT_READ|PROT_WRITE failed: {err}"),
                });
            }

            Ok(Self {
                base: base.cast::<u8>(),
                total_len,
                usable_ptr,
                usable_bytes,
                page_size,
            })
        }

        #[inline]
        pub(in crate::jit) const fn usable_ptr(&self) -> *mut u8 {
            self.usable_ptr
        }

        #[inline]
        pub(in crate::jit) const fn usable_bytes(&self) -> usize {
            self.usable_bytes
        }

        #[inline]
        pub(in crate::jit) const fn page_size(&self) -> usize {
            self.page_size
        }

        #[inline]
        pub(in crate::jit) const fn uses_per_thread_wx(&self) -> bool {
            false
        }

        #[inline]
        pub(in crate::jit) fn begin_write(&self) -> PlatformWriteGuard {
            PlatformWriteGuard
        }

        pub(in crate::jit) fn seal_range(
            &self,
            code_ptr: *mut u8,
            code_len: usize,
            page_start: *mut u8,
            page_len: usize,
            _write_guard: PlatformWriteGuard,
        ) -> Result<(), JitError> {
            // SAFETY: `[page_start, page_start + page_len)` is page-aligned and exclusively owned
            // by this allocation; transitions `RW -> RX` without ever mapping `RWX`.
            let rc =
                unsafe { mprotect(page_start.cast::<c_void>(), page_len, PROT_READ | PROT_EXEC) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("mprotect PROT_READ|PROT_EXEC failed: {err}"),
                });
            }

            // SAFETY: `[code_ptr, code_ptr + code_len)` is mapped `PROT_READ | PROT_EXEC`.
            unsafe {
                flush_icache_linux(code_ptr, code_len);
            }

            Ok(())
        }

        pub(in crate::jit) fn reset_for_reuse(&self) -> Result<(), JitError> {
            // SAFETY: Caller guarantees zero live allocations exist in this slab.
            let rc = unsafe {
                mprotect(
                    self.usable_ptr.cast::<c_void>(),
                    self.usable_bytes,
                    PROT_READ | PROT_WRITE,
                )
            };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("mprotect PROT_READ|PROT_WRITE reset failed: {err}"),
                });
            }

            Ok(())
        }
    }

    impl Drop for PlatformSlab {
        fn drop(&mut self) {
            // SAFETY: `self.base` and `self.total_len` came directly from `mmap`.
            unsafe {
                munmap(self.base.cast::<c_void>(), self.total_len);
            }
        }
    }
}

#[cfg(all(
    target_os = "windows",
    any(target_arch = "aarch64", target_arch = "x86_64"),
    not(miri)
))]
mod imp {
    use super::JitError;
    use crate::memory::os_page_size;
    use std::ffi::c_void;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;

    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            addr: *mut c_void,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            addr: *mut c_void,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn FlushInstructionCache(process: *mut c_void, base: *const c_void, size: usize) -> i32;
    }

    pub(in crate::jit) struct PlatformWriteGuard;

    pub(in crate::jit) struct PlatformSlab {
        base: *mut u8,
        usable_ptr: *mut u8,
        usable_bytes: usize,
        page_size: usize,
    }

    // SAFETY: VirtualAlloc base address is process-wide and synchronized by `CodeArena`.
    unsafe impl Send for PlatformSlab {}
    // SAFETY: Sealed pages are immutable (`PAGE_EXECUTE_READ`) and writes target disjoint pages.
    unsafe impl Sync for PlatformSlab {}

    impl PlatformSlab {
        pub(in crate::jit) fn allocate(requested_bytes: usize) -> Result<Self, JitError> {
            let page_size = os_page_size();
            let usable_bytes = requested_bytes
                .max(page_size)
                .checked_next_multiple_of(page_size)
                .ok_or_else(|| JitError::InvalidArgument {
                    message: format!("slab size {requested_bytes} overflows page alignment"),
                })?;

            let total_len = page_size
                .checked_mul(2)
                .and_then(|guards| guards.checked_add(usable_bytes))
                .ok_or_else(|| JitError::InvalidArgument {
                    message: format!("slab size {usable_bytes} + guard pages overflows usize"),
                })?;

            // SAFETY: Reserve full address span for `[guard | usable | guard]`.
            let base = unsafe {
                VirtualAlloc(std::ptr::null_mut(), total_len, MEM_RESERVE, PAGE_NOACCESS)
            };
            if base.is_null() {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("VirtualAlloc MEM_RESERVE ({total_len} bytes) failed: {err}"),
                });
            }

            // SAFETY: Commit leading guard (`PAGE_NOACCESS`), usable interior (`PAGE_READWRITE`),
            // and trailing guard (`PAGE_NOACCESS`) inside the reserved span.
            let (lead, interior, trail) = unsafe {
                let interior_addr = base.cast::<u8>().add(page_size).cast::<c_void>();
                let trail_addr = base
                    .cast::<u8>()
                    .add(page_size + usable_bytes)
                    .cast::<c_void>();
                let l = VirtualAlloc(base, page_size, MEM_COMMIT, PAGE_NOACCESS);
                let i = VirtualAlloc(interior_addr, usable_bytes, MEM_COMMIT, PAGE_READWRITE);
                let t = VirtualAlloc(trail_addr, page_size, MEM_COMMIT, PAGE_NOACCESS);
                (l, i, t)
            };

            if lead.is_null() || interior.is_null() || trail.is_null() {
                let err = std::io::Error::last_os_error();
                // SAFETY: Release the full reservation on partial commit failure.
                unsafe {
                    VirtualFree(base, 0, MEM_RELEASE);
                }
                return Err(JitError::OsError {
                    message: format!("VirtualAlloc MEM_COMMIT failed: {err}"),
                });
            }

            Ok(Self {
                base: base.cast::<u8>(),
                usable_ptr: interior.cast::<u8>(),
                usable_bytes,
                page_size,
            })
        }

        #[inline]
        pub(in crate::jit) const fn usable_ptr(&self) -> *mut u8 {
            self.usable_ptr
        }

        #[inline]
        pub(in crate::jit) const fn usable_bytes(&self) -> usize {
            self.usable_bytes
        }

        #[inline]
        pub(in crate::jit) const fn page_size(&self) -> usize {
            self.page_size
        }

        #[inline]
        pub(in crate::jit) const fn uses_per_thread_wx(&self) -> bool {
            false
        }

        #[inline]
        pub(in crate::jit) fn begin_write(&self) -> PlatformWriteGuard {
            PlatformWriteGuard
        }

        pub(in crate::jit) fn seal_range(
            &self,
            code_ptr: *mut u8,
            code_len: usize,
            page_start: *mut u8,
            page_len: usize,
            _write_guard: PlatformWriteGuard,
        ) -> Result<(), JitError> {
            let mut old_protect: u32 = 0;

            // SAFETY: `[page_start, page_start + page_len)` is page-aligned and exclusively owned;
            // transitions `PAGE_READWRITE -> PAGE_EXECUTE_READ` (strict W^X).
            let ok = unsafe {
                VirtualProtect(
                    page_start.cast::<c_void>(),
                    page_len,
                    PAGE_EXECUTE_READ,
                    &mut old_protect,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("VirtualProtect PAGE_EXECUTE_READ failed: {err}"),
                });
            }

            // SAFETY: Flush instruction cache for the current process over the sealed range.
            let flushed = unsafe {
                FlushInstructionCache(GetCurrentProcess(), code_ptr.cast::<c_void>(), code_len)
            };
            if flushed == 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("FlushInstructionCache failed: {err}"),
                });
            }

            Ok(())
        }

        pub(in crate::jit) fn reset_for_reuse(&self) -> Result<(), JitError> {
            let mut old_protect: u32 = 0;

            // SAFETY: Caller guarantees zero live allocations exist in this slab.
            let ok = unsafe {
                VirtualProtect(
                    self.usable_ptr.cast::<c_void>(),
                    self.usable_bytes,
                    PAGE_READWRITE,
                    &mut old_protect,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                return Err(JitError::OsError {
                    message: format!("VirtualProtect PAGE_READWRITE reset failed: {err}"),
                });
            }

            Ok(())
        }
    }

    impl Drop for PlatformSlab {
        fn drop(&mut self) {
            // SAFETY: `self.base` was returned by `VirtualAlloc(..., MEM_RESERVE, ...)`.
            unsafe {
                VirtualFree(self.base.cast::<c_void>(), 0, MEM_RELEASE);
            }
        }
    }
}

#[cfg(not(all(
    any(target_os = "macos", target_os = "linux", target_os = "windows"),
    any(target_arch = "aarch64", target_arch = "x86_64"),
    not(miri)
)))]
mod imp {
    use super::JitError;

    pub(in crate::jit) struct PlatformWriteGuard;

    pub(in crate::jit) struct PlatformSlab {
        _private: (),
    }

    impl PlatformSlab {
        pub(in crate::jit) fn allocate(_requested_bytes: usize) -> Result<Self, JitError> {
            Err(JitError::Unavailable {
                reason: "JIT executable memory allocation is unavailable on this platform or under Miri",
            })
        }

        #[inline]
        pub(in crate::jit) const fn usable_ptr(&self) -> *mut u8 {
            std::ptr::NonNull::dangling().as_ptr()
        }

        #[inline]
        pub(in crate::jit) const fn usable_bytes(&self) -> usize {
            0
        }

        #[inline]
        pub(in crate::jit) const fn page_size(&self) -> usize {
            4096
        }

        #[inline]
        pub(in crate::jit) const fn uses_per_thread_wx(&self) -> bool {
            false
        }

        #[inline]
        pub(in crate::jit) fn begin_write(&self) -> PlatformWriteGuard {
            PlatformWriteGuard
        }

        pub(in crate::jit) fn seal_range(
            &self,
            _code_ptr: *mut u8,
            _code_len: usize,
            _page_start: *mut u8,
            _page_len: usize,
            _write_guard: PlatformWriteGuard,
        ) -> Result<(), JitError> {
            Err(JitError::Unavailable {
                reason: "JIT executable memory sealing is unavailable on this platform or under Miri",
            })
        }

        pub(in crate::jit) fn reset_for_reuse(&self) -> Result<(), JitError> {
            Err(JitError::Unavailable {
                reason: "JIT executable memory reuse is unavailable on this platform or under Miri",
            })
        }
    }
}

pub(super) use imp::{PlatformSlab, PlatformWriteGuard};
