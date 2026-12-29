//! OS available-memory probes, page-size discovery, huge-page advisory helpers, and NUMA
//! first-touched [`NumaBuffer`] allocations across macOS, Linux, and Windows.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::scheduler::{LocalityPolicy, SyncMutPtr, WorkScheduler};
use cauldrun_core::{LANE_ALIGN, MemBuffer, MemoryBudget};
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Transparent huge-page (`2 MiB`) alignment / advisory threshold for worker arenas and bulk
/// NUMA first-touch partitions.
pub const HUGE_PAGE_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;

static OS_PAGE_SIZE: OnceLock<usize> = OnceLock::new();

/// Query and cache the host OS virtual-memory page size in bytes (`16 KiB` on Apple Silicon
/// macOS, `4 KiB` on standard x86_64 Linux/Windows, or `sysconf(_SC_PAGESIZE)` on Unix).
#[inline]
pub fn os_page_size() -> usize {
    *OS_PAGE_SIZE.get_or_init(probe_os_page_size)
}

fn probe_os_page_size() -> usize {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        const SC_PAGESIZE: std::ffi::c_int = 29;
        unsafe extern "C" {
            fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
        }

        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe read-only POSIX query.
        let val = unsafe { sysconf(SC_PAGESIZE) };
        if val > 0 && (val as usize).is_power_of_two() {
            return val as usize;
        }

        if cfg!(target_arch = "aarch64") {
            16_384
        } else {
            4096
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        const SC_PAGESIZE: std::ffi::c_int = 30;
        unsafe extern "C" {
            fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
        }

        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe read-only POSIX query.
        let val = unsafe { sysconf(SC_PAGESIZE) };
        if val > 0 && (val as usize).is_power_of_two() {
            return val as usize;
        }

        4096
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        #[repr(C)]
        struct SystemInfo {
            w_processor_architecture: u16,
            w_reserved: u16,
            dw_page_size: u32,
            lp_min_app_addr: *mut std::ffi::c_void,
            lp_max_app_addr: *mut std::ffi::c_void,
            dw_active_processor_mask: usize,
            dw_number_of_processors: u32,
            dw_processor_type: u32,
            dw_allocation_granularity: u32,
            w_processor_level: u16,
            w_processor_revision: u16,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetSystemInfo(lp_system_info: *mut SystemInfo);
        }

        let mut info = MaybeUninit::<SystemInfo>::zeroed();
        // SAFETY: `GetSystemInfo` writes a valid `SYSTEM_INFO` struct into `info`.
        unsafe {
            GetSystemInfo(info.as_mut_ptr());
            let info = info.assume_init();
            if info.dw_page_size > 0 && (info.dw_page_size as usize).is_power_of_two() {
                return info.dw_page_size as usize;
            }
        }

        4096
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    )))]
    {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            16_384
        } else {
            4096
        }
    }
}

/// Compute the page-aware chunk stride in bytes for parallel NUMA first-touch placement across
/// `lanes` fast workers.
///
/// Uses [`os_page_size()`] (`16 KiB` on Apple Silicon, `4 KiB` on x86_64) for moderate buffers
/// and escalates to [`HUGE_PAGE_THRESHOLD_BYTES`] (`2 MiB`) once `total_bytes` spans at least
/// `max(lanes, 2)` full huge pages so transparent huge pages are never split across NUMA nodes.
#[inline]
pub fn first_touch_chunk_bytes(total_bytes: usize, lanes: usize) -> usize {
    let page = os_page_size();
    let thp_min = HUGE_PAGE_THRESHOLD_BYTES.saturating_mul(lanes.max(2));

    if total_bytes >= thp_min {
        HUGE_PAGE_THRESHOLD_BYTES
    } else {
        page
    }
}

/// Advise the OS kernel to back a `>= 2 MiB` allocation range with transparent huge pages
/// (`MADV_HUGEPAGE` on Linux; advisory `MADV_WILLNEED` returning `false` on macOS; clean no-op
/// on other platforms and under Miri).
///
/// Only advises whole OS-page-aligned pages strictly contained inside `[ptr, ptr + byte_len)`
/// so neighboring heap objects are never affected.
#[cfg_attr(
    not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "macos", not(miri)),
    )),
    allow(unused_variables)
)]
pub(crate) fn advise_hugepages_range(ptr: *mut u8, byte_len: usize) -> bool {
    if ptr.is_null() || byte_len < HUGE_PAGE_THRESHOLD_BYTES {
        return false;
    }

    let page = os_page_size();
    let addr = ptr.addr();
    let Some(end_raw) = addr.checked_add(byte_len) else {
        return false;
    };

    let start = addr.checked_next_multiple_of(page).unwrap_or(end_raw);
    let end = end_raw & !(page - 1);
    if end <= start || (end - start) < page {
        return false;
    }

    let advised_ptr = ptr.with_addr(start).cast::<std::ffi::c_void>();
    let advised_len = end - start;

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        const MADV_HUGEPAGE: std::ffi::c_int = 14;
        unsafe extern "C" {
            fn madvise(
                addr: *mut std::ffi::c_void,
                length: usize,
                advice: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }

        // SAFETY: `[advised_ptr, advised_ptr + advised_len)` is page-aligned and strictly
        // inside the caller's live allocation; `MADV_HUGEPAGE` is strictly advisory.
        unsafe { madvise(advised_ptr, advised_len, MADV_HUGEPAGE) == 0 }
    }

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        const MADV_WILLNEED: std::ffi::c_int = 3;
        unsafe extern "C" {
            fn madvise(
                addr: *mut std::ffi::c_void,
                length: usize,
                advice: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }

        // SAFETY: `[advised_ptr, advised_ptr + advised_len)` is page-aligned and strictly
        // inside the caller's live allocation; `MADV_WILLNEED` is strictly advisory.
        let _ = unsafe { madvise(advised_ptr, advised_len, MADV_WILLNEED) };
        false
    }

    #[cfg(not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "macos", not(miri)),
    )))]
    {
        false
    }
}

/// Apply [`advise_hugepages_range`] to a worker or driver `MemBuffer` scratch arena when its
/// capacity meets or exceeds [`HUGE_PAGE_THRESHOLD_BYTES`] (`2 MiB`).
#[inline]
pub(crate) fn advise_arena_hugepages(arena: &mut MemBuffer) -> bool {
    let len = arena.len();
    if len < HUGE_PAGE_THRESHOLD_BYTES {
        return false;
    }

    advise_hugepages_range(arena.as_mut_ptr().cast::<u8>(), len)
}

/// Page-aligned, NUMA-first-touched owned buffer initialized in parallel across a
/// [`WorkScheduler`]'s fast locality domains.
///
/// Unlike `vec![value; n]` (which faults every page onto the calling thread's local NUMA node
/// before parallel work begins), [`NumaBuffer`] allocates uninitialized page-aligned memory,
/// applies [`HUGE_PAGE_THRESHOLD_BYTES`] (`MADV_HUGEPAGE`) advisories when `>= 2 MiB`, and
/// performs parallel first-touch writes in OS-page / `2 MiB`-THP chunks so each NUMA domain
/// backs its own range in local DRAM.
pub struct NumaBuffer<T> {
    ptr: NonNull<u8>,
    len: usize,
    layout: Option<Layout>,
    page_align: usize,
    huge_page_hint: bool,
    _marker: PhantomData<T>,
}

// SAFETY: `NumaBuffer<T>` exclusively owns its backing `[T]` storage.
unsafe impl<T: Send> Send for NumaBuffer<T> {}
// SAFETY: Shared references `&NumaBuffer<T>` only expose `&[T]`.
unsafe impl<T: Sync> Sync for NumaBuffer<T> {}

struct RawAllocGuard {
    ptr: NonNull<u8>,
    layout: Layout,
    disarmed: bool,
}

impl Drop for RawAllocGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            // SAFETY: `self.ptr` was allocated with `std::alloc::alloc(self.layout)`.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

struct PartialChunkInitGuard<T> {
    ptr: NonNull<u8>,
    layout: Option<Layout>,
    chunk_elems: usize,
    chunk_inits: Vec<AtomicUsize>,
    disarmed: bool,
    _marker: PhantomData<T>,
}

impl<T> Drop for PartialChunkInitGuard<T> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }

        if std::mem::needs_drop::<T>() {
            let base = self.ptr.as_ptr().cast::<T>();
            for (chunk_idx, count) in self.chunk_inits.iter().enumerate() {
                let initialized = count.load(Ordering::Acquire);
                let start = chunk_idx * self.chunk_elems;

                for offset in 0..initialized {
                    // SAFETY: `offset < initialized` proves element `start + offset` was written
                    // once and all workers joined before `PartialChunkInitGuard` dropped.
                    unsafe {
                        std::ptr::drop_in_place(base.add(start + offset));
                    }
                }
            }
        }

        if let Some(layout) = self.layout {
            // SAFETY: `self.ptr` was allocated with `std::alloc::alloc(layout)`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl<T> NumaBuffer<T> {
    fn alloc_raw(len: usize) -> (NonNull<u8>, Option<Layout>, usize, bool) {
        let align = os_page_size()
            .max(LANE_ALIGN)
            .max(std::mem::align_of::<T>());
        let elem_size = std::mem::size_of::<T>();

        if len == 0 || elem_size == 0 {
            return (NonNull::<T>::dangling().cast::<u8>(), None, align, false);
        }

        let raw_bytes = len
            .checked_mul(elem_size)
            .expect("NumaBuffer byte length overflow");
        let padded_bytes = raw_bytes
            .checked_next_multiple_of(align)
            .expect("NumaBuffer page alignment overflow");
        let layout = Layout::from_size_align(padded_bytes, align).expect("valid NumaBuffer layout");

        // SAFETY: `padded_bytes > 0` and `align` is a power of two.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };

        let huge_page_hint = advise_hugepages_range(ptr.as_ptr(), padded_bytes);

        (ptr, Some(layout), align, huge_page_hint)
    }

    /// Allocate a page-aligned buffer of `len` elements and initialize every element to `value`
    /// using parallel page-aware NUMA first-touch writes on `scheduler`.
    pub fn filled(scheduler: &WorkScheduler, len: usize, value: T) -> Self
    where
        T: Copy + Send + Sync,
    {
        let (ptr, layout, page_align, huge_page_hint) = Self::alloc_raw(len);

        if len == 0 || std::mem::size_of::<T>() == 0 {
            return Self {
                ptr,
                len,
                layout,
                page_align,
                huge_page_hint,
                _marker: PhantomData,
            };
        }

        let mut guard = layout.map(|l| RawAllocGuard {
            ptr,
            layout: l,
            disarmed: false,
        });

        let total_bytes = len.saturating_mul(std::mem::size_of::<T>());
        let stride_bytes = first_touch_chunk_bytes(total_bytes, scheduler.fast_lanes());
        let chunk_elems = (stride_bytes / std::mem::size_of::<T>().max(1)).max(1);

        // SAFETY: `ptr` owns `len` uninitialized `MaybeUninit<T>` slots aligned for `T`.
        let uninit_slice =
            unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<MaybeUninit<T>>(), len) };

        if len <= chunk_elems {
            uninit_slice.fill(MaybeUninit::new(value));
        } else {
            let _ = scheduler
                .batch(10)
                .fast_only()
                .locality(LocalityPolicy::AllDomains)
                .for_each_chunks_mut(uninit_slice, chunk_elems, |_, chunk, _| {
                    chunk.fill(MaybeUninit::new(value));
                });
        }

        if let Some(ref mut g) = guard {
            g.disarmed = true;
        }

        Self {
            ptr,
            len,
            layout,
            page_align,
            huge_page_hint,
            _marker: PhantomData,
        }
    }

    /// Allocate a page-aligned buffer of `len` default-initialized elements using parallel
    /// page-aware NUMA first-touch writes on `scheduler`.
    #[inline]
    pub fn zeroed(scheduler: &WorkScheduler, len: usize) -> Self
    where
        T: Copy + Default + Send + Sync,
    {
        Self::filled(scheduler, len, T::default())
    }

    /// Allocate a page-aligned buffer of `len` elements initialized by `f(index)` in parallel
    /// page-aware NUMA first-touch chunks on `scheduler`.
    ///
    /// Panic-safe: if `f` panics, every already-initialized element is dropped cleanly and the
    /// backing allocation is freed before unwinding.
    pub fn from_fn<F>(scheduler: &WorkScheduler, len: usize, f: F) -> Self
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        let (ptr, layout, page_align, huge_page_hint) = Self::alloc_raw(len);

        if len == 0 {
            return Self {
                ptr,
                len,
                layout,
                page_align,
                huge_page_hint,
                _marker: PhantomData,
            };
        }

        let elem_bytes = std::mem::size_of::<T>().max(1);
        let total_bytes = len.saturating_mul(elem_bytes);
        let stride_bytes = first_touch_chunk_bytes(total_bytes, scheduler.fast_lanes());
        let chunk_elems = (stride_bytes / elem_bytes).max(1);
        let num_chunks = len.div_ceil(chunk_elems);

        let mut guard = PartialChunkInitGuard::<T> {
            ptr,
            layout,
            chunk_elems,
            chunk_inits: (0..num_chunks).map(|_| AtomicUsize::new(0)).collect(),
            disarmed: false,
            _marker: PhantomData,
        };

        let base_ptr = SyncMutPtr::new(ptr.as_ptr().cast::<MaybeUninit<T>>());
        let chunk_inits = &guard.chunk_inits;

        let _ = scheduler
            .batch(10)
            .fast_only()
            .locality(LocalityPolicy::AllDomains)
            .for_each_index(num_chunks, |chunk_idx, _| {
                let start = chunk_idx * chunk_elems;
                let end = (start + chunk_elems).min(len);

                for (offset, idx) in (start..end).enumerate() {
                    let val = f(idx);

                    // SAFETY: Each `chunk_idx` claims a strictly disjoint `[start..end)` subrange
                    // of the allocated `[MaybeUninit<T>; len]`.
                    unsafe {
                        base_ptr.as_ptr().add(idx).write(MaybeUninit::new(val));
                    }

                    chunk_inits[chunk_idx].store(offset + 1, Ordering::Release);
                }
            });

        guard.disarmed = true;

        Self {
            ptr,
            len,
            layout,
            page_align,
            huge_page_hint,
            _marker: PhantomData,
        }
    }

    /// Number of initialized elements in this buffer.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when this buffer contains zero elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Byte alignment guaranteed for the buffer base pointer (`>= os_page_size()`).
    #[inline]
    pub const fn page_align(&self) -> usize {
        self.page_align
    }

    /// Return `true` if the OS kernel accepted a transparent huge-page advisory (`MADV_HUGEPAGE`).
    #[inline]
    pub const fn uses_huge_page_hint(&self) -> bool {
        self.huge_page_hint
    }

    /// Borrow the initialized elements as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: All `self.len` elements are initialized and valid for the lifetime of `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast::<T>(), self.len) }
    }

    /// Mutably borrow the initialized elements as a slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: Exclusive `&mut self` owns all `self.len` initialized elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<T>(), self.len) }
    }
}

impl<T> Deref for NumaBuffer<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T> DerefMut for NumaBuffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T> AsRef<[T]> for NumaBuffer<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsMut<[T]> for NumaBuffer<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: fmt::Debug> fmt::Debug for NumaBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NumaBuffer")
            .field("len", &self.len)
            .field("page_align", &self.page_align)
            .field("huge_page_hint", &self.huge_page_hint)
            .finish()
    }
}

impl<T> Drop for NumaBuffer<T> {
    fn drop(&mut self) {
        if self.len > 0 && std::mem::needs_drop::<T>() {
            let slice = std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr().cast::<T>(), self.len);
            // SAFETY: All `self.len` elements were initialized before construction completed.
            unsafe { std::ptr::drop_in_place(slice) };
        }

        if let Some(layout) = self.layout {
            // SAFETY: `self.ptr` was allocated with `std::alloc::alloc(layout)`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

/// Parse available system memory in bytes from Linux `/proc/meminfo` text.
///
/// Prefers the kernel-computed `MemAvailable` line and falls back to `MemFree + Buffers + Cached`
/// on older kernels. Pure Rust and testable on every platform (including Miri).
pub fn parse_linux_meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    let mut mem_available_kib: Option<u64> = None;
    let mut mem_free_kib: u64 = 0;
    let mut buffers_kib: u64 = 0;
    let mut cached_kib: u64 = 0;
    let mut saw_fallback = false;

    for line in meminfo.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };

        let val_kib = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok());
        let Some(kib) = val_kib else {
            continue;
        };

        match key.trim() {
            "MemAvailable" => mem_available_kib = Some(kib),
            "MemFree" => {
                mem_free_kib = kib;
                saw_fallback = true;
            }
            "Buffers" => {
                buffers_kib = kib;
                saw_fallback = true;
            }
            "Cached" => {
                cached_kib = kib;
                saw_fallback = true;
            }
            _ => {}
        }
    }

    if let Some(kib) = mem_available_kib {
        return Some(kib.saturating_mul(1024));
    }

    if saw_fallback {
        let sum_kib = mem_free_kib
            .saturating_add(buffers_kib)
            .saturating_add(cached_kib);
        return Some(sum_kib.saturating_mul(1024));
    }

    None
}

/// Probe currently available physical system memory in bytes (`None` under Miri or unsupported OS).
pub fn available_system_memory_bytes() -> Option<u64> {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        macos_available_memory_bytes()
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_linux_meminfo_available_bytes(&text)
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        windows_available_memory_bytes()
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    )))]
    {
        None
    }
}

/// Construct a [`MemoryBudget`] sized to `fraction` (`clamped to [0.05, 0.95]`) of currently
/// available OS memory, falling back to `fallback_bytes` when OS probing is unavailable.
pub fn system_memory_budget(fraction: f64, fallback_bytes: u64) -> MemoryBudget {
    let clamped = if fraction.is_finite() {
        fraction.clamp(0.05, 0.95)
    } else {
        0.5
    };

    let limit = available_system_memory_bytes()
        .map(|avail| ((avail as f64) * clamped) as u64)
        .filter(|&bytes| bytes > 0)
        .unwrap_or(fallback_bytes);

    MemoryBudget::new(limit)
}

#[cfg(all(target_os = "macos", not(miri)))]
fn macos_available_memory_bytes() -> Option<u64> {
    const HOST_VM_INFO64: i32 = 4;
    const HOST_VM_INFO64_REV1_COUNT: u32 = 38;

    #[repr(C)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    const _: () = assert!(
        std::mem::size_of::<VmStatistics64Rev1>() == (HOST_VM_INFO64_REV1_COUNT as usize) * 4
    );

    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info_out: *mut u32,
            host_info_out_cnt: *mut u32,
        ) -> i32;
    }

    let mut page_size: usize = 0;
    let mut stats = std::mem::MaybeUninit::<VmStatistics64Rev1>::zeroed();
    let mut count = HOST_VM_INFO64_REV1_COUNT;

    // SAFETY: `mach_host_self` returns the Mach host name port; `page_size` and `stats` are
    // properly aligned stack buffers with exact `HOST_VM_INFO64_REV1_COUNT` size (`38 * 4 B`).
    let (kr_page, kr_vm) = unsafe {
        let host = mach_host_self();
        let kp = host_page_size(host, &raw mut page_size);
        let kv = host_statistics64(
            host,
            HOST_VM_INFO64,
            stats.as_mut_ptr().cast::<u32>(),
            &raw mut count,
        );
        (kp, kv)
    };

    if kr_page != 0 || kr_vm != 0 || page_size == 0 {
        return None;
    }

    // SAFETY: `host_statistics64` returned `KERN_SUCCESS` (0) and filled the struct prefix.
    let stats = unsafe { stats.assume_init() };
    let avail_pages = u64::from(stats.free_count)
        .saturating_add(u64::from(stats.inactive_count))
        .saturating_add(u64::from(stats.purgeable_count));

    Some(avail_pages.saturating_mul(page_size as u64))
}

#[cfg(all(target_os = "windows", not(miri)))]
fn windows_available_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    // SAFETY: `status.dw_length` equals `size_of::<MemoryStatusEx>()`.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok != 0 && status.ull_avail_phys > 0 {
        Some(status.ull_avail_phys)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_linux_meminfo_handles_memavailable_and_legacy_fallback() {
        let modern = "\
MemTotal:       65536000 kB
MemFree:         8192000 kB
MemAvailable:   32768000 kB
Buffers:         1048576 kB
Cached:         16384000 kB
";
        assert_eq!(
            parse_linux_meminfo_available_bytes(modern),
            Some(32_768_000 * 1024)
        );

        let legacy = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
Buffers:          512000 kB
Cached:          4096000 kB
";
        assert_eq!(
            parse_linux_meminfo_available_bytes(legacy),
            Some((2_048_000 + 512_000 + 4_096_000) * 1024)
        );

        assert_eq!(parse_linux_meminfo_available_bytes(""), None);
    }

    #[cfg(all(
        any(target_os = "macos", target_os = "linux", target_os = "windows"),
        not(miri)
    ))]
    #[test]
    fn available_system_memory_probe_returns_nonzero_bytes_on_host() {
        let avail = available_system_memory_bytes().expect("host OS memory probe");
        assert!(avail >= 64 * 1024 * 1024, "unexpectedly tiny avail={avail}");
    }

    #[test]
    fn os_page_size_and_first_touch_chunk_bytes_respect_pages_and_thp() {
        let page = os_page_size();
        assert!(page >= 4096 && page.is_power_of_two());

        #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
        assert_eq!(page, 16_384);

        assert_eq!(first_touch_chunk_bytes(64 * 1024, 4), page);
        assert_eq!(
            first_touch_chunk_bytes(HUGE_PAGE_THRESHOLD_BYTES * 8, 4),
            HUGE_PAGE_THRESHOLD_BYTES
        );
    }

    #[test]
    fn numa_buffer_aligns_initializes_and_unwinds_safely() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::Arc;

        let sched = WorkScheduler::isolated(4);

        let empty = NumaBuffer::<f64>::filled(&sched, 0, 1.0);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);

        let mut buf = NumaBuffer::filled(&sched, 8192, 3.25_f64);
        assert_eq!(buf.len(), 8192);
        assert_eq!((buf.as_ptr() as usize) % os_page_size(), 0);
        assert!(buf.iter().all(|&v| v.to_bits() == 3.25_f64.to_bits()));
        buf[123] = -7.5;
        assert_eq!(buf[123].to_bits(), (-7.5_f64).to_bits());

        let computed = NumaBuffer::from_fn(&sched, 1024, |i| i * 3 + 1);
        assert_eq!((computed.as_ptr() as usize) % os_page_size(), 0);
        for (i, &v) in computed.iter().enumerate() {
            assert_eq!(v, i * 3 + 1);
        }

        // Verify drop accounting on panic inside `from_fn`.
        let live = Arc::new(AtomicUsize::new(0));
        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let live_ref = &live;
        let panic_res = catch_unwind(AssertUnwindSafe(|| {
            let _ = NumaBuffer::from_fn(&sched, 4096, |i| {
                if i == 1000 {
                    panic!("deliberate NumaBuffer init panic");
                }
                live_ref.fetch_add(1, Ordering::AcqRel);
                Tracked(Arc::clone(live_ref))
            });
        }));

        assert!(panic_res.is_err());
        assert_eq!(
            live.load(Ordering::Acquire),
            0,
            "every initialized element must be dropped cleanly on unwind"
        );
    }
}
