//! Cross-platform audited W^X executable slab allocator ([`CodeArena`]) with guard pages,
//! instruction-cache flushing, [`MemoryBudget`] accounting, and leak tracking.
//!
//! Executable pages are NEVER simultaneously writable and executable:
//! - Callers emit machine code exclusively inside the closure passed to
//!   [`CodeArena::allocate_and_seal`] or [`CodeArena::try_allocate_and_seal`].
//! - On Apple Silicon macOS (`aarch64`), `MAP_JIT` regions are protected per-thread via hardware
//!   APRR (`pthread_jit_write_protect_np`) with an RAII drop guard ensuring write protection is
//!   restored even if the emit closure panics.
//! - On Linux, Windows, and macOS `x86_64`, allocations reserve disjoint page-aligned writable
//!   spans (`RW`) and transition them to read-execute (`RX`) once sealed.
//! - On iOS/iPadOS, `wasm32`, and Miri, allocations return [`JitError::Unavailable`] cleanly.
#![deny(unsafe_op_in_unsafe_fn)]

mod platform;

use crate::memory::os_page_size;
use cauldrun_core::{MemoryBudget, MemoryBudgetExceeded};
use platform::{PlatformSlab, PlatformWriteGuard};
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Default executable slab size (`256 KiB`, an exact multiple of both `4 KiB` and `16 KiB` pages).
pub const DEFAULT_CODE_SLAB_BYTES: usize = 256 * 1024;

/// Errors returned by [`CodeArena`] allocation and sealing operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JitError {
    /// Executable JIT memory is not available on this target (e.g., iPadOS/iOS, `wasm32`, or Miri).
    Unavailable {
        /// Static explanation of why JIT allocation is unavailable.
        reason: &'static str,
    },

    /// Invalid size, alignment, or arena configuration argument.
    InvalidArgument {
        /// Human-readable description of the invalid argument.
        message: String,
    },

    /// Reserving memory for a new executable slab exceeded the configured [`MemoryBudget`].
    MemoryBudgetExceeded(MemoryBudgetExceeded),

    /// Caller-supplied fallible emit closure failed before sealing.
    EmitFailed {
        /// Diagnostic string returned by the emit closure.
        message: String,
    },

    /// Underlying OS virtual-memory mapping, protection, or I-cache flush call failed.
    OsError {
        /// OS diagnostic message.
        message: String,
    },
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { reason } => write!(f, "JIT unavailable: {reason}"),
            Self::InvalidArgument { message } => write!(f, "invalid JIT argument: {message}"),
            Self::MemoryBudgetExceeded(err) => write!(f, "JIT slab {err}"),
            Self::EmitFailed { message } => write!(f, "JIT code emission failed: {message}"),
            Self::OsError { message } => write!(f, "JIT OS error: {message}"),
        }
    }
}

impl std::error::Error for JitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MemoryBudgetExceeded(err) => Some(err),
            _ => None,
        }
    }
}

impl From<MemoryBudgetExceeded> for JitError {
    #[inline]
    fn from(err: MemoryBudgetExceeded) -> Self {
        Self::MemoryBudgetExceeded(err)
    }
}

/// Configuration for constructing a [`CodeArena`].
#[derive(Clone, Debug)]
pub struct CodeArenaConfig {
    /// Target usable byte capacity per executable OS slab (rounded up to OS page size).
    pub slab_size: usize,
    /// Optional cooperative [`MemoryBudget`] tracking executable slab allocations.
    pub memory_budget: Option<Arc<MemoryBudget>>,
    /// Maximum number of empty slabs kept mapped for instant reuse (`0` releases empty slabs
    /// immediately when their last [`CodeAllocation`] drops).
    pub max_empty_slabs: usize,
}

impl Default for CodeArenaConfig {
    #[inline]
    fn default() -> Self {
        Self {
            slab_size: DEFAULT_CODE_SLAB_BYTES,
            memory_budget: None,
            max_empty_slabs: 0,
        }
    }
}

impl CodeArenaConfig {
    /// Construct a [`CodeArenaConfig`] with the specified default `slab_size` in bytes.
    #[inline]
    pub const fn new(slab_size: usize) -> Self {
        Self {
            slab_size,
            memory_budget: None,
            max_empty_slabs: 0,
        }
    }

    /// Attach a [`MemoryBudget`] so every mapped executable slab reserves and releases its usable
    /// bytes atomically.
    #[must_use]
    #[inline]
    pub fn with_memory_budget(mut self, budget: Arc<MemoryBudget>) -> Self {
        self.memory_budget = Some(budget);
        self
    }

    /// Configure how many empty slabs remain cached for reuse before unmapping (`0` by default).
    #[must_use]
    #[inline]
    pub const fn with_max_empty_slabs(mut self, max_empty_slabs: usize) -> Self {
        self.max_empty_slabs = max_empty_slabs;
        self
    }
}

/// Point-in-time accounting and leak-tracking snapshot for a [`CodeArena`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeArenaStats {
    /// Currently live [`CodeAllocation`] handles.
    pub live_allocations: usize,
    /// Cumulative successful allocations sealed over the arena's lifetime.
    pub total_allocations: u64,
    /// Cumulative [`CodeAllocation`] handles dropped over the arena's lifetime.
    pub total_deallocations: u64,
    /// Sum of requested byte lengths across all currently live [`CodeAllocation`] handles.
    pub active_bytes: usize,
    /// High-water mark of `active_bytes`.
    pub peak_active_bytes: usize,
    /// Currently mapped usable executable slab bytes (excluding `PROT_NONE` guard pages).
    pub mapped_bytes: usize,
    /// High-water mark of `mapped_bytes`.
    pub peak_mapped_bytes: usize,
    /// Number of currently mapped OS slabs.
    pub slab_count: usize,
    /// Cumulative OS slabs allocated over the arena's lifetime.
    pub total_slabs_allocated: u64,
    /// Cumulative OS slabs unmapped over the arena's lifetime.
    pub total_slabs_freed: u64,
}

impl CodeArenaStats {
    /// Return `true` when zero allocations and zero OS slabs remain live (no leaks).
    #[inline]
    pub const fn is_clean(&self) -> bool {
        self.live_allocations == 0
            && self.active_bytes == 0
            && self.slab_count == 0
            && self.mapped_bytes == 0
    }
}

/// Lightweight cloneable handle to inspect a [`CodeArena`]'s live statistics and verify zero
/// leaked slabs or allocations even after the [`CodeArena`] handle itself has been dropped.
#[derive(Clone, Debug)]
pub struct CodeArenaTracker {
    metrics: Arc<ArenaMetrics>,
}

impl CodeArenaTracker {
    /// Capture a point-in-time [`CodeArenaStats`] snapshot.
    #[inline]
    pub fn stats(&self) -> CodeArenaStats {
        self.metrics.snapshot()
    }

    /// Return `true` when zero allocations and zero executable slabs remain live.
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.stats().is_clean()
    }
}

#[derive(Debug, Default)]
struct ArenaMetrics {
    live_allocations: AtomicUsize,
    total_allocations: AtomicU64,
    total_deallocations: AtomicU64,
    active_bytes: AtomicUsize,
    peak_active_bytes: AtomicUsize,
    mapped_bytes: AtomicUsize,
    peak_mapped_bytes: AtomicUsize,
    slab_count: AtomicUsize,
    total_slabs_allocated: AtomicU64,
    total_slabs_freed: AtomicU64,
}

impl ArenaMetrics {
    fn snapshot(&self) -> CodeArenaStats {
        CodeArenaStats {
            live_allocations: self.live_allocations.load(Ordering::Acquire),
            total_allocations: self.total_allocations.load(Ordering::Acquire),
            total_deallocations: self.total_deallocations.load(Ordering::Acquire),
            active_bytes: self.active_bytes.load(Ordering::Acquire),
            peak_active_bytes: self.peak_active_bytes.load(Ordering::Acquire),
            mapped_bytes: self.mapped_bytes.load(Ordering::Acquire),
            peak_mapped_bytes: self.peak_mapped_bytes.load(Ordering::Acquire),
            slab_count: self.slab_count.load(Ordering::Acquire),
            total_slabs_allocated: self.total_slabs_allocated.load(Ordering::Acquire),
            total_slabs_freed: self.total_slabs_freed.load(Ordering::Acquire),
        }
    }

    fn record_slab_allocated(&self, usable_bytes: usize) {
        self.slab_count.fetch_add(1, Ordering::AcqRel);
        self.total_slabs_allocated.fetch_add(1, Ordering::Relaxed);
        let mapped = self
            .mapped_bytes
            .fetch_add(usable_bytes, Ordering::AcqRel)
            .saturating_add(usable_bytes);
        self.peak_mapped_bytes.fetch_max(mapped, Ordering::Relaxed);
    }

    fn record_slab_freed(&self, usable_bytes: usize) {
        self.slab_count.fetch_sub(1, Ordering::AcqRel);
        self.mapped_bytes.fetch_sub(usable_bytes, Ordering::AcqRel);
        self.total_slabs_freed.fetch_add(1, Ordering::Relaxed);
    }

    fn record_alloc_committed(&self, len: usize) {
        self.live_allocations.fetch_add(1, Ordering::AcqRel);
        self.total_allocations.fetch_add(1, Ordering::Relaxed);
        let active = self
            .active_bytes
            .fetch_add(len, Ordering::AcqRel)
            .saturating_add(len);
        self.peak_active_bytes.fetch_max(active, Ordering::Relaxed);
    }

    fn record_alloc_dropped(&self, len: usize) {
        self.live_allocations.fetch_sub(1, Ordering::AcqRel);
        self.active_bytes.fetch_sub(len, Ordering::AcqRel);
        self.total_deallocations.fetch_add(1, Ordering::Relaxed);
    }
}

struct Slab {
    id: u64,
    platform: PlatformSlab,
    budget: Option<Arc<MemoryBudget>>,
    metrics: Arc<ArenaMetrics>,
}

impl Drop for Slab {
    fn drop(&mut self) {
        let usable_bytes = self.platform.usable_bytes();

        if let Some(ref budget) = self.budget {
            budget.release_raw(usable_bytes as u64);
        }

        self.metrics.record_slab_freed(usable_bytes);
    }
}

struct SlabEntry {
    slab: Arc<Slab>,
    cursor: usize,
    live_allocs: usize,
    needs_rw_reset: bool,
}

struct PoolState {
    slabs: Vec<SlabEntry>,
    next_slab_id: u64,
    arena_dropped: bool,
}

struct ArenaInner {
    slab_size: usize,
    max_empty_slabs: usize,
    budget: Option<Arc<MemoryBudget>>,
    metrics: Arc<ArenaMetrics>,
    pool: Mutex<PoolState>,
}

struct ReservedSlot {
    slab: Arc<Slab>,
    code_offset: usize,
    code_len: usize,
    page_offset: usize,
    page_len: usize,
}

impl ArenaInner {
    fn reserve_slot(&self, len: usize, align: usize) -> Result<ReservedSlot, JitError> {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());

        for entry in &mut pool.slabs {
            if let Some(slot) = try_bump_in_entry(entry, len, align)? {
                return Ok(slot);
            }
        }

        // Compute required slab size (at least `self.slab_size`, rounded to OS page size).
        let page_size = os_page_size();
        let min_needed = compute_min_slab_bytes(len, align, page_size)?;
        let target_bytes = self
            .slab_size
            .max(min_needed)
            .checked_next_multiple_of(page_size)
            .ok_or_else(|| JitError::InvalidArgument {
                message: format!("requested JIT allocation ({len} bytes) overflows usize"),
            })?;

        // Reserve from MemoryBudget (reclaiming any cached empty slabs first on pressure).
        if let Some(ref budget) = self.budget
            && budget.try_reserve_raw(target_bytes as u64).is_err()
        {
            let reclaimed = drain_empty_slabs(&mut pool.slabs);
            drop(pool);
            drop(reclaimed);

            budget
                .try_reserve_raw(target_bytes as u64)
                .map_err(JitError::MemoryBudgetExceeded)?;

            pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        }

        let platform = match PlatformSlab::allocate(target_bytes) {
            Ok(p) => p,
            Err(err) => {
                if let Some(ref budget) = self.budget {
                    budget.release_raw(target_bytes as u64);
                }
                return Err(err);
            }
        };

        let actual_bytes = platform.usable_bytes();
        if actual_bytes > target_bytes
            && let Some(ref budget) = self.budget
        {
            let extra = (actual_bytes - target_bytes) as u64;
            if let Err(err) = budget.try_reserve_raw(extra) {
                budget.release_raw(target_bytes as u64);
                drop(platform);
                return Err(JitError::MemoryBudgetExceeded(err));
            }
        }

        let slab_id = pool.next_slab_id;
        pool.next_slab_id = pool.next_slab_id.wrapping_add(1);
        self.metrics.record_slab_allocated(actual_bytes);

        let slab = Arc::new(Slab {
            id: slab_id,
            platform,
            budget: self.budget.clone(),
            metrics: Arc::clone(&self.metrics),
        });

        let mut entry = SlabEntry {
            slab,
            cursor: 0,
            live_allocs: 0,
            needs_rw_reset: false,
        };

        let slot = try_bump_in_entry(&mut entry, len, align)?.ok_or_else(|| JitError::OsError {
            message: "freshly allocated JIT slab could not satisfy alignment/length".into(),
        })?;

        pool.slabs.push(entry);

        Ok(slot)
    }

    fn release_slab_ref(&self, slab_id: u64, alloc_len: Option<usize>) {
        let mut to_drop: Vec<Arc<Slab>> = Vec::new();

        {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());

            if let Some(len) = alloc_len {
                self.metrics.record_alloc_dropped(len);
            }

            if let Some(pos) = pool.slabs.iter().position(|e| e.slab.id == slab_id) {
                let entry = &mut pool.slabs[pos];
                entry.live_allocs = entry.live_allocs.saturating_sub(1);

                if entry.live_allocs == 0 {
                    entry.cursor = 0;
                    if !entry.slab.platform.uses_per_thread_wx() {
                        entry.needs_rw_reset = true;
                    }

                    let empty_limit = if pool.arena_dropped {
                        0
                    } else {
                        self.max_empty_slabs
                    };

                    let empty_count = pool.slabs.iter().filter(|e| e.live_allocs == 0).count();
                    if empty_count > empty_limit {
                        let removed = pool.slabs.swap_remove(pos);
                        to_drop.push(removed.slab);
                    }
                }
            }
        }

        // Unmap outside the pool mutex.
        drop(to_drop);
    }

    fn reclaim_empty(&self) -> usize {
        let reclaimed = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            drain_empty_slabs(&mut pool.slabs)
        };
        let count = reclaimed.len();
        drop(reclaimed);
        count
    }
}

fn drain_empty_slabs(slabs: &mut Vec<SlabEntry>) -> Vec<Arc<Slab>> {
    let mut removed = Vec::new();
    let mut idx = 0;

    while idx < slabs.len() {
        if slabs[idx].live_allocs == 0 {
            removed.push(slabs.swap_remove(idx).slab);
        } else {
            idx += 1;
        }
    }

    removed
}

fn compute_min_slab_bytes(len: usize, align: usize, page_size: usize) -> Result<usize, JitError> {
    let slack = align.saturating_sub(1);
    let raw = len
        .checked_add(slack)
        .ok_or_else(|| JitError::InvalidArgument {
            message: format!("allocation len {len} + align {align} overflows usize"),
        })?;

    raw.checked_next_multiple_of(page_size)
        .ok_or_else(|| JitError::InvalidArgument {
            message: format!("allocation size {raw} overflows page alignment"),
        })
}

fn try_bump_in_entry(
    entry: &mut SlabEntry,
    len: usize,
    align: usize,
) -> Result<Option<ReservedSlot>, JitError> {
    let usable_bytes = entry.slab.platform.usable_bytes();
    let base_addr = entry.slab.platform.usable_ptr().addr();

    if entry.slab.platform.uses_per_thread_wx() {
        let eff_align = align.max(4);
        let cur_addr =
            base_addr
                .checked_add(entry.cursor)
                .ok_or_else(|| JitError::InvalidArgument {
                    message: "JIT slab cursor overflow".into(),
                })?;

        let Some(aligned_addr) = cur_addr.checked_next_multiple_of(eff_align) else {
            return Ok(None);
        };

        let code_offset = aligned_addr - base_addr;
        let Some(end_offset) = code_offset.checked_add(len) else {
            return Ok(None);
        };

        if end_offset > usable_bytes {
            return Ok(None);
        }

        entry.cursor = end_offset;
        entry.live_allocs += 1;

        return Ok(Some(ReservedSlot {
            slab: Arc::clone(&entry.slab),
            code_offset,
            code_len: len,
            page_offset: 0,
            page_len: 0,
        }));
    }

    // Page-granular W^X platforms (Linux, Windows, macOS x86_64): each allocation receives its
    // own disjoint page-aligned range so sealing (`RW -> RX`) never impacts concurrently executing
    // allocations in earlier pages of the same slab.
    let page_size = entry.slab.platform.page_size();
    let Some(page_offset) = entry.cursor.checked_next_multiple_of(page_size) else {
        return Ok(None);
    };

    let page_addr =
        base_addr
            .checked_add(page_offset)
            .ok_or_else(|| JitError::InvalidArgument {
                message: "JIT slab page cursor overflow".into(),
            })?;

    let eff_align = align.max(1);
    let Some(aligned_addr) = page_addr.checked_next_multiple_of(eff_align) else {
        return Ok(None);
    };

    let code_offset = aligned_addr - base_addr;
    let Some(code_end) = code_offset.checked_add(len) else {
        return Ok(None);
    };

    let Some(page_end) = code_end.checked_next_multiple_of(page_size) else {
        return Ok(None);
    };

    if page_end > usable_bytes {
        return Ok(None);
    }

    if entry.needs_rw_reset {
        entry.slab.platform.reset_for_reuse()?;
        entry.needs_rw_reset = false;
    }

    entry.cursor = page_end;
    entry.live_allocs += 1;

    Ok(Some(ReservedSlot {
        slab: Arc::clone(&entry.slab),
        code_offset,
        code_len: len,
        page_offset,
        page_len: page_end - page_offset,
    }))
}

/// Panic-safe rollback guard zeroing partially written code and releasing the reserved slab
/// reference if the emit closure panics or returns an error before sealing.
struct EmitRollbackGuard<'a> {
    inner: &'a ArenaInner,
    slab: Option<Arc<Slab>>,
    code_ptr: *mut u8,
    code_len: usize,
    armed: bool,
}

impl Drop for EmitRollbackGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }

        // SAFETY: While `EmitRollbackGuard` is armed, `PlatformWriteGuard` is still alive in an
        // outer scope (dropped after `self`), so `[code_ptr, code_ptr + code_len)` is writable and
        // exclusively owned by this failed allocation.
        unsafe {
            std::ptr::write_bytes(self.code_ptr, 0, self.code_len);
        }

        if let Some(slab) = self.slab.take() {
            let slab_id = slab.id;
            drop(slab);
            self.inner.release_slab_ref(slab_id, None);
        }
    }
}

/// Borrowed descriptor of a sealed read-execute ([`CodeAllocation`]) machine-code region.
#[derive(Clone, Copy, Debug)]
pub struct CodeRegion<'a> {
    bytes: &'a [u8],
    align: usize,
    slab_id: u64,
    offset_in_slab: usize,
}

impl<'a> CodeRegion<'a> {
    /// Entry pointer to the start of the sealed executable code bytes.
    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    /// Read-only view of the sealed executable machine-code bytes.
    #[inline]
    pub const fn as_slice(&self) -> &'a [u8] {
        self.bytes
    }

    /// Length of the sealed code region in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Return `true` when the region length is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Guaranteed alignment of [`Self::as_ptr`] in bytes.
    #[inline]
    pub const fn align(&self) -> usize {
        self.align
    }

    /// Identifier of the backing executable slab.
    #[inline]
    pub const fn slab_id(&self) -> u64 {
        self.slab_id
    }

    /// Byte offset of this region from the start of its backing slab's usable area.
    #[inline]
    pub const fn offset_in_slab(&self) -> usize {
        self.offset_in_slab
    }

    /// Reinterpret the entry address of this sealed code region as a thin function pointer `F`.
    ///
    /// # Safety
    /// - `F` must be a thin function pointer (`size_of::<F>() == size_of::<*const u8>()`).
    /// - The emitted machine code must conform to the host architecture and ABI of `F`.
    /// - The returned function pointer must not be invoked after the owning [`CodeAllocation`] is
    ///   dropped.
    #[inline]
    pub unsafe fn as_fn<F: Copy>(&self) -> F {
        assert_eq!(
            std::mem::size_of::<F>(),
            std::mem::size_of::<*const u8>(),
            "CodeRegion::as_fn requires a thin function pointer type"
        );
        let ptr = self.as_ptr();
        // SAFETY: Caller guarantees `F` is a function pointer matching the emitted code ABI.
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

/// Owned RAII handle to a sealed W^X executable code allocation produced by [`CodeArena`].
///
/// Keeps its backing executable slab mapped for the full lifetime of this handle (even if the
/// parent [`CodeArena`] is dropped earlier). Dropping the final [`CodeAllocation`] in a slab
/// releases its OS mapping and [`MemoryBudget`] reservation according to `max_empty_slabs`.
pub struct CodeAllocation {
    inner: Arc<ArenaInner>,
    slab: Option<Arc<Slab>>,
    ptr: *const u8,
    len: usize,
    align: usize,
    offset_in_slab: usize,
}

// SAFETY: Sealed code bytes are strictly immutable (`RX`) and the backing slab is `Arc`-owned.
unsafe impl Send for CodeAllocation {}
// SAFETY: Concurrent threads may safely read and execute the sealed immutable machine code.
unsafe impl Sync for CodeAllocation {}

impl CodeAllocation {
    /// Entry pointer to the start of the sealed executable machine code.
    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Length of the sealed allocation in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when the allocation length is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Guaranteed alignment of [`Self::as_ptr`] in bytes.
    #[inline]
    pub const fn align(&self) -> usize {
        self.align
    }

    /// Identifier of the backing executable OS slab.
    #[inline]
    pub fn slab_id(&self) -> u64 {
        self.slab.as_ref().map_or(0, |s| s.id)
    }

    /// Byte offset of this allocation within its backing slab's usable memory.
    #[inline]
    pub const fn offset_in_slab(&self) -> usize {
        self.offset_in_slab
    }

    /// Borrow the sealed executable machine code as an immutable byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr..self.ptr + self.len` resides in `self.slab`'s readable `RX` mapping
        // and remains valid until `self` drops.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Borrow a lifetime-bound [`CodeRegion`] descriptor for this allocation.
    #[inline]
    pub fn region(&self) -> CodeRegion<'_> {
        CodeRegion {
            bytes: self.as_slice(),
            align: self.align,
            slab_id: self.slab_id(),
            offset_in_slab: self.offset_in_slab,
        }
    }

    /// Reinterpret the entry address of this sealed code allocation as a thin function pointer `F`
    /// (for example `extern "C" fn(i64, i64) -> i64`).
    ///
    /// # Safety
    /// - `F` must be a thin function pointer (`size_of::<F>() == size_of::<*const u8>()`).
    /// - The emitted bytes must be valid machine code for the host CPU architecture and ABI of `F`.
    /// - The returned function pointer must not be invoked after `self` is dropped.
    #[inline]
    pub unsafe fn as_fn<F: Copy>(&self) -> F {
        // SAFETY: Forwarded with identical preconditions to `CodeRegion::as_fn`.
        unsafe { self.region().as_fn() }
    }
}

impl fmt::Debug for CodeAllocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodeAllocation")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("align", &self.align)
            .field("slab_id", &self.slab_id())
            .field("offset_in_slab", &self.offset_in_slab)
            .finish()
    }
}

impl Drop for CodeAllocation {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            let slab_id = slab.id;
            drop(slab);
            self.inner.release_slab_ref(slab_id, Some(self.len));
        }
    }
}

/// Cross-platform audited W^X executable slab allocator.
///
/// Allocates page-guarded OS executable slabs, integrates with [`MemoryBudget`], enforces strict
/// write-xor-execute via [`Self::allocate_and_seal`], flushes instruction caches, and tracks all
/// live allocations and slabs for leak verification.
pub struct CodeArena {
    inner: Arc<ArenaInner>,
}

impl CodeArena {
    /// Return `true` if the current host OS/architecture supports JIT executable memory.
    #[inline]
    pub const fn is_supported() -> bool {
        platform::is_jit_supported()
    }

    /// Construct a new [`CodeArena`] using `config`.
    ///
    /// # Errors
    ///
    /// Returns [`JitError::InvalidArgument`] if `config.slab_size == 0`, or
    /// [`JitError::Unavailable`] on platforms where JIT allocation is unsupported (iOS/iPadOS,
    /// `wasm32`, or Miri).
    pub fn new(config: CodeArenaConfig) -> Result<Self, JitError> {
        if !Self::is_supported() {
            return Err(JitError::Unavailable {
                reason: "JIT executable memory allocation is unavailable on this platform or under Miri",
            });
        }

        if config.slab_size == 0 {
            return Err(JitError::InvalidArgument {
                message: "CodeArenaConfig::slab_size must be > 0".into(),
            });
        }

        let page_size = os_page_size();
        let slab_size = config
            .slab_size
            .checked_next_multiple_of(page_size)
            .ok_or_else(|| JitError::InvalidArgument {
                message: format!("slab_size {} overflows page alignment", config.slab_size),
            })?;

        Ok(Self {
            inner: Arc::new(ArenaInner {
                slab_size,
                max_empty_slabs: config.max_empty_slabs,
                budget: config.memory_budget,
                metrics: Arc::new(ArenaMetrics::default()),
                pool: Mutex::new(PoolState {
                    slabs: Vec::new(),
                    next_slab_id: 1,
                    arena_dropped: false,
                }),
            }),
        })
    }

    /// Construct a [`CodeArena`] with [`CodeArenaConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`JitError::Unavailable`] on unsupported platforms (iOS/iPadOS, `wasm32`, Miri).
    pub fn with_defaults() -> Result<Self, JitError> {
        Self::new(CodeArenaConfig::default())
    }

    /// Effective page-rounded default slab size in bytes.
    #[inline]
    pub fn slab_size(&self) -> usize {
        self.inner.slab_size
    }

    /// Capture a point-in-time [`CodeArenaStats`] snapshot.
    #[inline]
    pub fn stats(&self) -> CodeArenaStats {
        self.inner.metrics.snapshot()
    }

    /// Return a cloneable [`CodeArenaTracker`] that remains valid after this [`CodeArena`] drops
    /// for post-drop zero-leak verification.
    #[inline]
    pub fn tracker(&self) -> CodeArenaTracker {
        CodeArenaTracker {
            metrics: Arc::clone(&self.inner.metrics),
        }
    }

    /// Unmap all currently empty cached slabs (`live_allocs == 0`) immediately, returning the
    /// number of slabs released.
    pub fn reclaim_empty_slabs(&self) -> usize {
        self.inner.reclaim_empty()
    }

    /// Allocate `len` bytes aligned to `align`, invoke `emit` with a strictly writable-only
    /// `&mut [u8]` slice, flush the instruction cache, and seal the memory to read-execute (`RX`).
    ///
    /// # Errors
    ///
    /// Returns [`JitError::InvalidArgument`] if `len == 0` or `align` is not a power of two,
    /// [`JitError::MemoryBudgetExceeded`] if a new slab exceeds the configured [`MemoryBudget`],
    /// [`JitError::Unavailable`] on unsupported platforms, or [`JitError::OsError`] if OS mapping
    /// or page protection fails.
    pub fn allocate_and_seal<F>(
        &self,
        len: usize,
        align: usize,
        emit: F,
    ) -> Result<CodeAllocation, JitError>
    where
        F: FnOnce(&mut [u8]),
    {
        self.try_allocate_and_seal(len, align, |buf| {
            emit(buf);
            Ok::<(), std::convert::Infallible>(())
        })
    }

    /// Fallible variant of [`Self::allocate_and_seal`] allowing the emit closure to abort before
    /// sealing. On error or panic, the buffer is zeroed, write protection is restored, and the
    /// reservation is rolled back cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`JitError::EmitFailed`] if `emit` returns `Err`, or any allocation/sealing error
    /// documented on [`Self::allocate_and_seal`].
    pub fn try_allocate_and_seal<E, F>(
        &self,
        len: usize,
        align: usize,
        emit: F,
    ) -> Result<CodeAllocation, JitError>
    where
        E: fmt::Display,
        F: FnOnce(&mut [u8]) -> Result<(), E>,
    {
        if len == 0 {
            return Err(JitError::InvalidArgument {
                message: "JIT code allocation length must be > 0".into(),
            });
        }

        if align == 0 || !align.is_power_of_two() {
            return Err(JitError::InvalidArgument {
                message: format!("JIT code alignment {align} must be a non-zero power of two"),
            });
        }

        let slot = self.inner.reserve_slot(len, align)?;

        // SAFETY: Both `slot.code_offset + slot.code_len` and `slot.page_offset + slot.page_len`
        // are bounds-checked to lie within `slot.slab.platform.usable_bytes()`.
        let (code_ptr, page_ptr) = unsafe {
            let base = slot.slab.platform.usable_ptr();
            (base.add(slot.code_offset), base.add(slot.page_offset))
        };

        // Declare `write_guard` BEFORE `rollback_guard` so on error/unwind Rust drops
        // `rollback_guard` first (zeroing while still writable) and THEN `write_guard` restores
        // hardware write-protection.
        let write_guard: PlatformWriteGuard = slot.slab.platform.begin_write();
        let mut rollback_guard = EmitRollbackGuard {
            inner: &self.inner,
            slab: Some(Arc::clone(&slot.slab)),
            code_ptr,
            code_len: slot.code_len,
            armed: true,
        };

        // SAFETY: Exclusive reserved slice `[code_ptr, code_ptr + len)` is writable while
        // `write_guard` is active and disjoint from all other allocations.
        let writable = unsafe { std::slice::from_raw_parts_mut(code_ptr, slot.code_len) };

        if let Err(err) = emit(writable) {
            return Err(JitError::EmitFailed {
                message: err.to_string(),
            });
        }

        // Disarm byte-zeroing rollback before transitioning permissions to `RX`; if sealing itself
        // fails, explicitly release the slab reference below.
        rollback_guard.armed = false;
        let _ = rollback_guard.slab.take();

        if let Err(err) = slot.slab.platform.seal_range(
            code_ptr,
            slot.code_len,
            page_ptr,
            slot.page_len,
            write_guard,
        ) {
            let slab_id = slot.slab.id;
            drop(slot.slab);
            self.inner.release_slab_ref(slab_id, None);
            return Err(err);
        }

        self.inner.metrics.record_alloc_committed(slot.code_len);

        Ok(CodeAllocation {
            inner: Arc::clone(&self.inner),
            slab: Some(slot.slab),
            ptr: code_ptr.cast_const(),
            len: slot.code_len,
            align,
            offset_in_slab: slot.code_offset,
        })
    }
}

impl fmt::Debug for CodeArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodeArena")
            .field("slab_size", &self.inner.slab_size)
            .field("stats", &self.stats())
            .finish()
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        let to_drop = {
            let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.arena_dropped = true;
            drain_empty_slabs(&mut pool.slabs)
        };

        drop(to_drop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_len_and_alignment_cleanly() {
        if !CodeArena::is_supported() {
            assert!(matches!(
                CodeArena::with_defaults(),
                Err(JitError::Unavailable { .. })
            ));
            return;
        }

        let arena = CodeArena::with_defaults().expect("create CodeArena");

        assert!(matches!(
            arena.allocate_and_seal(0, 16, |_| {}),
            Err(JitError::InvalidArgument { .. })
        ));
        assert!(matches!(
            arena.allocate_and_seal(16, 0, |_| {}),
            Err(JitError::InvalidArgument { .. })
        ));
        assert!(matches!(
            arena.allocate_and_seal(16, 3, |_| {}),
            Err(JitError::InvalidArgument { .. })
        ));
        assert!(arena.stats().is_clean());
    }

    #[test]
    fn try_allocate_rollback_leaves_no_leaks_on_error_or_panic() {
        if !CodeArena::is_supported() {
            return;
        }

        let budget = Arc::new(MemoryBudget::new(4 * 1024 * 1024));
        let arena =
            CodeArena::new(CodeArenaConfig::new(64 * 1024).with_memory_budget(Arc::clone(&budget)))
                .expect("create CodeArena");
        let tracker = arena.tracker();

        let err = arena
            .try_allocate_and_seal(16, 16, |buf| {
                buf.fill(0xAA);
                Err::<(), _>("synthetic emit failure")
            })
            .expect_err("emit error should propagate");
        assert!(matches!(err, JitError::EmitFailed { .. }));
        assert!(tracker.is_clean());
        assert_eq!(budget.used_bytes(), 0);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = arena.allocate_and_seal(16, 16, |buf| {
                buf.fill(0xBB);
                panic!("synthetic emit panic");
            });
        }));
        assert!(panicked.is_err());
        assert!(tracker.is_clean());
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn empty_slab_cache_reuses_slabs_and_allocation_safely_outlives_arena() {
        if !CodeArena::is_supported() {
            return;
        }

        let budget = Arc::new(MemoryBudget::new(2 * 1024 * 1024));
        let arena = CodeArena::new(
            CodeArenaConfig::new(64 * 1024)
                .with_memory_budget(Arc::clone(&budget))
                .with_max_empty_slabs(1),
        )
        .expect("create CodeArena");
        let tracker = arena.tracker();

        let a1 = arena
            .allocate_and_seal(16, 16, |buf| buf.fill(0x11))
            .expect("alloc 1");
        let slab1 = a1.slab_id();
        drop(a1);

        // Cached empty slab remains mapped until reused or reclaimed.
        assert_eq!(arena.stats().slab_count, 1);
        assert_eq!(arena.stats().live_allocations, 0);

        let a2 = arena
            .allocate_and_seal(16, 16, |buf| buf.fill(0x22))
            .expect("alloc 2 reuses cached slab");
        assert_eq!(a2.slab_id(), slab1);
        assert_eq!(arena.stats().total_slabs_allocated, 1);

        // Drop `CodeArena` while `a2` is still live; slab must stay valid until `a2` drops.
        drop(arena);
        assert_eq!(a2.as_slice(), &[0x22u8; 16]);
        assert_eq!(tracker.stats().live_allocations, 1);
        assert_eq!(tracker.stats().slab_count, 1);

        drop(a2);
        assert!(tracker.is_clean());
        assert_eq!(budget.used_bytes(), 0);
    }
}
