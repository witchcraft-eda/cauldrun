//! Out-of-core asynchronous page cache ([`OocPager`]) governed strictly by
//! [`cauldrun_core::MemoryBudget`] with overlapped background prefetching, CLOCK (second-chance
//! LRU) eviction with dirty writeback, and **zero steady-state heap allocations**.
//!
//! All frame buffers (OS-page-aligned via an internal pre-allocated slab), the open-addressed
//! page lookup table (backward-shift deletion, zero tombstones), and the bounded prefetch ring
//! buffer are allocated once during [`OocPager::new`]. Steady-state [`OocPager::pin`],
//! [`OocPager::pin_mut`], [`OocPager::prefetch`], CLOCK eviction, and dirty writeback perform
//! `0` heap allocations.
#![deny(unsafe_op_in_unsafe_fn)]

mod platform;
pub mod store;

use cauldrun_core::{MemoryBudget, MemoryBudgetExceeded};
use platform::AlignedSlab;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub use store::{FileBlockStore, MemoryBlockStore, OocBlockStore, OocError, OocPageId};

/// Standard `64 KiB` out-of-core page size.
pub const OOC_PAGE_SIZE_64K: usize = 64 * 1024;

/// Standard `256 KiB` out-of-core page size (default).
pub const OOC_PAGE_SIZE_256K: usize = 256 * 1024;

/// Standard `1 MiB` out-of-core page size.
pub const OOC_PAGE_SIZE_1M: usize = 1024 * 1024;

/// Default out-of-core page size (`256 KiB`).
pub const DEFAULT_OOC_PAGE_SIZE: usize = OOC_PAGE_SIZE_256K;

/// Default bounded asynchronous prefetch queue depth (`64` page IDs).
pub const DEFAULT_OOC_PREFETCH_QUEUE_DEPTH: usize = 64;

/// Default background prefetch worker thread count (`1`).
pub const DEFAULT_OOC_PREFETCH_WORKERS: usize = 1;

/// Configuration for constructing an [`OocPager`].
#[derive(Clone, Debug)]
pub struct OocPagerConfig {
    /// Fixed byte size of every page frame (must match [`OocBlockStore::page_size`]).
    pub page_size: usize,
    /// Shared [`MemoryBudget`] governing every resident page frame reservation.
    pub memory_budget: Arc<MemoryBudget>,
    /// Optional explicit pre-allocated frame pool capacity.
    ///
    /// When `None`, derived as `memory_budget.limit_bytes() / page_size`. Even when explicitly
    /// configured, every resident page still reserves `page_size` bytes from `memory_budget` and
    /// never exceeds `memory_budget.limit_bytes()`.
    pub max_frames: Option<usize>,
    /// Bounded capacity of the lock-free-allocation prefetch queue (`0` disables prefetch queue).
    pub prefetch_queue_depth: usize,
    /// Number of background I/O prefetch worker threads (`0` disables background prefetching).
    pub prefetch_workers: usize,
}

impl OocPagerConfig {
    /// Build a configuration with `page_size`, `memory_budget`, and default prefetch parameters.
    pub fn new(page_size: usize, memory_budget: Arc<MemoryBudget>) -> Self {
        Self {
            page_size,
            memory_budget,
            max_frames: None,
            prefetch_queue_depth: DEFAULT_OOC_PREFETCH_QUEUE_DEPTH,
            prefetch_workers: DEFAULT_OOC_PREFETCH_WORKERS,
        }
    }

    /// Cap the pre-allocated frame pool to `max_frames` frames (`>= 1`).
    #[inline]
    pub const fn with_max_frames(mut self, max_frames: usize) -> Self {
        self.max_frames = Some(max_frames);
        self
    }

    /// Set the bounded prefetch queue depth (`0` disables queueing).
    #[inline]
    pub const fn with_prefetch_queue_depth(mut self, depth: usize) -> Self {
        self.prefetch_queue_depth = depth;
        self
    }

    /// Set the background prefetch I/O worker thread count (`0` disables background workers).
    #[inline]
    pub const fn with_prefetch_workers(mut self, workers: usize) -> Self {
        self.prefetch_workers = workers;
        self
    }
}

/// Point-in-time operational telemetry snapshot for an [`OocPager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OocPagerStats {
    /// Foreground `pin` / `pin_mut` accesses satisfied by an already-resident or in-flight
    /// prefetched page.
    pub hits: u64,
    /// Foreground `pin` / `pin_mut` accesses that triggered a synchronous demand `read_page`.
    pub misses: u64,
    /// Pages loaded asynchronously by background prefetch workers.
    pub prefetches: u64,
    /// Prefetched pages consumed by a foreground `pin` / `pin_mut` before eviction.
    pub prefetch_hits: u64,
    /// Resident unpinned frames reclaimed by the CLOCK evictor.
    pub evictions: u64,
    /// Dirty pages written back to the [`OocBlockStore`] during eviction or explicit flush.
    pub dirty_writebacks: u64,
    /// Current total resident bytes reserved in the pager's [`MemoryBudget`].
    pub resident_bytes: u64,
    /// High-water mark of resident bytes observed over the lifetime of this pager.
    pub peak_resident_bytes: u64,
    /// Current number of resident (or loading/evicting) page frames.
    pub resident_pages: usize,
    /// Current number of frames with at least one active [`OocPageGuard`] or [`OocPageMutGuard`].
    pub pinned_pages: usize,
}

const TABLE_EMPTY_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct TableEntry {
    key: u64,
    slot: u32,
}

/// Fixed-capacity open-addressed hash map (`OocPageId -> slot_idx`) using backward-shift deletion
/// so steady-state inserts, lookups, and evictions allocate **0 bytes** and never accumulate
/// tombstones.
struct PageTable {
    entries: Box<[TableEntry]>,
    mask: usize,
}

impl PageTable {
    fn with_frame_capacity(frame_capacity: usize) -> Self {
        let cap = frame_capacity.saturating_mul(2).max(8).next_power_of_two();

        let entries = vec![
            TableEntry {
                key: 0,
                slot: TABLE_EMPTY_SLOT,
            };
            cap
        ]
        .into_boxed_slice();

        Self {
            entries,
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_index(&self, page_id: OocPageId) -> usize {
        let mut x = page_id.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) as usize) & self.mask
    }

    #[inline]
    fn get(&self, page_id: OocPageId) -> Option<usize> {
        let mut pos = self.hash_index(page_id);

        loop {
            let entry = self.entries[pos];
            if entry.slot == TABLE_EMPTY_SLOT {
                return None;
            }

            if entry.key == page_id.0 {
                return Some(entry.slot as usize);
            }

            pos = (pos + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, page_id: OocPageId, slot_idx: usize) {
        debug_assert!(slot_idx < TABLE_EMPTY_SLOT as usize);

        let mut pos = self.hash_index(page_id);

        loop {
            let entry = &mut self.entries[pos];
            if entry.slot == TABLE_EMPTY_SLOT || entry.key == page_id.0 {
                entry.key = page_id.0;
                entry.slot = slot_idx as u32;
                return;
            }

            pos = (pos + 1) & self.mask;
        }
    }

    fn remove(&mut self, page_id: OocPageId) -> Option<usize> {
        let mut pos = self.hash_index(page_id);

        loop {
            let entry = self.entries[pos];
            if entry.slot == TABLE_EMPTY_SLOT {
                return None;
            }

            if entry.key == page_id.0 {
                let removed = entry.slot as usize;
                let mut hole = pos;
                let mut cur = (pos + 1) & self.mask;

                while self.entries[cur].slot != TABLE_EMPTY_SLOT {
                    let home = self.hash_index(OocPageId(self.entries[cur].key));
                    let dist_hole = hole.wrapping_sub(home) & self.mask;
                    let dist_cur = cur.wrapping_sub(home) & self.mask;

                    if dist_hole < dist_cur {
                        self.entries[hole] = self.entries[cur];
                        hole = cur;
                    }

                    cur = (cur + 1) & self.mask;
                }

                self.entries[hole].slot = TABLE_EMPTY_SLOT;
                return Some(removed);
            }

            pos = (pos + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotStatus {
    Empty,
    Loading,
    Resident,
    Evicting,
}

#[derive(Clone, Copy, Debug)]
struct FrameSlot {
    page_id: OocPageId,
    status: SlotStatus,
    read_pins: u32,
    write_pinned: bool,
    flushing: bool,
    dirty: bool,
    referenced: bool,
    prefetched: bool,
    reserved: bool,
}

impl FrameSlot {
    const fn empty() -> Self {
        Self {
            page_id: OocPageId(0),
            status: SlotStatus::Empty,
            read_pins: 0,
            write_pinned: false,
            flushing: false,
            dirty: false,
            referenced: false,
            prefetched: false,
            reserved: false,
        }
    }

    #[inline]
    const fn is_pinned(&self) -> bool {
        self.read_pins > 0 || self.write_pinned
    }

    #[inline]
    const fn is_evictable(&self) -> bool {
        matches!(self.status, SlotStatus::Resident) && !self.is_pinned() && !self.flushing
    }
}

struct PagerState {
    slots: Box<[FrameSlot]>,
    page_table: PageTable,
    clock_hand: usize,
    waiters: usize,
    resident_pages: usize,
    pinned_pages: usize,
    hits: u64,
    misses: u64,
    prefetches: u64,
    prefetch_hits: u64,
    evictions: u64,
    dirty_writebacks: u64,
    peak_resident_bytes: u64,
}

impl PagerState {
    fn new(frame_count: usize) -> Self {
        Self {
            slots: vec![FrameSlot::empty(); frame_count].into_boxed_slice(),
            page_table: PageTable::with_frame_capacity(frame_count),
            clock_hand: 0,
            waiters: 0,
            resident_pages: 0,
            pinned_pages: 0,
            hits: 0,
            misses: 0,
            prefetches: 0,
            prefetch_hits: 0,
            evictions: 0,
            dirty_writebacks: 0,
            peak_resident_bytes: 0,
        }
    }

    #[inline]
    fn find_empty_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| matches!(slot.status, SlotStatus::Empty))
    }

    #[inline]
    fn has_in_flight_io(&self) -> bool {
        self.slots.iter().any(|slot| {
            matches!(slot.status, SlotStatus::Loading | SlotStatus::Evicting) || slot.flushing
        })
    }

    /// Run a 2-pass CLOCK (second-chance LRU) scan for an unpinned, non-flushing `Resident` frame.
    fn pick_clock_victim(&mut self) -> Option<usize> {
        let len = self.slots.len();
        if len == 0 {
            return None;
        }

        for _ in 0..(len * 2) {
            let idx = self.clock_hand;
            self.clock_hand = (idx + 1) % len;

            let slot = &mut self.slots[idx];
            if !slot.is_evictable() {
                continue;
            }

            if slot.referenced {
                slot.referenced = false;
                continue;
            }

            return Some(idx);
        }

        None
    }

    #[inline]
    fn record_resident_add(&mut self, page_size: usize) {
        self.resident_pages += 1;
        let bytes = (self.resident_pages as u64).saturating_mul(page_size as u64);
        if bytes > self.peak_resident_bytes {
            self.peak_resident_bytes = bytes;
        }
    }
}

struct PrefetchQueue {
    ring: Box<[OocPageId]>,
    head: usize,
    len: usize,
    shutdown: bool,
}

impl PrefetchQueue {
    fn new(capacity: usize) -> Self {
        Self {
            ring: vec![OocPageId(0); capacity].into_boxed_slice(),
            head: 0,
            len: 0,
            shutdown: false,
        }
    }

    #[inline]
    fn push(&mut self, page_id: OocPageId) -> bool {
        if self.shutdown || self.ring.is_empty() || self.len >= self.ring.len() {
            return false;
        }

        let tail = (self.head + self.len) % self.ring.len();
        self.ring[tail] = page_id;
        self.len += 1;
        true
    }

    #[inline]
    fn pop(&mut self) -> Option<OocPageId> {
        if self.len == 0 {
            return None;
        }

        let id = self.ring[self.head];
        self.head = (self.head + 1) % self.ring.len();
        self.len -= 1;
        Some(id)
    }
}

struct PagerInner<S: OocBlockStore> {
    store: S,
    slab: AlignedSlab,
    budget: Arc<MemoryBudget>,
    state: Mutex<PagerState>,
    io_cv: Condvar,
    prefetch: Mutex<PrefetchQueue>,
    prefetch_cv: Condvar,
}

impl<S: OocBlockStore> PagerInner<S> {
    #[inline]
    fn page_size(&self) -> usize {
        self.slab.page_size()
    }

    #[inline]
    fn notify_io_waiters(&self, st: &PagerState) {
        if st.waiters > 0 {
            self.io_cv.notify_all();
        }
    }

    fn wait_io<'a>(
        &self,
        mut guard: std::sync::MutexGuard<'a, PagerState>,
    ) -> std::sync::MutexGuard<'a, PagerState> {
        guard.waiters += 1;
        guard = self.io_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        guard.waiters -= 1;
        guard
    }

    fn release_slot_budget(&self, slot: &mut FrameSlot, resident_pages: &mut usize) {
        if slot.reserved {
            slot.reserved = false;
            *resident_pages = resident_pages.saturating_sub(1);
            self.budget.release_raw(self.page_size() as u64);
        }
    }

    fn finish_eviction(
        &self,
        slot_idx: usize,
        victim_page: OocPageId,
        victim_dirty: bool,
    ) -> Result<(), OocError> {
        if victim_dirty {
            struct EvictPanicGuard<'a, S: OocBlockStore> {
                inner: &'a PagerInner<S>,
                slot_idx: usize,
                armed: bool,
            }

            impl<S: OocBlockStore> Drop for EvictPanicGuard<'_, S> {
                fn drop(&mut self) {
                    if self.armed {
                        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.slots[self.slot_idx].status = SlotStatus::Resident;
                        self.inner.notify_io_waiters(&st);
                    }
                }
            }

            let mut guard = EvictPanicGuard {
                inner: self,
                slot_idx,
                armed: true,
            };

            // SAFETY: Slot `slot_idx` is in `SlotStatus::Evicting` with zero pins; no other
            // thread holds a mutable reference to its slice.
            let slice = unsafe { self.slab.slot_slice(slot_idx) };
            let res = self.store.write_page(victim_page, slice);

            if let Err(err) = res {
                drop(guard);
                return Err(err);
            }

            guard.armed = false;
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if victim_dirty {
            st.dirty_writebacks += 1;
        }

        let _ = st.page_table.remove(victim_page);
        let mut resident = st.resident_pages;
        self.release_slot_budget(&mut st.slots[slot_idx], &mut resident);
        st.resident_pages = resident;
        st.slots[slot_idx] = FrameSlot::empty();
        self.notify_io_waiters(&st);

        Ok(())
    }

    fn load_page_into_slot(
        &self,
        slot_idx: usize,
        page_id: OocPageId,
        mode: PinMode,
    ) -> Result<(), OocError> {
        struct LoadPanicGuard<'a, S: OocBlockStore> {
            inner: &'a PagerInner<S>,
            slot_idx: usize,
            page_id: OocPageId,
            armed: bool,
        }

        impl<S: OocBlockStore> Drop for LoadPanicGuard<'_, S> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = st.page_table.remove(self.page_id);
                    let mut resident = st.resident_pages;
                    self.inner
                        .release_slot_budget(&mut st.slots[self.slot_idx], &mut resident);
                    st.resident_pages = resident;
                    st.slots[self.slot_idx] = FrameSlot::empty();
                    self.inner.notify_io_waiters(&st);
                }
            }
        }

        let mut guard = LoadPanicGuard {
            inner: self,
            slot_idx,
            page_id,
            armed: true,
        };

        // SAFETY: Slot `slot_idx` is exclusively owned in `SlotStatus::Loading` by this caller.
        let dst = unsafe { self.slab.slot_slice_mut(slot_idx) };
        let res = self.store.read_page(page_id, dst);

        if let Err(err) = res {
            drop(guard);
            return Err(err);
        }

        guard.armed = false;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut st.slots[slot_idx];
        slot.status = SlotStatus::Resident;
        slot.referenced = true;

        match mode {
            PinMode::Read => {
                slot.read_pins = 1;
                st.pinned_pages += 1;
            }
            PinMode::Write => {
                slot.write_pinned = true;
                st.pinned_pages += 1;
            }
            PinMode::Prefetch => {}
        }

        self.notify_io_waiters(&st);
        Ok(())
    }

    fn acquire_page(&self, page_id: OocPageId, mode: PinMode) -> Result<Option<usize>, OocError> {
        let is_prefetch = matches!(mode, PinMode::Prefetch);
        let page_bytes = self.page_size() as u64;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            // 1. Check whether `page_id` is already mapped in the frame table.
            if let Some(slot_idx) = st.page_table.get(page_id) {
                let slot = &mut st.slots[slot_idx];
                match slot.status {
                    SlotStatus::Resident => {
                        if is_prefetch {
                            return Ok(None);
                        }

                        match mode {
                            PinMode::Read => {
                                if slot.write_pinned {
                                    st = self.wait_io(st);
                                    continue;
                                }

                                let was_unpinned = !slot.is_pinned();
                                slot.read_pins += 1;
                                slot.referenced = true;
                                let was_prefetched = slot.prefetched;
                                slot.prefetched = false;

                                if was_unpinned {
                                    st.pinned_pages += 1;
                                }
                                st.hits += 1;
                                if was_prefetched {
                                    st.prefetch_hits += 1;
                                }

                                return Ok(Some(slot_idx));
                            }
                            PinMode::Write => {
                                if slot.is_pinned() || slot.flushing {
                                    st = self.wait_io(st);
                                    continue;
                                }

                                slot.write_pinned = true;
                                slot.referenced = true;
                                let was_prefetched = slot.prefetched;
                                slot.prefetched = false;

                                st.pinned_pages += 1;
                                st.hits += 1;
                                if was_prefetched {
                                    st.prefetch_hits += 1;
                                }

                                return Ok(Some(slot_idx));
                            }
                            PinMode::Prefetch => unreachable!(),
                        }
                    }
                    SlotStatus::Loading | SlotStatus::Evicting => {
                        if is_prefetch {
                            return Ok(None);
                        }

                        st = self.wait_io(st);
                        continue;
                    }
                    SlotStatus::Empty => {
                        // Stale table state is impossible under mutex, retry defensively.
                        continue;
                    }
                }
            }

            // 2. Page is not resident. Attempt to reserve budget and claim an empty slot.
            let mut budget_err: Option<MemoryBudgetExceeded> = None;

            if let Some(empty_idx) = st.find_empty_slot() {
                match self.budget.try_reserve_raw(page_bytes) {
                    Ok(()) => {
                        let slot = &mut st.slots[empty_idx];
                        slot.page_id = page_id;
                        slot.status = SlotStatus::Loading;
                        slot.read_pins = 0;
                        slot.write_pinned = false;
                        slot.flushing = false;
                        slot.dirty = false;
                        slot.referenced = true;
                        slot.prefetched = is_prefetch;
                        slot.reserved = true;

                        st.page_table.insert(page_id, empty_idx);
                        st.record_resident_add(self.page_size());

                        if is_prefetch {
                            st.prefetches += 1;
                        } else {
                            st.misses += 1;
                        }

                        drop(st);
                        self.load_page_into_slot(empty_idx, page_id, mode)?;
                        return Ok((!is_prefetch).then_some(empty_idx));
                    }
                    Err(err) => {
                        budget_err = Some(err);
                    }
                }
            }

            // 3. No free slot or budget full: invoke CLOCK evictor to reclaim an unpinned frame.
            if let Some(victim_idx) = st.pick_clock_victim() {
                let victim_page = st.slots[victim_idx].page_id;
                let victim_dirty = st.slots[victim_idx].dirty;
                st.evictions += 1;

                if !victim_dirty {
                    let _ = st.page_table.remove(victim_page);
                    let mut resident = st.resident_pages;
                    self.release_slot_budget(&mut st.slots[victim_idx], &mut resident);
                    st.resident_pages = resident;
                    st.slots[victim_idx] = FrameSlot::empty();
                    self.notify_io_waiters(&st);
                    continue;
                }

                st.slots[victim_idx].status = SlotStatus::Evicting;
                drop(st);
                self.finish_eviction(victim_idx, victim_page, true)?;
                st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                continue;
            }

            // 4. No immediately evictable frame found.
            if is_prefetch {
                // Prefetch is strictly advisory: never block or fail when all frames are busy.
                return Ok(None);
            }

            if st.has_in_flight_io() {
                st = self.wait_io(st);
                continue;
            }

            if let Some(err) = budget_err
                && st.resident_pages == 0
            {
                return Err(OocError::BudgetExceeded(err));
            }

            return Err(OocError::AllPagesPinned {
                resident_pages: st.resident_pages,
            });
        }
    }

    fn unpin_read(&self, slot_idx: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut st.slots[slot_idx];
        debug_assert!(slot.read_pins > 0);

        slot.read_pins -= 1;
        if !slot.is_pinned() {
            st.pinned_pages = st.pinned_pages.saturating_sub(1);
            self.notify_io_waiters(&st);
        }
    }

    fn unpin_write(&self, slot_idx: usize, mark_dirty: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut st.slots[slot_idx];
        debug_assert!(slot.write_pinned);

        if mark_dirty {
            slot.dirty = true;
        }
        slot.write_pinned = false;
        st.pinned_pages = st.pinned_pages.saturating_sub(1);
        self.notify_io_waiters(&st);
    }

    fn flush_slot_if_dirty(&self, slot_idx: usize) -> Result<bool, OocError> {
        let page_id = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

            loop {
                let slot = &mut st.slots[slot_idx];
                if !matches!(slot.status, SlotStatus::Resident) || !slot.dirty {
                    return Ok(false);
                }

                if slot.write_pinned || slot.flushing {
                    st = self.wait_io(st);
                    continue;
                }

                slot.flushing = true;
                slot.dirty = false;
                break slot.page_id;
            }
        };

        struct FlushPanicGuard<'a, S: OocBlockStore> {
            inner: &'a PagerInner<S>,
            slot_idx: usize,
            armed: bool,
        }

        impl<S: OocBlockStore> Drop for FlushPanicGuard<'_, S> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.slots[self.slot_idx].dirty = true;
                    st.slots[self.slot_idx].flushing = false;
                    self.inner.notify_io_waiters(&st);
                }
            }
        }

        let mut guard = FlushPanicGuard {
            inner: self,
            slot_idx,
            armed: true,
        };

        // SAFETY: `flushing == true` prevents eviction and exclusive write pins while permitting
        // shared readers; thus reading slot `slot_idx` immutably is data-race free.
        let slice = unsafe { self.slab.slot_slice(slot_idx) };
        let res = self.store.write_page(page_id, slice);

        if let Err(err) = res {
            drop(guard);
            return Err(err);
        }

        guard.armed = false;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slots[slot_idx].flushing = false;
        st.dirty_writebacks += 1;
        self.notify_io_waiters(&st);

        Ok(true)
    }

    fn flush_all(&self) -> Result<(), OocError> {
        let count = self.slab.frame_count();

        for idx in 0..count {
            let _ = self.flush_slot_if_dirty(idx)?;
        }

        self.store.flush()
    }

    fn flush_page(&self, page_id: OocPageId) -> Result<bool, OocError> {
        let slot_idx = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.page_table.get(page_id)
        };

        match slot_idx {
            Some(idx) => self.flush_slot_if_dirty(idx),
            None => Ok(false),
        }
    }

    fn stats(&self) -> OocPagerStats {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let resident_bytes = (st.resident_pages as u64).saturating_mul(self.page_size() as u64);

        OocPagerStats {
            hits: st.hits,
            misses: st.misses,
            prefetches: st.prefetches,
            prefetch_hits: st.prefetch_hits,
            evictions: st.evictions,
            dirty_writebacks: st.dirty_writebacks,
            resident_bytes,
            peak_resident_bytes: st.peak_resident_bytes,
            resident_pages: st.resident_pages,
            pinned_pages: st.pinned_pages,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinMode {
    Read,
    Write,
    Prefetch,
}

/// Immutable pinned read view over a single resident page in an [`OocPager`].
///
/// The page frame cannot be evicted or mutated while this guard is alive. Dropping the guard
/// decrements the pin count with zero heap allocations.
pub struct OocPageGuard<'a, S: OocBlockStore> {
    inner: &'a PagerInner<S>,
    slot_idx: usize,
    page_id: OocPageId,
}

impl<S: OocBlockStore> OocPageGuard<'_, S> {
    /// Logical [`OocPageId`] of the pinned page.
    #[inline]
    pub const fn page_id(&self) -> OocPageId {
        self.page_id
    }

    /// Borrow the page bytes immutably.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: This guard holds an active shared read pin (`read_pins >= 1`), preventing
        // eviction, reloading, or exclusive mutable borrows for `'a`.
        unsafe { self.inner.slab.slot_slice(self.slot_idx) }
    }
}

impl<S: OocBlockStore> Deref for OocPageGuard<'_, S> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<S: OocBlockStore> Drop for OocPageGuard<'_, S> {
    #[inline]
    fn drop(&mut self) {
        self.inner.unpin_read(self.slot_idx);
    }
}

impl<S: OocBlockStore> fmt::Debug for OocPageGuard<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OocPageGuard")
            .field("page_id", &self.page_id)
            .field("slot_idx", &self.slot_idx)
            .field("len", &self.inner.page_size())
            .finish()
    }
}

/// Exclusive mutable pinned view over a single resident page in an [`OocPager`].
///
/// Marks the underlying page dirty upon [`Self::commit`] or [`Drop`] so dirty contents are
/// written back before eviction or during [`OocPager::flush_all`].
pub struct OocPageMutGuard<'a, S: OocBlockStore> {
    inner: &'a PagerInner<S>,
    slot_idx: usize,
    page_id: OocPageId,
    mark_dirty: bool,
}

impl<S: OocBlockStore> OocPageMutGuard<'_, S> {
    /// Logical [`OocPageId`] of the pinned page.
    #[inline]
    pub const fn page_id(&self) -> OocPageId {
        self.page_id
    }

    /// Borrow the page bytes immutably.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: This guard holds the sole exclusive write pin on `self.slot_idx`.
        unsafe { self.inner.slab.slot_slice(self.slot_idx) }
    }

    /// Borrow the page bytes mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.mark_dirty = true;

        // SAFETY: Exclusive `&mut self` plus active `write_pinned` guarantees no aliasing access.
        unsafe { self.inner.slab.slot_slice_mut(self.slot_idx) }
    }

    /// Explicitly commit mutations (marking the page dirty) and release the exclusive pin.
    #[inline]
    pub fn commit(mut self) {
        self.mark_dirty = true;
        drop(self);
    }
}

impl<S: OocBlockStore> Deref for OocPageMutGuard<'_, S> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<S: OocBlockStore> DerefMut for OocPageMutGuard<'_, S> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<S: OocBlockStore> Drop for OocPageMutGuard<'_, S> {
    #[inline]
    fn drop(&mut self) {
        self.inner.unpin_write(self.slot_idx, self.mark_dirty);
    }
}

impl<S: OocBlockStore> fmt::Debug for OocPageMutGuard<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OocPageMutGuard")
            .field("page_id", &self.page_id)
            .field("slot_idx", &self.slot_idx)
            .field("len", &self.inner.page_size())
            .finish()
    }
}

/// Asynchronous out-of-core page cache governed strictly by [`MemoryBudget`].
///
/// Pre-allocates all frame storage, lookup tables, and prefetch ring slots at creation so
/// steady-state [`Self::pin`], [`Self::pin_mut`], [`Self::prefetch`], CLOCK eviction, and dirty
/// writeback perform zero heap allocations.
pub struct OocPager<S: OocBlockStore + 'static> {
    inner: Arc<PagerInner<S>>,
    workers: Vec<JoinHandle<()>>,
}

impl<S: OocBlockStore + 'static> fmt::Debug for OocPager<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OocPager")
            .field("page_size", &self.page_size())
            .field("frame_capacity", &self.frame_capacity())
            .field("prefetch_workers", &self.workers.len())
            .field("stats", &self.stats())
            .finish()
    }
}

impl<S: OocBlockStore + 'static> OocPager<S> {
    /// Construct a new [`OocPager`] backed by `store` and configured by `config`.
    ///
    /// Pre-allocates the page-aligned frame slab, open-addressed page table, and bounded prefetch
    /// ring up front and spawns `config.prefetch_workers` background prefetch I/O threads.
    ///
    /// # Errors
    ///
    /// Returns [`OocError::InvalidConfig`] if `page_size == 0`, `max_frames == Some(0)`, or the
    /// memory budget cannot hold at least one page, [`OocError::PageSizeMismatch`] if
    /// `config.page_size != store.page_size()`, or [`OocError::Io`] if spawning a prefetch worker
    /// thread fails.
    pub fn new(store: S, config: OocPagerConfig) -> Result<Self, OocError> {
        if config.page_size == 0 {
            return Err(OocError::InvalidConfig {
                message: "OocPager page_size must be non-zero".into(),
            });
        }

        if store.page_size() != config.page_size {
            return Err(OocError::PageSizeMismatch {
                expected: config.page_size,
                actual: store.page_size(),
            });
        }

        let budget_frames = (config.memory_budget.limit_bytes() / config.page_size as u64) as usize;
        let frame_count = match config.max_frames {
            Some(0) => {
                return Err(OocError::InvalidConfig {
                    message: "OocPager max_frames must be >= 1".into(),
                });
            }
            Some(explicit) => explicit,
            None => {
                if budget_frames == 0 {
                    return Err(OocError::InvalidConfig {
                        message: format!(
                            "MemoryBudget limit ({} bytes) is smaller than one page ({} bytes)",
                            config.memory_budget.limit_bytes(),
                            config.page_size
                        ),
                    });
                }

                budget_frames
            }
        };

        let slab = AlignedSlab::new(frame_count, config.page_size).map_err(|msg| {
            OocError::InvalidConfig {
                message: msg.into(),
            }
        })?;

        let inner = Arc::new(PagerInner {
            store,
            slab,
            budget: config.memory_budget,
            state: Mutex::new(PagerState::new(frame_count)),
            io_cv: Condvar::new(),
            prefetch: Mutex::new(PrefetchQueue::new(config.prefetch_queue_depth)),
            prefetch_cv: Condvar::new(),
        });

        let worker_count = if config.prefetch_queue_depth == 0 {
            0
        } else {
            config.prefetch_workers
        };

        let mut workers = Vec::with_capacity(worker_count);
        for worker_idx in 0..worker_count {
            let shared = Arc::clone(&inner);
            let handle = thread::Builder::new()
                .name(format!("cauldrun-ooc-io-{worker_idx}"))
                .spawn(move || prefetch_worker_loop(&shared))
                .map_err(|source| OocError::Io {
                    operation: "spawn_prefetch_worker",
                    source,
                })?;

            workers.push(handle);
        }

        Ok(Self { inner, workers })
    }

    /// Fixed byte size of every page frame managed by this pager.
    #[inline]
    pub fn page_size(&self) -> usize {
        self.inner.page_size()
    }

    /// Maximum number of pre-allocated page frames in this pager's pool.
    #[inline]
    pub fn frame_capacity(&self) -> usize {
        self.inner.slab.frame_count()
    }

    /// Borrow the underlying [`OocBlockStore`].
    #[inline]
    pub fn store(&self) -> &S {
        &self.inner.store
    }

    /// Borrow the [`MemoryBudget`] governing this pager's resident frames.
    #[inline]
    pub fn memory_budget(&self) -> &Arc<MemoryBudget> {
        &self.inner.budget
    }

    /// Pin `page_id` for immutable shared reading, loading it from the backing store if absent
    /// (and evicting an unpinned frame via CLOCK when at capacity or budget ceiling).
    ///
    /// Multiple threads may hold [`OocPageGuard`]s to the same page simultaneously. Steady-state
    /// calls perform **0** heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`OocError::AllPagesPinned`] if all resident frames are currently pinned,
    /// [`OocError::BudgetExceeded`] if external reservations exhausted the shared [`MemoryBudget`],
    /// or any store error propagated from [`OocBlockStore::read_page`] / [`OocBlockStore::write_page`].
    pub fn pin(&self, page_id: OocPageId) -> Result<OocPageGuard<'_, S>, OocError> {
        let slot_idx = self
            .inner
            .acquire_page(page_id, PinMode::Read)?
            .expect("demand Read always returns a pinned slot");

        Ok(OocPageGuard {
            inner: &self.inner,
            slot_idx,
            page_id,
        })
    }

    /// Pin `page_id` for exclusive mutable access, loading it from the backing store if absent.
    ///
    /// Dropping or calling [`OocPageMutGuard::commit`] marks the page dirty so modifications are
    /// persisted before eviction or on [`Self::flush_all`]. Steady-state calls perform **0** heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`OocError::AllPagesPinned`], [`OocError::BudgetExceeded`], or any backing store
    /// read/writeback error.
    pub fn pin_mut(&self, page_id: OocPageId) -> Result<OocPageMutGuard<'_, S>, OocError> {
        let slot_idx = self
            .inner
            .acquire_page(page_id, PinMode::Write)?
            .expect("demand Write always returns a pinned slot");

        Ok(OocPageMutGuard {
            inner: &self.inner,
            slot_idx,
            page_id,
            mark_dirty: true,
        })
    }

    /// Enqueue advisory asynchronous prefetch requests for `page_ids`, hiding NVMe / block-store
    /// read latency beneath active foreground CPU or GPU compute.
    ///
    /// Pages that are already resident or loading are skipped cleanly; excess pages beyond the
    /// bounded prefetch queue depth are dropped without blocking or allocating on the heap.
    /// Returns the number of page IDs enqueued.
    pub fn prefetch(&self, page_ids: &[OocPageId]) -> usize {
        if page_ids.is_empty() || self.workers.is_empty() {
            return 0;
        }

        let mut queued = 0usize;
        let mut q = self
            .inner
            .prefetch
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        if q.shutdown || q.ring.is_empty() {
            return 0;
        }

        for &page_id in page_ids {
            if !q.push(page_id) {
                break;
            }

            self.inner.store.advise_prefetch(page_id);
            queued += 1;
        }

        if queued == 1 {
            self.inner.prefetch_cv.notify_one();
        } else if queued > 1 {
            self.inner.prefetch_cv.notify_all();
        }

        queued
    }

    /// Flush a single resident dirty page to the backing store without evicting it.
    ///
    /// Returns `Ok(true)` if the page was resident and dirty and has now been written back, or
    /// `Ok(false)` if it was not resident or already clean.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`OocBlockStore::write_page`].
    pub fn flush_page(&self, page_id: OocPageId) -> Result<bool, OocError> {
        self.inner.flush_page(page_id)
    }

    /// Write back all dirty resident pages and call [`OocBlockStore::flush`].
    ///
    /// # Errors
    ///
    /// Propagates any error from [`OocBlockStore::write_page`] or [`OocBlockStore::flush`].
    pub fn flush_all(&self) -> Result<(), OocError> {
        self.inner.flush_all()
    }

    /// Capture an instantaneous [`OocPagerStats`] telemetry snapshot.
    pub fn stats(&self) -> OocPagerStats {
        self.inner.stats()
    }
}

impl<S: OocBlockStore + 'static> Drop for OocPager<S> {
    fn drop(&mut self) {
        {
            let mut q = self
                .inner
                .prefetch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
            self.inner.prefetch_cv.notify_all();
        }

        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }

        // Best-effort flush of any remaining dirty resident pages before releasing reservations.
        let _ = self.inner.flush_all();

        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut resident = st.resident_pages;
        for idx in 0..st.slots.len() {
            let page_id = st.slots[idx].page_id;
            if !matches!(st.slots[idx].status, SlotStatus::Empty) {
                let _ = st.page_table.remove(page_id);
                self.inner
                    .release_slot_budget(&mut st.slots[idx], &mut resident);
                st.slots[idx] = FrameSlot::empty();
            }
        }
        st.resident_pages = resident;
    }
}

fn prefetch_worker_loop<S: OocBlockStore>(inner: &PagerInner<S>) {
    loop {
        let next_page = {
            let mut q = inner.prefetch.lock().unwrap_or_else(|e| e.into_inner());

            while q.len == 0 && !q.shutdown {
                q = inner.prefetch_cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }

            if q.shutdown {
                return;
            }

            q.pop()
        };

        if let Some(page_id) = next_page {
            // Best-effort advisory prefetch: ignore transient store or budget pressure errors.
            let _ = inner.acquire_page(page_id, PinMode::Prefetch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_addressed_page_table_backward_shift_delete_preserves_all_entries() {
        let mut table = PageTable::with_frame_capacity(16);
        let mut live = std::collections::HashMap::new();

        for step in 0..2_000u64 {
            let key = OocPageId((step.wrapping_mul(37)) % 48);

            if live.contains_key(&key) {
                let removed = table.remove(key);
                assert_eq!(removed, live.remove(&key));
            } else if live.len() < 16 {
                let slot = (step % 16) as usize;
                table.insert(key, slot);
                live.insert(key, slot);
            }

            for (&k, &expected_slot) in &live {
                assert_eq!(table.get(k), Some(expected_slot));
            }
        }

        let keys: Vec<OocPageId> = live.keys().copied().collect();
        for k in keys {
            assert_eq!(table.remove(k), live.remove(&k));
            assert_eq!(table.get(k), None);
        }
    }

    #[test]
    fn ooc_pager_validates_config_and_releases_memory_budget_on_drop() {
        let budget = Arc::new(MemoryBudget::new(4 * 4096));
        let store = MemoryBlockStore::new(4096, 8).expect("memory store");

        let mismatch_cfg = OocPagerConfig::new(8192, Arc::clone(&budget));
        assert!(matches!(
            OocPager::new(MemoryBlockStore::new(4096, 8).unwrap(), mismatch_cfg),
            Err(OocError::PageSizeMismatch { .. })
        ));

        let tiny_budget = Arc::new(MemoryBudget::new(1024));
        assert!(matches!(
            OocPager::new(
                MemoryBlockStore::new(4096, 4).unwrap(),
                OocPagerConfig::new(4096, tiny_budget)
            ),
            Err(OocError::InvalidConfig { .. })
        ));

        {
            let cfg = OocPagerConfig::new(4096, Arc::clone(&budget)).with_prefetch_workers(0);
            let pager = OocPager::new(store, cfg).expect("create pager");
            assert_eq!(pager.frame_capacity(), 4);

            for id in 0..4 {
                let mut g = pager.pin_mut(OocPageId(id)).expect("pin_mut");
                g[0] = (id as u8) + 1;
                g.commit();
            }

            assert_eq!(budget.used_bytes(), 4 * 4096);
            assert_eq!(budget.peak_bytes(), 4 * 4096);
        }

        // Drop flushes dirty pages and returns every reserved byte to `MemoryBudget`.
        assert_eq!(budget.used_bytes(), 0);
    }
}
