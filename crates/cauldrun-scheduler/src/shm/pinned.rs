//! Generation-pinned `16 KB`-aligned zero-copy shared-memory slot pool ([`ShmPinnedPool`]).
//!
//! Designed for zero-copy Metal `MTLBuffer(bytesNoCopy:)`, cross-process readers, and sandboxed
//! workers where a slot pinned by an in-flight consumer MUST NEVER be overwritten on pool
//! wraparound.
//!
//! Each slot has a dedicated 64-byte cache-line-aligned atomic state word packing
//! `(generation: u32, pin_count: u32)` into a single [`AtomicU64`] for lock-free CAS coordination
//! with strictly zero heap allocations in steady-state write/commit/pin/unpin loops.
#![deny(unsafe_op_in_unsafe_fn)]

use super::ShmRegion;
use cauldrun_core::shm::ShmError;
use std::fmt;
use std::ops::Deref;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Required page alignment (`16 KiB`) for every slot payload base address and stride, matching
/// Apple Silicon Metal `MTLBuffer(bytesNoCopy:)` hardware alignment requirements.
pub const SHM_PINNED_PAGE_ALIGN: usize = 16_384;

/// Magic header identifying an initialized [`ShmPinnedPool`] shared-memory segment (`"CAULDRPP"`).
pub const SHM_PINNED_POOL_MAGIC: u64 = 0x4341_554C_4452_5050;

/// Wire layout version of [`ShmPinnedPool`].
pub const SHM_PINNED_POOL_VERSION: u32 = 1;

/// Sentinel `pin_count` value indicating an active exclusive writer holds this slot.
const WRITE_LOCKED: u32 = u32::MAX;

/// Maximum concurrent read pins supported on a single slot (`u32::MAX - 1`).
const MAX_PIN_COUNT: u32 = u32::MAX - 1;

#[inline]
const fn pack_slot_state(generation: u32, pin_count: u32) -> u64 {
    ((generation as u64) << 32) | (pin_count as u64)
}

#[inline]
const fn unpack_slot_state(state: u64) -> (u32, u32) {
    ((state >> 32) as u32, state as u32)
}

#[inline]
const fn next_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

#[repr(C, align(64))]
struct ShmPinnedMetaLine {
    magic: AtomicU64,
    version: AtomicU32,
    slot_count: AtomicU32,
    slot_capacity: AtomicU64,
    slot_stride: AtomicU64,
    data_offset: AtomicU64,
    _pad: [u8; 24],
}

#[repr(C, align(64))]
struct ShmPinnedCursorLine {
    next_slot_cursor: AtomicU64,
    _pad: [u8; 56],
}

#[repr(C, align(64))]
struct ShmPinnedPoolHeader {
    meta: ShmPinnedMetaLine,
    cursor: ShmPinnedCursorLine,
}

#[repr(C, align(64))]
struct ShmPinnedSlotMeta {
    state: AtomicU64,
    payload_len: AtomicU64,
    _pad: [u8; 48],
}

const POOL_HEADER_BYTES: usize = std::mem::size_of::<ShmPinnedPoolHeader>();
const SLOT_META_BYTES: usize = std::mem::size_of::<ShmPinnedSlotMeta>();

const _: () = assert!(POOL_HEADER_BYTES == 128);
const _: () = assert!(std::mem::align_of::<ShmPinnedPoolHeader>() == 64);
const _: () = assert!(SLOT_META_BYTES == 64);
const _: () = assert!(std::mem::align_of::<ShmPinnedSlotMeta>() == 64);

/// Checked byte-layout geometry for an [`ShmPinnedPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmPinnedPoolLayout {
    /// Number of independent payload slots in the pool.
    pub slot_count: usize,
    /// Requested usable payload capacity per slot in bytes.
    pub slot_capacity: usize,
    /// Page-aligned stride between consecutive slots (multiple of [`SHM_PINNED_PAGE_ALIGN`]).
    pub slot_stride: usize,
    /// Byte offset from the SHM base to slot `0` (multiple of [`SHM_PINNED_PAGE_ALIGN`]).
    pub data_offset: usize,
    /// Total required shared-memory segment size in bytes.
    pub total_bytes: usize,
}

/// Compute the checked `16 KB`-aligned shared-memory layout for `slot_count` slots of
/// `slot_capacity` bytes each, or `None` if arguments are zero or overflow `usize`.
pub const fn checked_shm_pinned_pool_layout(
    slot_count: usize,
    slot_capacity: usize,
) -> Option<ShmPinnedPoolLayout> {
    if slot_count == 0 || slot_count > u32::MAX as usize || slot_capacity == 0 {
        return None;
    }

    let Some(slot_stride) = slot_capacity.checked_next_multiple_of(SHM_PINNED_PAGE_ALIGN) else {
        return None;
    };

    let Some(slot_meta_bytes) = slot_count.checked_mul(SLOT_META_BYTES) else {
        return None;
    };

    let Some(header_and_meta) = POOL_HEADER_BYTES.checked_add(slot_meta_bytes) else {
        return None;
    };

    let Some(data_offset) = header_and_meta.checked_next_multiple_of(SHM_PINNED_PAGE_ALIGN) else {
        return None;
    };

    let Some(data_bytes) = slot_count.checked_mul(slot_stride) else {
        return None;
    };

    let Some(total_bytes) = data_offset.checked_add(data_bytes) else {
        return None;
    };

    Some(ShmPinnedPoolLayout {
        slot_count,
        slot_capacity,
        slot_stride,
        data_offset,
        total_bytes,
    })
}

/// Generation-stamped publication ticket returned by [`ShmPinnedWriteGuard::commit`].
///
/// Pass to [`ShmPinnedPool::try_pin_read`] (either in the same process or over IPC to another
/// process) to atomically verify the slot has not been reused and pin it against overwrite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShmPinnedTicket {
    /// Zero-based slot index inside the [`ShmPinnedPool`].
    pub slot_index: usize,
    /// Non-zero generation counter that must match the slot's atomic generation on pin.
    pub generation: u32,
    /// Committed payload length in bytes (`<= slot_capacity`).
    pub payload_len: usize,
}

/// Generation-pinned `16 KB`-aligned zero-copy shared-memory slot pool backed by [`ShmRegion`].
///
/// - Writers call [`Self::try_acquire_write`] to claim an unpinned (`pin_count == 0`) slot via
///   round-robin lock-free CAS, write directly into the `16 KB`-aligned slot memory, and call
///   [`ShmPinnedWriteGuard::commit`] to publish a [`ShmPinnedTicket`].
/// - Readers (CPU threads, peer processes, Metal GPU `bytesNoCopy` buffers, or sandboxed workers)
///   call [`Self::try_pin_read`] with the ticket to atomically verify the generation and increment
///   `pin_count`.
/// - Pinned slots (`pin_count > 0`) are unconditionally skipped by writers across wraparound so
///   in-flight consumers never observe overwritten memory.
pub struct ShmPinnedPool {
    region: ShmRegion,
    layout: ShmPinnedPoolLayout,
}

// SAFETY: `ShmRegion` is `Send + Sync` and all slot state transitions synchronize exclusively
// through cache-line-aligned `AtomicU64` CAS operations in shared memory.
unsafe impl Send for ShmPinnedPool {}
// SAFETY: Concurrent access across threads and processes is synchronized via atomic CAS locks.
unsafe impl Sync for ShmPinnedPool {}

impl ShmPinnedPool {
    /// Create and initialize a new `16 KB`-aligned [`ShmPinnedPool`] with `slot_count` slots of
    /// `slot_capacity` usable bytes each.
    ///
    /// The creating handle owns the OS shared-memory segment and unlinks it automatically on
    /// `Drop`.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `name`, `slot_count`, or `slot_capacity` is
    /// invalid, or [`ShmError::OsError`] if OS shared-memory creation/mapping fails.
    pub fn create(name: &str, slot_count: usize, slot_capacity: usize) -> Result<Self, ShmError> {
        let layout = checked_shm_pinned_pool_layout(slot_count, slot_capacity).ok_or_else(|| {
            ShmError::InvalidArgument {
                message: format!(
                    "invalid ShmPinnedPool geometry (slot_count={slot_count}, slot_capacity={slot_capacity})"
                ),
            }
        })?;

        let region = ShmRegion::create_aligned(name, layout.total_bytes, SHM_PINNED_PAGE_ALIGN)?;
        debug_assert_eq!(region.raw_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);

        let pool = Self { region, layout };
        pool.init_header();

        Ok(pool)
    }

    /// Open an existing `16 KB`-aligned [`ShmPinnedPool`] created by another process (or the same
    /// process) and validate its header geometry.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`], [`ShmError::OsError`], or
    /// [`ShmError::CorruptHeader`].
    pub fn open(name: &str, slot_count: usize, slot_capacity: usize) -> Result<Self, ShmError> {
        let layout = checked_shm_pinned_pool_layout(slot_count, slot_capacity).ok_or_else(|| {
            ShmError::InvalidArgument {
                message: format!(
                    "invalid ShmPinnedPool geometry (slot_count={slot_count}, slot_capacity={slot_capacity})"
                ),
            }
        })?;

        let region = ShmRegion::open_aligned(name, layout.total_bytes, SHM_PINNED_PAGE_ALIGN)?;
        debug_assert_eq!(region.raw_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);

        let pool = Self { region, layout };
        pool.validate_header()?;

        Ok(pool)
    }

    /// Shared-memory segment identifier passed to peer processes for [`Self::open`].
    #[inline]
    pub fn name(&self) -> &str {
        self.region.name()
    }

    /// Total number of slots in this pool.
    #[inline]
    pub const fn slot_count(&self) -> usize {
        self.layout.slot_count
    }

    /// Usable payload capacity of each slot in bytes.
    #[inline]
    pub const fn slot_capacity(&self) -> usize {
        self.layout.slot_capacity
    }

    /// `16 KB`-aligned byte stride between consecutive slots (exact length for Metal
    /// `MTLBuffer(bytesNoCopy:)`).
    #[inline]
    pub const fn slot_stride(&self) -> usize {
        self.layout.slot_stride
    }

    /// Full computed layout geometry of this pool.
    #[inline]
    pub const fn layout(&self) -> ShmPinnedPoolLayout {
        self.layout
    }

    /// Total mapped shared-memory segment length in bytes.
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.layout.total_bytes
    }

    /// Inspect the raw `(generation, pin_count)` state of `slot_index`, or `None` if out of range.
    ///
    /// A `pin_count` of `u32::MAX` indicates an exclusive write guard is currently active on that
    /// slot.
    #[inline]
    pub fn slot_state(&self, slot_index: usize) -> Option<(u32, u32)> {
        if slot_index >= self.layout.slot_count {
            return None;
        }

        let raw = self.slot_meta(slot_index).state.load(Ordering::Acquire);
        Some(unpack_slot_state(raw))
    }

    /// Return `true` if `slot_index` currently has one or more active read pins.
    #[inline]
    pub fn is_slot_pinned(&self, slot_index: usize) -> bool {
        matches!(self.slot_state(slot_index), Some((_, pins)) if pins > 0 && pins != WRITE_LOCKED)
    }

    /// Return `true` if `slot_index` is currently held by an active [`ShmPinnedWriteGuard`].
    #[inline]
    pub fn is_slot_write_locked(&self, slot_index: usize) -> bool {
        matches!(self.slot_state(slot_index), Some((_, WRITE_LOCKED)))
    }

    /// Count how many slots currently hold active read pins (`0 < pin_count < u32::MAX`).
    pub fn pinned_slot_count(&self) -> usize {
        let mut count = 0usize;

        for idx in 0..self.layout.slot_count {
            if self.is_slot_pinned(idx) {
                count += 1;
            }
        }

        count
    }

    /// Scan round-robin and acquire an exclusive lock-free [`ShmPinnedWriteGuard`] on the first
    /// slot with `pin_count == 0`, skipping any slot currently pinned by readers or locked by
    /// another writer.
    ///
    /// Returns `None` if every slot is currently pinned or write-locked. Performs zero heap
    /// allocations.
    pub fn try_acquire_write(&self) -> Option<ShmPinnedWriteGuard<'_>> {
        let slot_count = self.layout.slot_count;
        let cursor = &self.header().cursor.next_slot_cursor;
        let start_raw = cursor.fetch_add(1, Ordering::Relaxed);
        let start = (start_raw as usize) % slot_count;

        for offset in 0..slot_count {
            let idx = (start + offset) % slot_count;
            let meta = self.slot_meta(idx);
            let cur = meta.state.load(Ordering::Acquire);
            let (generation, pins) = unpack_slot_state(cur);

            if pins != 0 {
                continue;
            }

            let locked = pack_slot_state(generation, WRITE_LOCKED);
            if meta
                .state
                .compare_exchange(cur, locked, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                if offset > 0 {
                    // Advance the shared round-robin cursor past skipped pinned slots so the next
                    // writer targets `idx + 1` instead of immediately reusing `idx`.
                    let _ = cursor.compare_exchange(
                        start_raw.wrapping_add(1),
                        start_raw.wrapping_add((offset as u64) + 1),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }

                return Some(ShmPinnedWriteGuard {
                    pool: self,
                    slot_index: idx,
                    prev_generation: generation,
                    dirty: false,
                    committed: false,
                });
            }
        }

        None
    }

    /// Atomically verify that `ticket.slot_index` still holds `ticket.generation` (not overwritten
    /// or currently write-locked) and increment its `pin_count`, returning a zero-copy
    /// [`ShmPinnedReadGuard`].
    ///
    /// Returns `None` if `ticket` is out of range, stale/overwritten, or currently write-locked.
    /// Performs zero heap allocations.
    pub fn try_pin_read(&self, ticket: ShmPinnedTicket) -> Option<ShmPinnedReadGuard<'_>> {
        if ticket.slot_index >= self.layout.slot_count
            || ticket.generation == 0
            || ticket.payload_len > self.layout.slot_capacity
        {
            return None;
        }

        let meta = self.slot_meta(ticket.slot_index);
        let mut cur = meta.state.load(Ordering::Acquire);

        loop {
            let (generation, pins) = unpack_slot_state(cur);
            if generation != ticket.generation || pins >= MAX_PIN_COUNT {
                return None;
            }

            let next = pack_slot_state(generation, pins + 1);
            match meta
                .state
                .compare_exchange_weak(cur, next, Ordering::Acquire, Ordering::Acquire)
            {
                Ok(_) => {
                    return Some(ShmPinnedReadGuard {
                        pool: self,
                        slot_index: ticket.slot_index,
                        generation: ticket.generation,
                        payload_len: ticket.payload_len,
                    });
                }
                Err(observed) => {
                    std::hint::spin_loop();
                    cur = observed;
                }
            }
        }
    }

    fn init_header(&self) {
        let hdr = self.header();
        hdr.meta
            .version
            .store(SHM_PINNED_POOL_VERSION, Ordering::Relaxed);
        hdr.meta
            .slot_count
            .store(self.layout.slot_count as u32, Ordering::Relaxed);
        hdr.meta
            .slot_capacity
            .store(self.layout.slot_capacity as u64, Ordering::Relaxed);
        hdr.meta
            .slot_stride
            .store(self.layout.slot_stride as u64, Ordering::Relaxed);
        hdr.meta
            .data_offset
            .store(self.layout.data_offset as u64, Ordering::Relaxed);
        hdr.cursor.next_slot_cursor.store(0, Ordering::Relaxed);

        for idx in 0..self.layout.slot_count {
            let meta = self.slot_meta(idx);
            meta.state.store(pack_slot_state(0, 0), Ordering::Relaxed);
            meta.payload_len.store(0, Ordering::Relaxed);
        }

        hdr.meta
            .magic
            .store(SHM_PINNED_POOL_MAGIC, Ordering::Release);
    }

    fn validate_header(&self) -> Result<(), ShmError> {
        let hdr = self.header();

        if hdr.meta.magic.load(Ordering::Acquire) != SHM_PINNED_POOL_MAGIC {
            return Err(ShmError::CorruptHeader {
                message: "invalid ShmPinnedPool magic".into(),
            });
        }

        if hdr.meta.version.load(Ordering::Relaxed) != SHM_PINNED_POOL_VERSION {
            return Err(ShmError::CorruptHeader {
                message: "unsupported ShmPinnedPool version".into(),
            });
        }

        if hdr.meta.slot_count.load(Ordering::Relaxed) as usize != self.layout.slot_count
            || hdr.meta.slot_capacity.load(Ordering::Relaxed) as usize != self.layout.slot_capacity
            || hdr.meta.slot_stride.load(Ordering::Relaxed) as usize != self.layout.slot_stride
            || hdr.meta.data_offset.load(Ordering::Relaxed) as usize != self.layout.data_offset
        {
            return Err(ShmError::CorruptHeader {
                message: "ShmPinnedPool geometry mismatch".into(),
            });
        }

        Ok(())
    }

    #[inline]
    fn header(&self) -> &ShmPinnedPoolHeader {
        debug_assert!(self.region.byte_len() >= POOL_HEADER_BYTES);
        // SAFETY: `ShmRegion` is `16 KB`-aligned (`>= 64 B`) and spans `layout.total_bytes >= 128`.
        unsafe { &*self.region.raw_ptr().cast::<ShmPinnedPoolHeader>() }
    }

    #[inline]
    fn slot_meta(&self, slot_index: usize) -> &ShmPinnedSlotMeta {
        debug_assert!(slot_index < self.layout.slot_count);
        let offset = POOL_HEADER_BYTES + slot_index * SLOT_META_BYTES;
        // SAFETY: `offset + SLOT_META_BYTES <= layout.data_offset <= region.byte_len()`, and
        // `offset` is a multiple of 64 bytes on a 16 KB-aligned base pointer.
        unsafe {
            &*self
                .region
                .raw_ptr()
                .add(offset)
                .cast::<ShmPinnedSlotMeta>()
        }
    }

    #[inline]
    fn slot_data_ptr(&self, slot_index: usize) -> *mut u8 {
        debug_assert!(slot_index < self.layout.slot_count);
        let offset = self.layout.data_offset + slot_index * self.layout.slot_stride;
        // SAFETY: `offset + layout.slot_stride <= layout.total_bytes == region.byte_len()`.
        unsafe { self.region.raw_mut_ptr().add(offset) }
    }
}

impl fmt::Debug for ShmPinnedPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmPinnedPool")
            .field("name", &self.region.name())
            .field("slot_count", &self.layout.slot_count)
            .field("slot_capacity", &self.layout.slot_capacity)
            .field("slot_stride", &self.layout.slot_stride)
            .field("pinned_slots", &self.pinned_slot_count())
            .finish()
    }
}

/// Exclusive lock-free write guard for a single `16 KB`-aligned slot in [`ShmPinnedPool`].
///
/// Call [`Self::commit`] to atomically bump the slot generation and publish a [`ShmPinnedTicket`].
/// Dropping without calling [`Self::commit`] cleanly releases the write lock (and invalidates any
/// prior generation if the slot buffer was mutated before aborting).
pub struct ShmPinnedWriteGuard<'a> {
    pool: &'a ShmPinnedPool,
    slot_index: usize,
    prev_generation: u32,
    dirty: bool,
    committed: bool,
}

impl<'a> ShmPinnedWriteGuard<'a> {
    /// Zero-based slot index owned by this write guard.
    #[inline]
    pub const fn slot_index(&self) -> usize {
        self.slot_index
    }

    /// Maximum usable payload capacity in bytes for this slot.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.pool.layout.slot_capacity
    }

    /// Full `16 KB`-aligned slot stride in bytes.
    #[inline]
    pub const fn stride(&self) -> usize {
        self.pool.layout.slot_stride
    }

    /// `16 KB`-aligned read-only base pointer to this slot's shared memory.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.pool.slot_data_ptr(self.slot_index).cast_const()
    }

    /// `16 KB`-aligned mutable base pointer to this slot's shared memory.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.dirty = true;
        self.pool.slot_data_ptr(self.slot_index)
    }

    /// Mutably borrow the full usable payload buffer (`capacity()` bytes) for zero-copy writing.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.dirty = true;
        let ptr = self.pool.slot_data_ptr(self.slot_index);
        // SAFETY: This guard holds the exclusive `WRITE_LOCKED` state on `self.slot_index`,
        // guaranteeing zero concurrent readers or writers access this slot's payload.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.pool.layout.slot_capacity) }
    }

    /// Atomically bump this slot's generation, publish `payload_len` bytes with `Release`
    /// ordering, and release the write lock, returning a [`ShmPinnedTicket`].
    ///
    /// # Panics
    ///
    /// Panics if `payload_len > self.capacity()`. Use [`Self::try_commit`] for fallible bounds
    /// checking.
    #[inline]
    pub fn commit(self, payload_len: usize) -> ShmPinnedTicket {
        assert!(
            payload_len <= self.pool.layout.slot_capacity,
            "ShmPinnedWriteGuard::commit payload_len ({payload_len}) exceeds slot_capacity ({})",
            self.pool.layout.slot_capacity
        );

        self.commit_unchecked(payload_len)
    }

    /// Fallible variant of [`Self::commit`] returning [`ShmError::MessageTooLarge`] instead of
    /// panicking if `payload_len > self.capacity()`.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::MessageTooLarge`] if `payload_len > self.capacity()` (rolling back and
    /// releasing the write lock cleanly via `Drop`).
    #[inline]
    pub fn try_commit(self, payload_len: usize) -> Result<ShmPinnedTicket, ShmError> {
        if payload_len > self.pool.layout.slot_capacity {
            return Err(ShmError::MessageTooLarge {
                len: payload_len,
                capacity: self.pool.layout.slot_capacity,
            });
        }

        Ok(self.commit_unchecked(payload_len))
    }

    #[inline]
    fn commit_unchecked(mut self, payload_len: usize) -> ShmPinnedTicket {
        let new_gen = next_generation(self.prev_generation);
        let meta = self.pool.slot_meta(self.slot_index);

        meta.payload_len
            .store(payload_len as u64, Ordering::Relaxed);
        meta.state
            .store(pack_slot_state(new_gen, 0), Ordering::Release);
        self.committed = true;

        ShmPinnedTicket {
            slot_index: self.slot_index,
            generation: new_gen,
            payload_len,
        }
    }
}

impl fmt::Debug for ShmPinnedWriteGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmPinnedWriteGuard")
            .field("slot_index", &self.slot_index)
            .field("capacity", &self.capacity())
            .field("dirty", &self.dirty)
            .finish()
    }
}

impl Drop for ShmPinnedWriteGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.committed {
            return;
        }

        let meta = self.pool.slot_meta(self.slot_index);
        let restored_gen = if self.dirty && self.prev_generation != 0 {
            meta.payload_len.store(0, Ordering::Relaxed);
            next_generation(self.prev_generation)
        } else {
            self.prev_generation
        };

        meta.state
            .store(pack_slot_state(restored_gen, 0), Ordering::Release);
    }
}

/// Zero-copy generation-pinned read guard for a single `16 KB`-aligned slot in [`ShmPinnedPool`].
///
/// While alive, the slot's atomic `pin_count > 0` prevents any writer from overwriting the slot
/// across pool wraparound. Dropping atomically decrements `pin_count` with `Release` ordering.
pub struct ShmPinnedReadGuard<'a> {
    pool: &'a ShmPinnedPool,
    slot_index: usize,
    generation: u32,
    payload_len: usize,
}

impl<'a> ShmPinnedReadGuard<'a> {
    /// Zero-based slot index pinned by this read guard.
    #[inline]
    pub const fn slot_index(&self) -> usize {
        self.slot_index
    }

    /// Generation counter verified when pinning this slot.
    #[inline]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Committed payload length in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.payload_len
    }

    /// Return `true` if the committed payload has zero bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.payload_len == 0
    }

    /// Full `16 KB`-aligned slot stride in bytes (exact length for Metal `bytesNoCopy` mapping).
    #[inline]
    pub const fn slot_stride(&self) -> usize {
        self.pool.layout.slot_stride
    }

    /// Reconstruct the [`ShmPinnedTicket`] corresponding to this pinned view.
    #[inline]
    pub const fn ticket(&self) -> ShmPinnedTicket {
        ShmPinnedTicket {
            slot_index: self.slot_index,
            generation: self.generation,
            payload_len: self.payload_len,
        }
    }

    /// `16 KB`-aligned read-only base pointer to the pinned slot's shared memory.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.pool.slot_data_ptr(self.slot_index).cast_const()
    }

    /// Borrow the committed payload bytes strictly zero-copy while pinned.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let ptr = self.as_ptr();
        // SAFETY: `self` holds a live read pin (`pin_count >= 1`) established via `Acquire` CAS
        // against the writer's `Release` commit; no writer can mutate this slot until all read
        // guards drop, and `self.payload_len <= self.pool.layout.slot_capacity`.
        unsafe { std::slice::from_raw_parts(ptr, self.payload_len) }
    }
}

impl Deref for ShmPinnedReadGuard<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for ShmPinnedReadGuard<'_> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for ShmPinnedReadGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmPinnedReadGuard")
            .field("slot_index", &self.slot_index)
            .field("generation", &self.generation)
            .field("payload_len", &self.payload_len)
            .finish()
    }
}

impl Drop for ShmPinnedReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let meta = self.pool.slot_meta(self.slot_index);

        // Because `self` holds a read pin (`1 <= pin_count <= MAX_PIN_COUNT`), no writer can
        // modify the upper 32-bit `generation`, so `fetch_sub(1, Release)` safely decrements only
        // the lower 32-bit `pin_count` in a single atomic instruction.
        let prev = meta.state.fetch_sub(1, Ordering::Release);
        debug_assert_eq!(unpack_slot_state(prev).0, self.generation);
        debug_assert!(unpack_slot_state(prev).1 > 0 && unpack_slot_state(prev).1 != WRITE_LOCKED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static PINNED_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn unique_pool_name(prefix: &str) -> String {
        let seq = PINNED_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id() % 100_000;
        format!("{prefix}_{pid}_{seq}")
    }

    #[test]
    fn slots_are_16kb_aligned_and_drop_without_commit_restores_cleanly() {
        let name = unique_pool_name("cr31_pin");
        let pool = ShmPinnedPool::create(&name, 4, 4096).expect("create ShmPinnedPool");

        assert_eq!(pool.slot_count(), 4);
        assert_eq!(pool.slot_capacity(), 4096);
        assert_eq!(pool.slot_stride(), SHM_PINNED_PAGE_ALIGN);

        // Acquire and drop without touching buffer -> restores (0, 0).
        let w0 = pool.try_acquire_write().expect("acquire slot 0");
        let idx0 = w0.slot_index();
        assert_eq!(w0.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
        assert!(pool.is_slot_write_locked(idx0));
        drop(w0);
        assert!(!pool.is_slot_write_locked(idx0));
        assert_eq!(pool.slot_state(idx0), Some((0, 0)));

        // Commit on a slot, then acquire and abort after mutating -> old ticket invalidated, slot unlocked.
        let mut w1 = pool.try_acquire_write().expect("acquire slot");
        w1.as_mut_slice()[..4].copy_from_slice(b"good");
        let t1 = w1.commit(4);
        assert_eq!(t1.generation, 1);

        let r1 = pool.try_pin_read(t1).expect("pin t1");
        assert_eq!(r1.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
        assert_eq!(r1.as_slice(), b"good");
        drop(r1);

        // Open peer view over the same segment.
        let peer = ShmPinnedPool::open(&name, 4, 4096).expect("open peer pool");
        let r_peer = peer.try_pin_read(t1).expect("peer pin t1");
        assert_eq!(r_peer.as_slice(), b"good");
        assert_eq!(pool.pinned_slot_count(), 1);
        drop(r_peer);
        assert_eq!(pool.pinned_slot_count(), 0);
    }

    #[test]
    fn wraparound_skips_pinned_slots_and_invalidates_stale_tickets() {
        let name = unique_pool_name("cr31_wrap");
        let pool = ShmPinnedPool::create(&name, 3, 2048).expect("create 3-slot pool");

        let mut w0 = pool.try_acquire_write().expect("w0");
        w0.as_mut_slice()[..8].copy_from_slice(b"PINNED00");
        let t0 = w0.commit(8);

        let mut w1 = pool.try_acquire_write().expect("w1");
        w1.as_mut_slice()[..8].copy_from_slice(b"SLOT_1_A");
        let t1 = w1.commit(8);

        let mut w2 = pool.try_acquire_write().expect("w2");
        w2.as_mut_slice()[..8].copy_from_slice(b"SLOT_2_A");
        let t2 = w2.commit(8);

        // Pin t0 (simulating in-flight Metal GPU buffer).
        let gpu_pin = pool.try_pin_read(t0).expect("pin t0");
        assert_eq!(pool.pinned_slot_count(), 1);

        // Perform 6 more writes forcing multiple wraparounds; slot t0 must NEVER be reused.
        for iter in 0..6u8 {
            let mut wg = pool.try_acquire_write().expect("acquire unpinned slot");
            assert_ne!(wg.slot_index(), t0.slot_index);
            wg.as_mut_slice()[..8].fill(0xA0 + iter);
            let _ = wg.commit(8);
        }

        // Pinned slot is bit-for-bit untouched; overwritten t1 and t2 are stale (`None`).
        assert_eq!(gpu_pin.as_slice(), b"PINNED00");
        assert!(pool.try_pin_read(t1).is_none());
        assert!(pool.try_pin_read(t2).is_none());

        // Pin remaining slots too -> pool exhausted, `try_acquire_write` returns `None`.
        let wa = pool.try_acquire_write().expect("wa");
        let ta = wa.commit(0);
        let wb = pool.try_acquire_write().expect("wb");
        let tb = wb.commit(0);

        let pa = pool.try_pin_read(ta).expect("pin ta");
        let pb = pool.try_pin_read(tb).expect("pin tb");
        assert_eq!(pool.pinned_slot_count(), 3);
        assert!(pool.try_acquire_write().is_none());

        drop(pa);
        assert!(pool.try_acquire_write().is_some());
        drop(pb);
        drop(gpu_pin);
    }

    #[test]
    fn try_commit_rejects_oversize_and_generation_skips_zero_on_wraparound() {
        assert_eq!(next_generation(0), 1);
        assert_eq!(next_generation(u32::MAX - 1), u32::MAX);
        assert_eq!(next_generation(u32::MAX), 1);

        let name = unique_pool_name("cr31_ovf");
        let pool = ShmPinnedPool::create(&name, 1, 1024).expect("create 1-slot pool");

        let wg = pool.try_acquire_write().expect("acquire slot");
        let err = wg
            .try_commit(2048)
            .expect_err("oversize payload must return MessageTooLarge");
        assert!(matches!(
            err,
            ShmError::MessageTooLarge {
                len: 2048,
                capacity: 1024
            }
        ));

        // Slot must be unlocked cleanly after failed `try_commit`.
        assert!(!pool.is_slot_write_locked(0));
        let wg2 = pool
            .try_acquire_write()
            .expect("reacquire after failed commit");
        let t = wg2.try_commit(512).expect("valid try_commit");
        assert_eq!(t.payload_len, 512);
    }
}
