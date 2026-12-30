//! Lock-free `SharedArrayBuffer`-compatible Web Worker dispatch protocol and [`ParallelBackend`]
//! adapter for `wasm32` browsers (strictly `#![forbid(unsafe_code)]`, `no_std + alloc`).
//!
//! Designed for the in-browser WASM Silicon Playground where a coordinator thread shares a
//! `WebAssembly.Memory({ shared: true })` (`SharedArrayBuffer`) with persistent Web Workers:
//! - [`WasmSharedRingHeader`] and [`WasmWorkerTaskSlot`] use cache-line-aligned (`64`-byte),
//!   ABI-stable `AtomicU32` layouts directly inspectable from JavaScript via `Int32Array` and
//!   `Atomics.wait` / `Atomics.notify` (see the `WASM_HDR_IDX_*` and `WASM_SLOT_IDX_*` index
//!   constants).
//! - [`WasmWorkerDriver`] abstracts the host wake/yield/execution bridge so JS/`wasm-bindgen`
//!   Web Worker pools, native scoped OS thread test harnesses, and single-threaded non-COOP/COEP
//!   fallbacks ([`InlineWasmDriver`]) all drive the exact same lock-free `AtomicU32` protocol.
//! - [`WasmWorkerBackend`] implements [`ParallelBackend`], honoring `LANE_ALIGN`-byte-aligned
//!   [`MemStack`] fission, cooperative cancellation, and zero steady-state heap allocations.
#![forbid(unsafe_code)]

use crate::coprocessor::KernelPreference;
use crate::exec::{Executor, ParallelBackend};
use crate::scratch::LANE_ALIGN;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use dyn_stack::MemStack;

/// Magic identifier written into [`WasmSharedRingHeader`] (`"CWW1"` in big-endian ASCII).
pub const WASM_WORKER_RING_MAGIC: u32 = 0x4357_5731;

/// ABI wire version of [`WasmSharedRingHeader`] and [`WasmWorkerTaskSlot`].
pub const WASM_WORKER_RING_VERSION: u32 = 1;

/// Cache-line isolation boundary (`64` bytes) separating contended atomics in shared linear memory.
pub const WASM_WORKER_CACHELINE_BYTES: usize = 64;

/// Task slot state: slot has no published work.
pub const WASM_SLOT_EMPTY: u32 = 0;

/// Task slot state: range `[start, end)` is published and ready for any worker to claim.
pub const WASM_SLOT_READY: u32 = 1;

/// Task slot state: claimed by a worker lane and currently executing.
pub const WASM_SLOT_CLAIMED: u32 = 2;

/// Task slot state: execution completed for the current dispatch epoch.
pub const WASM_SLOT_DONE: u32 = 3;

/// Sentinel worker ID stored in [`WasmWorkerTaskSlot::claimed_by`] while unclaimed.
pub const WASM_UNCLAIMED_WORKER: u32 = u32::MAX;

/// `Int32Array` element index of `magic` in [`WasmSharedRingHeader`] (`0`).
pub const WASM_HDR_IDX_MAGIC: usize = 0;

/// `Int32Array` element index of `version` in [`WasmSharedRingHeader`] (`1`).
pub const WASM_HDR_IDX_VERSION: usize = 1;

/// `Int32Array` element index of `worker_count` in [`WasmSharedRingHeader`] (`2`).
pub const WASM_HDR_IDX_WORKER_COUNT: usize = 2;

/// `Int32Array` element index of `slot_capacity` in [`WasmSharedRingHeader`] (`3`).
pub const WASM_HDR_IDX_SLOT_CAPACITY: usize = 3;

/// `Int32Array` element index of `head` (consumer claim cursor) in [`WasmSharedRingHeader`] (`16`).
pub const WASM_HDR_IDX_HEAD: usize = 16;

/// `Int32Array` element index of `tail` (producer publish cursor) in [`WasmSharedRingHeader`] (`32`).
pub const WASM_HDR_IDX_TAIL: usize = 32;

/// `Int32Array` element index of `epoch` (`Atomics.wait`/`Atomics.notify` futex word) (`33`).
pub const WASM_HDR_IDX_EPOCH: usize = 33;

/// `Int32Array` element index of `cancel_flag` in [`WasmSharedRingHeader`] (`34`).
pub const WASM_HDR_IDX_CANCEL_FLAG: usize = 34;

/// `Int32Array` element index of `active_workers` in [`WasmSharedRingHeader`] (`48`).
pub const WASM_HDR_IDX_ACTIVE_WORKERS: usize = 48;

/// `Int32Array` element index of `completed_tasks` in [`WasmSharedRingHeader`] (`49`).
pub const WASM_HDR_IDX_COMPLETED_TASKS: usize = 49;

/// `Int32Array` element index of `total_tasks` in [`WasmSharedRingHeader`] (`50`).
pub const WASM_HDR_IDX_TOTAL_TASKS: usize = 50;

/// `Int32Array` element index of `state` within a [`WasmWorkerTaskSlot`] (`0`).
pub const WASM_SLOT_IDX_STATE: usize = 0;

/// `Int32Array` element index of `start` within a [`WasmWorkerTaskSlot`] (`1`).
pub const WASM_SLOT_IDX_START: usize = 1;

/// `Int32Array` element index of `end` within a [`WasmWorkerTaskSlot`] (`2`).
pub const WASM_SLOT_IDX_END: usize = 2;

/// `Int32Array` element index of `grain` within a [`WasmWorkerTaskSlot`] (`3`).
pub const WASM_SLOT_IDX_GRAIN: usize = 3;

/// `Int32Array` element index of `claimed_by` within a [`WasmWorkerTaskSlot`] (`4`).
pub const WASM_SLOT_IDX_CLAIMED_BY: usize = 4;

/// `Int32Array` element index of `epoch` within a [`WasmWorkerTaskSlot`] (`5`).
pub const WASM_SLOT_IDX_EPOCH: usize = 5;

/// `Int32Array` element index of `next_item` within a [`WasmWorkerTaskSlot`] (`6`).
pub const WASM_SLOT_IDX_NEXT_ITEM: usize = 6;

/// Maximum lane count handled completely on the stack without falling back to `Vec`.
const MAX_INLINE_LANES: usize = 64;

/// Minimum number of pre-allocated task slots per ring.
const MIN_SLOT_CAPACITY: usize = 64;

/// ABI-stable `SharedArrayBuffer` control header (`256` bytes = four `64`-byte cache lines).
///
/// Every atomic field is a `u32` (`AtomicU32`) placed at a fixed `Int32Array` offset so browser
/// JavaScript Web Workers can wait on `epoch` via `Atomics.wait(i32View, WASM_HDR_IDX_EPOCH, prev)`
/// while the coordinator publishes tasks and calls `Atomics.notify`.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct WasmSharedRingHeader {
    // --- Cache line 0 (bytes 0..64, Int32Array[0..16]): immutable / init metadata ---
    /// Magic value ([`WASM_WORKER_RING_MAGIC`]) published with `Release` once initialized.
    pub magic: AtomicU32,
    /// Protocol version ([`WASM_WORKER_RING_VERSION`]).
    pub version: AtomicU32,
    /// Total worker lanes configured for this ring (`>= 1`).
    pub worker_count: AtomicU32,
    /// Number of [`WasmWorkerTaskSlot`] entries in the associated slot ring.
    pub slot_capacity: AtomicU32,
    _pad0: [u32; 12],

    // --- Cache line 1 (bytes 64..128, Int32Array[16..32]): consumer claim cursor ---
    /// Monotonic index of the next unclaimed task slot in the current dispatch (`0..tail`).
    pub head: AtomicU32,
    _pad1: [u32; 15],

    // --- Cache line 2 (bytes 128..192, Int32Array[32..48]): producer publish & wakeup ---
    /// Number of task slots published for the current dispatch (`<= slot_capacity`).
    pub tail: AtomicU32,
    /// Monotonically incremented dispatch epoch used with `Atomics.wait` / `Atomics.notify`.
    pub epoch: AtomicU32,
    /// Cooperative cancellation flag (`0` = running, non-zero = cancelled).
    pub cancel_flag: AtomicU32,
    _pad2: [u32; 13],

    // --- Cache line 3 (bytes 192..256, Int32Array[48..64]): live worker completion state ---
    /// Number of workers currently executing inside this dispatch epoch.
    pub active_workers: AtomicU32,
    /// Number of published task slots completed during the current dispatch epoch.
    pub completed_tasks: AtomicU32,
    /// Target number of task slots expected to complete in the current dispatch epoch.
    pub total_tasks: AtomicU32,
    _pad3: [u32; 13],
}

const _: () = assert!(core::mem::size_of::<WasmSharedRingHeader>() == 256);
const _: () = assert!(core::mem::align_of::<WasmSharedRingHeader>() == WASM_WORKER_CACHELINE_BYTES);
const _: () = assert!(core::mem::offset_of!(WasmSharedRingHeader, magic) == WASM_HDR_IDX_MAGIC * 4);
const _: () =
    assert!(core::mem::offset_of!(WasmSharedRingHeader, version) == WASM_HDR_IDX_VERSION * 4);
const _: () = assert!(
    core::mem::offset_of!(WasmSharedRingHeader, worker_count) == WASM_HDR_IDX_WORKER_COUNT * 4
);
const _: () = assert!(
    core::mem::offset_of!(WasmSharedRingHeader, slot_capacity) == WASM_HDR_IDX_SLOT_CAPACITY * 4
);
const _: () = assert!(core::mem::offset_of!(WasmSharedRingHeader, head) == WASM_HDR_IDX_HEAD * 4);
const _: () = assert!(core::mem::offset_of!(WasmSharedRingHeader, tail) == WASM_HDR_IDX_TAIL * 4);
const _: () = assert!(core::mem::offset_of!(WasmSharedRingHeader, epoch) == WASM_HDR_IDX_EPOCH * 4);
const _: () = assert!(
    core::mem::offset_of!(WasmSharedRingHeader, cancel_flag) == WASM_HDR_IDX_CANCEL_FLAG * 4
);
const _: () = assert!(
    core::mem::offset_of!(WasmSharedRingHeader, active_workers) == WASM_HDR_IDX_ACTIVE_WORKERS * 4
);
const _: () = assert!(
    core::mem::offset_of!(WasmSharedRingHeader, completed_tasks)
        == WASM_HDR_IDX_COMPLETED_TASKS * 4
);
const _: () = assert!(
    core::mem::offset_of!(WasmSharedRingHeader, total_tasks) == WASM_HDR_IDX_TOTAL_TASKS * 4
);

impl WasmSharedRingHeader {
    /// Construct an initialized [`WasmSharedRingHeader`] for `worker_count` lanes and
    /// `slot_capacity` task slots.
    pub const fn new(worker_count: u32, slot_capacity: u32) -> Self {
        let workers = if worker_count == 0 { 1 } else { worker_count };
        let slots = if slot_capacity == 0 { 1 } else { slot_capacity };

        Self {
            magic: AtomicU32::new(WASM_WORKER_RING_MAGIC),
            version: AtomicU32::new(WASM_WORKER_RING_VERSION),
            worker_count: AtomicU32::new(workers),
            slot_capacity: AtomicU32::new(slots),
            _pad0: [0; 12],
            head: AtomicU32::new(0),
            _pad1: [0; 15],
            tail: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            cancel_flag: AtomicU32::new(0),
            _pad2: [0; 13],
            active_workers: AtomicU32::new(0),
            completed_tasks: AtomicU32::new(0),
            total_tasks: AtomicU32::new(0),
            _pad3: [0; 13],
        }
    }

    /// Re-initialize an existing header in shared memory and publish [`WASM_WORKER_RING_MAGIC`]
    /// with `Release` ordering.
    pub fn init(&self, worker_count: u32, slot_capacity: u32) {
        self.version
            .store(WASM_WORKER_RING_VERSION, Ordering::Relaxed);
        self.worker_count
            .store(worker_count.max(1), Ordering::Relaxed);
        self.slot_capacity
            .store(slot_capacity.max(1), Ordering::Relaxed);
        self.head.store(0, Ordering::Relaxed);
        self.tail.store(0, Ordering::Relaxed);
        self.epoch.store(0, Ordering::Relaxed);
        self.cancel_flag.store(0, Ordering::Relaxed);
        self.active_workers.store(0, Ordering::Relaxed);
        self.completed_tasks.store(0, Ordering::Relaxed);
        self.total_tasks.store(0, Ordering::Relaxed);
        self.magic.store(WASM_WORKER_RING_MAGIC, Ordering::Release);
    }

    /// Return `true` if `magic` and `version` match the expected ABI constants.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.magic.load(Ordering::Acquire) == WASM_WORKER_RING_MAGIC
            && self.version.load(Ordering::Relaxed) == WASM_WORKER_RING_VERSION
    }

    /// Configured worker count (`>= 1`).
    #[inline]
    pub fn worker_count(&self) -> u32 {
        self.worker_count.load(Ordering::Relaxed)
    }

    /// Configured slot ring capacity (`>= 1`).
    #[inline]
    pub fn slot_capacity(&self) -> u32 {
        self.slot_capacity.load(Ordering::Relaxed)
    }

    /// Current consumer claim cursor (`head`).
    #[inline]
    pub fn head(&self, order: Ordering) -> u32 {
        self.head.load(order)
    }

    /// Current producer published task count (`tail`).
    #[inline]
    pub fn tail(&self, order: Ordering) -> u32 {
        self.tail.load(order)
    }

    /// Current dispatch epoch (`Atomics.wait`/`Atomics.notify` target).
    #[inline]
    pub fn epoch(&self, order: Ordering) -> u32 {
        self.epoch.load(order)
    }

    /// Return `true` if cooperative cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire) != 0
    }

    /// Request cooperative cancellation across all participating workers.
    #[inline]
    pub fn request_cancel(&self) {
        self.cancel_flag.store(1, Ordering::Release);
    }

    /// Clear cooperative cancellation so subsequent dispatches run normally.
    #[inline]
    pub fn clear_cancel(&self) {
        self.cancel_flag.store(0, Ordering::Release);
    }

    /// Count of workers currently executing inside an active dispatch.
    #[inline]
    pub fn active_workers(&self, order: Ordering) -> u32 {
        self.active_workers.load(order)
    }

    /// Record a worker entering an active dispatch epoch, returning the new active count.
    #[inline]
    pub fn worker_enter(&self) -> u32 {
        self.active_workers
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1)
    }

    /// Record a worker leaving an active dispatch epoch, returning the remaining active count.
    #[inline]
    pub fn worker_exit(&self) -> u32 {
        self.active_workers
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1)
    }

    /// Number of completed task slots in the current dispatch epoch.
    #[inline]
    pub fn completed_tasks(&self, order: Ordering) -> u32 {
        self.completed_tasks.load(order)
    }

    /// Total published task slots expected in the current dispatch epoch.
    #[inline]
    pub fn total_tasks(&self, order: Ordering) -> u32 {
        self.total_tasks.load(order)
    }

    /// Begin a new dispatch epoch covering `task_count` published slots, returning the new epoch.
    ///
    /// Resets `head`, `completed_tasks`, `tail`, and `total_tasks` before bumping `epoch` with
    /// `Release` ordering so workers waking on `epoch` observe all published task slots.
    pub fn begin_dispatch(&self, task_count: u32) -> u32 {
        self.head.store(0, Ordering::Relaxed);
        self.completed_tasks.store(0, Ordering::Relaxed);
        self.total_tasks.store(task_count, Ordering::Relaxed);
        self.tail.store(task_count, Ordering::Release);

        self.epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
    }

    /// Lock-free claim of the next unclaimed slot index in `0..tail`, returning `None` once all
    /// published slots have been claimed.
    #[inline]
    pub fn try_claim_slot_index(&self) -> Option<u32> {
        let limit = self.tail.load(Ordering::Acquire);
        let mut cur = self.head.load(Ordering::Relaxed);

        loop {
            if cur >= limit {
                return None;
            }

            match self
                .head
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(claimed) => return Some(claimed),
                Err(observed) => cur = observed,
            }
        }
    }

    /// Increment `completed_tasks` by `count`, returning the new completed count.
    #[inline]
    pub fn record_completed(&self, count: u32) -> u32 {
        self.completed_tasks
            .fetch_add(count, Ordering::AcqRel)
            .wrapping_add(count)
    }
}

/// Single cache-line-isolated (`64`-byte) task descriptor slot inside a `SharedArrayBuffer` ring.
///
/// Describes a contiguous index range `[start, end)` with chunk granularity `grain` and atomic
/// lifecycle state transitions (`EMPTY -> READY -> CLAIMED -> DONE`).
#[repr(C, align(64))]
#[derive(Debug)]
pub struct WasmWorkerTaskSlot {
    /// Lifecycle state (`WASM_SLOT_EMPTY`, `WASM_SLOT_READY`, `WASM_SLOT_CLAIMED`, `WASM_SLOT_DONE`).
    pub state: AtomicU32,
    /// Inclusive start index of this slot's task range (`[start, end)`).
    pub start: AtomicU32,
    /// Exclusive end index of this slot's task range (`[start, end)`).
    pub end: AtomicU32,
    /// Advisory grain size (`>= 1`) for inner work processing.
    pub grain: AtomicU32,
    /// Worker lane identifier that claimed this slot ([`WASM_UNCLAIMED_WORKER`] while unclaimed).
    pub claimed_by: AtomicU32,
    /// Dispatch epoch number this slot belongs to.
    pub epoch: AtomicU32,
    /// Dynamic sub-range cursor initialized to `start` for cooperative stealing or progress probes.
    pub next_item: AtomicU32,
    _pad: [u32; 9],
}

const _: () = assert!(core::mem::size_of::<WasmWorkerTaskSlot>() == WASM_WORKER_CACHELINE_BYTES);
const _: () = assert!(core::mem::align_of::<WasmWorkerTaskSlot>() == WASM_WORKER_CACHELINE_BYTES);
const _: () = assert!(core::mem::offset_of!(WasmWorkerTaskSlot, state) == WASM_SLOT_IDX_STATE * 4);
const _: () = assert!(core::mem::offset_of!(WasmWorkerTaskSlot, start) == WASM_SLOT_IDX_START * 4);
const _: () = assert!(core::mem::offset_of!(WasmWorkerTaskSlot, end) == WASM_SLOT_IDX_END * 4);
const _: () = assert!(core::mem::offset_of!(WasmWorkerTaskSlot, grain) == WASM_SLOT_IDX_GRAIN * 4);
const _: () =
    assert!(core::mem::offset_of!(WasmWorkerTaskSlot, claimed_by) == WASM_SLOT_IDX_CLAIMED_BY * 4);
const _: () = assert!(core::mem::offset_of!(WasmWorkerTaskSlot, epoch) == WASM_SLOT_IDX_EPOCH * 4);
const _: () =
    assert!(core::mem::offset_of!(WasmWorkerTaskSlot, next_item) == WASM_SLOT_IDX_NEXT_ITEM * 4);

impl Default for WasmWorkerTaskSlot {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WasmWorkerTaskSlot {
    /// Construct an empty task slot ready for publication.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(WASM_SLOT_EMPTY),
            start: AtomicU32::new(0),
            end: AtomicU32::new(0),
            grain: AtomicU32::new(1),
            claimed_by: AtomicU32::new(WASM_UNCLAIMED_WORKER),
            epoch: AtomicU32::new(0),
            next_item: AtomicU32::new(0),
            _pad: [0; 9],
        }
    }

    /// Publish range `[start, end)` with `grain` for `epoch`, transitioning `state` to
    /// [`WASM_SLOT_READY`] with `Release` ordering.
    #[inline]
    pub fn publish(&self, epoch: u32, start: u32, end: u32, grain: u32) {
        self.start.store(start, Ordering::Relaxed);
        self.end.store(end, Ordering::Relaxed);
        self.grain.store(grain.max(1), Ordering::Relaxed);
        self.claimed_by
            .store(WASM_UNCLAIMED_WORKER, Ordering::Relaxed);
        self.epoch.store(epoch, Ordering::Relaxed);
        self.next_item.store(start, Ordering::Relaxed);
        self.state.store(WASM_SLOT_READY, Ordering::Release);
    }

    /// Attempt to atomically transition this slot from [`WASM_SLOT_READY`] to
    /// [`WASM_SLOT_CLAIMED`] for `worker_id`, returning `(start, end, grain)` on success.
    #[inline]
    pub fn try_claim(&self, worker_id: u32) -> Option<(u32, u32, u32)> {
        self.state
            .compare_exchange(
                WASM_SLOT_READY,
                WASM_SLOT_CLAIMED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .ok()?;

        self.claimed_by.store(worker_id, Ordering::Relaxed);

        let start = self.start.load(Ordering::Relaxed);
        let end = self.end.load(Ordering::Relaxed);
        let grain = self.grain.load(Ordering::Relaxed);

        Some((start, end, grain))
    }

    /// Mark this slot complete ([`WASM_SLOT_DONE`]) with `Release` ordering.
    #[inline]
    pub fn mark_done(&self) {
        self.state.store(WASM_SLOT_DONE, Ordering::Release);
    }

    /// Reset this slot back to [`WASM_SLOT_EMPTY`].
    #[inline]
    pub fn reset(&self) {
        self.state.store(WASM_SLOT_EMPTY, Ordering::Release);
    }

    /// Load the current slot lifecycle state.
    #[inline]
    pub fn state(&self, order: Ordering) -> u32 {
        self.state.load(order)
    }

    /// Load the published `[start, end)` range.
    #[inline]
    pub fn range(&self) -> (u32, u32) {
        (
            self.start.load(Ordering::Relaxed),
            self.end.load(Ordering::Relaxed),
        )
    }

    /// Load the configured grain size (`>= 1`).
    #[inline]
    pub fn grain(&self) -> u32 {
        self.grain.load(Ordering::Relaxed)
    }

    /// Worker ID that claimed this slot (or [`WASM_UNCLAIMED_WORKER`] if unclaimed).
    #[inline]
    pub fn claimed_by(&self) -> u32 {
        self.claimed_by.load(Ordering::Relaxed)
    }
}

/// Pre-allocated lock-free task ring pairing a [`WasmSharedRingHeader`] with fixed
/// [`WasmWorkerTaskSlot`] storage so steady-state dispatches perform zero heap allocations.
#[derive(Debug)]
pub struct WasmWorkerRing {
    header: WasmSharedRingHeader,
    slots: Box<[WasmWorkerTaskSlot]>,
    in_use: AtomicBool,
}

impl WasmWorkerRing {
    /// Allocate a [`WasmWorkerRing`] sized for `worker_count` lanes and `slot_capacity` slots.
    pub fn new(worker_count: usize, slot_capacity: usize) -> Self {
        let workers = worker_count.clamp(1, u32::MAX as usize);
        let cap = slot_capacity.clamp(1, u32::MAX as usize);

        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(WasmWorkerTaskSlot::new());
        }

        Self {
            header: WasmSharedRingHeader::new(workers as u32, cap as u32),
            slots: slots.into_boxed_slice(),
            in_use: AtomicBool::new(false),
        }
    }

    /// Borrow the ABI-stable [`WasmSharedRingHeader`].
    #[inline]
    pub fn header(&self) -> &WasmSharedRingHeader {
        &self.header
    }

    /// Borrow the pre-allocated [`WasmWorkerTaskSlot`] slice.
    #[inline]
    pub fn slots(&self) -> &[WasmWorkerTaskSlot] {
        &self.slots
    }

    /// Partition `0..total_items` across at most `chunk_count.min(self.slots.len())` task slots
    /// and advance `epoch` to publish the batch to all workers with zero heap allocations.
    ///
    /// Returns `(new_epoch, published_slots)`.
    pub fn publish_range(&self, total_items: usize, chunk_count: usize) -> (u32, usize) {
        if total_items == 0 {
            let epoch = self.header.begin_dispatch(0);
            return (epoch, 0);
        }

        let max_items = total_items.min(u32::MAX as usize);
        let slots_to_use = chunk_count.clamp(1, self.slots.len()).min(max_items);
        let next_epoch = self.header.epoch(Ordering::Relaxed).wrapping_add(1);

        let base = max_items / slots_to_use;
        let rem = max_items % slots_to_use;
        let mut cursor = 0usize;

        for idx in 0..slots_to_use {
            let len = base + usize::from(idx < rem);
            let start = cursor as u32;
            let end = (cursor + len) as u32;

            self.slots[idx].publish(next_epoch, start, end, (len as u32).max(1));
            cursor += len;
        }

        let epoch = self.header.begin_dispatch(slots_to_use as u32);
        (epoch, slots_to_use)
    }

    /// Lock-free claim of the next ready slot for `worker_id`, returning
    /// `(slot_index, start, end, grain)`.
    #[inline]
    pub fn claim_next_slot(&self, worker_id: u32) -> Option<(usize, usize, usize, usize)> {
        loop {
            let slot_idx = self.header.try_claim_slot_index()? as usize;
            if slot_idx >= self.slots.len() {
                return None;
            }

            if let Some((start, end, grain)) = self.slots[slot_idx].try_claim(worker_id) {
                return Some((slot_idx, start as usize, end as usize, grain as usize));
            }
        }
    }

    /// Mark `slot_index` complete and advance `header.completed_tasks`.
    #[inline]
    pub fn complete_slot(&self, slot_index: usize) -> u32 {
        if let Some(slot) = self.slots.get(slot_index) {
            slot.mark_done();
        }

        self.header.record_completed(1)
    }

    /// Return `true` when every published task in the current dispatch epoch has completed.
    #[inline]
    pub fn is_dispatch_complete(&self) -> bool {
        self.header.completed_tasks(Ordering::Acquire) >= self.header.total_tasks(Ordering::Acquire)
    }

    #[inline]
    fn try_acquire_dispatch(&self) -> Option<RingDispatchGuard<'_>> {
        self.in_use
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;

        Some(RingDispatchGuard { ring: self })
    }
}

struct RingDispatchGuard<'a> {
    ring: &'a WasmWorkerRing,
}

impl Drop for RingDispatchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.ring.in_use.store(false, Ordering::Release);
    }
}

struct ActiveWorkerGuard<'a> {
    header: &'a WasmSharedRingHeader,
    active_depth: &'a AtomicUsize,
}

impl<'a> ActiveWorkerGuard<'a> {
    #[inline]
    fn enter(header: &'a WasmSharedRingHeader, active_depth: &'a AtomicUsize) -> Self {
        header.worker_enter();
        active_depth.fetch_add(1, Ordering::AcqRel);

        Self {
            header,
            active_depth,
        }
    }
}

impl Drop for ActiveWorkerGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.active_depth.fetch_sub(1, Ordering::AcqRel);
        self.header.worker_exit();
    }
}

/// Host bridge connecting [`WasmWorkerBackend`] to browser Web Workers (`SharedArrayBuffer` +
/// `Atomics.wait`/`Atomics.notify`), native scoped OS threads, or a single-threaded fallback.
pub trait WasmWorkerDriver: Send + Sync + fmt::Debug {
    /// Total execution lanes provided by this driver (`>= 1`, including coordinator lane `0`).
    fn worker_count(&self) -> usize;

    /// Wake sleeping workers waiting on `header.epoch` (e.g. `Atomics.notify` in JS).
    fn wake_workers(&self, header: &WasmSharedRingHeader);

    /// Cooperatively yield the coordinator/main thread while workers complete in-flight tasks
    /// (browser main threads cannot block with `Atomics.wait`).
    fn yield_main_thread(&self);

    /// Run `worker_fn(lane_id, lane_stack)` across `lane_bytes.len()` parallel lanes, slicing
    /// `stack_buf` into disjoint `LANE_ALIGN`-aligned byte ranges of lengths `lane_bytes[0..]`,
    /// and blocking until every lane has finished.
    ///
    /// Each `lane_bytes[k]` is guaranteed to be a multiple of [`LANE_ALIGN`] (possibly `0` when
    /// the caller supplied no scratch storage), and `lane_bytes.iter().sum::<usize>() <= stack_buf.len()`.
    fn run_on_workers(
        &self,
        header: &WasmSharedRingHeader,
        stack_buf: &mut [MaybeUninit<u8>],
        lane_bytes: &[usize],
        worker_fn: &(dyn Fn(usize, &mut MemStack) + Sync),
    );

    /// Execute two disjoint `Send` closures (`left`, `right`) potentially in parallel across two
    /// worker lanes with disjoint `LANE_ALIGN`-aligned sub-stacks.
    ///
    /// Defaults to serial execution on the calling thread; multi-threaded / Web Worker hosts
    /// should override this to run `right` on a worker lane concurrently with `left`.
    fn join_on_workers(
        &self,
        header: &WasmSharedRingHeader,
        left_stack: &mut MemStack,
        right_stack: &mut MemStack,
        left: &mut (dyn FnMut(&mut MemStack) + Send),
        right: &mut (dyn FnMut(&mut MemStack) + Send),
    ) {
        let _ = header;
        left(left_stack);
        right(right_stack);
    }
}

/// Zero-dependency single-threaded [`WasmWorkerDriver`] fallback for non-COOP/COEP browser tabs
/// or `no_std` unit tests that still exercise the exact [`WasmSharedRingHeader`] and
/// [`WasmWorkerTaskSlot`] state machine.
#[derive(Debug)]
pub struct InlineWasmDriver {
    lanes: usize,
    wake_count: AtomicU32,
    yield_count: AtomicU32,
}

impl InlineWasmDriver {
    /// Construct an inline driver simulating `lanes` (`>= 1`) worker lanes sequentially.
    #[inline]
    pub const fn new(lanes: usize) -> Self {
        Self {
            lanes: if lanes == 0 { 1 } else { lanes },
            wake_count: AtomicU32::new(0),
            yield_count: AtomicU32::new(0),
        }
    }

    /// Number of [`WasmWorkerDriver::wake_workers`] calls observed.
    #[inline]
    pub fn wake_count(&self) -> u32 {
        self.wake_count.load(Ordering::Relaxed)
    }

    /// Number of [`WasmWorkerDriver::yield_main_thread`] calls observed.
    #[inline]
    pub fn yield_count(&self) -> u32 {
        self.yield_count.load(Ordering::Relaxed)
    }
}

impl WasmWorkerDriver for InlineWasmDriver {
    #[inline]
    fn worker_count(&self) -> usize {
        self.lanes
    }

    #[inline]
    fn wake_workers(&self, _header: &WasmSharedRingHeader) {
        self.wake_count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn yield_main_thread(&self) {
        self.yield_count.fetch_add(1, Ordering::Relaxed);
        core::hint::spin_loop();
    }

    fn run_on_workers(
        &self,
        _header: &WasmSharedRingHeader,
        stack_buf: &mut [MaybeUninit<u8>],
        lane_bytes: &[usize],
        worker_fn: &(dyn Fn(usize, &mut MemStack) + Sync),
    ) {
        let mut rest = stack_buf;

        for (lane_id, &bytes) in lane_bytes.iter().enumerate() {
            let (chunk, tail) = rest.split_at_mut(bytes);
            rest = tail;
            worker_fn(lane_id, MemStack::new(chunk));
        }
    }
}

#[derive(Debug)]
struct WasmBackendShared<D: WasmWorkerDriver> {
    driver: D,
    /// Pre-allocated pool of task rings: `rings[0]` is the primary `SharedArrayBuffer` ring
    /// exposed via [`WasmWorkerBackend::ring`]; additional rings support nested `fission`/`join`
    /// dispatches concurrently without heap allocation.
    rings: Box<[WasmWorkerRing]>,
    active_workers_depth: AtomicUsize,
    preference: KernelPreference,
}

impl<D: WasmWorkerDriver> WasmBackendShared<D> {
    #[inline]
    fn primary_ring(&self) -> &WasmWorkerRing {
        &self.rings[0]
    }

    #[inline]
    fn acquire_ring(&self) -> Option<RingDispatchGuard<'_>> {
        for ring in &self.rings {
            if let Some(guard) = ring.try_acquire_dispatch() {
                return Some(guard);
            }
        }

        None
    }
}

/// [`ParallelBackend`] adapter driving a `SharedArrayBuffer`-compatible lock-free Web Worker ring
/// via a pluggable [`WasmWorkerDriver`].
///
/// Pre-allocates its sub-partition hierarchy (`1..=lanes`) and lock-free [`WasmWorkerRing`] pool
/// at construction so steady-state `fission`, `fission_for_each`, and `join` calls execute with
/// zero heap allocations.
#[derive(Debug)]
pub struct WasmWorkerBackend<D: WasmWorkerDriver> {
    lanes: usize,
    shared: Arc<WasmBackendShared<D>>,
    lower: Box<[Arc<WasmWorkerBackend<D>>]>,
}

impl<D: WasmWorkerDriver> WasmWorkerBackend<D> {
    /// Construct a [`WasmWorkerBackend`] backed by `driver` with default slot capacity
    /// (`max(worker_count * 4, 64)`).
    pub fn new(driver: D) -> Self {
        let lanes = driver.worker_count().max(1);
        let slot_capacity = lanes.saturating_mul(4).max(MIN_SLOT_CAPACITY);
        Self::with_slot_capacity(driver, slot_capacity)
    }

    /// Construct a [`WasmWorkerBackend`] with explicit per-ring [`WasmWorkerTaskSlot`] capacity
    /// and [`KernelPreference::Auto`].
    pub fn with_slot_capacity(driver: D, slot_capacity: usize) -> Self {
        Self::with_options(driver, slot_capacity, KernelPreference::Auto)
    }

    /// Construct a [`WasmWorkerBackend`] with explicit slot capacity and [`KernelPreference`].
    pub fn with_options(driver: D, slot_capacity: usize, preference: KernelPreference) -> Self {
        let lanes = driver.worker_count().max(1);
        let slots = slot_capacity.max(lanes).max(1);

        let mut rings = Vec::with_capacity(lanes);
        for _ in 0..lanes {
            rings.push(WasmWorkerRing::new(lanes, slots));
        }

        let shared = Arc::new(WasmBackendShared {
            driver,
            rings: rings.into_boxed_slice(),
            active_workers_depth: AtomicUsize::new(0),
            preference,
        });

        let mut nodes: Vec<Arc<Self>> = Vec::with_capacity(lanes);
        for count in 1..=lanes {
            let lower: Box<[Arc<Self>]> = nodes.iter().cloned().collect();
            nodes.push(Arc::new(Self {
                lanes: count,
                shared: Arc::clone(&shared),
                lower,
            }));
        }

        let top = nodes.pop().expect("lanes >= 1");
        Arc::try_unwrap(top).unwrap_or_else(|arc| Self {
            lanes: arc.lanes,
            shared: Arc::clone(&arc.shared),
            lower: arc.lower.clone(),
        })
    }

    /// Borrow an [`Executor`] backed by this Web Worker backend.
    #[inline]
    pub fn executor(&self) -> Executor<'_> {
        Executor::from_backend(self)
    }

    /// Borrow the underlying [`WasmWorkerDriver`].
    #[inline]
    pub fn driver(&self) -> &D {
        &self.shared.driver
    }

    /// Borrow the primary [`WasmWorkerRing`] mapped to the top-level `SharedArrayBuffer` header.
    #[inline]
    pub fn ring(&self) -> &WasmWorkerRing {
        self.shared.primary_ring()
    }

    /// Borrow the primary ABI-stable [`WasmSharedRingHeader`].
    #[inline]
    pub fn header(&self) -> &WasmSharedRingHeader {
        self.shared.primary_ring().header()
    }

    /// Request cooperative cancellation across this backend and all fissured child executors.
    #[inline]
    pub fn request_cancel(&self) {
        self.shared.primary_ring().header().request_cancel();
    }

    /// Clear cooperative cancellation so subsequent dispatches run normally.
    #[inline]
    pub fn clear_cancel(&self) {
        self.shared.primary_ring().header().clear_cancel();
    }

    #[inline]
    fn boundary(index: usize, lanes: usize, parts: usize) -> usize {
        ((index as u128 * lanes as u128) / parts as u128) as usize
    }

    #[inline]
    fn sub_lanes(&self, count: usize) -> Option<&dyn ParallelBackend> {
        if count == 0 || count > self.lanes {
            None
        } else if count == self.lanes {
            Some(self)
        } else {
            Some(&*self.lower[count - 1])
        }
    }

    fn slice_lane_storage(stack: &mut MemStack, lanes: usize) -> (&mut [MaybeUninit<u8>], usize) {
        let pad = stack.as_ptr().align_offset(LANE_ALIGN);
        let usable = stack.len_bytes().saturating_sub(pad);
        let stride = (usable / lanes) & !(LANE_ALIGN - 1);

        if stride == 0 {
            return (&mut [], 0);
        }

        let (buf, _) = stack.make_aligned_uninit::<u8>(lanes * stride, LANE_ALIGN);
        (buf, stride)
    }

    fn run_with_lane_sizes<F>(
        &self,
        header: &WasmSharedRingHeader,
        buf: &mut [MaybeUninit<u8>],
        active_lanes: usize,
        size_for_lane: impl Fn(usize) -> usize,
        worker_fn: F,
    ) where
        F: Fn(usize, &mut MemStack) + Sync,
    {
        if active_lanes <= MAX_INLINE_LANES {
            let mut lane_bytes = [0usize; MAX_INLINE_LANES];
            for (lane_id, slot) in lane_bytes.iter_mut().take(active_lanes).enumerate() {
                *slot = size_for_lane(lane_id);
            }

            self.shared
                .driver
                .run_on_workers(header, buf, &lane_bytes[..active_lanes], &worker_fn);
        } else {
            let mut lane_bytes = Vec::with_capacity(active_lanes);
            for lane_id in 0..active_lanes {
                lane_bytes.push(size_for_lane(lane_id));
            }

            self.shared
                .driver
                .run_on_workers(header, buf, &lane_bytes, &worker_fn);
        }
    }
}

impl<D: WasmWorkerDriver> ParallelBackend for WasmWorkerBackend<D> {
    #[inline]
    fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        self.shared.active_workers_depth.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.shared.primary_ring().header().is_cancelled()
    }

    #[inline]
    fn kernel_preference(&self) -> KernelPreference {
        self.shared.preference
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }

        let lo = Self::boundary(part_index, self.lanes, total_parts);
        let hi = Self::boundary(part_index + 1, self.lanes, total_parts);
        let share = hi.saturating_sub(lo).max(1);

        self.sub_lanes(share)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        if n == 0 {
            return;
        }

        if n == 1 {
            if !self.is_cancelled() {
                let exec = self
                    .sub_lanes(self.lanes)
                    .map_or(Executor::Seq, Executor::Backend);
                f(0, exec, stack);
            }
            return;
        }

        if self.lanes <= 1 {
            let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            for i in 0..n {
                if self.is_cancelled() {
                    break;
                }
                f(i, exec, stack);
            }
            return;
        }

        let Some(ring_guard) = self.shared.acquire_ring() else {
            let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            for i in 0..n {
                if self.is_cancelled() {
                    break;
                }
                f(i, exec, stack);
            }
            return;
        };

        let ring = ring_guard.ring;
        let (buf, stride) = Self::slice_lane_storage(stack, self.lanes);

        if n < self.lanes {
            let _ = ring.publish_range(n, n);
            self.shared.driver.wake_workers(ring.header());

            self.run_with_lane_sizes(
                ring.header(),
                buf,
                n,
                |lane_id| {
                    let lo = Self::boundary(lane_id, self.lanes, n);
                    let hi = Self::boundary(lane_id + 1, self.lanes, n);
                    (hi - lo) * stride
                },
                |lane_id, lane_stack| {
                    let _active =
                        ActiveWorkerGuard::enter(ring.header(), &self.shared.active_workers_depth);

                    let Some((start, end, _grain)) =
                        ring.slots()[lane_id].try_claim(lane_id as u32)
                    else {
                        return;
                    };
                    ring.header().head.fetch_add(1, Ordering::AcqRel);

                    let lo = Self::boundary(lane_id, self.lanes, n);
                    let hi = Self::boundary(lane_id + 1, self.lanes, n);
                    let exec = self
                        .sub_lanes(hi - lo)
                        .map_or(Executor::Seq, Executor::Backend);

                    for idx in start..end {
                        if self.is_cancelled() {
                            break;
                        }
                        f(idx as usize, exec, lane_stack);
                    }

                    ring.complete_slot(lane_id);
                },
            );

            while !ring.is_dispatch_complete() && !self.is_cancelled() {
                self.shared.driver.yield_main_thread();
            }

            return;
        }

        let target_chunks = (self.lanes.saturating_mul(4)).max(n.min(ring.slots().len()));
        let _ = ring.publish_range(n, target_chunks.min(n).min(ring.slots().len()));
        self.shared.driver.wake_workers(ring.header());

        let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);

        self.run_with_lane_sizes(
            ring.header(),
            buf,
            self.lanes,
            |_| stride,
            |lane_id, lane_stack| {
                let _active =
                    ActiveWorkerGuard::enter(ring.header(), &self.shared.active_workers_depth);

                while !self.is_cancelled() {
                    let Some((slot_idx, start, end, _grain)) = ring.claim_next_slot(lane_id as u32)
                    else {
                        break;
                    };

                    for idx in start..end {
                        if self.is_cancelled() {
                            break;
                        }
                        f(idx, exec, lane_stack);
                    }

                    ring.complete_slot(slot_idx);
                }
            },
        );

        while !ring.is_dispatch_complete() && !self.is_cancelled() {
            self.shared.driver.yield_main_thread();
        }
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        if self.lanes <= 1 {
            let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            left(exec, stack);
            right(exec, stack);
            return;
        }

        let left_lanes = self.lanes / 2;
        let right_lanes = self.lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, Executor::Backend);
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, Executor::Backend);

        let (buf, stride) = Self::slice_lane_storage(stack, self.lanes);
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);

        let Some(ring_guard) = self.shared.acquire_ring() else {
            left(left_exec, MemStack::new(left_buf));
            right(right_exec, MemStack::new(right_buf));
            return;
        };

        let ring = ring_guard.ring;
        let _ = ring.publish_range(2, 2);
        self.shared.driver.wake_workers(ring.header());

        let mut left_task = |sub_stack: &mut MemStack| {
            let _active =
                ActiveWorkerGuard::enter(ring.header(), &self.shared.active_workers_depth);
            let _ = ring.slots()[0].try_claim(0);
            ring.header().head.fetch_add(1, Ordering::AcqRel);
            left(left_exec, sub_stack);
            ring.complete_slot(0);
        };

        let mut right_task = |sub_stack: &mut MemStack| {
            let _active =
                ActiveWorkerGuard::enter(ring.header(), &self.shared.active_workers_depth);
            let _ = ring.slots()[1].try_claim(1);
            ring.header().head.fetch_add(1, Ordering::AcqRel);
            right(right_exec, sub_stack);
            ring.complete_slot(1);
        };

        self.shared.driver.join_on_workers(
            ring.header(),
            MemStack::new(left_buf),
            MemStack::new(right_buf),
            &mut left_task,
            &mut right_task,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::DeterministicFold;
    use alloc::vec;
    use core::sync::atomic::AtomicUsize;
    use dyn_stack::{MemBuffer, StackReq};

    #[test]
    fn wasm_shared_ring_header_and_slot_abi_state_machine() {
        let ring = WasmWorkerRing::new(4, 16);
        let hdr = ring.header();

        assert!(hdr.is_valid());
        assert_eq!(hdr.worker_count(), 4);
        assert_eq!(hdr.slot_capacity(), 16);
        assert_eq!(hdr.epoch(Ordering::Acquire), 0);
        assert!(!hdr.is_cancelled());

        let (epoch, published) = ring.publish_range(100, 8);
        assert_eq!(epoch, 1);
        assert_eq!(published, 8);
        assert_eq!(hdr.tail(Ordering::Acquire), 8);
        assert_eq!(hdr.total_tasks(Ordering::Acquire), 8);
        assert!(!ring.is_dispatch_complete());

        let mut covered = 0usize;
        let mut prev_end = 0usize;

        while let Some((slot_idx, start, end, grain)) = ring.claim_next_slot(2) {
            assert_eq!(start, prev_end);
            assert!(end > start);
            assert!(grain >= 1);
            assert_eq!(ring.slots()[slot_idx].claimed_by(), 2);
            assert_eq!(
                ring.slots()[slot_idx].state(Ordering::Acquire),
                WASM_SLOT_CLAIMED
            );

            covered += end - start;
            prev_end = end;
            ring.complete_slot(slot_idx);
            assert_eq!(
                ring.slots()[slot_idx].state(Ordering::Acquire),
                WASM_SLOT_DONE
            );
        }

        assert_eq!(covered, 100);
        assert!(ring.is_dispatch_complete());
        assert_eq!(hdr.completed_tasks(Ordering::Acquire), 8);
    }

    #[test]
    fn inline_wasm_driver_executes_fission_join_and_cancellation() {
        let driver = InlineWasmDriver::new(4);
        let backend = WasmWorkerBackend::new(driver);
        let exec = backend.executor();

        assert_eq!(exec.lanes(), 4);
        assert!(!exec.is_seq());
        assert!(!exec.is_in_parallel_scope());

        let parts: Vec<usize> = exec.fission(3).map(Executor::lanes).collect();
        assert_eq!(parts, vec![1, 1, 2]);

        let per_lane = StackReq::new_aligned::<u64>(16, LANE_ALIGN);
        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

        let sum = AtomicUsize::new(0);
        exec.fission_for_each(128, MemStack::new(&mut buf), |i, sub_exec, sub_stack| {
            assert!(sub_exec.is_in_parallel_scope());
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (tmp, _) = sub_stack.make_aligned_uninit::<u64>(8, LANE_ALIGN);
            tmp[0].write(i as u64);
            sum.fetch_add(i, Ordering::Relaxed);
        });

        assert_eq!(sum.load(Ordering::Relaxed), (0..128).sum::<usize>());
        assert!(backend.driver().wake_count() >= 1);
        assert!(!exec.is_in_parallel_scope());

        // Verify `n < lanes` splits stack & sub-executors accurately.
        let mut observed_lanes = [0usize; 3];
        let lane_slots: [AtomicUsize; 3] = [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ];

        exec.fission_for_each(3, MemStack::new(&mut buf), |i, sub_exec, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            lane_slots[i].store(sub_exec.lanes(), Ordering::Relaxed);
        });

        for i in 0..3 {
            observed_lanes[i] = lane_slots[i].load(Ordering::Relaxed);
        }
        assert_eq!(observed_lanes, [1, 1, 2]);

        // Verify `join` + `DeterministicFold` bit-exactness against `Executor::Seq`.
        let values: Vec<f64> = (0..513).map(|i| (i as f64) * 0.125_31 - 19.75).collect();
        let fold = DeterministicFold::new(19);

        let mut seq_buf = MemBuffer::new(per_lane);
        let seq = fold.reduce_slice(
            Executor::Seq,
            MemStack::new(&mut seq_buf),
            &values,
            || 0.0_f64,
            |a, &v, _| a + v,
            |a, b| a + b,
        );
        let par = fold.reduce_slice(
            exec,
            MemStack::new(&mut buf),
            &values,
            || 0.0_f64,
            |a, &v, _| a + v,
            |a, b| a + b,
        );
        assert_eq!(par.to_bits(), seq.to_bits());

        // Verify cooperative cancellation propagates through backend and fissured children.
        backend.request_cancel();
        assert!(exec.is_cancelled());
        for child in exec.fission(2) {
            assert!(child.is_cancelled());
        }

        let ran = AtomicUsize::new(0);
        exec.fission_for_each(64, MemStack::new(&mut buf), |_, _, _| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), 0);

        backend.clear_cancel();
        assert!(!exec.is_cancelled());
    }

    #[cfg(feature = "std")]
    #[test]
    fn multithreaded_driver_claims_tasks_in_parallel_with_fission_and_cancel() {
        use std::sync::Barrier;

        #[derive(Debug)]
        struct ScopedThreadDriver {
            workers: usize,
            wakes: AtomicU32,
        }

        impl WasmWorkerDriver for ScopedThreadDriver {
            fn worker_count(&self) -> usize {
                self.workers
            }

            fn wake_workers(&self, _header: &WasmSharedRingHeader) {
                self.wakes.fetch_add(1, Ordering::Relaxed);
            }

            fn yield_main_thread(&self) {
                std::thread::yield_now();
            }

            fn run_on_workers(
                &self,
                _header: &WasmSharedRingHeader,
                stack_buf: &mut [MaybeUninit<u8>],
                lane_bytes: &[usize],
                worker_fn: &(dyn Fn(usize, &mut MemStack) + Sync),
            ) {
                if lane_bytes.is_empty() {
                    return;
                }

                std::thread::scope(|scope| {
                    let (lane0, mut rest) = stack_buf.split_at_mut(lane_bytes[0]);

                    for (offset, &bytes) in lane_bytes[1..].iter().enumerate() {
                        let lane_id = offset + 1;
                        let (chunk, tail) = rest.split_at_mut(bytes);
                        rest = tail;

                        scope.spawn(move || {
                            worker_fn(lane_id, MemStack::new(chunk));
                        });
                    }

                    worker_fn(0, MemStack::new(lane0));
                });
            }

            fn join_on_workers(
                &self,
                _header: &WasmSharedRingHeader,
                left_stack: &mut MemStack,
                right_stack: &mut MemStack,
                left: &mut (dyn FnMut(&mut MemStack) + Send),
                right: &mut (dyn FnMut(&mut MemStack) + Send),
            ) {
                std::thread::scope(|scope| {
                    let handle = scope.spawn(|| right(right_stack));
                    left(left_stack);
                    handle.join().expect("right worker panicked");
                });
            }
        }

        let backend = WasmWorkerBackend::new(ScopedThreadDriver {
            workers: 4,
            wakes: AtomicU32::new(0),
        });
        let exec = backend.executor();

        let per_lane = StackReq::new_aligned::<u64>(64, LANE_ALIGN);
        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

        // 1. Prove real multi-worker parallelism via a 4-lane barrier on `n = 4` (`n == lanes`).
        let barrier = Barrier::new(4);
        let total = AtomicUsize::new(0);

        exec.fission_for_each(4, MemStack::new(&mut buf), |i, sub_exec, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            assert!(sub_exec.is_in_parallel_scope());
            barrier.wait();
            total.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 10);

        // 2. Dynamic multi-worker claiming across 2048 items with nested MemStack writes.
        let mut counts = Vec::with_capacity(2048);
        for _ in 0..2048 {
            counts.push(AtomicUsize::new(0));
        }

        exec.fission_for_each(2048, MemStack::new(&mut buf), |i, _, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (scratch, _) = sub_stack.make_aligned_uninit::<u64>(16, LANE_ALIGN);
            scratch[0].write((i as u64).wrapping_mul(3));
            counts[i].fetch_add(1, Ordering::Relaxed);
        });

        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        assert!(backend.ring().is_dispatch_complete());

        // 3. Parallel recursive `join` exercises disjoint sub-stacks + nested rings concurrently.
        let (a, b) = exec.join(
            MemStack::new(&mut buf),
            |left_exec, left_stack| {
                let (l1, l2) = left_exec.join(left_stack, |_, _| 10usize, |_, _| 11usize);
                l1 + l2
            },
            |right_exec, right_stack| {
                let (r1, r2) = right_exec.join(right_stack, |_, _| 12usize, |_, _| 9usize);
                r1 + r2
            },
        );
        assert_eq!(a + b, 42);

        // 4. Mid-flight cooperative cancellation stops remaining items cleanly.
        let executed = AtomicUsize::new(0);
        exec.fission_for_each(16_384, MemStack::new(&mut buf), |_, _, _| {
            if executed.fetch_add(1, Ordering::AcqRel) == 16 {
                backend.request_cancel();
            }
        });
        assert!(backend.header().is_cancelled());
        assert!(executed.load(Ordering::Relaxed) < 16_384);
        backend.clear_cancel();
    }
}
