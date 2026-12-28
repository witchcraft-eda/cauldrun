//! Lock-free packed-epoch work-stealing [`JobSlot`] table, RAII [`SlotGuard`] draining state machine,
//! slot dispatch core, and zero-allocation [`SchedulerPartition`] [`ParallelBackend`] views.
#![deny(unsafe_op_in_unsafe_fn)]

use super::autotune::{LocalityPolicy, report_autotune_sample, take_active_autotune_flag};
use super::context::{
    AmbientContextGuard, CachePadded, CancelToken, Cancelled, DispatchOptions, JobPriority,
    ParallelDepthGuard, TaskContext, current_ambient_cancel, current_fission_budget,
    current_lane_cap, ensure_arena_capacity, has_active_scoped_abort, is_in_parallel_scope,
    with_ambient_context, with_driver_arena, with_fission_budget,
};
use super::worker::{
    CurrentSchedulerGuard, SchedulerCore, current_thread_lane_for, in_scheduler_scope,
};
use super::{SyncMutPtr, WorkScheduler};
use crate::partition::{boundary, lane_storage};
use cauldrun_core::{Executor, MemBuffer, MemStack, ParallelBackend, StackReq};
use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};
use std::time::Instant;

// Zero-allocation stack-linked TLS list of `JobSlot`s currently executing on this thread.
// Prevents cooperative yielding (`try_yield_one_pending_task`) from re-entering a slot whose
// callback may already hold a per-lane mutex (e.g. `par_try_map_with_lane_state`).
struct ActiveSlotFrame {
    slot: *const JobSlot,
    parent: *const ActiveSlotFrame,
}

thread_local! {
    static ACTIVE_SLOTS: Cell<*const ActiveSlotFrame> = const { Cell::new(std::ptr::null()) };
}

impl ActiveSlotFrame {
    #[inline]
    fn contains(slot: *const JobSlot) -> bool {
        let mut cur = ACTIVE_SLOTS.get();
        while !cur.is_null() {
            // SAFETY: `ACTIVE_SLOTS` only links immutable stack frames created by `run`, each
            // unlinked via RAII before its stack frame exits (including during unwinding).
            let frame = unsafe { &*cur };
            if std::ptr::eq(frame.slot, slot) {
                return true;
            }
            cur = frame.parent;
        }
        false
    }

    #[inline]
    fn run<R>(slot: *const JobSlot, f: impl FnOnce() -> R) -> R {
        let parent = ACTIVE_SLOTS.get();
        let frame = Self { slot, parent };
        struct Restore(*const ActiveSlotFrame);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE_SLOTS.set(self.0);
            }
        }
        let _restore = Restore(parent);
        ACTIVE_SLOTS.set(&frame);
        f()
    }
}

#[inline]
pub(super) fn is_slot_active_on_current_thread(slot: &JobSlot) -> bool {
    ActiveSlotFrame::contains(slot as *const JobSlot)
}

pub(super) const SLOTS_PER_LANE: usize = 64;
/// Brief driver spin (~25 us on Apple Silicon, matching `FastPool`'s worker spin) before parking
/// so micro-barriers stay syscall-free while long/skewed tails park cleanly with 0% CPU burn.
const DRIVER_SPIN_LIMIT: u32 = 4096;
pub(super) const STATE_MASK: u64 = 0b11;
pub(super) const SLOT_FREE: u64 = 0;
pub(super) const SLOT_RESERVED: u64 = 1;
pub(super) const SLOT_ACTIVE: u64 = 2;
pub(super) const SLOT_DRAINING: u64 = 3;
const INFLIGHT_SHIFT: u32 = 2;
const INFLIGHT_ONE: u64 = 1u64 << INFLIGHT_SHIFT;
pub(super) const INFLIGHT_MASK: u64 = ((1u64 << 30) - 1) << INFLIGHT_SHIFT;
pub(super) const EPOCH_SHIFT: u32 = 32;
pub(super) const EPOCH_ONE: u64 = 1u64 << EPOCH_SHIFT;

#[inline]
const fn pack_range(cur: u32, end: u32) -> u64 {
    ((end as u64) << 32) | (cur as u64)
}

#[inline]
const fn unpack_range(packed: u64) -> (u32, u32) {
    (packed as u32, (packed >> 32) as u32)
}

struct SplitReserveGuard<'a> {
    active_nonempty_lanes: &'a AtomicUsize,
    exhausted: &'a AtomicBool,
}

impl Drop for SplitReserveGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.exhausted.store(true, Ordering::Release);
        }
    }
}

pub(super) type JobTrampoline = unsafe fn(*const (), usize, usize, &mut TaskContext<'_>);

#[repr(align(128))]
pub(super) struct JobSlot {
    /// Packed atomic `(epoch: u32 << 32) | (in_flight: u30 << 2) | (state: u2)`.
    /// Packing state + in_flight into one 64-bit atomic makes `in_flight` increments atomic
    /// with `state == SLOT_ACTIVE`, preventing ABA and underflow across rapid slot reuse.
    pub(super) control: CachePadded<AtomicU64>,
    /// Fallback atomic item cursor for huge `n > u32::MAX` dispatches and dynamic scopes.
    pub(super) next_item: CachePadded<AtomicUsize>,
    /// Dynamic upper bound for [`super::Scope`] tasks published incrementally while active.
    pub(super) published_items: CachePadded<AtomicUsize>,
    /// Count of non-empty `lane_ranges` plus in-flight half-range split deposits, enabling `O(1)`
    /// exhaustion confirmation without per-worker `SeqCst` fences or `O(P)` empty scans.
    pub(super) active_nonempty_lanes: CachePadded<AtomicUsize>,
    /// Set to `true` once `active_nonempty_lanes` reaches `0` (or fallback cursor completes).
    pub(super) exhausted: CachePadded<AtomicBool>,
    /// Set to `true` when any worker panics or cancellation triggers.
    pub(super) stop: CachePadded<AtomicBool>,
    /// Fast-path flag indicating the driver thread is registering or parked on `driver_waiter`.
    driver_waiting: CachePadded<AtomicBool>,
    /// Read-only payload written before `state = SLOT_ACTIVE` (`Release`) and isolated on its own
    /// cache line from mutable flags above and cold panic/waiter state below.
    pub(super) payload: CachePadded<UnsafeCell<JobPayload>>,
    /// Per-fast-lane packed work-stealing ranges `((end: u32) << 32) | (cur: u32)`.
    /// Eliminates shared-counter contention across cores/sockets and preserves deterministic
    /// home-range L2/L3/NUMA affinity across repeated solver iterations.
    lane_ranges: Box<[CachePadded<AtomicU64>]>,
    /// Per-lane cache-padded busy flags for executor callbacks claiming an exclusive logical
    /// scratch lane for the duration of an in-slot drain.
    scratch_lanes: Box<[CachePadded<AtomicBool>]>,
    /// True when this job uses `lane_ranges` (`n <= u32::MAX`), false for `next_item` fallback.
    pub(super) use_range_deques: AtomicBool,
    /// Set to `true` when `ThroughputPool` E-cores are permitted to steal from this slot.
    pub(super) allow_ecores: AtomicBool,
    /// Dynamic chunk size for `ThroughputPool` E-core steals (written before `allow_ecores` Release).
    pub(super) ecore_chunk_size: AtomicUsize,
    /// Tail reserve kept strictly for `FastPool` cores (written before `allow_ecores` Release).
    pub(super) ecore_tail_reserve: AtomicUsize,
    /// Set to `true` only when a worker captures a panic in `panic_payload` (cold cache line).
    pub(super) has_panic: CachePadded<AtomicBool>,
    /// Set to `true` if cancellation caused unstarted items to be skipped.
    pub(super) was_cancelled: AtomicBool,
    /// First panic payload captured from any worker.
    pub(super) panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
    /// Driver thread parked waiting for `in_flight` to reach `0`.
    driver_waiter: Mutex<Option<Thread>>,
}

pub(super) struct JobPayload {
    pub(super) func: Option<JobTrampoline>,
    pub(super) arg: *const (),
    pub(super) total_items: usize,
    pub(super) dynamic_tasks: bool,
    pub(super) grain: usize,
    /// When `true`, fast lanes ramp their local claim grain upward (`1 -> 16 -> 256 -> max`)
    /// after probing early chunk duration, keeping heavy tasks at `grain` while cutting CAS and
    /// trampoline overhead on micro-item loops.
    pub(super) adaptive_grain: bool,
    pub(super) max_lanes: usize,
    pub(super) use_scratch_lanes: bool,
    /// When `true`, worker drains abort the slot on `cancel.is_cancelled()` and report `Cancelled`.
    /// When `false`, `cancel` is still installed once per worker drain into `TaskContext` and
    /// ambient TLS while letting fallible closures handle cancellation deterministically.
    pub(super) stop_on_cancel: bool,
    /// Per-chunk nested lane budget propagated to inner dispatches (`1` when outer saturates pool,
    /// `active_outer_lanes / num_chunks` when outer is coarser than the pool).
    pub(super) child_lane_budget: usize,
    /// Optional hard cache-domain restriction (`LocalityPolicy::LocalDomain`).
    pub(super) allowed_domain: Option<usize>,
    /// Optional hard NUMA-node restriction (`LocalityPolicy::LocalNuma`).
    pub(super) allowed_numa: Option<usize>,
    pub(super) scratch_req: StackReq,
    pub(super) priority: JobPriority,
    pub(super) cancel: CancelToken,
}

// SAFETY: `JobSlot` synchronizes writes to `payload` before `SLOT_ACTIVE` Release publish and
// waits for `in_flight == 0` under `SLOT_DRAINING` before releasing the slot.
unsafe impl Send for JobSlot {}
unsafe impl Sync for JobSlot {}

// A chunk always returns its scratch before releasing the slot, including
// on early exit, cancellation or panic.
struct InFlight<'a> {
    slot: &'a JobSlot,
    scratch_lane: Option<usize>,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if let Some(idx) = self.scratch_lane {
            self.slot.scratch_lanes[idx].store(false, Ordering::Release);
        }

        let prev = self.slot.control.fetch_sub(INFLIGHT_ONE, Ordering::AcqRel);
        if ((prev & INFLIGHT_MASK) >> INFLIGHT_SHIFT) == 1 {
            // Pairs with `park_if_in_flight`'s SeqCst store to `driver_waiting` + fence + load.
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.slot.driver_waiting.load(Ordering::SeqCst) {
                self.slot.wake_driver();
            }
        }
    }
}

#[derive(Clone, Copy)]
struct DrainMode {
    lane_id: usize,
    is_fast_core: bool,
    is_driver: bool,
    single_chunk_only: bool,
}

#[derive(Clone, Copy)]
struct RangeShape {
    total: usize,
    grain: usize,
    ecore_tail_reserve: usize,
    allowed_domain: Option<usize>,
    allowed_numa: Option<usize>,
}

/// First-chunk runtime calibration gate that defers `ThroughputPool` E-core spawning and wakeups
/// until measured per-item duration confirms remaining fast-pool work amortizes E-core wakeup.
pub(super) struct DeferredEcoreGate<'a> {
    scheduler_opt: Option<&'a WorkScheduler>,
    slot_bit: u64,
    total_items: usize,
    base_grain: usize,
    fast_lanes: usize,
    fast_limit_for_job: usize,
    eff_needed: usize,
    adaptive_grain: bool,
    amortize_us: u64,
    probe_ns: u64,
    probe_items: usize,
    decided: bool,
}

impl JobSlot {
    pub(super) fn new(fast_lanes: usize, total_lanes: usize) -> Self {
        let driver_waiter = Mutex::new(None);
        // Pre-initialize the OS lock once during scheduler construction so the first driver park
        // on macOS (where `std::sync::Mutex` lazily boxes its `os_unfair_lock`) is zero-allocation.
        drop(driver_waiter.lock());

        let range_count = fast_lanes.max(1);

        Self {
            control: CachePadded::new(AtomicU64::new(SLOT_FREE)),
            next_item: CachePadded::new(AtomicUsize::new(0)),
            published_items: CachePadded::new(AtomicUsize::new(0)),
            active_nonempty_lanes: CachePadded::new(AtomicUsize::new(0)),
            exhausted: CachePadded::new(AtomicBool::new(false)),
            stop: CachePadded::new(AtomicBool::new(false)),
            driver_waiting: CachePadded::new(AtomicBool::new(false)),
            payload: CachePadded::new(UnsafeCell::new(JobPayload {
                func: None,
                arg: std::ptr::null(),
                total_items: 0,
                dynamic_tasks: false,
                grain: 1,
                adaptive_grain: false,
                max_lanes: usize::MAX,
                use_scratch_lanes: false,
                stop_on_cancel: true,
                child_lane_budget: 1,
                allowed_domain: None,
                allowed_numa: None,
                scratch_req: StackReq::EMPTY,
                priority: JobPriority::Batch,
                cancel: CancelToken::None,
            })),
            lane_ranges: (0..range_count)
                .map(|_| CachePadded::new(AtomicU64::new(pack_range(0, 0))))
                .collect(),
            scratch_lanes: (0..total_lanes)
                .map(|_| CachePadded::new(AtomicBool::new(false)))
                .collect(),
            use_range_deques: AtomicBool::new(true),
            allow_ecores: AtomicBool::new(false),
            ecore_chunk_size: AtomicUsize::new(1),
            ecore_tail_reserve: AtomicUsize::new(0),
            has_panic: CachePadded::new(AtomicBool::new(false)),
            was_cancelled: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            driver_waiter,
        }
    }

    #[cold]
    fn wake_driver(&self) {
        let waiter = {
            let mut guard = self
                .driver_waiter
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take()
        };

        if let Some(t) = waiter {
            t.unpark();
        }
    }

    /// Wake the parked driver thread if it is waiting on `driver_waiter`.
    #[inline]
    pub(super) fn wake_driver_if_waiting(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.driver_waiting.load(Ordering::SeqCst) {
            self.wake_driver();
        }
    }

    /// Park the calling driver thread until `in_flight_count() == 0` (or spurious wake).
    pub(super) fn park_if_in_flight(&self) {
        {
            let mut guard = self
                .driver_waiter
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some(thread::current());
        }

        self.driver_waiting.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);

        if self.in_flight_count() > 0 {
            thread::park();
        }

        self.driver_waiting.store(false, Ordering::Release);
        let mut guard = self
            .driver_waiter
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    #[inline]
    pub(super) fn in_flight_count(&self) -> usize {
        ((self.control.load(Ordering::Acquire) & INFLIGHT_MASK) >> INFLIGHT_SHIFT) as usize
    }

    /// Drain chunks from this slot as a stealing worker until exhausted, cancelled, or preempted
    /// by a higher-priority `Lane 0 Interactive` job. Returns `(did_work, items_executed)`.
    #[inline]
    pub(super) fn try_drain_slot(
        &self,
        core: &SchedulerCore,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
    ) -> (bool, usize) {
        self.try_run_chunks_inner(
            core,
            DrainMode {
                lane_id,
                is_fast_core,
                is_driver: false,
                single_chunk_only: false,
            },
            arena,
            None,
            None,
        )
    }

    /// Execute at most one chunk from this slot (used by cooperative `try_yield_one_pending_task`).
    #[inline]
    pub(super) fn try_run_one_chunk(
        &self,
        core: &SchedulerCore,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
    ) -> (bool, usize) {
        self.try_run_chunks_inner(
            core,
            DrainMode {
                lane_id,
                is_fast_core,
                is_driver: false,
                single_chunk_only: true,
            },
            arena,
            None,
            None,
        )
    }

    /// Drain chunks from this slot on its driving thread (yielding early if an interactive job
    /// arrives during a `Batch` dispatch). When `measure_ns` is `Some`, accumulates pure closure
    /// execution nanoseconds (excluding wakeup, stealing, and barrier overhead) for auto-tuning.
    #[inline]
    pub(super) fn try_drain_driver(
        &self,
        core: &SchedulerCore,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
        measure_ns: Option<&mut u64>,
        ecore_gate: Option<&mut DeferredEcoreGate<'_>>,
    ) -> (bool, usize) {
        self.try_run_chunks_inner(
            core,
            DrainMode {
                lane_id,
                is_fast_core,
                is_driver: true,
                single_chunk_only: false,
            },
            arena,
            measure_ns,
            ecore_gate,
        )
    }

    /// Fast-path L1-local pop from this lane's private `lane_ranges[lane_id]` without touching
    /// any peer cache line or entering the cold work-stealing loop.
    #[inline(always)]
    fn try_pop_home_range(
        home: &AtomicU64,
        grain_u32: u32,
        active_nonempty_lanes: &AtomicUsize,
        exhausted: &AtomicBool,
    ) -> Option<(usize, usize)> {
        let mut packed = home.load(Ordering::Relaxed);
        loop {
            let (cur, end) = unpack_range(packed);
            if cur >= end {
                return None;
            }

            let take_end = cur.saturating_add(grain_u32).min(end);
            match home.compare_exchange_weak(
                packed,
                pack_range(take_end, end),
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if take_end >= end && active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1
                    {
                        exhausted.store(true, Ordering::Release);
                    }
                    return Some((cur as usize, take_end as usize));
                }
                Err(actual) => packed = actual,
            }
        }
    }

    /// Claim the next `[start, end)` chunk from `self.lane_ranges` using L1-local home-range pops
    /// first, then locality-ordered half-range stealing with `O(1)` exhaustion via
    /// `active_nonempty_lanes`.
    #[inline]
    fn claim_range_chunk(
        &self,
        core: &SchedulerCore,
        mode: DrainMode,
        shape: RangeShape,
    ) -> Option<(usize, usize)> {
        let can_claim_tail = mode.is_fast_core || mode.is_driver;
        let grain_u32 = (shape.grain as u32).max(1);
        let range_len = self.lane_ranges.len();

        // Fast path: L1-local home-range pop with zero function call or peer cache-line access.
        if can_claim_tail
            && mode.lane_id < range_len
            && (mode.is_driver || mode.lane_id > 0)
            && let Some(chunk) = Self::try_pop_home_range(
                &self.lane_ranges[mode.lane_id],
                grain_u32,
                &self.active_nonempty_lanes,
                &self.exhausted,
            )
        {
            return Some(chunk);
        }

        if self.active_nonempty_lanes.load(Ordering::Acquire) == 0 {
            if can_claim_tail {
                self.exhausted.store(true, Ordering::Release);
            }
            return None;
        }

        self.claim_range_steal(core, mode, shape)
    }

    /// Cold work-stealing path (locality-ordered half-range stealing + E-core cutoff + `O(1)`
    /// `active_nonempty_lanes` exhaustion confirmation), kept out-of-line so the L1-local
    /// home-range pop stays inline.
    #[cold]
    #[inline(never)]
    fn claim_range_steal(
        &self,
        core: &SchedulerCore,
        mode: DrainMode,
        shape: RangeShape,
    ) -> Option<(usize, usize)> {
        let DrainMode {
            lane_id,
            is_fast_core,
            is_driver,
            single_chunk_only,
        } = mode;
        let RangeShape {
            total,
            grain,
            ecore_tail_reserve,
            allowed_domain,
            allowed_numa,
        } = shape;
        let can_claim_tail = is_fast_core || is_driver;
        let grain_u32 = (grain as u32).max(1);
        let range_len = self.lane_ranges.len();

        if self.active_nonempty_lanes.load(Ordering::Acquire) == 0 {
            if can_claim_tail {
                self.exhausted.store(true, Ordering::Release);
            }
            return None;
        }

        // 1. E-core worker path: steal at most 1 chunk strictly below `total - ecore_tail_reserve`.
        if !can_claim_tail {
            let cutoff = total.saturating_sub(ecore_tail_reserve) as u32;
            if cutoff == 0 {
                return None;
            }

            for v in 0..range_len {
                loop {
                    let packed = self.lane_ranges[v].load(Ordering::Acquire);
                    let (cur, end) = unpack_range(packed);
                    if cur >= end || cur >= cutoff {
                        break;
                    }

                    let take_end = cur.saturating_add(grain_u32).min(end).min(cutoff);
                    if take_end <= cur {
                        break;
                    }

                    if self.lane_ranges[v]
                        .compare_exchange_weak(
                            packed,
                            pack_range(take_end, end),
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        if take_end >= end
                            && self.active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1
                        {
                            self.exhausted.store(true, Ordering::Release);
                        }
                        return Some((cur as usize, take_end as usize));
                    }
                }
            }

            return None;
        }

        // 2. Locality-ordered work stealing: same cache domain -> same NUMA -> remote NUMA.
        // Rotate starting victim index per thief inside each domain to avoid O(P) stampede
        // cache-line bouncing on `dom.lane_start` across 64-256 core multi-socket servers.
        let has_private_home = lane_id < range_len && (is_driver || lane_id > 0);
        let my_domain = core.lane_domain_id(lane_id);
        let can_deposit = has_private_home && !single_chunk_only;

        // Under `LocalityPolicy::LocalDomain`, restrict the scan strictly to the single allowed
        // CCD/LLC domain slice so remote `FastDomainMeta` descriptors and remote CCD ranges are
        // never even read across Infinity Fabric.
        let single_domain = [allowed_domain.unwrap_or(my_domain)];
        let victim_domains: &[usize] = if allowed_domain.is_some() {
            &single_domain
        } else {
            &core.fast_domains[my_domain].victim_domains[..]
        };

        loop {
            for &dom_idx in victim_domains {
                let dom = &core.fast_domains[dom_idx];
                if let Some(req_numa) = allowed_numa
                    && dom.numa_node != req_numa
                {
                    continue;
                }

                let v_end = dom.lane_end.min(range_len);
                let dom_len = v_end.saturating_sub(dom.lane_start);
                if dom_len == 0 {
                    continue;
                }

                let start_off = lane_id % dom_len;
                for step in 0..dom_len {
                    let v = dom.lane_start + ((start_off + step) % dom_len);
                    if has_private_home && v == lane_id {
                        continue;
                    }

                    loop {
                        let packed = self.lane_ranges[v].load(Ordering::Acquire);
                        let (cur, end) = unpack_range(packed);
                        if cur >= end {
                            break;
                        }

                        let rem = (end - cur) as usize;
                        if can_deposit && rem >= grain.saturating_mul(2) {
                            let chunks_rem = rem.div_ceil(grain);
                            let steal_chunks = chunks_rem / 2;
                            let keep_chunks = chunks_rem - steal_chunks;
                            let mid = cur.saturating_add((keep_chunks * grain) as u32);

                            if mid > cur && mid < end {
                                let take_end = mid.saturating_add(grain_u32).min(end);
                                let deposits = take_end < end;
                                let mut reserve_guard = if deposits {
                                    self.active_nonempty_lanes.fetch_add(1, Ordering::AcqRel);
                                    Some(SplitReserveGuard {
                                        active_nonempty_lanes: &self.active_nonempty_lanes,
                                        exhausted: &self.exhausted,
                                    })
                                } else {
                                    None
                                };

                                if self.lane_ranges[v]
                                    .compare_exchange_weak(
                                        packed,
                                        pack_range(cur, mid),
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    )
                                    .is_ok()
                                {
                                    if deposits {
                                        self.lane_ranges[lane_id]
                                            .store(pack_range(take_end, end), Ordering::Release);
                                        if let Some(guard) = reserve_guard.take() {
                                            std::mem::forget(guard);
                                        }
                                    }
                                    cauldrun_core::trace::record_instant(
                                        cauldrun_core::trace::TraceEventKind::WorkSteal,
                                        lane_id as u32,
                                        v as u64,
                                    );
                                    return Some((mid as usize, take_end as usize));
                                }
                                continue;
                            }
                        }

                        let take_end = cur.saturating_add(grain_u32).min(end);
                        if self.lane_ranges[v]
                            .compare_exchange_weak(
                                packed,
                                pack_range(take_end, end),
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            if take_end >= end
                                && self.active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1
                            {
                                self.exhausted.store(true, Ordering::Release);
                            }
                            cauldrun_core::trace::record_instant(
                                cauldrun_core::trace::TraceEventKind::WorkSteal,
                                lane_id as u32,
                                v as u64,
                            );
                            return Some((cur as usize, take_end as usize));
                        }
                    }
                }
            }

            // O(1) exhaustion confirmation: `active_nonempty_lanes` includes both every non-empty
            // lane range and every in-flight half-range split deposit.
            if self.active_nonempty_lanes.load(Ordering::Acquire) == 0 {
                self.exhausted.store(true, Ordering::Release);
                return None;
            }

            if self.stop.load(Ordering::Acquire) {
                return None;
            }

            std::hint::spin_loop();
        }
    }

    fn claim_dynamic_chunk(&self) -> Option<(usize, usize)> {
        loop {
            let cur = self.next_item.load(Ordering::Acquire);
            let published = self.published_items.load(Ordering::Acquire);
            if cur >= published {
                self.exhausted.store(true, Ordering::SeqCst);
                std::sync::atomic::fence(Ordering::SeqCst);

                if self.next_item.load(Ordering::Acquire)
                    < self.published_items.load(Ordering::SeqCst)
                {
                    self.exhausted.store(false, Ordering::Release);
                    continue;
                }

                return None;
            }

            if self
                .next_item
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some((cur, cur + 1));
            }
        }
    }

    fn claim_fallback_chunk(
        &self,
        is_fast_core: bool,
        is_driver: bool,
        total: usize,
        grain: usize,
        ecore_tail_reserve: usize,
    ) -> Option<(usize, usize)> {
        let start = if is_fast_core || is_driver {
            self.next_item.fetch_add(grain, Ordering::Relaxed)
        } else {
            let cutoff = total.saturating_sub(ecore_tail_reserve);
            let mut cur_next = self.next_item.load(Ordering::Relaxed);
            loop {
                if cur_next >= cutoff {
                    return None;
                }
                match self.next_item.compare_exchange_weak(
                    cur_next,
                    cur_next + grain,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break cur_next,
                    Err(actual) => cur_next = actual,
                }
            }
        };

        if start >= total {
            self.exhausted.store(true, Ordering::Release);
            return None;
        }

        let end = (start + grain).min(total);
        if end >= total {
            self.exhausted.store(true, Ordering::Release);
        }

        Some((start, end))
    }

    fn try_run_chunks_inner(
        &self,
        core: &SchedulerCore,
        mode: DrainMode,
        arena: &mut MemBuffer,
        mut measure_ns: Option<&mut u64>,
        mut ecore_gate: Option<&mut DeferredEcoreGate<'_>>,
    ) -> (bool, usize) {
        let DrainMode {
            lane_id,
            is_fast_core,
            is_driver,
            single_chunk_only,
        } = mode;
        if is_slot_active_on_current_thread(self)
            || self.exhausted.load(Ordering::Acquire)
            || self.stop.load(Ordering::Acquire)
        {
            return (false, 0);
        }

        let mut cur = self.control.load(Ordering::Acquire);
        let prev_in_flight = loop {
            if (cur & STATE_MASK) != SLOT_ACTIVE {
                return (false, 0);
            }
            match self.control.compare_exchange_weak(
                cur,
                cur + INFLIGHT_ONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break ((cur & INFLIGHT_MASK) >> INFLIGHT_SHIFT) as usize,
                Err(actual) => cur = actual,
            }
        };

        let mut in_flight = InFlight {
            slot: self,
            scratch_lane: None,
        };

        if !is_driver && !is_fast_core && !self.allow_ecores.load(Ordering::Acquire) {
            return (false, 0);
        }

        // SAFETY: We hold an `in_flight` count acquired while `state == SLOT_ACTIVE`, guaranteeing
        // `payload` is immutable and alive until `in_flight` drops.
        let payload = unsafe { &*self.payload.get() };
        if prev_in_flight >= payload.max_lanes {
            return (false, 0);
        }

        if !is_driver {
            let worker_dom = core.lane_domain_id(lane_id);
            if let Some(req_dom) = payload.allowed_domain
                && worker_dom != req_dom
            {
                return (false, 0);
            }
            if let Some(req_numa) = payload.allowed_numa
                && core.fast_domains[worker_dom].numa_node != req_numa
            {
                return (false, 0);
            }
        }

        let total = payload.total_items;
        let dynamic_tasks = payload.dynamic_tasks;
        let base_grain = if !is_driver && !is_fast_core {
            self.ecore_chunk_size.load(Ordering::Relaxed).max(1)
        } else {
            payload.grain
        };
        let func = payload.func.expect("active job slot has function");
        let arg = payload.arg;
        let scratch_req = payload.scratch_req;
        let priority = payload.priority;
        let cancel = &payload.cancel;
        let stop_on_cancel = payload.stop_on_cancel;
        let ecore_tail_reserve = if !is_driver && !is_fast_core {
            self.ecore_tail_reserve.load(Ordering::Relaxed)
        } else {
            0
        };
        let use_ranges = self.use_range_deques.load(Ordering::Acquire);

        if self.stop.load(Ordering::Acquire) {
            return (false, 0);
        }

        if stop_on_cancel && cancel.is_cancelled() {
            self.was_cancelled.store(true, Ordering::Release);
            self.stop.store(true, Ordering::Release);
            return (false, 0);
        }

        // For Executor callbacks, claim an exclusive cache-padded logical scratch lane once for
        // the entire in-slot drain, starting at `lane_id % limit` to hit our own private line.
        if payload.use_scratch_lanes {
            let limit = payload.max_lanes.min(self.scratch_lanes.len());
            if limit == 0 {
                return (false, 0);
            }

            let start_idx = lane_id % limit;
            let mut claimed = None;
            for step in 0..limit {
                let idx = (start_idx + step) % limit;
                let busy = &self.scratch_lanes[idx];
                if !busy.load(Ordering::Relaxed) && !busy.swap(true, Ordering::Acquire) {
                    claimed = Some(idx);
                    break;
                }
            }

            let Some(idx) = claimed else {
                return (false, 0);
            };
            in_flight.scratch_lane = Some(idx);
        }

        let effective_lane_id = in_flight.scratch_lane.unwrap_or(lane_id);
        let child_budget = payload.child_lane_budget;
        let propagate_nested_budget = !payload.use_scratch_lanes;
        let check_interactive_preempt =
            is_fast_core && priority == JobPriority::Batch && !payload.use_scratch_lanes;

        let active_fast = payload.max_lanes.min(core.fast_lanes()).max(1);
        let max_adaptive_grain =
            (total / active_fast.saturating_mul(4).max(1)).clamp(base_grain, 512);
        let use_adaptive = payload.adaptive_grain
            && !dynamic_tasks
            && use_ranges
            && (is_fast_core || is_driver)
            && !single_chunk_only
            && total >= 64
            && max_adaptive_grain > base_grain;

        let fast_home: Option<&AtomicU64> = if !dynamic_tasks
            && use_ranges
            && (is_fast_core || is_driver)
            && (is_driver || lane_id > 0)
            && lane_id < self.lane_ranges.len()
        {
            Some(&self.lane_ranges[lane_id])
        } else {
            None
        };

        let claim_with_grain = |cur_grain: usize| {
            let shape = RangeShape {
                total,
                grain: cur_grain,
                ecore_tail_reserve,
                allowed_domain: payload.allowed_domain,
                allowed_numa: payload.allowed_numa,
            };

            if let Some(home) = fast_home {
                let grain_u32 = (cur_grain as u32).max(1);
                if let Some(chunk) = Self::try_pop_home_range(
                    home,
                    grain_u32,
                    &self.active_nonempty_lanes,
                    &self.exhausted,
                ) {
                    return Some(chunk);
                }

                if self.active_nonempty_lanes.load(Ordering::Acquire) == 0 {
                    self.exhausted.store(true, Ordering::Release);
                    return None;
                }

                return self.claim_range_steal(core, mode, shape);
            }

            if dynamic_tasks {
                self.claim_dynamic_chunk()
            } else if use_ranges {
                self.claim_range_chunk(core, mode, shape)
            } else {
                self.claim_fallback_chunk(
                    is_fast_core,
                    is_driver,
                    total,
                    cur_grain,
                    ecore_tail_reserve,
                )
            }
        };

        let mut cur_grain = base_grain;
        let Some((mut start, mut end)) = claim_with_grain(cur_grain) else {
            return (false, 0);
        };

        ensure_arena_capacity(arena, scratch_req);

        let measure_work = measure_ns.is_some();
        let mut adaptive_active = use_adaptive;
        let mut total_executed = 0usize;

        let mut run_drain_loop = || {
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                loop {
                    let mut ctx = TaskContext {
                        stack: MemStack::new(arena),
                        lane_id: effective_lane_id,
                        is_fast_core,
                        cancel,
                    };

                    let need_ecore_probe = ecore_gate.as_deref().is_some_and(|g| !g.decided);
                    let chunk_t0 =
                        (measure_work || adaptive_active || need_ecore_probe).then(Instant::now);

                    // SAFETY: caller guarantees `func(arg, start, end, ctx)` is Sync and alive
                    // until `in_flight == 0`.
                    unsafe { func(arg, start, end, &mut ctx) };

                    let chunk_items = end - start;
                    total_executed += chunk_items;

                    if let Some(t0) = chunk_t0 {
                        let chunk_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;

                        if let Some(acc) = measure_ns.as_deref_mut() {
                            *acc = acc.saturating_add(chunk_ns);
                        }

                        if adaptive_active {
                            if chunk_ns >= 8_000 {
                                adaptive_active = false;
                            } else if chunk_ns < 500 {
                                cur_grain = cur_grain.saturating_mul(16).min(max_adaptive_grain);
                                if cur_grain >= max_adaptive_grain {
                                    adaptive_active = false;
                                }
                            } else {
                                let target = ((chunk_items as u64).saturating_mul(16_000)
                                    / chunk_ns)
                                    .clamp(cur_grain as u64, max_adaptive_grain as u64)
                                    as usize;
                                cur_grain = target;
                                adaptive_active = false;
                            }
                        }

                        if let Some(gate) = ecore_gate.as_deref_mut()
                            && !gate.decided
                        {
                            gate.probe_ns = gate.probe_ns.saturating_add(chunk_ns);
                            gate.probe_items = gate.probe_items.saturating_add(chunk_items);

                            if gate.probe_ns >= 4_000 || gate.probe_items >= 64 {
                                gate.decided = true;

                                if !self.exhausted.load(Ordering::Acquire)
                                    && !self.stop.load(Ordering::Acquire)
                                {
                                    let est_ns_per_item =
                                        gate.probe_ns / (gate.probe_items as u64).max(1);
                                    let approx_done =
                                        gate.probe_items.saturating_mul(gate.fast_limit_for_job);
                                    let rem_items =
                                        gate.total_items.saturating_sub(approx_done) as u64;
                                    let denom = 1_000u64
                                        .saturating_mul((gate.fast_limit_for_job as u64).max(1));
                                    let est_fast_rem_us =
                                        rem_items.saturating_mul(est_ns_per_item) / denom;

                                    if est_fast_rem_us >= gate.amortize_us {
                                        let can_wake = if let Some(scheduler) = gate.scheduler_opt {
                                            scheduler.ensure_ecores_started();
                                            true
                                        } else {
                                            core.ecore_wakers
                                                .iter()
                                                .all(|w| w.thread.get().is_some())
                                        };

                                        if can_wake {
                                            let ecore_grain =
                                                if gate.adaptive_grain && est_ns_per_item < 2_000 {
                                                    let target = 4_000u64 / est_ns_per_item.max(1);
                                                    (target as usize).clamp(gate.base_grain, 64)
                                                } else {
                                                    gate.base_grain
                                                };

                                            let tail_reserve = if gate.adaptive_grain
                                                && ecore_grain > gate.base_grain
                                            {
                                                gate.fast_lanes
                                                    .saturating_mul(ecore_grain)
                                                    .saturating_mul(4)
                                            } else {
                                                gate.fast_lanes.saturating_mul(ecore_grain)
                                            };

                                            self.ecore_chunk_size
                                                .store(ecore_grain, Ordering::Relaxed);
                                            self.ecore_tail_reserve
                                                .store(tail_reserve, Ordering::Relaxed);
                                            self.allow_ecores.store(true, Ordering::Release);
                                            core.ecore_batch_mask
                                                .fetch_or(gate.slot_bit, Ordering::SeqCst);
                                            core.wake_ecore_workers(gate.eff_needed);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if single_chunk_only || self.stop.load(Ordering::Acquire) {
                        break;
                    }

                    if stop_on_cancel && cancel.is_cancelled() {
                        self.was_cancelled.store(true, Ordering::Release);
                        self.stop.store(true, Ordering::Release);
                        break;
                    }

                    if check_interactive_preempt
                        && core.interactive_mask.load(Ordering::Acquire) != 0
                    {
                        break;
                    }

                    let Some((next_start, next_end)) = claim_with_grain(cur_grain) else {
                        break;
                    };
                    start = next_start;
                    end = next_end;
                }
            }));

            if let Err(err) = outcome {
                self.stop.store(true, Ordering::Release);
                let mut guard = self
                    .panic_payload
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if guard.is_none() {
                    *guard = Some(err);
                    self.has_panic.store(true, Ordering::Release);
                }
            }
        };

        // Install slot re-entrancy guard, parallel depth, ambient priority/cancel, and nested lane
        // budget once per in-slot drain rather than once per chunk (avoiding per-chunk TLS/Arc traffic).
        ActiveSlotFrame::run(self as *const JobSlot, || {
            let _depth = ParallelDepthGuard::enter();
            let _ambient = AmbientContextGuard::install(priority, cancel.clone());
            if propagate_nested_budget {
                with_fission_budget(child_budget, run_drain_loop);
            } else {
                run_drain_loop();
            }
        });

        (true, total_executed)
    }
}

/// RAII guard ensuring workers are fully drained and the [`JobSlot`] is returned even on unwind.
pub(super) struct SlotGuard<'a> {
    pub(super) core: &'a SchedulerCore,
    pub(super) slot: &'a JobSlot,
    pub(super) slot_idx: usize,
    pub(super) priority: JobPriority,
    pub(super) use_ecores: bool,
    pub(super) released: bool,
}

impl SlotGuard<'_> {
    pub(super) fn release_and_collect(&mut self) -> (bool, Option<Box<dyn Any + Send>>) {
        if self.released {
            return (false, None);
        }
        self.released = true;
        let bit = 1u64 << self.slot_idx;
        match self.priority {
            JobPriority::Interactive => {
                self.core.interactive_mask.fetch_and(!bit, Ordering::AcqRel);
            }
            JobPriority::Batch => {
                self.core.batch_mask.fetch_and(!bit, Ordering::AcqRel);
                if self.use_ecores || self.slot.allow_ecores.load(Ordering::Acquire) {
                    self.core.ecore_batch_mask.fetch_and(!bit, Ordering::AcqRel);
                }
            }
        }
        self.slot.exhausted.store(true, Ordering::Release);
        let mut cur = self.slot.control.load(Ordering::Acquire);
        loop {
            let draining = (cur & !STATE_MASK) | SLOT_DRAINING;
            match self.slot.control.compare_exchange_weak(
                cur,
                draining,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let mut spins = 0u32;
        while self.slot.in_flight_count() > 0 {
            if spins < DRIVER_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                self.slot.park_if_in_flight();
                spins = 0;
            }
        }
        // All workers have drained (`in_flight == 0` under `SLOT_DRAINING`), so reading status
        // and clearing panic/payload state is race-free.
        let was_cancelled = self.slot.was_cancelled.load(Ordering::Acquire);
        let panic_err = if self.slot.has_panic.load(Ordering::Acquire)
            && self.slot.has_panic.swap(false, Ordering::AcqRel)
        {
            self.slot
                .panic_payload
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
        } else {
            None
        };
        // SAFETY: `in_flight == 0` and state is `SLOT_DRAINING`, so no worker can enter.
        unsafe {
            let p = &mut *self.slot.payload.get();
            p.func = None;
            p.arg = std::ptr::null();
            p.cancel = CancelToken::None;
        }
        let cur = self.slot.control.load(Ordering::Relaxed);
        self.slot
            .control
            .store((cur & !STATE_MASK) | SLOT_FREE, Ordering::Release);
        (was_cancelled, panic_err)
    }
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        let _ = self.release_and_collect();
    }
}

fn run_inline_serial_range_core<F>(
    core: &SchedulerCore,
    n: usize,
    opts: &DispatchOptions,
    use_caller_stack: bool,
    record_autotune: bool,
    stop_on_cancel: bool,
    f: &F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, usize, &mut TaskContext<'_>) + Sync,
{
    let mut cancelled = false;
    let mut work_ns = 0u64;
    let min_bytes =
        if (use_caller_stack || is_in_parallel_scope()) && opts.scratch_req.size_bytes() == 0 {
            0
        } else {
            core.policy.worker_arena_bytes
        };

    let _ambient = AmbientContextGuard::install(opts.priority, opts.cancel.clone());
    with_driver_arena(min_bytes, opts.scratch_req, |arena| {
        let t0 = record_autotune.then(Instant::now);

        if stop_on_cancel && opts.cancel.is_cancelled() {
            cancelled = true;
            return;
        }

        let mut ctx = TaskContext {
            stack: MemStack::new(arena),
            lane_id: 0,
            is_fast_core: true,
            cancel: &opts.cancel,
        };
        f(0, n, &mut ctx);
        core.stats.fast_tasks.fetch_add(n as u64, Ordering::Relaxed);

        if stop_on_cancel && opts.cancel.is_cancelled() {
            cancelled = true;
        } else if let Some(start) = t0 {
            work_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        }
    });

    if cancelled {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        Err(Cancelled)
    } else {
        if record_autotune {
            report_autotune_sample(work_ns, n as u64);
        }
        Ok(())
    }
}

pub(super) fn par_for_each_core<F>(
    core: &Arc<SchedulerCore>,
    scheduler_opt: Option<&WorkScheduler>,
    n: usize,
    opts: DispatchOptions,
    allow_budgeted_nesting: bool,
    adaptive_grain: bool,
    f: F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    par_for_each_range_core(
        core,
        scheduler_opt,
        n,
        opts,
        allow_budgeted_nesting,
        true,
        adaptive_grain,
        |start, end, ctx| {
            // Hoist non-cancellable check outside the inner range loop so micro-item loops
            // never pay per-element TLS lookups when neither `CancelToken` nor scoped abort exists.
            if matches!(ctx.cancel_token(), CancelToken::None) && !has_active_scoped_abort() {
                for i in start..end {
                    f(i, ctx);
                }
            } else {
                for i in start..end {
                    if ctx.is_cancelled() {
                        break;
                    }

                    f(i, ctx);
                }
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn par_for_each_range_core<F>(
    core: &Arc<SchedulerCore>,
    scheduler_opt: Option<&WorkScheduler>,
    n: usize,
    mut opts: DispatchOptions,
    allow_budgeted_nesting: bool,
    stop_on_cancel: bool,
    adaptive_grain: bool,
    f: F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, usize, &mut TaskContext<'_>) + Sync,
{
    let record_autotune = take_active_autotune_flag();

    if n == 0 {
        return Ok(());
    }

    if matches!(opts.cancel, CancelToken::None) {
        let ambient = current_ambient_cancel();
        if !matches!(ambient, CancelToken::None) {
            opts.cancel = ambient;
        }
    }

    if stop_on_cancel && opts.cancel.is_cancelled() {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        return Err(Cancelled);
    }

    match opts.priority {
        JobPriority::Interactive => {
            core.stats.interactive_jobs.fetch_add(1, Ordering::Relaxed);
        }
        JobPriority::Batch => {
            core.stats.batch_jobs.fetch_add(1, Ordering::Relaxed);
        }
    }

    let fast_lanes = core.fast_lanes();
    let eff_bg = core.eff_bg();
    let arbiter = core.arbiter();
    let batch_limits =
        (opts.priority == JobPriority::Batch).then(|| arbiter.batch_dispatch_limits(&core.policy));
    let arbiter_leased_batch = batch_limits.is_some_and(|l| l.lease_active);
    let reserved_super = batch_limits.map_or(0, |l| l.reserved_super_lanes);
    let fast_limit_for_job = batch_limits.map_or(fast_lanes, |l| l.fast_lane_cap.min(fast_lanes));

    let mut max_lanes = opts.max_lanes.unwrap_or(usize::MAX);
    if let Some(limits) = batch_limits
        && let Some(cap) = limits.effective_lane_cap(opts.fast_cores_only)
    {
        max_lanes = max_lanes.min(cap);
        arbiter.record_batch_lane_cap();
    }
    if let Some(cap) = current_lane_cap() {
        max_lanes = max_lanes.min(cap);
    }
    if is_in_parallel_scope() && !allow_budgeted_nesting {
        max_lanes = max_lanes.min(current_fission_budget().max(1));
    }

    let (driver_lane_id, driver_is_fast) = current_thread_lane_for(core);
    let caller_domain = core.lane_domain_id(driver_lane_id);

    let (allowed_domain, allowed_numa) = match opts.locality {
        LocalityPolicy::LocalDomain => (Some(caller_domain), None),
        LocalityPolicy::LocalNuma => (None, Some(core.fast_domains[caller_domain].numa_node)),
        LocalityPolicy::Auto | LocalityPolicy::AllDomains => (None, None),
    };

    match opts.locality {
        LocalityPolicy::LocalDomain => {
            opts.fast_cores_only = true;
            max_lanes = max_lanes.min(core.domain_fast_lanes(caller_domain));
        }
        LocalityPolicy::LocalNuma => {
            opts.fast_cores_only = true;
            max_lanes = max_lanes.min(core.numa_fast_lanes(caller_domain));
        }
        LocalityPolicy::Auto | LocalityPolicy::AllDomains => {}
    }

    let grain = opts.grain.max(1);
    let num_chunks = n.div_ceil(grain);

    if max_lanes <= 1 || num_chunks <= 1 || core.fast_wakers.is_empty() {
        return run_inline_serial_range_core(
            core,
            n,
            &opts,
            allow_budgeted_nesting,
            record_autotune,
            stop_on_cancel,
            &f,
        );
    }

    let Some(slot_idx) = core.acquire_slot(opts.priority) else {
        return run_inline_serial_range_core(
            core,
            n,
            &opts,
            allow_budgeted_nesting,
            record_autotune,
            stop_on_cancel,
            &f,
        );
    };

    let ecores_eligible = opts.priority == JobPriority::Batch
        && !opts.fast_cores_only
        && eff_bg > 0
        && max_lanes > fast_limit_for_job
        && num_chunks > fast_lanes
        && core.policy.should_use_ecores(n, opts.est_task_us)
        && (scheduler_opt.is_some() || core.ecore_wakers.iter().all(|w| w.thread.get().is_some()));

    let slots = match opts.priority {
        JobPriority::Interactive => &core.interactive_slots[..],
        JobPriority::Batch => &core.batch_slots[..],
    };
    let slot = &slots[slot_idx];

    unsafe fn range_trampoline<F: Fn(usize, usize, &mut TaskContext<'_>) + Sync>(
        arg: *const (),
        start: usize,
        end: usize,
        ctx: &mut TaskContext<'_>,
    ) {
        // SAFETY: `arg` points to caller's `&F` which stays live until `in_flight == 0`.
        let f = unsafe { &*arg.cast::<F>() };
        f(start, end, ctx);
    }

    let use_range_deques = n <= u32::MAX as usize;
    slot.use_range_deques
        .store(use_range_deques, Ordering::Relaxed);
    slot.active_nonempty_lanes.store(0, Ordering::Relaxed);
    slot.next_item.store(0, Ordering::Relaxed);
    slot.exhausted.store(false, Ordering::Relaxed);
    slot.stop.store(false, Ordering::Relaxed);

    let domain_allowed = |dom_idx: usize| -> bool {
        if let Some(req_dom) = allowed_domain
            && dom_idx != req_dom
        {
            return false;
        }
        if let Some(req_numa) = allowed_numa
            && core.fast_domains[dom_idx].numa_node != req_numa
        {
            return false;
        }
        true
    };

    if use_range_deques {
        let range_len = slot.lane_ranges.len();
        let clear_if_nonempty = |r: &AtomicU64| {
            let (cur, end) = unpack_range(r.load(Ordering::Relaxed));
            if cur < end {
                r.store(pack_range(0, 0), Ordering::Relaxed);
            }
        };

        // Under `LocalDomain` / `LocalNuma`, touch ONLY the allowed domain(s)' `lane_ranges` so
        // remote CCDs / NUMA nodes suffer zero Infinity Fabric cache-line reads or RFO writes.
        // Under `AllDomains`, test `cur < end` (not `!= 0`, since drained ranges hold `(e, e)`).
        if allowed_domain.is_none() && allowed_numa.is_none() {
            for r in &slot.lane_ranges[..] {
                clear_if_nonempty(r);
            }
        } else {
            if driver_is_fast && driver_lane_id < range_len {
                clear_if_nonempty(&slot.lane_ranges[driver_lane_id]);
            }
            for (dom_idx, dom) in core.fast_domains.iter().enumerate() {
                if !domain_allowed(dom_idx) {
                    continue;
                }
                let end_lane = dom.lane_end.min(range_len);
                for r in &slot.lane_ranges[dom.lane_start..end_lane] {
                    clear_if_nonempty(r);
                }
            }
        }

        let target_home_lanes = max_lanes.min(fast_limit_for_job).min(num_chunks).max(1);

        // Pass 1 (zero allocations): count eligible fast lanes in locality order.
        let mut eligible_count = 0usize;
        if driver_is_fast && driver_lane_id < range_len {
            eligible_count += 1;
        }
        for &dom_idx in &core.fast_domains[caller_domain].victim_domains[..] {
            if eligible_count >= target_home_lanes {
                break;
            }
            if !domain_allowed(dom_idx) {
                continue;
            }
            let dom = &core.fast_domains[dom_idx];
            let end_lane = dom.lane_end.min(range_len);
            for lane in dom.lane_start..end_lane {
                if eligible_count >= target_home_lanes {
                    break;
                }
                if lane == driver_lane_id && driver_is_fast {
                    continue;
                }
                if arbiter_leased_batch && lane > 0 && lane <= reserved_super {
                    continue;
                }
                eligible_count += 1;
            }
        }
        let eligible_count = eligible_count.max(1);

        // Pass 2 (zero allocations): assign deterministic contiguous home ranges across eligible
        // lanes starting in `caller_domain` (preserving L2/L3/NUMA affinity across barriers).
        let mut pos = 0usize;
        let mut initial_nonempty = 0usize;
        let assign = |lane: usize, pos: &mut usize, nonempty: &mut usize| {
            let chunk_lo = boundary(*pos, num_chunks, eligible_count);
            let chunk_hi = boundary(*pos + 1, num_chunks, eligible_count);
            let item_lo = (chunk_lo * grain).min(n) as u32;
            let item_hi = (chunk_hi * grain).min(n) as u32;
            slot.lane_ranges[lane].store(pack_range(item_lo, item_hi), Ordering::Relaxed);
            if item_lo < item_hi {
                *nonempty += 1;
            }
            *pos += 1;
        };

        if driver_is_fast && driver_lane_id < range_len {
            assign(driver_lane_id, &mut pos, &mut initial_nonempty);
        }
        for &dom_idx in &core.fast_domains[caller_domain].victim_domains[..] {
            if pos >= eligible_count {
                break;
            }
            if !domain_allowed(dom_idx) {
                continue;
            }
            let dom = &core.fast_domains[dom_idx];
            let end_lane = dom.lane_end.min(range_len);
            for lane in dom.lane_start..end_lane {
                if pos >= eligible_count {
                    break;
                }
                if lane == driver_lane_id && driver_is_fast {
                    continue;
                }
                if arbiter_leased_batch && lane > 0 && lane <= reserved_super {
                    continue;
                }
                assign(lane, &mut pos, &mut initial_nonempty);
            }
        }
        if pos == 0 {
            slot.lane_ranges[0].store(pack_range(0, n as u32), Ordering::Relaxed);
            initial_nonempty = 1;
        }
        slot.active_nonempty_lanes
            .store(initial_nonempty, Ordering::Relaxed);
    }

    if slot.has_panic.load(Ordering::Acquire) && slot.has_panic.swap(false, Ordering::AcqRel) {
        let mut guard = slot
            .panic_payload
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    slot.was_cancelled.store(false, Ordering::Relaxed);
    slot.allow_ecores.store(false, Ordering::Relaxed);
    slot.ecore_chunk_size.store(grain, Ordering::Relaxed);
    slot.ecore_tail_reserve
        .store(fast_lanes.saturating_mul(grain), Ordering::Relaxed);

    let pool_cap = if ecores_eligible {
        fast_limit_for_job + eff_bg
    } else {
        fast_limit_for_job
    };
    let active_outer_lanes = max_lanes.min(pool_cap).max(1);
    let child_lane_budget = if num_chunks >= active_outer_lanes {
        1
    } else {
        (active_outer_lanes / num_chunks).max(1)
    };

    // SAFETY: slot state is `SLOT_RESERVED` with `in_flight == 0`, so we have exclusive access.
    unsafe {
        *slot.payload.get() = JobPayload {
            func: Some(range_trampoline::<F>),
            arg: (&f as *const F).cast(),
            total_items: n,
            dynamic_tasks: false,
            grain,
            adaptive_grain,
            max_lanes,
            use_scratch_lanes: allow_budgeted_nesting,
            stop_on_cancel,
            child_lane_budget,
            allowed_domain,
            allowed_numa,
            scratch_req: opts.scratch_req,
            priority: opts.priority,
            cancel: opts.cancel.clone(),
        };
    }

    let bit = 1u64 << slot_idx;
    let cur_ctrl = slot.control.load(Ordering::Relaxed);
    let next_epoch = cur_ctrl.wrapping_add(EPOCH_ONE) & !((1u64 << EPOCH_SHIFT) - 1);
    slot.control
        .store(next_epoch | SLOT_ACTIVE, Ordering::Release);

    match opts.priority {
        JobPriority::Interactive => {
            core.interactive_mask.fetch_or(bit, Ordering::SeqCst);
        }
        JobPriority::Batch => {
            core.batch_mask.fetch_or(bit, Ordering::SeqCst);
        }
    }

    let _trace_dispatch = cauldrun_core::trace::TraceSpan::enter(
        cauldrun_core::trace::TraceEventKind::Dispatch,
        u32::from(opts.priority == JobPriority::Interactive),
        n as u64,
    );

    let mut guard = SlotGuard {
        core,
        slot,
        slot_idx,
        priority: opts.priority,
        use_ecores: false,
        released: false,
    };

    let fast_needed = num_chunks
        .saturating_sub(1)
        .min(max_lanes.saturating_sub(1))
        .min(fast_limit_for_job.saturating_sub(1));
    let min_waker = if arbiter_leased_batch {
        reserved_super
    } else {
        0
    };
    core.wake_fast_workers_locality(
        caller_domain,
        min_waker,
        fast_needed,
        allowed_domain,
        allowed_numa,
    );

    let mut ecore_gate = ecores_eligible.then(|| {
        let amortize_us = if core.policy.ecore_min_task_us < 100 {
            core.policy.ecore_min_task_us
        } else {
            core.policy.ecore_min_task_us.saturating_mul(2)
        };
        let eff_needed = num_chunks
            .saturating_sub(fast_limit_for_job)
            .min(max_lanes.saturating_sub(fast_limit_for_job));

        DeferredEcoreGate {
            scheduler_opt,
            slot_bit: bit,
            total_items: n,
            base_grain: grain,
            fast_lanes,
            fast_limit_for_job,
            eff_needed,
            adaptive_grain,
            amortize_us,
            probe_ns: 0,
            probe_items: 0,
            decided: false,
        }
    });

    let _scheduler_scope = CurrentSchedulerGuard::enter_driver(core);
    let min_driver_bytes = if allow_budgeted_nesting && opts.scratch_req.size_bytes() == 0 {
        0
    } else {
        core.policy.worker_arena_bytes
    };
    let mut driver_slot_ns = 0u64;
    let mut driver_slot_items = 0u64;

    with_driver_arena(min_driver_bytes, opts.scratch_req, |arena| {
        let mut driver_items = 0u64;
        let mut drive_spins = 0u32;

        loop {
            if stop_on_cancel && opts.cancel.is_cancelled() {
                slot.was_cancelled.store(true, Ordering::Release);
                slot.stop.store(true, Ordering::Release);
                break;
            }

            if !allow_budgeted_nesting
                && driver_is_fast
                && opts.priority == JobPriority::Batch
                && core.interactive_mask.load(Ordering::Acquire) != 0
            {
                let helped = core.try_run_interactive_task(driver_lane_id, arena);
                if helped > 0 {
                    driver_items += helped as u64;
                    drive_spins = 0;
                    continue;
                }
            }

            let (worked, items) = slot.try_drain_driver(
                core,
                driver_lane_id,
                driver_is_fast,
                arena,
                record_autotune.then_some(&mut driver_slot_ns),
                ecore_gate.as_mut(),
            );
            if worked {
                driver_items += items as u64;
                driver_slot_items += items as u64;
                drive_spins = 0;
                continue;
            }

            let done = if use_range_deques {
                slot.exhausted.load(Ordering::Acquire) || slot.stop.load(Ordering::Acquire)
            } else {
                slot.next_item.load(Ordering::Acquire) >= n || slot.stop.load(Ordering::Acquire)
            };
            if done {
                break;
            }

            if stop_on_cancel && opts.cancel.is_cancelled() {
                slot.was_cancelled.store(true, Ordering::Release);
                slot.stop.store(true, Ordering::Release);
                break;
            }

            if drive_spins < 256 {
                std::hint::spin_loop();
                drive_spins += 1;
            } else {
                thread::yield_now();
            }
        }

        let mut spins = 0u32;
        while slot.in_flight_count() > 0 {
            if !allow_budgeted_nesting
                && driver_is_fast
                && opts.priority == JobPriority::Batch
                && core.interactive_mask.load(Ordering::Acquire) != 0
            {
                let helped = core.try_run_interactive_task(driver_lane_id, arena);
                if helped > 0 {
                    driver_items += helped as u64;
                    spins = 0;
                    continue;
                }
            }

            if spins < DRIVER_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                slot.park_if_in_flight();
                spins = 0;
            }
        }

        if driver_items > 0 {
            if driver_is_fast {
                core.stats
                    .fast_tasks
                    .fetch_add(driver_items, Ordering::Relaxed);
            } else {
                core.stats
                    .ecore_tasks
                    .fetch_add(driver_items, Ordering::Relaxed);
            }
        }
    });

    let (slot_cancelled, panic_err) = guard.release_and_collect();
    drop(guard);
    let cancelled = stop_on_cancel && (slot_cancelled || opts.cancel.is_cancelled());

    if let Some(payload) = panic_err {
        resume_unwind(payload);
    }
    if cancelled {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        return Err(Cancelled);
    }
    if record_autotune {
        report_autotune_sample(driver_slot_ns, driver_slot_items);
    }
    Ok(())
}

fn par_for_each_fission_core<F>(core: &Arc<SchedulerCore>, n: usize, opts: DispatchOptions, f: F)
where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    let priority = opts.priority;
    with_ambient_context(priority, CancelToken::None, || {
        par_for_each_core(
            core,
            None,
            n,
            opts.with_cancel(CancelToken::None),
            true,
            false,
            f,
        )
    })
    .expect("non-cancellable Executor fission dispatch cannot be cancelled");
}

/// Zero-allocation lane-capped scheduler partition implementing [`ParallelBackend`].
pub struct SchedulerPartition {
    core: Arc<SchedulerCore>,
    table_base: *const SchedulerPartition,
    lanes: usize,
    fast_only: bool,
}

// SAFETY: `core` is `Arc<SchedulerCore>` (`Send + Sync`), and `table_base` points into
// the immutable `Box<[SchedulerPartition]>` owned by the `WorkScheduler` from which any
// `&'a SchedulerPartition` is borrowed.
unsafe impl Send for SchedulerPartition {}
unsafe impl Sync for SchedulerPartition {}

impl std::fmt::Debug for SchedulerPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchedulerPartition")
            .field("lanes", &self.lanes)
            .field("fast_only", &self.fast_only)
            .finish()
    }
}

/// Heap-owned table of [`SchedulerPartition`] entries whose self-referential `table_base`
/// pointers remain provenance-valid across moves of the owning [`WorkScheduler`].
pub(super) struct SchedulerPartitionTable {
    ptr: NonNull<[SchedulerPartition]>,
}

// SAFETY: `SchedulerPartitionTable` exclusively owns an immutable `[SchedulerPartition]` slice,
// and `SchedulerPartition` is `Send + Sync`.
unsafe impl Send for SchedulerPartitionTable {}
unsafe impl Sync for SchedulerPartitionTable {}

impl Deref for SchedulerPartitionTable {
    type Target = [SchedulerPartition];

    #[inline]
    fn deref(&self) -> &[SchedulerPartition] {
        // SAFETY: `self.ptr` points to a live heap slice until `Drop`.
        unsafe { self.ptr.as_ref() }
    }
}

impl Drop for SchedulerPartitionTable {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was produced by `Box::into_raw` and is exclusively owned by `self`.
        unsafe {
            drop(Box::from_raw(self.ptr.as_ptr()));
        }
    }
}

impl SchedulerPartition {
    /// Total execution lanes in this partition (calling thread + background workers).
    #[inline]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub(super) fn build_table(
        core: &Arc<SchedulerCore>,
        bg_lanes: usize,
        fast_only: bool,
    ) -> SchedulerPartitionTable {
        // Keep a serial partition too. Lane limits must preserve backend capabilities.
        let raw: *mut [Self] = Box::into_raw(
            (0..=bg_lanes)
                .map(|idx| Self {
                    core: Arc::clone(core),
                    table_base: std::ptr::null(),
                    lanes: idx + 1,
                    fast_only,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let len = raw.len();
        let base: *mut Self = raw.cast::<Self>();
        for i in 0..len {
            // SAFETY: `i < len`, we exclusively own `raw`, and raw-pointer initialization avoids
            // creating `&mut [Self]` that would invalidate `table_base` under Stacked/Tree Borrows.
            unsafe {
                let entry = base.add(i);
                std::ptr::addr_of_mut!((*entry).table_base).write(base.cast_const());
            }
        }
        // SAFETY: `Box::into_raw` never returns null.
        SchedulerPartitionTable {
            ptr: unsafe { NonNull::new_unchecked(raw) },
        }
    }

    #[inline]
    fn sub_lanes(&self, sub_lanes: usize) -> Option<&Self> {
        if sub_lanes == 0 || sub_lanes > self.lanes || self.table_base.is_null() {
            None
        } else {
            // SAFETY: `table_base` points to index 0 (`lanes == 1`) of the live
            // `Box<[SchedulerPartition]>` containing `self` at index `self.lanes - 1`.
            Some(unsafe { &*self.table_base.add(sub_lanes - 1) })
        }
    }
}

impl ParallelBackend for SchedulerPartition {
    #[inline]
    fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        in_scheduler_scope(&self.core)
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        super::is_ambient_cancelled()
    }

    #[inline]
    fn matrix_governor(&self) -> Option<&dyn cauldrun_core::MatrixUnitGovernor> {
        Some(self.core.governor())
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }
        let lo = boundary(part_index, self.lanes, total_parts);
        let hi = boundary(part_index + 1, self.lanes, total_parts);
        let share = hi.saturating_sub(lo);
        self.sub_lanes(share.max(1))
            .map(|p| p as &dyn ParallelBackend)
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
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };
        if n == 1 {
            let exec = self
                .sub_lanes(effective_lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));
            f(0, exec, stack);
            return;
        }
        if effective_lanes <= 1 {
            for i in 0..n {
                f(i, Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            }
            return;
        }
        let (buf, stride) = lane_storage(stack, effective_lanes);
        let base = SyncMutPtr::new(buf.as_mut_ptr());
        let opts = if self.fast_only {
            DispatchOptions::from_ambient_fast()
        } else {
            DispatchOptions::from_ambient_batch(self.core.policy.ecore_min_task_us.max(500))
        };
        // No worker-arena request. The caller has already supplied storage.
        let opts = opts.with_max_lanes(effective_lanes).with_grain(1);
        par_for_each_fission_core(&self.core, n, opts, |i, ctx| {
            let (lo, hi) = if n < effective_lanes {
                (
                    boundary(i, effective_lanes, n),
                    boundary(i + 1, effective_lanes, n),
                )
            } else {
                (ctx.lane_id, ctx.lane_id + 1)
            };
            let lanes = hi - lo;
            let exec = self
                .sub_lanes(lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));
            // SAFETY: for fewer tasks than lanes each index is claimed once
            // and owns a disjoint range. Otherwise JobSlot holds an exclusive
            // logical lane until this callback returns, even on panic. Inline
            // fallback only uses lane 0. Both ranges lie within buf and the
            // dispatch drains every callback before ending its borrow.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(base.as_ptr().add(lo * stride), lanes * stride)
            };
            with_fission_budget(lanes, || f(i, exec, MemStack::new(slice)));
        });
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };
        if effective_lanes <= 1 {
            left(Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            right(Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            return;
        }

        let left_lanes = effective_lanes / 2;
        let right_lanes = effective_lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));

        let (buf, stride) = lane_storage(stack, effective_lanes);
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);

        let opts = DispatchOptions::from_ambient_fast()
            .with_cancel(CancelToken::None)
            .with_max_lanes(2)
            .with_grain(1);

        struct SyncCell<T>(UnsafeCell<Option<T>>);
        impl<T> SyncCell<T> {
            #[inline]
            fn get(&self) -> *mut Option<T> {
                self.0.get()
            }
        }
        // SAFETY: slot 0 is exclusively accessed by task index 0, slot 1 by task index 1,
        // and `par_for_each_fission_core` joins all lanes before returning.
        unsafe impl<T: Send> Sync for SyncCell<T> {}

        let left_cell = SyncCell(UnsafeCell::new(Some((left, left_buf))));
        let right_cell = SyncCell(UnsafeCell::new(Some((right, right_buf))));
        par_for_each_fission_core(&self.core, 2, opts, |idx, _ctx| {
            if idx == 0 {
                // SAFETY: unique task index 0 owns `left_cell`.
                let (func, lbuf) = unsafe { (*left_cell.get()).take().expect("join left") };
                with_fission_budget(left_lanes, || {
                    func(left_exec, MemStack::new(lbuf));
                });
            } else {
                // SAFETY: unique task index 1 owns `right_cell`.
                let (func, rbuf) = unsafe { (*right_cell.get()).take().expect("join right") };
                with_fission_budget(right_lanes, || {
                    func(right_exec, MemStack::new(rbuf));
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::SLOTS_PER_LANE;
    use crate::scheduler::tests::test_policy;
    use crate::scheduler::{
        CancelToken, Cancelled, DispatchOptions, JobPriority, WorkScheduler,
        current_ambient_priority, is_ambient_cancelled, with_ambient_context,
    };
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn rapid_slot_reuse_5000_micro_barriers_zero_aba_or_hang() {
        let scheduler = WorkScheduler::with_policy(test_policy(6, 0));
        let mut buf = vec![0usize; 16];
        for iter in 0..5_000usize {
            scheduler
                .par_chunks_mut(
                    &mut buf,
                    2,
                    DispatchOptions::interactive(),
                    |base, slice, _| {
                        for (k, v) in slice.iter_mut().enumerate() {
                            *v = iter + base + k;
                        }
                    },
                )
                .unwrap();
            assert_eq!(buf[0], iter);
            assert_eq!(buf[15], iter + 15);
        }
    }

    #[test]
    fn workers_inherit_slot_ambient_priority() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let worker_runs = AtomicUsize::new(0);
        scheduler
            .par_for_each_with_options(
                32,
                DispatchOptions::interactive().with_grain(1),
                |_, ctx| {
                    assert_eq!(
                        current_ambient_priority(),
                        Some(JobPriority::Interactive),
                        "lane {} must observe Interactive ambient priority",
                        ctx.lane_id
                    );
                    if ctx.lane_id > 0 {
                        worker_runs.fetch_add(1, Ordering::Relaxed);
                    }
                    thread::sleep(Duration::from_micros(100));
                },
            )
            .unwrap();
        assert!(
            worker_runs.load(Ordering::Relaxed) > 0,
            "expected at least one background worker to participate"
        );

        let batch_worker_runs = AtomicUsize::new(0);
        scheduler
            .par_for_each_with_options(
                32,
                DispatchOptions::batch(100).fast_only().with_grain(1),
                |_, ctx| {
                    assert_eq!(
                        current_ambient_priority(),
                        Some(JobPriority::Batch),
                        "lane {} must observe Batch ambient priority",
                        ctx.lane_id
                    );
                    if ctx.lane_id > 0 {
                        batch_worker_runs.fetch_add(1, Ordering::Relaxed);
                    }
                    thread::sleep(Duration::from_micros(100));
                },
            )
            .unwrap();
        assert!(batch_worker_runs.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn cancelled_batch_driver_helping_interactive_job_does_not_leak_cancel() {
        let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(3, 0)));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let batch_token = CancelToken::flag(Arc::clone(&cancel_flag));

        let batch_in_flight = Arc::new(AtomicBool::new(false));
        let ui_started = Arc::new(AtomicBool::new(false));
        let ui_saw_cancel = Arc::new(AtomicBool::new(false));
        let ui_wrong_prio = Arc::new(AtomicBool::new(false));

        let s_ui = Arc::clone(&scheduler);
        let bif = Arc::clone(&batch_in_flight);
        let cf = Arc::clone(&cancel_flag);
        let us = Arc::clone(&ui_started);
        let usc = Arc::clone(&ui_saw_cancel);
        let uwp = Arc::clone(&ui_wrong_prio);

        let ui_thread = thread::spawn(move || {
            while !bif.load(Ordering::Acquire) {
                thread::yield_now();
            }
            cf.store(true, Ordering::Release);
            us.store(true, Ordering::Release);
            for _ in 0..8 {
                s_ui.par_for_each_with_options(
                    16,
                    DispatchOptions::interactive().with_grain(1),
                    |_, ctx| {
                        if is_ambient_cancelled() || ctx.is_cancelled() {
                            usc.store(true, Ordering::SeqCst);
                        }
                        if current_ambient_priority() != Some(JobPriority::Interactive) {
                            uwp.store(true, Ordering::SeqCst);
                        }
                        thread::sleep(Duration::from_micros(50));
                    },
                )
                .unwrap();
            }
        });

        let res = with_ambient_context(JobPriority::Batch, batch_token.clone(), || {
            scheduler.par_for_each_with_options(
                16,
                DispatchOptions::batch(100)
                    .fast_only()
                    .with_cancel(batch_token)
                    .with_grain(1),
                |_, ctx| {
                    if ctx.lane_id > 0 {
                        batch_in_flight.store(true, Ordering::Release);
                        // Hold this worker briefly so the cancelled driver stays in its drain
                        // loop and helps the concurrent Interactive job.
                        thread::sleep(Duration::from_millis(5));
                    } else {
                        while !ui_started.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    }
                },
            )
        });
        assert_eq!(res, Err(Cancelled));
        ui_thread.join().unwrap();

        assert!(
            !ui_saw_cancel.load(Ordering::SeqCst),
            "cancelled Batch driver must never leak ambient cancellation into Interactive jobs"
        );
        assert!(
            !ui_wrong_prio.load(Ordering::SeqCst),
            "Interactive job must always observe Interactive ambient priority"
        );
    }

    #[test]
    fn repeated_panics_across_slot_reuse_never_drop_panic_payload() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        // Exceed `SLOTS_PER_LANE` to guarantee slots are repeatedly reused after panics.
        for round in 0..(SLOTS_PER_LANE + 4) {
            let res = catch_unwind(AssertUnwindSafe(|| {
                scheduler.par_for_each_indexed(16, JobPriority::Interactive, |i, _| {
                    if i == round % 16 {
                        panic!("round {round} panic");
                    }
                });
            }));
            assert!(res.is_err(), "panic in round {round} must not be swallowed");
        }
        // Verify slots remain healthy afterwards.
        let sum: usize = scheduler
            .par_map_indexed(32, JobPriority::Interactive, |i, _| i + 1)
            .into_iter()
            .sum();
        assert_eq!(sum, (1..=32).sum::<usize>());
    }

    #[test]
    fn driver_parks_and_wakes_cleanly_on_skewed_tail() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let completed = AtomicUsize::new(0);

        for _ in 0..3 {
            completed.store(0, Ordering::Relaxed);
            scheduler.par_for_each_indexed(8, JobPriority::Batch, |i, ctx| {
                if ctx.lane_id > 0 && i == 1 {
                    thread::sleep(Duration::from_millis(15));
                }
                completed.fetch_add(1, Ordering::Relaxed);
            });

            assert_eq!(completed.load(Ordering::Acquire), 8);
        }

        // Confirm no slot retains a stale `driver_waiting` flag or thread handle.
        for slot in &scheduler.core.batch_slots[..] {
            assert!(!slot.driver_waiting.load(Ordering::Acquire));
            assert!(slot.driver_waiter.lock().unwrap().is_none());
        }
    }

    #[test]
    fn batch_driver_helps_interactive_mid_batch_before_exhausting_batch() {
        let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(2, 0)));
        let driver_tid = thread::current().id();
        let driver_in_first_chunk = Arc::new(AtomicBool::new(false));
        let ui_ready = Arc::new(AtomicBool::new(false));
        let driver_helped_ui_early = Arc::new(AtomicBool::new(false));
        let batch_items_done = Arc::new(AtomicUsize::new(0));

        let s_ui = Arc::clone(&scheduler);
        let dfc = Arc::clone(&driver_in_first_chunk);
        let ur = Arc::clone(&ui_ready);
        let dhu = Arc::clone(&driver_helped_ui_early);
        let bid = Arc::clone(&batch_items_done);

        let ui_thread = thread::spawn(move || {
            while !dfc.load(Ordering::Acquire) {
                thread::yield_now();
            }

            let ui_started = AtomicBool::new(false);
            s_ui.par_for_each_with_options(
                32,
                DispatchOptions::interactive().with_grain(1),
                |_, _| {
                    if !ui_started.swap(true, Ordering::AcqRel) {
                        ur.store(true, Ordering::Release);
                    }
                    if thread::current().id() == driver_tid && bid.load(Ordering::Acquire) < 16 {
                        dhu.store(true, Ordering::SeqCst);
                    }
                    if !dhu.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(2));
                    }
                },
            )
            .unwrap();
        });

        scheduler
            .par_for_each_with_options(
                16,
                DispatchOptions::batch(100).fast_only().with_grain(1),
                |_, ctx| {
                    if ctx.lane_id == 0 && !driver_in_first_chunk.swap(true, Ordering::AcqRel) {
                        while !ui_ready.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    } else if ctx.lane_id > 0 {
                        while !ui_ready.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                        if !driver_helped_ui_early.load(Ordering::Acquire) {
                            thread::sleep(Duration::from_millis(2));
                        }
                    }
                    batch_items_done.fetch_add(1, Ordering::AcqRel);
                },
            )
            .unwrap();

        ui_thread.join().unwrap();

        assert_eq!(batch_items_done.load(Ordering::Acquire), 16);
        assert!(
            driver_helped_ui_early.load(Ordering::SeqCst),
            "Batch driver should help Interactive work between batch chunks"
        );
    }

    #[test]
    fn ecore_tail_reserve_scales_with_grain() {
        let mut policy = test_policy(2, 2);
        policy.ecore_min_batch_items = 4;
        policy.ecore_min_task_us = 100;
        let scheduler = WorkScheduler::with_policy(policy);

        // `num_chunks == 2 <= fast_lanes` must not even spawn E-cores.
        scheduler
            .par_for_each_with_options(16, DispatchOptions::batch(500).with_grain(8), |_, _| {})
            .unwrap();
        assert!(!scheduler.ecores_spawned());

        // With `n = 48, grain = 8, fast_lanes = 2`, the final `2 * 8 = 16` items (`32..48`)
        // must remain strictly reserved for fast cores.
        let ecore_touched_tail = AtomicBool::new(false);
        scheduler
            .par_for_each_with_options(48, DispatchOptions::batch(500).with_grain(8), |i, ctx| {
                if !ctx.is_fast_core && i >= 32 {
                    ecore_touched_tail.store(true, Ordering::SeqCst);
                }
                if ctx.is_fast_core {
                    thread::sleep(Duration::from_micros(200));
                }
            })
            .unwrap();

        assert!(scheduler.ecores_spawned());
        assert!(
            !ecore_touched_tail.load(Ordering::SeqCst),
            "E-cores must never steal chunks inside `fast_lanes * grain` tail reserve"
        );
    }

    #[test]
    fn home_ranges_preserve_lane_affinity_and_steal_under_skew() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));

        // Warm workers so all 4 lanes are spinning before measuring affinity.
        scheduler.par_for_each_indexed(32, JobPriority::Interactive, |_, _| {});

        // Under extreme single-lane skew (item 0 sleeps 15 ms in lane 0's home range),
        // peer lanes must half-steal lane 0's remaining items with zero duplicates or misses.
        let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        let stolen_from_home0 = AtomicUsize::new(0);

        scheduler
            .par_for_each_with_options(
                64,
                DispatchOptions::interactive().with_grain(1),
                |i, ctx| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                    if i == 0 {
                        thread::sleep(Duration::from_millis(15));
                    } else if i < 16 && ctx.lane_id > 0 {
                        stolen_from_home0.fetch_add(1, Ordering::Relaxed);
                    }
                },
            )
            .unwrap();

        for (i, h) in hits.iter().enumerate() {
            assert_eq!(
                h.load(Ordering::Acquire),
                1,
                "index {i} must be executed exactly once"
            );
        }
        assert!(
            stolen_from_home0.load(Ordering::Acquire) > 0,
            "sibling lanes should steal remaining items from stalled lane 0 home range"
        );
    }

    #[test]
    fn multi_domain_numa_locality_policies_and_tree_wakeup() {
        use crate::scheduler::LocalityPolicy;

        // 16 fast lanes arranged as 2 NUMA nodes x 2 CCD domains x 4 cores each.
        let policy = test_policy(16, 0).with_fast_domains(vec![4, 4, 4, 4], vec![0, 0, 1, 1]);
        let scheduler = WorkScheduler::with_policy(policy);
        assert_eq!(scheduler.fast_domain_count(), 4);

        // LocalDomain keeps execution strictly inside domain 0 (`lane_id in 0..4`).
        let max_local_dom = AtomicUsize::new(0);
        scheduler
            .interactive()
            .locality(LocalityPolicy::LocalDomain)
            .for_each_index(64, |_, ctx| {
                max_local_dom.fetch_max(ctx.lane_id, Ordering::Relaxed);
                thread::sleep(Duration::from_micros(50));
            })
            .unwrap();
        assert!(
            max_local_dom.load(Ordering::Acquire) < 4,
            "LocalDomain must stay within domain 0 (lanes 0..4), saw lane {}",
            max_local_dom.load(Ordering::Acquire)
        );

        // LocalNuma keeps execution strictly inside NUMA node 0 (`lane_id in 0..8`).
        let max_local_numa = AtomicUsize::new(0);
        scheduler
            .interactive()
            .locality(LocalityPolicy::LocalNuma)
            .for_each_index(128, |_, ctx| {
                max_local_numa.fetch_max(ctx.lane_id, Ordering::Relaxed);
                thread::sleep(Duration::from_micros(50));
            })
            .unwrap();
        assert!(
            max_local_numa.load(Ordering::Acquire) < 8,
            "LocalNuma must stay within NUMA node 0 (lanes 0..8), saw lane {}",
            max_local_numa.load(Ordering::Acquire)
        );

        // AllDomains triggers remote domain tree fan-out and covers every index exactly once.
        let hits: Vec<AtomicUsize> = (0..256).map(|_| AtomicUsize::new(0)).collect();
        let max_all = AtomicUsize::new(0);
        scheduler
            .interactive()
            .locality(LocalityPolicy::AllDomains)
            .for_each_index(256, |i, ctx| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                max_all.fetch_max(ctx.lane_id, Ordering::Relaxed);
                thread::sleep(Duration::from_micros(50));
            })
            .unwrap();

        assert!(hits.iter().all(|h| h.load(Ordering::Acquire) == 1));
        assert!(
            max_all.load(Ordering::Acquire) >= 4,
            "AllDomains tree wakeup should enlist workers beyond domain 0"
        );

        // Immediately after `AllDomains` (while remote domains 1..3 are warm and spinning),
        // `LocalDomain` must still strictly reject steals from outside domain 0.
        let max_local_after_warm = AtomicUsize::new(0);
        scheduler
            .interactive()
            .locality(LocalityPolicy::LocalDomain)
            .for_each_index(64, |_, ctx| {
                max_local_after_warm.fetch_max(ctx.lane_id, Ordering::Relaxed);
                thread::sleep(Duration::from_micros(50));
            })
            .unwrap();
        assert!(
            max_local_after_warm.load(Ordering::Acquire) < 4,
            "LocalDomain must strictly reject warm remote-domain workers, saw lane {}",
            max_local_after_warm.load(Ordering::Acquire)
        );
    }

    #[test]
    fn job_slot_cache_line_separation_and_o1_exhaustion_invariants() {
        use super::{CachePadded, JobSlot};

        // 1. Verify read-only `payload` is separated onto its own 128-byte cache line from
        //    mutable `exhausted`, `stop`, `driver_waiting`, `active_nonempty_lanes`, and `has_panic`,
        //    and that `scratch_lanes` entries are cache-line padded.
        let off_control = std::mem::offset_of!(JobSlot, control);
        let off_nonempty = std::mem::offset_of!(JobSlot, active_nonempty_lanes);
        let off_exhausted = std::mem::offset_of!(JobSlot, exhausted);
        let off_stop = std::mem::offset_of!(JobSlot, stop);
        let off_driver_wait = std::mem::offset_of!(JobSlot, driver_waiting);
        let off_payload = std::mem::offset_of!(JobSlot, payload);
        let off_panic = std::mem::offset_of!(JobSlot, has_panic);

        assert!(off_nonempty.abs_diff(off_control) >= 128);
        assert!(off_exhausted.abs_diff(off_nonempty) >= 128);
        assert!(off_stop.abs_diff(off_exhausted) >= 128);
        assert!(off_driver_wait.abs_diff(off_stop) >= 128);
        assert!(off_payload.abs_diff(off_driver_wait) >= 128);
        assert!(off_panic > off_payload && (off_panic - off_payload) >= 128);
        assert!(std::mem::size_of::<CachePadded<AtomicBool>>() >= 128);

        // 2. Stress O(1) `active_nonempty_lanes` exhaustion across skewed multi-domain steals
        //    with varying item counts and grains; every item executes strictly once and every
        //    slot drains back to `active_nonempty_lanes == 0`.
        let policy = test_policy(8, 2).with_fast_domains(vec![4, 4], vec![0, 1]);
        let scheduler = WorkScheduler::with_policy(policy);

        for round in 0..200usize {
            let n = 17 + (round * 13) % 192;
            let grain = 1 + (round % 5);
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

            scheduler
                .par_for_each_with_options(
                    n,
                    DispatchOptions::batch(500).with_grain(grain),
                    |i, _| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                        if i == 0 && round % 20 == 0 {
                            thread::sleep(Duration::from_micros(200));
                        }
                    },
                )
                .unwrap();

            for (i, hit) in hits.iter().enumerate() {
                assert_eq!(
                    hit.load(Ordering::Acquire),
                    1,
                    "round {round} (n={n}, grain={grain}): index {i} executed {} times",
                    hit.load(Ordering::Acquire)
                );
            }
        }

        for slot in scheduler
            .core
            .interactive_slots
            .iter()
            .chain(scheduler.core.batch_slots.iter())
        {
            assert_eq!(slot.active_nonempty_lanes.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn deferred_ecore_gate_skips_fast_micro_batch_and_activates_on_long_batch() {
        let mut policy = test_policy(4, 2);
        policy.ecore_min_batch_items = 8;
        policy.ecore_min_task_us = 200;
        let scheduler = WorkScheduler::with_policy(policy);

        // Short micro-item batch passing a coarse `batch(500)` hint must NOT spawn or wake
        // E-cores because first-chunk calibration observes sub-microsecond item duration.
        let mut work: Vec<f64> = (0..4096).map(|i| i as f64 * 0.001).collect();

        scheduler
            .batch(500)
            .for_each_mut(&mut work, |x, _| {
                *x = (*x).sin() + 1.0;
            })
            .unwrap();

        assert!(
            !scheduler.ecores_spawned(),
            "fast 4096-item micro-batch must not wake E-cores"
        );
        assert!((work[0] - 1.0).abs() < 1e-12);

        // Genuinely heavy batch whose fast-pool remaining work exceeds the amortization window
        // must spawn E-cores cleanly and execute every index exactly once.
        let hits: Vec<AtomicUsize> = (0..32).map(|_| AtomicUsize::new(0)).collect();

        scheduler
            .batch(500)
            .for_each_index(32, |i, ctx| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                if ctx.is_fast_core {
                    thread::sleep(Duration::from_micros(250));
                }
            })
            .unwrap();

        assert!(
            scheduler.ecores_spawned(),
            "genuinely heavy batch must activate E-cores after first-chunk calibration"
        );
        for (i, hit) in hits.iter().enumerate() {
            assert_eq!(hit.load(Ordering::Acquire), 1, "index {i} hit count");
        }
    }

    #[test]
    fn adaptive_grain_covers_all_indices_and_preserves_local_domain() {
        use crate::scheduler::LocalityPolicy;

        let policy = test_policy(6, 2).with_fast_domains(vec![2, 4], vec![0, 0]);
        let scheduler = WorkScheduler::with_policy(policy);

        // Warm all domains first, then exercise both `AllDomains` and `LocalDomain` adaptive
        // grain ramping across micro-item sweeps.
        let mut all_buf: Vec<usize> = vec![0; 8192];

        scheduler
            .interactive()
            .locality(LocalityPolicy::AllDomains)
            .for_each_mut(&mut all_buf, |slot, _| {
                *slot += 1;
            })
            .unwrap();

        assert!(all_buf.iter().all(|&v| v == 1));

        let mut local_buf: Vec<usize> = vec![0; 4096];
        let max_local_lane = AtomicUsize::new(0);

        scheduler
            .interactive()
            .locality(LocalityPolicy::LocalDomain)
            .for_each_mut(&mut local_buf, |slot, ctx| {
                max_local_lane.fetch_max(ctx.lane_id, Ordering::Relaxed);
                *slot += 1;
            })
            .unwrap();

        assert!(local_buf.iter().all(|&v| v == 1));
        assert!(
            max_local_lane.load(Ordering::Acquire) < 2,
            "LocalDomain adaptive grain must stay inside domain 0 (lanes 0..2), saw lane {}",
            max_local_lane.load(Ordering::Acquire)
        );
    }
}
