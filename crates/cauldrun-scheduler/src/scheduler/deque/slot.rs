//! Packed-epoch lock-free [`JobSlot`], active-slot reentrancy stack, and RAII [`SlotGuard`].
#![deny(unsafe_op_in_unsafe_fn)]

use crate::scheduler::WorkScheduler;
use crate::scheduler::context::{
    AmbientContextGuard, CachePadded, CancelToken, JobPriority, ParallelDepthGuard, TaskContext,
    ensure_arena_capacity, with_fission_budget, with_scoped_abort_flag,
};
use crate::scheduler::exec_ctx::ExecutionContext;
use crate::scheduler::worker::SchedulerCore;
use cauldrun_core::{MemBuffer, MemStack, StackReq};
use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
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
pub(in crate::scheduler) fn is_slot_active_on_current_thread(slot: &JobSlot) -> bool {
    ActiveSlotFrame::contains(slot as *const JobSlot)
}

pub(in crate::scheduler) const SLOTS_PER_LANE: usize = 64;
/// Brief driver spin (~25 us on Apple Silicon, matching `FastPool`'s worker spin) before parking
/// so micro-barriers stay syscall-free while long/skewed tails park cleanly with 0% CPU burn.
pub(super) const DRIVER_SPIN_LIMIT: u32 = 4096;
pub(in crate::scheduler) const STATE_MASK: u64 = 0b11;
pub(in crate::scheduler) const SLOT_FREE: u64 = 0;
pub(in crate::scheduler) const SLOT_RESERVED: u64 = 1;
pub(in crate::scheduler) const SLOT_ACTIVE: u64 = 2;
pub(in crate::scheduler) const SLOT_DRAINING: u64 = 3;
const INFLIGHT_SHIFT: u32 = 2;
const INFLIGHT_ONE: u64 = 1u64 << INFLIGHT_SHIFT;
pub(in crate::scheduler) const INFLIGHT_MASK: u64 = ((1u64 << 30) - 1) << INFLIGHT_SHIFT;
pub(in crate::scheduler) const EPOCH_SHIFT: u32 = 32;
pub(in crate::scheduler) const EPOCH_ONE: u64 = 1u64 << EPOCH_SHIFT;

#[inline]
pub(super) const fn pack_range(cur: u32, end: u32) -> u64 {
    ((end as u64) << 32) | (cur as u64)
}

#[inline]
pub(super) const fn unpack_range(packed: u64) -> (u32, u32) {
    (packed as u32, (packed >> 32) as u32)
}

pub(in crate::scheduler) type JobTrampoline =
    unsafe fn(*const (), usize, usize, &mut TaskContext<'_>);

#[repr(align(128))]
pub(in crate::scheduler) struct JobSlot {
    /// Packed atomic `(epoch: u32 << 32) | (in_flight: u30 << 2) | (state: u2)`.
    /// Packing state + in_flight into one 64-bit atomic makes `in_flight` increments atomic
    /// with `state == SLOT_ACTIVE`, preventing ABA and underflow across rapid slot reuse.
    pub(in crate::scheduler) control: CachePadded<AtomicU64>,
    /// Fallback atomic item cursor for huge `n > u32::MAX` dispatches and dynamic scopes.
    pub(in crate::scheduler) next_item: CachePadded<AtomicUsize>,
    /// Dynamic upper bound for [`crate::scheduler::Scope`] tasks published incrementally while active.
    pub(in crate::scheduler) published_items: CachePadded<AtomicUsize>,
    /// Count of non-empty `lane_ranges` plus in-flight half-range split deposits, enabling `O(1)`
    /// exhaustion confirmation without per-worker `SeqCst` fences or `O(P)` empty scans.
    pub(in crate::scheduler) active_nonempty_lanes: CachePadded<AtomicUsize>,
    /// Set to `true` once `active_nonempty_lanes` reaches `0` (or fallback cursor completes).
    pub(in crate::scheduler) exhausted: CachePadded<AtomicBool>,
    /// Set to `true` when any worker panics or cancellation triggers.
    pub(in crate::scheduler) stop: CachePadded<AtomicBool>,
    /// Fast-path flag indicating the driver thread is registering or parked on `driver_waiter`.
    pub(super) driver_waiting: CachePadded<AtomicBool>,
    /// Read-only payload written before `state = SLOT_ACTIVE` (`Release`) and isolated on its own
    /// cache line from mutable flags above and cold panic/waiter state below.
    pub(in crate::scheduler) payload: CachePadded<UnsafeCell<JobPayload>>,
    /// Per-fast-lane packed work-stealing ranges `((end: u32) << 32) | (cur: u32)`.
    /// Eliminates shared-counter contention across cores/sockets and preserves deterministic
    /// home-range L2/L3/NUMA affinity across repeated solver iterations.
    pub(super) lane_ranges: Box<[CachePadded<AtomicU64>]>,
    /// Per-lane cache-padded busy flags for executor callbacks claiming an exclusive logical
    /// scratch lane for the duration of an in-slot drain.
    scratch_lanes: Box<[CachePadded<AtomicBool>]>,
    /// True when this job uses `lane_ranges` (`n <= u32::MAX`), false for `next_item` fallback.
    pub(in crate::scheduler) use_range_deques: AtomicBool,
    /// Set to `true` when `ThroughputPool` E-cores are permitted to steal from this slot.
    pub(in crate::scheduler) allow_ecores: AtomicBool,
    /// Dynamic chunk size for `ThroughputPool` E-core steals (written before `allow_ecores` Release).
    pub(in crate::scheduler) ecore_chunk_size: AtomicUsize,
    /// Tail reserve kept strictly for `FastPool` cores (written before `allow_ecores` Release).
    pub(in crate::scheduler) ecore_tail_reserve: AtomicUsize,
    /// Set to `true` only when a worker captures a panic in `panic_payload` (cold cache line).
    pub(in crate::scheduler) has_panic: CachePadded<AtomicBool>,
    /// Set to `true` if cancellation caused unstarted items to be skipped.
    pub(in crate::scheduler) was_cancelled: AtomicBool,
    /// First panic payload captured from any worker.
    pub(in crate::scheduler) panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
    /// Driver thread parked waiting for `in_flight` to reach `0`.
    pub(super) driver_waiter: Mutex<Option<Thread>>,
}

pub(in crate::scheduler) struct JobPayload {
    pub(in crate::scheduler) func: Option<JobTrampoline>,
    pub(in crate::scheduler) arg: *const (),
    pub(in crate::scheduler) total_items: usize,
    pub(in crate::scheduler) dynamic_tasks: bool,
    pub(in crate::scheduler) grain: usize,
    /// When `true`, fast lanes ramp their local claim grain upward (`1 -> 16 -> 256 -> max`)
    /// after probing early chunk duration, keeping heavy tasks at `grain` while cutting CAS and
    /// trampoline overhead on micro-item loops.
    pub(in crate::scheduler) adaptive_grain: bool,
    pub(in crate::scheduler) max_lanes: usize,
    pub(in crate::scheduler) use_scratch_lanes: bool,
    /// When `true`, worker drains abort the slot on `cancel.is_cancelled()` and report `Cancelled`.
    /// When `false`, `cancel` is still installed once per worker drain into `TaskContext` and
    /// ambient TLS while letting fallible closures handle cancellation deterministically.
    pub(in crate::scheduler) stop_on_cancel: bool,
    /// Per-chunk nested lane budget propagated to inner dispatches (`1` when outer saturates pool,
    /// `active_outer_lanes / num_chunks` when outer is coarser than the pool).
    pub(in crate::scheduler) child_lane_budget: usize,
    /// Optional hard cache-domain restriction (`LocalityPolicy::LocalDomain`).
    pub(in crate::scheduler) allowed_domain: Option<usize>,
    /// Optional hard NUMA-node restriction (`LocalityPolicy::LocalNuma`).
    pub(in crate::scheduler) allowed_numa: Option<usize>,
    pub(in crate::scheduler) scratch_req: StackReq,
    pub(in crate::scheduler) priority: JobPriority,
    pub(in crate::scheduler) cancel: CancelToken,
    /// Optional ambient [`ExecutionContext`] propagated to every worker lane draining this slot.
    pub(in crate::scheduler) exec_ctx: Option<Arc<ExecutionContext>>,
    /// Optional zero-allocation stack abort flag (e.g., from `race` or short-circuit dispatch)
    /// guaranteed to outlive this slot drain until `in_flight == 0`.
    pub(in crate::scheduler) abort_flag: *const AtomicBool,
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
pub(super) struct DrainMode {
    pub(super) lane_id: usize,
    pub(super) is_fast_core: bool,
    pub(super) is_driver: bool,
    pub(super) single_chunk_only: bool,
}

#[derive(Clone, Copy)]
pub(super) struct RangeShape {
    pub(super) total: usize,
    pub(super) grain: usize,
    pub(super) ecore_tail_reserve: usize,
    pub(super) allowed_domain: Option<usize>,
    pub(super) allowed_numa: Option<usize>,
}

/// First-chunk runtime calibration gate that defers `ThroughputPool` E-core spawning and wakeups
/// until measured per-item duration confirms remaining fast-pool work amortizes E-core wakeup.
pub(in crate::scheduler) struct DeferredEcoreGate<'a> {
    pub(super) scheduler_opt: Option<&'a WorkScheduler>,
    pub(super) slot_bit: u64,
    pub(super) total_items: usize,
    pub(super) base_grain: usize,
    pub(super) fast_lanes: usize,
    pub(super) fast_limit_for_job: usize,
    pub(super) eff_needed: usize,
    pub(super) adaptive_grain: bool,
    pub(super) amortize_us: u64,
    pub(super) probe_ns: u64,
    pub(super) probe_items: usize,
    pub(super) decided: bool,
}

impl JobSlot {
    pub(in crate::scheduler) fn new(fast_lanes: usize, total_lanes: usize) -> Self {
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
                exec_ctx: None,
                abort_flag: std::ptr::null(),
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
    pub(in crate::scheduler) fn wake_driver_if_waiting(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.driver_waiting.load(Ordering::SeqCst) {
            self.wake_driver();
        }
    }

    /// Park the calling driver thread until `in_flight_count() == 0` (or spurious wake).
    pub(in crate::scheduler) fn park_if_in_flight(&self) {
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
    pub(in crate::scheduler) fn in_flight_count(&self) -> usize {
        ((self.control.load(Ordering::Acquire) & INFLIGHT_MASK) >> INFLIGHT_SHIFT) as usize
    }

    /// Drain chunks from this slot as a stealing worker until exhausted, cancelled, or preempted
    /// by a higher-priority `Lane 0 Interactive` job. Returns `(did_work, items_executed)`.
    #[inline]
    pub(in crate::scheduler) fn try_drain_slot(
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
    pub(in crate::scheduler) fn try_run_one_chunk(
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
    pub(in crate::scheduler) fn try_drain_driver(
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
        let exec_ctx = &payload.exec_ctx;
        let abort_flag = payload.abort_flag;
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

        if !abort_flag.is_null() {
            // SAFETY: `abort_flag` outlives this `JobSlot` drain (caller joins all workers before
            // returning or unwinding).
            if unsafe { &*abort_flag }.load(Ordering::Acquire) {
                self.stop.store(true, Ordering::Release);
                return (false, 0);
            }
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

                    if !abort_flag.is_null() {
                        // SAFETY: `abort_flag` outlives this `JobSlot` drain.
                        if unsafe { &*abort_flag }.load(Ordering::Acquire) {
                            self.stop.store(true, Ordering::Release);
                            break;
                        }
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

        // Install slot re-entrancy guard, parallel depth, ambient priority/cancel/execution
        // context, nested lane budget, and optional zero-alloc abort flag once per in-slot drain.
        ActiveSlotFrame::run(self as *const JobSlot, || {
            let _depth = ParallelDepthGuard::enter();
            let _ambient = AmbientContextGuard::install_with_exec_ctx(
                priority,
                cancel.clone(),
                exec_ctx.clone(),
            );

            let run_with_budget = || {
                if propagate_nested_budget {
                    with_fission_budget(child_budget, run_drain_loop);
                } else {
                    run_drain_loop();
                }
            };

            if abort_flag.is_null() {
                run_with_budget();
            } else {
                // SAFETY: `abort_flag` points to an `AtomicBool` in the slot's caller, which joins
                // all in-flight workers before returning or unwinding.
                with_scoped_abort_flag(unsafe { &*abort_flag }, run_with_budget);
            }
        });

        (true, total_executed)
    }
}

/// RAII guard ensuring workers are fully drained and the [`JobSlot`] is returned even on unwind.
pub(in crate::scheduler) struct SlotGuard<'a> {
    pub(in crate::scheduler) core: &'a SchedulerCore,
    pub(in crate::scheduler) slot: &'a JobSlot,
    pub(in crate::scheduler) slot_idx: usize,
    pub(in crate::scheduler) priority: JobPriority,
    pub(in crate::scheduler) use_ecores: bool,
    pub(in crate::scheduler) released: bool,
}

impl SlotGuard<'_> {
    pub(in crate::scheduler) fn release_and_collect(
        &mut self,
    ) -> (bool, Option<Box<dyn Any + Send>>) {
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
            p.exec_ctx = None;
            p.abort_flag = std::ptr::null();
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
