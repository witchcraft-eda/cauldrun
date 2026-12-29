//! Persistent worker threads, Dekker park/unpark handshakes, `Lane 0 > Lane 1` task selection,
//! cooperative task yielding, and scheduler telemetry formatting.
#![deny(unsafe_op_in_unsafe_fn)]

use super::autotune::AutoTuneTable;
use super::context::{
    CachePadded, JobPriority, SchedulerStats, SchedulerStatsSnapshot, alloc_aligned_arena,
    touch_ambient_tls, with_driver_arena,
};
use super::deque::{
    INFLIGHT_MASK, JobSlot, SLOT_FREE, SLOT_RESERVED, SLOTS_PER_LANE, STATE_MASK,
    is_slot_active_on_current_thread,
};
use crate::arbiter::HardwareArbiter;
use crate::policy::SchedulerPolicy;
use crate::sme2::Sme2Governor;
use crate::topology::{
    HardwareTopology, ThreadQos, pin_current_thread_to_cpus, set_current_thread_qos,
};
use cauldrun_core::{LANE_ALIGN, MemBuffer, StackReq};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, Thread};

const MAX_COOPERATIVE_YIELD_DEPTH: usize = 4;

#[repr(align(128))]
pub(super) struct WorkerWakeSlot {
    pub(super) parked: AtomicBool,
    pub(super) thread: OnceLock<Thread>,
}

impl WorkerWakeSlot {
    pub(super) fn new() -> Self {
        Self {
            parked: AtomicBool::new(false),
            thread: OnceLock::new(),
        }
    }

    #[inline]
    pub(super) fn wake(&self) -> bool {
        // Dekker-sound read-before-swap: pairs with worker's `parked.store(true, SeqCst)` +
        // `fence(SeqCst)` + mask load, avoiding exclusive RMW cache-line bouncing on warm workers.
        if self.parked.load(Ordering::SeqCst) && self.parked.swap(false, Ordering::SeqCst) {
            if let Some(t) = self.thread.get() {
                t.unpark();
            }

            true
        } else {
            false
        }
    }
}

pub(super) enum ArbiterRef {
    Global(&'static HardwareArbiter),
    Local(Arc<HardwareArbiter>),
}

impl ArbiterRef {
    #[inline]
    pub(super) fn as_ref(&self) -> &HardwareArbiter {
        match self {
            Self::Global(a) => a,
            Self::Local(a) => a,
        }
    }
}

pub(super) enum GovernorRef {
    Global(&'static Sme2Governor),
    Local(Arc<Sme2Governor>),
}

impl GovernorRef {
    #[inline]
    pub(super) fn as_ref(&self) -> &Sme2Governor {
        match self {
            Self::Global(g) => g,
            Self::Local(g) => g,
        }
    }
}

/// Precomputed locality-domain metadata for one `FastPool` cache/NUMA cluster.
pub(super) struct FastDomainMeta {
    /// First logical fast lane owned by this domain (`0` for domain 0, `>= 1` otherwise).
    pub(super) lane_start: usize,
    /// Exclusive upper bound of logical fast lanes owned by this domain.
    pub(super) lane_end: usize,
    /// First `fast_wakers` index belonging to this domain (`lane_id = 1 + waker_idx`).
    pub(super) waker_start: usize,
    /// Exclusive upper bound in `fast_wakers` for this domain.
    pub(super) waker_end: usize,
    /// Zero-based NUMA node hosting this domain.
    pub(super) numa_node: usize,
    /// Victim domain search order starting with self, then same-NUMA domains, then remote NUMA.
    pub(super) victim_domains: Box<[usize]>,
    /// Tree-wakeup fan-out budget claimed by the first worker waking in this remote domain.
    pub(super) pending_tree_wake: CachePadded<AtomicUsize>,
}

pub(super) struct SchedulerCore {
    pub(super) policy: SchedulerPolicy,
    pub(super) arbiter: ArbiterRef,
    pub(super) governor: GovernorRef,
    pub(super) interactive_slots: Box<[JobSlot; SLOTS_PER_LANE]>,
    pub(super) batch_slots: Box<[JobSlot; SLOTS_PER_LANE]>,
    pub(super) interactive_mask: CachePadded<AtomicU64>,
    pub(super) batch_mask: CachePadded<AtomicU64>,
    pub(super) ecore_batch_mask: CachePadded<AtomicU64>,
    pub(super) fast_wakers: Box<[WorkerWakeSlot]>,
    pub(super) ecore_wakers: Box<[WorkerWakeSlot]>,
    pub(super) fast_domains: Box<[FastDomainMeta]>,
    pub(super) lane_domain: Box<[usize]>,
    pub(super) autotune: AutoTuneTable,
    pub(super) shutdown: AtomicBool,
    pub(super) stats: SchedulerStats,
}

impl SchedulerCore {
    #[inline]
    pub(super) fn arbiter(&self) -> &HardwareArbiter {
        self.arbiter.as_ref()
    }

    #[inline]
    pub(super) fn governor(&self) -> &Sme2Governor {
        self.governor.as_ref()
    }
    #[inline]
    pub(super) fn fast_lanes(&self) -> usize {
        1 + self.fast_wakers.len()
    }

    #[inline]
    pub(super) fn eff_bg(&self) -> usize {
        self.ecore_wakers.len()
    }

    #[inline]
    pub(super) fn lane_domain_id(&self, lane_id: usize) -> usize {
        self.lane_domain.get(lane_id).copied().unwrap_or(0)
    }

    /// Number of `FastPool` lanes belonging to `domain_id`.
    #[inline]
    pub(super) fn domain_fast_lanes(&self, domain_id: usize) -> usize {
        self.fast_domains
            .get(domain_id)
            .map_or(self.fast_lanes(), |d| {
                d.lane_end.saturating_sub(d.lane_start).max(1)
            })
    }

    /// Total `FastPool` lanes sharing the same NUMA node as `domain_id`.
    #[inline]
    pub(super) fn numa_fast_lanes(&self, domain_id: usize) -> usize {
        let Some(dom) = self.fast_domains.get(domain_id) else {
            return self.fast_lanes();
        };

        let target_numa = dom.numa_node;
        let sum: usize = self
            .fast_domains
            .iter()
            .filter(|d| d.numa_node == target_numa)
            .map(|d| d.lane_end.saturating_sub(d.lane_start))
            .sum();

        sum.max(1)
    }

    /// Wake up to `max_to_wake` `FastPool` workers (`waker_idx >= min_waker_idx`), prioritizing
    /// `caller_domain` first, then same-NUMA sibling domains, then remote NUMA domains using
    /// parallel leader tree fan-out for large remote domains.
    pub(super) fn wake_fast_workers_locality(
        &self,
        caller_domain: usize,
        min_waker_idx: usize,
        max_to_wake: usize,
        allowed_domain: Option<usize>,
        allowed_numa: Option<usize>,
    ) {
        if max_to_wake == 0 || min_waker_idx >= self.fast_wakers.len() {
            return;
        }

        if self.fast_domains.len() <= 1 {
            let mut woken = 0usize;
            for w in &self.fast_wakers[min_waker_idx..] {
                if w.wake() {
                    woken += 1;
                    if woken >= max_to_wake {
                        break;
                    }
                }
            }
            return;
        }

        let origin = caller_domain.min(self.fast_domains.len() - 1);
        let mut remaining = max_to_wake;

        for (step_idx, &dom_idx) in self.fast_domains[origin].victim_domains.iter().enumerate() {
            if remaining == 0 {
                break;
            }

            if let Some(req_dom) = allowed_domain
                && dom_idx != req_dom
            {
                continue;
            }

            let dom = &self.fast_domains[dom_idx];
            if let Some(req_numa) = allowed_numa
                && dom.numa_node != req_numa
            {
                continue;
            }

            let lo = dom.waker_start.max(min_waker_idx);
            let hi = dom.waker_end;
            if lo >= hi {
                continue;
            }

            let avail = hi - lo;
            let want = remaining.min(avail);

            // Wake local domain (and tiny remote domains) directly; use tree fan-out on
            // multi-worker remote domains so the driver doesn't serialize O(P) unpark syscalls.
            if step_idx == 0 || want <= 2 {
                for w in &self.fast_wakers[lo..hi] {
                    if w.wake() {
                        remaining -= 1;
                        if remaining == 0 {
                            break;
                        }
                    }
                }
            } else {
                // Skip remote tree-wakeup fan-out writes completely when all workers in this
                // domain are already awake (Dekker-sound after driver's `SeqCst` mask publish).
                let any_parked = self.fast_wakers[lo..hi]
                    .iter()
                    .any(|w| w.parked.load(Ordering::SeqCst));
                if !any_parked {
                    remaining = remaining.saturating_sub(want);
                    continue;
                }

                let fanout = want - 1;
                dom.pending_tree_wake.fetch_max(fanout, Ordering::SeqCst);
                std::sync::atomic::fence(Ordering::SeqCst);

                let mut woke_leader = false;
                for w in &self.fast_wakers[lo..hi] {
                    if w.wake() {
                        woke_leader = true;
                        break;
                    }
                }

                if woke_leader {
                    remaining = remaining.saturating_sub(want);
                } else {
                    // All workers in this remote domain were already running; clear unused fanout.
                    dom.pending_tree_wake.store(0, Ordering::Release);
                    remaining = remaining.saturating_sub(want);
                }
            }
        }
    }

    /// If another thread delegated tree-wakeup fan-out to `domain_id`, wake up to that many
    /// parked sibling workers inside the same locality domain.
    #[inline]
    pub(super) fn drain_domain_tree_wake(&self, domain_id: usize, self_waker_idx: usize) {
        let Some(dom) = self.fast_domains.get(domain_id) else {
            return;
        };

        if dom.pending_tree_wake.load(Ordering::Acquire) == 0 {
            return;
        }

        let budget = dom.pending_tree_wake.swap(0, Ordering::AcqRel);
        if budget == 0 {
            return;
        }

        let mut woken = 0usize;
        for idx in dom.waker_start..dom.waker_end {
            if idx == self_waker_idx {
                continue;
            }
            if self.fast_wakers[idx].wake() {
                woken += 1;
                if woken >= budget {
                    break;
                }
            }
        }
    }

    pub(super) fn wake_ecore_workers(&self, max_to_wake: usize) {
        if max_to_wake == 0 {
            return;
        }
        let mut woken = 0usize;
        for w in &self.ecore_wakers[..] {
            if w.wake() {
                woken += 1;
                if woken >= max_to_wake {
                    break;
                }
            }
        }
    }

    /// Quick lock-free check whether any non-reentrant slot is currently eligible for
    /// `(lane_id, is_fast_core)` before acquiring a cooperative yield arena.
    pub(super) fn has_eligible_task(&self, lane_id: usize, is_fast_core: bool) -> bool {
        if is_fast_core {
            let mut imask = self.interactive_mask.load(Ordering::Acquire);
            while imask != 0 {
                let idx = imask.trailing_zeros() as usize;
                imask &= imask - 1;
                let slot = &self.interactive_slots[idx];
                if !slot.exhausted.load(Ordering::Acquire)
                    && !slot.stop.load(Ordering::Acquire)
                    && !is_slot_active_on_current_thread(slot)
                {
                    return true;
                }
            }
        }
        let mut bmask = if is_fast_core {
            self.batch_mask.load(Ordering::Acquire)
        } else {
            self.ecore_batch_mask.load(Ordering::Acquire)
        };
        if bmask == 0 {
            return false;
        }
        if is_fast_core && lane_id > 0 {
            let reserved = self.arbiter().reserved_super_lanes_for(&self.policy);
            if reserved > 0 && lane_id <= reserved {
                return false;
            }
        }
        while bmask != 0 {
            let idx = bmask.trailing_zeros() as usize;
            bmask &= bmask - 1;
            let slot = &self.batch_slots[idx];
            if !slot.exhausted.load(Ordering::Acquire)
                && !slot.stop.load(Ordering::Acquire)
                && !is_slot_active_on_current_thread(slot)
            {
                return true;
            }
        }
        false
    }

    /// Drain `Lane 0 Interactive` work without touching `Lane 1 Batch` slots.
    /// Returns the number of items executed (`0` if no interactive work was claimed).
    pub(super) fn try_run_interactive_task(&self, lane_id: usize, arena: &mut MemBuffer) -> usize {
        self.try_run_interactive_inner(lane_id, false, arena)
    }

    fn try_run_interactive_inner(
        &self,
        lane_id: usize,
        single_chunk_only: bool,
        arena: &mut MemBuffer,
    ) -> usize {
        let mut imask = self.interactive_mask.load(Ordering::Acquire);
        while imask != 0 {
            let idx = imask.trailing_zeros() as usize;
            imask &= imask - 1;

            let (worked, items) = if single_chunk_only {
                self.interactive_slots[idx].try_run_one_chunk(self, lane_id, true, arena)
            } else {
                self.interactive_slots[idx].try_drain_slot(self, lane_id, true, arena)
            };
            if worked {
                return items;
            }
        }

        0
    }

    /// Pop and drain work from the highest-priority eligible slot (`Lane 0 Interactive` strictly
    /// before `Lane 1 Batch`). Returns the number of items executed (`0` if idle).
    pub(super) fn try_run_one_task(
        &self,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
    ) -> usize {
        self.try_run_task_inner(lane_id, is_fast_core, false, arena)
    }

    /// Execute at most one chunk from the highest-priority eligible slot (used by cooperative
    /// `try_yield_one_pending_task` so waiting on a permit never hijacks the thread for a whole batch).
    pub(super) fn try_run_one_chunk_cooperative(
        &self,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
    ) -> usize {
        self.try_run_task_inner(lane_id, is_fast_core, true, arena)
    }

    fn try_run_task_inner(
        &self,
        lane_id: usize,
        is_fast_core: bool,
        single_chunk_only: bool,
        arena: &mut MemBuffer,
    ) -> usize {
        // 1. Always check Lane 0 Interactive first (FastPool & driver only).
        if is_fast_core {
            let items = self.try_run_interactive_inner(lane_id, single_chunk_only, arena);
            if items > 0 {
                return items;
            }
        }

        let mut bmask = if is_fast_core {
            self.batch_mask.load(Ordering::Acquire)
        } else {
            self.ecore_batch_mask.load(Ordering::Acquire)
        };
        if bmask == 0 {
            return 0;
        }

        // 2. Check Lane 1 Batch (or E-core-eligible batch mask for Efficiency workers).
        // When this scheduler's arbiter holds an active interactive lease, reserve the first
        // `reserved_super` FastPool worker lanes (`lane_id = 1..=reserved_super`) exclusively for
        // `Lane 0 Interactive` so interactive solves never queue behind batch chunks.
        if is_fast_core && lane_id > 0 {
            let reserved = self.arbiter().reserved_super_lanes_for(&self.policy);
            if reserved > 0 && lane_id <= reserved {
                return 0;
            }
        }

        while bmask != 0 {
            let idx = bmask.trailing_zeros() as usize;
            bmask &= bmask - 1;

            let (worked, items) = if single_chunk_only {
                self.batch_slots[idx].try_run_one_chunk(self, lane_id, is_fast_core, arena)
            } else {
                self.batch_slots[idx].try_drain_slot(self, lane_id, is_fast_core, arena)
            };
            if worked {
                return items;
            }
        }

        0
    }

    pub(super) fn acquire_slot(&self, priority: JobPriority) -> Option<usize> {
        let slots = match priority {
            JobPriority::Interactive => &self.interactive_slots[..],
            JobPriority::Batch => &self.batch_slots[..],
        };
        for (i, slot) in slots.iter().enumerate() {
            let cur = slot.control.load(Ordering::Acquire);
            if (cur & (STATE_MASK | INFLIGHT_MASK)) == SLOT_FREE {
                let reserved = (cur & !STATE_MASK) | SLOT_RESERVED;
                if slot
                    .control
                    .compare_exchange(cur, reserved, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    return Some(i);
                }
            }
        }
        None
    }
}

#[derive(Clone)]
struct CurrentSchedulerContext {
    core: Arc<SchedulerCore>,
    lane_id: usize,
    is_fast_core: bool,
}

thread_local! {
    static CURRENT_SCHEDULER: RefCell<Option<CurrentSchedulerContext>> = const { RefCell::new(None) };
    static COOPERATIVE_YIELD_DEPTH: Cell<usize> = const { Cell::new(0) };
    /// Fast `Copy` TLS cluster hint (`usize::MAX` when not inside a pinned `WorkScheduler` worker).
    static WORKER_CLUSTER_HINT: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Return the locality-domain (L2/LLC cluster) index of the calling worker thread, if any.
#[inline]
pub(crate) fn current_thread_cluster_id() -> Option<usize> {
    let id = WORKER_CLUSTER_HINT.with(Cell::get);
    (id != usize::MAX).then_some(id)
}

pub(super) fn touch_scheduler_tls() {
    CURRENT_SCHEDULER.with(|current| {
        let _ = current.borrow().is_some();
    });
}

pub(super) fn in_scheduler_scope(core: &Arc<SchedulerCore>) -> bool {
    super::is_in_parallel_scope()
        && CURRENT_SCHEDULER.with(|current| {
            current
                .borrow()
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(&active.core, core))
        })
}

pub(super) fn current_thread_lane_for(core: &Arc<SchedulerCore>) -> (usize, bool) {
    CURRENT_SCHEDULER.with(|current| {
        current
            .borrow()
            .as_ref()
            .filter(|active| Arc::ptr_eq(&active.core, core))
            .map_or((0, true), |active| (active.lane_id, active.is_fast_core))
    })
}

pub(super) fn current_worker_lane_for(core: &Arc<SchedulerCore>) -> Option<(usize, bool)> {
    CURRENT_SCHEDULER.with(|current| {
        current
            .borrow()
            .as_ref()
            .filter(|active| Arc::ptr_eq(&active.core, core))
            .map(|active| (active.lane_id, active.is_fast_core))
    })
}

pub(super) struct CurrentSchedulerGuard {
    prev: Option<CurrentSchedulerContext>,
    active: bool,
}

impl CurrentSchedulerGuard {
    #[inline]
    pub(super) fn enter(core: Arc<SchedulerCore>, lane_id: usize, is_fast_core: bool) -> Self {
        let prev = CURRENT_SCHEDULER.with(|c| {
            c.borrow_mut().replace(CurrentSchedulerContext {
                core,
                lane_id,
                is_fast_core,
            })
        });

        Self { prev, active: true }
    }

    /// Enter a driver scope for `core`, preserving the thread's real `(lane_id, is_fast_core)`
    /// without cloning `Arc<SchedulerCore>` when this thread is already inside `core`.
    #[inline]
    pub(super) fn enter_driver(core: &Arc<SchedulerCore>) -> Self {
        CURRENT_SCHEDULER.with(|c| {
            let mut slot = c.borrow_mut();

            if slot
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(&active.core, core))
            {
                return Self {
                    prev: None,
                    active: false,
                };
            }

            let prev = slot.replace(CurrentSchedulerContext {
                core: Arc::clone(core),
                lane_id: 0,
                is_fast_core: true,
            });

            Self { prev, active: true }
        })
    }
}

impl Drop for CurrentSchedulerGuard {
    fn drop(&mut self) {
        if self.active {
            CURRENT_SCHEDULER.with(|c| *c.borrow_mut() = self.prev.take());
        }
    }
}

/// If the current thread is inside a [`super::WorkScheduler`] context, cooperatively execute one
/// pending task (used by [`crate::sme2::Sme2Governor`] when waiting on a saturated `SME2` permit).
pub fn try_yield_one_pending_task() -> bool {
    let depth = COOPERATIVE_YIELD_DEPTH.with(Cell::get);
    if depth >= MAX_COOPERATIVE_YIELD_DEPTH {
        return false;
    }
    let Some(ctx) = CURRENT_SCHEDULER.with(|cell| cell.borrow().clone()) else {
        return false;
    };
    if !ctx.core.has_eligible_task(ctx.lane_id, ctx.is_fast_core) {
        return false;
    }
    struct YieldDepthGuard;
    impl Drop for YieldDepthGuard {
        fn drop(&mut self) {
            COOPERATIVE_YIELD_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    COOPERATIVE_YIELD_DEPTH.with(|d| d.set(depth + 1));
    let _yield_guard = YieldDepthGuard;
    with_driver_arena(
        ctx.core.policy.worker_arena_bytes,
        StackReq::EMPTY,
        |arena| {
            let items =
                ctx.core
                    .try_run_one_chunk_cooperative(ctx.lane_id, ctx.is_fast_core, arena);
            if items > 0 {
                if ctx.is_fast_core {
                    ctx.core
                        .stats
                        .fast_tasks
                        .fetch_add(items as u64, Ordering::Relaxed);
                } else {
                    ctx.core
                        .stats
                        .ecore_tasks
                        .fetch_add(items as u64, Ordering::Relaxed);
                }
                true
            } else {
                false
            }
        },
    )
}

pub(super) fn worker_loop(
    core: Arc<SchedulerCore>,
    waker_idx: usize,
    lane_id: usize,
    is_fast_core: bool,
    arena_bytes: usize,
    domain_os_cpus: Vec<usize>,
) {
    // FastPool runs at `UserInitiated` for low-latency preemption; ThroughputPool uses `Default`
    // (not `Utility`) so macOS XNU never priority-inverts synchronous batch barriers under load.
    set_current_thread_qos(if is_fast_core {
        ThreadQos::UserInitiated
    } else {
        ThreadQos::Default
    });

    // On multi-domain Linux servers, soft-pin to this worker's NUMA/LLC domain BEFORE allocating
    // the persistent scratch arena so OS first-touch places the arena in local DRAM.
    if core.policy.pin_workers_to_domains && !domain_os_cpus.is_empty() {
        let _ = pin_current_thread_to_cpus(&domain_os_cpus);
    }

    let domain_id = core.lane_domain_id(lane_id);
    if is_fast_core {
        WORKER_CLUSTER_HINT.with(|c| c.set(domain_id));
    }
    let wake_slot = if is_fast_core {
        &core.fast_wakers[waker_idx]
    } else {
        &core.ecore_wakers[waker_idx]
    };

    let mut arena = alloc_aligned_arena(arena_bytes, LANE_ALIGN);

    let _scheduler_guard = CurrentSchedulerGuard::enter(Arc::clone(&core), lane_id, is_fast_core);
    touch_ambient_tls();

    // Publish handle ONLY after affinity pinning, arena allocation, and TLS init complete so
    // callers observe zero steady-state allocations immediately after `WorkScheduler::with_policy`.
    let _ = wake_slot.thread.set(thread::current());

    // Adaptive brief spin (~25 us) for FastPool to keep workers warm across back-to-back
    // micro-barriers; zero spin for Efficiency workers (park immediately when idle).
    let spin_limit: u32 = if is_fast_core { 4096 } else { 0 };

    let mut local_fast_items = 0u64;
    let mut local_ecore_items = 0u64;

    while !core.shutdown.load(Ordering::Acquire) {
        if is_fast_core {
            core.drain_domain_tree_wake(domain_id, waker_idx);
        }

        let items = core.try_run_one_task(lane_id, is_fast_core, &mut arena);
        if items > 0 {
            if is_fast_core {
                local_fast_items += items as u64;
            } else {
                local_ecore_items += items as u64;
            }
            continue;
        }

        if local_fast_items > 0 {
            core.stats
                .fast_tasks
                .fetch_add(local_fast_items, Ordering::Relaxed);
            local_fast_items = 0;
        }
        if local_ecore_items > 0 {
            core.stats
                .ecore_tasks
                .fetch_add(local_ecore_items, Ordering::Relaxed);
            local_ecore_items = 0;
        }

        let mut found = false;
        for _ in 0..spin_limit {
            std::hint::spin_loop();
            if core.shutdown.load(Ordering::Acquire) {
                found = true;
                break;
            }
            if is_fast_core {
                core.drain_domain_tree_wake(domain_id, waker_idx);
            }
            let items = core.try_run_one_task(lane_id, is_fast_core, &mut arena);
            if items > 0 {
                if is_fast_core {
                    local_fast_items += items as u64;
                } else {
                    local_ecore_items += items as u64;
                }
                found = true;
                break;
            }
        }
        if found {
            continue;
        }

        // Dekker handshake: publish `parked = true`, fence, re-check work/tree-wake/shutdown.
        wake_slot.parked.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);

        if is_fast_core {
            core.drain_domain_tree_wake(domain_id, waker_idx);
        }

        let items = core.try_run_one_task(lane_id, is_fast_core, &mut arena);
        if items > 0 {
            if is_fast_core {
                local_fast_items += items as u64;
            } else {
                local_ecore_items += items as u64;
            }
            wake_slot.parked.store(false, Ordering::Release);
            continue;
        }

        if core.shutdown.load(Ordering::SeqCst) {
            wake_slot.parked.store(false, Ordering::Release);
            break;
        }

        {
            let _park_span = cauldrun_core::trace::TraceSpan::enter(
                cauldrun_core::trace::TraceEventKind::WorkerPark,
                lane_id as u32,
                u64::from(is_fast_core),
            );
            thread::park();
        }
        wake_slot.parked.store(false, Ordering::Release);
    }
    if local_fast_items > 0 {
        core.stats
            .fast_tasks
            .fetch_add(local_fast_items, Ordering::Relaxed);
    }
    if local_ecore_items > 0 {
        core.stats
            .ecore_tasks
            .fetch_add(local_ecore_items, Ordering::Relaxed);
    }
}

pub(super) fn format_info_human(
    p: &SchedulerPolicy,
    s: &SchedulerStatsSnapshot,
    ecores_spawned: bool,
    cancelled_interactive_epochs: Option<u64>,
) -> String {
    use std::fmt::Write as _;
    let topo = HardwareTopology::detect();
    let mut out = String::new();
    let _ = writeln!(out, "Hardware Topology : {}", topo.summary_line());
    let _ = writeln!(
        out,
        "Core Tiers        : {} Super + {} Performance ({} FastPool) + {} Efficiency (ThroughputPool, spawned={})",
        topo.super_cores,
        topo.performance_cores,
        topo.fast_cores,
        topo.efficiency_cores,
        ecores_spawned
    );
    for lvl in &topo.perf_levels {
        let _ = writeln!(
            out,
            "  perflevel{}      : {} ({:?}) — {} cores, L2 {:.1} MB",
            lvl.index,
            lvl.name,
            lvl.kind,
            lvl.physical_cpus,
            lvl.l2_cache_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    let _ = writeln!(
        out,
        "Apple SME2        : FEAT_SME={} FEAT_SME2={} FEAT_SME_F64F64={} (K_sme2*={}, vector spillover <= {}^3)",
        topo.has_sme,
        topo.has_sme2,
        topo.has_sme_f64,
        p.max_concurrent_sme2,
        p.vector_spillover_max_dim
    );
    let _ = writeln!(
        out,
        "Scheduler Policy  : fast_lanes={} super_lanes={} eff_lanes={} min_parallel_items={} min_parallel_block_work={} intra_min_flops={} arena={} KiB",
        p.fast_lanes,
        p.super_lanes,
        p.efficiency_lanes,
        p.min_parallel_items,
        p.min_parallel_block_work,
        p.intra_min_flops,
        p.worker_arena_bytes / 1024
    );
    if let Some(epochs) = cancelled_interactive_epochs {
        let _ = writeln!(
            out,
            "Live Telemetry    : fast_tasks={} ecore_tasks={} sme2_permits_acquired={} neon_spillovers={} sme2_batched_solves={} cancelled_jobs={} cancelled_interactive_epochs={}",
            s.fast_tasks,
            s.ecore_tasks,
            s.sme2_permits_acquired,
            s.neon_spillovers,
            s.sme2_batched_solves,
            s.cancelled_jobs,
            epochs
        );
    } else {
        let _ = writeln!(
            out,
            "Live Telemetry    : fast_tasks={} ecore_tasks={} sme2_permits_acquired={} neon_spillovers={} sme2_batched_solves={} cancelled_jobs={}",
            s.fast_tasks,
            s.ecore_tasks,
            s.sme2_permits_acquired,
            s.neon_spillovers,
            s.sme2_batched_solves,
            s.cancelled_jobs
        );
    }
    out
}

pub(super) fn format_info_json(
    p: &SchedulerPolicy,
    s: &SchedulerStatsSnapshot,
    ecores_spawned: bool,
    cancelled_interactive_epochs: Option<u64>,
    current_interactive_epoch: Option<u64>,
    include_ok: bool,
) -> String {
    use std::fmt::Write as _;
    fn escape_json(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out
    }
    let topo = HardwareTopology::detect();
    let mut out = String::with_capacity(1024);
    out.push('{');
    if include_ok {
        out.push_str("\"ok\":true,");
    }
    let _ = write!(
        out,
        "\"topology\":{{\"summary\":\"{}\",\"cpu_brand\":\"{}\",\"logical_cpus\":{},\"physical_cores\":{},\"numa_nodes\":{},\"cache_domains\":{},\"super_cores\":{},\"performance_cores\":{},\"fast_cores\":{},\"efficiency_cores\":{},\"has_sme\":{},\"has_sme2\":{},\"has_sme_f64f64\":{},\"perf_levels\":[",
        escape_json(&topo.summary_line()),
        escape_json(&topo.cpu_brand),
        topo.total_cpus,
        topo.physical_cores,
        topo.numa_nodes,
        topo.cache_domains,
        topo.super_cores,
        topo.performance_cores,
        topo.fast_cores,
        topo.efficiency_cores,
        topo.has_sme,
        topo.has_sme2,
        topo.has_sme_f64
    );
    for (idx, lvl) in topo.perf_levels.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"level\":{},\"name\":\"{}\",\"tier\":\"{:?}\",\"physical_cores\":{},\"logical_cores\":{},\"l2_cache_bytes\":{}}}",
            lvl.index,
            escape_json(&lvl.name),
            lvl.kind,
            lvl.physical_cpus,
            lvl.logical_cpus,
            lvl.l2_cache_bytes
        );
    }
    let _ = write!(
        out,
        "]}},\"policy\":{{\"fast_lanes\":{},\"super_lanes\":{},\"efficiency_lanes\":{},\"ecores_spawned\":{},\"use_ecores_for_coarse_batch\":{},\"ecore_min_task_us\":{},\"ecore_min_batch_items\":{},\"max_concurrent_sme2\":{},\"intra_min_flops\":{},\"max_intra_lanes\":{},\"vector_spillover_max_dim\":{},\"min_parallel_items\":{},\"min_parallel_block_work\":{},\"worker_arena_bytes\":{}}},\"stats\":{{\"fast_tasks\":{},\"ecore_tasks\":{},\"sme2_permits_acquired\":{},\"neon_spillovers\":{},\"sme2_batched_solves\":{},\"cancelled_jobs\":{}",
        p.fast_lanes,
        p.super_lanes,
        p.efficiency_lanes,
        ecores_spawned,
        p.use_ecores_for_coarse_batch,
        p.ecore_min_task_us,
        p.ecore_min_batch_items,
        p.max_concurrent_sme2,
        p.intra_min_flops,
        p.max_intra_lanes,
        p.vector_spillover_max_dim,
        p.min_parallel_items,
        p.min_parallel_block_work,
        p.worker_arena_bytes,
        s.fast_tasks,
        s.ecore_tasks,
        s.sme2_permits_acquired,
        s.neon_spillovers,
        s.sme2_batched_solves,
        s.cancelled_jobs
    );
    if let Some(epochs) = cancelled_interactive_epochs {
        let _ = write!(out, ",\"cancelled_interactive_epochs\":{epochs}");
    }
    if let Some(cur) = current_interactive_epoch {
        let _ = write!(out, ",\"current_interactive_epoch\":{cur}");
    }
    out.push_str("}}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::tests::test_policy;
    use crate::scheduler::{DispatchOptions, TaskContext, WorkScheduler};
    use std::time::{Duration, Instant};

    #[test]
    fn bit_identical_ieee754_determinism_across_1_2_6_12_lanes_under_100x_skew() {
        let n = 64usize;
        let compute_item = |i: usize, ctx: &mut TaskContext<'_>| -> f64 {
            assert_eq!(ctx.stack.as_ptr() as usize % LANE_ALIGN, 0);
            let iters = if i.is_multiple_of(8) { 2000 } else { 20 };
            let mut acc = (i as f64 + 1.0) * 0.123_456_789_012_345;
            for k in 0..iters {
                let x = (k as f64 + 0.5) * 1e-3 + (i as f64) * 1e-4;
                acc = acc.mul_add(0.999_999_1, (x.sin() + x.cos()) * 1e-3);
            }
            acc
        };

        let mut reference_bits: Option<Vec<u64>> = None;
        let mut reference_sum_bits: Option<u64> = None;

        for &(fast, eff) in &[(1usize, 0usize), (2, 0), (6, 0), (6, 6)] {
            let scheduler = WorkScheduler::with_policy(test_policy(fast, eff));
            let vals = scheduler
                .par_map_indexed_cancellable(n, DispatchOptions::batch(500), compute_item)
                .unwrap();
            let bits: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
            let canonical_sum: f64 = vals.iter().copied().sum();
            match &reference_bits {
                None => {
                    reference_bits = Some(bits);
                    reference_sum_bits = Some(canonical_sum.to_bits());
                }
                Some(ref_b) => {
                    assert_eq!(&bits, ref_b, "ULP drift at lanes=({fast},{eff})");
                    assert_eq!(
                        canonical_sum.to_bits(),
                        reference_sum_bits.unwrap(),
                        "sum ULP drift at lanes=({fast},{eff})"
                    );
                }
            }
        }
    }

    #[test]
    fn interactive_lane0_preempts_active_500_task_batch_under_2ms() {
        let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(4, 2)));
        scheduler.prewarm_driver_arena(StackReq::new::<f64>(128));
        scheduler.par_for_each_indexed(8, JobPriority::Interactive, |_, _| {});

        let batch_started = Arc::new(AtomicBool::new(false));
        let batch_done = Arc::new(AtomicBool::new(false));

        let s_bg = Arc::clone(&scheduler);
        let bs = Arc::clone(&batch_started);
        let bd = Arc::clone(&batch_done);
        let batch_thread = thread::spawn(move || {
            s_bg.par_for_each_with_options(500, DispatchOptions::batch(500), |i, _| {
                if i == 0 {
                    bs.store(true, Ordering::Release);
                }
                let t = Instant::now();
                let mut x = i as f64 + 1.0;
                while t.elapsed() < Duration::from_micros(250) {
                    x = x.mul_add(1.000_001, 1e-6).sqrt();
                }
                std::hint::black_box(x);
            })
            .unwrap();
            bd.store(true, Ordering::Release);
        });

        while !batch_started.load(Ordering::Acquire) {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(2));

        let mut latencies_ms = Vec::new();
        for round in 0..5usize {
            let t0 = Instant::now();
            let out = scheduler.par_map_indexed(8, JobPriority::Interactive, |i, ctx| {
                assert!(
                    ctx.is_fast_core,
                    "Interactive job must never run on E-cores"
                );
                (round * 100 + i) as u64
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(
                out,
                (0..8).map(|i| (round * 100 + i) as u64).collect::<Vec<_>>()
            );
            latencies_ms.push(elapsed_ms);
        }
        latencies_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = latencies_ms[latencies_ms.len() / 2];
        assert!(
            !batch_done.load(Ordering::Acquire) || median_ms < 2.0,
            "Batch finished too early or interactive slow: median={median_ms:.3}ms"
        );
        assert!(
            median_ms < 2.0,
            "Interactive Lane 0 median latency exceeded 2ms under active 500-task Batch load: {latencies_ms:?}"
        );

        batch_thread.join().unwrap();
    }

    #[test]
    fn panic_propagates_cleanly_without_poisoning_or_leaking_workers() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = scheduler.par_map_indexed(32, JobPriority::Interactive, |i, _| {
                if i == 7 {
                    panic!("deliberate scheduler worker panic");
                }
                vec![i; 4]
            });
        }));
        assert!(res.is_err());

        let out = scheduler.par_map_indexed(64, JobPriority::Batch, |i, _| i + 1);
        assert_eq!(out, (1..=64).collect::<Vec<_>>());
    }

    #[test]
    fn nested_parallel_scope_degrades_cleanly_without_oversubscription_or_arena_panic() {
        use crate::scheduler::is_in_parallel_scope;
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let outer = scheduler.par_map_indexed(16, JobPriority::Batch, |i, _| {
            assert!(is_in_parallel_scope());
            assert_eq!(scheduler.effective_fast_lanes(), 1);
            assert!(scheduler.fast_executor().is_seq());
            let mut buf = vec![0usize; 32];
            scheduler
                .par_chunks_mut(
                    &mut buf,
                    4,
                    DispatchOptions::interactive(),
                    |base, chunk, _| {
                        for (k, slot) in chunk.iter_mut().enumerate() {
                            *slot = i * 100 + base + k;
                        }
                    },
                )
                .unwrap();
            buf.into_iter().sum::<usize>()
        });
        for (i, sum) in outer.into_iter().enumerate() {
            let expected: usize = (0..32).map(|k| i * 100 + k).sum();
            assert_eq!(sum, expected);
        }
    }

    #[test]
    fn try_yield_one_pending_task_does_not_self_deadlock_par_try_map_with_lane_state() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let out: Vec<usize> = scheduler
            .par_try_map_with_lane_state(
                64,
                DispatchOptions::interactive().with_grain(1),
                || Ok::<usize, &'static str>(0),
                |i, state, _ctx| {
                    *state += 1;
                    // Previously, yielding inside `par_try_map_with_lane_state` spoofed
                    // `lane_id = 0` and re-entered the same `JobSlot`, causing instant
                    // mutex self-deadlock.
                    let _ = try_yield_one_pending_task();
                    Ok(i * 7 + 1)
                },
            )
            .unwrap();
        assert_eq!(out, (0..64).map(|i| i * 7 + 1).collect::<Vec<_>>());
    }

    #[test]
    fn try_yield_one_pending_task_preserves_ecore_policy_and_real_lane_id() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;

        let mut policy = test_policy(2, 2);
        policy.ecore_min_batch_items = 2;
        policy.ecore_min_task_us = 1;
        let scheduler = Arc::new(WorkScheduler::with_policy(policy));
        // Eagerly start efficiency workers so E-core tasks run deterministically.
        scheduler.ensure_ecores_started();

        let ecore_yielded = Arc::new(AtomicBool::new(false));
        let interactive_violation = Arc::new(AtomicBool::new(false));
        let interactive_done = Arc::new(AtomicBool::new(false));
        let start_barrier = Arc::new(Barrier::new(2));

        let s_ui = Arc::clone(&scheduler);
        let b_ui = Arc::clone(&start_barrier);
        let viol = Arc::clone(&interactive_violation);
        let done = Arc::clone(&interactive_done);
        let ui_handle = thread::spawn(move || {
            b_ui.wait();
            for _ in 0..4 {
                s_ui.par_for_each_with_options(
                    16,
                    DispatchOptions::interactive().with_grain(1),
                    |_, ctx| {
                        let is_eff_thread = thread::current()
                            .name()
                            .is_some_and(|n| n.starts_with("cauldrun-eff-"));
                        if !ctx.is_fast_core || is_eff_thread {
                            viol.store(true, Ordering::SeqCst);
                        }
                        thread::sleep(Duration::from_micros(200));
                    },
                )
                .unwrap();
            }
            done.store(true, Ordering::Release);
        });

        let ey = Arc::clone(&ecore_yielded);
        let done_check = Arc::clone(&interactive_done);
        start_barrier.wait();
        scheduler
            .par_for_each_with_options(32, DispatchOptions::batch(500).with_grain(1), |_, ctx| {
                if !ctx.is_fast_core {
                    ey.store(true, Ordering::Release);
                    let _ = try_yield_one_pending_task();
                } else if !done_check.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_micros(300));
                }
            })
            .unwrap();

        ui_handle.join().unwrap();
        assert!(
            !interactive_violation.load(Ordering::SeqCst),
            "E-core worker must never steal Interactive work via try_yield_one_pending_task"
        );

        // Verify a FastPool worker yielding into another job keeps its real lane_id (> 0)
        // rather than spoofing lane_id == 0.
        let s2 = Arc::new(WorkScheduler::with_policy(test_policy(3, 0)));
        let worker_yielded_lane = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(AtomicBool::new(false));
        let s2_bg = Arc::clone(&s2);
        let gate_bg = Arc::clone(&gate);
        let wyl = Arc::clone(&worker_yielded_lane);
        let bg = thread::spawn(move || {
            while !gate_bg.load(Ordering::Acquire) {
                thread::yield_now();
            }
            s2_bg
                .par_for_each_with_options(
                    32,
                    DispatchOptions::interactive().with_grain(1),
                    |_, ctx| {
                        let on_fast_worker = thread::current()
                            .name()
                            .is_some_and(|n| n.starts_with("cauldrun-fast-"));
                        if on_fast_worker {
                            assert!(
                                ctx.lane_id > 0,
                                "fast worker must preserve real lane_id > 0, got {}",
                                ctx.lane_id
                            );
                            wyl.fetch_max(ctx.lane_id, Ordering::Relaxed);
                        }
                        thread::sleep(Duration::from_micros(100));
                    },
                )
                .unwrap();
        });

        s2.par_for_each_with_options(
            16,
            DispatchOptions::batch(500).fast_only().with_grain(1),
            |_, ctx| {
                gate.store(true, Ordering::Release);
                if ctx.lane_id > 0 {
                    for _ in 0..8 {
                        if try_yield_one_pending_task() {
                            break;
                        }
                        thread::sleep(Duration::from_micros(100));
                    }
                } else {
                    thread::sleep(Duration::from_micros(200));
                }
            },
        )
        .unwrap();
        bg.join().unwrap();
    }
}
