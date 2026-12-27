//! Lock-free [`Sme2Governor`] hardware coprocessor permit limiter with thread-local re-entrancy
//! and telemetry counters.
//!
//! Hardware `SME2` outer-product matrix units are cluster-shared scarce resources (`K_sme2* = 3`
//! on 6-fast-core Apple M6). Bounding concurrent `smstart` regions via [`Sme2Permit`]
//! eliminates `T=6..12` arbiter contention cliffs while allowing saturated threads to spill medium
//! matrices (`<= neon_spillover_max_dim`) onto per-core NEON `fmla` pipelines or cooperatively run
//! pending scalar tasks.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::arbiter::HardwareArbiter;
use crate::policy::SchedulerPolicy;
use crate::scheduler::{
    CachePadded, JobPriority, current_ambient_priority, try_yield_one_pending_task,
};
use cauldrun_core::{
    CoprocessorThresholds, MatrixUnitGovernor, MatrixUnitLease, register_default_matrix_governor,
};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

// Single-word packed synchronization state for `Sme2Governor`:
//   bits  0..20 : `available` permits (up to 1,048,575)
//   bits 20..42 : `interactive_waiters` (up to 4,194,303)
//   bits 42..64 : `batch_waiters` (up to 4,194,303)
// Packing all three counters into one `CachePadded<AtomicU64>` lets `release_raw` increment
// `available` and observe waiter counts in a single atomic RMW on a single cache line.
const AVAIL_BITS: u32 = 20;
const AVAIL_MASK: u64 = (1u64 << AVAIL_BITS) - 1;
const AVAIL_ONE: u64 = 1u64;
const UI_WAIT_SHIFT: u32 = AVAIL_BITS;
const UI_WAIT_BITS: u32 = 22;
const UI_WAIT_MASK: u64 = ((1u64 << UI_WAIT_BITS) - 1) << UI_WAIT_SHIFT;
const UI_WAIT_ONE: u64 = 1u64 << UI_WAIT_SHIFT;
const BATCH_WAIT_SHIFT: u32 = UI_WAIT_SHIFT + UI_WAIT_BITS;
const BATCH_WAIT_BITS: u32 = 22;
const BATCH_WAIT_MASK: u64 = ((1u64 << BATCH_WAIT_BITS) - 1) << BATCH_WAIT_SHIFT;
const BATCH_WAIT_ONE: u64 = 1u64 << BATCH_WAIT_SHIFT;
const ANY_WAITERS_MASK: u64 = UI_WAIT_MASK | BATCH_WAIT_MASK;

thread_local! {
    /// `(governor_address, nested_depth)` tracking re-entrant permit ownership on this thread.
    /// Pure `Copy` type (no `Drop`, zero macOS TLS destructor heap allocation).
    static REENTRANT_OWNER: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
}

/// Snapshot of [`Sme2Governor`] runtime counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sme2StatsSnapshot {
    /// Upper bound on concurrent independent SME2 streams.
    pub max_permits: usize,
    /// Unallocated permits at capture time, including reserved permits.
    pub available_permits: usize,
    /// Successful acquisitions excluding reentrant use of a held permit.
    pub sme2_acquired: u64,
    /// Kernels recorded as routed to NEON.
    pub neon_spilled: u64,
    /// Batched SME2 solves recorded by the caller.
    pub sme2_batched: u64,
    /// Blocking acquisitions that failed their initial attempt.
    pub sme2_waited: u64,
}

#[derive(Debug)]
enum ArbiterBinding {
    None,
    Global,
    Local(Arc<HardwareArbiter>),
}

/// Lock-free permit limiter governing concurrent `SME2` (`smstart`) streams.
#[derive(Debug)]
pub struct Sme2Governor {
    max_permits: usize,
    thresholds: CoprocessorThresholds,
    arbiter: ArbiterBinding,
    /// Packed `(batch_waiters: u22 << 42) | (interactive_waiters: u22 << 20) | (available: u20)`.
    state: CachePadded<AtomicU64>,
    wait_mu: Mutex<()>,
    interactive_cv: Condvar,
    batch_cv: Condvar,
    sme2_acquired: CachePadded<AtomicU64>,
    neon_spilled: CachePadded<AtomicU64>,
    sme2_batched: CachePadded<AtomicU64>,
    sme2_waited: CachePadded<AtomicU64>,
}

static GLOBAL_SME2_GOVERNOR: OnceLock<Sme2Governor> = OnceLock::new();
static GLOBAL_SME2_GOVERNOR_REGISTERED: OnceLock<&'static Sme2Governor> = OnceLock::new();

impl Sme2Governor {
    /// Return the process-wide [`Sme2Governor`] sized to `SchedulerPolicy::default_for_host().max_concurrent_sme2`,
    /// registering it as the default [`MatrixUnitGovernor`] in `cauldrun-core`.
    #[inline]
    pub fn global() -> &'static Self {
        GLOBAL_SME2_GOVERNOR_REGISTERED.get_or_init(|| {
            let gov = GLOBAL_SME2_GOVERNOR.get_or_init(|| {
                let policy = SchedulerPolicy::default_for_host();
                Self::new_inner(
                    policy.max_concurrent_sme2,
                    policy.coprocessor_thresholds(),
                    ArbiterBinding::Global,
                )
            });
            register_default_matrix_governor(gov);
            gov
        })
    }

    /// Construct an isolated [`Sme2Governor`] allowing at most `max_permits` (`>= 1`) concurrent
    /// holders without touching any process-wide singleton.
    pub fn with_limit(max_permits: usize) -> Self {
        Self::new_inner(
            max_permits,
            CoprocessorThresholds::DEFAULT,
            ArbiterBinding::None,
        )
    }

    /// Construct an isolated [`Sme2Governor`] configured from `policy` without touching any
    /// process-wide singleton.
    pub fn with_policy(policy: &SchedulerPolicy) -> Self {
        Self::new_inner(
            policy.max_concurrent_sme2,
            policy.coprocessor_thresholds(),
            ArbiterBinding::None,
        )
    }

    /// Construct an isolated [`Sme2Governor`] bound to an isolated [`HardwareArbiter`].
    pub(crate) fn with_policy_and_arbiter(
        policy: &SchedulerPolicy,
        arbiter: Arc<HardwareArbiter>,
    ) -> Self {
        Self::new_inner(
            policy.max_concurrent_sme2,
            policy.coprocessor_thresholds(),
            ArbiterBinding::Local(arbiter),
        )
    }

    fn new_inner(
        max_permits: usize,
        thresholds: CoprocessorThresholds,
        arbiter: ArbiterBinding,
    ) -> Self {
        let cap = max_permits.clamp(1, AVAIL_MASK as usize);

        Self {
            max_permits: cap,
            thresholds,
            arbiter,
            state: CachePadded::new(AtomicU64::new(cap as u64)),
            wait_mu: Mutex::new(()),
            interactive_cv: Condvar::new(),
            batch_cv: Condvar::new(),
            sme2_acquired: CachePadded::new(AtomicU64::new(0)),
            neon_spilled: CachePadded::new(AtomicU64::new(0)),
            sme2_batched: CachePadded::new(AtomicU64::new(0)),
            sme2_waited: CachePadded::new(AtomicU64::new(0)),
        }
    }

    #[cfg(test)]
    #[inline]
    fn interactive_waiter_count(&self) -> usize {
        ((self.state.load(Ordering::SeqCst) & UI_WAIT_MASK) >> UI_WAIT_SHIFT) as usize
    }

    #[cfg(test)]
    #[inline]
    fn batch_waiter_count(&self) -> usize {
        ((self.state.load(Ordering::SeqCst) & BATCH_WAIT_MASK) >> BATCH_WAIT_SHIFT) as usize
    }

    /// Wake parked waiters on the global governor only if it has already been initialized.
    #[inline]
    pub(crate) fn notify_global_if_initialized() {
        if let Some(gov) = GLOBAL_SME2_GOVERNOR.get() {
            gov.notify_all_waiters();
        }
    }

    /// Wake any parked waiters (called by [`HardwareArbiter`] when an [`InteractiveLease`](crate::InteractiveLease) releases).
    #[inline]
    pub fn notify_all_waiters(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        let cur = self.state.load(Ordering::SeqCst);
        if (cur & ANY_WAITERS_MASK) != 0 {
            let has_interactive = (cur & UI_WAIT_MASK) != 0;
            let has_batch = (cur & BATCH_WAIT_MASK) != 0;
            let _g = self.wait_mu.lock();
            let latest = self.state.load(Ordering::SeqCst);

            if has_interactive || (latest & UI_WAIT_MASK) != 0 {
                self.interactive_cv.notify_all();
            }
            if has_batch || (latest & BATCH_WAIT_MASK) != 0 {
                self.batch_cv.notify_all();
            }
        }
    }

    #[inline]
    fn current_batch_reserved_no_notify(&self) -> (usize, bool) {
        match &self.arbiter {
            ArbiterBinding::None => (0, false),
            ArbiterBinding::Global => {
                HardwareArbiter::global().sme2_reserved_for_limit_no_notify(self.max_permits)
            }
            ArbiterBinding::Local(arbiter) => {
                arbiter.sme2_reserved_for_limit_no_notify(self.max_permits)
            }
        }
    }

    #[inline]
    fn id(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }

    /// Configured concurrency limit (`K_sme2*`).
    #[inline]
    pub fn max_permits(&self) -> usize {
        self.max_permits
    }

    /// Number of currently unallocated permits.
    #[inline]
    pub fn available_permits(&self) -> usize {
        (self.state.load(Ordering::Relaxed) & AVAIL_MASK) as usize
    }

    /// Non-blocking attempt to acquire an `SME2` permit using ambient [`JobPriority`].
    ///
    /// If the calling thread already holds a permit on this governor (e.g. an outer blocked
    /// `LU` / `QR` / `TRSM` / 4M `Complex` sweep), returns immediately with zero atomic traffic.
    /// On the global governor, `JobPriority::Batch` respects any active `InteractiveLease`
    /// interactive permit reservation in [`HardwareArbiter::global`].
    #[inline]
    pub fn try_acquire(&self) -> Option<Sme2Permit<'_>> {
        let prio = current_ambient_priority().unwrap_or(JobPriority::Batch);
        self.try_acquire_for(prio)
    }

    /// Non-blocking attempt to acquire an `SME2` permit for explicit `priority`.
    #[inline]
    pub fn try_acquire_for(&self, priority: JobPriority) -> Option<Sme2Permit<'_>> {
        match &self.arbiter {
            ArbiterBinding::None => self.try_acquire_with_reserved_and_shm(0, None),
            ArbiterBinding::Global => {
                self.try_acquire_with_arbiter(priority, HardwareArbiter::global())
            }
            ArbiterBinding::Local(arbiter) => self.try_acquire_with_arbiter(priority, arbiter),
        }
    }

    /// Non-blocking attempt to acquire an `SME2` permit honoring `arbiter`'s active `InteractiveLease`.
    #[inline]
    pub fn try_acquire_with_arbiter(
        &self,
        priority: JobPriority,
        arbiter: &HardwareArbiter,
    ) -> Option<Sme2Permit<'_>> {
        let (permit, lease_cleared) = self.try_acquire_with_arbiter_no_notify(priority, arbiter);
        if lease_cleared {
            self.notify_all_waiters();
        }
        permit
    }

    #[inline]
    fn try_acquire_with_arbiter_no_notify(
        &self,
        priority: JobPriority,
        arbiter: &HardwareArbiter,
    ) -> (Option<Sme2Permit<'_>>, bool) {
        let (reserved, lease_cleared) = if priority == JobPriority::Batch {
            arbiter.sme2_reserved_for_limit_no_notify(self.max_permits)
        } else {
            (0, false)
        };
        let shm = match &self.arbiter {
            ArbiterBinding::None => None,
            ArbiterBinding::Global | ArbiterBinding::Local(_) => arbiter.shm_arbiter(),
        };
        let permit = self.try_acquire_with_reserved_and_shm(reserved, shm);
        if permit.is_none() && reserved > 0 && self.available_permits() > 0 {
            arbiter.record_batch_sme2_reservation();
        }
        (permit, lease_cleared)
    }

    #[inline]
    fn try_acquire_with_reserved_and_shm(
        &self,
        reserved: usize,
        shm: Option<&crate::shm::ShmArbiter>,
    ) -> Option<Sme2Permit<'_>> {
        let my_id = self.id();
        let (owner, depth) = REENTRANT_OWNER.with(Cell::get);
        if owner == my_id && depth > 0 {
            REENTRANT_OWNER.with(|c| c.set((my_id, depth + 1)));
            return Some(Sme2Permit {
                _thread: std::marker::PhantomData,
                governor: self,
                reentrant: true,
            });
        }

        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let avail = (cur & AVAIL_MASK) as usize;
            if avail <= reserved {
                return None;
            }

            match self.state.compare_exchange_weak(
                cur,
                cur - AVAIL_ONE,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.sme2_acquired.fetch_add(1, Ordering::Relaxed);
                    if let Some(shm) = shm {
                        shm.add_sme2_permits(1);
                    }
                    cauldrun_core::trace::record_instant(
                        cauldrun_core::trace::TraceEventKind::Sme2Acquire,
                        (avail - 1) as u32,
                        0,
                    );
                    if depth == 0 {
                        REENTRANT_OWNER.with(|c| c.set((my_id, 1)));
                    }
                    return Some(Sme2Permit {
                        _thread: std::marker::PhantomData,
                        governor: self,
                        reentrant: false,
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    /// Acquire an `SME2` permit using ambient [`JobPriority`], cooperatively running pending
    /// scalar/NEON tasks from `WorkScheduler` (if inside a worker/driver) or parking quietly on
    /// the turnstile `Condvar` so waiting threads do not burn CPU or bounce the `available` cache line.
    pub fn acquire_or_yield(&self) -> Sme2Permit<'_> {
        let prio = current_ambient_priority().unwrap_or(JobPriority::Batch);
        self.acquire_or_yield_for(prio)
    }

    /// Acquire an `SME2` permit for explicit `priority`.
    pub fn acquire_or_yield_for(&self, priority: JobPriority) -> Sme2Permit<'_> {
        match &self.arbiter {
            ArbiterBinding::None => self.acquire_or_yield_inner(
                priority,
                || (self.try_acquire_with_reserved_and_shm(0, None), false),
                || (false, false),
            ),
            ArbiterBinding::Global => {
                self.acquire_or_yield_with_arbiter(priority, HardwareArbiter::global())
            }
            ArbiterBinding::Local(arbiter) => self.acquire_or_yield_with_arbiter(priority, arbiter),
        }
    }

    /// Acquire an `SME2` permit honoring `arbiter`'s active `InteractiveLease` reservation.
    pub fn acquire_or_yield_with_arbiter(
        &self,
        priority: JobPriority,
        arbiter: &HardwareArbiter,
    ) -> Sme2Permit<'_> {
        self.acquire_or_yield_inner(
            priority,
            || self.try_acquire_with_arbiter_no_notify(priority, arbiter),
            || {
                if priority == JobPriority::Batch {
                    let (reserved, cleared) =
                        arbiter.sme2_reserved_for_limit_no_notify(self.max_permits);
                    (reserved > 0, cleared)
                } else {
                    (false, false)
                }
            },
        )
    }

    fn acquire_or_yield_inner<'a, TryFn, ResFn>(
        &'a self,
        priority: JobPriority,
        try_fn: TryFn,
        has_reservation: ResFn,
    ) -> Sme2Permit<'a>
    where
        TryFn: Fn() -> (Option<Sme2Permit<'a>>, bool),
        ResFn: Fn() -> (bool, bool),
    {
        let (first_permit, first_cleared) = try_fn();
        if first_cleared {
            self.notify_all_waiters();
        }
        if let Some(permit) = first_permit {
            return permit;
        }

        self.sme2_waited.fetch_add(1, Ordering::Relaxed);
        let _wait_span = cauldrun_core::trace::TraceSpan::enter(
            cauldrun_core::trace::TraceEventKind::Sme2Wait,
            u32::from(priority == JobPriority::Interactive),
            0,
        );
        let (waiter_one, cv) = match priority {
            JobPriority::Interactive => (UI_WAIT_ONE, &self.interactive_cv),
            JobPriority::Batch => (BATCH_WAIT_ONE, &self.batch_cv),
        };

        loop {
            for _ in 0..32 {
                let (permit, cleared) = try_fn();
                if cleared {
                    self.notify_all_waiters();
                }
                if let Some(permit) = permit {
                    return permit;
                }
                std::hint::spin_loop();
            }

            if try_yield_one_pending_task() {
                continue;
            }

            // Park quietly on the priority-separated turnstile until an active holder drops its
            // permit or an interactive lease expires.
            struct WaiterGuard<'g> {
                state: &'g AtomicU64,
                delta: u64,
            }
            impl Drop for WaiterGuard<'_> {
                fn drop(&mut self) {
                    self.state.fetch_sub(self.delta, Ordering::SeqCst);
                }
            }

            self.state.fetch_add(waiter_one, Ordering::SeqCst);
            std::sync::atomic::fence(Ordering::SeqCst);
            let _waiter_guard = WaiterGuard {
                state: &self.state,
                delta: waiter_one,
            };
            let mut guard = self
                .wait_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            loop {
                let (permit, cleared) = try_fn();
                if cleared {
                    self.batch_cv.notify_all();
                }
                if let Some(permit) = permit {
                    drop(guard);
                    return permit;
                }

                if priority == JobPriority::Batch {
                    let (reserved, res_cleared) = has_reservation();
                    if res_cleared {
                        self.batch_cv.notify_all();
                        continue;
                    }
                    if reserved {
                        let (g, _) = cv
                            .wait_timeout(guard, Duration::from_millis(5))
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard = g;
                        continue;
                    }
                }

                guard = cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
    }

    /// Record that a saturated thread spilled a medium matrix onto the per-core NEON `fmla` kernel.
    #[inline]
    pub fn record_neon_spill(&self) {
        self.neon_spilled.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a batched multi-RHS dense/sparse solve (`nrhs >= multi_rhs_batch_min`).
    #[inline]
    pub fn record_sme2_batched(&self) {
        self.sme2_batched.fetch_add(1, Ordering::Relaxed);
    }

    /// Snapshot live governor counters.
    #[inline]
    pub fn stats(&self) -> Sme2StatsSnapshot {
        Sme2StatsSnapshot {
            max_permits: self.max_permits,
            available_permits: self.available_permits(),
            sme2_acquired: self.sme2_acquired.load(Ordering::Relaxed),
            neon_spilled: self.neon_spilled.load(Ordering::Relaxed),
            sme2_batched: self.sme2_batched.load(Ordering::Relaxed),
            sme2_waited: self.sme2_waited.load(Ordering::Relaxed),
        }
    }
}

/// RAII handle granting exclusive right to enter an `SME2` (`smstart`) kernel stream.
#[derive(Debug)]
pub struct Sme2Permit<'a> {
    governor: &'a Sme2Governor,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
    reentrant: bool,
}

impl Sme2Governor {
    #[inline]
    fn bound_shm_arbiter(&self) -> Option<&crate::shm::ShmArbiter> {
        match &self.arbiter {
            ArbiterBinding::None => None,
            ArbiterBinding::Global => HardwareArbiter::global().shm_arbiter(),
            ArbiterBinding::Local(arb) => arb.shm_arbiter(),
        }
    }

    #[inline]
    fn release_raw(&self, reentrant: bool) {
        let my_id = self.id();
        let (owner, depth) = REENTRANT_OWNER.with(Cell::get);
        if owner == my_id && depth > 0 {
            // Leases can be dropped in any order. The last lease returns the slot.
            if depth > 1 {
                REENTRANT_OWNER.with(|c| c.set((my_id, depth - 1)));
                return;
            }
            REENTRANT_OWNER.with(|c| c.set((0, 0)));
        } else if reentrant {
            return;
        }

        if let Some(shm) = self.bound_shm_arbiter() {
            shm.sub_sme2_permits(1);
        }

        // Single atomic RMW on the packed `(batch_waiters | interactive_waiters | available)` word
        // establishes a total modification order with waiter registration on the exact same atomic,
        // eliminating separate cache-line reads and `SeqCst` fences on the uncontended fast path.
        let prev = self.state.fetch_add(AVAIL_ONE, Ordering::AcqRel);
        if (prev & ANY_WAITERS_MASK) != 0 {
            // Acquire lock briefly to avoid lost wakeup between waiter's `try_acquire` and `wait`.
            // Prioritize Interactive waiters over Batch waiters, waking one waiter per permit.
            let _g = self.wait_mu.lock();
            let cur = self.state.load(Ordering::Acquire);

            if (cur & UI_WAIT_MASK) != 0 {
                self.interactive_cv.notify_one();
            } else if (cur & BATCH_WAIT_MASK) != 0 {
                let (reserved, lease_cleared) = self.current_batch_reserved_no_notify();
                if lease_cleared {
                    self.batch_cv.notify_all();
                } else if ((cur & AVAIL_MASK) as usize) > reserved {
                    self.batch_cv.notify_one();
                }
            }
        }
    }
}

impl<'a> Sme2Permit<'a> {
    /// Convert this permit into a type-erased, zero-allocation [`MatrixUnitLease`].
    #[inline]
    pub fn into_lease(self) -> MatrixUnitLease<'a> {
        let governor = self.governor;
        let reentrant = self.reentrant;
        std::mem::forget(self);
        MatrixUnitLease::new(governor, reentrant)
    }
}

impl Drop for Sme2Permit<'_> {
    #[inline]
    fn drop(&mut self) {
        self.governor.release_raw(self.reentrant);
    }
}

impl MatrixUnitGovernor for Sme2Governor {
    fn record_batch(&self) {
        self.record_sme2_batched()
    }
    fn release(&self, reentrant: bool) {
        self.release_raw(reentrant);
    }

    #[inline]
    fn thresholds(&self) -> CoprocessorThresholds {
        self.thresholds
    }

    #[inline]
    fn try_acquire(&self) -> Option<MatrixUnitLease<'_>> {
        Sme2Governor::try_acquire(self).map(Sme2Permit::into_lease)
    }

    #[inline]
    fn acquire_or_spill(&self, work_flops: usize) -> Option<MatrixUnitLease<'_>> {
        if let Some(permit) = Sme2Governor::try_acquire(self) {
            return Some(permit.into_lease());
        }
        if work_flops <= self.thresholds.vector_spillover_max_flops {
            self.record_neon_spill();
            return None;
        }
        Some(self.acquire_or_yield().into_lease())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[test]
    fn dropping_the_first_permit_keeps_the_nested_slot() {
        let governor = Sme2Governor::with_limit(1);
        let first = governor.try_acquire().unwrap();
        let second = governor.try_acquire().unwrap().into_lease();
        drop(first);
        assert_eq!(governor.available_permits(), 0);
        drop(second);
        assert_eq!(governor.available_permits(), 1);
    }

    #[test]
    fn reentrant_permit_uses_single_slot_and_restores_cleanly() {
        let gov = Sme2Governor::with_limit(2);
        assert_eq!(gov.available_permits(), 2);
        {
            let p1 = gov.try_acquire().expect("first permit");
            assert_eq!(gov.available_permits(), 1);
            {
                let p2 = gov.try_acquire().expect("reentrant permit");
                assert_eq!(gov.available_permits(), 1);
                assert_eq!(gov.stats().sme2_acquired, 1);
                drop(p2);
            }
            assert_eq!(gov.available_permits(), 1);
            drop(p1);
        }
        assert_eq!(gov.available_permits(), 2);
    }

    #[test]
    fn permit_limit_strictly_bounds_concurrent_holders() {
        let limit = 2usize;
        let gov = Arc::new(Sme2Governor::with_limit(limit));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let spilled = Arc::new(AtomicUsize::new(0));
        let bar = Arc::new(Barrier::new(6));

        thread::scope(|s| {
            for _ in 0..6 {
                let g = Arc::clone(&gov);
                let a = Arc::clone(&active);
                let p = Arc::clone(&peak);
                let sp = Arc::clone(&spilled);
                let b = Arc::clone(&bar);
                s.spawn(move || {
                    b.wait();
                    for iter in 0..60 {
                        if iter % 2 == 0 {
                            if let Some(_permit) = g.try_acquire() {
                                let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
                                p.fetch_max(cur, Ordering::SeqCst);
                                for _ in 0..30 {
                                    std::hint::spin_loop();
                                }
                                a.fetch_sub(1, Ordering::SeqCst);
                            } else {
                                g.record_neon_spill();
                                sp.fetch_add(1, Ordering::Relaxed);
                            }
                        } else {
                            let _permit = g.acquire_or_yield();
                            let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
                            p.fetch_max(cur, Ordering::SeqCst);
                            for _ in 0..20 {
                                std::hint::spin_loop();
                            }
                            a.fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                });
            }
        });

        assert!(peak.load(Ordering::SeqCst) <= limit);
        assert_eq!(gov.available_permits(), limit);
        assert_eq!(
            gov.stats().neon_spilled as usize,
            spilled.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn interactive_lease_reserves_interactive_sme2_permit_without_exceeding_k_sme2() {
        let mut policy = SchedulerPolicy::default_for_host().clone();
        policy.max_concurrent_sme2 = 3;
        let arbiter = HardwareArbiter::with_policy(policy);
        let gov = Arc::new(Sme2Governor::with_limit(3));

        // While unleased, Batch can acquire all 3 permits (100% K_sme2*).
        let (tx_hold, rx_hold) = std::sync::mpsc::channel::<()>();
        let (tx_ready, rx_ready) = std::sync::mpsc::channel::<()>();
        {
            let _lease = arbiter.acquire_interactive_lease("client-1", Duration::from_millis(200));
            // Spawn 2 batch holders on separate threads (reentrancy is per-thread).
            let g1 = Arc::clone(&gov);
            let g2 = Arc::clone(&gov);
            let arb_ref = &arbiter;
            let tx_r1 = tx_ready.clone();
            let tx_r2 = tx_ready;
            let (tx_h2, rx_h2) = std::sync::mpsc::channel::<()>();

            thread::scope(|s| {
                s.spawn(move || {
                    let _p = g1
                        .try_acquire_with_arbiter(JobPriority::Batch, arb_ref)
                        .expect("batch holder 1 gets permit");
                    tx_r1.send(()).unwrap();
                    let _ = rx_hold.recv();
                });
                s.spawn(move || {
                    let _p = g2
                        .try_acquire_with_arbiter(JobPriority::Batch, arb_ref)
                        .expect("batch holder 2 gets permit");
                    tx_r2.send(()).unwrap();
                    let _ = rx_h2.recv();
                });

                rx_ready.recv().unwrap();
                rx_ready.recv().unwrap();

                // 2 of 3 permits held by Batch; 3rd is reserved for Interactive!
                assert_eq!(gov.available_permits(), 1);
                assert!(
                    gov.try_acquire_with_arbiter(JobPriority::Batch, &arbiter)
                        .is_none(),
                    "3rd Batch permit must be refused while InteractiveLease reserves 1 permit"
                );
                assert!(arbiter.stats().batch_sme2_reservations_enforced >= 1);

                // Interactive thread acquires the reserved 3rd permit instantaneously!
                let p_ui = gov
                    .try_acquire_with_arbiter(JobPriority::Interactive, &arbiter)
                    .expect("Interactive acquires reserved SME2 permit with zero wait");
                assert_eq!(gov.available_permits(), 0);
                drop(p_ui);
                assert_eq!(gov.available_permits(), 1);

                let _ = tx_hold.send(());
                let _ = tx_h2.send(());
            });
        }

        // Lease dropped -> Batch can now take all 3 permits across 3 threads.
        assert_eq!(gov.available_permits(), 3);
        let acquired = Arc::new(AtomicUsize::new(0));
        let bar = Arc::new(Barrier::new(3));
        thread::scope(|s| {
            for _ in 0..3 {
                let g = Arc::clone(&gov);
                let a = Arc::clone(&acquired);
                let b = Arc::clone(&bar);
                let arb = &arbiter;
                s.spawn(move || {
                    let _p = g
                        .try_acquire_with_arbiter(JobPriority::Batch, arb)
                        .expect("unleased batch gets full K_sme2*");
                    a.fetch_add(1, Ordering::SeqCst);
                    b.wait();
                });
            }
        });
        assert_eq!(acquired.load(Ordering::SeqCst), 3);
        assert_eq!(gov.available_permits(), 3);
    }

    #[test]
    fn interactive_waiter_is_not_starved_when_batch_waiters_are_parked_under_lease() {
        use std::sync::mpsc;

        let mut policy = SchedulerPolicy::default_for_host().clone();
        policy.max_concurrent_sme2 = 2;
        let arbiter = HardwareArbiter::with_policy(policy);
        let gov = Arc::new(Sme2Governor::with_limit(2));

        let lease = arbiter.acquire_interactive_lease("ui-client", Duration::from_secs(2));
        let (tx_hold1, rx_hold1) = mpsc::channel::<()>();
        let (tx_hold2, rx_hold2) = mpsc::channel::<()>();
        let (tx_held, rx_held) = mpsc::channel::<()>();
        let (tx_ui_got, rx_ui_got) = mpsc::channel::<()>();

        thread::scope(|s| {
            // Hold both permits so `available == 0`.
            let g1 = Arc::clone(&gov);
            let arb = &arbiter;
            let th1 = tx_held.clone();
            s.spawn(move || {
                let _p = g1
                    .try_acquire_with_arbiter(JobPriority::Interactive, arb)
                    .expect("holder 1");
                th1.send(()).unwrap();
                let _ = rx_hold1.recv();
            });
            let g2 = Arc::clone(&gov);
            let th2 = tx_held;
            s.spawn(move || {
                let _p = g2
                    .try_acquire_with_arbiter(JobPriority::Interactive, arb)
                    .expect("holder 2");
                th2.send(()).unwrap();
                let _ = rx_hold2.recv();
            });

            rx_held.recv().unwrap();
            rx_held.recv().unwrap();
            assert_eq!(gov.available_permits(), 0);

            // Park 4 Batch waiters first (cannot acquire when `available == 1 <= reserved`).
            let batch_done = Arc::new(AtomicUsize::new(0));
            for _ in 0..4 {
                let gb = Arc::clone(&gov);
                let bd = Arc::clone(&batch_done);
                s.spawn(move || {
                    let _p = gb.acquire_or_yield_with_arbiter(JobPriority::Batch, arb);
                    bd.fetch_add(1, Ordering::SeqCst);
                });
            }

            // Park 1 Interactive waiter behind them on the same condvar.
            let gui = Arc::clone(&gov);
            s.spawn(move || {
                let _p = gui.acquire_or_yield_with_arbiter(JobPriority::Interactive, arb);
                tx_ui_got.send(()).unwrap();
            });

            // Wait until all 5 waiters are parked on the interactive/batch condvars.
            let start = std::time::Instant::now();
            while gov.interactive_waiter_count() + gov.batch_waiter_count() < 5 {
                assert!(
                    start.elapsed() < Duration::from_secs(2),
                    "waiters failed to park"
                );
                thread::yield_now();
            }

            // Release ONE permit (`available` becomes `1 == reserved`).
            // Batch waiters are still blocked by the reservation, so Interactive MUST wake and win.
            tx_hold1.send(()).unwrap();
            rx_ui_got
                .recv_timeout(Duration::from_secs(2))
                .expect("interactive waiter must not starve behind parked batch waiters");

            // Now release the second permit and the interactive lease so Batch waiters finish.
            drop(lease);
            gov.notify_all_waiters();
            tx_hold2.send(()).unwrap();
        });

        assert_eq!(gov.available_permits(), 2);
    }

    #[test]
    fn interactive_waiter_wakes_before_earlier_batch_waiters_without_lease() {
        let gov = Arc::new(Sme2Governor::with_limit(1));
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        thread::scope(|s| {
            let (tx_held, rx_held) = std::sync::mpsc::channel();
            let (tx_release, rx_release) = std::sync::mpsc::channel();
            let gh = Arc::clone(&gov);
            s.spawn(move || {
                let _p = gh.try_acquire_for(JobPriority::Batch).expect("holder");
                tx_held.send(()).unwrap();
                let _ = rx_release.recv();
            });
            rx_held.recv().unwrap();

            // Park 2 Batch waiters first.
            for _ in 0..2 {
                let gb = Arc::clone(&gov);
                let ord = Arc::clone(&order);
                s.spawn(move || {
                    let _p = gb.acquire_or_yield_for(JobPriority::Batch);
                    ord.lock().unwrap().push("batch");
                });
            }

            let start = std::time::Instant::now();
            while gov.batch_waiter_count() < 2 {
                assert!(start.elapsed() < Duration::from_secs(2));
                thread::yield_now();
            }

            // Park 1 Interactive waiter afterward.
            let gi = Arc::clone(&gov);
            let ord = Arc::clone(&order);
            s.spawn(move || {
                let _p = gi.acquire_or_yield_for(JobPriority::Interactive);
                ord.lock().unwrap().push("interactive");
            });

            while gov.interactive_waiter_count() < 1 {
                assert!(start.elapsed() < Duration::from_secs(2));
                thread::yield_now();
            }

            // Allow all waiters to settle into `Condvar::wait` before releasing.
            thread::sleep(Duration::from_millis(5));
            tx_release.send(()).unwrap();
        });

        let recorded = order.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        assert_eq!(
            recorded[0], "interactive",
            "Interactive waiter should wake before parked Batch waiters, got {recorded:?}"
        );
    }

    #[test]
    fn isolated_constructors_do_not_initialize_global_singletons_subprocess() {
        if std::env::var("CAULDRUN_ISOLATION_CHILD").as_deref() == Ok("1") {
            let mut policy = SchedulerPolicy::default_for_host().clone();
            policy.fast_lanes = 2;
            policy.efficiency_lanes = 0;
            let arb = HardwareArbiter::with_policy(policy.clone());
            let _ = arb.stats();
            let gov = Sme2Governor::with_limit(2);
            let _p = gov.try_acquire().expect("isolated permit");
            let pool = crate::ThreadPool::new(2);
            assert_eq!(pool.lanes(), 2);
            let sched = crate::WorkScheduler::with_policy(policy);
            let _ = sched.stats();
            assert!(
                cauldrun_core::default_matrix_governor().is_none(),
                "isolated constructors must not register the global matrix governor"
            );
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(exe)
            .env("CAULDRUN_ISOLATION_CHILD", "1")
            .args([
                "--exact",
                "sme2::tests::isolated_constructors_do_not_initialize_global_singletons_subprocess",
            ])
            .status()
            .expect("spawn isolation child");
        assert!(status.success(), "isolated singleton child check failed");
    }

    #[test]
    fn sme2_governor_mirrors_active_permits_to_attached_shm_arbiter() {
        let name = format!("cr_sme2_{}", std::process::id() % 100_000);
        let shm = Arc::new(
            crate::shm::ShmArbiter::create_ephemeral(&name).expect("create ephemeral ShmArbiter"),
        );

        let mut policy = SchedulerPolicy::default_for_host().clone();
        policy.max_concurrent_sme2 = 3;
        let arbiter = Arc::new(HardwareArbiter::with_policy_and_shm(
            policy.clone(),
            Arc::clone(&shm),
        ));
        let gov = Sme2Governor::with_policy_and_arbiter(&policy, arbiter);

        assert_eq!(shm.active_sme2_permits(), 0);
        let p1 = gov.try_acquire().expect("first permit");
        assert_eq!(shm.active_sme2_permits(), 1);

        // Nested re-entrant acquisition on the same thread must not double-count.
        let p2 = gov.try_acquire().expect("reentrant permit");
        assert_eq!(shm.active_sme2_permits(), 1);

        drop(p2);
        assert_eq!(shm.active_sme2_permits(), 1);

        drop(p1);
        assert_eq!(shm.active_sme2_permits(), 0);
    }

    #[test]
    fn packed_u64_state_tracks_permits_and_waiters_on_single_cache_line() {
        let gov = Sme2Governor::with_limit(4);
        assert_eq!(std::mem::size_of_val(&gov.state), 128);
        assert_eq!(gov.available_permits(), 4);
        assert_eq!(gov.interactive_waiter_count(), 0);
        assert_eq!(gov.batch_waiter_count(), 0);

        let p = gov.try_acquire().expect("permit");
        assert_eq!(gov.available_permits(), 3);
        drop(p);
        assert_eq!(gov.available_permits(), 4);
    }
}
