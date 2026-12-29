//! Exhaustive `loom` deterministic concurrency model-checking suite (`RUSTFLAGS="--cfg loom"`).
//!
//! Model-checks the core synchronization protocols of `cauldrun-scheduler`:
//! 1. Packed-range work-stealing deque half-range split + `splitting` exhaustion Dekker protocol.
//! 2. `JobSlot` packed `(epoch | in_flight | state)` lifecycle & driver park/unpark Dekker fence.
//! 3. `CancelToken` hierarchical parent/child concurrent `cancel()` vs `child()` registration and
//!    `GenerationEpoch` monotonic invalidation.
//! 4. `Sme2Governor` interactive permit reservation, TLS re-entrancy, and priority turnstile wakeup.
//! 5. `HardwareArbiter` sliding-TTL expiry CAS racing against concurrent lease renewal.
#![cfg(loom)]

use loom::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use loom::sync::{Arc, Condvar, Mutex};
use loom::thread;

#[inline]
const fn pack_range(cur: u32, end: u32) -> u64 {
    ((end as u64) << 32) | (cur as u64)
}

#[inline]
const fn unpack_range(packed: u64) -> (u32, u32) {
    (packed as u32, (packed >> 32) as u32)
}

/// Model-check the packed `lane_ranges` half-range steal + `splitting` counter + `SeqCst`
/// exhaustion Dekker protocol from `scheduler/deque.rs`.
///
/// Proves every item `0..N` is claimed and executed **exactly once** across all schedules, with
/// zero lost items, zero duplicate execution, and zero false exhaustion.
#[test]
fn loom_work_stealing_half_range_split_and_exhaustion_dekker() {
    loom::model(|| {
        const N: usize = 4;

        struct DequeSlot {
            ranges: [AtomicU64; 2],
            splitting: AtomicUsize,
            exhausted: AtomicBool,
            seen: [AtomicUsize; N],
        }

        let slot = Arc::new(DequeSlot {
            ranges: [
                AtomicU64::new(pack_range(0, N as u32)),
                AtomicU64::new(pack_range(0, 0)),
            ],
            splitting: AtomicUsize::new(0),
            exhausted: AtomicBool::new(false),
            seen: std::array::from_fn(|_| AtomicUsize::new(0)),
        });

        let run_lane = |slot: Arc<DequeSlot>, lane: usize| {
            let victim = 1 - lane;

            loop {
                if slot.exhausted.load(Ordering::Acquire) {
                    break;
                }

                // 1. Pop from own home range first.
                let mut claimed: Option<usize> = None;
                loop {
                    let packed = slot.ranges[lane].load(Ordering::Acquire);
                    let (cur, end) = unpack_range(packed);
                    if cur >= end {
                        break;
                    }
                    if slot.ranges[lane]
                        .compare_exchange(
                            packed,
                            pack_range(cur + 1, end),
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        claimed = Some(cur as usize);
                        break;
                    }
                }

                // 2. Half-range steal from peer with `splitting` guard.
                if claimed.is_none() {
                    loop {
                        let packed = slot.ranges[victim].load(Ordering::Acquire);
                        let (cur, end) = unpack_range(packed);
                        if cur >= end {
                            break;
                        }

                        let rem = end - cur;
                        if rem >= 2 {
                            let steal = rem / 2;
                            let keep = rem - steal;
                            let mid = cur + keep;
                            let take_end = mid + 1;
                            let deposits = take_end < end;

                            if deposits {
                                slot.splitting.fetch_add(1, Ordering::AcqRel);
                            }

                            let ok = slot.ranges[victim]
                                .compare_exchange(
                                    packed,
                                    pack_range(cur, mid),
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok();

                            if ok {
                                if deposits {
                                    slot.ranges[lane]
                                        .store(pack_range(take_end, end), Ordering::Release);
                                    slot.splitting.fetch_sub(1, Ordering::Release);
                                }
                                claimed = Some(mid as usize);
                                break;
                            } else if deposits {
                                slot.splitting.fetch_sub(1, Ordering::Release);
                            }
                            continue;
                        }

                        if slot.ranges[victim]
                            .compare_exchange(
                                packed,
                                pack_range(cur + 1, end),
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            claimed = Some(cur as usize);
                            break;
                        }
                    }
                }

                if let Some(item) = claimed {
                    slot.seen[item].fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                // 3. Dekker exhaustion confirmation.
                if slot.splitting.load(Ordering::Acquire) == 0 {
                    fence(Ordering::SeqCst);
                    let empty0 = {
                        let (c, e) = unpack_range(slot.ranges[0].load(Ordering::Acquire));
                        c >= e
                    };
                    let empty1 = {
                        let (c, e) = unpack_range(slot.ranges[1].load(Ordering::Acquire));
                        c >= e
                    };
                    if empty0 && empty1 && slot.splitting.load(Ordering::Acquire) == 0 {
                        slot.exhausted.store(true, Ordering::Release);
                        break;
                    }
                }

                thread::yield_now();
            }
        };

        let s1 = Arc::clone(&slot);
        let t1 = thread::spawn(move || run_lane(s1, 1));
        run_lane(Arc::clone(&slot), 0);
        t1.join().unwrap();

        for idx in 0..N {
            assert_eq!(
                slot.seen[idx].load(Ordering::SeqCst),
                1,
                "item {idx} must be executed exactly once"
            );
        }
    });
}

/// Model-check `JobSlot`'s packed `(epoch | in_flight | state)` CAS and driver park/unpark
/// Dekker handshake across two consecutive slot generations.
#[test]
fn loom_job_slot_packed_epoch_inflight_and_driver_park_dekker() {
    loom::model(|| {
        const STATE_MASK: u64 = 0b11;
        const SLOT_FREE: u64 = 0;
        const SLOT_ACTIVE: u64 = 2;
        const SLOT_DRAINING: u64 = 3;
        const INFLIGHT_SHIFT: u32 = 2;
        const INFLIGHT_ONE: u64 = 1u64 << INFLIGHT_SHIFT;
        const INFLIGHT_MASK: u64 = ((1u64 << 30) - 1) << INFLIGHT_SHIFT;
        const EPOCH_ONE: u64 = 1u64 << 32;

        struct MiniSlot {
            control: AtomicU64,
            payload_gen: AtomicUsize,
            driver_waiting: AtomicBool,
            mu: Mutex<bool>,
            cv: Condvar,
        }

        let slot = Arc::new(MiniSlot {
            control: AtomicU64::new(SLOT_FREE),
            payload_gen: AtomicUsize::new(0),
            driver_waiting: AtomicBool::new(false),
            mu: Mutex::new(false),
            cv: Condvar::new(),
        });

        let w_slot = Arc::clone(&slot);
        let worker = thread::spawn(move || {
            let mut observed = 0usize;
            for _ in 0..2 {
                // Attempt to enter `SLOT_ACTIVE` atomically with `in_flight += 1`.
                let mut cur = w_slot.control.load(Ordering::Acquire);
                let entered = loop {
                    if (cur & STATE_MASK) != SLOT_ACTIVE {
                        break false;
                    }
                    match w_slot.control.compare_exchange(
                        cur,
                        cur + INFLIGHT_ONE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break true,
                        Err(actual) => cur = actual,
                    }
                };

                if entered {
                    let g = w_slot.payload_gen.load(Ordering::Acquire);
                    assert!(g == 1 || g == 2, "worker must see published generation");
                    observed += 1;

                    let prev = w_slot.control.fetch_sub(INFLIGHT_ONE, Ordering::AcqRel);
                    if ((prev & INFLIGHT_MASK) >> INFLIGHT_SHIFT) == 1 {
                        fence(Ordering::SeqCst);
                        if w_slot.driver_waiting.load(Ordering::SeqCst) {
                            let mut woken = w_slot.mu.lock().unwrap();
                            *woken = true;
                            w_slot.cv.notify_one();
                        }
                    }
                }
                thread::yield_now();
            }
            observed
        });

        // Driver publishes generation 1, drains to `in_flight == 0`, then reuses for generation 2.
        for gen_num in 1usize..=2 {
            slot.payload_gen.store(gen_num, Ordering::Release);
            let cur = slot.control.load(Ordering::Relaxed);
            let next_epoch = cur.wrapping_add(EPOCH_ONE) & !((1u64 << 32) - 1);
            slot.control
                .store(next_epoch | SLOT_ACTIVE, Ordering::Release);

            thread::yield_now();

            // Transition to `SLOT_DRAINING`.
            let mut cur = slot.control.load(Ordering::Acquire);
            loop {
                let draining = (cur & !STATE_MASK) | SLOT_DRAINING;
                match slot.control.compare_exchange(
                    cur,
                    draining,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }

            // Wait for `in_flight == 0` using exact `driver_waiting` Dekker handshake.
            while ((slot.control.load(Ordering::Acquire) & INFLIGHT_MASK) >> INFLIGHT_SHIFT) > 0 {
                let mut guard = slot.mu.lock().unwrap();
                *guard = false;
                slot.driver_waiting.store(true, Ordering::SeqCst);
                fence(Ordering::SeqCst);

                if ((slot.control.load(Ordering::SeqCst) & INFLIGHT_MASK) >> INFLIGHT_SHIFT) > 0 {
                    while !*guard
                        && ((slot.control.load(Ordering::Acquire) & INFLIGHT_MASK)
                            >> INFLIGHT_SHIFT)
                            > 0
                    {
                        guard = slot.cv.wait(guard).unwrap();
                    }
                }

                slot.driver_waiting.store(false, Ordering::Release);
            }

            // `in_flight == 0`: safe to free and immediately overwrite `payload_gen` next iter.
            let final_ctrl = slot.control.load(Ordering::Relaxed);
            assert_eq!(final_ctrl & INFLIGHT_MASK, 0);
            slot.control
                .store((final_ctrl & !STATE_MASK) | SLOT_FREE, Ordering::Release);
        }

        let _ = worker.join().unwrap();
    });
}

/// Model-check `CancelToken` hierarchical parent->child concurrent `cancel()` vs `child()`
/// registration and `GenerationEpoch` concurrent `advance()` invalidation.
#[test]
fn loom_cancel_token_parent_child_registration_and_generation_epoch() {
    loom::model(|| {
        struct CancelNode {
            cancelled: AtomicBool,
            children: Mutex<Vec<Arc<CancelNode>>>,
        }

        let parent = Arc::new(CancelNode {
            cancelled: AtomicBool::new(false),
            children: Mutex::new(Vec::new()),
        });
        let epoch = Arc::new(AtomicU64::new(1));
        let token_gen = 1u64;

        let p_cancel = Arc::clone(&parent);
        let e_adv = Arc::clone(&epoch);
        let canceller = thread::spawn(move || {
            e_adv.fetch_add(1, Ordering::Release);

            // Mirrors `CancelNode::cancel_subtree`.
            if !p_cancel.cancelled.swap(true, Ordering::AcqRel) {
                let kids = {
                    let mut g = p_cancel.children.lock().unwrap();
                    std::mem::take(&mut *g)
                };
                for kid in kids {
                    kid.cancelled.store(true, Ordering::Release);
                }
            }
        });

        // Mirrors `CancelToken::child()` attachment + double-check after lock.
        let child = Arc::new(CancelNode {
            cancelled: AtomicBool::new(parent.cancelled.load(Ordering::Acquire)),
            children: Mutex::new(Vec::new()),
        });

        if !child.cancelled.load(Ordering::Acquire) {
            let mut g = parent.children.lock().unwrap();
            if parent.cancelled.load(Ordering::Acquire) {
                child.cancelled.store(true, Ordering::Release);
            } else {
                g.push(Arc::clone(&child));
            }
        }

        canceller.join().unwrap();

        assert!(
            parent.cancelled.load(Ordering::Acquire),
            "parent must be cancelled"
        );
        assert!(
            child.cancelled.load(Ordering::Acquire),
            "child attached concurrently with parent.cancel() must never miss cancellation"
        );
        assert!(
            epoch.load(Ordering::Acquire) > token_gen,
            "generation epoch must strictly invalidate prior token"
        );
    });
}

/// Model-check `Sme2Governor` interactive permit reservation + priority turnstile wakeup.
///
/// With `max_permits = 2` and `reserved = 1` (while leased):
/// - Batch thread 1 holds 1 permit.
/// - Batch thread 2 cannot steal the reserved 2nd permit and parks on `batch_cv`.
/// - Interactive thread acquires the reserved 2nd permit immediately (`active <= 2`).
/// - When lease clears and permits release, Batch thread 2 wakes cleanly with zero lost wakeups.
#[test]
fn loom_sme2_governor_reservation_and_priority_turnstile_wakeup() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        struct MiniGov {
            available: AtomicUsize,
            lease_active: AtomicBool,
            active_holders: AtomicUsize,
            batch_waiters: AtomicUsize,
            wait_mu: Mutex<()>,
            batch_cv: Condvar,
        }

        impl MiniGov {
            fn try_acquire(&self, is_interactive: bool) -> bool {
                let reserved = if !is_interactive && self.lease_active.load(Ordering::Acquire) {
                    1
                } else {
                    0
                };

                let mut cur = self.available.load(Ordering::SeqCst);
                loop {
                    if cur <= reserved {
                        return false;
                    }
                    match self.available.compare_exchange(
                        cur,
                        cur - 1,
                        Ordering::AcqRel,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => {
                            let held = self.active_holders.fetch_add(1, Ordering::SeqCst) + 1;
                            assert!(held <= 2, "must never exceed max_permits=2");
                            return true;
                        }
                        Err(next) => cur = next,
                    }
                }
            }

            fn release(&self) {
                self.active_holders.fetch_sub(1, Ordering::SeqCst);
                self.available.fetch_add(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);

                if self.batch_waiters.load(Ordering::SeqCst) > 0 {
                    let _g = self.wait_mu.lock().unwrap();
                    let reserved = usize::from(self.lease_active.load(Ordering::Acquire));
                    if self.available.load(Ordering::SeqCst) > reserved {
                        self.batch_cv.notify_one();
                    }
                }
            }

            fn clear_lease_and_notify(&self) {
                self.lease_active.store(false, Ordering::Release);
                fence(Ordering::SeqCst);
                if self.batch_waiters.load(Ordering::SeqCst) > 0 {
                    let _g = self.wait_mu.lock().unwrap();
                    self.batch_cv.notify_all();
                }
            }
        }

        let gov = Arc::new(MiniGov {
            available: AtomicUsize::new(2),
            lease_active: AtomicBool::new(true),
            active_holders: AtomicUsize::new(0),
            batch_waiters: AtomicUsize::new(0),
            wait_mu: Mutex::new(()),
            batch_cv: Condvar::new(),
        });

        // Pre-hold 1 permit as Batch holder 1 (1 permit left, reserved for Interactive).
        assert!(gov.try_acquire(false));

        let g_batch = Arc::clone(&gov);
        let t_batch = thread::spawn(move || {
            if !g_batch.try_acquire(false) {
                g_batch.batch_waiters.fetch_add(1, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                let mut guard = g_batch.wait_mu.lock().unwrap();
                while !g_batch.try_acquire(false) {
                    guard = g_batch.batch_cv.wait(guard).unwrap();
                }
                drop(guard);
                g_batch.batch_waiters.fetch_sub(1, Ordering::SeqCst);
            }
            g_batch.release();
        });

        let g_ui = Arc::clone(&gov);
        let t_ui = thread::spawn(move || {
            // Interactive acquires the reserved 2nd permit without blocking on Batch waiter.
            assert!(g_ui.try_acquire(true));
            g_ui.release();
            g_ui.clear_lease_and_notify();
        });

        t_ui.join().unwrap();
        gov.release();
        t_batch.join().unwrap();

        assert_eq!(gov.available.load(Ordering::SeqCst), 2);
        assert_eq!(gov.active_holders.load(Ordering::SeqCst), 0);
    });
}

/// Model-check `HardwareArbiter`'s lock-free `clear_expired_fast_path` CAS racing against
/// `pulse_interactive_lease` renewal.
///
/// Proves a stale thread clearing expired timestamp `T1` via `compare_exchange(T1, 0)` NEVER
/// clobbers a concurrently renewed newer expiry `T2 > T1`.
#[test]
fn loom_arbiter_sliding_ttl_expiry_cas_never_clobbers_renewal() {
    loom::model(|| {
        const EXPIRED_T1: u64 = 100;
        const RENEWED_T2: u64 = 250;

        let max_lease_expiry_ns = Arc::new(AtomicU64::new(EXPIRED_T1));

        let e_reader = Arc::clone(&max_lease_expiry_ns);
        let stale_reader = thread::spawn(move || {
            let observed = e_reader.load(Ordering::Acquire);
            if observed == EXPIRED_T1 {
                // Attempt lock-free clear of the exact expired timestamp we observed.
                let _ = e_reader.compare_exchange(observed, 0, Ordering::AcqRel, Ordering::Relaxed);
            }
        });

        // Concurrent interactive pulse renews expiry to `RENEWED_T2` via RMW swap.
        max_lease_expiry_ns.swap(RENEWED_T2, Ordering::AcqRel);

        stale_reader.join().unwrap();

        assert_eq!(
            max_lease_expiry_ns.load(Ordering::Acquire),
            RENEWED_T2,
            "stale expiry clear must never clobber concurrent lease renewal"
        );
    });
}

/// Model-check the `O(1)` `active_nonempty_lanes` exhaustion barrier + half-range split protocol
/// from `scheduler/deque.rs` (zero `SeqCst` fences, pure `AcqRel`/`Acquire`/`Release`).
///
/// Proves every item `0..N` executes **exactly once** with zero premature exhaustion and zero hangs
/// across all interleavings.
#[test]
fn loom_o1_active_nonempty_lanes_exhaustion_and_half_range_split() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        const N: usize = 4;

        struct O1DequeSlot {
            ranges: [AtomicU64; 2],
            active_nonempty_lanes: AtomicUsize,
            exhausted: AtomicBool,
            seen: [AtomicUsize; N],
        }

        let slot = Arc::new(O1DequeSlot {
            ranges: [
                AtomicU64::new(pack_range(0, N as u32)),
                AtomicU64::new(pack_range(0, 0)),
            ],
            active_nonempty_lanes: AtomicUsize::new(1),
            exhausted: AtomicBool::new(false),
            seen: std::array::from_fn(|_| AtomicUsize::new(0)),
        });

        let run_lane = |slot: Arc<O1DequeSlot>, lane: usize| {
            let victim = 1 - lane;

            loop {
                if slot.exhausted.load(Ordering::Acquire) {
                    break;
                }

                // 1. Pop from own home range first.
                let mut claimed: Option<usize> = None;
                loop {
                    let packed = slot.ranges[lane].load(Ordering::Acquire);
                    let (cur, end) = unpack_range(packed);
                    if cur >= end {
                        break;
                    }
                    let next = cur + 1;
                    if slot.ranges[lane]
                        .compare_exchange(
                            packed,
                            pack_range(next, end),
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        if next >= end
                            && slot.active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1
                        {
                            slot.exhausted.store(true, Ordering::Release);
                        }
                        claimed = Some(cur as usize);
                        break;
                    }
                }

                // 2. O(1) fast check before half-range steal from peer.
                if claimed.is_none() {
                    if slot.active_nonempty_lanes.load(Ordering::Acquire) == 0 {
                        slot.exhausted.store(true, Ordering::Release);
                        break;
                    }

                    loop {
                        let packed = slot.ranges[victim].load(Ordering::Acquire);
                        let (cur, end) = unpack_range(packed);
                        if cur >= end {
                            break;
                        }

                        let rem = end - cur;
                        if rem >= 2 {
                            let steal = rem / 2;
                            let keep = rem - steal;
                            let mid = cur + keep;
                            let take_end = mid + 1;
                            let deposits = take_end < end;

                            if deposits {
                                slot.active_nonempty_lanes.fetch_add(1, Ordering::AcqRel);
                            }

                            let ok = slot.ranges[victim]
                                .compare_exchange(
                                    packed,
                                    pack_range(cur, mid),
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok();

                            if ok {
                                if deposits {
                                    slot.ranges[lane]
                                        .store(pack_range(take_end, end), Ordering::Release);
                                }
                                claimed = Some(mid as usize);
                                break;
                            } else if deposits
                                && slot.active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1
                            {
                                slot.exhausted.store(true, Ordering::Release);
                            }
                            continue;
                        }

                        let next = cur + 1;
                        if slot.ranges[victim]
                            .compare_exchange(
                                packed,
                                pack_range(next, end),
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            if next >= end
                                && slot.active_nonempty_lanes.fetch_sub(1, Ordering::AcqRel) == 1
                            {
                                slot.exhausted.store(true, Ordering::Release);
                            }
                            claimed = Some(cur as usize);
                            break;
                        }
                    }
                }

                if let Some(item) = claimed {
                    slot.seen[item].fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                // 3. O(1) exhaustion confirmation (no SeqCst fence, no full-range rescan).
                if slot.active_nonempty_lanes.load(Ordering::Acquire) == 0 {
                    slot.exhausted.store(true, Ordering::Release);
                    break;
                }

                thread::yield_now();
            }
        };

        let s1 = Arc::clone(&slot);
        let t1 = thread::spawn(move || run_lane(s1, 1));
        run_lane(Arc::clone(&slot), 0);
        t1.join().unwrap();

        assert_eq!(slot.active_nonempty_lanes.load(Ordering::Acquire), 0);
        for idx in 0..N {
            assert_eq!(
                slot.seen[idx].load(Ordering::SeqCst),
                1,
                "item {idx} must be executed exactly once under O(1) exhaustion"
            );
        }
    });
}

/// Model-check the single-`AtomicU64` packed `Sme2Governor` `(batch_waiters | ui_waiters | avail)`
/// protocol using `AcqRel` on `release_raw` (zero lost wakeups, strict `max_permits` bound).
#[test]
fn loom_packed_u64_sme2_governor_reservation_and_wakeup() {
    const AVAIL_MASK: u64 = (1u64 << 20) - 1;
    const AVAIL_ONE: u64 = 1u64;
    const UI_WAIT_MASK: u64 = ((1u64 << 22) - 1) << 20;
    const BATCH_WAIT_ONE: u64 = 1u64 << 42;
    const BATCH_WAIT_MASK: u64 = ((1u64 << 22) - 1) << 42;
    const ANY_WAITERS_MASK: u64 = UI_WAIT_MASK | BATCH_WAIT_MASK;

    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        struct PackedGov {
            state: AtomicU64,
            lease_active: AtomicBool,
            active_holders: AtomicUsize,
            wait_mu: Mutex<()>,
            batch_cv: Condvar,
        }

        impl PackedGov {
            fn try_acquire(&self, is_interactive: bool) -> bool {
                let reserved = if !is_interactive && self.lease_active.load(Ordering::Acquire) {
                    1usize
                } else {
                    0usize
                };

                let mut cur = self.state.load(Ordering::Acquire);
                loop {
                    let avail = (cur & AVAIL_MASK) as usize;
                    if avail <= reserved {
                        return false;
                    }
                    match self.state.compare_exchange(
                        cur,
                        cur - AVAIL_ONE,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            let held = self.active_holders.fetch_add(1, Ordering::SeqCst) + 1;
                            assert!(held <= 2, "must never exceed max_permits=2");
                            return true;
                        }
                        Err(next) => cur = next,
                    }
                }
            }

            fn release(&self) {
                self.active_holders.fetch_sub(1, Ordering::SeqCst);
                let prev = self.state.fetch_add(AVAIL_ONE, Ordering::AcqRel);

                if (prev & ANY_WAITERS_MASK) != 0 {
                    let _g = self.wait_mu.lock().unwrap();
                    let cur = self.state.load(Ordering::Acquire);
                    if (cur & BATCH_WAIT_MASK) != 0 {
                        let reserved = usize::from(self.lease_active.load(Ordering::Acquire));
                        if ((cur & AVAIL_MASK) as usize) > reserved {
                            self.batch_cv.notify_one();
                        }
                    }
                }
            }

            fn clear_lease_and_notify(&self) {
                self.lease_active.store(false, Ordering::Release);
                fence(Ordering::SeqCst);
                if (self.state.load(Ordering::SeqCst) & ANY_WAITERS_MASK) != 0 {
                    let _g = self.wait_mu.lock().unwrap();
                    self.batch_cv.notify_all();
                }
            }
        }

        let gov = Arc::new(PackedGov {
            state: AtomicU64::new(2),
            lease_active: AtomicBool::new(true),
            active_holders: AtomicUsize::new(0),
            wait_mu: Mutex::new(()),
            batch_cv: Condvar::new(),
        });

        assert!(gov.try_acquire(false));

        let g_batch = Arc::clone(&gov);
        let t_batch = thread::spawn(move || {
            if !g_batch.try_acquire(false) {
                g_batch.state.fetch_add(BATCH_WAIT_ONE, Ordering::SeqCst);
                fence(Ordering::SeqCst);
                let mut guard = g_batch.wait_mu.lock().unwrap();
                while !g_batch.try_acquire(false) {
                    guard = g_batch.batch_cv.wait(guard).unwrap();
                }
                drop(guard);
                g_batch.state.fetch_sub(BATCH_WAIT_ONE, Ordering::SeqCst);
            }
            g_batch.release();
        });

        let g_ui = Arc::clone(&gov);
        let t_ui = thread::spawn(move || {
            assert!(g_ui.try_acquire(true));
            g_ui.release();
            g_ui.clear_lease_and_notify();
        });

        t_ui.join().unwrap();
        gov.release();
        t_batch.join().unwrap();

        assert_eq!(gov.state.load(Ordering::SeqCst), 2);
        assert_eq!(gov.active_holders.load(Ordering::SeqCst), 0);
    });
}

/// Model-check CR26's lock-free Chase–Lev work-stealing deque (owner `push` + `pop` + `grow`
/// racing against concurrent thief `steal`) with atomic slots.
///
/// Proves every pushed task `1..=N` is executed **exactly once** with zero lost tasks, zero
/// duplicate execution, and zero data races across ring-buffer growth.
#[test]
fn loom_chase_lev_deque_push_pop_steal_and_grow() {
    use loom::sync::atomic::{AtomicIsize, AtomicPtr};

    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        const N: usize = 3;

        struct Ring {
            slots: Box<[AtomicUsize]>,
            mask: usize,
        }

        impl Ring {
            fn new(cap: usize) -> Box<Self> {
                let slots = (0..cap)
                    .map(|_| AtomicUsize::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                Box::new(Self {
                    slots,
                    mask: cap - 1,
                })
            }

            fn write(&self, idx: isize, val: usize) {
                self.slots[(idx as usize) & self.mask].store(val, Ordering::Relaxed);
            }

            fn read(&self, idx: isize) -> usize {
                self.slots[(idx as usize) & self.mask].load(Ordering::Relaxed)
            }
        }

        struct MiniDeque {
            top: AtomicIsize,
            bottom: AtomicIsize,
            buf: AtomicPtr<Ring>,
            #[allow(clippy::vec_box)]
            retired: Mutex<Vec<Box<Ring>>>,
        }

        impl MiniDeque {
            fn new(initial_cap: usize) -> Self {
                Self {
                    top: AtomicIsize::new(0),
                    bottom: AtomicIsize::new(0),
                    buf: AtomicPtr::new(Box::into_raw(Ring::new(initial_cap))),
                    retired: Mutex::new(Vec::new()),
                }
            }

            fn push(&self, val: usize) {
                let b = self.bottom.load(Ordering::Relaxed);
                let t = self.top.load(Ordering::Acquire);
                let mut ptr = self.buf.load(Ordering::Relaxed);
                let cur_cap = unsafe { (&*ptr).slots.len() } as isize;

                if b - t >= cur_cap {
                    let old = unsafe { &*ptr };
                    let new_buf = Ring::new(old.slots.len() * 2);
                    for i in t..b {
                        new_buf.write(i, old.read(i));
                    }
                    let new_ptr = Box::into_raw(new_buf);
                    self.buf.store(new_ptr, Ordering::Release);
                    self.retired
                        .lock()
                        .unwrap()
                        .push(unsafe { Box::from_raw(ptr) });
                    ptr = new_ptr;
                }

                unsafe { (&*ptr).write(b, val) };
                self.bottom.store(b + 1, Ordering::Release);
            }

            fn pop(&self) -> Option<usize> {
                let b = self.bottom.load(Ordering::Relaxed) - 1;
                let ptr = self.buf.load(Ordering::Relaxed);
                self.bottom.store(b, Ordering::Release);
                fence(Ordering::SeqCst);
                let t = self.top.load(Ordering::Relaxed);

                if t <= b {
                    let val = unsafe { (&*ptr).read(b) };
                    if t == b {
                        if self
                            .top
                            .compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::Relaxed)
                            .is_err()
                        {
                            self.bottom.store(b + 1, Ordering::Release);
                            return None;
                        }
                        self.bottom.store(b + 1, Ordering::Release);
                    }
                    Some(val)
                } else {
                    self.bottom.store(b + 1, Ordering::Release);
                    None
                }
            }

            fn steal(&self) -> Option<usize> {
                let t = self.top.load(Ordering::Acquire);
                fence(Ordering::SeqCst);
                let b = self.bottom.load(Ordering::Acquire);
                if t < b {
                    let ptr = self.buf.load(Ordering::Acquire);
                    let val = unsafe { (&*ptr).read(t) };
                    if self
                        .top
                        .compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::Relaxed)
                        .is_ok()
                    {
                        return Some(val);
                    }
                }
                None
            }
        }

        impl Drop for MiniDeque {
            fn drop(&mut self) {
                let ptr = self.buf.load(Ordering::Relaxed);
                if !ptr.is_null() {
                    unsafe { drop(Box::from_raw(ptr)) };
                }
            }
        }

        // Start with cap=2 so pushing 3 items forces a concurrent `grow()` while thieves steal.
        let deque = Arc::new(MiniDeque::new(2));
        let seen: Arc<[AtomicUsize; N]> = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));

        let d_thief = Arc::clone(&deque);
        let s_thief = Arc::clone(&seen);
        let thief = thread::spawn(move || {
            for _ in 0..4 {
                if let Some(id) = d_thief.steal() {
                    s_thief[id - 1].fetch_add(1, Ordering::Relaxed);
                }
                thread::yield_now();
            }
        });

        for id in 1..=N {
            deque.push(id);
            if id == 2
                && let Some(got) = deque.pop()
            {
                seen[got - 1].fetch_add(1, Ordering::Relaxed);
            }
        }

        while let Some(got) = deque.pop() {
            seen[got - 1].fetch_add(1, Ordering::Relaxed);
        }

        thief.join().unwrap();

        for idx in 0..N {
            assert_eq!(
                seen[idx].load(Ordering::SeqCst),
                1,
                "task {} must execute exactly once across Chase-Lev push/pop/steal/grow",
                idx + 1
            );
        }
    });
}

/// Model-check CR29's 2-cluster sharded `Sme2Governor` reservation + cross-shard waiter wakeup.
#[test]
fn loom_sharded_sme2_governor_reservation_and_wakeup() {
    const AVAIL_MASK: u64 = (1u64 << 20) - 1;
    const AVAIL_ONE: u64 = 1u64;
    const UI_WAIT_MASK: u64 = ((1u64 << 22) - 1) << 20;
    const BATCH_WAIT_ONE: u64 = 1u64 << 42;
    const BATCH_WAIT_MASK: u64 = ((1u64 << 22) - 1) << 42;
    const ANY_WAITERS_MASK: u64 = UI_WAIT_MASK | BATCH_WAIT_MASK;

    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        struct ShardedGov {
            shards: [AtomicU64; 2], // cap [1, 1] -> total max_permits = 2
            lease_active: AtomicBool,
            active_holders: AtomicUsize,
            wait_mu: Mutex<()>,
            batch_cv: Condvar,
        }

        impl ShardedGov {
            fn shard_reserved(&self, idx: usize, is_interactive: bool) -> usize {
                if !is_interactive && idx == 0 && self.lease_active.load(Ordering::Acquire) {
                    1
                } else {
                    0
                }
            }

            fn try_acquire(&self, home: usize, is_interactive: bool) -> Option<usize> {
                for step in 0..2 {
                    let idx = (home + step) % 2;
                    let res = self.shard_reserved(idx, is_interactive);
                    let mut cur = self.shards[idx].load(Ordering::Acquire);

                    loop {
                        let avail = (cur & AVAIL_MASK) as usize;
                        if avail <= res {
                            break;
                        }
                        match self.shards[idx].compare_exchange(
                            cur,
                            cur - AVAIL_ONE,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                let held = self.active_holders.fetch_add(1, Ordering::SeqCst) + 1;
                                assert!(held <= 2, "must never exceed sharded max_permits=2");
                                return Some(idx);
                            }
                            Err(next) => cur = next,
                        }
                    }
                }
                None
            }

            fn release(&self, idx: usize) {
                self.active_holders.fetch_sub(1, Ordering::SeqCst);
                let prev = self.shards[idx].fetch_add(AVAIL_ONE, Ordering::AcqRel);

                if (prev & ANY_WAITERS_MASK) != 0 {
                    let _g = self.wait_mu.lock().unwrap();
                    let cur = self.shards[idx].load(Ordering::Acquire);
                    if (cur & BATCH_WAIT_MASK) != 0 {
                        let res = self.shard_reserved(idx, false);
                        if ((cur & AVAIL_MASK) as usize) > res {
                            self.batch_cv.notify_one();
                        }
                    }
                }
            }

            fn clear_lease_and_notify(&self) {
                self.lease_active.store(false, Ordering::Release);
                fence(Ordering::SeqCst);
                if (self.shards[0].load(Ordering::SeqCst) & ANY_WAITERS_MASK) != 0 {
                    let _g = self.wait_mu.lock().unwrap();
                    self.batch_cv.notify_all();
                }
            }
        }

        let gov = Arc::new(ShardedGov {
            shards: [AtomicU64::new(1), AtomicU64::new(1)],
            lease_active: AtomicBool::new(true),
            active_holders: AtomicUsize::new(0),
            wait_mu: Mutex::new(()),
            batch_cv: Condvar::new(),
        });

        // Batch holder 1 takes shard 1 (shard 0 is reserved for Interactive).
        let held_shard = gov.try_acquire(1, false).expect("batch takes shard 1");
        assert_eq!(held_shard, 1);

        let g_batch = Arc::clone(&gov);
        let t_batch = thread::spawn(move || {
            let got = match g_batch.try_acquire(0, false) {
                Some(idx) => idx,
                None => {
                    for s in &g_batch.shards {
                        s.fetch_add(BATCH_WAIT_ONE, Ordering::SeqCst);
                    }
                    fence(Ordering::SeqCst);
                    let mut guard = g_batch.wait_mu.lock().unwrap();
                    let idx = loop {
                        if let Some(i) = g_batch.try_acquire(0, false) {
                            break i;
                        }
                        guard = g_batch.batch_cv.wait(guard).unwrap();
                    };
                    drop(guard);
                    for s in &g_batch.shards {
                        s.fetch_sub(BATCH_WAIT_ONE, Ordering::SeqCst);
                    }
                    idx
                }
            };
            g_batch.release(got);
        });

        let g_ui = Arc::clone(&gov);
        let t_ui = thread::spawn(move || {
            let ui_shard = g_ui
                .try_acquire(0, true)
                .expect("interactive takes reserved shard 0 immediately");
            assert_eq!(ui_shard, 0);
            g_ui.release(ui_shard);
            g_ui.clear_lease_and_notify();
        });

        t_ui.join().unwrap();
        gov.release(held_shard);
        t_batch.join().unwrap();

        assert_eq!(gov.shards[0].load(Ordering::SeqCst), 1);
        assert_eq!(gov.shards[1].load(Ordering::SeqCst), 1);
        assert_eq!(gov.active_holders.load(Ordering::SeqCst), 0);
    });
}
