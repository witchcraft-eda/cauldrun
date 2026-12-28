//! L1-local home-range pops, hierarchical NUMA/cache-domain work-stealing, and fallback chunking.
#![deny(unsafe_op_in_unsafe_fn)]

use super::slot::{DrainMode, JobSlot, RangeShape, pack_range, unpack_range};
use crate::scheduler::worker::SchedulerCore;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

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

impl JobSlot {
    /// Fast-path L1-local pop from this lane's private `lane_ranges[lane_id]` without touching
    /// any peer cache line or entering the cold work-stealing loop.
    #[inline(always)]
    pub(super) fn try_pop_home_range(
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
    pub(super) fn claim_range_chunk(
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
    pub(super) fn claim_range_steal(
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

    pub(super) fn claim_dynamic_chunk(&self) -> Option<(usize, usize)> {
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

    pub(super) fn claim_fallback_chunk(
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
}
