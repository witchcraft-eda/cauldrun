//! Zero-allocation lock-free per-call-site EWMA cost tracker for adaptive [`super::Dispatch`]
//! serial cutoffs, domain locality scoping, E-core cost estimation, and chunk grain selection.
#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::Cell;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const AUTO_TUNE_SLOTS: usize = 256;
const AUTO_TUNE_MASK: usize = AUTO_TUNE_SLOTS - 1;
const NS_MASK: u64 = (1u64 << 48) - 1;
const MAX_STORED_NS: u64 = (1u64 << 47) - 1;

/// Cache/NUMA locality placement policy for a [`super::Dispatch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LocalityPolicy {
    /// Let the scheduler choose local-domain, local-NUMA, or all-domain fan-out based on
    /// workload size and observed call-site cost (default).
    #[default]
    Auto,
    /// Restrict execution to the calling thread's local cache/LLC domain (single CCD / L2 cluster).
    LocalDomain,
    /// Restrict execution to the calling thread's local NUMA node.
    LocalNuma,
    /// Fan out across all eligible domains and NUMA nodes.
    AllDomains,
}

#[repr(align(128))]
struct AutoTuneSlot {
    /// Static pointer address of `&'static Location<'static>` (`0` = empty).
    site_key: AtomicUsize,
    /// Packed `(samples: u16 << 48) | (ewma_ns_per_item: u48)`.
    packed: AtomicU64,
}

impl AutoTuneSlot {
    fn new() -> Self {
        Self {
            site_key: AtomicUsize::new(0),
            packed: AtomicU64::new(0),
        }
    }
}

/// Fixed-capacity lock-free EWMA table owned by [`super::worker::SchedulerCore`].
///
/// Keyed by static `#[track_caller]` [`Location`] pointer addresses so steady-state lookups
/// and updates require zero heap allocations and zero locks.
pub(super) struct AutoTuneTable {
    slots: Box<[AutoTuneSlot]>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct ActiveAutoTuneSlot {
    pub(super) active: bool,
    pub(super) handled_by_core: bool,
    pub(super) work_ns: u64,
    pub(super) work_items: u64,
}

thread_local! {
    static ACTIVE_AUTOTUNE: Cell<ActiveAutoTuneSlot> = const {
        Cell::new(ActiveAutoTuneSlot {
            active: false,
            handled_by_core: false,
            work_ns: 0,
            work_items: 0,
        })
    };
}

#[inline]
pub(super) fn push_autotune_scope() -> ActiveAutoTuneSlot {
    ACTIVE_AUTOTUNE.with(|cell| {
        let prev = cell.get();
        cell.set(ActiveAutoTuneSlot {
            active: true,
            handled_by_core: false,
            work_ns: 0,
            work_items: 0,
        });
        prev
    })
}

#[inline]
pub(super) fn pop_autotune_scope(prev: ActiveAutoTuneSlot) -> ActiveAutoTuneSlot {
    ACTIVE_AUTOTUNE.with(|cell| {
        let cur = cell.get();
        cell.set(prev);
        cur
    })
}

/// Atomically claim the active auto-tune scope for the immediate `par_for_each_core` call so
/// nested parallel dispatches inside the user closure never overwrite this call's sample.
#[inline]
pub(super) fn take_active_autotune_flag() -> bool {
    ACTIVE_AUTOTUNE.with(|cell| {
        let mut cur = cell.get();
        if !cur.active {
            return false;
        }
        cur.active = false;
        cell.set(cur);
        true
    })
}

#[inline]
pub(super) fn report_autotune_sample(work_ns: u64, work_items: u64) {
    ACTIVE_AUTOTUNE.with(|cell| {
        cell.set(ActiveAutoTuneSlot {
            active: false,
            handled_by_core: true,
            work_ns,
            work_items,
        });
    });
}

/// Tuning decision derived from a call site's observed EWMA `ns/item` and host topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AutoTuneDecision {
    pub(super) force_serial: bool,
    pub(super) grain: Option<usize>,
    pub(super) max_lanes: Option<usize>,
    pub(super) locality_override: Option<LocalityPolicy>,
    pub(super) est_task_us: Option<u64>,
}

#[inline]
pub(super) fn location_key(loc: &'static Location<'static>) -> usize {
    (loc as *const Location<'static>) as usize
}

#[inline]
fn slot_index(site_key: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    {
        (site_key.wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> 56) & AUTO_TUNE_MASK
    }

    #[cfg(not(target_pointer_width = "64"))]
    {
        (site_key.wrapping_mul(0x9E37_79B9usize) >> 24) & AUTO_TUNE_MASK
    }
}

impl AutoTuneTable {
    pub(super) fn new() -> Self {
        Self {
            slots: (0..AUTO_TUNE_SLOTS)
                .map(|_| AutoTuneSlot::new())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    /// Look up `(sample_count, ewma_ns_per_item)` for `site_key`.
    #[inline]
    pub(super) fn lookup(&self, site_key: usize) -> Option<(u16, u64)> {
        if site_key == 0 {
            return None;
        }

        let base = slot_index(site_key);
        for probe in 0..2 {
            let slot = &self.slots[(base + probe) & AUTO_TUNE_MASK];
            if slot.site_key.load(Ordering::Acquire) == site_key {
                let packed = slot.packed.load(Ordering::Relaxed);
                let samples = (packed >> 48) as u16;
                let ewma_ns = packed & NS_MASK;
                if samples > 0 {
                    return Some((samples, ewma_ns));
                }
            }
        }

        None
    }

    /// Record an observed `ns_per_item` sample for `site_key` using a 25% EWMA smoothing factor.
    #[inline]
    pub(super) fn record(&self, site_key: usize, observed_ns_per_item: u64) {
        if site_key == 0 {
            return;
        }

        let obs = observed_ns_per_item.clamp(1, MAX_STORED_NS);
        let base = slot_index(site_key);

        let mut target_idx = base;
        for probe in 0..2 {
            let idx = (base + probe) & AUTO_TUNE_MASK;
            let cur_key = self.slots[idx].site_key.load(Ordering::Acquire);
            if cur_key == site_key {
                target_idx = idx;
                break;
            }
            if cur_key == 0 {
                let _ = self.slots[idx].site_key.compare_exchange(
                    0,
                    site_key,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                target_idx = idx;
                break;
            }
        }

        let slot = &self.slots[target_idx];
        let prev_key = slot.site_key.load(Ordering::Acquire);
        if prev_key != site_key {
            // Direct-mapped eviction on 2-way collision: reset EWMA for the new site.
            slot.site_key.store(site_key, Ordering::Release);
            slot.packed.store((1u64 << 48) | obs, Ordering::Relaxed);
            return;
        }

        let packed = slot.packed.load(Ordering::Relaxed);
        let samples = (packed >> 48) as u16;
        let prev_ns = packed & NS_MASK;

        let next_ns = if samples == 0 {
            obs
        } else if samples == 1 && obs.saturating_mul(4) < prev_ns {
            // Reject an isolated cold-start OS preemption or page-fault spike on sample 0.
            obs
        } else if obs.saturating_mul(4) < prev_ns {
            // Recover quickly when a call site drops from heavy to light work.
            prev_ns.saturating_add(obs) / 2
        } else {
            // Clamp single-sample upward outliers (>8x) so an isolated OS preemption cannot
            // poison a calibrated hot loop, while true workload shifts still ramp smoothly.
            let clamped = obs.min(prev_ns.saturating_mul(8));
            prev_ns.saturating_mul(3).saturating_add(clamped) / 4
        };
        let next_samples = samples.saturating_add(1);
        slot.packed.store(
            ((next_samples as u64) << 48) | next_ns.clamp(1, MAX_STORED_NS),
            Ordering::Relaxed,
        );
    }
    #[cfg(test)]
    pub(super) fn debug_entries(&self) -> Vec<(usize, u16, u64)> {
        self.slots
            .iter()
            .filter_map(|slot| {
                let key = slot.site_key.load(Ordering::Acquire);
                if key == 0 {
                    None
                } else {
                    let packed = slot.packed.load(Ordering::Relaxed);
                    Some((key, (packed >> 48) as u16, packed & NS_MASK))
                }
            })
            .collect()
    }
}

/// Inputs used by [`decide_autotune`] to choose serial cutoff, grain, and locality scope.
#[derive(Clone, Copy, Debug)]
pub(super) struct AutoTuneInput {
    pub(super) ewma_ns: u64,
    pub(super) n: usize,
    pub(super) num_domains: usize,
    pub(super) local_domain_lanes: usize,
    pub(super) local_numa_lanes: usize,
    pub(super) total_eligible_lanes: usize,
    pub(super) explicit_grain: bool,
    pub(super) explicit_max_lanes: bool,
    pub(super) locality: LocalityPolicy,
}

/// Derive serial cutoff, adaptive grain, E-core cost hint, and locality lane cap from an
/// observed call-site EWMA (`ns/item`) and the host's domain layout.
pub(super) fn decide_autotune(input: AutoTuneInput) -> AutoTuneDecision {
    let AutoTuneInput {
        ewma_ns,
        n,
        num_domains,
        local_domain_lanes,
        local_numa_lanes,
        total_eligible_lanes,
        explicit_grain,
        explicit_max_lanes,
        locality,
    } = input;
    let total_work_ns = (n as u64).saturating_mul(ewma_ns);

    // Barrier + wakeup amortization cutoff (~20 us single-domain, ~40 us multi-domain).
    let serial_cutoff_ns = if num_domains > 1 { 40_000 } else { 20_000 };
    if total_work_ns < serial_cutoff_ns {
        return AutoTuneDecision {
            force_serial: true,
            grain: None,
            max_lanes: Some(1),
            locality_override: None,
            est_task_us: Some(ewma_ns / 1_000),
        };
    }

    let mut max_lanes = None;
    let mut locality_override = None;
    if !explicit_max_lanes && locality == LocalityPolicy::Auto && num_domains > 1 {
        if total_work_ns < 150_000 && local_domain_lanes >= 2 {
            // Keep medium jobs strictly inside the caller's LLC/CCD domain.
            max_lanes = Some(local_domain_lanes);
            locality_override = Some(LocalityPolicy::LocalDomain);
        } else if total_work_ns < 500_000
            && local_numa_lanes >= 2
            && local_numa_lanes < total_eligible_lanes
        {
            // Keep sub-half-millisecond jobs inside the caller's NUMA node.
            max_lanes = Some(local_numa_lanes);
            locality_override = Some(LocalityPolicy::LocalNuma);
        }
    }

    let active_lanes = max_lanes
        .unwrap_or(total_eligible_lanes)
        .min(total_eligible_lanes)
        .max(1);

    let grain = if explicit_grain {
        None
    } else if ewma_ns >= 16_000 {
        Some(1)
    } else {
        // Target ~16 us per chunk while leaving at least `4 * active_lanes` chunks for balance.
        let target_items = (16_000 / ewma_ns.max(1)) as usize;
        let max_balanced = (n / active_lanes.saturating_mul(4).max(1)).max(1);
        Some(target_items.min(max_balanced).max(1))
    };

    AutoTuneDecision {
        force_serial: false,
        grain,
        max_lanes,
        locality_override,
        est_task_us: Some(ewma_ns / 1_000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_table_smooths_ewma_and_decides_serial_local_and_all_domains() {
        let table = AutoTuneTable::new();
        let site = 0x1000_usize;

        assert_eq!(table.lookup(site), None);

        table.record(site, 100);
        assert_eq!(table.lookup(site), Some((1, 100)));

        table.record(site, 500);
        // (100 * 3 + 500) / 4 == 200
        assert_eq!(table.lookup(site), Some((2, 200)));

        // Isolated OS preemption spike (10 ms) is clamped to 8x (`1600`) -> `(200*3 + 1600)/4 = 550`.
        table.record(site, 10_000_000);
        assert_eq!(table.lookup(site), Some((3, 550)));

        // Cold-start spike on sample 0 recovers immediately on clean sample 1.
        let cold_site = 0x2000_usize;
        table.record(cold_site, 500_000);
        table.record(cold_site, 150);
        assert_eq!(table.lookup(cold_site), Some((2, 150)));

        // Tiny work (`32 * 100 ns = 3.2 us < 20 us`) -> force serial.
        let tiny = decide_autotune(AutoTuneInput {
            ewma_ns: 100,
            n: 32,
            num_domains: 1,
            local_domain_lanes: 8,
            local_numa_lanes: 8,
            total_eligible_lanes: 8,
            explicit_grain: false,
            explicit_max_lanes: false,
            locality: LocalityPolicy::Auto,
        });
        assert!(tiny.force_serial);
        assert_eq!(tiny.max_lanes, Some(1));

        // Medium work on 2-NUMA / 4-CCD server (`64 * 1_500 ns = 96 us < 150 us`) -> local CCD.
        let med = decide_autotune(AutoTuneInput {
            ewma_ns: 1_500,
            n: 64,
            num_domains: 4,
            local_domain_lanes: 8,
            local_numa_lanes: 16,
            total_eligible_lanes: 32,
            explicit_grain: false,
            explicit_max_lanes: false,
            locality: LocalityPolicy::Auto,
        });
        assert!(!med.force_serial);
        assert_eq!(med.max_lanes, Some(8));
        assert_eq!(med.locality_override, Some(LocalityPolicy::LocalDomain));

        // Larger work (`200 * 1_500 ns = 300 us < 500 us`) -> local NUMA node.
        let numa = decide_autotune(AutoTuneInput {
            ewma_ns: 1_500,
            n: 200,
            num_domains: 4,
            local_domain_lanes: 8,
            local_numa_lanes: 16,
            total_eligible_lanes: 32,
            explicit_grain: false,
            explicit_max_lanes: false,
            locality: LocalityPolicy::Auto,
        });
        assert!(!numa.force_serial);
        assert_eq!(numa.max_lanes, Some(16));
        assert_eq!(numa.locality_override, Some(LocalityPolicy::LocalNuma));

        // Heavy work (`100 * 100_000 ns = 10 ms`) -> all domains, grain = 1, est_task_us = 100.
        let heavy = decide_autotune(AutoTuneInput {
            ewma_ns: 100_000,
            n: 100,
            num_domains: 4,
            local_domain_lanes: 8,
            local_numa_lanes: 16,
            total_eligible_lanes: 32,
            explicit_grain: false,
            explicit_max_lanes: false,
            locality: LocalityPolicy::Auto,
        });
        assert!(!heavy.force_serial);
        assert_eq!(heavy.max_lanes, None);
        assert_eq!(heavy.locality_override, None);
        assert_eq!(heavy.grain, Some(1));
        assert_eq!(heavy.est_task_us, Some(100));
    }
}
