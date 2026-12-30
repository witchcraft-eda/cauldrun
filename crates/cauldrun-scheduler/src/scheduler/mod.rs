//! Persistent QoS-tiered work-stealing [`WorkScheduler`] with two priority lanes
//! (`Interactive` > `Batch`), cooperative epoch cancellation ([`CancelToken`] / [`GenerationEpoch`]),
//! lazy `ThroughputPool` E-core spawning, [`ParallelBackend`] integration, and reusable
//! 128-byte-aligned per-worker `MemBuffer` arenas.
//!
//! Zero external concurrency crates are used; all synchronization relies on `std::sync::atomic`
//! and per-worker `thread::park`/`unpark` (avoiding global `Mutex`/`Condvar` wake storms).
#![deny(unsafe_op_in_unsafe_fn)]

mod autotune;
mod context;
mod deque;
mod dispatch;
mod exec_ctx;
mod scope;
mod worker;

pub use autotune::LocalityPolicy;
pub use context::{
    CachePadded, CancelScope, CancelToken, Cancelled, DispatchOptions, GenerationEpoch,
    JobPriority, SchedulerStatsSnapshot, TaskContext, current_ambient_cancel,
    current_ambient_priority, current_lane_cap, current_nested_lane_budget, global_lane_cap,
    is_ambient_cancelled, is_in_parallel_scope, set_global_lane_cap, with_ambient_context,
    with_lane_cap, with_serial_scope,
};
pub use deque::SchedulerPartition;
pub use dispatch::{CancelPolicy, Dispatch, LaneDispatch, MapCancel, NoCancel};
pub use exec_ctx::{
    ExecutionContext, current_execution_context, try_with_current_execution_context,
    with_execution_context,
};
pub use scope::Scope;
pub(crate) use worker::current_thread_cluster_id;
pub use worker::try_yield_one_pending_task;

use crate::arbiter::HardwareArbiter;
use crate::policy::SchedulerPolicy;
use crate::sme2::Sme2Governor;
use cauldrun_core::{Executor, LANE_ALIGN, MemStack, ParallelBackend, StackReq};
use context::{SchedulerStats, prewarm_driver_arena_tls, touch_ambient_tls};
use deque::{
    JobSlot, SLOTS_PER_LANE, SchedulerPartitionTable, par_for_each_core, par_for_each_range_core,
};
use std::cell::UnsafeCell;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use worker::{
    ArbiterRef, FastDomainMeta, GovernorRef, SchedulerCore, WorkerWakeSlot, format_info_human,
    format_info_json, touch_scheduler_tls, worker_loop,
};

/// Provenance-preserving `Send + Sync` mutable raw pointer wrapper for disjoint parallel writes.
pub(super) struct SyncMutPtr<T>(*mut T);

impl<T> Copy for SyncMutPtr<T> {}

impl<T> Clone for SyncMutPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> SyncMutPtr<T> {
    #[inline]
    pub(super) const fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(super) const fn as_ptr(self) -> *mut T {
        self.0
    }
}

// SAFETY: Callers uphold disjoint per-index access and join all worker threads before the
// underlying buffer is dropped or reborrowed.
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

/// Persistent two-tier QoS work-stealing scheduler (`FastPool` + lazily spawned `ThroughputPool`).
pub struct WorkScheduler {
    // Declared before `core` so partition views drop before worker shutdown completes.
    fast_partitions: SchedulerPartitionTable,
    throughput_partitions: SchedulerPartitionTable,
    core: Arc<SchedulerCore>,
    fast_handles: Vec<JoinHandle<()>>,
    ecore_handles: Mutex<Vec<JoinHandle<()>>>,
    ecores_started: AtomicBool,
    eff_bg: usize,
    arena_bytes: usize,
}

impl std::fmt::Debug for WorkScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkScheduler")
            .field("policy", &self.core.policy)
            .field("fast_workers", &self.fast_handles.len())
            .field("ecore_workers_configured", &self.eff_bg)
            .field(
                "ecore_workers_started",
                &self.ecores_started.load(Ordering::Acquire),
            )
            .finish()
    }
}

static GLOBAL_SCHEDULER: OnceLock<WorkScheduler> = OnceLock::new();

type FastDomainLayout = (Box<[FastDomainMeta]>, Box<[usize]>, Vec<Vec<usize>>);

fn build_fast_domain_layout(
    policy: &SchedulerPolicy,
    fast_lanes: usize,
    eff_bg: usize,
) -> FastDomainLayout {
    let policy_sum: usize = policy.fast_domain_lanes.iter().copied().sum();
    let use_policy_domains = !policy.fast_domain_lanes.is_empty()
        && policy_sum == fast_lanes
        && policy.fast_domain_lanes.iter().all(|&c| c > 0);

    let domain_counts: Vec<usize> = if use_policy_domains {
        policy.fast_domain_lanes.clone()
    } else {
        vec![fast_lanes]
    };

    let num_domains = domain_counts.len();
    let domain_numas: Vec<usize> =
        if use_policy_domains && policy.fast_domain_numa_nodes.len() == num_domains {
            policy.fast_domain_numa_nodes.clone()
        } else {
            vec![0; num_domains]
        };

    let mut lane_domain = vec![0usize; fast_lanes + eff_bg];
    let mut worker_os_cpus = Vec::with_capacity(fast_lanes.saturating_sub(1));
    let mut meta = Vec::with_capacity(num_domains);
    let mut cursor = 0usize;

    for (d_idx, &count) in domain_counts.iter().enumerate() {
        let lane_start = cursor;
        let lane_end = cursor + count;
        cursor = lane_end;

        lane_domain[lane_start..lane_end].fill(d_idx);

        let waker_start = lane_start.saturating_sub(1);
        let waker_end = lane_end.saturating_sub(1);
        let my_numa = domain_numas[d_idx];

        let mut victim_domains = Vec::with_capacity(num_domains);
        victim_domains.push(d_idx);

        // Same-NUMA sibling cache domains first.
        for offset in 1..num_domains {
            let cand = (d_idx + offset) % num_domains;
            if domain_numas[cand] == my_numa {
                victim_domains.push(cand);
            }
        }

        // Remote-NUMA domains last.
        for offset in 1..num_domains {
            let cand = (d_idx + offset) % num_domains;
            if domain_numas[cand] != my_numa {
                victim_domains.push(cand);
            }
        }

        let os_cpus = if use_policy_domains {
            policy
                .fast_domain_os_cpus
                .get(d_idx)
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        for _ in waker_start..waker_end {
            worker_os_cpus.push(os_cpus.clone());
        }

        meta.push(FastDomainMeta {
            lane_start,
            lane_end,
            waker_start,
            waker_end,
            numa_node: my_numa,
            victim_domains: victim_domains.into_boxed_slice(),
            pending_tree_wake: CachePadded::new(AtomicUsize::new(0)),
        });
    }

    (
        meta.into_boxed_slice(),
        lane_domain.into_boxed_slice(),
        worker_os_cpus,
    )
}

impl WorkScheduler {
    /// Return the process-wide persistent [`WorkScheduler`] configured from
    /// [`SchedulerPolicy::default_for_host`].
    pub fn global() -> &'static Self {
        GLOBAL_SCHEDULER.get_or_init(|| {
            Self::with_policy_inner(SchedulerPolicy::default_for_host().clone(), true)
        })
    }

    /// Construct an isolated [`WorkScheduler`] with a custom [`SchedulerPolicy`] and its own
    /// private [`HardwareArbiter`] and [`Sme2Governor`] (ideal for tests and isolated pools).
    pub fn with_policy(policy: SchedulerPolicy) -> Self {
        Self::with_policy_inner(policy, false)
    }

    /// Construct an isolated fast-tier [`WorkScheduler`] with `lanes` (`>= 1`) total lanes
    /// (the calling thread plus `lanes - 1` persistent background workers), zero E-core workers,
    /// and minimal per-worker scratch arena overhead.
    pub fn isolated(lanes: usize) -> Self {
        let lanes = lanes.max(1);
        let mut policy = SchedulerPolicy::default_for_host().clone();
        policy.fast_lanes = lanes;
        policy.super_lanes = lanes;
        policy.efficiency_lanes = 0;
        policy.use_ecores_for_coarse_batch = false;
        policy.worker_arena_bytes = LANE_ALIGN;
        Self::with_policy_inner(policy, false)
    }

    fn with_policy_inner(policy: SchedulerPolicy, is_global: bool) -> Self {
        let fast_lanes = policy.fast_lanes.max(1);
        let fast_bg = fast_lanes.saturating_sub(1);
        let eff_bg = if policy.use_ecores_for_coarse_batch {
            policy.efficiency_lanes
        } else {
            0
        };

        let (arbiter, governor) = if is_global {
            (
                ArbiterRef::Global(HardwareArbiter::global()),
                GovernorRef::Global(Sme2Governor::global()),
            )
        } else {
            let local_arbiter = Arc::new(HardwareArbiter::with_policy(policy.clone()));
            let local_governor = Arc::new(Sme2Governor::with_policy_and_arbiter(
                &policy,
                Arc::clone(&local_arbiter),
            ));
            local_arbiter.attach_governor(Arc::downgrade(&local_governor));
            (
                ArbiterRef::Local(local_arbiter),
                GovernorRef::Local(local_governor),
            )
        };
        let interactive_slots: Box<[JobSlot; SLOTS_PER_LANE]> = (0..SLOTS_PER_LANE)
            .map(|_| JobSlot::new(fast_lanes, fast_lanes + eff_bg))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let batch_slots: Box<[JobSlot; SLOTS_PER_LANE]> = (0..SLOTS_PER_LANE)
            .map(|_| JobSlot::new(fast_lanes, fast_lanes + eff_bg))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());

        let fast_wakers: Box<[WorkerWakeSlot]> = (0..fast_bg)
            .map(|_| WorkerWakeSlot::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let ecore_wakers: Box<[WorkerWakeSlot]> = (0..eff_bg)
            .map(|_| WorkerWakeSlot::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();

        // Build per-domain fast-lane metadata and hardware-locality steal order
        // (self domain -> same-NUMA sibling domains -> remote-NUMA domains).
        let (fast_domains, lane_domain, worker_os_cpus) =
            build_fast_domain_layout(&policy, fast_lanes, eff_bg);

        let arena_bytes = policy.worker_arena_bytes.max(LANE_ALIGN);
        let core = Arc::new(SchedulerCore {
            policy,
            arbiter,
            governor,
            interactive_slots,
            batch_slots,
            interactive_mask: CachePadded::new(AtomicU64::new(0)),
            batch_mask: CachePadded::new(AtomicU64::new(0)),
            ecore_batch_mask: CachePadded::new(AtomicU64::new(0)),
            fast_wakers,
            ecore_wakers,
            fast_domains,
            lane_domain,
            autotune: autotune::AutoTuneTable::new(),
            shutdown: AtomicBool::new(false),
            stats: SchedulerStats::default(),
        });

        let fast_partitions = SchedulerPartition::build_table(&core, fast_bg, true);
        let throughput_partitions = SchedulerPartition::build_table(&core, fast_bg + eff_bg, false);

        let mut fast_handles = Vec::with_capacity(fast_bg);
        for (i, os_cpus) in worker_os_cpus.into_iter().enumerate() {
            let c = Arc::clone(&core);
            let lane_id = 1 + i;
            fast_handles.push(
                thread::Builder::new()
                    .name(format!("cauldrun-fast-{lane_id}"))
                    .spawn(move || worker_loop(c, i, lane_id, true, arena_bytes, os_cpus))
                    .expect("spawn fast worker"),
            );
        }

        for w in core.fast_wakers.iter() {
            while w.thread.get().is_none() {
                thread::yield_now();
            }
        }
        touch_ambient_tls();
        touch_scheduler_tls();
        let _ = thread::current();

        Self {
            fast_partitions,
            throughput_partitions,
            core,
            fast_handles,
            ecore_handles: Mutex::new(Vec::new()),
            ecores_started: AtomicBool::new(eff_bg == 0),
            eff_bg,
            arena_bytes,
        }
    }

    pub(super) fn ensure_ecores_started(&self) {
        if self.eff_bg == 0 || self.ecores_started.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut handles) = self.ecore_handles.lock() else {
            return;
        };
        if self.ecores_started.load(Ordering::Acquire) {
            return;
        }
        let fast_lanes = self.fast_lanes();
        handles.reserve(self.eff_bg);
        for i in 0..self.eff_bg {
            let c = Arc::clone(&self.core);
            let lane_id = fast_lanes + i;
            let arena_bytes = self.arena_bytes;
            handles.push(
                thread::Builder::new()
                    .name(format!("cauldrun-eff-{lane_id}"))
                    .spawn(move || worker_loop(c, i, lane_id, false, arena_bytes, Vec::new()))
                    .expect("spawn efficiency worker"),
            );
        }
        for w in self.core.ecore_wakers.iter() {
            while w.thread.get().is_none() {
                thread::yield_now();
            }
        }
        self.ecores_started.store(true, Ordering::Release);
    }

    /// Whether configured efficiency workers have started.
    #[inline]
    pub fn ecores_spawned(&self) -> bool {
        self.eff_bg > 0 && self.ecores_started.load(Ordering::Acquire)
    }

    /// Return the configuration used to create this scheduler.
    #[inline]
    pub fn policy(&self) -> &SchedulerPolicy {
        &self.core.policy
    }

    /// Return the host per-domain L3 / last-level cache capacity in bytes
    /// (for example `96 MiB` on 3D V-Cache Zen 5 vs `32 MiB` on standard Zen 5, or `0` on
    /// platforms without a reported L3 cache), enabling downstream solvers to auto-tune L3
    /// blocking.
    #[inline]
    pub fn l3_cache_bytes(&self) -> usize {
        crate::topology::HardwareTopology::host_l3_cache_bytes()
    }

    /// Return the [`HardwareArbiter`] coordinating interactive/batch reservations for this scheduler.
    #[inline]
    pub fn arbiter(&self) -> &HardwareArbiter {
        self.core.arbiter()
    }

    /// Return the [`Sme2Governor`] governing hardware matrix-unit permits for this scheduler.
    #[inline]
    pub fn sme2_governor(&self) -> &Sme2Governor {
        self.core.governor()
    }

    /// Number of fast-tier locality domains (NUMA / LLC / L2 clusters) configured on this scheduler.
    #[inline]
    pub fn fast_domain_count(&self) -> usize {
        self.core.fast_domains.len()
    }

    /// Return the hierarchical victim-steal domain order for `domain_id`
    /// (`self -> same-NUMA sibling domains -> remote-NUMA domains`), if `domain_id` is in range.
    #[inline]
    pub fn fast_domain_victim_order(&self, domain_id: usize) -> Option<&[usize]> {
        self.core
            .fast_domains
            .get(domain_id)
            .map(|d| &d.victim_domains[..])
    }

    /// Return the NUMA node identifier hosting fast locality domain `domain_id`, if in range.
    #[inline]
    pub fn fast_domain_numa_node(&self, domain_id: usize) -> Option<usize> {
        self.core.fast_domains.get(domain_id).map(|d| d.numa_node)
    }

    /// Return the number of fast lanes assigned to locality domain `domain_id`, if in range.
    #[inline]
    pub fn fast_domain_lanes(&self, domain_id: usize) -> Option<usize> {
        self.core
            .fast_domains
            .get(domain_id)
            .map(|d| d.lane_end.saturating_sub(d.lane_start))
    }

    /// Number of fast lanes including the driver, before applying lane caps.
    #[inline]
    pub fn fast_lanes(&self) -> usize {
        1 + self.fast_handles.len()
    }

    /// Maximum number of additional efficiency workers enabled by policy.
    #[inline]
    pub fn efficiency_lanes(&self) -> usize {
        self.eff_bg
    }

    /// Combined fast and efficiency lane count, including the driver once.
    #[inline]
    pub fn total_lanes(&self) -> usize {
        self.fast_lanes() + self.efficiency_lanes()
    }

    /// Effective fast lanes available to the calling thread after respecting any active
    /// [`with_lane_cap`] / [`set_global_lane_cap`] override and composable nested lane budget.
    #[inline]
    pub fn effective_fast_lanes(&self) -> usize {
        let mut base = self.fast_lanes();

        if current_ambient_priority() == Some(JobPriority::Batch) {
            base = base.min(
                self.core
                    .arbiter()
                    .batch_fast_lane_cap_for(&self.core.policy),
            );
        }

        if let Some(cap) = current_lane_cap() {
            base = base.min(cap);
        }

        if let Some(budget) = current_nested_lane_budget() {
            base = base.min(budget);
        }

        base.max(1)
    }

    /// Effective throughput lanes (`fast + efficiency`) available to the calling thread.
    #[inline]
    pub fn effective_total_lanes(&self) -> usize {
        let mut base = self.total_lanes();

        if current_ambient_priority() == Some(JobPriority::Batch) {
            let arbiter = self.core.arbiter();
            if let Some(cap) =
                arbiter.effective_lane_cap_for(&self.core.policy, JobPriority::Batch, false)
            {
                base = base.min(cap);
            }
        }

        if let Some(cap) = current_lane_cap() {
            base = base.min(cap);
        }

        if let Some(budget) = current_nested_lane_budget() {
            base = base.min(budget);
        }

        base.max(1)
    }

    /// Borrow a fast-tier [`Executor`] backed directly by this scheduler's `FastPool`
    /// (`Super + Performance` lanes, zero duplicate thread pool).
    #[inline]
    pub fn fast_executor(&self) -> Executor<'_> {
        let lanes = self.effective_fast_lanes();
        Executor::Backend(&self.fast_partitions[lanes - 1])
    }

    #[inline]
    pub(super) fn fast_partition_executor(&self, lanes: usize) -> Executor<'_> {
        let clamped = lanes.clamp(1, self.fast_partitions.len());
        Executor::Backend(&self.fast_partitions[clamped - 1])
    }

    /// Borrow a throughput-tier [`Executor`] spanning `FastPool + ThroughputPool` lanes
    /// (lazily starting configured Efficiency workers when `lanes > fast_lanes`).
    #[inline]
    pub fn efficiency_executor(&self) -> Executor<'_> {
        let lanes = self.effective_total_lanes();
        if lanes > self.fast_lanes() {
            self.ensure_ecores_started();
        }
        Executor::Backend(&self.throughput_partitions[lanes - 1])
    }

    /// Borrow an [`Executor`] selected by `fast_cores_only` (`true` -> [`Self::fast_executor`],
    /// `false` -> [`Self::efficiency_executor`]).
    #[inline]
    pub fn executor_for_policy(&self, fast_cores_only: bool) -> Executor<'_> {
        if fast_cores_only {
            self.fast_executor()
        } else {
            self.efficiency_executor()
        }
    }

    /// Read scheduler counters combined with this scheduler's [`Sme2Governor`] statistics.
    /// Workers publish task counts in batches, so recent work may still be pending.
    #[inline]
    pub fn stats(&self) -> SchedulerStatsSnapshot {
        let mut snap = self.core.stats.snapshot();
        let gov = self.core.governor().stats();
        snap.sme2_permits_acquired = snap.sme2_permits_acquired.saturating_add(gov.sme2_acquired);
        snap.neon_spillovers = snap.neon_spillovers.saturating_add(gov.neon_spilled);
        snap.sme2_batched_solves = snap.sme2_batched_solves.saturating_add(gov.sme2_batched);
        snap
    }

    /// Record an SME2 permit acquired outside the global governor.
    #[inline]
    pub fn record_sme2_acquired(&self) {
        self.core
            .stats
            .sme2_permits_acquired
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a kernel routed to NEON while SME2 was busy.
    #[inline]
    pub fn record_neon_spillover(&self) {
        self.core
            .stats
            .neon_spillovers
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a batched solve executed with SME2.
    #[inline]
    pub fn record_sme2_batched(&self) {
        self.core
            .stats
            .sme2_batched_solves
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Reserve scratch for the calling thread in [`Self::par_for_each_with_options`].
    /// Other workers grow their arenas independently as needed. [`Executor`]
    /// operations use the caller's stack directly and require no prewarming.
    pub fn prewarm_driver_arena(&self, min_req: StackReq) {
        let base_bytes = self
            .core
            .policy
            .worker_arena_bytes
            .max(min_req.size_bytes())
            .max(LANE_ALIGN);
        let align = min_req.align_bytes().max(LANE_ALIGN);
        prewarm_driver_arena_tls(base_bytes, align);
    }

    /// Start a fluent parallel [`Dispatch`] builder configured from `opts`.
    #[must_use]
    #[inline]
    pub fn dispatch(&self, opts: DispatchOptions) -> Dispatch<'_> {
        Dispatch::new(self, opts)
    }

    /// Start a fluent parallel [`Dispatch`] builder bound to a unified [`ExecutionContext`],
    /// inheriting its priority, cancellation/deadline, lane cap, pause barrier, and memory
    /// budget across the driver and every participating worker lane.
    #[must_use]
    #[inline]
    pub fn with_context(&self, ctx: &Arc<ExecutionContext>) -> Dispatch<'_> {
        Dispatch::new_with_context(self, ctx)
    }

    /// Start a fluent `Lane 0 Interactive` (`fast_cores_only`) [`Dispatch`] builder.
    #[must_use]
    #[inline]
    pub fn interactive(&self) -> Dispatch<'_> {
        self.dispatch(DispatchOptions::interactive())
    }

    /// Start a fluent `Lane 1 Batch` [`Dispatch`] builder with estimated per-item cost `est_task_us`.
    #[must_use]
    #[inline]
    pub fn batch(&self, est_task_us: u64) -> Dispatch<'_> {
        self.dispatch(DispatchOptions::batch(est_task_us))
    }

    /// Start a fluent fast-tier [`Dispatch`] builder inheriting ambient priority and cancel token.
    #[must_use]
    #[inline]
    pub fn ambient_fast(&self) -> Dispatch<'_> {
        self.dispatch(DispatchOptions::from_ambient_fast())
    }

    /// Start a fluent batch [`Dispatch`] builder inheriting ambient priority and cancel token.
    #[must_use]
    #[inline]
    pub fn ambient_batch(&self, est_task_us: u64) -> Dispatch<'_> {
        self.dispatch(DispatchOptions::from_ambient_batch(est_task_us))
    }

    /// Start a self-tuning [`Dispatch`] builder inheriting ambient priority and cancel token.
    ///
    /// Automatically calibrates serial cutoff, domain/NUMA locality scope, E-core cost hint,
    /// and chunk grain per call site using a zero-allocation EWMA tracker — callers do not need
    /// to hardcode `est_task_us`, `grain`, or `min_len`.
    #[must_use]
    #[inline]
    #[track_caller]
    pub fn auto(&self) -> Dispatch<'_> {
        let opts = if current_ambient_priority() == Some(JobPriority::Interactive) {
            DispatchOptions::interactive().with_cancel(current_ambient_cancel())
        } else {
            DispatchOptions::batch(0).with_cancel(current_ambient_cancel())
        };
        Dispatch::new_auto_tuned(self, opts, std::panic::Location::caller())
    }

    /// Start a self-tuning `Lane 1 Batch` [`Dispatch`] builder without requiring a hardcoded
    /// `est_task_us` estimate.
    #[must_use]
    #[inline]
    #[track_caller]
    pub fn batch_auto(&self) -> Dispatch<'_> {
        Dispatch::new_auto_tuned(
            self,
            DispatchOptions::batch(0),
            std::panic::Location::caller(),
        )
    }

    /// Start a self-tuning batch [`Dispatch`] builder inheriting ambient priority and cancel
    /// token, without requiring a hardcoded `est_task_us` estimate.
    #[must_use]
    #[inline]
    #[track_caller]
    pub fn ambient_batch_auto(&self) -> Dispatch<'_> {
        self.auto()
    }

    /// Initialize `slice` with `value` in parallel using this scheduler's deterministic
    /// domain-aligned home ranges so OS first-touch page placement maps each partition into
    /// the local NUMA node / cache domain that will own it on subsequent passes.
    ///
    /// Chunk sizes align to the host OS page size (`16 KiB` on Apple Silicon, `sysconf(_SC_PAGESIZE)`
    /// on Unix, escalating to `2 MiB` transparent huge pages once `slice` spans multiple huge
    /// pages across fast lanes).
    pub fn par_first_touch_fill<T: Copy + Send + Sync>(&self, slice: &mut [T], value: T) {
        if slice.is_empty() {
            return;
        }

        let elem_bytes = std::mem::size_of::<T>().max(1);
        let total_bytes = std::mem::size_of_val(slice);
        let stride_bytes = crate::memory::first_touch_chunk_bytes(total_bytes, self.fast_lanes());
        let chunk_elems = (stride_bytes / elem_bytes).max(1);

        if slice.len() <= chunk_elems {
            slice.fill(value);
            return;
        }

        let _ = self
            .batch(10)
            .fast_only()
            .locality(LocalityPolicy::AllDomains)
            .for_each_chunks_mut(slice, chunk_elems, |_, chunk, _| {
                chunk.fill(value);
            });
    }

    /// Execute `f(index, sub_exec, sub_stack)` across `0..n` using each participating worker's
    /// own NUMA-pinned scratch arena guaranteed to hold at least `per_lane_req`, avoiding
    /// cross-NUMA slicing of lane 0's driver-allocated [`MemStack`].
    pub fn fission_for_each_local<F>(&self, n: usize, per_lane_req: StackReq, f: F)
    where
        F: Fn(usize, Executor<'_>, &mut MemStack) + Sync,
    {
        let mut empty = [];
        self.fast_executor()
            .fission_for_each_local(n, per_lane_req, MemStack::new(&mut empty), f);
    }

    /// Zero-allocation SIMD-leaf deterministic binary tree reduction across `0..n`.
    ///
    /// Convenience entry point delegating to [`Dispatch::reduce_deterministic_ranges`].
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if `opts.cancel` (or the active ambient [`CancelToken`]) triggers
    /// before reduction finishes.
    pub fn reduce_deterministic_ranges<T, Id, FoldRange, Comb>(
        &self,
        n: usize,
        leaf_size: usize,
        opts: DispatchOptions,
        identity: Id,
        fold_range: FoldRange,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        FoldRange: Fn(std::ops::Range<usize>, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        self.dispatch(opts)
            .reduce_deterministic_ranges(n, leaf_size, identity, fold_range, combine)
    }

    /// Zero-allocation SIMD-leaf deterministic binary tree reduction storing leaf partials in
    /// caller-supplied `stack`.
    ///
    /// Convenience entry point delegating to [`Dispatch::reduce_deterministic_ranges_in`].
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if `opts.cancel` (or the active ambient [`CancelToken`]) triggers
    /// before reduction finishes.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_deterministic_ranges_with_stack<T, Id, FoldRange, Comb>(
        &self,
        stack: &mut MemStack,
        n: usize,
        leaf_size: usize,
        opts: DispatchOptions,
        identity: Id,
        fold_range: FoldRange,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        FoldRange: Fn(std::ops::Range<usize>, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T + Sync,
    {
        self.dispatch(opts)
            .reduce_deterministic_ranges_in(stack, n, leaf_size, identity, fold_range, combine)
    }

    /// Execute `f(index, &mut ctx)` across `0..n` using this scheduler's persistent workers.
    pub fn par_for_each_indexed<F>(&self, n: usize, priority: JobPriority, f: F)
    where
        F: Fn(usize, &mut TaskContext<'_>) + Sync,
    {
        let opts = DispatchOptions {
            priority,
            ..DispatchOptions::default()
        };
        with_ambient_context(priority, CancelToken::None, || {
            self.par_for_each_with_options_inner(n, opts, true, f)
        })
        .expect("non-cancellable par_for_each_indexed cannot be cancelled");
    }

    /// Execute `f(index, &mut ctx)` across `0..n` with priority, cancellation, grain, and E-core gating.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if `opts.cancel` (or the active ambient [`CancelToken`]) triggers
    /// before all items complete.
    pub fn par_for_each_with_options<F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        f: F,
    ) -> Result<(), Cancelled>
    where
        F: Fn(usize, &mut TaskContext<'_>) + Sync,
    {
        self.par_for_each_with_options_inner(n, opts, false, f)
    }

    #[inline]
    pub(super) fn par_for_each_with_options_inner<F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        adaptive_grain: bool,
        f: F,
    ) -> Result<(), Cancelled>
    where
        F: Fn(usize, &mut TaskContext<'_>) + Sync,
    {
        par_for_each_core(&self.core, Some(self), n, opts, false, adaptive_grain, f)
    }

    /// Deterministically evaluate `f(i, &mut ctx) -> R` for `i in 0..n` in canonical `0..n` order.
    pub fn par_map_indexed<R, F>(&self, n: usize, priority: JobPriority, f: F) -> Vec<R>
    where
        R: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> R + Sync,
    {
        let opts = DispatchOptions {
            priority,
            ..DispatchOptions::default()
        };
        with_ambient_context(priority, CancelToken::None, || {
            self.par_map_indexed_cancellable_inner(n, opts, true, f)
        })
        .expect("non-cancellable par_map_indexed cannot be cancelled")
    }

    /// Cancellable version of [`Self::par_map_indexed`].
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if `opts.cancel` (or the active ambient [`CancelToken`]) triggers
    /// before all items complete.
    pub fn par_map_indexed_cancellable<R, F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        f: F,
    ) -> Result<Vec<R>, Cancelled>
    where
        R: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> R + Sync,
    {
        self.par_map_indexed_cancellable_inner(n, opts, false, f)
    }

    pub(super) fn par_map_indexed_cancellable_inner<R, F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        adaptive_grain: bool,
        f: F,
    ) -> Result<Vec<R>, Cancelled>
    where
        R: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> R + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut slots: Vec<MaybeUninit<R>> = Vec::with_capacity(n);
        // SAFETY: `MaybeUninit<R>` requires no initialization.
        unsafe { slots.set_len(n) };
        let init_flags: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();

        struct Cleanup<'a, R> {
            base: *mut MaybeUninit<R>,
            len: usize,
            flags: &'a [AtomicBool],
            armed: bool,
        }
        impl<R> Drop for Cleanup<'_, R> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                for (i, flag) in self.flags.iter().enumerate().take(self.len) {
                    if flag.load(Ordering::Acquire) {
                        // SAFETY: `flag == true` proves slot `i` was initialized exactly once,
                        // and all worker threads have joined before `Cleanup` drops.
                        unsafe { (*self.base.add(i)).assume_init_drop() };
                    }
                }
            }
        }

        let base_ptr = SyncMutPtr::new(slots.as_mut_ptr());
        let mut cleanup = Cleanup {
            base: base_ptr.as_ptr(),
            len: n,
            flags: &init_flags,
            armed: true,
        };

        let res = self.par_for_each_with_options_inner(n, opts, adaptive_grain, |i, ctx| {
            let val = f(i, ctx);
            // SAFETY: each index `i` in `0..n` is claimed at most once across all workers,
            // and `Cleanup` holds only a raw pointer rather than a conflicting `&mut` slice.
            unsafe {
                base_ptr.as_ptr().add(i).write(MaybeUninit::new(val));
            }
            cleanup.flags[i].store(true, Ordering::Release);
        });

        match res {
            Ok(()) => {
                if cleanup.flags.iter().all(|fl| fl.load(Ordering::Acquire)) {
                    cleanup.armed = false;
                    drop(cleanup);
                    // SAFETY: every element `0..n` is initialized and `MaybeUninit<R>` has
                    // identical layout to `R`. Using `ManuallyDrop` avoids moving `slots`
                    // after taking `as_mut_ptr()`.
                    let out = unsafe {
                        let mut slots = ManuallyDrop::new(slots);
                        let ptr = slots.as_mut_ptr().cast::<R>();
                        let len = slots.len();
                        let cap = slots.capacity();
                        Vec::from_raw_parts(ptr, len, cap)
                    };
                    Ok(out)
                } else {
                    Err(Cancelled)
                }
            }
            Err(Cancelled) => Err(Cancelled),
        }
    }

    /// Fallible deterministic indexed parallel map returning results in canonical `0..n` order,
    /// or the first error in canonical index order if any item fails or cancels.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` returned by `f`.
    pub fn par_try_map_indexed<R, E, F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        f: F,
    ) -> Result<Vec<R>, E>
    where
        R: Send,
        E: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }
        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };
        let pre_cancelled = effective_cancel.is_cancelled();
        let first_err_idx = AtomicUsize::new(usize::MAX);

        struct SlotCell<T>(UnsafeCell<Option<T>>);
        // SAFETY: Each slot `i` in `0..n` is written at most once by the unique worker claiming
        // index `i`, and only read after `par_for_each_with_options` joins all workers.
        unsafe impl<T: Send> Sync for SlotCell<T> {}

        let slots: Vec<SlotCell<Result<R, E>>> =
            (0..n).map(|_| SlotCell(UnsafeCell::new(None))).collect();

        let inner_opts = DispatchOptions {
            cancel: effective_cancel,
            max_lanes: if pre_cancelled {
                Some(1)
            } else {
                opts.max_lanes
            },
            ..opts
        };

        let _ = par_for_each_range_core(
            &self.core,
            Some(self),
            n,
            inner_opts,
            false,
            false,
            false,
            |start, end, ctx| {
                if start >= first_err_idx.load(Ordering::Acquire) {
                    return;
                }

                context::with_scoped_abort_chunk(&first_err_idx, |abort_idx| {
                    for (offset, slot) in slots[start..end].iter().enumerate() {
                        let i = start + offset;
                        if i >= first_err_idx.load(Ordering::Acquire) {
                            break;
                        }

                        abort_idx.set(i);
                        let res = f(i, ctx);
                        let is_err = res.is_err();

                        if is_err {
                            first_err_idx.fetch_min(i, Ordering::AcqRel);
                        }

                        // SAFETY: each index `i` in `0..n` is claimed at most once across all workers.
                        unsafe {
                            *slot.0.get() = Some(res);
                        }

                        if is_err {
                            break;
                        }
                    }
                });
            },
        );

        let mut out = Vec::with_capacity(n);
        let mut first_err: Option<E> = None;
        for slot in slots {
            if let Some(res) = slot.0.into_inner() {
                match res {
                    Ok(v) if first_err.is_none() => out.push(v),
                    Ok(_) => {}
                    Err(e) if first_err.is_none() => first_err = Some(e),
                    Err(_) => {}
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        debug_assert_eq!(out.len(), n);
        Ok(out)
    }

    /// Fallible deterministic indexed parallel map with lazy reusable per-lane state (`S`).
    ///
    /// Automatically bypasses per-lane `Mutex` allocation and job-slot synchronization when the
    /// effective lane budget is `<= 1`, `n <= 1`, or the caller is already inside a parallel scope.
    ///
    /// # Errors
    ///
    /// Returns the lowest-index error `E` returned by `init_lane` or `f`.
    pub fn par_try_map_with_lane_state<S, R, E, Init, F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        init_lane: Init,
        f: F,
    ) -> Result<Vec<R>, E>
    where
        S: Send,
        R: Send,
        E: Send,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }
        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };
        if self.should_run_lanes_serially(n, &opts) || effective_cancel.is_cancelled() {
            let mut state = init_lane()?;
            let mut out = Vec::with_capacity(n);
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.core.policy.worker_arena_bytes
            };
            with_ambient_context(opts.priority, effective_cancel.clone(), || {
                context::with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        let val = f(i, &mut state, &mut ctx)?;
                        self.core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                        out.push(val);
                    }
                    Ok(out)
                })
            })
        } else {
            let lane_slots = self.total_lanes().max(1);
            let states: Vec<CachePadded<Mutex<Option<S>>>> = (0..lane_slots)
                .map(|_| CachePadded::new(Mutex::new(None)))
                .collect();
            let first_err_idx = AtomicUsize::new(usize::MAX);

            struct SlotCell<T>(UnsafeCell<Option<T>>);
            // SAFETY: Each slot `i` in `0..n` is written at most once by the unique worker claiming
            // index `i`, and only read after `par_for_each_range_core` joins all workers.
            unsafe impl<T: Send> Sync for SlotCell<T> {}

            let slots: Vec<SlotCell<Result<R, E>>> =
                (0..n).map(|_| SlotCell(UnsafeCell::new(None))).collect();

            let inner_opts = DispatchOptions {
                cancel: effective_cancel,
                ..opts
            };

            let _ = par_for_each_range_core(
                &self.core,
                Some(self),
                n,
                inner_opts,
                false,
                false,
                false,
                |start, end, ctx| {
                    if start >= first_err_idx.load(Ordering::Acquire) {
                        return;
                    }

                    // Acquire this lane's cache-padded mutex ONCE per claimed range chunk `[start..end)`.
                    let preferred = ctx.lane_id.min(states.len() - 1);
                    let mut guard = match states[preferred].try_lock() {
                        Ok(g) => g,
                        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => {
                            let mut acquired = None;
                            for offset in 1..states.len() {
                                let idx = (preferred + offset) % states.len();
                                match states[idx].try_lock() {
                                    Ok(g) => {
                                        acquired = Some(g);
                                        break;
                                    }
                                    Err(std::sync::TryLockError::Poisoned(p)) => {
                                        acquired = Some(p.into_inner());
                                        break;
                                    }
                                    Err(std::sync::TryLockError::WouldBlock) => {}
                                }
                            }
                            acquired.unwrap_or_else(|| {
                                states[preferred]
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                            })
                        }
                    };

                    if guard.is_none() {
                        match init_lane() {
                            Ok(val) => *guard = Some(val),
                            Err(err) => {
                                first_err_idx.fetch_min(start, Ordering::AcqRel);
                                // SAFETY: unique worker claimed `start`.
                                unsafe {
                                    *slots[start].0.get() = Some(Err(err));
                                }
                                return;
                            }
                        }
                    }

                    let state = guard.as_mut().expect("lane state initialized");

                    context::with_scoped_abort_chunk(&first_err_idx, |abort_idx| {
                        for (offset, slot) in slots[start..end].iter().enumerate() {
                            let i = start + offset;
                            if i >= first_err_idx.load(Ordering::Acquire) {
                                break;
                            }

                            abort_idx.set(i);
                            let res = f(i, state, ctx);
                            let is_err = res.is_err();

                            if is_err {
                                first_err_idx.fetch_min(i, Ordering::AcqRel);
                            }

                            // SAFETY: each index `i` in `0..n` is claimed at most once.
                            unsafe {
                                *slot.0.get() = Some(res);
                            }

                            if is_err {
                                break;
                            }
                        }
                    });
                },
            );

            let mut out = Vec::with_capacity(n);
            let mut first_err: Option<E> = None;
            for slot in slots {
                if let Some(res) = slot.0.into_inner() {
                    match res {
                        Ok(v) if first_err.is_none() => out.push(v),
                        Ok(_) => {}
                        Err(e) if first_err.is_none() => first_err = Some(e),
                        Err(_) => {}
                    }
                }
            }
            if let Some(e) = first_err {
                return Err(e);
            }
            debug_assert_eq!(out.len(), n);
            Ok(out)
        }
    }

    /// Fallible deterministic indexed map with reusable per-lane state (`S`), automatic
    /// cancellation mapping via `on_cancel`, and a zero-overhead serial bypass.
    ///
    /// - If cancellation is already active, returns `Err(on_cancel())` before calling `init_lane`.
    /// - When `n <= 1`, `opts.max_lanes == Some(1)`, only one effective lane is available for
    ///   `opts`, or the caller is already inside a parallel scope, executes inline on the calling
    ///   thread with a single `init_lane()` state (zero `Mutex` / `JobSlot` allocations).
    /// - Otherwise dispatches across persistent worker lanes and maps any cancellation observed
    ///   between items to `Err(on_cancel())`.
    ///
    /// # Errors
    ///
    /// Returns `on_cancel()` if cancellation is observed, or the lowest-index error `E` from
    /// `init_lane` or `f`.
    pub fn par_try_map_lanes_or_serial<S, R, E, Init, CancelErr, F>(
        &self,
        n: usize,
        opts: DispatchOptions,
        init_lane: Init,
        on_cancel: CancelErr,
        f: F,
    ) -> Result<Vec<R>, E>
    where
        S: Send,
        R: Send,
        E: Send,
        Init: Fn() -> Result<S, E> + Sync,
        CancelErr: Fn() -> E + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }
        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };
        if effective_cancel.is_cancelled() {
            self.core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(on_cancel());
        }
        if self.should_run_lanes_serially(n, &opts) {
            let mut state = init_lane()?;
            let mut out = Vec::with_capacity(n);
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.core.policy.worker_arena_bytes
            };
            with_ambient_context(opts.priority, effective_cancel.clone(), || {
                context::with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if effective_cancel.is_cancelled() {
                            self.core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(on_cancel());
                        }
                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        let val = f(i, &mut state, &mut ctx)?;
                        self.core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                        out.push(val);
                    }
                    Ok(out)
                })
            })
        } else {
            self.par_try_map_with_lane_state(n, opts, init_lane, |i, state, ctx| {
                if ctx.is_cancelled() {
                    return Err(on_cancel());
                }
                f(i, state, ctx)
            })
        }
    }

    #[inline]
    fn should_run_lanes_serially(&self, n: usize, opts: &DispatchOptions) -> bool {
        if n <= 1 || self.core.fast_wakers.is_empty() {
            return true;
        }
        let effective_lanes = if opts.fast_cores_only || opts.priority == JobPriority::Interactive {
            self.effective_fast_lanes()
        } else {
            self.effective_total_lanes()
        };
        let capped = opts
            .max_lanes
            .map_or(effective_lanes, |m| effective_lanes.min(m.max(1)));
        capped <= 1
    }

    /// Format host topology, policy, and counters for display, optionally including
    /// the number of interactive generations cancelled by the caller.
    pub fn format_scheduler_info_human(&self, cancelled_interactive_epochs: Option<u64>) -> String {
        format_info_human(
            self.policy(),
            &self.stats(),
            self.ecores_spawned(),
            cancelled_interactive_epochs,
        )
    }

    /// Format topology, policy, counters and optional interactive generation data
    /// as JSON. Set `include_ok` to include a top-level success flag.
    pub fn format_scheduler_info_json(
        &self,
        cancelled_interactive_epochs: Option<u64>,
        current_interactive_epoch: Option<u64>,
        include_ok: bool,
    ) -> String {
        format_info_json(
            self.policy(),
            &self.stats(),
            self.ecores_spawned(),
            cancelled_interactive_epochs,
            current_interactive_epoch,
            include_ok,
        )
    }

    /// Process disjoint mutable chunks of `slice` in parallel without requiring `unsafe` in callers.
    ///
    /// # Errors
    ///
    /// Returns [`Cancelled`] if `opts.cancel` (or the active ambient [`CancelToken`]) triggers
    /// before all chunks complete.
    pub fn par_chunks_mut<T, F>(
        &self,
        slice: &mut [T],
        chunk_size: usize,
        opts: DispatchOptions,
        f: F,
    ) -> Result<(), Cancelled>
    where
        T: Send,
        F: Fn(usize, &mut [T], &mut TaskContext<'_>) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }
        let step = chunk_size.max(1);
        let num_chunks = len.div_ceil(step);
        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.par_for_each_with_options(num_chunks, opts, |chunk_idx, ctx| {
            let start = chunk_idx * step;
            let end = (start + step).min(len);
            // SAFETY: Each `chunk_idx` in `0..num_chunks` is claimed at most once across all
            // workers, yielding strictly disjoint `[start..end)` sub-slices of `slice`, and
            // `par_for_each_with_options` joins all workers before returning.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(start), end - start)
            };
            f(start, chunk, ctx);
        })
    }
}

impl ParallelBackend for WorkScheduler {
    #[inline]
    fn lanes(&self) -> usize {
        self.effective_fast_lanes()
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        worker::in_scheduler_scope(&self.core)
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        is_ambient_cancelled()
    }

    #[inline]
    fn matrix_governor(&self) -> Option<&dyn cauldrun_core::MatrixUnitGovernor> {
        Some(self.core.governor())
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        let lanes = self.effective_fast_lanes();
        self.fast_partitions[lanes - 1].fission_part(part_index, total_parts)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        let lanes = self.effective_fast_lanes();
        self.fast_partitions[lanes - 1].fission_for_each(n, stack, f);
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let lanes = self.effective_fast_lanes();
        self.fast_partitions[lanes - 1].join_raw(stack, left, right);
    }

    fn fission_for_each_local(
        &self,
        n: usize,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        let lanes = self.effective_fast_lanes();
        self.fast_partitions[lanes - 1].fission_for_each_local(n, per_lane_req, fallback_stack, f);
    }

    fn join_raw_local(
        &self,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let lanes = self.effective_fast_lanes();
        self.fast_partitions[lanes - 1].join_raw_local(per_lane_req, fallback_stack, left, right);
    }
}

impl Drop for WorkScheduler {
    fn drop(&mut self) {
        self.core.shutdown.store(true, Ordering::SeqCst);
        for w in self
            .core
            .fast_wakers
            .iter()
            .chain(self.core.ecore_wakers.iter())
        {
            if let Some(t) = w.thread.get() {
                t.unpark();
            }
        }
        for h in self.fast_handles.drain(..) {
            let _ = h.join();
        }
        if let Ok(mut ecores) = self.ecore_handles.lock() {
            for h in ecores.drain(..) {
                let _ = h.join();
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::topology::{HardwareTopology, PerfLevel, PerfTierKind};
    use cauldrun_core::MemBuffer;
    use std::sync::atomic::AtomicUsize;

    pub(super) fn test_policy(fast_lanes: usize, eff_lanes: usize) -> SchedulerPolicy {
        let mut levels = vec![PerfLevel {
            index: 0,
            name: "Performance".into(),
            kind: PerfTierKind::Performance,
            physical_cpus: fast_lanes,
            logical_cpus: fast_lanes,
            cpus_per_l2: fast_lanes,
            l2_cache_bytes: 16 * 1024 * 1024,
            l1d_cache_bytes: 128 * 1024,
            l1i_cache_bytes: 192 * 1024,
        }];
        if eff_lanes > 0 {
            levels.push(PerfLevel {
                index: 1,
                name: "Efficiency".into(),
                kind: PerfTierKind::Efficiency,
                physical_cpus: eff_lanes,
                logical_cpus: eff_lanes,
                cpus_per_l2: eff_lanes,
                l2_cache_bytes: 8 * 1024 * 1024,
                l1d_cache_bytes: 96 * 1024,
                l1i_cache_bytes: 160 * 1024,
            });
        }
        let topo = HardwareTopology::from_levels(
            "Test Silicon",
            fast_lanes + eff_lanes,
            levels,
            false,
            false,
            false,
        );
        let mut p = SchedulerPolicy::from_hardware_base(&topo);
        p.worker_arena_bytes = 256 * 1024;
        p.ecore_min_batch_items = 8;
        p.ecore_min_task_us = 100;
        p
    }

    #[test]
    fn executor_scheduler_fission_for_each_and_join_share_fast_pool() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 2));
        assert!(
            !scheduler.ecores_spawned(),
            "E-cores must remain lazily unspawned"
        );
        let exec = scheduler.fast_executor();
        assert_eq!(exec.lanes(), 4);

        let per_lane = StackReq::new_aligned::<f64>(32, LANE_ALIGN);
        let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
        let sum = AtomicUsize::new(0);
        exec.fission_for_each(24, MemStack::new(&mut buf), |i, sub, stack| {
            assert_eq!(sub.lanes(), 1);
            assert_eq!(stack.as_ptr() as usize % LANE_ALIGN, 0);
            let (vals, _) = stack.make_aligned_uninit::<f64>(32, LANE_ALIGN);
            vals[0].write(i as f64);
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (1..=24).sum::<usize>());
        // The last worker can publish its batched count after the caller
        // has observed the job's completion. Wait only for telemetry here.
        let start = std::time::Instant::now();
        while scheduler.stats().fast_tasks < 24 {
            assert!(start.elapsed() < std::time::Duration::from_secs(2));
            thread::yield_now();
        }

        let (a, b) = exec.join(
            MemStack::new(&mut buf),
            |_e, s| {
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                42usize
            },
            |_e, s| {
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                58usize
            },
        );
        assert_eq!(a + b, 100);
        assert!(!scheduler.ecores_spawned());

        let direct_exec = Executor::from_backend(&scheduler);
        assert_eq!(direct_exec.lanes(), 4);
        let parts: Vec<_> = exec.fission(2).collect();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].lanes(), 2);
        assert_eq!(parts[1].lanes(), 2);

        let eff_exec = scheduler.executor_for_policy(false);
        assert_eq!(eff_exec.lanes(), 6);
        assert!(scheduler.ecores_spawned());
    }

    #[test]
    fn par_try_map_indexed_cancellation_and_lane_state_work_cleanly() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let epoch = GenerationEpoch::new();
        let tok = epoch.token_for(0);
        epoch.set(1);

        let cancelled: Result<Vec<usize>, &'static str> = scheduler.par_try_map_indexed(
            32,
            DispatchOptions::interactive()
                .with_cancel(tok)
                .with_grain(1),
            |i, ctx| {
                if ctx.is_cancelled() {
                    return Err("cancelled");
                }
                Ok(i * 2)
            },
        );
        assert_eq!(cancelled, Err("cancelled"));

        let mapped: Vec<usize> = scheduler
            .par_try_map_with_lane_state(
                64,
                DispatchOptions::from_ambient_batch(100).with_grain(1),
                || Ok::<Vec<usize>, &'static str>(Vec::with_capacity(8)),
                |i, buf, _ctx| {
                    buf.clear();
                    buf.push(i);
                    Ok(buf[0] * 3)
                },
            )
            .unwrap();
        assert_eq!(mapped, (0..64).map(|i| i * 3).collect::<Vec<_>>());
    }

    #[test]
    fn isolated_schedulers_do_not_share_arbiter_or_governor_state() {
        let mut pol_a = test_policy(6, 0);
        pol_a.super_lanes = 2;
        pol_a.max_concurrent_sme2 = 2;
        pol_a.intra_min_flops = 111_111;
        pol_a.vector_spillover_max_flops = 4_096;

        let mut pol_b = test_policy(6, 0);
        pol_b.super_lanes = 2;
        pol_b.max_concurrent_sme2 = 3;
        pol_b.intra_min_flops = 222_222;
        pol_b.vector_spillover_max_flops = 8_192;

        let sched_a = WorkScheduler::with_policy(pol_a);
        let sched_b = WorkScheduler::with_policy(pol_b);

        assert_eq!(
            sched_a
                .fast_executor()
                .coprocessor_thresholds()
                .intra_min_flops,
            111_111
        );
        assert_eq!(
            sched_b
                .fast_executor()
                .coprocessor_thresholds()
                .intra_min_flops,
            222_222
        );

        let lease_a = sched_a
            .arbiter()
            .acquire_interactive_lease("client-a", std::time::Duration::from_secs(2));
        with_ambient_context(JobPriority::Batch, CancelToken::None, || {
            assert_eq!(sched_a.effective_fast_lanes(), 4);
            assert_eq!(sched_b.effective_fast_lanes(), 6);
        });

        let exec_a = sched_a.fast_executor();
        exec_a.record_batch();
        assert_eq!(sched_a.stats().sme2_batched_solves, 1);
        assert_eq!(sched_b.stats().sme2_batched_solves, 0);

        // Hold 1 permit on sched_a; while lease_a is active (max_permits=2, reserved=1),
        // Batch cannot acquire the 2nd permit on sched_a, and dropping lease_a wakes a waiter.
        let p_a = sched_a
            .sme2_governor()
            .try_acquire_for(JobPriority::Batch)
            .expect("first batch permit on sched_a");
        assert_eq!(sched_a.arbiter().stats().sme2_available_permits, 1);
        assert_eq!(sched_b.arbiter().stats().sme2_available_permits, 3);
        drop(p_a);
        drop(lease_a);
        assert_eq!(sched_a.arbiter().stats().sme2_available_permits, 2);
    }

    #[test]
    fn par_try_map_lanes_or_serial_handles_serial_bypass_parallel_and_cancellation() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));

        // 1. Serial bypass via `with_max_lanes(1)`: calls `init_lane` exactly once on lane 0.
        let init_count = AtomicUsize::new(0);
        let serial = scheduler
            .par_try_map_lanes_or_serial(
                16,
                DispatchOptions::interactive().with_max_lanes(1),
                || {
                    init_count.fetch_add(1, Ordering::Relaxed);
                    Ok::<usize, &'static str>(10)
                },
                || "cancelled",
                |i, acc, ctx| {
                    assert_eq!(ctx.lane_id, 0);
                    *acc += 1;
                    Ok(i * 100 + *acc)
                },
            )
            .unwrap();
        assert_eq!(init_count.load(Ordering::Relaxed), 1);
        assert_eq!(
            serial,
            (0..16).map(|i| i * 100 + 11 + i).collect::<Vec<_>>()
        );

        // 2. Pre-cancelled short-circuits BEFORE calling `init_lane`.
        let epoch = GenerationEpoch::new();
        let stale = epoch.token_for(1);
        epoch.set(2);
        let pre_init = AtomicUsize::new(0);
        let err: Result<Vec<usize>, &'static str> = scheduler.par_try_map_lanes_or_serial(
            8,
            DispatchOptions::interactive().with_cancel(stale),
            || {
                pre_init.fetch_add(1, Ordering::Relaxed);
                Ok::<(), &'static str>(())
            },
            || "pre-cancelled",
            |i, _, _| Ok(i),
        );
        assert_eq!(err, Err("pre-cancelled"));
        assert_eq!(pre_init.load(Ordering::Relaxed), 0);

        // 3. Mid-flight cancellation in serial bypass maps via `on_cancel`.
        let flag = Arc::new(AtomicBool::new(false));
        let tok = CancelToken::flag(Arc::clone(&flag));
        let mid_err: Result<Vec<usize>, &'static str> = scheduler.par_try_map_lanes_or_serial(
            16,
            DispatchOptions::interactive()
                .with_max_lanes(1)
                .with_cancel(tok),
            || Ok::<usize, &'static str>(0),
            || "mid-cancelled",
            |i, _, _| {
                if i == 3 {
                    flag.store(true, Ordering::Release);
                }
                Ok(i)
            },
        );
        assert_eq!(mid_err, Err("mid-cancelled"));

        // 4. Parallel execution preserves deterministic canonical order.
        let parallel = scheduler
            .par_try_map_lanes_or_serial(
                64,
                DispatchOptions::interactive().with_grain(1),
                || Ok::<usize, &'static str>(5),
                || "cancelled",
                |i, bias, _| Ok(i * 3 + *bias),
            )
            .unwrap();
        assert_eq!(parallel, (0..64).map(|i| i * 3 + 5).collect::<Vec<_>>());
    }
}
