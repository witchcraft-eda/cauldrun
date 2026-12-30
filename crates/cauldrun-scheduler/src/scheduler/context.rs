//! Ambient execution context, priority lanes, cooperative [`CancelToken`] / [`GenerationEpoch`],
//! [`DispatchOptions`], [`TaskContext`], and thread-local scratch arena management.
#![deny(unsafe_op_in_unsafe_fn)]

use super::autotune::LocalityPolicy;
use cauldrun_core::{LANE_ALIGN, MemBuffer, MemStack, StackReq};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// Cache-line-padded (`128 B` on Apple Silicon) wrapper preventing false sharing across cores.
#[repr(align(128))]
#[derive(Debug, Default)]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    /// Wrap a value with 128-byte alignment.
    #[inline]
    pub const fn new(val: T) -> Self {
        Self(val)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

pub use cauldrun_core::Cancelled;
pub use cauldrun_core::accelerator::JobPriority;

#[derive(Debug)]
struct CancelNode {
    cancelled: AtomicBool,
    deadline: Option<Instant>,
    parent: CancelToken,
    children: Mutex<Vec<Weak<CancelNode>>>,
}

impl CancelNode {
    fn cancel_subtree(&self) {
        if self.cancelled.swap(true, Ordering::AcqRel) {
            return;
        }

        let mut stack: Vec<Arc<CancelNode>> = {
            let mut guard = self
                .children
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.drain(..).filter_map(|w| w.upgrade()).collect()
        };

        while let Some(node) = stack.pop() {
            if node.cancelled.swap(true, Ordering::AcqRel) {
                continue;
            }

            let mut guard = node
                .children
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            stack.extend(guard.drain(..).filter_map(|w| w.upgrade()));
        }
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        if self.cancelled.load(Ordering::Acquire) {
            return true;
        }

        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            self.cancel_subtree();
            return true;
        }

        if !matches!(self.parent, CancelToken::None) && self.parent.is_cancelled() {
            self.cancel_subtree();
            return true;
        }

        false
    }
}

/// Opaque handle backing hierarchical and deadline-bounded [`CancelToken`] instances.
#[derive(Clone, Debug)]
pub struct CancelScope(Arc<CancelNode>);

/// Cooperative cancellation signal checked between tasks and inside inner solver loops.
#[derive(Clone, Debug, Default)]
pub enum CancelToken {
    /// Never cancelled (zero atomic overhead).
    #[default]
    None,
    /// Cancelled once `epoch_counter.load(Acquire) != expected_epoch`.
    Epoch {
        /// Shared generation updated by the publisher.
        counter: Arc<AtomicU64>,
        /// Generation for which this token remains valid.
        expected: u64,
    },
    /// Cancelled once `flag.load(Acquire)` becomes `true`.
    Flag(Arc<AtomicBool>),
    /// Hierarchical or deadline-bounded cancellation scope created by [`Self::child`],
    /// [`Self::with_deadline`], or [`Self::child_with_deadline`].
    Scoped(CancelScope),
}

impl CancelToken {
    /// Construct a fresh standalone cancellable token backed by a single [`AtomicBool`].
    #[inline]
    pub fn new() -> Self {
        Self::Flag(Arc::new(AtomicBool::new(false)))
    }

    /// Construct a non-cancellable token.
    #[inline]
    pub const fn none() -> Self {
        Self::None
    }

    /// Construct an epoch-matched token (cancelled when `counter != expected`).
    #[inline]
    pub fn epoch(counter: Arc<AtomicU64>, expected: u64) -> Self {
        Self::Epoch { counter, expected }
    }

    /// Construct a boolean-flag cancellation token.
    #[inline]
    pub fn flag(flag: Arc<AtomicBool>) -> Self {
        Self::Flag(flag)
    }

    /// Construct a cancellation token that automatically triggers after `timeout`.
    ///
    /// A zero `timeout` returns an immediately cancelled single-atomic-load token.
    pub fn with_deadline(timeout: Duration) -> Self {
        if timeout.is_zero() {
            return Self::Flag(Arc::new(AtomicBool::new(true)));
        }

        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Self::new();
        };

        Self::Scoped(CancelScope(Arc::new(CancelNode {
            cancelled: AtomicBool::new(false),
            deadline: Some(deadline),
            parent: Self::None,
            children: Mutex::new(Vec::new()),
        })))
    }

    /// Construct a cancellation token that automatically triggers at `deadline`.
    ///
    /// If `deadline` has already passed, returns an immediately cancelled token.
    pub fn with_deadline_at(deadline: Instant) -> Self {
        if Instant::now() >= deadline {
            return Self::Flag(Arc::new(AtomicBool::new(true)));
        }

        Self::Scoped(CancelScope(Arc::new(CancelNode {
            cancelled: AtomicBool::new(false),
            deadline: Some(deadline),
            parent: Self::None,
            children: Mutex::new(Vec::new()),
        })))
    }

    /// Derive a child cancellation token linked to `self`.
    ///
    /// Cancelling `self` cascades atomically to every descendant, while cancelling the returned
    /// child stays strictly local to the child's subtree without affecting `self` or siblings.
    pub fn child(&self) -> Self {
        self.child_with_optional_deadline(None)
    }

    /// Derive a child cancellation token linked to `self` that also cancels after `timeout`.
    pub fn child_with_deadline(&self, timeout: Duration) -> Self {
        if timeout.is_zero() {
            return Self::Flag(Arc::new(AtomicBool::new(true)));
        }

        match Instant::now().checked_add(timeout) {
            Some(deadline) => self.child_with_deadline_at(deadline),
            None => self.child(),
        }
    }

    /// Derive a child cancellation token linked to `self` that also cancels at `deadline`.
    ///
    /// Tightens to `min(parent_deadline, deadline)` when `self` already carries a deadline. If
    /// `self` is already cancelled or `deadline` has already passed, returns an immediately
    /// cancelled token.
    pub fn child_with_deadline_at(&self, deadline: Instant) -> Self {
        if self.is_cancelled() || Instant::now() >= deadline {
            return Self::Flag(Arc::new(AtomicBool::new(true)));
        }

        let effective_dl = match self.deadline_instant() {
            Some(parent_dl) => parent_dl.min(deadline),
            None => deadline,
        };

        self.child_with_optional_deadline(Some(effective_dl))
    }

    /// Return the earliest deadline attached to this token or its ancestor scopes, if any.
    #[inline]
    pub(crate) fn deadline_instant(&self) -> Option<Instant> {
        match self {
            Self::None | Self::Epoch { .. } | Self::Flag(_) => None,
            Self::Scoped(scope) => match (scope.0.deadline, scope.0.parent.deadline_instant()) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            },
        }
    }

    fn child_with_optional_deadline(&self, deadline: Option<Instant>) -> Self {
        if self.is_cancelled() {
            return Self::Flag(Arc::new(AtomicBool::new(true)));
        }

        if matches!(self, Self::None) {
            return match deadline {
                None => Self::new(),
                Some(dl) => Self::Scoped(CancelScope(Arc::new(CancelNode {
                    cancelled: AtomicBool::new(false),
                    deadline: Some(dl),
                    parent: Self::None,
                    children: Mutex::new(Vec::new()),
                }))),
            };
        }

        let node = Arc::new(CancelNode {
            cancelled: AtomicBool::new(false),
            deadline,
            parent: self.clone(),
            children: Mutex::new(Vec::new()),
        });

        if let Self::Scoped(parent_scope) = self {
            let mut guard = parent_scope
                .0
                .children
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.retain(|w| w.strong_count() > 0);
            guard.push(Arc::downgrade(&node));

            if parent_scope.0.cancelled.load(Ordering::Acquire) {
                node.cancelled.store(true, Ordering::Release);
            }
        } else if self.is_cancelled() {
            node.cancelled.store(true, Ordering::Release);
        }

        Self::Scoped(CancelScope(node))
    }

    /// Trigger cancellation on this token and cascade atomically to any derived [`Self::child`]
    /// subtrees.
    ///
    /// Has no effect on [`Self::None`] or [`Self::Epoch`] tokens (epoch tokens are cancelled via
    /// [`GenerationEpoch::advance`] or [`GenerationEpoch::set`]).
    #[inline]
    pub fn cancel(&self) {
        match self {
            Self::None | Self::Epoch { .. } => {}
            Self::Flag(f) => f.store(true, Ordering::Release),
            Self::Scoped(scope) => scope.0.cancel_subtree(),
        }
    }

    /// Fast lock-free check (`< 2 ns` on the hot path) whether this request has been superseded,
    /// timed out, or aborted.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        match self {
            Self::None => false,
            Self::Epoch { counter, expected } => counter.load(Ordering::Acquire) != *expected,
            Self::Flag(f) => f.load(Ordering::Acquire),
            Self::Scoped(scope) => scope.0.is_cancelled(),
        }
    }
}

/// Monotonic generation counter for instant cooperative cancellation of superseded interactive solves.
#[derive(Clone, Debug)]
pub struct GenerationEpoch {
    counter: Arc<AtomicU64>,
}

impl Default for GenerationEpoch {
    fn default() -> Self {
        Self::new()
    }
}

impl GenerationEpoch {
    /// Start a shared generation counter at zero.
    pub fn new() -> Self {
        Self {
            counter: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Advance to a new generation epoch (`< 20 ns` atomic store/fetch_add), immediately
    /// cancelling all tokens minted for earlier epochs.
    #[inline]
    pub fn advance(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
    }

    /// Explicitly publish the latest interactive epoch (e.g. from a host or C-ABI boundary).
    #[inline]
    pub fn set(&self, latest_epoch: u64) {
        self.counter.store(latest_epoch, Ordering::Release);
    }

    /// Read the current generation epoch.
    #[inline]
    pub fn current(&self) -> u64 {
        self.counter.load(Ordering::Acquire)
    }

    /// Mint a [`CancelToken`] valid only while the epoch remains `expected`.
    #[inline]
    pub fn token_for(&self, expected: u64) -> CancelToken {
        CancelToken::Epoch {
            counter: Arc::clone(&self.counter),
            expected,
        }
    }

    /// Mint a [`CancelToken`] valid for the current epoch.
    #[inline]
    pub fn token_current(&self) -> CancelToken {
        self.token_for(self.current())
    }
}

/// Dispatch tuning options for [`super::WorkScheduler::par_for_each_with_options`] and
/// [`super::WorkScheduler::par_map_indexed_cancellable`].
#[derive(Clone, Debug)]
pub struct DispatchOptions {
    /// Queue priority for this dispatch.
    pub priority: JobPriority,
    /// Cancellation signal. A missing signal inherits ambient cancellation.
    pub cancel: CancelToken,
    /// Estimated work per item in microseconds (guides policy-gated E-core assistance).
    pub est_task_us: u64,
    /// Work-stealing grain size (`1` for coarse/skewed tasks; larger for tiny <1us items).
    pub grain: usize,
    /// Minimum per-worker scratch requirement ensured on [`TaskContext::stack`].
    pub scratch_req: StackReq,
    /// Optional lane cap (`None` uses full eligible pool; `Some(1)` forces serial inline).
    pub max_lanes: Option<usize>,
    /// Explicitly prohibit `Efficiency` cores even on `Batch` priority.
    pub fast_cores_only: bool,
    /// Cache/NUMA locality placement policy enforced across worker wakeup and stealing.
    pub locality: LocalityPolicy,
}

impl Default for DispatchOptions {
    fn default() -> Self {
        Self {
            priority: JobPriority::Batch,
            cancel: CancelToken::None,
            est_task_us: 0,
            grain: 1,
            scratch_req: StackReq::EMPTY,
            max_lanes: None,
            fast_cores_only: false,
            locality: LocalityPolicy::Auto,
        }
    }
}

impl DispatchOptions {
    /// Build a high-priority dispatch restricted to fast cores.
    pub fn interactive() -> Self {
        Self {
            priority: JobPriority::Interactive,
            fast_cores_only: true,
            ..Self::default()
        }
    }

    /// Build a throughput dispatch with an estimated duration per item in microseconds.
    pub fn batch(est_task_us: u64) -> Self {
        Self {
            priority: JobPriority::Batch,
            est_task_us,
            ..Self::default()
        }
    }

    /// Set the cooperative cancellation signal for this dispatch.
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    /// Set how many items to claim at once, with a minimum of one.
    pub fn with_grain(mut self, grain: usize) -> Self {
        self.grain = grain.max(1);
        self
    }

    /// Request per-worker scratch. The scheduler grows worker arenas as needed,
    /// which can allocate on the first job that requires more space.
    pub fn with_scratch(mut self, req: StackReq) -> Self {
        self.scratch_req = req;
        self
    }

    /// Cap concurrent lanes, including the driver. Zero and one both run inline.
    pub fn with_max_lanes(mut self, max_lanes: usize) -> Self {
        self.max_lanes = Some(max_lanes.max(1));
        self
    }

    /// Exclude efficiency workers from this dispatch.
    pub fn fast_only(mut self) -> Self {
        self.fast_cores_only = true;
        self
    }

    /// Enforce a cache/NUMA locality placement policy across worker wakeups and stealing.
    pub fn with_locality(mut self, locality: LocalityPolicy) -> Self {
        self.locality = locality;
        self
    }

    /// Build fast-tier dispatch options inheriting the current thread's ambient priority
    /// (defaulting to [`JobPriority::Batch`]) and ambient [`CancelToken`].
    pub fn from_ambient_fast() -> Self {
        let priority = current_ambient_priority().unwrap_or(JobPriority::Batch);
        let cancel = current_ambient_cancel();
        Self {
            priority,
            cancel,
            fast_cores_only: true,
            ..Self::default()
        }
    }

    /// Build batch dispatch options inheriting the calling thread's ambient priority & cancel
    /// token: runs on `Lane 0 Interactive` (`fast_cores_only`) if ambient priority is `Interactive`,
    /// otherwise `Lane 1 Batch` with `est_task_us`.
    pub fn from_ambient_batch(est_task_us: u64) -> Self {
        if current_ambient_priority() == Some(JobPriority::Interactive) {
            Self::interactive().with_cancel(current_ambient_cancel())
        } else {
            Self::batch(est_task_us).with_cancel(current_ambient_cancel())
        }
    }
}

/// Per-task execution context passed to every parallel worker invocation.
pub struct TaskContext<'a> {
    /// Worker's persistent 128-byte-aligned scratch stack (`0` allocations in steady state).
    pub stack: &'a mut MemStack,
    /// Stable worker lane identifier (`0` for driver lane, `1..=fast_bg` for `FastPool`,
    /// `fast_lanes..` for `ThroughputPool`).
    pub lane_id: usize,
    /// True if running on the calling thread or a `FastPool` (`Super`/`Performance`) worker.
    pub is_fast_core: bool,
    pub(super) cancel: &'a CancelToken,
}

impl<'a> TaskContext<'a> {
    /// Check whether this task should stop early (either from its [`CancelToken`] or from an
    /// earlier sibling index error in a short-circuiting fallible dispatch).
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled() || is_scoped_abort_active()
    }

    /// Borrow the job’s signal for nested cancellation checks.
    #[inline]
    pub fn cancel_token(&self) -> &CancelToken {
        self.cancel
    }
}

/// Live atomic telemetry counters exposed by [`super::WorkScheduler::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStatsSnapshot {
    /// Items executed by fast workers or the calling thread.
    pub fast_tasks: u64,
    /// Items executed by efficiency workers.
    pub ecore_tasks: u64,
    /// Interactive dispatches accepted for execution.
    pub interactive_jobs: u64,
    /// Batch dispatches accepted for execution.
    pub batch_jobs: u64,
    /// Jobs that observed cancellation before or during dispatch.
    pub cancelled_jobs: u64,
    /// Recorded acquisitions of SME2 execution permits.
    pub sme2_permits_acquired: u64,
    /// Kernels sent to NEON while SME2 was unavailable.
    pub neon_spillovers: u64,
    /// Batched solves recorded by SME2 kernels.
    pub sme2_batched_solves: u64,
}

#[derive(Debug, Default)]
pub(super) struct SchedulerStats {
    pub(super) fast_tasks: CachePadded<AtomicU64>,
    pub(super) ecore_tasks: CachePadded<AtomicU64>,
    pub(super) interactive_jobs: CachePadded<AtomicU64>,
    pub(super) batch_jobs: CachePadded<AtomicU64>,
    pub(super) cancelled_jobs: CachePadded<AtomicU64>,
    pub(super) sme2_permits_acquired: CachePadded<AtomicU64>,
    pub(super) neon_spillovers: CachePadded<AtomicU64>,
    pub(super) sme2_batched_solves: CachePadded<AtomicU64>,
}

impl SchedulerStats {
    pub(super) fn snapshot(&self) -> SchedulerStatsSnapshot {
        SchedulerStatsSnapshot {
            fast_tasks: self.fast_tasks.load(Ordering::Relaxed),
            ecore_tasks: self.ecore_tasks.load(Ordering::Relaxed),
            interactive_jobs: self.interactive_jobs.load(Ordering::Relaxed),
            batch_jobs: self.batch_jobs.load(Ordering::Relaxed),
            cancelled_jobs: self.cancelled_jobs.load(Ordering::Relaxed),
            sme2_permits_acquired: self.sme2_permits_acquired.load(Ordering::Relaxed),
            neon_spillovers: self.neon_spillovers.load(Ordering::Relaxed),
            sme2_batched_solves: self.sme2_batched_solves.load(Ordering::Relaxed),
        }
    }
}

#[inline]
pub(super) fn alloc_aligned_arena(bytes: usize, min_align: usize) -> MemBuffer {
    let bytes = bytes.max(LANE_ALIGN);
    let mut align = min_align.max(LANE_ALIGN);

    if bytes >= crate::memory::HUGE_PAGE_THRESHOLD_BYTES {
        align = align.max(crate::memory::os_page_size());
    }

    let mut arena = MemBuffer::new(StackReq::new_aligned::<u8>(bytes, align));
    crate::memory::advise_arena_hugepages(&mut arena);
    arena
}

#[inline]
pub(super) fn ensure_arena_capacity(arena: &mut MemBuffer, req: StackReq) {
    if req.size_bytes() == 0 {
        return;
    }

    let max_prev_align = crate::memory::os_page_size().max(4096);
    let aligned_req =
        StackReq::new_aligned::<u8>(req.size_bytes(), req.align_bytes().max(LANE_ALIGN));
    let check = MemStack::new(arena);

    if !check.can_hold(aligned_req) {
        let prev_align = if arena.is_empty() {
            LANE_ALIGN
        } else {
            (1usize << arena.as_ptr().addr().trailing_zeros()).clamp(LANE_ALIGN, max_prev_align)
        };
        let grown = aligned_req.or(StackReq::new_aligned::<u8>(arena.len(), prev_align));
        *arena = alloc_aligned_arena(grown.size_bytes(), grown.align_bytes());
    }
}

enum ScopedAbortKind {
    IndexThreshold {
        first_err_idx: *const AtomicUsize,
        item_idx: Cell<usize>,
    },
    Flag(*const AtomicBool),
}

struct ScopedAbortFrame {
    kind: ScopedAbortKind,
    parent: *const ScopedAbortFrame,
}

thread_local! {
    static DRIVER_ARENA: RefCell<Vec<MemBuffer>> = const { RefCell::new(Vec::new()) };
    static PARALLEL_DEPTH: Cell<usize> = const { Cell::new(0) };
    static FISSION_BUDGET_LANES: Cell<usize> = const { Cell::new(0) };
    static THREAD_LANE_CAP: Cell<usize> = const { Cell::new(0) };
    static THREAD_AMBIENT_PRIORITY: Cell<Option<JobPriority>> = const { Cell::new(None) };
    static THREAD_AMBIENT_CANCEL: RefCell<CancelToken> = const { RefCell::new(CancelToken::None) };
    static ACTIVE_SCOPED_ABORT: Cell<*const ScopedAbortFrame> = const { Cell::new(std::ptr::null()) };
}

#[inline]
pub(super) fn has_active_scoped_abort() -> bool {
    !ACTIVE_SCOPED_ABORT.get().is_null()
}

/// Return the innermost active lock-free boolean abort flag on the calling thread, or null if none.
#[inline]
pub(super) fn current_scoped_abort_flag() -> *const AtomicBool {
    let mut cur = ACTIVE_SCOPED_ABORT.get();

    while !cur.is_null() {
        // SAFETY: `ACTIVE_SCOPED_ABORT` only links immutable stack frames unlinked via RAII before
        // their stack frames exit.
        let frame = unsafe { &*cur };

        if let ScopedAbortKind::Flag(flag) = frame.kind {
            return flag;
        }

        cur = frame.parent;
    }

    std::ptr::null()
}

#[inline]
pub(super) fn is_scoped_abort_active() -> bool {
    let mut cur = ACTIVE_SCOPED_ABORT.get();

    while !cur.is_null() {
        // SAFETY: `ACTIVE_SCOPED_ABORT` only links immutable stack frames created by
        // `with_scoped_abort`, `with_scoped_abort_chunk`, or `with_scoped_abort_flag`, each
        // unlinked via RAII before its stack frame exits.
        let frame = unsafe { &*cur };

        match &frame.kind {
            ScopedAbortKind::IndexThreshold {
                first_err_idx,
                item_idx,
            } => {
                // SAFETY: `first_err_idx` outlives this stack frame.
                let err_idx = unsafe { &**first_err_idx }.load(Ordering::Acquire);
                if item_idx.get() >= err_idx {
                    return true;
                }
            }
            ScopedAbortKind::Flag(flag) => {
                // SAFETY: `flag` outlives this stack frame.
                if unsafe { &**flag }.load(Ordering::Acquire) {
                    return true;
                }
            }
        }

        cur = frame.parent;
    }

    false
}

/// Install a zero-allocation stack abort frame marking `item_idx` as cooperatively cancelled
/// as soon as `first_err_idx` drops to `<= item_idx`.
#[inline]
pub(super) fn with_scoped_abort<R>(
    first_err_idx: &AtomicUsize,
    item_idx: usize,
    f: impl FnOnce() -> R,
) -> R {
    with_scoped_abort_chunk(first_err_idx, |cursor| {
        cursor.set(item_idx);
        f()
    })
}

/// Install a zero-allocation stack abort frame once per claimed range chunk, allowing the inner
/// item loop to advance the active index with a single stack `Cell::set` (zero TLS traffic).
#[inline]
pub(super) fn with_scoped_abort_chunk<R>(
    first_err_idx: &AtomicUsize,
    f: impl FnOnce(&Cell<usize>) -> R,
) -> R {
    let parent = ACTIVE_SCOPED_ABORT.get();
    let frame = ScopedAbortFrame {
        kind: ScopedAbortKind::IndexThreshold {
            first_err_idx: first_err_idx as *const AtomicUsize,
            item_idx: Cell::new(0),
        },
        parent,
    };

    struct Restore(*const ScopedAbortFrame);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_SCOPED_ABORT.set(self.0);
        }
    }

    let _restore = Restore(parent);
    ACTIVE_SCOPED_ABORT.set(&frame);

    let ScopedAbortKind::IndexThreshold { ref item_idx, .. } = frame.kind else {
        unreachable!();
    };

    f(item_idx)
}

/// Install a zero-allocation stack abort frame backed by a shared lock-free [`AtomicBool`],
/// making [`TaskContext::is_cancelled`] and [`is_ambient_cancelled`] observe `flag == true` in a
/// single atomic `Acquire` load with zero heap allocations.
#[inline]
pub(super) fn with_scoped_abort_flag<R>(flag: &AtomicBool, f: impl FnOnce() -> R) -> R {
    let parent = ACTIVE_SCOPED_ABORT.get();
    let frame = ScopedAbortFrame {
        kind: ScopedAbortKind::Flag(flag as *const AtomicBool),
        parent,
    };

    struct Restore(*const ScopedAbortFrame);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_SCOPED_ABORT.set(self.0);
        }
    }

    let _restore = Restore(parent);
    ACTIVE_SCOPED_ABORT.set(&frame);
    f()
}

pub(super) fn prewarm_driver_arena_tls(base_bytes: usize, align: usize) {
    DRIVER_ARENA.with(|cell| {
        let mut vec = cell.borrow_mut();
        let req = StackReq::new_aligned::<u8>(base_bytes, align);
        match vec.last_mut() {
            Some(buf) => ensure_arena_capacity(buf, req),
            None => vec.push(alloc_aligned_arena(base_bytes, align)),
        }
    });
}

pub(super) fn with_driver_arena<R>(
    min_alloc_bytes: usize,
    req: StackReq,
    f: impl FnOnce(&mut MemBuffer) -> R,
) -> R {
    // Fission already has caller-owned storage. Even reading DRIVER_ARENA
    // can allocate to register its thread-local destructor on first use.
    if min_alloc_bytes == 0 && req.size_bytes() == 0 {
        let align = req.align_bytes().max(LANE_ALIGN);
        return f(&mut MemBuffer::new(StackReq::new_aligned::<u8>(0, align)));
    }

    let popped = DRIVER_ARENA.with(|cell| cell.borrow_mut().pop());
    let arena = match popped {
        Some(mut buf) => {
            ensure_arena_capacity(&mut buf, req);
            buf
        }
        None => {
            let bytes = min_alloc_bytes.max(req.size_bytes()).max(LANE_ALIGN);
            let align = req.align_bytes().max(LANE_ALIGN);
            alloc_aligned_arena(bytes, align)
        }
    };
    struct ReturnGuard {
        buf: Option<MemBuffer>,
    }
    impl Drop for ReturnGuard {
        fn drop(&mut self) {
            if let Some(b) = self.buf.take() {
                DRIVER_ARENA.with(|cell| cell.borrow_mut().push(b));
            }
        }
    }
    let mut guard = ReturnGuard { buf: Some(arena) };
    f(guard.buf.as_mut().expect("active driver arena"))
}

pub(super) struct AmbientContextGuard {
    prev_priority: Option<JobPriority>,
    prev_cancel: Option<CancelToken>,
    prev_lane_cap: Option<usize>,
    restore_exec_ctx: bool,
    prev_exec_ctx: Option<Arc<super::exec_ctx::ExecutionContext>>,
}

impl AmbientContextGuard {
    #[inline]
    pub(super) fn install(priority: JobPriority, cancel: CancelToken) -> Self {
        let prev_priority = THREAD_AMBIENT_PRIORITY.with(|p| p.replace(Some(priority)));
        let prev_cancel = THREAD_AMBIENT_CANCEL.with(|c| c.replace(cancel));

        Self {
            prev_priority,
            prev_cancel: Some(prev_cancel),
            prev_lane_cap: None,
            restore_exec_ctx: false,
            prev_exec_ctx: None,
        }
    }

    #[inline]
    pub(super) fn install_with_exec_ctx(
        priority: JobPriority,
        cancel: CancelToken,
        exec_ctx: Option<Arc<super::exec_ctx::ExecutionContext>>,
    ) -> Self {
        let prev_priority = THREAD_AMBIENT_PRIORITY.with(|p| p.replace(Some(priority)));
        let prev_cancel = THREAD_AMBIENT_CANCEL.with(|c| c.replace(cancel));

        let prev_lane_cap = exec_ctx
            .as_ref()
            .and_then(|ctx| ctx.lane_cap())
            .map(narrow_thread_lane_cap);

        let prev_exec_ctx = super::exec_ctx::replace_thread_exec_context(exec_ctx);

        Self {
            prev_priority,
            prev_cancel: Some(prev_cancel),
            prev_lane_cap,
            restore_exec_ctx: true,
            prev_exec_ctx,
        }
    }
}

impl Drop for AmbientContextGuard {
    fn drop(&mut self) {
        if self.restore_exec_ctx {
            let _ = super::exec_ctx::replace_thread_exec_context(self.prev_exec_ctx.take());
        }

        if let Some(old_cap) = self.prev_lane_cap.take() {
            restore_thread_lane_cap(old_cap);
        }

        THREAD_AMBIENT_PRIORITY.with(|p| p.set(self.prev_priority));

        if let Some(tok) = self.prev_cancel.take() {
            THREAD_AMBIENT_CANCEL.with(|c| *c.borrow_mut() = tok);
        }
    }
}

#[inline]
pub(super) fn replace_ambient_priority(priority: Option<JobPriority>) -> Option<JobPriority> {
    THREAD_AMBIENT_PRIORITY.with(|p| p.replace(priority))
}

#[inline]
pub(super) fn replace_ambient_cancel(cancel: CancelToken) -> CancelToken {
    THREAD_AMBIENT_CANCEL.with(|c| c.replace(cancel))
}

#[inline]
pub(super) fn narrow_thread_lane_cap(cap: usize) -> usize {
    let clamped = cap.max(1);

    THREAD_LANE_CAP.with(|c| {
        let old = c.get();
        let next = if old > 0 { old.min(clamped) } else { clamped };
        c.set(next);
        old
    })
}

#[inline]
pub(super) fn restore_thread_lane_cap(prev: usize) {
    THREAD_LANE_CAP.with(|c| c.set(prev));
}

/// Touch thread-local cancel and execution-context storage eagerly during worker/scheduler setup
/// so steady-state zero-allocation dispatches never pay first-touch TLS registration.
#[inline]
pub(super) fn touch_ambient_tls() {
    let _ = THREAD_AMBIENT_CANCEL.with(|c| c.borrow().is_cancelled());
    super::exec_ctx::touch_exec_context_tls();
}

#[inline]
pub(crate) fn current_fission_budget() -> usize {
    FISSION_BUDGET_LANES.with(Cell::get)
}

/// Active lane budget for the calling thread when inside a nested [`super::WorkScheduler`]
/// parallel scope (`None` at top level, `Some(k)` with `k >= 1` inside a parallel callback).
#[inline]
pub fn current_nested_lane_budget() -> Option<usize> {
    if is_in_parallel_scope() {
        Some(current_fission_budget().max(1))
    } else {
        None
    }
}

pub(crate) fn with_fission_budget<R>(lanes: usize, f: impl FnOnce() -> R) -> R {
    let prev = FISSION_BUDGET_LANES.with(|c| c.replace(lanes));
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            FISSION_BUDGET_LANES.with(|c| c.set(self.0));
        }
    }
    let _guard = Restore(prev);
    f()
}

pub(super) struct ParallelDepthGuard;

impl ParallelDepthGuard {
    #[inline]
    pub(super) fn enter() -> Self {
        PARALLEL_DEPTH.with(|d| d.set(d.get() + 1));
        Self
    }
}

impl Drop for ParallelDepthGuard {
    #[inline]
    fn drop(&mut self) {
        PARALLEL_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Returns `true` when the calling thread is already executing inside an active
/// [`super::WorkScheduler`] parallel scope (preventing nested oversubscription).
#[inline]
pub fn is_in_parallel_scope() -> bool {
    PARALLEL_DEPTH.with(|d| d.get() > 0)
}

static GLOBAL_LANE_CAP: AtomicUsize = AtomicUsize::new(0);

/// Configure a process-wide maximum lane cap for [`super::WorkScheduler`] (`None` or `Some(0)` clears it).
#[inline]
pub fn set_global_lane_cap(max_lanes: Option<usize>) {
    GLOBAL_LANE_CAP.store(max_lanes.unwrap_or(0), Ordering::Relaxed);
}

/// Read the active process-wide lane cap set via [`set_global_lane_cap`] (`None` if uncapped).
#[inline]
pub fn global_lane_cap() -> Option<usize> {
    match GLOBAL_LANE_CAP.load(Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// Returns the active lane cap for the calling thread, honoring thread-local [`with_lane_cap`]
/// (which overrides or narrows) and process-wide [`set_global_lane_cap`].
#[inline]
pub fn current_lane_cap() -> Option<usize> {
    let tls = THREAD_LANE_CAP.with(|c| c.get());
    if tls > 0 {
        Some(tls)
    } else {
        global_lane_cap()
    }
}

/// Temporarily cap the maximum number of lanes used by [`super::WorkScheduler`] on this thread.
///
/// Passing `max_lanes = 1` forces strictly sequential inline execution.
pub fn with_lane_cap<R>(max_lanes: usize, f: impl FnOnce() -> R) -> R {
    let cap = max_lanes.max(1);
    let prev = THREAD_LANE_CAP.with(|c| {
        let old = c.get();
        c.set(cap);
        old
    });
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_LANE_CAP.with(|c| c.set(self.0));
        }
    }
    let _guard = Restore(prev);
    f()
}

/// Shorthand for `with_lane_cap(1, f)`, forcing all inner [`super::WorkScheduler`] dispatches on
/// this thread to run inline sequentially.
#[inline]
pub fn with_serial_scope<R>(f: impl FnOnce() -> R) -> R {
    with_lane_cap(1, f)
}

/// Returns the ambient [`JobPriority`] installed on this thread via [`with_ambient_context`].
#[inline]
pub fn current_ambient_priority() -> Option<JobPriority> {
    THREAD_AMBIENT_PRIORITY.with(|p| p.get())
}

/// Returns a clone of the ambient [`CancelToken`] installed on this thread via [`with_ambient_context`].
#[inline]
pub fn current_ambient_cancel() -> CancelToken {
    THREAD_AMBIENT_CANCEL.with(|c| c.borrow().clone())
}

/// Fast lock-free check whether the calling thread's ambient [`CancelToken`] (or enclosing
/// short-circuiting fallible dispatch) has been triggered.
#[inline]
pub fn is_ambient_cancelled() -> bool {
    is_scoped_abort_active() || THREAD_AMBIENT_CANCEL.with(|c| c.borrow().is_cancelled())
}

/// Execute `f` with an ambient [`JobPriority`] and [`CancelToken`] inherited by inner solver
/// dispatches.
pub fn with_ambient_context<R>(
    priority: JobPriority,
    cancel: CancelToken,
    f: impl FnOnce() -> R,
) -> R {
    let prev_prio = THREAD_AMBIENT_PRIORITY.with(|p| {
        let old = p.get();
        p.set(Some(priority));
        old
    });
    let prev_cancel = THREAD_AMBIENT_CANCEL.with(|c| c.replace(cancel));
    struct Restore(Option<JobPriority>, Option<CancelToken>);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_AMBIENT_PRIORITY.with(|p| p.set(self.0));
            if let Some(tok) = self.1.take() {
                THREAD_AMBIENT_CANCEL.with(|c| *c.borrow_mut() = tok);
            }
        }
    }
    let _guard = Restore(prev_prio, Some(prev_cancel));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::WorkScheduler;
    use crate::scheduler::tests::test_policy;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn with_lane_cap_forces_serial_and_restores_on_exit() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        assert_eq!(scheduler.effective_fast_lanes(), 4);
        let lanes_seen = with_lane_cap(1, || {
            assert_eq!(scheduler.effective_fast_lanes(), 1);
            assert!(scheduler.fast_executor().is_seq());
            let mut data = vec![0usize; 64];
            let max_lane = AtomicUsize::new(0);
            scheduler
                .par_chunks_mut(
                    &mut data,
                    4,
                    DispatchOptions::interactive(),
                    |base, chunk, ctx| {
                        max_lane.fetch_max(ctx.lane_id, Ordering::Relaxed);
                        for (k, v) in chunk.iter_mut().enumerate() {
                            *v = base + k;
                        }
                    },
                )
                .unwrap();
            assert_eq!(data, (0..64).collect::<Vec<_>>());
            max_lane.load(Ordering::Relaxed)
        });
        assert_eq!(
            lanes_seen, 0,
            "with_lane_cap(1) must execute strictly on driver lane 0"
        );
        assert_eq!(scheduler.effective_fast_lanes(), 4);
    }

    #[test]
    fn cancel_token_aborts_inflight_job_within_one_task_boundary() {
        let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(4, 0)));
        let epoch = GenerationEpoch::new();
        let e1 = epoch.advance();
        let token = epoch.token_for(e1);
        let executed = Arc::new(AtomicUsize::new(0));

        let ex_clone = Arc::clone(&executed);
        let ep_clone = epoch.clone();
        let res = scheduler.par_map_indexed_cancellable(
            200,
            DispatchOptions::interactive().with_cancel(token),
            move |i, ctx| {
                let count = ex_clone.fetch_add(1, Ordering::AcqRel);
                if count >= 4 {
                    ep_clone.advance();
                }
                let t = Instant::now();
                while t.elapsed() < Duration::from_micros(200) && !ctx.is_cancelled() {
                    std::hint::spin_loop();
                }
                i * 2
            },
        );
        assert_eq!(res, Err(Cancelled));
        let ran = executed.load(Ordering::Acquire);
        assert!(
            ran < 32,
            "CancelToken should abort promptly within ~1 task boundary per lane, but ran {ran}/200 items"
        );
    }

    #[test]
    fn par_try_map_indexed_honors_pre_and_midflight_ambient_cancellation() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let epoch = GenerationEpoch::new();
        let stale = epoch.token_for(1);
        epoch.set(2);

        let pre_runs = AtomicUsize::new(0);
        let res: Result<Vec<usize>, &'static str> =
            with_ambient_context(JobPriority::Batch, stale, || {
                scheduler.par_try_map_indexed(
                    16,
                    DispatchOptions::from_ambient_batch(10_000)
                        .fast_only()
                        .with_grain(1),
                    |i, ctx| {
                        pre_runs.fetch_add(1, Ordering::Relaxed);
                        assert!(ctx.is_cancelled());
                        assert!(is_ambient_cancelled());
                        if ctx.is_cancelled() {
                            return Err("cancelled");
                        }
                        Ok(i)
                    },
                )
            });
        assert_eq!(res, Err("cancelled"));
        assert_eq!(pre_runs.load(Ordering::Relaxed), 1);

        let live_epoch = GenerationEpoch::new();
        let live_tok = live_epoch.token_for(1);
        live_epoch.set(1);
        let worker_saw_ambient_cancel = AtomicBool::new(false);
        let res2: Result<Vec<usize>, &'static str> =
            with_ambient_context(JobPriority::Batch, live_tok, || {
                scheduler.par_try_map_indexed(
                    64,
                    DispatchOptions::from_ambient_batch(10_000)
                        .fast_only()
                        .with_grain(1),
                    |i, ctx| {
                        if i == 3 {
                            live_epoch.set(2);
                        }
                        if ctx.is_cancelled() || is_ambient_cancelled() {
                            assert!(ctx.is_cancelled() && is_ambient_cancelled());
                            worker_saw_ambient_cancel.store(true, Ordering::Relaxed);
                            return Err("midflight_cancelled");
                        }
                        thread::sleep(Duration::from_millis(1));
                        Ok(i)
                    },
                )
            });
        assert_eq!(res2, Err("midflight_cancelled"));
        assert!(worker_saw_ambient_cancel.load(Ordering::Relaxed));
    }
}
