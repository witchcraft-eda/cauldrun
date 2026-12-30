//! Scoped heterogeneous parallel tasks ([`Scope`]) backed by per-lane lock-free Chase–Lev
//! work-stealing deques, supporting borrowing non-`'static` stack references across
//! [`WorkScheduler`] persistent workers with automatic priority/cancellation inheritance and
//! panic-safe join-before-unwind guarantees.
#![deny(unsafe_op_in_unsafe_fn)]

use super::WorkScheduler;
use super::autotune::LocalityPolicy;
use super::context::{
    CachePadded, CancelToken, DispatchOptions, JobPriority, TaskContext, current_ambient_cancel,
    current_fission_budget, current_lane_cap, current_scoped_abort_flag, is_in_parallel_scope,
    with_ambient_context, with_driver_arena,
};
use super::deque::{EPOCH_ONE, EPOCH_SHIFT, JobPayload, JobSlot, SLOT_ACTIVE, SlotGuard};
use super::exec_ctx::{
    ExecutionContext, current_execution_context, is_current_exec_context_ptr,
    with_execution_context,
};
use super::worker::{
    CurrentSchedulerGuard, SchedulerCore, current_thread_lane_for, current_worker_lane_for,
};
use cauldrun_core::MemStack;
use std::any::Any;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicPtr, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

/// Spin limit for the scope driver thread before parking on `driver_waiter`.
const SCOPE_DRIVER_SPIN_LIMIT: u32 = 4096;

/// Initial capacity (power of two) of a lazily allocated per-lane Chase–Lev ring buffer.
const INITIAL_DEQUE_CAP: usize = 64;

#[repr(C)]
struct TaskHeader {
    run: unsafe fn(*mut TaskHeader, &mut TaskContext<'_>),
    drop_only: unsafe fn(*mut TaskHeader),
}

#[repr(C)]
struct TaskNode<F> {
    header: TaskHeader,
    exec_ctx: Option<Arc<ExecutionContext>>,
    func: Option<F>,
}

unsafe fn run_task_node<F>(raw: *mut TaskHeader, ctx: &mut TaskContext<'_>)
where
    F: FnOnce(&mut TaskContext<'_>),
{
    // SAFETY: `raw` was produced by `Box::into_raw(Box::new(TaskNode<F>))` with `header` at offset 0.
    let mut node = unsafe { Box::from_raw(raw.cast::<TaskNode<F>>()) };
    let exec_ctx = node.exec_ctx.take();
    let func = node.func.take();
    drop(node);

    let Some(f) = func else {
        return;
    };

    if let Some(ref task_ctx) = exec_ctx
        && !is_current_exec_context_ptr(task_ctx)
    {
        with_execution_context(task_ctx, || {
            let mut sub_ctx = TaskContext {
                stack: ctx.stack,
                lane_id: ctx.lane_id,
                is_fast_core: ctx.is_fast_core,
                cancel: task_ctx.cancel_token(),
            };
            f(&mut sub_ctx);
        });
    } else {
        f(ctx);
    }
}

unsafe fn drop_task_node<F>(raw: *mut TaskHeader) {
    // SAFETY: `raw` was produced by `Box::into_raw(Box::new(TaskNode<F>))` and has not been run.
    unsafe {
        drop(Box::from_raw(raw.cast::<TaskNode<F>>()));
    }
}

#[inline]
fn box_scope_task<'scope, F>(f: F, exec_ctx: Option<Arc<ExecutionContext>>) -> *mut TaskHeader
where
    F: FnOnce(&mut TaskContext<'_>) + Send + 'scope,
{
    let node = Box::new(TaskNode {
        header: TaskHeader {
            run: run_task_node::<F>,
            drop_only: drop_task_node::<F>,
        },
        exec_ctx,
        func: Some(f),
    });

    Box::into_raw(node).cast::<TaskHeader>()
}

#[inline]
unsafe fn execute_raw_task(raw: *mut TaskHeader, ctx: &mut TaskContext<'_>) {
    // SAFETY: Caller has exclusive ownership of `raw` and `'scope` is still live.
    let run_fn = unsafe { (*raw).run };
    // SAFETY: `run_fn` consumes and frees `raw` before invoking the closure.
    unsafe { run_fn(raw, ctx) };
}

#[inline]
unsafe fn drop_raw_task(raw: *mut TaskHeader) {
    // SAFETY: Caller has exclusive ownership of unexecuted `raw`.
    let drop_fn = unsafe { (*raw).drop_only };
    // SAFETY: `drop_fn` drops the unexecuted closure and frees `raw`.
    unsafe { drop_fn(raw) };
}

struct RingBuf {
    slots: Box<[AtomicPtr<TaskHeader>]>,
    mask: usize,
}

impl RingBuf {
    fn new(cap: usize) -> Box<Self> {
        debug_assert!(cap.is_power_of_two() && cap >= 2);
        let slots = (0..cap)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Box::new(Self {
            slots,
            mask: cap - 1,
        })
    }

    #[inline]
    fn cap(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn write(&self, index: isize, task: *mut TaskHeader) {
        self.slots[(index as usize) & self.mask].store(task, Ordering::Relaxed);
    }

    #[inline]
    fn read(&self, index: isize) -> *mut TaskHeader {
        self.slots[(index as usize) & self.mask].load(Ordering::Relaxed)
    }
}

enum Steal {
    Empty,
    Retry,
    Success(*mut TaskHeader),
}

/// Lock-free single-owner / multi-thief Chase–Lev work-stealing deque (Lê et al., POPL 2013)
/// storing thin `AtomicPtr<TaskHeader>` task pointers so speculative thief loads are strictly
/// atomic and 100% data-race-free under Miri and TSan.
///
/// Old ring buffers retired during `grow` remain alive in `retired` until `Drop` (which runs only
/// after `SlotGuard` joins all worker threads to `in_flight == 0`), avoiding hazard pointers or
/// epoch GC overhead.
#[repr(align(128))]
struct ChaseLevDeque {
    top: CachePadded<AtomicIsize>,
    bottom: CachePadded<AtomicIsize>,
    buffer: AtomicPtr<RingBuf>,
    // `Box<RingBuf>` preserves stable heap addresses for concurrent thieves even when `Vec` grows.
    #[allow(clippy::vec_box)]
    retired: UnsafeCell<Vec<Box<RingBuf>>>,
}

// SAFETY: `top`, `bottom`, and `buffer` are atomically synchronized; `push`, `pop`, and `retired`
// are accessed exclusively by the single owning lane thread, and `Drop` runs only after all
// workers have joined (`in_flight == 0`).
unsafe impl Send for ChaseLevDeque {}
unsafe impl Sync for ChaseLevDeque {}

impl ChaseLevDeque {
    fn new() -> Self {
        Self {
            top: CachePadded::new(AtomicIsize::new(0)),
            bottom: CachePadded::new(AtomicIsize::new(0)),
            buffer: AtomicPtr::new(std::ptr::null_mut()),
            retired: UnsafeCell::new(Vec::new()),
        }
    }

    /// Push a task onto the bottom of this deque.
    ///
    /// # Safety
    /// Must only be called by the single thread owning this lane's deque.
    unsafe fn push(&self, task: *mut TaskHeader) {
        let b = self.bottom.load(Ordering::Relaxed);
        let t = self.top.load(Ordering::Acquire);
        let mut buf_ptr = self.buffer.load(Ordering::Relaxed);

        if buf_ptr.is_null() {
            let initial = RingBuf::new(INITIAL_DEQUE_CAP);
            buf_ptr = Box::into_raw(initial);
            self.buffer.store(buf_ptr, Ordering::Release);
        } else {
            // SAFETY: `buf_ptr` is non-null and remains alive until `ChaseLevDeque::drop`.
            let cur_cap = unsafe { (*buf_ptr).cap() } as isize;
            if b.wrapping_sub(t) >= cur_cap {
                // SAFETY: Single-owner thread exclusively grows `self.buffer` and appends to `retired`.
                buf_ptr = unsafe { self.grow(buf_ptr, b, t) };
            }
        }

        // SAFETY: `buf_ptr` is valid and has free slot `b`.
        unsafe { (*buf_ptr).write(b, task) };
        self.bottom.store(b.wrapping_add(1), Ordering::Release);
    }

    unsafe fn grow(&self, old_ptr: *mut RingBuf, b: isize, t: isize) -> *mut RingBuf {
        // SAFETY: `old_ptr` is the live current buffer owned exclusively by the owner thread.
        let old_ref = unsafe { &*old_ptr };
        let new_cap = old_ref.cap().checked_mul(2).expect("scope deque overflow");
        let new_buf = RingBuf::new(new_cap);

        let mut i = t;
        while i != b {
            new_buf.write(i, old_ref.read(i));
            i = i.wrapping_add(1);
        }

        let new_ptr = Box::into_raw(new_buf);
        self.buffer.store(new_ptr, Ordering::Release);

        // SAFETY: Only the single owner thread mutates `retired`, keeping `old_ptr` alive for any
        // concurrent thief until `ScopeState` drops after all workers join.
        unsafe {
            (*self.retired.get()).push(Box::from_raw(old_ptr));
        }

        new_ptr
    }

    /// Pop the most recently pushed task (LIFO) from this deque.
    ///
    /// # Safety
    /// Must only be called by the single thread owning this lane's deque.
    unsafe fn pop(&self) -> Option<*mut TaskHeader> {
        let buf_ptr = self.buffer.load(Ordering::Relaxed);
        if buf_ptr.is_null() {
            return None;
        }

        let b = self.bottom.load(Ordering::Relaxed).wrapping_sub(1);
        // C++20/Rust release-sequence rule: `Release` ensures any thief whose `bottom.load(Acquire)`
        // observes this store still synchronizes-with all earlier `push` slot writes and `grow`s.
        self.bottom.store(b, Ordering::Release);
        fence(Ordering::SeqCst);
        let t = self.top.load(Ordering::Relaxed);

        if t <= b {
            // SAFETY: `buf_ptr` is live and `b` is a valid published slot.
            let task = unsafe { (*buf_ptr).read(b) };

            if t == b {
                if self
                    .top
                    .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                    .is_err()
                {
                    self.bottom.store(b.wrapping_add(1), Ordering::Release);
                    return None;
                }

                self.bottom.store(b.wrapping_add(1), Ordering::Release);
            }

            Some(task)
        } else {
            self.bottom.store(b.wrapping_add(1), Ordering::Release);
            None
        }
    }

    /// Steal the oldest pushed task (FIFO) from any thief thread.
    fn steal(&self) -> Steal {
        let t = self.top.load(Ordering::Acquire);
        fence(Ordering::SeqCst);
        let b = self.bottom.load(Ordering::Acquire);

        if t < b {
            let buf_ptr = self.buffer.load(Ordering::Acquire);
            if buf_ptr.is_null() {
                return Steal::Retry;
            }

            // SAFETY: `buf_ptr` stays alive until `ScopeState::drop` after all workers join, and
            // `read(t)` is an atomic pointer load (data-race-free even on concurrent overwrite).
            let task = unsafe { (*buf_ptr).read(t) };

            if self
                .top
                .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_err()
            {
                return Steal::Retry;
            }

            Steal::Success(task)
        } else {
            Steal::Empty
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        let t = self.top.load(Ordering::Acquire);
        let b = self.bottom.load(Ordering::Acquire);
        t >= b
    }
}

impl Drop for ChaseLevDeque {
    fn drop(&mut self) {
        let buf_ptr = *self.buffer.get_mut();
        if !buf_ptr.is_null() {
            let t = *self.top.get_mut();
            let b = *self.bottom.get_mut();

            // SAFETY: Exclusive `&mut self` proves no workers remain; drain unexecuted tasks.
            let buf = unsafe { Box::from_raw(buf_ptr) };
            let mut i = t;
            while i < b {
                let raw = buf.read(i);
                if !raw.is_null() {
                    // SAFETY: Unexecuted task still owned by this deque.
                    unsafe { drop_raw_task(raw) };
                }
                i = i.wrapping_add(1);
            }
        }

        // Retired buffers are dropped automatically by `Vec<Box<RingBuf>>`.
    }
}

/// Wrapper making `*mut TaskHeader` `Send` inside the rare foreign-thread fallback injector.
struct ForeignTask(*mut TaskHeader);

// SAFETY: `TaskHeader` encapsulates a `Send` closure whose `'scope` lifetime outlives `ScopeState`.
unsafe impl Send for ForeignTask {}

impl Drop for ForeignTask {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let ptr = self.0;
            self.0 = std::ptr::null_mut();
            // SAFETY: Unexecuted task dropped on scope teardown.
            unsafe { drop_raw_task(ptr) };
        }
    }
}

struct ScopeState {
    core: *const SchedulerCore,
    driver_thread_id: ThreadId,
    driver_lane_id: usize,
    deques: Box<[ChaseLevDeque]>,
    foreign_count: AtomicUsize,
    foreign_injector: Mutex<VecDeque<ForeignTask>>,
    remaining: AtomicUsize,
    effective_cancel: CancelToken,
    priority: JobPriority,
    exec_ctx: Option<Arc<ExecutionContext>>,
    abort_flag: *const AtomicBool,
    inline_panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `core` points to the live `SchedulerCore` for the lifetime of `ScopeState`; `abort_flag`
// points to an `AtomicBool` outliving the enclosing scope; all other fields are thread-safe or
// synchronized via `SlotGuard` join-before-drop.
unsafe impl Send for ScopeState {}
unsafe impl Sync for ScopeState {}

impl ScopeState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        core: &SchedulerCore,
        driver_thread_id: ThreadId,
        driver_lane_id: usize,
        num_lanes: usize,
        priority: JobPriority,
        effective_cancel: CancelToken,
        exec_ctx: Option<Arc<ExecutionContext>>,
        abort_flag: *const AtomicBool,
    ) -> Self {
        let deques = (0..num_lanes.max(1))
            .map(|_| ChaseLevDeque::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            core: std::ptr::from_ref(core),
            driver_thread_id,
            driver_lane_id,
            deques,
            foreign_count: AtomicUsize::new(0),
            foreign_injector: Mutex::new(VecDeque::new()),
            remaining: AtomicUsize::new(0),
            effective_cancel,
            priority,
            exec_ctx,
            abort_flag,
            inline_panic: Mutex::new(None),
        }
    }

    #[inline]
    fn owner_lane_for_current_thread(&self, core: &Arc<SchedulerCore>) -> Option<usize> {
        if thread::current().id() == self.driver_thread_id {
            return (self.driver_lane_id < self.deques.len()).then_some(self.driver_lane_id);
        }

        current_worker_lane_for(core)
            .map(|(lane, _)| lane)
            .filter(|&lane| lane > 0 && lane != self.driver_lane_id && lane < self.deques.len())
    }

    #[inline]
    fn push_task(&self, core: &Arc<SchedulerCore>, raw: *mut TaskHeader) {
        if let Some(lane) = self.owner_lane_for_current_thread(core) {
            // SAFETY: `owner_lane_for_current_thread` guarantees unique single-thread ownership
            // of `self.deques[lane]` (`driver_lane_id` exclusively by `driver_thread_id`, and
            // each worker `lane > 0` exclusively by its dedicated `worker_loop` OS thread).
            unsafe { self.deques[lane].push(raw) };
            return;
        }

        let mut guard = self
            .foreign_injector
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.push_back(ForeignTask(raw));
        self.foreign_count.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn pop_foreign(&self) -> Option<*mut TaskHeader> {
        if self.foreign_count.load(Ordering::Acquire) == 0 {
            return None;
        }

        let mut guard = self
            .foreign_injector
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut wrapped = guard.pop_front()?;
        self.foreign_count.fetch_sub(1, Ordering::Release);

        let raw = wrapped.0;
        wrapped.0 = std::ptr::null_mut();
        Some(raw)
    }

    fn take_task(&self, lane_id: usize) -> Option<*mut TaskHeader> {
        let num_deques = self.deques.len();

        // 1. Fast path: owner LIFO pop on our own cache-hot Chase–Lev deque.
        let is_owner = if thread::current().id() == self.driver_thread_id {
            lane_id == self.driver_lane_id && lane_id < num_deques
        } else {
            lane_id > 0 && lane_id != self.driver_lane_id && lane_id < num_deques
        };

        if is_owner {
            // SAFETY: Verified unique single-owner thread for `self.deques[lane_id]`.
            if let Some(task) = unsafe { self.deques[lane_id].pop() } {
                return Some(task);
            }
        }

        // 2. Foreign-thread injector fallback (single atomic load when empty).
        if let Some(task) = self.pop_foreign() {
            return Some(task);
        }

        // 3. Locality-ordered Chase–Lev FIFO work stealing across sibling lanes.
        // SAFETY: `self.core` points to the live `SchedulerCore` enclosing this scope.
        let core = unsafe { &*self.core };
        let my_domain = core.lane_domain_id(lane_id);

        for _attempt in 0..8 {
            let mut saw_retry = false;

            if core.fast_domains.len() > 1 && my_domain < core.fast_domains.len() {
                for &dom_idx in &core.fast_domains[my_domain].victim_domains[..] {
                    let dom = &core.fast_domains[dom_idx];
                    let v_end = dom.lane_end.min(num_deques);
                    let dom_len = v_end.saturating_sub(dom.lane_start);
                    if dom_len == 0 {
                        continue;
                    }

                    let start_off = lane_id % dom_len;
                    for step in 0..dom_len {
                        let v = dom.lane_start + ((start_off + step) % dom_len);
                        if is_owner && v == lane_id {
                            continue;
                        }

                        match self.deques[v].steal() {
                            Steal::Success(task) => return Some(task),
                            Steal::Retry => saw_retry = true,
                            Steal::Empty => {}
                        }
                    }
                }
            } else {
                let start_v = (lane_id + 1) % num_deques;
                for step in 0..num_deques {
                    let v = (start_v + step) % num_deques;
                    if is_owner && v == lane_id {
                        continue;
                    }

                    match self.deques[v].steal() {
                        Steal::Success(task) => return Some(task),
                        Steal::Retry => saw_retry = true,
                        Steal::Empty => {}
                    }
                }
            }

            if !saw_retry {
                break;
            }

            std::hint::spin_loop();
        }

        self.pop_foreign()
    }

    #[inline]
    fn has_pending_tasks(&self) -> bool {
        if self.foreign_count.load(Ordering::Acquire) > 0 {
            return true;
        }

        self.deques.iter().any(|d| !d.is_empty())
    }
}

struct RemainingGuard<'a>(&'a AtomicUsize);

impl Drop for RemainingGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Active parallel scope created by [`WorkScheduler::scope`] or
/// [`WorkScheduler::scope_with_options`].
///
/// Spawned tasks may borrow stack data outliving `'env` (`'env: 'scope`), inherit the scope's
/// [`JobPriority`] and [`CancelToken`], and may recursively call [`Scope::spawn`] on `&Scope`.
/// All spawned tasks are guaranteed to finish before [`WorkScheduler::scope`] returns or unwinds.
pub struct Scope<'scope, 'env: 'scope> {
    core: &'scope Arc<SchedulerCore>,
    state: &'scope ScopeState,
    slot: Option<&'scope JobSlot>,
    caller_domain: usize,
    min_waker: usize,
    allowed_domain: Option<usize>,
    allowed_numa: Option<usize>,
    scratch_req: cauldrun_core::StackReq,
    _scope: PhantomData<fn(&'scope ()) -> &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}

// SAFETY: Every field on `Scope` is a shared reference to `Sync` state or `Copy` metadata.
unsafe impl<'scope, 'env: 'scope> Sync for Scope<'scope, 'env> {}

impl<'scope, 'env: 'scope> Scope<'scope, 'env> {
    /// Queue a heterogeneous task borrowing `'env` stack data for parallel execution on
    /// [`WorkScheduler`]'s persistent worker pool via per-lane lock-free Chase–Lev deques.
    ///
    /// Tasks inherit the scope's [`JobPriority`] and [`CancelToken`] (accessible via both
    /// `ctx.is_cancelled()` and [`crate::is_ambient_cancelled`]). When the scope runs serially
    /// (e.g., under `with_lane_cap(1)` or slot saturation), the task executes inline immediately.
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce(&mut TaskContext<'_>) + Send + 'scope,
    {
        let task_exec_ctx = current_execution_context();

        if let Some(slot) = self.slot {
            if slot.stop.load(Ordering::Acquire) {
                return;
            }

            let raw = box_scope_task(f, task_exec_ctx);

            self.state.remaining.fetch_add(1, Ordering::AcqRel);
            self.state.push_task(self.core, raw);

            slot.published_items.fetch_add(1, Ordering::SeqCst);
            slot.exhausted.store(false, Ordering::SeqCst);

            self.core.wake_fast_workers_locality(
                self.caller_domain,
                self.min_waker,
                1,
                self.allowed_domain,
                self.allowed_numa,
            );
            slot.wake_driver_if_waiting();
            return;
        }

        // Inline serial fallback when `max_lanes <= 1` or all slots are saturated.
        let min_bytes = if is_in_parallel_scope() && self.scratch_req.size_bytes() == 0 {
            0
        } else {
            self.core.policy.worker_arena_bytes
        };

        let inherited_ctx = task_exec_ctx.or_else(|| self.state.exec_ctx.clone());

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let run_inline = |cancel: &CancelToken| {
                with_driver_arena(min_bytes, self.scratch_req, |arena| {
                    let mut ctx = TaskContext {
                        stack: MemStack::new(arena),
                        lane_id: 0,
                        is_fast_core: true,
                        cancel,
                    };
                    f(&mut ctx);
                    self.core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
                });
            };

            if let Some(ref ec) = inherited_ctx {
                with_execution_context(ec, || {
                    let cancel = if matches!(self.state.effective_cancel, CancelToken::None) {
                        ec.cancel_token()
                    } else {
                        &self.state.effective_cancel
                    };
                    run_inline(cancel);
                });
            } else {
                with_ambient_context(
                    self.state.priority,
                    self.state.effective_cancel.clone(),
                    || run_inline(&self.state.effective_cancel),
                );
            }
        }));

        if let Err(payload) = outcome {
            let mut guard = self
                .state
                .inline_panic
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.is_none() {
                *guard = Some(payload);
            }
        }
    }

    /// Priority lane inherited by tasks spawned in this scope.
    #[inline]
    pub fn priority(&self) -> JobPriority {
        self.state.priority
    }

    /// Borrow the cooperative [`CancelToken`] inherited by tasks in this scope.
    #[inline]
    pub fn cancel_token(&self) -> &CancelToken {
        &self.state.effective_cancel
    }

    /// Check whether this scope's [`CancelToken`] has been triggered.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.state.effective_cancel.is_cancelled()
    }
}

unsafe fn scope_trampoline(arg: *const (), _start: usize, _end: usize, ctx: &mut TaskContext<'_>) {
    // SAFETY: `arg` points to `ScopeState`, which lives until `SlotGuard` drains `in_flight == 0`.
    let state = unsafe { &*arg.cast::<ScopeState>() };

    let Some(task) = state.take_task(ctx.lane_id) else {
        return;
    };

    let _remaining_guard = RemainingGuard(&state.remaining);

    let mut sub_ctx = TaskContext {
        stack: ctx.stack,
        lane_id: ctx.lane_id,
        is_fast_core: ctx.is_fast_core,
        cancel: &state.effective_cancel,
    };

    if matches!(state.effective_cancel, CancelToken::None) {
        // SAFETY: `task` was exclusively claimed from a Chase–Lev deque or foreign injector.
        unsafe { execute_raw_task(task, &mut sub_ctx) };
    } else {
        with_ambient_context(state.priority, state.effective_cancel.clone(), || {
            // SAFETY: `task` was exclusively claimed from a Chase–Lev deque or foreign injector.
            unsafe { execute_raw_task(task, &mut sub_ctx) };
        });
    }
}

impl WorkScheduler {
    /// Execute heterogeneous scoped parallel tasks borrowing non-`'static` stack references.
    ///
    /// Inherits the calling thread's ambient [`JobPriority`] (defaulting to
    /// [`JobPriority::Batch`] on `FastPool`) and ambient [`CancelToken`]. All tasks spawned
    /// on [`Scope`] finish before `scope` returns or unwinds. If `f` or any spawned task panics,
    /// all running workers drain before the panic resumes on the calling thread.
    pub fn scope<'env, R>(
        &self,
        f: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
    ) -> R {
        self.scope_with_options(DispatchOptions::from_ambient_fast(), f)
    }

    /// Execute heterogeneous scoped parallel tasks with explicit [`DispatchOptions`].
    ///
    /// Spawned tasks run on this scheduler's persistent worker pool, respecting priority,
    /// cancellation inheritance, locality, lane caps, and nested lane budgets.
    pub fn scope_with_options<'env, R>(
        &self,
        mut opts: DispatchOptions,
        f: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
    ) -> R {
        let effective_cancel = if matches!(opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            opts.cancel.clone()
        };

        let fast_lanes = self.core.fast_lanes();
        let arbiter = self.core.arbiter();
        let batch_limits = (opts.priority == JobPriority::Batch)
            .then(|| arbiter.batch_dispatch_limits(&self.core.policy));
        let arbiter_leased_batch = batch_limits.is_some_and(|l| l.lease_active);
        let reserved_super = batch_limits.map_or(0, |l| l.reserved_super_lanes);
        let fast_limit = batch_limits.map_or(fast_lanes, |l| l.fast_lane_cap.min(fast_lanes));

        let mut max_lanes = opts.max_lanes.unwrap_or(usize::MAX).min(fast_limit);
        if let Some(limits) = batch_limits
            && let Some(cap) = limits.effective_lane_cap(true)
        {
            max_lanes = max_lanes.min(cap);
            arbiter.record_batch_lane_cap();
        }
        if let Some(cap) = current_lane_cap() {
            max_lanes = max_lanes.min(cap);
        }
        if is_in_parallel_scope() {
            max_lanes = max_lanes.min(current_fission_budget().max(1));
        }

        let (driver_lane_id, driver_is_fast) = current_thread_lane_for(&self.core);
        let caller_domain = self.core.lane_domain_id(driver_lane_id);

        let (allowed_domain, allowed_numa) = match opts.locality {
            LocalityPolicy::LocalDomain => (Some(caller_domain), None),
            LocalityPolicy::LocalNuma => {
                (None, Some(self.core.fast_domains[caller_domain].numa_node))
            }
            LocalityPolicy::Auto | LocalityPolicy::AllDomains => (None, None),
        };

        match opts.locality {
            LocalityPolicy::LocalDomain => {
                opts.fast_cores_only = true;
                max_lanes = max_lanes.min(self.core.domain_fast_lanes(caller_domain));
            }
            LocalityPolicy::LocalNuma => {
                opts.fast_cores_only = true;
                max_lanes = max_lanes.min(self.core.numa_fast_lanes(caller_domain));
            }
            LocalityPolicy::Auto | LocalityPolicy::AllDomains => {}
        }

        let exec_ctx = current_execution_context();
        let abort_flag = current_scoped_abort_flag();

        let state = ScopeState::new(
            &self.core,
            thread::current().id(),
            driver_lane_id,
            fast_lanes,
            opts.priority,
            effective_cancel.clone(),
            exec_ctx,
            abort_flag,
        );
        let min_waker = if arbiter_leased_batch {
            reserved_super
        } else {
            0
        };

        let acquired_slot = if max_lanes > 1 && !self.core.fast_wakers.is_empty() {
            self.core.acquire_slot(opts.priority)
        } else {
            None
        };

        let Some(slot_idx) = acquired_slot else {
            // Serial inline execution path (single lane or slot table full).
            let scope = Scope {
                core: &self.core,
                state: &state,
                slot: None,
                caller_domain,
                min_waker,
                allowed_domain,
                allowed_numa,
                scratch_req: opts.scratch_req,
                _scope: PhantomData,
                _env: PhantomData,
            };

            let body_res = with_ambient_context(opts.priority, effective_cancel, || {
                catch_unwind(AssertUnwindSafe(|| f(&scope)))
            });

            let inline_panic = state
                .inline_panic
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            return match (body_res, inline_panic) {
                (Err(p), _) | (Ok(_), Some(p)) => resume_unwind(p),
                (Ok(ret), None) => ret,
            };
        };

        match opts.priority {
            JobPriority::Interactive => {
                self.core
                    .stats
                    .interactive_jobs
                    .fetch_add(1, Ordering::Relaxed);
            }
            JobPriority::Batch => {
                self.core.stats.batch_jobs.fetch_add(1, Ordering::Relaxed);
            }
        }

        let slots = match opts.priority {
            JobPriority::Interactive => &self.core.interactive_slots[..],
            JobPriority::Batch => &self.core.batch_slots[..],
        };
        let slot = &slots[slot_idx];

        slot.use_range_deques.store(false, Ordering::Relaxed);
        slot.active_nonempty_lanes.store(0, Ordering::Relaxed);
        slot.next_item.store(0, Ordering::Relaxed);
        slot.published_items.store(0, Ordering::Relaxed);
        slot.exhausted.store(true, Ordering::Relaxed);
        slot.stop.store(false, Ordering::Relaxed);
        slot.was_cancelled.store(false, Ordering::Relaxed);
        slot.allow_ecores.store(false, Ordering::Relaxed);

        if slot.has_panic.load(Ordering::Acquire) && slot.has_panic.swap(false, Ordering::AcqRel) {
            let mut guard = slot
                .panic_payload
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = None;
        }

        // SAFETY: slot state is `SLOT_RESERVED` with `in_flight == 0`, so we have exclusive access.
        unsafe {
            *slot.payload.get() = JobPayload {
                func: Some(scope_trampoline),
                arg: (&state as *const ScopeState).cast(),
                total_items: usize::MAX,
                dynamic_tasks: true,
                grain: 1,
                adaptive_grain: false,
                max_lanes,
                use_scratch_lanes: false,
                stop_on_cancel: false,
                child_lane_budget: 1,
                allowed_domain,
                allowed_numa,
                scratch_req: opts.scratch_req,
                priority: opts.priority,
                cancel: CancelToken::None,
                exec_ctx: state.exec_ctx.clone(),
                abort_flag: state.abort_flag,
            };
        }

        let bit = 1u64 << slot_idx;
        let cur_ctrl = slot.control.load(Ordering::Relaxed);
        let next_epoch = cur_ctrl.wrapping_add(EPOCH_ONE) & !((1u64 << EPOCH_SHIFT) - 1);
        slot.control
            .store(next_epoch | SLOT_ACTIVE, Ordering::Release);

        match opts.priority {
            JobPriority::Interactive => {
                self.core.interactive_mask.fetch_or(bit, Ordering::SeqCst);
            }
            JobPriority::Batch => {
                self.core.batch_mask.fetch_or(bit, Ordering::SeqCst);
            }
        }

        let mut guard = SlotGuard {
            core: &self.core,
            slot,
            slot_idx,
            priority: opts.priority,
            use_ecores: false,
            released: false,
        };

        let _scheduler_scope = CurrentSchedulerGuard::enter_driver(&self.core);

        let scope = Scope {
            core: &self.core,
            state: &state,
            slot: Some(slot),
            caller_domain,
            min_waker,
            allowed_domain,
            allowed_numa,
            scratch_req: opts.scratch_req,
            _scope: PhantomData,
            _env: PhantomData,
        };

        let body_res = with_ambient_context(opts.priority, effective_cancel, || {
            catch_unwind(AssertUnwindSafe(|| f(&scope)))
        });

        if body_res.is_err() {
            // Stop unstarted tasks while `SlotGuard` waits for all in-flight workers to exit.
            slot.stop.store(true, Ordering::Release);
        } else {
            let min_driver_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.core.policy.worker_arena_bytes
            };

            with_driver_arena(min_driver_bytes, opts.scratch_req, |arena| {
                let mut driver_items = 0u64;
                let mut spins = 0u32;

                while state.remaining.load(Ordering::Acquire) > 0
                    && !slot.stop.load(Ordering::Acquire)
                {
                    let (worked, items) = slot.try_drain_driver(
                        &self.core,
                        driver_lane_id,
                        driver_is_fast,
                        arena,
                        None,
                        None,
                    );
                    if worked {
                        driver_items += items as u64;
                        spins = 0;
                        continue;
                    }

                    if state.remaining.load(Ordering::Acquire) == 0
                        || slot.stop.load(Ordering::Acquire)
                    {
                        break;
                    }

                    if state.has_pending_tasks() {
                        // Bump published_items if a transient retry consumed a ticket earlier.
                        if slot.next_item.load(Ordering::Acquire)
                            >= slot.published_items.load(Ordering::Acquire)
                        {
                            slot.published_items.fetch_add(1, Ordering::SeqCst);
                        }
                        slot.exhausted.store(false, Ordering::Release);
                        continue;
                    }

                    if spins < SCOPE_DRIVER_SPIN_LIMIT {
                        std::hint::spin_loop();
                        spins += 1;
                    } else if slot.in_flight_count() > 0 {
                        slot.park_if_in_flight();
                        spins = 0;
                    } else {
                        thread::yield_now();
                        spins = 0;
                    }
                }

                if driver_items > 0 {
                    if driver_is_fast {
                        self.core
                            .stats
                            .fast_tasks
                            .fetch_add(driver_items, Ordering::Relaxed);
                    } else {
                        self.core
                            .stats
                            .ecore_tasks
                            .fetch_add(driver_items, Ordering::Relaxed);
                    }
                }
            });
        }

        // Wait for every worker to leave `scope_trampoline` before dropping `ScopeState` and `'env`.
        let (_, worker_panic) = guard.release_and_collect();
        drop(guard);
        drop(state);

        match (body_res, worker_panic) {
            (Err(p), _) | (Ok(_), Some(p)) => resume_unwind(p),
            (Ok(ret), None) => ret,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_chase_lev_handles_deep_recursive_fanout_growth_and_foreign_spawns() {
        let sched = WorkScheduler::isolated(6);
        let counter = AtomicUsize::new(0);

        // 1. Trigger multiple ring-buffer resizes (> 64 -> 128 -> 256 -> 512 -> 1024 -> 2048)
        //    plus deep recursive fork-join fanout across all workers.
        sched.scope(|s| {
            let counter_ref = &counter;

            for i in 0..1024usize {
                s.spawn(move |_| {
                    counter_ref.fetch_add(1, Ordering::Relaxed);

                    if i % 8 == 0 {
                        s.spawn(move |_| {
                            counter_ref.fetch_add(1, Ordering::Relaxed);
                            s.spawn(move |_| {
                                counter_ref.fetch_add(1, Ordering::Relaxed);
                            });
                        });
                    }
                });
            }
        });

        assert_eq!(counter.load(Ordering::Acquire), 1024 + 128 * 2);

        // 2. Concurrent foreign threads calling `Scope::spawn` alongside driver & workers.
        let foreign_counter = AtomicUsize::new(0);

        sched.scope(|s| {
            let fc_ref = &foreign_counter;

            thread::scope(|os_scope| {
                for _ in 0..4 {
                    os_scope.spawn(move || {
                        for _ in 0..64 {
                            s.spawn(move |_| {
                                fc_ref.fetch_add(1, Ordering::Relaxed);
                            });
                        }
                    });
                }

                for _ in 0..64 {
                    s.spawn(move |_| {
                        fc_ref.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        });

        assert_eq!(foreign_counter.load(Ordering::Acquire), 5 * 64);
    }

    #[test]
    fn scope_drops_unexecuted_tasks_on_panic_without_leaking() {
        let sched = WorkScheduler::isolated(4);
        let live_drops = Arc::new(AtomicUsize::new(0));

        struct DropToken(Arc<AtomicUsize>);
        impl Drop for DropToken {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let res = catch_unwind(AssertUnwindSafe(|| {
            let live_ref = &live_drops;
            sched.scope(|s| {
                for i in 0..256usize {
                    live_ref.fetch_add(1, Ordering::AcqRel);
                    let tok = DropToken(Arc::clone(live_ref));
                    s.spawn(move |_| {
                        let _keep = tok;
                        if i == 0 {
                            panic!("deliberate scope task panic");
                        }
                        thread::sleep(std::time::Duration::from_micros(200));
                    });
                }
            });
        }));

        assert!(res.is_err());
        assert_eq!(
            live_drops.load(Ordering::Acquire),
            0,
            "all executed and unexecuted scope tasks must be dropped cleanly on unwind"
        );
    }
}
