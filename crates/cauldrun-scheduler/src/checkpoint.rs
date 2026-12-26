//! Cooperative checkpoint-drain / `Ctrl-C` quiesce barrier ([`PauseBarrier`]) and
//! [`CheckpointHook`] abstraction for safe mid-solve waveform flushing and resume.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Optional callback invoked during coordinated checkpoint flushes (e.g. periodic Spectre
/// `savetime` checkpoints or graceful `SIGINT` / `Ctrl-C` flush-and-exit).
pub trait CheckpointHook: Send + Sync {
    /// Called by the coordinator once all registered active worker lanes are quiesced at safe
    /// step/corner boundaries for checkpoint `generation`.
    fn on_checkpoint(&self, generation: u64);
}

impl<F> CheckpointHook for F
where
    F: Fn(u64) + Send + Sync,
{
    #[inline]
    fn on_checkpoint(&self, generation: u64) {
        self(generation);
    }
}

#[derive(Debug, Default)]
struct PauseState {
    pause_requested: bool,
    active_workers: usize,
    paused_workers: usize,
    generation: u64,
}

/// Cooperative quiesce barrier allowing a coordinator (such as a `SIGINT` handler or periodic
/// checkpoint timer) to pause all active worker lanes at safe step/corner boundaries, flush
/// consistent state with zero active mutators, and then resume or cancel cleanly.
///
/// Polling [`ActiveWorkerGuard::checkpoint`] in the unpaused fast path executes a single atomic
/// load (`Ordering::Acquire`) with zero mutex traffic.
#[derive(Debug)]
pub struct PauseBarrier {
    pause_requested: AtomicBool,
    state: Mutex<PauseState>,
    quiesced_cv: Condvar,
    resume_cv: Condvar,
}

impl PauseBarrier {
    /// Construct a new unpaused [`PauseBarrier`].
    pub fn new() -> Self {
        Self {
            pause_requested: AtomicBool::new(false),
            state: Mutex::new(PauseState::default()),
            quiesced_cv: Condvar::new(),
            resume_cv: Condvar::new(),
        }
    }

    /// Lock-free check returning `true` when a coordinator pause/drain is active.
    #[inline]
    pub fn is_pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::Acquire)
    }

    /// Number of worker lanes currently executing outside a paused checkpoint boundary.
    pub fn active_workers(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_workers
    }

    /// Number of worker lanes currently parked at a checkpoint boundary awaiting [`Self::resume`].
    pub fn paused_workers(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .paused_workers
    }

    /// Monotonic count of pause epochs initiated via [`Self::request_pause`].
    pub fn generation(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generation
    }

    /// Register the calling worker thread as actively executing work governed by this barrier.
    ///
    /// If a pause is already in progress when the worker tries to enter, the call blocks cleanly
    /// until [`Self::resume`] releases the barrier. Dropping the returned [`ActiveWorkerGuard`]
    /// automatically unregisters the worker and notifies a waiting coordinator if `active_workers`
    /// reaches zero.
    pub fn enter_active(&self) -> ActiveWorkerGuard<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.pause_requested {
            st.paused_workers += 1;
            st = self.resume_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            st.paused_workers = st.paused_workers.saturating_sub(1);
        }

        st.active_workers += 1;
        ActiveWorkerGuard { barrier: self }
    }

    /// Request that all active workers pause at their next safe checkpoint boundary.
    pub fn request_pause(&self) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.pause_requested {
            st.pause_requested = true;
            st.generation = st.generation.saturating_add(1);
            self.pause_requested.store(true, Ordering::Release);
        }
        st.generation
    }

    /// Wait up to `timeout` for all registered active workers to reach a checkpoint boundary
    /// (or exit their [`ActiveWorkerGuard`] scope), returning `true` when `active_workers == 0`.
    pub fn wait_quiesced(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        while st.active_workers > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }

            let (next, _) = self
                .quiesced_cv
                .wait_timeout(st, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }

        true
    }

    /// Release all workers parked at checkpoint boundaries and allow new workers to enter.
    pub fn resume(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pause_requested = false;
        self.pause_requested.store(false, Ordering::Release);
        self.resume_cv.notify_all();
    }

    /// Request a pause, wait up to `timeout` for `active_workers == 0`, execute `flush(generation)`
    /// with zero active mutators, and automatically call [`Self::resume`] afterward (even on panic).
    ///
    /// Returns `Some(R)` if quiescence was achieved within `timeout`, or `None` if workers did not
    /// reach a safe boundary in time (resuming them cleanly before returning).
    pub fn quiesce_and_run<R>(&self, timeout: Duration, flush: impl FnOnce(u64) -> R) -> Option<R> {
        struct ResumeGuard<'a>(&'a PauseBarrier);
        impl Drop for ResumeGuard<'_> {
            fn drop(&mut self) {
                self.0.resume();
            }
        }

        let generation = self.request_pause();
        let _resume = ResumeGuard(self);

        if !self.wait_quiesced(timeout) {
            return None;
        }

        Some(flush(generation))
    }

    /// Convenience helper running a [`CheckpointHook`] once all active workers are quiesced.
    pub fn quiesce_and_checkpoint(&self, timeout: Duration, hook: &dyn CheckpointHook) -> bool {
        self.quiesce_and_run(timeout, |gen_id| hook.on_checkpoint(gen_id))
            .is_some()
    }
}

impl Default for PauseBarrier {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII registration of an active worker lane inside a [`PauseBarrier`].
#[derive(Debug)]
pub struct ActiveWorkerGuard<'a> {
    barrier: &'a PauseBarrier,
}

impl ActiveWorkerGuard<'_> {
    /// Fast-path cooperative checkpoint poll (`1` atomic load when unpaused).
    ///
    /// When [`PauseBarrier::request_pause`] is active, parks this worker at a safe boundary,
    /// wakes the coordinator once all active lanes have parked, and returns once
    /// [`PauseBarrier::resume`] is called.
    #[inline]
    pub fn checkpoint(&self) {
        if !self.barrier.pause_requested.load(Ordering::Acquire) {
            return;
        }
        self.checkpoint_slow(|| {});
    }

    /// Variant of [`Self::checkpoint`] invoking `before_park()` once the worker is entering a
    /// paused state (for example flushing thread-local solver buffers before quiescing).
    #[inline]
    pub fn checkpoint_with(&self, before_park: impl FnOnce()) {
        if !self.barrier.pause_requested.load(Ordering::Acquire) {
            return;
        }
        self.checkpoint_slow(before_park);
    }

    #[cold]
    fn checkpoint_slow(&self, before_park: impl FnOnce()) {
        // Run user callback before parking so thread-local state is flushed while still counted
        // active; if `before_park` unwinds, `ActiveWorkerGuard::drop` still decrements cleanly.
        before_park();

        let mut st = self.barrier.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.pause_requested {
            return;
        }

        st.active_workers = st.active_workers.saturating_sub(1);
        st.paused_workers += 1;
        if st.active_workers == 0 {
            self.barrier.quiesced_cv.notify_all();
        }

        while st.pause_requested {
            st = self
                .barrier
                .resume_cv
                .wait(st)
                .unwrap_or_else(|e| e.into_inner());
        }

        st.paused_workers = st.paused_workers.saturating_sub(1);
        st.active_workers += 1;
    }
}

impl Drop for ActiveWorkerGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.barrier.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_workers = st.active_workers.saturating_sub(1);
        if st.pause_requested && st.active_workers == 0 {
            self.barrier.quiesced_cv.notify_all();
        }
    }
}
