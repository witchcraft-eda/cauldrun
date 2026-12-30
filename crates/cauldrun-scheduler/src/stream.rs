//! Zero-allocation bounded streaming channels ([`BoundedChannel`], [`StreamSender`],
//! [`StreamReceiver`]), composable backpressure pipelines ([`StreamPipeline`]), and latest-wins
//! coalescing preview slots ([`LatestSlot`], [`LatestWriter`], [`LatestReader`]).
//!
//! All primitives are 100% safe Rust (`#![forbid(unsafe_code)]`), rely solely on `std::sync`,
//! honor cooperative [`CancelToken`] / [`ExecutionContext`] deadlines and [`PauseBarrier`]
//! checkpoints without busy-spinning, and perform zero steady-state heap allocations per item.
#![forbid(unsafe_code)]

#[cfg(doc)]
use crate::checkpoint::PauseBarrier;
use crate::scheduler::{
    CancelToken, ExecutionContext, JobPriority, current_execution_context, with_execution_context,
};
use crate::topology::{ThreadQos, set_current_thread_qos};
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

/// Bounded condvar wakeup step when waiting on a cancellable [`CancelToken`] so external
/// atomic cancellation is observed promptly without busy-spinning.
const CANCEL_WAIT_POLL_STEP: Duration = Duration::from_micros(500);

#[inline]
fn earliest_deadline(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[inline]
fn wait_condvar_cancellable<'a, S>(
    cv: &Condvar,
    guard: MutexGuard<'a, S>,
    cancel: &CancelToken,
    deadline: Option<Instant>,
) -> MutexGuard<'a, S> {
    let eff_deadline = earliest_deadline(deadline, cancel.deadline_instant());

    if matches!(cancel, CancelToken::None) && eff_deadline.is_none() {
        return cv.wait(guard).unwrap_or_else(|e| e.into_inner());
    }

    let step = match eff_deadline {
        Some(dl) => {
            let rem = dl.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return guard;
            }
            rem.min(CANCEL_WAIT_POLL_STEP)
        }
        None => CANCEL_WAIT_POLL_STEP,
    };

    let (next, _) = cv
        .wait_timeout(guard, step)
        .unwrap_or_else(|e| e.into_inner());
    next
}

// ============================================================================
// BoundedChannel / StreamSender / StreamReceiver
// ============================================================================

/// Error returned by blocking send operations on [`BoundedChannel`] and [`StreamSender`].
#[derive(Debug, PartialEq, Eq)]
pub enum StreamSendError<T> {
    /// The channel was closed explicitly or all [`StreamReceiver`] handles were dropped.
    Closed(T),
    /// Cooperative cancellation or an execution deadline triggered before capacity freed up.
    Cancelled(T),
}

impl<T> StreamSendError<T> {
    /// Extract the unsent value from this error.
    #[inline]
    pub fn into_inner(self) -> T {
        match self {
            Self::Closed(v) | Self::Cancelled(v) => v,
        }
    }
}

impl<T> fmt::Display for StreamSendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed(_) => f.write_str("bounded stream channel closed"),
            Self::Cancelled(_) => f.write_str("bounded stream send cancelled"),
        }
    }
}

impl<T: fmt::Debug> std::error::Error for StreamSendError<T> {}

/// Error returned by non-blocking [`BoundedChannel::try_send`] and [`StreamSender::try_send`].
#[derive(Debug, PartialEq, Eq)]
pub enum StreamTrySendError<T> {
    /// The channel ring buffer is currently full.
    Full(T),
    /// The channel was closed explicitly or all [`StreamReceiver`] handles were dropped.
    Closed(T),
}

impl<T> StreamTrySendError<T> {
    /// Extract the unsent value from this error.
    #[inline]
    pub fn into_inner(self) -> T {
        match self {
            Self::Full(v) | Self::Closed(v) => v,
        }
    }
}

impl<T> fmt::Display for StreamTrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("bounded stream channel full"),
            Self::Closed(_) => f.write_str("bounded stream channel closed"),
        }
    }
}

impl<T: fmt::Debug> std::error::Error for StreamTrySendError<T> {}

/// Error returned by non-blocking [`BoundedChannel::try_recv`] and [`StreamReceiver::try_recv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamTryRecvError {
    /// No item is currently buffered, though senders remain open.
    Empty,
    /// The channel is closed (or all senders dropped) and all buffered items have been drained.
    Closed,
}

impl fmt::Display for StreamTryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("bounded stream channel empty"),
            Self::Closed => f.write_str("bounded stream channel closed"),
        }
    }
}

impl std::error::Error for StreamTryRecvError {}

/// Error returned by cancellable receive operations on [`BoundedChannel`] and [`StreamReceiver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamRecvError {
    /// The channel is closed (or all senders dropped) and all buffered items have been drained.
    Closed,
    /// Cooperative cancellation or an execution deadline triggered before an item arrived.
    Cancelled,
}

impl fmt::Display for StreamRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => f.write_str("bounded stream channel closed"),
            Self::Cancelled => f.write_str("bounded stream receive cancelled"),
        }
    }
}

impl std::error::Error for StreamRecvError {}

struct RingState<T> {
    buf: Box<[Option<T>]>,
    head: usize,
    tail: usize,
    len: usize,
    closed: bool,
    senders_closed: bool,
    receivers_closed: bool,
    sender_count: usize,
    receiver_count: usize,
    waiting_senders: usize,
    waiting_receivers: usize,
}

impl<T> fmt::Debug for RingState<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RingState")
            .field("capacity", &self.buf.len())
            .field("len", &self.len)
            .field("closed", &self.closed)
            .field("senders_closed", &self.senders_closed)
            .field("receivers_closed", &self.receivers_closed)
            .finish()
    }
}

struct BoundedChannelInner<T> {
    capacity: usize,
    len_atomic: AtomicUsize,
    closed_atomic: AtomicBool,
    state: Mutex<RingState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<T> fmt::Debug for BoundedChannelInner<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundedChannelInner")
            .field("capacity", &self.capacity)
            .field("len", &self.len_atomic.load(Ordering::Acquire))
            .field("closed", &self.closed_atomic.load(Ordering::Acquire))
            .finish()
    }
}

impl<T> BoundedChannelInner<T> {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let buf = (0..cap)
            .map(|_| None)
            .collect::<Vec<Option<T>>>()
            .into_boxed_slice();

        let state = Mutex::new(RingState {
            buf,
            head: 0,
            tail: 0,
            len: 0,
            closed: false,
            senders_closed: false,
            receivers_closed: false,
            sender_count: 0,
            receiver_count: 0,
            waiting_senders: 0,
            waiting_receivers: 0,
        });
        let not_empty = Condvar::new();
        let not_full = Condvar::new();

        // Pre-warm OS lock/condvar structures once at channel creation so steady-state
        // send/recv operations allocate zero bytes on every platform.
        drop(state.lock());
        not_empty.notify_one();
        not_full.notify_one();

        Self {
            capacity: cap,
            len_atomic: AtomicUsize::new(0),
            closed_atomic: AtomicBool::new(false),
            state,
            not_empty,
            not_full,
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    fn len(&self) -> usize {
        self.len_atomic.load(Ordering::Acquire)
    }

    #[inline]
    fn is_closed(&self) -> bool {
        self.closed_atomic.load(Ordering::Acquire)
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        self.closed_atomic.store(true, Ordering::Release);
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    fn try_send(&self, value: T) -> Result<(), StreamTrySendError<T>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        if st.closed || st.receivers_closed {
            return Err(StreamTrySendError::Closed(value));
        }

        if st.len >= self.capacity {
            return Err(StreamTrySendError::Full(value));
        }

        let tail = st.tail;
        st.buf[tail] = Some(value);
        st.tail = (tail + 1) % self.capacity;
        st.len += 1;
        self.len_atomic.store(st.len, Ordering::Release);

        if st.waiting_receivers > 0 {
            self.not_empty.notify_one();
        }

        Ok(())
    }

    fn send_cancellable_inner(
        &self,
        value: T,
        cancel: &CancelToken,
        deadline: Option<Instant>,
    ) -> Result<(), StreamSendError<T>> {
        if cancel.is_cancelled() || deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(StreamSendError::Cancelled(value));
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            if st.closed || st.receivers_closed {
                return Err(StreamSendError::Closed(value));
            }

            if st.len < self.capacity {
                let tail = st.tail;
                st.buf[tail] = Some(value);
                st.tail = (tail + 1) % self.capacity;
                st.len += 1;
                self.len_atomic.store(st.len, Ordering::Release);

                if st.waiting_receivers > 0 {
                    self.not_empty.notify_one();
                }

                return Ok(());
            }

            if cancel.is_cancelled() || deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(StreamSendError::Cancelled(value));
            }

            st.waiting_senders += 1;
            st = wait_condvar_cancellable(&self.not_full, st, cancel, deadline);
            st.waiting_senders = st.waiting_senders.saturating_sub(1);
        }
    }

    fn try_recv(&self) -> Result<T, StreamTryRecvError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        if st.len == 0 {
            return if st.closed || st.senders_closed {
                Err(StreamTryRecvError::Closed)
            } else {
                Err(StreamTryRecvError::Empty)
            };
        }

        let head = st.head;
        let item = st.buf[head].take().expect("ring slot occupied");
        st.head = (head + 1) % self.capacity;
        st.len -= 1;
        self.len_atomic.store(st.len, Ordering::Release);

        if st.waiting_senders > 0 {
            self.not_full.notify_one();
        }

        Ok(item)
    }

    fn recv_cancellable_inner(
        &self,
        cancel: &CancelToken,
        deadline: Option<Instant>,
    ) -> Result<T, StreamRecvError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            if st.len > 0 {
                let head = st.head;
                let item = st.buf[head].take().expect("ring slot occupied");
                st.head = (head + 1) % self.capacity;
                st.len -= 1;
                self.len_atomic.store(st.len, Ordering::Release);

                if st.waiting_senders > 0 {
                    self.not_full.notify_one();
                }

                return Ok(item);
            }

            if st.closed || st.senders_closed {
                return Err(StreamRecvError::Closed);
            }

            if cancel.is_cancelled() || deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(StreamRecvError::Cancelled);
            }

            st.waiting_receivers += 1;
            st = wait_condvar_cancellable(&self.not_empty, st, cancel, deadline);
            st.waiting_receivers = st.waiting_receivers.saturating_sub(1);
        }
    }
}

/// Pre-allocated fixed-capacity bounded MPMC/MPSC/SPSC ring channel with real backpressure,
/// cooperative cancellation/deadline support, and zero heap allocations after creation.
#[derive(Debug)]
pub struct BoundedChannel<T> {
    inner: Arc<BoundedChannelInner<T>>,
}

impl<T> Clone for BoundedChannel<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> BoundedChannel<T> {
    /// Allocate a new bounded ring channel with capacity `capacity.max(1)`.
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new(BoundedChannelInner::new(capacity)),
        }
    }

    /// Split this channel into cloneable [`StreamSender`] and [`StreamReceiver`] endpoints
    /// whose drop lifecycle automatically closes the opposite side once the last handle drops.
    pub fn split(self) -> (StreamSender<T>, StreamReceiver<T>) {
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.sender_count += 1;
            st.receiver_count += 1;
        }

        let tx = StreamSender {
            inner: Arc::clone(&self.inner),
        };
        let rx = StreamReceiver { inner: self.inner };

        (tx, rx)
    }

    /// Send `value`, blocking on backpressure until ring capacity frees up or the channel closes.
    ///
    /// # Errors
    ///
    /// Returns [`StreamSendError::Closed`] if the channel is closed before `value` is enqueued.
    #[inline]
    pub fn send(&self, value: T) -> Result<(), StreamSendError<T>> {
        self.inner
            .send_cancellable_inner(value, &CancelToken::None, None)
    }

    /// Attempt to enqueue `value` immediately without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamTrySendError::Full`] if the ring buffer is at capacity or
    /// [`StreamTrySendError::Closed`] if the channel has been closed.
    #[inline]
    pub fn try_send(&self, value: T) -> Result<(), StreamTrySendError<T>> {
        self.inner.try_send(value)
    }

    /// Send `value`, blocking on backpressure while honoring `cancel` (including any attached
    /// deadline) without spinning.
    ///
    /// # Errors
    ///
    /// Returns [`StreamSendError::Closed`] if the channel closes or [`StreamSendError::Cancelled`]
    /// if `cancel` triggers before space becomes available.
    #[inline]
    pub fn send_cancellable(
        &self,
        value: T,
        cancel: &CancelToken,
    ) -> Result<(), StreamSendError<T>> {
        self.inner.send_cancellable_inner(value, cancel, None)
    }

    /// Send `value`, honoring `ctx`'s [`PauseBarrier`], [`CancelToken`], and deadline.
    ///
    /// # Errors
    ///
    /// Returns [`StreamSendError::Closed`] if the channel closes or [`StreamSendError::Cancelled`]
    /// if `ctx` is cancelled or expires.
    #[inline]
    pub fn send_with_context(
        &self,
        value: T,
        ctx: &ExecutionContext,
    ) -> Result<(), StreamSendError<T>> {
        if ctx.check_checkpoint().is_err() {
            return Err(StreamSendError::Cancelled(value));
        }

        self.inner
            .send_cancellable_inner(value, ctx.cancel_token(), ctx.deadline())
    }

    /// Receive the next buffered item, blocking until an item arrives or the channel closes and
    /// drains completely (`None`).
    #[inline]
    pub fn recv(&self) -> Option<T> {
        self.inner
            .recv_cancellable_inner(&CancelToken::None, None)
            .ok()
    }

    /// Attempt to dequeue the next item immediately without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamTryRecvError::Empty`] if no item is buffered or
    /// [`StreamTryRecvError::Closed`] if the channel is closed and drained.
    #[inline]
    pub fn try_recv(&self) -> Result<T, StreamTryRecvError> {
        self.inner.try_recv()
    }

    /// Receive the next item while honoring `cancel` (including any attached deadline) without
    /// spinning.
    ///
    /// # Errors
    ///
    /// Returns [`StreamRecvError::Closed`] when closed and drained, or
    /// [`StreamRecvError::Cancelled`] if `cancel` triggers while waiting.
    #[inline]
    pub fn recv_cancellable(&self, cancel: &CancelToken) -> Result<T, StreamRecvError> {
        self.inner.recv_cancellable_inner(cancel, None)
    }

    /// Receive the next item while honoring `ctx`'s [`PauseBarrier`], [`CancelToken`], and
    /// deadline.
    ///
    /// # Errors
    ///
    /// Returns [`StreamRecvError::Closed`] when closed and drained, or
    /// [`StreamRecvError::Cancelled`] if `ctx` is cancelled or expires.
    #[inline]
    pub fn recv_with_context(&self, ctx: &ExecutionContext) -> Result<T, StreamRecvError> {
        if ctx.check_checkpoint().is_err() {
            return Err(StreamRecvError::Cancelled);
        }

        self.inner
            .recv_cancellable_inner(ctx.cancel_token(), ctx.deadline())
    }

    /// Explicitly close this channel, waking all waiting senders and receivers.
    #[inline]
    pub fn close(&self) {
        self.inner.close();
    }

    /// Current number of buffered items in the ring.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when zero items are currently buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fixed maximum ring buffer capacity (`>= 1`).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Returns `true` if this channel has been closed explicitly or by endpoint drop.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }
}

/// Sending endpoint of a split [`BoundedChannel`] (cloneable for MPSC / MPMC topologies).
///
/// Dropping the last [`StreamSender`] automatically closes the sending half and wakes waiting
/// receivers once all buffered items have been drained.
#[derive(Debug)]
pub struct StreamSender<T> {
    inner: Arc<BoundedChannelInner<T>>,
}

impl<T> Clone for StreamSender<T> {
    fn clone(&self) -> Self {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.sender_count += 1;
        drop(st);

        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Drop for StreamSender<T> {
    fn drop(&mut self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.sender_count = st.sender_count.saturating_sub(1);

        if st.sender_count == 0 {
            st.senders_closed = true;
            self.inner.closed_atomic.store(true, Ordering::Release);
            self.inner.not_empty.notify_all();
            self.inner.not_full.notify_all();
        }
    }
}

impl<T> StreamSender<T> {
    /// Send `value`, blocking on backpressure until ring space frees up or receivers close.
    ///
    /// # Errors
    ///
    /// Returns [`StreamSendError::Closed`] if the channel or all receivers have closed.
    #[inline]
    pub fn send(&self, value: T) -> Result<(), StreamSendError<T>> {
        self.inner
            .send_cancellable_inner(value, &CancelToken::None, None)
    }

    /// Attempt to enqueue `value` without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamTrySendError::Full`] if full or [`StreamTrySendError::Closed`] if closed.
    #[inline]
    pub fn try_send(&self, value: T) -> Result<(), StreamTrySendError<T>> {
        self.inner.try_send(value)
    }

    /// Send `value`, blocking on backpressure while honoring `cancel` and its deadline.
    ///
    /// # Errors
    ///
    /// Returns [`StreamSendError::Closed`] if closed or [`StreamSendError::Cancelled`] if cancelled.
    #[inline]
    pub fn send_cancellable(
        &self,
        value: T,
        cancel: &CancelToken,
    ) -> Result<(), StreamSendError<T>> {
        self.inner.send_cancellable_inner(value, cancel, None)
    }

    /// Send `value`, honoring `ctx`'s [`PauseBarrier`], [`CancelToken`], and deadline.
    ///
    /// # Errors
    ///
    /// Returns [`StreamSendError::Closed`] if closed or [`StreamSendError::Cancelled`] if `ctx`
    /// cancels or expires.
    #[inline]
    pub fn send_with_context(
        &self,
        value: T,
        ctx: &ExecutionContext,
    ) -> Result<(), StreamSendError<T>> {
        if ctx.check_checkpoint().is_err() {
            return Err(StreamSendError::Cancelled(value));
        }

        self.inner
            .send_cancellable_inner(value, ctx.cancel_token(), ctx.deadline())
    }

    /// Explicitly close the underlying channel, waking all blocked senders and receivers.
    #[inline]
    pub fn close(&self) {
        self.inner.close();
    }

    /// Current number of buffered items in the channel.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when zero items are currently buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fixed maximum capacity of the underlying ring buffer (`>= 1`).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Returns `true` if the channel is closed.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }
}

/// Receiving endpoint of a split [`BoundedChannel`] (cloneable for SPMC / MPMC topologies).
///
/// Dropping the last [`StreamReceiver`] automatically closes the receiving half and wakes any
/// backpressured senders with [`StreamSendError::Closed`].
#[derive(Debug)]
pub struct StreamReceiver<T> {
    inner: Arc<BoundedChannelInner<T>>,
}

impl<T> Clone for StreamReceiver<T> {
    fn clone(&self) -> Self {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.receiver_count += 1;
        drop(st);

        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Drop for StreamReceiver<T> {
    fn drop(&mut self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.receiver_count = st.receiver_count.saturating_sub(1);

        if st.receiver_count == 0 {
            st.receivers_closed = true;
            self.inner.closed_atomic.store(true, Ordering::Release);
            self.inner.not_full.notify_all();
            self.inner.not_empty.notify_all();
        }
    }
}

impl<T> StreamReceiver<T> {
    /// Receive the next item, blocking until one arrives or the channel closes and drains (`None`).
    #[inline]
    pub fn recv(&self) -> Option<T> {
        self.inner
            .recv_cancellable_inner(&CancelToken::None, None)
            .ok()
    }

    /// Attempt to receive an item immediately without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamTryRecvError::Empty`] if empty or [`StreamTryRecvError::Closed`] if closed
    /// and drained.
    #[inline]
    pub fn try_recv(&self) -> Result<T, StreamTryRecvError> {
        self.inner.try_recv()
    }

    /// Receive the next item while honoring `cancel` and its deadline without spinning.
    ///
    /// # Errors
    ///
    /// Returns [`StreamRecvError::Closed`] when closed and drained, or
    /// [`StreamRecvError::Cancelled`] if cancelled.
    #[inline]
    pub fn recv_cancellable(&self, cancel: &CancelToken) -> Result<T, StreamRecvError> {
        self.inner.recv_cancellable_inner(cancel, None)
    }

    /// Receive the next item while honoring `ctx`'s [`PauseBarrier`], [`CancelToken`], and
    /// deadline.
    ///
    /// # Errors
    ///
    /// Returns [`StreamRecvError::Closed`] when closed and drained, or
    /// [`StreamRecvError::Cancelled`] if `ctx` cancels or expires.
    #[inline]
    pub fn recv_with_context(&self, ctx: &ExecutionContext) -> Result<T, StreamRecvError> {
        if ctx.check_checkpoint().is_err() {
            return Err(StreamRecvError::Cancelled);
        }

        self.inner
            .recv_cancellable_inner(ctx.cancel_token(), ctx.deadline())
    }

    /// Explicitly close the underlying channel, waking all blocked senders and receivers.
    #[inline]
    pub fn close(&self) {
        self.inner.close();
    }

    /// Current number of buffered items in the channel.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when zero items are currently buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fixed maximum capacity of the underlying ring buffer (`>= 1`).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Returns `true` if the channel is closed.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }
}

/// Construct a pre-allocated bounded channel split into `(StreamSender<T>, StreamReceiver<T>)`.
#[inline]
pub fn bounded_channel<T>(capacity: usize) -> (StreamSender<T>, StreamReceiver<T>) {
    BoundedChannel::new(capacity).split()
}

// ============================================================================
// StreamPipeline
// ============================================================================

/// Outcome returned by [`StreamPipeline::run_for_each_with_context`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamPipelineOutcome {
    /// Producer and all intermediate stages drained cleanly to completion.
    Completed,
    /// Execution stopped early because the sink closed downstream or cancellation/deadline fired.
    Cancelled,
}

struct CancelOnUnwind<'a>(&'a ExecutionContext);

impl Drop for CancelOnUnwind<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.cancel_token().cancel();
        }
    }
}

struct CancelOnDrop<'a>(&'a ExecutionContext);

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        self.0.cancel_token().cancel();
    }
}

#[inline]
fn apply_stage_qos(ctx: &ExecutionContext) {
    set_current_thread_qos(match ctx.priority() {
        JobPriority::Interactive => ThreadQos::UserInitiated,
        JobPriority::Batch => ThreadQos::Default,
    });
}

/// Sealed recursive pipeline stage chain used internally by [`StreamPipeline`].
pub trait PipelineNode<'env, Out: Send + 'env>: Send + 'env {
    #[doc(hidden)]
    fn spawn_into<'scope>(
        self,
        scope: &'scope thread::Scope<'scope, 'env>,
        ctx: Arc<ExecutionContext>,
        out_tx: StreamSender<Out>,
    ) where
        'env: 'scope;
}

/// Root producer stage created by [`StreamPipeline::new`].
pub struct ProducerNode<P> {
    producer: P,
}

impl<'env, Out, P> PipelineNode<'env, Out> for ProducerNode<P>
where
    Out: Send + 'env,
    P: FnOnce(StreamSender<Out>, &ExecutionContext) + Send + 'env,
{
    fn spawn_into<'scope>(
        self,
        scope: &'scope thread::Scope<'scope, 'env>,
        ctx: Arc<ExecutionContext>,
        out_tx: StreamSender<Out>,
    ) where
        'env: 'scope,
    {
        let producer = self.producer;

        scope.spawn(move || {
            apply_stage_qos(&ctx);
            let _unwind = CancelOnUnwind(&ctx);

            with_execution_context(&ctx, || {
                producer(out_tx, &ctx);
            });
        });
    }
}

/// Item-by-item filter-map transform stage added by [`StreamPipeline::stage`].
pub struct TransformNode<Prev, In, F> {
    prev: Prev,
    input_capacity: usize,
    transform: F,
    _in: PhantomData<fn(In)>,
}

impl<'env, Prev, In, Out, F> PipelineNode<'env, Out> for TransformNode<Prev, In, F>
where
    In: Send + 'env,
    Out: Send + 'env,
    Prev: PipelineNode<'env, In>,
    F: FnMut(In, &ExecutionContext) -> Option<Out> + Send + 'env,
{
    fn spawn_into<'scope>(
        self,
        scope: &'scope thread::Scope<'scope, 'env>,
        ctx: Arc<ExecutionContext>,
        out_tx: StreamSender<Out>,
    ) where
        'env: 'scope,
    {
        let (mid_tx, mid_rx) = bounded_channel::<In>(self.input_capacity);
        self.prev.spawn_into(scope, Arc::clone(&ctx), mid_tx);

        let mut transform = self.transform;

        scope.spawn(move || {
            apply_stage_qos(&ctx);
            let _unwind = CancelOnUnwind(&ctx);

            with_execution_context(&ctx, || {
                while let Ok(item) = mid_rx.recv_with_context(&ctx) {
                    if out_tx.is_closed() || ctx.is_cancelled() {
                        ctx.cancel_token().cancel();
                        break;
                    }

                    let Some(out) = transform(item, &ctx) else {
                        continue;
                    };

                    if out_tx.send_with_context(out, &ctx).is_err() {
                        ctx.cancel_token().cancel();
                        break;
                    }
                }
            });
        });
    }
}

/// Raw channel-to-channel stage added by [`StreamPipeline::stage_raw`].
pub struct RawStageNode<Prev, In, F> {
    prev: Prev,
    input_capacity: usize,
    stage_fn: F,
    _in: PhantomData<fn(In)>,
}

impl<'env, Prev, In, Out, F> PipelineNode<'env, Out> for RawStageNode<Prev, In, F>
where
    In: Send + 'env,
    Out: Send + 'env,
    Prev: PipelineNode<'env, In>,
    F: FnOnce(StreamReceiver<In>, StreamSender<Out>, &ExecutionContext) + Send + 'env,
{
    fn spawn_into<'scope>(
        self,
        scope: &'scope thread::Scope<'scope, 'env>,
        ctx: Arc<ExecutionContext>,
        out_tx: StreamSender<Out>,
    ) where
        'env: 'scope,
    {
        let (mid_tx, mid_rx) = bounded_channel::<In>(self.input_capacity);
        self.prev.spawn_into(scope, Arc::clone(&ctx), mid_tx);

        let stage_fn = self.stage_fn;

        scope.spawn(move || {
            apply_stage_qos(&ctx);
            let _unwind = CancelOnUnwind(&ctx);

            with_execution_context(&ctx, || {
                stage_fn(mid_rx, out_tx, &ctx);
            });
        });
    }
}

/// Composable multi-stage bounded-backpressure streaming pipeline executing
/// `producer -> stage_1 -> ... -> stage_k -> sink` concurrently on scoped threads.
///
/// Every inter-stage edge uses a pre-allocated [`BoundedChannel`] (`0` allocations per item),
/// automatically propagates [`ExecutionContext`] (priority, cancellation, deadlines, pause
/// barriers, memory budgets, and lane caps), and cancels upstream stages promptly whenever the
/// downstream sink closes early or the outer context cancels/expires.
pub struct StreamPipeline<'env, Out, Node> {
    node: Node,
    output_capacity: usize,
    _env: PhantomData<&'env ()>,
    _out: PhantomData<fn() -> Out>,
}

impl<'env, T, P> StreamPipeline<'env, T, ProducerNode<P>>
where
    T: Send + 'env,
    P: FnOnce(StreamSender<T>, &ExecutionContext) + Send + 'env,
{
    /// Begin a new [`StreamPipeline`] with `producer` writing into a bounded channel of capacity
    /// `channel_capacity.max(1)`.
    #[must_use]
    pub fn new(channel_capacity: usize, producer: P) -> Self {
        Self {
            node: ProducerNode { producer },
            output_capacity: channel_capacity.max(1),
            _env: PhantomData,
            _out: PhantomData,
        }
    }
}

impl<'env, T, Node> StreamPipeline<'env, T, Node>
where
    T: Send + 'env,
    Node: PipelineNode<'env, T>,
{
    /// Append a concurrent filter-map transform stage using the pipeline's current bounded
    /// channel capacity.
    ///
    /// Returning `Some(out)` forwards `out` downstream (with backpressure); returning `None`
    /// drops the item and continues reading.
    #[must_use]
    pub fn stage<Out, F>(self, transform: F) -> StreamPipeline<'env, Out, TransformNode<Node, T, F>>
    where
        Out: Send + 'env,
        F: FnMut(T, &ExecutionContext) -> Option<Out> + Send + 'env,
    {
        let cap = self.output_capacity;
        self.stage_with_capacity(cap, transform)
    }

    /// Append a concurrent filter-map transform stage whose output channel uses
    /// `output_capacity.max(1)`.
    #[must_use]
    pub fn stage_with_capacity<Out, F>(
        self,
        output_capacity: usize,
        transform: F,
    ) -> StreamPipeline<'env, Out, TransformNode<Node, T, F>>
    where
        Out: Send + 'env,
        F: FnMut(T, &ExecutionContext) -> Option<Out> + Send + 'env,
    {
        StreamPipeline {
            node: TransformNode {
                prev: self.node,
                input_capacity: self.output_capacity,
                transform,
                _in: PhantomData,
            },
            output_capacity: output_capacity.max(1),
            _env: PhantomData,
            _out: PhantomData,
        }
    }

    /// Append a raw channel-to-channel stage for custom batching, 1-to-many expansion, or
    /// end-of-stream flushing.
    #[must_use]
    pub fn stage_raw<Out, F>(
        self,
        output_capacity: usize,
        stage_fn: F,
    ) -> StreamPipeline<'env, Out, RawStageNode<Node, T, F>>
    where
        Out: Send + 'env,
        F: FnOnce(StreamReceiver<T>, StreamSender<Out>, &ExecutionContext) + Send + 'env,
    {
        StreamPipeline {
            node: RawStageNode {
                prev: self.node,
                input_capacity: self.output_capacity,
                stage_fn,
                _in: PhantomData,
            },
            output_capacity: output_capacity.max(1),
            _env: PhantomData,
            _out: PhantomData,
        }
    }

    /// Execute the entire pipeline concurrently under a derived child of `ctx`, running `sink` on
    /// the calling thread and joining all upstream stage threads before returning.
    ///
    /// Dropping `StreamReceiver` early inside `sink` (or cancelling/expiring `ctx`) immediately
    /// cancels the pipeline's child context and wakes all upstream stages without cancelling the
    /// caller's outer `ctx`.
    pub fn run_with_context<R, Sink>(self, ctx: &Arc<ExecutionContext>, sink: Sink) -> R
    where
        Sink: FnOnce(StreamReceiver<T>, &ExecutionContext) -> R,
    {
        let pipeline_ctx = Arc::new(ctx.child());
        let (sink_tx, sink_rx) = bounded_channel::<T>(self.output_capacity);

        thread::scope(|scope| {
            self.node
                .spawn_into(scope, Arc::clone(&pipeline_ctx), sink_tx);

            let _cancel_on_exit = CancelOnDrop(&pipeline_ctx);

            with_execution_context(&pipeline_ctx, || sink(sink_rx, &pipeline_ctx))
        })
    }

    /// Execute the pipeline under the calling thread's ambient [`ExecutionContext`] (or a default
    /// batch context when none is installed).
    pub fn run<R, Sink>(self, sink: Sink) -> R
    where
        Sink: FnOnce(StreamReceiver<T>, &ExecutionContext) -> R,
    {
        let ctx =
            current_execution_context().unwrap_or_else(|| Arc::new(ExecutionContext::batch()));
        self.run_with_context(&ctx, sink)
    }

    /// Execute the pipeline under `ctx`, invoking `on_item(item, &ctx)` for each delivered item
    /// until the stream completes, `on_item` returns `false` (closing downstream early), or
    /// `ctx` cancels/expires.
    pub fn run_for_each_with_context<Sink>(
        self,
        ctx: &Arc<ExecutionContext>,
        mut on_item: Sink,
    ) -> StreamPipelineOutcome
    where
        Sink: FnMut(T, &ExecutionContext) -> bool,
    {
        self.run_with_context(ctx, |rx, stage_ctx| {
            loop {
                match rx.recv_with_context(stage_ctx) {
                    Ok(item) => {
                        if !on_item(item, stage_ctx) {
                            rx.close();
                            stage_ctx.cancel_token().cancel();
                            return StreamPipelineOutcome::Cancelled;
                        }
                    }
                    Err(StreamRecvError::Closed) => {
                        return if stage_ctx.is_cancelled() {
                            StreamPipelineOutcome::Cancelled
                        } else {
                            StreamPipelineOutcome::Completed
                        };
                    }
                    Err(StreamRecvError::Cancelled) => {
                        rx.close();
                        return StreamPipelineOutcome::Cancelled;
                    }
                }
            }
        })
    }
}

// ============================================================================
// LatestSlot / LatestWriter / LatestReader
// ============================================================================

struct LatestState<T> {
    value: Option<T>,
    generation: u64,
    closed: bool,
    writers_closed: bool,
    writer_count: usize,
    waiters: usize,
}

struct LatestSlotInner<T> {
    generation: AtomicU64,
    has_value: AtomicBool,
    closed: AtomicBool,
    state: Mutex<LatestState<T>>,
    changed_cv: Condvar,
}

impl<T> fmt::Debug for LatestSlotInner<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LatestSlotInner")
            .field("generation", &self.generation.load(Ordering::Acquire))
            .field("has_value", &self.has_value.load(Ordering::Acquire))
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish()
    }
}

impl<T> LatestSlotInner<T> {
    fn new() -> Self {
        let state = Mutex::new(LatestState {
            value: None,
            generation: 0,
            closed: false,
            writers_closed: false,
            writer_count: 0,
            waiters: 0,
        });
        let changed_cv = Condvar::new();

        // Pre-warm OS lock/condvar once on construction for zero steady-state allocations.
        drop(state.lock());
        changed_cv.notify_one();

        Self {
            generation: AtomicU64::new(0),
            has_value: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            state,
            changed_cv,
        }
    }

    fn publish(&self, value: T) -> u64 {
        let (gen_id, overwritten) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let overwritten = st.value.replace(value);
            st.generation = st.generation.wrapping_add(1);
            let gen_id = st.generation;

            self.generation.store(gen_id, Ordering::Release);
            self.has_value.store(true, Ordering::Release);

            if st.waiters > 0 {
                self.changed_cv.notify_all();
            }

            (gen_id, overwritten)
        };

        // Drop any overwritten stale frame outside the mutex lock.
        drop(overwritten);

        gen_id
    }

    fn take_latest(&self) -> Option<(u64, T)> {
        if !self.has_value.load(Ordering::Acquire) {
            return None;
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let val = st.value.take()?;
        let gen_id = st.generation;
        self.has_value.store(false, Ordering::Release);

        Some((gen_id, val))
    }

    fn wait_latest_inner(
        &self,
        last_seen_gen: u64,
        cancel: &CancelToken,
        deadline: Option<Instant>,
    ) -> Option<(u64, T)> {
        if cancel.is_cancelled() || deadline.is_some_and(|dl| Instant::now() >= dl) {
            return None;
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            if st.generation > last_seen_gen && st.value.is_some() {
                let val = st.value.take()?;
                let gen_id = st.generation;
                self.has_value.store(false, Ordering::Release);
                return Some((gen_id, val));
            }

            if st.closed || st.writers_closed {
                return None;
            }

            if cancel.is_cancelled() || deadline.is_some_and(|dl| Instant::now() >= dl) {
                return None;
            }

            st.waiters += 1;
            st = wait_condvar_cancellable(&self.changed_cv, st, cancel, deadline);
            st.waiters = st.waiters.saturating_sub(1);
        }
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        self.closed.store(true, Ordering::Release);
        self.changed_cv.notify_all();
    }
}

/// Single-slot latest-wins coalescing channel for `30–60 Hz` live UI parameter and waveform
/// previews.
///
/// Producers publish without blocking — overwriting and dropping any unread stale frame while
/// advancing a monotonic `u64` generation counter — and consumers atomically retrieve the newest
/// value via [`Self::take_latest`] or [`Self::wait_latest`] with zero steady-state allocations.
#[derive(Debug)]
pub struct LatestSlot<T> {
    inner: Arc<LatestSlotInner<T>>,
}

impl<T> Default for LatestSlot<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Clone for LatestSlot<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> LatestSlot<T> {
    /// Construct a new empty [`LatestSlot`] starting at generation `0`.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(LatestSlotInner::new()),
        }
    }

    /// Split this slot into paired [`LatestWriter`] and [`LatestReader`] handles.
    ///
    /// Dropping all [`LatestWriter`] handles closes the slot and wakes any blocked reader.
    pub fn split(self) -> (LatestWriter<T>, LatestReader<T>) {
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.writer_count += 1;
        }

        let writer = LatestWriter {
            inner: Arc::clone(&self.inner),
        };
        let reader = LatestReader { inner: self.inner };

        (writer, reader)
    }

    /// Publish `value` without blocking, overwriting and dropping any unread stale value and
    /// returning the new monotonic generation number (`>= 1`).
    #[inline]
    pub fn publish(&self, value: T) -> u64 {
        self.inner.publish(value)
    }

    /// Atomically take the latest unread `(generation, value)` if one is parked, or `None`.
    #[inline]
    pub fn take_latest(&self) -> Option<(u64, T)> {
        self.inner.take_latest()
    }

    /// Wait without spinning until a value newer than `last_seen_gen` is published, or return
    /// `None` if `cancel` triggers (or its deadline expires) or the slot closes.
    #[inline]
    pub fn wait_latest(&self, last_seen_gen: u64, cancel: &CancelToken) -> Option<(u64, T)> {
        self.inner.wait_latest_inner(last_seen_gen, cancel, None)
    }

    /// Wait without spinning for a value newer than `last_seen_gen` while honoring `ctx`'s
    /// [`PauseBarrier`], [`CancelToken`], and deadline.
    #[inline]
    pub fn wait_latest_with_context(
        &self,
        last_seen_gen: u64,
        ctx: &ExecutionContext,
    ) -> Option<(u64, T)> {
        if ctx.check_checkpoint().is_err() {
            return None;
        }

        self.inner
            .wait_latest_inner(last_seen_gen, ctx.cancel_token(), ctx.deadline())
    }

    /// Latest published generation counter (`0` before the first publish).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Returns `true` when an unread value is currently parked in the slot.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.inner.has_value.load(Ordering::Acquire)
    }

    /// Explicitly close this slot and wake all waiting readers.
    #[inline]
    pub fn close(&self) {
        self.inner.close();
    }

    /// Returns `true` if this slot has been closed.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }
}

/// Producer endpoint of a split [`LatestSlot`] (cloneable; dropping the last writer wakes readers).
#[derive(Debug)]
pub struct LatestWriter<T> {
    inner: Arc<LatestSlotInner<T>>,
}

impl<T> Clone for LatestWriter<T> {
    fn clone(&self) -> Self {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.writer_count += 1;
        drop(st);

        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Drop for LatestWriter<T> {
    fn drop(&mut self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.writer_count = st.writer_count.saturating_sub(1);

        if st.writer_count == 0 {
            st.writers_closed = true;
            self.inner.closed.store(true, Ordering::Release);
            self.inner.changed_cv.notify_all();
        }
    }
}

impl<T> LatestWriter<T> {
    /// Publish `value` without blocking, overwriting any unread stale frame and returning its
    /// monotonic generation counter.
    #[inline]
    pub fn publish(&self, value: T) -> u64 {
        self.inner.publish(value)
    }

    /// Latest published generation counter (`0` before the first publish).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Explicitly close this slot and wake all waiting readers.
    #[inline]
    pub fn close(&self) {
        self.inner.close();
    }

    /// Returns `true` if this slot has been closed.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }
}

/// Consumer endpoint of a split [`LatestSlot`].
#[derive(Debug)]
pub struct LatestReader<T> {
    inner: Arc<LatestSlotInner<T>>,
}

impl<T> Clone for LatestReader<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> LatestReader<T> {
    /// Atomically take the latest unread `(generation, value)` if one is parked, or `None`.
    #[inline]
    pub fn take_latest(&self) -> Option<(u64, T)> {
        self.inner.take_latest()
    }

    /// Wait without spinning until a value newer than `last_seen_gen` arrives, or return `None`
    /// if `cancel` triggers (or expires) or all writers close.
    #[inline]
    pub fn wait_latest(&self, last_seen_gen: u64, cancel: &CancelToken) -> Option<(u64, T)> {
        self.inner.wait_latest_inner(last_seen_gen, cancel, None)
    }

    /// Wait without spinning for a value newer than `last_seen_gen` while honoring `ctx`'s
    /// [`PauseBarrier`], [`CancelToken`], and deadline.
    #[inline]
    pub fn wait_latest_with_context(
        &self,
        last_seen_gen: u64,
        ctx: &ExecutionContext,
    ) -> Option<(u64, T)> {
        if ctx.check_checkpoint().is_err() {
            return None;
        }

        self.inner
            .wait_latest_inner(last_seen_gen, ctx.cancel_token(), ctx.deadline())
    }

    /// Latest published generation counter (`0` before the first publish).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Returns `true` when an unread value is currently parked in the slot.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.inner.has_value.load(Ordering::Acquire)
    }

    /// Explicitly close this slot and wake all waiting readers.
    #[inline]
    pub fn close(&self) {
        self.inner.close();
    }

    /// Returns `true` if this slot has been closed.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }
}

/// Construct a new [`LatestSlot`] split into `(LatestWriter<T>, LatestReader<T>)`.
#[inline]
pub fn latest_slot<T>() -> (LatestWriter<T>, LatestReader<T>) {
    LatestSlot::new().split()
}
