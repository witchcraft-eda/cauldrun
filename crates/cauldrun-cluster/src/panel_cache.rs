//! Caracal-style receiver-side single-transfer panel buffer ([`SingleTransferPanelBuffer`]) and
//! zero-copy shared [`PanelLease`] handles for distributed / multi-GPU right-looking sparse
//! factorization updates.
//!
//! Concurrent requests on a receiver node/device for the same remote source panel
//! `(panel_id, epoch)` are deduplicated so the panel transfers **strictly once** over the
//! network/interconnect. Every local target-block update receives a zero-copy `Arc<[u8]>` lease
//! (with zero heap allocations on the warm hit path), and the slot is released immediately the
//! instant the last expected consumer drops its lease (`expected_uses` reaches `0`).
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Condvar, Mutex};

/// Unique key identifying one remote source panel version `(panel_id, epoch)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PanelKey {
    /// Logical source panel / supernode column identifier.
    pub panel_id: u64,
    /// Factorization epoch or step generation disambiguating panel reuse across sweeps.
    pub epoch: u64,
}

impl PanelKey {
    /// Construct a [`PanelKey`] from `(panel_id, epoch)`.
    #[inline]
    pub const fn new(panel_id: u64, epoch: u64) -> Self {
        Self { panel_id, epoch }
    }
}

/// Snapshot of deduplication, transfer, and memory residency telemetry for
/// [`SingleTransferPanelBuffer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelCacheStats {
    /// Total distinct remote panel transfers completed.
    pub transfers: u64,
    /// Total zero-copy cache hits served without transferring again.
    pub hits: u64,
    /// Total concurrent callers coalesced onto an already in-flight panel transfer.
    pub dedup_waits: u64,
    /// Total panel slots automatically evicted when their `expected_uses` refcount reached `0`.
    pub evictions: u64,
    /// Number of panels currently resident in the buffer.
    pub resident_panels: usize,
    /// Total panel payload bytes currently resident in the buffer.
    pub resident_bytes: u64,
    /// Peak resident bytes observed over the lifetime of the buffer.
    pub peak_resident_bytes: u64,
    /// Cumulative panel bytes fetched via remote transfers.
    pub bytes_transferred: u64,
    /// Cumulative duplicate transfer bytes avoided via deduplication and cache hits.
    pub bytes_saved: u64,
}

enum SlotState {
    InFlight,
    Ready(Arc<[u8]>),
}

struct PanelSlot {
    state: SlotState,
    expected_uses: usize,
    claims_issued: usize,
    remaining_drops: usize,
    byte_len: u64,
}

struct BufferState {
    slots: HashMap<PanelKey, PanelSlot>,
    stats: PanelCacheStats,
}

struct PanelBufferInner {
    state: Mutex<BufferState>,
    ready_cvar: Condvar,
}

impl PanelBufferInner {
    fn release_lease(&self, key: PanelKey) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let should_evict = match guard.slots.get_mut(&key) {
            Some(slot) => {
                slot.remaining_drops = slot.remaining_drops.saturating_sub(1);
                slot.remaining_drops == 0
            }
            None => false,
        };

        if should_evict && let Some(removed) = guard.slots.remove(&key) {
            guard.stats.evictions = guard.stats.evictions.saturating_add(1);
            guard.stats.resident_panels = guard.stats.resident_panels.saturating_sub(1);
            guard.stats.resident_bytes =
                guard.stats.resident_bytes.saturating_sub(removed.byte_len);
        }
    }
}

/// Zero-copy shared lease to a resident remote panel stored inside [`SingleTransferPanelBuffer`].
///
/// Dropping the final expected consumer's [`PanelLease`] immediately evicts and releases the
/// panel's buffer slot.
pub struct PanelLease {
    inner: Arc<PanelBufferInner>,
    key: PanelKey,
    data: Arc<[u8]>,
}

impl PanelLease {
    /// Key `(panel_id, epoch)` identifying this leased panel.
    #[inline]
    pub const fn key(&self) -> PanelKey {
        self.key
    }

    /// Borrow the leased panel payload as a zero-copy byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Borrow the underlying shared `Arc<[u8]>` backing this panel lease.
    #[inline]
    pub const fn as_arc(&self) -> &Arc<[u8]> {
        &self.data
    }

    /// Length of the leased panel payload in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Return `true` if the leased panel payload is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl Deref for PanelLease {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl AsRef<[u8]> for PanelLease {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

impl std::fmt::Debug for PanelLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PanelLease")
            .field("key", &self.key)
            .field("len", &self.data.len())
            .finish()
    }
}

impl Drop for PanelLease {
    #[inline]
    fn drop(&mut self) {
        self.inner.release_lease(self.key);
    }
}

/// Panic- and error-safe RAII cleanup guard ensuring an aborted in-flight fetch always removes
/// its slot and wakes every waiting consumer thread.
struct InFlightGuard<'a> {
    inner: &'a PanelBufferInner,
    key: PanelKey,
    completed: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.slots.get(&self.key)
            && matches!(slot.state, SlotState::InFlight)
        {
            guard.slots.remove(&self.key);
            self.inner.ready_cvar.notify_all();
        }
    }
}

/// Caracal-style receiver-side single-transfer panel buffer for multi-GPU and cluster
/// right-looking sparse updates.
///
/// - Deduplicates concurrent and sequential requests for `(panel_id, epoch)` so each remote panel
///   is transferred **strictly once** per receiver node/device.
/// - Serves zero-copy `Arc<[u8]>` [`PanelLease`] handles with **zero heap allocations** on the
///   warm hit path.
/// - Automatically releases each panel slot the moment its final expected consumer drops its
///   [`PanelLease`] (`expected_uses` refcount reaches `0`).
#[derive(Clone)]
pub struct SingleTransferPanelBuffer {
    inner: Arc<PanelBufferInner>,
}

impl Default for SingleTransferPanelBuffer {
    fn default() -> Self {
        Self::with_capacity(64)
    }
}

impl std::fmt::Debug for SingleTransferPanelBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("SingleTransferPanelBuffer")
            .field("resident_panels", &stats.resident_panels)
            .field("resident_bytes", &stats.resident_bytes)
            .field("transfers", &stats.transfers)
            .field("hits", &stats.hits)
            .finish()
    }
}

impl SingleTransferPanelBuffer {
    /// Create a [`SingleTransferPanelBuffer`] with default initial slot capacity (`64`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`SingleTransferPanelBuffer`] with pre-allocated slot table capacity `capacity`
    /// so steady-state panel hits and bounded working sets incur zero hash-table reallocations.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Arc::new(PanelBufferInner {
                state: Mutex::new(BufferState {
                    slots: HashMap::with_capacity(capacity),
                    stats: PanelCacheStats::default(),
                }),
                ready_cvar: Condvar::new(),
            }),
        }
    }

    /// Acquire a zero-copy [`PanelLease`] for `key = (panel_id, epoch)`, invoking `fetch`
    /// **strictly once** across all concurrent or sequential consumers targeting that panel.
    ///
    /// `expected_uses` specifies the total number of local target-block updates expected to lease
    /// this panel (clamped to `>= 1`). Once all `expected_uses` leases have been acquired and
    /// dropped, the buffer immediately evicts the panel slot and releases its memory.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `fetch`. On error (or panic), the in-flight reservation is
    /// rolled back and any coalesced waiting threads are woken cleanly so they can retry.
    pub fn get_or_fetch<B, E, F>(
        &self,
        key: PanelKey,
        expected_uses: usize,
        fetch: F,
    ) -> Result<PanelLease, E>
    where
        B: Into<Arc<[u8]>>,
        F: FnOnce() -> Result<B, E>,
    {
        let uses = expected_uses.max(1);
        let mut fetch_opt = Some(fetch);

        loop {
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());

            if let Some(slot) = guard.slots.get_mut(&key) {
                match &slot.state {
                    SlotState::Ready(data) => {
                        let arc = Arc::clone(data);
                        let byte_len = slot.byte_len;
                        account_consumer_claim(slot);

                        guard.stats.hits = guard.stats.hits.saturating_add(1);
                        guard.stats.bytes_saved = guard.stats.bytes_saved.saturating_add(byte_len);

                        return Ok(PanelLease {
                            inner: Arc::clone(&self.inner),
                            key,
                            data: arc,
                        });
                    }
                    SlotState::InFlight => {
                        guard.stats.dedup_waits = guard.stats.dedup_waits.saturating_add(1);

                        while matches!(
                            guard.slots.get(&key).map(|s| &s.state),
                            Some(SlotState::InFlight)
                        ) {
                            guard = self
                                .inner
                                .ready_cvar
                                .wait(guard)
                                .unwrap_or_else(|e| e.into_inner());
                        }

                        continue;
                    }
                }
            }

            let Some(fetch_fn) = fetch_opt.take() else {
                // Only unreachable unless the fetch closure was already consumed in this loop.
                unreachable!("SingleTransferPanelBuffer fetch closure consumed twice");
            };

            guard.slots.insert(
                key,
                PanelSlot {
                    state: SlotState::InFlight,
                    expected_uses: uses,
                    claims_issued: 1,
                    remaining_drops: uses,
                    byte_len: 0,
                },
            );
            drop(guard);

            let mut flight_guard = InFlightGuard {
                inner: &self.inner,
                key,
                completed: false,
            };

            let fetched = fetch_fn()?;
            let arc: Arc<[u8]> = fetched.into();
            let byte_len = arc.len() as u64;

            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = guard.slots.get_mut(&key) {
                slot.state = SlotState::Ready(Arc::clone(&arc));
                slot.byte_len = byte_len;
            }

            guard.stats.transfers = guard.stats.transfers.saturating_add(1);
            guard.stats.bytes_transferred = guard.stats.bytes_transferred.saturating_add(byte_len);
            guard.stats.resident_panels = guard.stats.resident_panels.saturating_add(1);
            guard.stats.resident_bytes = guard.stats.resident_bytes.saturating_add(byte_len);

            if guard.stats.resident_bytes > guard.stats.peak_resident_bytes {
                guard.stats.peak_resident_bytes = guard.stats.resident_bytes;
            }

            flight_guard.completed = true;
            self.inner.ready_cvar.notify_all();

            return Ok(PanelLease {
                inner: Arc::clone(&self.inner),
                key,
                data: arc,
            });
        }
    }

    /// Zero-allocation fast path acquiring a [`PanelLease`] only if `key` is already resident.
    ///
    /// Returns `None` if `key` is absent or currently in flight.
    #[inline]
    pub fn try_acquire(&self, key: PanelKey) -> Option<PanelLease> {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = guard.slots.get_mut(&key)?;

        let arc = match &slot.state {
            SlotState::Ready(data) => Arc::clone(data),
            SlotState::InFlight => return None,
        };

        let byte_len = slot.byte_len;
        account_consumer_claim(slot);

        guard.stats.hits = guard.stats.hits.saturating_add(1);
        guard.stats.bytes_saved = guard.stats.bytes_saved.saturating_add(byte_len);

        Some(PanelLease {
            inner: Arc::clone(&self.inner),
            key,
            data: arc,
        })
    }

    /// Pre-insert an already-received panel payload into the buffer for `expected_uses` upcoming
    /// local consumers (zero copy if `data` is already an `Arc<[u8]>`).
    ///
    /// Returns `true` if newly inserted, or `false` if `key` was already present.
    pub fn insert_panel(
        &self,
        key: PanelKey,
        data: impl Into<Arc<[u8]>>,
        expected_uses: usize,
    ) -> bool {
        let uses = expected_uses.max(1);
        let arc: Arc<[u8]> = data.into();
        let byte_len = arc.len() as u64;

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.slots.contains_key(&key) {
            return false;
        }

        guard.slots.insert(
            key,
            PanelSlot {
                state: SlotState::Ready(arc),
                expected_uses: uses,
                claims_issued: 0,
                remaining_drops: uses,
                byte_len,
            },
        );

        guard.stats.transfers = guard.stats.transfers.saturating_add(1);
        guard.stats.bytes_transferred = guard.stats.bytes_transferred.saturating_add(byte_len);
        guard.stats.resident_panels = guard.stats.resident_panels.saturating_add(1);
        guard.stats.resident_bytes = guard.stats.resident_bytes.saturating_add(byte_len);

        if guard.stats.resident_bytes > guard.stats.peak_resident_bytes {
            guard.stats.peak_resident_bytes = guard.stats.resident_bytes;
        }

        self.inner.ready_cvar.notify_all();
        true
    }

    /// Return `true` if `key` is currently resident and ready in this buffer.
    pub fn contains(&self, key: PanelKey) -> bool {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        matches!(
            guard.slots.get(&key).map(|s| &s.state),
            Some(SlotState::Ready(_))
        )
    }

    /// Number of ready panels currently retained in this buffer.
    pub fn resident_panels(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .resident_panels
    }

    /// Total payload bytes across all panels currently retained in this buffer.
    pub fn resident_bytes(&self) -> u64 {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .resident_bytes
    }

    /// Snapshot current transfer, deduplication, eviction, and residency telemetry.
    pub fn stats(&self) -> PanelCacheStats {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
    }

    /// Drop all resident slots (useful when aborting a distributed factorization early).
    ///
    /// Existing outstanding [`PanelLease`] handles remain valid through their shared `Arc<[u8]>`.
    pub fn clear(&self) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.slots.clear();
        guard.stats.resident_panels = 0;
        guard.stats.resident_bytes = 0;
        self.inner.ready_cvar.notify_all();
    }
}

#[inline]
fn account_consumer_claim(slot: &mut PanelSlot) {
    if slot.claims_issued < slot.expected_uses {
        slot.claims_issued += 1;
    } else {
        // Extra consumer arrived while panel was still resident: keep it alive until this extra
        // lease also drops so refcounting never underflows or evicts prematurely.
        slot.claims_issued = slot.claims_issued.saturating_add(1);
        slot.remaining_drops = slot.remaining_drops.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn concurrent_panel_requests_transfer_strictly_once_and_evict_on_last_drop() {
        let cache = SingleTransferPanelBuffer::with_capacity(16);
        let key = PanelKey::new(42, 7);
        let consumers = 8usize;
        let fetches = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(consumers));
        let hold_barrier = Arc::new(Barrier::new(consumers));

        let mut ptrs = Vec::new();
        let handles: Vec<_> = (0..consumers)
            .map(|_| {
                let cache = cache.clone();
                let fetches = Arc::clone(&fetches);
                let barrier = Arc::clone(&barrier);
                let hold_barrier = Arc::clone(&hold_barrier);

                thread::spawn(move || {
                    barrier.wait();

                    let lease = cache
                        .get_or_fetch(key, consumers, || -> Result<Vec<u8>, ()> {
                            fetches.fetch_add(1, Ordering::SeqCst);
                            thread::sleep(std::time::Duration::from_millis(10));
                            Ok(vec![0xABu8; 4096])
                        })
                        .expect("panel lease");

                    assert_eq!(lease.len(), 4096);
                    assert_eq!(lease[0], 0xAB);
                    let ptr = lease.as_ptr() as usize;

                    hold_barrier.wait();
                    assert!(cache.contains(key));
                    ptr
                })
            })
            .collect();

        for h in handles {
            ptrs.push(h.join().expect("join consumer"));
        }

        // All 8 consumers shared the exact same zero-copy backing buffer!
        assert!(ptrs.iter().all(|&p| p == ptrs[0]));
        assert_eq!(fetches.load(Ordering::SeqCst), 1);

        // Immediately evicted once the last expected consumer dropped its lease.
        assert!(!cache.contains(key));
        assert_eq!(cache.resident_panels(), 0);
        assert_eq!(cache.resident_bytes(), 0);

        let stats = cache.stats();
        assert_eq!(stats.transfers, 1);
        assert_eq!(stats.hits, (consumers - 1) as u64);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.bytes_transferred, 4096);
        assert_eq!(stats.bytes_saved, 4096 * (consumers - 1) as u64);
    }

    #[test]
    fn failed_fetch_rolls_back_inflight_slot_so_waiting_consumer_can_succeed() {
        let cache = SingleTransferPanelBuffer::with_capacity(8);
        let key = PanelKey::new(9, 1);

        let err: Result<PanelLease, &str> =
            cache.get_or_fetch(key, 2, || Err::<Vec<u8>, &str>("link reset"));
        assert_eq!(err.unwrap_err(), "link reset");
        assert!(!cache.contains(key));

        let l1 = cache
            .get_or_fetch(key, 2, || Ok::<_, &str>(vec![7u8; 256]))
            .expect("retry succeeds");
        let l2 = cache.try_acquire(key).expect("second consumer hits");
        assert_eq!(l1.as_ptr(), l2.as_ptr());

        drop(l1);
        assert!(cache.contains(key));

        drop(l2);
        assert!(!cache.contains(key));
    }
}
