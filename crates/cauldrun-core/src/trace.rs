//! Opt-in, zero-cost runtime tracing ring buffer and Chrome Trace (`trace_event` JSON) exporter.
//!
//! When the `trace` Cargo feature is **disabled** (the default), every recording entry point
//! compiles down to an empty `#[inline(always)]` no-op with zero static buffer footprint, zero
//! atomic operations, and zero runtime overhead.
//!
//! When the `trace` feature is **enabled**, events from `cauldrun-scheduler` (lane dispatches,
//! work steals, worker parks, `Sme2Governor` acquisitions/waits, and `HardwareArbiter` interactive
//! lease windows) and GPU backends (such as `cauldrun-metal` hardware `GPUStartTime`/`GPUEndTime`
//! slices) are recorded into a fixed-size, allocation-free, lock-free seqlock ring buffer and can
//! be exported via [`export_chrome_trace_json`].
#![forbid(unsafe_code)]

/// Category of an emitted runtime trace event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TraceEventKind {
    /// Parallel lane dispatch span (`WorkScheduler`).
    Dispatch = 1,
    /// Work-stealing transfer from a victim lane.
    WorkSteal = 2,
    /// Worker thread parked waiting for work.
    WorkerPark = 3,
    /// Matrix coprocessor (`SME2`) permit acquired.
    Sme2Acquire = 4,
    /// Blocking contention wait for a matrix coprocessor (`SME2`) permit.
    Sme2Wait = 5,
    /// Interactive activity lease became active on `HardwareArbiter`.
    InteractiveLeaseStart = 6,
    /// Interactive activity lease released on `HardwareArbiter`.
    InteractiveLeaseEnd = 7,
    /// GPU compute command buffer execution slice (with optional hardware GPU timestamps).
    GpuSlice = 8,
}

impl TraceEventKind {
    #[cfg(all(feature = "trace", feature = "std"))]
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Dispatch),
            2 => Some(Self::WorkSteal),
            3 => Some(Self::WorkerPark),
            4 => Some(Self::Sme2Acquire),
            5 => Some(Self::Sme2Wait),
            6 => Some(Self::InteractiveLeaseStart),
            7 => Some(Self::InteractiveLeaseEnd),
            8 => Some(Self::GpuSlice),
            _ => None,
        }
    }

    /// Stable Chrome Trace event name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dispatch => "dispatch",
            Self::WorkSteal => "work_steal",
            Self::WorkerPark => "worker_park",
            Self::Sme2Acquire => "sme2_acquire",
            Self::Sme2Wait => "sme2_wait",
            Self::InteractiveLeaseStart => "interactive_lease_start",
            Self::InteractiveLeaseEnd => "interactive_lease_end",
            Self::GpuSlice => "gpu_slice",
        }
    }

    /// Stable Chrome Trace category.
    #[inline]
    pub const fn category(self) -> &'static str {
        match self {
            Self::Dispatch | Self::WorkSteal | Self::WorkerPark => "scheduler",
            Self::Sme2Acquire | Self::Sme2Wait => "coprocessor",
            Self::InteractiveLeaseStart | Self::InteractiveLeaseEnd => "arbiter",
            Self::GpuSlice => "gpu",
        }
    }

    /// True if this event kind represents a duration span (`"ph":"X"`), false for an instant (`"ph":"i"`).
    #[inline]
    pub const fn is_span(self) -> bool {
        matches!(
            self,
            Self::Dispatch | Self::WorkerPark | Self::Sme2Wait | Self::GpuSlice
        )
    }
}

/// Snapshot of a single recorded runtime trace event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceEvent {
    /// Monotonic timestamp relative to the trace epoch, in nanoseconds.
    pub ts_ns: u64,
    /// Event duration in nanoseconds (`0` for instant events).
    pub dur_ns: u64,
    /// Dense thread identifier assigned to the emitting thread.
    pub tid: u64,
    /// Kind of runtime event.
    pub kind: TraceEventKind,
    /// Event-specific primary argument (e.g. lane ID, priority, or sliced flag).
    pub arg: u32,
    /// Event-specific auxiliary 64-bit payload (e.g. item count, victim lane, or TTL ms).
    pub aux: u64,
    /// Optional raw hardware timestamp start bits (`f64::to_bits()`, `0` when absent).
    pub hw_start_bits: u64,
    /// Optional raw hardware timestamp end bits (`f64::to_bits()`, `0` when absent).
    pub hw_end_bits: u64,
}

/// Returns `true` when the `trace` feature is compiled in and active.
#[inline(always)]
pub const fn trace_enabled() -> bool {
    cfg!(all(feature = "trace", feature = "std"))
}

#[cfg(all(feature = "trace", feature = "std"))]
mod imp {
    use super::{TraceEvent, TraceEventKind};
    use std::fmt::Write as _;
    use std::string::String;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
    use std::thread_local;
    use std::time::Instant;
    use std::vec::Vec;

    const RING_CAPACITY: usize = 8192;
    const RING_MASK: usize = RING_CAPACITY - 1;

    struct TraceSlot {
        /// Even `seq` (`seq == 2 * gen`, `> 0`) = readable snapshot; odd `seq` = writer active.
        seq: AtomicU64,
        ts_ns: AtomicU64,
        dur_ns: AtomicU64,
        tid: AtomicU64,
        kind: AtomicU32,
        arg: AtomicU32,
        aux: AtomicU64,
        hw_start_bits: AtomicU64,
        hw_end_bits: AtomicU64,
    }

    impl TraceSlot {
        const fn new() -> Self {
            Self {
                seq: AtomicU64::new(0),
                ts_ns: AtomicU64::new(0),
                dur_ns: AtomicU64::new(0),
                tid: AtomicU64::new(0),
                kind: AtomicU32::new(0),
                arg: AtomicU32::new(0),
                aux: AtomicU64::new(0),
                hw_start_bits: AtomicU64::new(0),
                hw_end_bits: AtomicU64::new(0),
            }
        }
    }

    static RING: [TraceSlot; RING_CAPACITY] = [const { TraceSlot::new() }; RING_CAPACITY];
    static WRITE_CURSOR: AtomicUsize = AtomicUsize::new(0);
    static NEXT_TID: AtomicU64 = AtomicU64::new(1);
    static TRACE_EPOCH: OnceLock<Instant> = OnceLock::new();

    thread_local! {
        static THREAD_TRACE_ID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn current_tid() -> u64 {
        THREAD_TRACE_ID.with(|&id| id)
    }

    #[inline]
    pub(super) fn now_ns() -> u64 {
        let base = TRACE_EPOCH.get_or_init(Instant::now);
        base.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_event(
        kind: TraceEventKind,
        ts_ns: u64,
        dur_ns: u64,
        arg: u32,
        aux: u64,
        hw_start_bits: u64,
        hw_end_bits: u64,
    ) {
        let idx = WRITE_CURSOR.fetch_add(1, Ordering::Relaxed) & RING_MASK;
        let slot = &RING[idx];

        let prev = slot.seq.load(Ordering::Relaxed);
        if (prev & 1) != 0 {
            return;
        }
        if slot
            .seq
            .compare_exchange(
                prev,
                prev.wrapping_add(1),
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }

        let tid = current_tid();
        slot.ts_ns.store(ts_ns, Ordering::Relaxed);
        slot.dur_ns.store(dur_ns, Ordering::Relaxed);
        slot.tid.store(tid, Ordering::Relaxed);
        slot.kind.store(kind as u32, Ordering::Relaxed);
        slot.arg.store(arg, Ordering::Relaxed);
        slot.aux.store(aux, Ordering::Relaxed);
        slot.hw_start_bits.store(hw_start_bits, Ordering::Relaxed);
        slot.hw_end_bits.store(hw_end_bits, Ordering::Relaxed);

        let next_even = prev.wrapping_add(2);
        let published = if next_even == 0 { 2 } else { next_even };
        slot.seq.store(published, Ordering::Release);
    }

    /// RAII duration span that emits one complete (`"ph":"X"`) trace event on `Drop`.
    pub struct TraceSpan {
        kind: TraceEventKind,
        start_ns: u64,
        arg: u32,
        aux: u64,
    }

    impl TraceSpan {
        /// Start a timed trace span.
        #[inline]
        pub fn enter(kind: TraceEventKind, arg: u32, aux: u64) -> Self {
            Self {
                kind,
                start_ns: now_ns(),
                arg,
                aux,
            }
        }
    }

    impl Drop for TraceSpan {
        #[inline]
        fn drop(&mut self) {
            let end_ns = now_ns();
            let dur_ns = end_ns.saturating_sub(self.start_ns);
            push_event(self.kind, self.start_ns, dur_ns, self.arg, self.aux, 0, 0);
        }
    }

    /// Record an instant trace event (`"ph":"i"`).
    #[inline]
    pub fn record_instant(kind: TraceEventKind, arg: u32, aux: u64) {
        push_event(kind, now_ns(), 0, arg, aux, 0, 0);
    }

    /// Record a completed GPU command-buffer slice with optional hardware GPU timestamps.
    #[inline]
    pub fn record_gpu_slice(
        gpu_start_s: f64,
        gpu_end_s: f64,
        effective_elapsed_us: u64,
        sliced: bool,
    ) {
        let dur_ns = if gpu_start_s > 0.0 && gpu_end_s >= gpu_start_s {
            let delta = (gpu_end_s - gpu_start_s) * 1e9;
            if delta.is_finite() && delta >= 0.0 {
                delta.min(u64::MAX as f64) as u64
            } else {
                effective_elapsed_us.saturating_mul(1_000)
            }
        } else {
            effective_elapsed_us.saturating_mul(1_000)
        };

        let end_ns = now_ns();
        let start_ns = end_ns.saturating_sub(dur_ns);
        let hw_start_bits = if gpu_start_s > 0.0 {
            gpu_start_s.to_bits()
        } else {
            0
        };
        let hw_end_bits = if gpu_end_s > 0.0 {
            gpu_end_s.to_bits()
        } else {
            0
        };

        push_event(
            TraceEventKind::GpuSlice,
            start_ns,
            dur_ns,
            u32::from(sliced),
            effective_elapsed_us,
            hw_start_bits,
            hw_end_bits,
        );
    }

    /// Clear all buffered trace events in the ring buffer.
    pub fn reset_trace() {
        for slot in &RING {
            loop {
                let s = slot.seq.load(Ordering::Acquire);
                if s == 0 {
                    break;
                }
                if (s & 1) != 0 {
                    std::hint::spin_loop();
                    continue;
                }
                if slot
                    .seq
                    .compare_exchange_weak(s, 0, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            }
        }
        WRITE_CURSOR.store(0, Ordering::Relaxed);
    }

    /// Take a tear-free, timestamp-sorted snapshot of all currently buffered trace events.
    pub fn snapshot_trace_events() -> Vec<TraceEvent> {
        let mut out = Vec::new();

        for slot in &RING {
            let s1 = slot.seq.load(Ordering::Acquire);
            if s1 == 0 || (s1 & 1) != 0 {
                continue;
            }

            let ts_ns = slot.ts_ns.load(Ordering::Relaxed);
            let dur_ns = slot.dur_ns.load(Ordering::Relaxed);
            let tid = slot.tid.load(Ordering::Relaxed);
            let kind_raw = slot.kind.load(Ordering::Relaxed);
            let arg = slot.arg.load(Ordering::Relaxed);
            let aux = slot.aux.load(Ordering::Relaxed);
            let hw_start_bits = slot.hw_start_bits.load(Ordering::Relaxed);
            let hw_end_bits = slot.hw_end_bits.load(Ordering::Relaxed);

            fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Acquire);
            if s1 != s2 {
                continue;
            }

            if let Some(kind) = TraceEventKind::from_u32(kind_raw) {
                out.push(TraceEvent {
                    ts_ns,
                    dur_ns,
                    tid,
                    kind,
                    arg,
                    aux,
                    hw_start_bits,
                    hw_end_bits,
                });
            }
        }

        out.sort_by_key(|e| (e.ts_ns, e.tid));
        out
    }

    /// Export all currently buffered trace events in zero-dependency Chrome Trace (`trace_event`)
    /// JSON format compatible with `chrome://tracing` and Perfetto UI.
    pub fn export_chrome_trace_json() -> String {
        let events = snapshot_trace_events();
        let pid = std::process::id();
        let mut json = String::with_capacity(32 + events.len() * 144);
        json.push_str("{\"traceEvents\":[");

        for (i, ev) in events.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }

            let ts_us = (ev.ts_ns as f64) * 1e-3;
            let dur_us = (ev.dur_ns as f64) * 1e-3;

            if ev.kind.is_span() {
                let _ = write!(
                    json,
                    "{{\"name\":\"{}\",\"cat\":\"{}\",\"ph\":\"X\",\"pid\":{},\"tid\":{},\"ts\":{:.3},\"dur\":{:.3},\"args\":{{\"arg\":{},\"aux\":{}",
                    ev.kind.name(),
                    ev.kind.category(),
                    pid,
                    ev.tid,
                    ts_us,
                    dur_us,
                    ev.arg,
                    ev.aux,
                );
                if ev.hw_start_bits != 0 && ev.hw_end_bits != 0 {
                    let s0 = f64::from_bits(ev.hw_start_bits);
                    let s1 = f64::from_bits(ev.hw_end_bits);
                    if s0.is_finite() && s1.is_finite() {
                        let _ = write!(json, ",\"gpu_start_s\":{s0:.9},\"gpu_end_s\":{s1:.9}");
                    }
                }
                json.push_str("}}");
            } else {
                let _ = write!(
                    json,
                    "{{\"name\":\"{}\",\"cat\":\"{}\",\"ph\":\"i\",\"s\":\"t\",\"pid\":{},\"tid\":{},\"ts\":{:.3},\"args\":{{\"arg\":{},\"aux\":{}}}}}",
                    ev.kind.name(),
                    ev.kind.category(),
                    pid,
                    ev.tid,
                    ts_us,
                    ev.arg,
                    ev.aux,
                );
            }
        }

        json.push_str("]}");
        json
    }
}

#[cfg(not(all(feature = "trace", feature = "std")))]
mod imp {
    #[cfg(feature = "alloc")]
    use super::TraceEvent;
    use super::TraceEventKind;

    /// Zero-sized no-op trace span when the `trace` feature is disabled.
    pub struct TraceSpan;

    impl TraceSpan {
        /// No-op span constructor compiled away when `trace` is disabled.
        #[inline(always)]
        pub const fn enter(_kind: TraceEventKind, _arg: u32, _aux: u64) -> Self {
            Self
        }
    }

    /// No-op instant event recorder compiled away when `trace` is disabled.
    #[inline(always)]
    pub const fn record_instant(_kind: TraceEventKind, _arg: u32, _aux: u64) {}

    /// No-op GPU slice recorder compiled away when `trace` is disabled.
    #[inline(always)]
    pub const fn record_gpu_slice(
        _gpu_start_s: f64,
        _gpu_end_s: f64,
        _effective_elapsed_us: u64,
        _sliced: bool,
    ) {
    }

    /// No-op trace buffer reset when `trace` is disabled.
    #[inline(always)]
    pub const fn reset_trace() {}

    /// Always returns an empty vector when `trace` is disabled.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub fn snapshot_trace_events() -> alloc::vec::Vec<TraceEvent> {
        alloc::vec::Vec::new()
    }

    /// Always returns an empty Chrome Trace JSON document when `trace` is disabled.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub fn export_chrome_trace_json() -> alloc::string::String {
        alloc::string::String::from("{\"traceEvents\":[]}")
    }
}

pub use imp::{TraceSpan, record_gpu_slice, record_instant, reset_trace};

#[cfg(any(feature = "alloc", all(feature = "trace", feature = "std")))]
pub use imp::{export_chrome_trace_json, snapshot_trace_events};

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn trace_ring_and_chrome_json_exporter_work_and_compile_out_cleanly() {
        reset_trace();

        {
            let _span = TraceSpan::enter(TraceEventKind::Dispatch, 1, 256);
            record_instant(TraceEventKind::WorkSteal, 2, 0);
            record_instant(TraceEventKind::Sme2Acquire, 2, 0);
            record_instant(TraceEventKind::InteractiveLeaseStart, 1, 150);
            record_instant(TraceEventKind::InteractiveLeaseEnd, 0, 0);
            record_gpu_slice(100.001_000, 100.001_250, 250, true);
        }

        let events = snapshot_trace_events();
        let json = export_chrome_trace_json();

        assert!(json.starts_with("{\"traceEvents\":["));
        assert!(json.ends_with("]}"));

        if trace_enabled() {
            assert!(events.len() >= 6);
            assert!(json.contains("\"name\":\"dispatch\""));
            assert!(json.contains("\"name\":\"work_steal\""));
            assert!(json.contains("\"name\":\"sme2_acquire\""));
            assert!(json.contains("\"name\":\"interactive_lease_start\""));
            assert!(json.contains("\"name\":\"gpu_slice\""));
            assert!(json.contains("\"gpu_start_s\":100.001000000"));
            assert!(json.contains("\"gpu_end_s\":100.001250000"));
        } else {
            assert!(events.is_empty());
            assert_eq!(json, "{\"traceEvents\":[]}");
            assert_eq!(core::mem::size_of::<TraceSpan>(), 0);
        }
    }
}
