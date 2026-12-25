//! Integration tests for CR09: opt-in zero-cost tracing across `WorkScheduler`, `Sme2Governor`,
//! and `HardwareArbiter`, plus Chrome Trace JSON output validation and backend-neutral
//! `DeviceScheduler` trait verification.

use cauldrun_core::accelerator::{DeviceScheduler, JobPriority};
use cauldrun_core::trace::{
    TraceEventKind, TraceSpan, export_chrome_trace_json, reset_trace, snapshot_trace_events,
    trace_enabled,
};
use cauldrun_scheduler::{HardwareArbiter, SchedulerPolicy, Sme2Governor, WorkScheduler};
use std::time::Duration;

#[test]
fn end_to_end_trace_records_scheduler_sme2_and_arbiter_events_when_enabled() {
    reset_trace();

    let sched = WorkScheduler::isolated(4);
    let data = vec![0usize; 512];
    sched
        .interactive()
        .grain(8)
        .for_each_index(data.len(), |i, _| {
            let _ = std::hint::black_box(i.wrapping_mul(2654435761));
        })
        .expect("dispatch completes");

    let gov = Sme2Governor::with_limit(2);
    let p = gov.try_acquire().expect("acquire sme2 permit");
    drop(p);

    let arbiter = HardwareArbiter::with_policy(SchedulerPolicy::default_for_host().clone());
    let lease = arbiter.acquire_interactive_lease("trace-ui", Duration::from_millis(100));
    drop(lease);

    let events = snapshot_trace_events();
    let json = export_chrome_trace_json();

    assert!(json.starts_with("{\"traceEvents\":["));
    assert!(json.ends_with("]}"));

    if trace_enabled() {
        assert!(
            events.iter().any(|e| e.kind == TraceEventKind::Dispatch),
            "expected at least one Dispatch trace event"
        );
        assert!(
            events.iter().any(|e| e.kind == TraceEventKind::Sme2Acquire),
            "expected at least one Sme2Acquire trace event"
        );
        assert!(
            events
                .iter()
                .any(|e| e.kind == TraceEventKind::InteractiveLeaseStart),
            "expected InteractiveLeaseStart trace event"
        );
        assert!(
            events
                .iter()
                .any(|e| e.kind == TraceEventKind::InteractiveLeaseEnd),
            "expected InteractiveLeaseEnd trace event"
        );

        assert!(json.contains("\"name\":\"dispatch\""));
        assert!(json.contains("\"name\":\"sme2_acquire\""));
        assert!(json.contains("\"name\":\"interactive_lease_start\""));
        assert!(json.contains("\"name\":\"interactive_lease_end\""));
        assert!(json.contains("\"ph\":\"X\""));
        assert!(json.contains("\"ph\":\"i\""));
    } else {
        assert!(events.is_empty());
        assert_eq!(json, "{\"traceEvents\":[]}");
        assert_eq!(std::mem::size_of::<TraceSpan>(), 0);
    }
}

#[test]
fn hardware_arbiter_implements_backend_neutral_device_scheduler_trait() {
    let arbiter = HardwareArbiter::with_policy(SchedulerPolicy::default_for_host().clone());
    let dev: &dyn DeviceScheduler = &arbiter;

    // Unleased: batch work receives unthrottled (None) slice budget.
    assert_eq!(dev.slice_budget(JobPriority::Batch), None);
    dev.record_unchunked();
    assert_eq!(arbiter.stats().metal_unchunked_dispatches, 1);

    // Leased: batch work receives bounded slice budget while interactive stays unthrottled.
    let _lease = arbiter.acquire_interactive_lease("neutral-device-test", Duration::from_secs(1));
    assert!(dev.slice_budget(JobPriority::Batch).is_some());
    assert_eq!(dev.slice_budget(JobPriority::Interactive), None);
    dev.record_slice(375);

    let st = arbiter.stats();
    assert_eq!(st.metal_slices_executed, 1);
    assert_eq!(st.metal_slice_max_us, 375);
}
