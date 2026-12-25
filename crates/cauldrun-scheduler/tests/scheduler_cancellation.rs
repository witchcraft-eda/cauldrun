//! Verify non-cancellable `WorkScheduler` methods ignore ambient cancellation without leaking it.

#[test]
fn noncancellable_map_under_cancelled_parent() {
    use cauldrun_scheduler::{GenerationEpoch, JobPriority, WorkScheduler, with_ambient_context};
    let epoch = GenerationEpoch::new();
    let token = epoch.token_current();
    epoch.advance();
    let output = with_ambient_context(JobPriority::Batch, token, || {
        let scheduler = WorkScheduler::global();
        let result = scheduler.par_map_indexed(2, JobPriority::Batch, |i, _| i);
        assert!(cauldrun_scheduler::current_ambient_cancel().is_cancelled());
        assert!(
            scheduler
                .par_map_indexed_cancellable(2, Default::default(), |i, _| i)
                .is_err()
        );
        result
    });
    assert_eq!(output, vec![0, 1]);
}

#[test]
fn infallible_for_each_under_cancelled_parent() {
    use cauldrun_scheduler::{GenerationEpoch, JobPriority, WorkScheduler, with_ambient_context};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let epoch = GenerationEpoch::new();
    let token = epoch.token_current();
    epoch.advance();
    let ran = AtomicUsize::new(0);
    with_ambient_context(JobPriority::Batch, token, || {
        WorkScheduler::global().par_for_each_indexed(2, JobPriority::Batch, |_, _| {
            ran.fetch_add(1, Relaxed);
        });
    });
    assert_eq!(ran.load(Relaxed), 2);
}
