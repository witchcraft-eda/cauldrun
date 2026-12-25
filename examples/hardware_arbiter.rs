//! Demonstrates `HardwareArbiter`, sliding `InteractiveLease` guards, and `Sme2Governor`
//! interactive permit reservation under background batch activity.

use cauldrun::{
    CancelToken, HardwareArbiter, JobPriority, Sme2Governor, WorkScheduler, with_ambient_context,
};
use std::time::Duration;

fn main() {
    let sched = WorkScheduler::global();
    let arbiter = HardwareArbiter::global();
    let governor = Sme2Governor::global();

    println!(
        "Initial arbiter mode : {} (fast_lanes={}, K_sme2={})",
        arbiter.mode().as_str(),
        sched.fast_lanes(),
        governor.max_permits()
    );

    // Hold a scoped interactive lease (e.g., while a UI scrub or live solve is active).
    let lease = arbiter.acquire_interactive_lease("example-ui", Duration::from_millis(150));

    let reserved_stats = arbiter.stats();
    println!(
        "Leased arbiter mode  : {} (reserved_super={}, batch_fast_cap={}, sme2_reserved={})",
        reserved_stats.mode.as_str(),
        reserved_stats.reserved_super_lanes,
        reserved_stats.batch_fast_lane_cap,
        reserved_stats.sme2_reserved_interactive,
    );

    // Interactive work sees priority permits and full fast-lane access.
    with_ambient_context(JobPriority::Interactive, CancelToken::None, || {
        let permit = governor
            .try_acquire_for(JobPriority::Interactive)
            .expect("interactive SME2 permit available");
        // Re-entrant acquisition on the same thread succeeds immediately without deadlock.
        let nested = governor
            .try_acquire_for(JobPriority::Interactive)
            .expect("re-entrant SME2 permit");
        println!(
            "Interactive permits held; available now = {}",
            governor.available_permits()
        );
        drop(nested);
        drop(permit);
    });

    drop(lease);
    println!(
        "Released arbiter mode: {} (available_sme2={})",
        arbiter.mode().as_str(),
        governor.available_permits()
    );
}
