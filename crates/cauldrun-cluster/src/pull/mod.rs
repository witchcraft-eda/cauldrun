//! TLS 1.3 mutual-TLS pull-based peer worker pool ([`PullCoordinator`] + [`PullWorker`]) for
//! owned hardware (zero open worker firewall ports, zero SSH), enforcing X.509-embedded attested
//! [`AttestedClaims`] trust-zone policies, live [`CertRevocationList`] checks, hot certificate
//! rotation, heterogeneous cost-tier routing, adaptive straggler speculation with checkpointed
//! preemption recovery, polite workstation throttling (`MemoryBudget` + desktop GPU yield +
//! `PauseBarrier` drain), `< 50 ms` remote cancellation, and automatic worker-drop retry.
#![forbid(unsafe_code)]

mod config;
mod coordinator;
mod peer;
mod scheduler;
mod worker;

#[cfg(test)]
mod tests;

pub use config::{
    ClusterRoutingOptions, CostTierPolicy, PoliteWorkstationConfig, StragglerPolicy,
    WorkloadAffinity,
};
pub use coordinator::PullCoordinator;
pub use worker::PullWorker;

#[cfg(doc)]
use crate::policy::AttestedClaims;
#[cfg(doc)]
use crate::tls::CertRevocationList;
use std::time::Duration;

const TLS_POLL_TIMEOUT: Duration = Duration::from_millis(5);
