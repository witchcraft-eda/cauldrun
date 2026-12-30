//! Lock-free packed-epoch work-stealing [`JobSlot`] table, RAII [`SlotGuard`] draining state machine,
//! slot dispatch core, and zero-allocation [`SchedulerPartition`] [`ParallelBackend`] views.
#![deny(unsafe_op_in_unsafe_fn)]

mod partition;
mod range;
mod slot;
mod steal;

#[cfg(test)]
mod tests;

pub use partition::SchedulerPartition;
pub(super) use partition::SchedulerPartitionTable;
pub(super) use range::{
    par_for_each_core, par_for_each_range_core, par_for_each_range_core_with_abort,
};
pub(super) use slot::{
    EPOCH_ONE, EPOCH_SHIFT, INFLIGHT_MASK, JobPayload, JobSlot, SLOT_ACTIVE, SLOT_FREE,
    SLOT_RESERVED, SLOTS_PER_LANE, STATE_MASK, SlotGuard, is_slot_active_on_current_thread,
};
