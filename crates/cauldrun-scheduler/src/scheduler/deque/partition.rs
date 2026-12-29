//! Zero-allocation lane-capped [`SchedulerPartition`] views implementing [`ParallelBackend`].
#![deny(unsafe_op_in_unsafe_fn)]

use super::range::par_for_each_fission_core;
use crate::partition::{boundary, lane_storage};
use crate::scheduler::SyncMutPtr;
use crate::scheduler::context::{
    CancelToken, DispatchOptions, current_fission_budget, is_ambient_cancelled,
    is_in_parallel_scope, with_driver_arena, with_fission_budget,
};
use crate::scheduler::worker::{SchedulerCore, in_scheduler_scope};
use cauldrun_core::{Executor, LANE_ALIGN, MemStack, ParallelBackend, StackReq};
use std::cell::UnsafeCell;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Arc;

/// Zero-allocation lane-capped scheduler partition implementing [`ParallelBackend`].
pub struct SchedulerPartition {
    core: Arc<SchedulerCore>,
    table_base: *const SchedulerPartition,
    lanes: usize,
    fast_only: bool,
}

// SAFETY: `core` is `Arc<SchedulerCore>` (`Send + Sync`), and `table_base` points into
// the immutable `Box<[SchedulerPartition]>` owned by the `WorkScheduler` from which any
// `&'a SchedulerPartition` is borrowed.
unsafe impl Send for SchedulerPartition {}
unsafe impl Sync for SchedulerPartition {}

impl std::fmt::Debug for SchedulerPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchedulerPartition")
            .field("lanes", &self.lanes)
            .field("fast_only", &self.fast_only)
            .finish()
    }
}

/// Heap-owned table of [`SchedulerPartition`] entries whose self-referential `table_base`
/// pointers remain provenance-valid across moves of the owning [`WorkScheduler`].
pub(in crate::scheduler) struct SchedulerPartitionTable {
    ptr: NonNull<[SchedulerPartition]>,
}

// SAFETY: `SchedulerPartitionTable` exclusively owns an immutable `[SchedulerPartition]` slice,
// and `SchedulerPartition` is `Send + Sync`.
unsafe impl Send for SchedulerPartitionTable {}
unsafe impl Sync for SchedulerPartitionTable {}

impl Deref for SchedulerPartitionTable {
    type Target = [SchedulerPartition];

    #[inline]
    fn deref(&self) -> &[SchedulerPartition] {
        // SAFETY: `self.ptr` points to a live heap slice until `Drop`.
        unsafe { self.ptr.as_ref() }
    }
}

impl Drop for SchedulerPartitionTable {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was produced by `Box::into_raw` and is exclusively owned by `self`.
        unsafe {
            drop(Box::from_raw(self.ptr.as_ptr()));
        }
    }
}

impl SchedulerPartition {
    /// Total execution lanes in this partition (calling thread + background workers).
    #[inline]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub(in crate::scheduler) fn build_table(
        core: &Arc<SchedulerCore>,
        bg_lanes: usize,
        fast_only: bool,
    ) -> SchedulerPartitionTable {
        // Keep a serial partition too. Lane limits must preserve backend capabilities.
        let raw: *mut [Self] = Box::into_raw(
            (0..=bg_lanes)
                .map(|idx| Self {
                    core: Arc::clone(core),
                    table_base: std::ptr::null(),
                    lanes: idx + 1,
                    fast_only,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let len = raw.len();
        let base: *mut Self = raw.cast::<Self>();
        for i in 0..len {
            // SAFETY: `i < len`, we exclusively own `raw`, and raw-pointer initialization avoids
            // creating `&mut [Self]` that would invalidate `table_base` under Stacked/Tree Borrows.
            unsafe {
                let entry = base.add(i);
                std::ptr::addr_of_mut!((*entry).table_base).write(base.cast_const());
            }
        }
        // SAFETY: `Box::into_raw` never returns null.
        SchedulerPartitionTable {
            ptr: unsafe { NonNull::new_unchecked(raw) },
        }
    }

    #[inline]
    fn sub_lanes(&self, sub_lanes: usize) -> Option<&Self> {
        if sub_lanes == 0 || sub_lanes > self.lanes || self.table_base.is_null() {
            None
        } else {
            // SAFETY: `table_base` points to index 0 (`lanes == 1`) of the live
            // `Box<[SchedulerPartition]>` containing `self` at index `self.lanes - 1`.
            Some(unsafe { &*self.table_base.add(sub_lanes - 1) })
        }
    }
}

impl ParallelBackend for SchedulerPartition {
    #[inline]
    fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        in_scheduler_scope(&self.core)
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        is_ambient_cancelled()
    }

    #[inline]
    fn matrix_governor(&self) -> Option<&dyn cauldrun_core::MatrixUnitGovernor> {
        Some(self.core.governor())
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }
        let lo = boundary(part_index, self.lanes, total_parts);
        let hi = boundary(part_index + 1, self.lanes, total_parts);
        let share = hi.saturating_sub(lo);
        self.sub_lanes(share.max(1))
            .map(|p| p as &dyn ParallelBackend)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        if n == 0 {
            return;
        }
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };
        if n == 1 {
            let exec = self
                .sub_lanes(effective_lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));
            f(0, exec, stack);
            return;
        }
        if effective_lanes <= 1 {
            for i in 0..n {
                f(i, Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            }
            return;
        }
        let (buf, stride) = lane_storage(stack, effective_lanes);
        let base = SyncMutPtr::new(buf.as_mut_ptr());
        let opts = if self.fast_only {
            DispatchOptions::from_ambient_fast()
        } else {
            DispatchOptions::from_ambient_batch(self.core.policy.ecore_min_task_us.max(500))
        };
        // No worker-arena request. The caller has already supplied storage.
        let opts = opts.with_max_lanes(effective_lanes).with_grain(1);
        par_for_each_fission_core(&self.core, n, opts, |i, ctx| {
            let (lo, hi) = if n < effective_lanes {
                (
                    boundary(i, effective_lanes, n),
                    boundary(i + 1, effective_lanes, n),
                )
            } else {
                (ctx.lane_id, ctx.lane_id + 1)
            };
            let lanes = hi - lo;
            let exec = self
                .sub_lanes(lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));
            // SAFETY: for fewer tasks than lanes each index is claimed once
            // and owns a disjoint range. Otherwise JobSlot holds an exclusive
            // logical lane until this callback returns, even on panic. Inline
            // fallback only uses lane 0. Both ranges lie within buf and the
            // dispatch drains every callback before ending its borrow.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(base.as_ptr().add(lo * stride), lanes * stride)
            };
            with_fission_budget(lanes, || f(i, exec, MemStack::new(slice)));
        });
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };
        if effective_lanes <= 1 {
            left(Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            right(Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            return;
        }

        let left_lanes = effective_lanes / 2;
        let right_lanes = effective_lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));

        let (buf, stride) = lane_storage(stack, effective_lanes);
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);

        let opts = DispatchOptions::from_ambient_fast()
            .with_cancel(CancelToken::None)
            .with_max_lanes(2)
            .with_grain(1);

        struct SyncCell<T>(UnsafeCell<Option<T>>);
        impl<T> SyncCell<T> {
            #[inline]
            fn get(&self) -> *mut Option<T> {
                self.0.get()
            }
        }
        // SAFETY: slot 0 is exclusively accessed by task index 0, slot 1 by task index 1,
        // and `par_for_each_fission_core` joins all lanes before returning.
        unsafe impl<T: Send> Sync for SyncCell<T> {}

        let left_cell = SyncCell(UnsafeCell::new(Some((left, left_buf))));
        let right_cell = SyncCell(UnsafeCell::new(Some((right, right_buf))));
        par_for_each_fission_core(&self.core, 2, opts, |idx, _ctx| {
            if idx == 0 {
                // SAFETY: unique task index 0 owns `left_cell`.
                let (func, lbuf) = unsafe { (*left_cell.get()).take().expect("join left") };
                with_fission_budget(left_lanes, || {
                    func(left_exec, MemStack::new(lbuf));
                });
            } else {
                // SAFETY: unique task index 1 owns `right_cell`.
                let (func, rbuf) = unsafe { (*right_cell.get()).take().expect("join right") };
                with_fission_budget(right_lanes, || {
                    func(right_exec, MemStack::new(rbuf));
                });
            }
        });
    }

    fn fission_for_each_local(
        &self,
        n: usize,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        if n == 0 {
            return;
        }

        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };

        let scratch_req = if per_lane_req.size_bytes() == 0 {
            StackReq::new_aligned::<u8>(LANE_ALIGN, per_lane_req.align_bytes().max(LANE_ALIGN))
        } else {
            StackReq::new_aligned::<u8>(
                per_lane_req.size_bytes(),
                per_lane_req.align_bytes().max(LANE_ALIGN),
            )
        };

        if n == 1 {
            let exec = self
                .sub_lanes(effective_lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));

            if fallback_stack.can_hold(per_lane_req) && fallback_stack.len_bytes() > 0 {
                f(0, exec, fallback_stack);
            } else {
                with_driver_arena(self.core.policy.worker_arena_bytes, scratch_req, |arena| {
                    f(0, exec, MemStack::new(arena));
                });
            }

            return;
        }

        if effective_lanes <= 1 {
            let exec = self
                .sub_lanes(1)
                .map_or(Executor::Seq, |p| Executor::Backend(p));

            if fallback_stack.can_hold(per_lane_req) && fallback_stack.len_bytes() > 0 {
                for i in 0..n {
                    f(i, exec, fallback_stack);
                }
            } else {
                with_driver_arena(self.core.policy.worker_arena_bytes, scratch_req, |arena| {
                    for i in 0..n {
                        f(i, exec, MemStack::new(arena));
                    }
                });
            }

            return;
        }

        let opts = if self.fast_only {
            DispatchOptions::from_ambient_fast()
        } else {
            DispatchOptions::from_ambient_batch(self.core.policy.ecore_min_task_us.max(500))
        };

        let opts = opts
            .with_max_lanes(effective_lanes)
            .with_grain(1)
            .with_scratch(scratch_req);

        par_for_each_fission_core(&self.core, n, opts, |i, ctx| {
            let (lo, hi) = if n < effective_lanes {
                (
                    boundary(i, effective_lanes, n),
                    boundary(i + 1, effective_lanes, n),
                )
            } else {
                (0, 1)
            };

            let lanes = hi - lo;
            let exec = self
                .sub_lanes(lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));

            with_fission_budget(lanes, || f(i, exec, ctx.stack));
        });
    }

    fn join_raw_local(
        &self,
        per_lane_req: StackReq,
        fallback_stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };

        let scratch_req = if per_lane_req.size_bytes() == 0 {
            StackReq::new_aligned::<u8>(LANE_ALIGN, per_lane_req.align_bytes().max(LANE_ALIGN))
        } else {
            StackReq::new_aligned::<u8>(
                per_lane_req.size_bytes(),
                per_lane_req.align_bytes().max(LANE_ALIGN),
            )
        };

        if effective_lanes <= 1 {
            let exec = self
                .sub_lanes(1)
                .map_or(Executor::Seq, |p| Executor::Backend(p));

            if fallback_stack.can_hold(per_lane_req) && fallback_stack.len_bytes() > 0 {
                left(exec, fallback_stack);
                right(exec, fallback_stack);
            } else {
                with_driver_arena(self.core.policy.worker_arena_bytes, scratch_req, |arena| {
                    left(exec, MemStack::new(arena));
                    right(exec, MemStack::new(arena));
                });
            }

            return;
        }

        let left_lanes = effective_lanes / 2;
        let right_lanes = effective_lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));

        let opts = DispatchOptions::from_ambient_fast()
            .with_cancel(CancelToken::None)
            .with_max_lanes(2)
            .with_grain(1)
            .with_scratch(scratch_req);

        struct SyncCell<T>(UnsafeCell<Option<T>>);
        impl<T> SyncCell<T> {
            #[inline]
            fn get(&self) -> *mut Option<T> {
                self.0.get()
            }
        }
        // SAFETY: slot 0 is exclusively accessed by task index 0, slot 1 by task index 1,
        // and `par_for_each_fission_core` joins all lanes before returning.
        unsafe impl<T: Send> Sync for SyncCell<T> {}

        let left_cell = SyncCell(UnsafeCell::new(Some(left)));
        let right_cell = SyncCell(UnsafeCell::new(Some(right)));

        par_for_each_fission_core(&self.core, 2, opts, |idx, ctx| {
            if idx == 0 {
                // SAFETY: unique task index 0 owns `left_cell`.
                let func = unsafe { (*left_cell.get()).take().expect("join_local left") };
                with_fission_budget(left_lanes, || {
                    func(left_exec, ctx.stack);
                });
            } else {
                // SAFETY: unique task index 1 owns `right_cell`.
                let func = unsafe { (*right_cell.get()).take().expect("join_local right") };
                with_fission_budget(right_lanes, || {
                    func(right_exec, ctx.stack);
                });
            }
        });
    }
}
