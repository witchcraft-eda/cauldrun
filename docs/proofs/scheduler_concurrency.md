# Work-Stealing Scheduler Concurrency & Unwind Soundness Proofs

**Modules:** `cauldrun-scheduler/src/scheduler/{deque,worker,context,scope,dispatch}.rs`  
**Mechanical Verification:** `loom` (`tests/loom_concurrency.rs`, 5 exhaustive models), `TSan` (`tests/tsan_stress.rs`, `cr07`, `cr09`), `Miri` (`-Zmiri-strict-provenance`), zero-allocation steady-state test (`tests/scheduler_allocations.rs`)

---

## 1. Packed Work-Stealing Deque & Exhaustion Dekker Protocol

Each `JobSlot` owns `lane_ranges: Box<[CachePadded<AtomicU64>]>`, where each entry packs a half-open range `[cur, end)` as `((end as u64) << 32) | (cur as u64)`, alongside `splitting: CachePadded<AtomicUsize>` and `exhausted: AtomicBool`.

### Theorem 1.1 (Exact-Once Item Execution Under Half-Range Stealing)
Every item $i \in [0, N)$ is claimed and executed **at most once**, and unless cancelled or aborted by a panic, **exactly once**.

**Proof:**
1. **Initial partition:** Before setting `SLOT_ACTIVE` (`Release`), the driver writes strictly disjoint half-open intervals across eligible `lane_ranges[l]` whose union is $[0, N)$.
2. **Local pop:** Lane $l$ advances `cur -> min(cur + grain, end)` via atomic `compare_exchange_weak(AcqRel, Acquire)`. Only the CAS winner owns `[cur, take_end)`.
3. **Half-range steal:** Stealer $s$ reads `(cur, end)` from victim $v$ and computes `mid` with `cur < mid < end` and `take_end = min(mid + grain, end)`:
   - If `take_end < end` (the stealer will deposit `[take_end, end)` into its own empty `lane_ranges[s]`), $s$ increments `splitting` (`AcqRel`) via RAII `SplitGuard` **before** attempting the victim CAS.
   - Victim CAS atomically shrinks `lane_ranges[v]` from `[cur, end)` to `[cur, mid)`. Because `[cur, mid)`, `[mid, take_end)`, and `[take_end, end)` are pairwise disjoint and sum to `[cur, end)`, item conservation is preserved by induction.
   - If CAS succeeds, $s$ publishes `[take_end, end)` to `lane_ranges[s]` (`Release`) and only then drops `SplitGuard` (`splitting.fetch_sub(1, Release)`).
4. **No premature exhaustion (Dekker proof):** A worker sets `exhausted = true` only after observing:
   $$\text{splitting.load(Acquire)} == 0 \;\xrightarrow{\text{fence(SeqCst)}}\; \forall l:\,\text{empty}(l) \;\land\; \text{splitting.load(Acquire)} == 0$$
   Suppose a stealer $s$ succeeds on victim CAS while another thread $w$ checks exhaustion. Either:
   - $w$ observes `splitting > 0` before or after `all_ranges_empty()`, so $w$ loops without setting `exhausted`; or
   - $s$ finished `lane_ranges[s].store(..., Release)` and `splitting.fetch_sub(1, Release)` before $w$'s `Acquire` read of `splitting == 0`, in which case $w$'s subsequent `Acquire` read of `lane_ranges[s]` observes the non-empty deposited range.
   Exhaustively verified across all thread schedules in `loom_work_stealing_half_range_split_and_exhaustion_dekker`. $\square$

---

## 2. `JobSlot` Packed Epoch Lifecycle & ABA-Freedom

`JobSlot::control` packs `(epoch: u32 << 32) | (in_flight: u30 << 2) | (state: u2)` into one 64-bit atomic with states `SLOT_FREE (0) -> SLOT_RESERVED (1) -> SLOT_ACTIVE (2) -> SLOT_DRAINING (3) -> SLOT_FREE (0)`.

### Theorem 2.1 (Payload Immutability & ABA-Freedom)
1. **Acquire-before-read:** Workers enter a slot only via `compare_exchange_weak(cur, cur + INFLIGHT_ONE, AcqRel, Acquire)` conditioned on `(cur & STATE_MASK) == SLOT_ACTIVE`. Because `SLOT_ACTIVE` and `in_flight` live in the **same** atomic word, a worker can never increment `in_flight` after the driver has transitioned `state` to `SLOT_DRAINING`.
2. **Release-before-free:** The driver writes `JobPayload` exclusively while in `SLOT_RESERVED` (with `in_flight == 0`), publishes `next_epoch | SLOT_ACTIVE` (`Release`), and during `SlotGuard::release_and_collect` clears queue bitmasks, transitions `state` to `SLOT_DRAINING` (`AcqRel`), and blocks until `(control & INFLIGHT_MASK) == 0` before resetting `SLOT_FREE` (`Release`).
3. **No lost driver wakeup (Dekker handshake):**
   - Driver (`park_if_in_flight`): stores `driver_waiter = Some(current)` under mutex, stores `driver_waiting = true` (`SeqCst`), executes `fence(SeqCst)`, re-checks `in_flight > 0` (`SeqCst`), and only then calls `thread::park()`.
   - Last worker (`InFlight::drop`): `prev = control.fetch_sub(INFLIGHT_ONE, AcqRel)`. When previous count was `1`, executes `fence(SeqCst)`, loads `driver_waiting` (`SeqCst`), and unparks the driver if `true`.
   By the `SeqCst` fence total order, either the driver observes `in_flight == 0` and skips parking, or the last worker observes `driver_waiting == true` and calls `unpark()`. Exhaustively verified in `loom_job_slot_packed_epoch_inflight_and_driver_park_dekker`. $\square$

---

## 3. Hierarchical `CancelToken` & `GenerationEpoch`

### Theorem 3.1 (No Missed Parent→Child Cancellation)
In `CancelToken::child()`, after reading `parent.cancelled == false`, the child acquires `parent.children.lock()` and **re-checks** `parent.cancelled.load(Acquire)` before inserting `Arc::downgrade(&child)`. Conversely, `CancelNode::cancel_subtree` atomically sets `cancelled.swap(true, AcqRel)` **before** locking `children` and taking the child list.

Because mutex acquisition establishes a total order between the lock-protected critical sections:
- If `cancel_subtree` locks first, `child()` observes `parent.cancelled == true` under the lock and marks `child` cancelled immediately.
- If `child()` locks first, `cancel_subtree` drains the newly registered weak reference and marks `child` cancelled.
Iterative stack traversal prevents recursion overflow on deep hierarchies, and `GenerationEpoch` uses monotonically increasing `u64` counters (`fetch_add(1, Release)`) guaranteeing zero ABA across $2^{64}$ generations. Verified in `loom_cancel_token_parent_child_registration_and_generation_epoch`. $\square$

---

## 4. Panic-Unwind & Scoped Lifetime Soundness

- Every worker task invocation is wrapped in `catch_unwind(AssertUnwindSafe(...))`. The first panic payload is stored in `slot.panic_payload`, `slot.stop` is set (`Release`), and `InFlight::drop` unconditionally releases any claimed `scratch_lane` and decrements `in_flight`.
- `SlotGuard::drop` runs even during driver unwind: it drains `in_flight == 0` **before** stack frames holding non-`'static` borrows (including `WorkScheduler::scope` closures and `par_for_each_mut` slices) can drop.
- All internal mutexes (`panic_payload`, `driver_waiter`, `leases`, `wait_mu`, `CancelNode::children`) recover cleanly via `.unwrap_or_else(|p| p.into_inner())`, preventing cascading poison failures. Verified in `cr07_ergonomics_and_panic_safety::unwind_torture_across_executor_dispatch_scope_sme2_and_arbiter_leaves_zero_leaks` and `tsan_stress`.
