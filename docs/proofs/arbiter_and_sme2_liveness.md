# `Sme2Governor` & `HardwareArbiter` Liveness & Invariant Proofs

**Modules:** `cauldrun-scheduler/src/sme2.rs`, `cauldrun-scheduler/src/arbiter.rs` (`#![forbid(unsafe_code)]`)  
**Mechanical Verification:** `loom` (`loom_sme2_governor_reservation_and_priority_turnstile_wakeup`, `loom_arbiter_sliding_ttl_expiry_cas_never_clobbers_renewal`), `TSan` (`tests/tsan_stress.rs`), `Miri` (`-Zmiri-strict-provenance`)

---

## 1. `Sme2Governor` Permit Conservation & Re-Entrancy Safety

Let $K = \text{max\_permits} \ge 1$ be the configured hardware matrix-unit concurrency ceiling (`K_sme2*`), and let $A \in [0, K]$ be `available: AtomicUsize`. Each thread tracks `(owner_addr, depth)` in a `Copy` thread-local `Cell<(usize, u32)>`.

### Theorem 1.1 (Permit Conservation & Bounded Concurrency)
At every instant, the number of distinct OS threads concurrently holding a permit on governor $G$ is at most $K$, and once all `Sme2Permit` / `MatrixUnitLease` values are dropped, $A = K$.

**Proof:**
1. **Non-reentrant acquisition:** A thread whose TLS `(owner, depth)` does not match `(G.id(), > 0)` acquires a permit only by succeeding on `available.compare_exchange_weak(cur, cur - 1, AcqRel, SeqCst)` with `cur > reserved >= 0`. Therefore $A$ can never underflow below `0`, and at most $K$ distinct threads can concurrently transition from depth `0 -> 1`.
2. **Re-entrant acquisition (`Sme2Permit` is `!Send` via `PhantomData<Rc<()>>`):** A thread already holding a permit on $G$ (`owner == G.id() && depth > 0`) increments `depth += 1` without touching `available`. Because `Sme2Permit` cannot cross thread boundaries, `depth` is strictly thread-local with zero data races.
3. **Out-of-order drop safety:** When any permit on $G$ drops (`release_raw`), if `owner == G.id() && depth > 1`, `depth` decrements by 1 and the atomic slot is **retained** until the final nested permit drops (`depth == 1 -> 0`), which executes `available.fetch_add(1, SeqCst)` exactly once per non-reentrant acquisition (verified even when the outer permit drops before an inner `MatrixUnitLease` in `sme2::tests::dropping_the_first_permit_keeps_the_nested_slot`). $\square$

### Theorem 1.2 (Deadlock-Freedom Under Re-Entrancy & Priority Turnstiles)
1. **No self-deadlock on nested calls:** An outer solver holding a permit that invokes an inner kernel requesting a permit hits the TLS fast path (`owner == G.id() && depth > 0`) immediately without consulting `available` or blocking.
2. **No lost wakeup between waiter parking and permit release / lease expiry:**
   - **Waiter (`acquire_or_yield_inner`):** increments `waiter_counter.fetch_add(1, SeqCst)`, issues `fence(SeqCst)`, locks `wait_mu`, re-attempts `try_acquire` (reading both `available` and `HardwareArbiter::max_lease_expiry_ns`), and only calls `cv.wait(guard)` if still unavailable.
   - **Releaser (`release_raw`):** increments `available.fetch_add(1, SeqCst)`, issues `fence(SeqCst)`, checks `interactive_waiters` / `batch_waiters` (`SeqCst`), and under `wait_mu` wakes `interactive_cv` strictly before `batch_cv`.
   - **Lease clear (`notify_all_waiters`):** executes `fence(SeqCst)` after clearing `max_lease_expiry_ns`, checks `interactive_waiters` / `batch_waiters`, and under `wait_mu` broadcasts `notify_all()`.
   By the paired `SeqCst` fences and `wait_mu` critical section, no waiter can park after observing a stale `available` or stale `lease_active` without the releaser/expiry-clearer observing `waiters > 0` and signalling the condvar under `wait_mu`. Exhaustively verified in `loom_sme2_governor_reservation_and_priority_turnstile_wakeup`.
3. **Interactive priority without starvation:** Whenever an `InteractiveLease` is active and $K \ge 2$, `reserved = (K / 3).clamp(1, K - 1) >= 1` ensures `Batch` threads never acquire the final reserved permit (`cur <= reserved`), while `release_raw` always signals `interactive_cv` before `batch_cv`. $\square$

---

## 2. `HardwareArbiter` Sliding-TTL Monotonicity & Interactive SLA

`HardwareArbiter` maintains an exact lease table `leases: Mutex<BTreeMap<String, LeaseEntry>>` alongside a lock-free fast-path atomic `max_lease_expiry_ns: CachePadded<AtomicU64>` (nanoseconds since a process-wide monotonic `Instant`).

### Theorem 2.1 (Lock-Free Expiry CAS Never Clobbers Concurrent Renewal)
When a lock-free reader observes `now >= max_exp` (`max_exp > 0`), `clear_expired_fast_path` executes:
```rust
max_lease_expiry_ns.compare_exchange(expired_max_ns, 0, Ordering::AcqRel, Ordering::Relaxed)
```
Meanwhile `pulse_interactive_lease` updates `max_lease_expiry_ns` via atomic `swap(max_exp, Ordering::AcqRel)` while holding `leases.lock()`.

**Proof:**
Since `Instant` is monotonic and every lease TTL is $\ge 1\text{ ms}$, any renewal produces $T_{\text{new}} > T_{\text{expired}}$.
- If the renewal `swap(T_new)` orders before `CAS(T_expired, 0)`, the CAS observes $T_{\text{new}} \ne T_{\text{expired}}$ and fails, leaving $T_{\text{new}}$ intact.
- If `CAS(T_expired, 0)` orders before `swap(T_new)`, the subsequent `swap(T_new)` overwrites `0` with $T_{\text{new}}$.
In every interleaving, a stale expiry clear can never discard an active renewal. Exhaustively verified in `loom_arbiter_sliding_ttl_expiry_cas_never_clobbers_renewal`. $\square$

### Theorem 2.2 (Interactive SLA & Full Batch Recovery)
- **While leased (`InteractiveReserved`):**
  1. `reserved_super_lanes_for(policy) = policy.super_lanes.max(1).min(policy.fast_lanes - 1)` reserves Super cores for `Lane 0 Interactive` while preserving at least `1` fast lane for `Batch` forward progress.
  2. `sme2_reserved_for_limit(K) >= 1` (for $K \ge 2$) guarantees instant interactive SME2 entry.
  3. `metal_slice_budget(Batch) = Some(<= 2.0 ms)` bounds background GPU command buffers using hardware `GPUStartTime`/`GPUEndTime` receipts.
- **When all leases expire or release (`FullThroughputBatch`):** `reserved_super_lanes == 0`, `sme2_reserved == 0`, `metal_slice_budget(Batch) == None`, restoring `100%` CPU, SME2, and single-encoder GPU throughput immediately and waking any parked batch waiters. $\square$
