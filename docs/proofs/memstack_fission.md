# `MemStack` Lane Fission & `Scratch` Soundness Proofs

**Modules:** `cauldrun-core/src/scratch.rs` (`#![forbid(unsafe_code)]`), `cauldrun-core/src/exec.rs` (`#![forbid(unsafe_code)]`), `cauldrun-scheduler/src/partition.rs` (`#![deny(unsafe_op_in_unsafe_fn)]`)  
**Mechanical Verification:** `MIRIFLAGS="-Zmiri-strict-provenance"` (`no_std + alloc` and `--all-features`)

---

## 1. Alignment & Cache-Line Disjointness (`LANE_ALIGN = 128`)

### Theorem 1.1 (`fission_scratch_req_for_lanes` Sufficiency)
For any `lanes >= 2` and any valid `per_lane: StackReq` (where `per_lane.layout().is_ok()`), let:
- $A = \max(\text{per\_lane.align\_bytes}(), 128)$
- $E = A - 128$
- $S = \lceil (\text{per\_lane.size\_bytes}() + E) / 128 \rceil \cdot 128$
- $R = \text{StackReq::new\_aligned::<u8>}(S, 128).\text{array}(\text{lanes})$

Then any `MemStack` satisfying `stack.can_hold(R)` produces `lanes` strictly disjoint, `128`-byte-aligned sub-stacks each satisfying `sub_stack.can_hold(per_lane)`.

**Proof:**
1. Because $128$ is a power of two and every valid `StackReq` alignment is a power of two, $A$ is a power of two with $128 \mid A$ and $E = A - 128 \ge 0$.
2. When `lane_storage(stack, lanes)` aligns the base pointer of `stack` to $128$, the returned slice `buf` has start address $p_0 \equiv 0 \pmod{128}$ and length $\text{lanes} \cdot \text{stride}$ with $\text{stride} \ge S$ and $128 \mid \text{stride}$.
3. Lane $k \in \{0, \dots, \text{lanes} - 1\}$ receives the half-open byte interval $[p_0 + k \cdot \text{stride}, p_0 + (k + 1) \cdot \text{stride})$.
   - **Disjointness:** For $j < k$, $p_0 + (j + 1) \cdot \text{stride} \le p_0 + k \cdot \text{stride}$, so intervals never overlap and share no `128`-byte cache line (eliminating false sharing on Apple Silicon M-series and x86 spatial prefetchers).
   - **Alignment & capacity:** Since $p_k = p_0 + k \cdot \text{stride} \equiv 0 \pmod{128}$, the upward padding required to reach the next multiple of $A$ satisfies $\text{pad}_A(p_k) \le A - 128 = E$. Therefore the usable bytes in lane $k$ after $A$-alignment are at least $\text{stride} - \text{pad}_A(p_k) \ge S - E \ge \text{per\_lane.size\_bytes}()$. $\square$

### Theorem 1.2 (Zero-Stride Dangling Slice Strict-Provenance Soundness)
When `usable < lanes * LANE_ALIGN`, `lane_storage` computes `stride = (usable / lanes) & !(LANE_ALIGN - 1) == 0` and constructs a zero-length `&mut [MaybeUninit<u8>]` from `NonNull::<CachePadded<()>>::dangling()`.

**Proof:**
- `CachePadded<()>` is `#[repr(align(128))]`, so `NonNull::dangling()` yields a non-null pointer with address $128 \equiv 0 \pmod{128}$.
- For slice length $0$, Rust's `slice::from_raw_parts_mut` precondition requires only non-null, aligned, and zero-byte validity; no dereference or provenance access occurs across any lane.
- Verified directly under `MIRIFLAGS="-Zmiri-strict-provenance"` (`partition::tests::boundary_and_lane_storage_preserve_alignment_and_disjointness` and `pool::tests::pool_fission_slices_128_byte_aligned_disjoint_substacks`). $\square$

---

## 2. Overflow Safety & Partition Monotonicity

### Theorem 2.1 (`boundary` Overflow Freedom & Coverage)
In `partition.rs` and `DeterministicBackend::boundary`:
$$\text{boundary}(i, L, P) = \left\lfloor \frac{i \cdot L}{P} \right\rfloor \quad \text{computed in } \texttt{u128}$$

For all `usize` values with $P \ge 1$ and $0 \le i \le P$:
1. $i \cdot L \le (2^{64} - 1)^2 < 2^{128}$, so intermediate multiplication cannot overflow `u128`.
2. $\text{boundary}(0, L, P) = 0$, $\text{boundary}(P, L, P) = L$, and $\text{boundary}(i, L, P) \le \text{boundary}(i + 1, L, P)$.
3. Therefore $\bigsqcup_{i=0}^{P-1} [\text{boundary}(i, L, P), \text{boundary}(i+1, L, P)) = [0, L)$ is an exact partition. $\square$

### Theorem 2.2 (`fission_scratch_req_for_lanes` Overflow Preservation)
If `per_lane.layout().is_err()`, `fission_scratch_req_for_lanes` returns `StackReq::OVERFLOW`. If `lanes * lane_bytes` overflows `isize::MAX`, `StackReq::array(lanes)` produces an invalid layout (`layout().is_err()`), which `Scratch::try_as_stack` rejects with `Err(ScratchError::InsufficientScratch { required_bytes: usize::MAX, .. })` without mutating the backing buffer. $\square$

---

## 3. `Scratch::Growable` Non-Ping-Pong Stability

### Theorem 3.1 (Monotone Capacity & Alignment Hull)
Suppose a caller alternates between requests $r_1 = (s_1, a_1)$ and $r_2 = (s_2, a_2)$ (e.g., large low-alignment buffer vs. small high-alignment buffer). `Scratch::Growable::try_as_stack` grows the backing `MemBuffer` at most twice and reaches a fixed point with zero subsequent heap allocations.

**Proof:**
On growth from buffer `(prev_len, prev_align)`, `Scratch::try_as_stack` computes:
$$\text{grown\_req} = \text{req.or}(\text{StackReq::new\_aligned::<u8>}(\text{prev\_len}, \text{prev\_align}))$$
where `prev_align = (1 << addr.trailing_zeros()).min(4096)`. Because `StackReq::or` takes the maximum size and maximum alignment of both operands, both `buf.len()` and effective buffer alignment are monotonically non-decreasing across every growth. Once `buf` holds both $r_1$ and $r_2$ (at most 2 growths), `MemStack::new(buf).can_hold(req)` evaluates to `true` on every subsequent call, performing `0` allocations. If `grown_req` overflows or `MemBuffer::try_new` fails, `**buf` is untouched, preserving the prior valid allocation. $\square$

---

## 4. Thread-Count-Invariant `DeterministicFold`

For any `n` and `leaf_size >= 1`, `DeterministicFold` partitions `0..n` into $M = \lceil n / \text{leaf\_size} \rceil$ fixed leaves and combines them via the recursive recurrence $T(1) = \text{leaf}$, $T(m) = \text{combine}(T(\lfloor m/2 \rfloor), T(m - \lfloor m/2 \rfloor))$. Neither leaf boundaries nor tree parenthesization depend on active thread count or work-stealing order, ensuring bit-identical `f64` reductions across `1..N` lanes with $O(\log_2 M)$ tree depth.
