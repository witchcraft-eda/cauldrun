# Cauldrun Formal Proofs, Mechanized Specifications & Verification Guide

This directory collects Cauldrun's written soundness/error-bound proofs, mechanized `TLA+` concurrency models, and reproducible verification commands.

## Written Soundness & Mathematical Proofs

- [`memstack_fission.md`](memstack_fission.md) — `MemStack` lane-fission disjointness, `LANE_ALIGN` (`128 B`) padding, layout overflow safety, `Scratch::Growable` stability, and `DeterministicFold`
- [`scheduler_concurrency.md`](scheduler_concurrency.md) — `JobSlot` packed-epoch ABA-freedom, work-stealing half-range split + `splitting` barrier, `CancelToken` propagation, and panic-unwind soundness
- [`arbiter_and_sme2_liveness.md`](arbiter_and_sme2_liveness.md) — `Sme2Governor` permit conservation & TLS re-entrancy deadlock-freedom, `HardwareArbiter` sliding-TTL monotonicity & thermal scaling
- [`ds_float2_error_bounds.md`](ds_float2_error_bounds.md) — Knuth/Dekker EFT bounds (`#pragma clang fp contract(off)`), `ds_exp`/`ds_log`/`ds_sincos`/`dsc_*` bounds, and 60-digit exact decimal oracle
- [`metal_ffi_safety.md`](metal_ffi_safety.md) — Objective-C ownership, `@autoreleasepool` lifetimes, pre-`objc_msgSend` validation, and `MetalFlight` borrow soundness
- [`hip_ffi_and_ds_float2.md`](hip_ffi_and_ds_float2.md) — dynamic `amdhip64` / `hiprtc` FFI safety, `gfx1201` `ds_float2` accuracy, and 100,000-dispatch soak certification

## Mechanized Formal Specifications (`TLA+` & `Kani`)

### TLA+ Specifications (`tla/`)
- [`tla/Sme2Governor.tla`](tla/Sme2Governor.tla) ([`.cfg`](tla/Sme2Governor.cfg)) — proves `PermitConservation`, `BoundedConcurrency`, `NoDeadlock`, and `InteractiveStarvationFree`
- [`tla/HardwareArbiter.tla`](tla/HardwareArbiter.tla) ([`.cfg`](tla/HardwareArbiter.cfg)) — proves `ExpiryCasNeverClobbersRenewal`, `InteractiveNeverThrottled`, and `FullThroughputWhenIdleAndCool`
- [`tla/WorkStealingDeque.tla`](tla/WorkStealingDeque.tla) ([`.cfg`](tla/WorkStealingDeque.cfg)) — proves `AtMostOnceExecution`, `ExhaustionImpliesExactCompletion`, `NoLostDriverWakeup`, and `NoUseAfterFree`

Run with TLC (TLA+ toolbox / `tla2tools.jar`):
```bash
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -config docs/proofs/tla/Sme2Governor.cfg docs/proofs/tla/Sme2Governor.tla
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -config docs/proofs/tla/HardwareArbiter.cfg docs/proofs/tla/HardwareArbiter.tla
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -config docs/proofs/tla/WorkStealingDeque.cfg docs/proofs/tla/WorkStealingDeque.tla
```

### Bounded Model-Checking Harnesses (`#[cfg(kani)]`)
- `crates/cauldrun-core/src/scratch.rs` (`verify_fission_alignment_and_disjointness`, `verify_fission_overflow_never_wraps_silently`)
- `crates/cauldrun-core/src/memory.rs` (`verify_memory_budget_conservation_and_no_underflow`, `verify_memory_budget_try_reserve_lanes_bounds`)

Run with Kani:
```bash
cargo kani -p cauldrun-core
```

## Runtime Verification Gates (CI & Local)

```bash
# Miri strict-provenance (no_std+alloc core, scheduler, metal, hip, cluster)
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-core --no-default-features --features alloc
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-core --all-features
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-cluster --lib

# Exhaustive loom concurrency models
RUSTFLAGS="--cfg loom" cargo test -p cauldrun-scheduler --test loom_concurrency --release

# Apple Metal debug layer + 100k soak & 60-digit exact oracle
MTL_DEBUG_LAYER=1 cargo test -p cauldrun-metal --all-features
cargo test -p cauldrun-metal --test soak_and_oracle --release -- --nocapture

# Multi-socket 64-256 core NUMA certification
cargo test -p cauldrun-scheduler --test cr15_numa_scale
```
