# Cauldrun Formal Proofs, Mechanized Specifications & Verification Guide

This directory collects Cauldrun's written soundness/error-bound proofs, mechanized `TLA+` concurrency models, `Kani` bounded model-checking harnesses, and fuzzing targets.

## Written Soundness & Mathematical Proofs

- [`memstack_fission.md`](memstack_fission.md) — `MemStack` lane-fission disjointness, `LANE_ALIGN` (`128 B`) padding, layout overflow safety, `Scratch::Growable` stability, and `DeterministicFold`
- [`scheduler_concurrency.md`](scheduler_concurrency.md) — `JobSlot` packed-epoch ABA-freedom, work-stealing half-range split + `splitting` barrier, `CancelToken` propagation, and panic-unwind soundness
- [`arbiter_and_sme2_liveness.md`](arbiter_and_sme2_liveness.md) — `Sme2Governor` permit conservation & TLS re-entrancy deadlock-freedom, `HardwareArbiter` sliding-TTL monotonicity & thermal scaling
- [`ds_float2_error_bounds.md`](ds_float2_error_bounds.md) — Knuth/Dekker EFT bounds (`#pragma clang fp contract(off)`), `ds_exp`/`ds_log`/`ds_sincos`/`dsc_*` bounds, and 60-digit exact decimal oracle
- [`metal_ffi_safety.md`](metal_ffi_safety.md) — Objective-C ownership, `@autoreleasepool` lifetimes, pre-`objc_msgSend` validation, and `MetalFlight` borrow soundness
- [`hip_ffi_and_ds_float2.md`](hip_ffi_and_ds_float2.md) — dynamic `amdhip64` / `hiprtc` FFI safety, `gfx1201` `ds_float2` accuracy, and 100,000-dispatch soak certification

## Automated Formal & Fuzzing Runner (`scripts/verify_formal.sh`)

Run all available formal verification and fuzzing gates (especially on Linux / WSL2 hosts):

```bash
scripts/verify_formal.sh --check-tools
scripts/verify_formal.sh --all
# Or run individual stages:
scripts/verify_formal.sh --kani --tlc
scripts/verify_formal.sh --miri --loom --fuzz
```

## Mechanized Formal Specifications (`TLA+` & `Kani`)

### TLA+ Specifications (`tla/`)
- [`tla/Sme2Governor.tla`](tla/Sme2Governor.tla) ([`.cfg`](tla/Sme2Governor.cfg)) — proves `PermitConservation`, `BoundedConcurrency`, `NoDeadlock`, and `InteractiveStarvationFree`
- [`tla/HardwareArbiter.tla`](tla/HardwareArbiter.tla) ([`.cfg`](tla/HardwareArbiter.cfg)) — proves `ExpiryCasNeverClobbersRenewal`, `InteractiveNeverThrottled`, and `FullThroughputWhenIdleAndCool`
- [`tla/WorkStealingDeque.tla`](tla/WorkStealingDeque.tla) ([`.cfg`](tla/WorkStealingDeque.cfg)) — proves `AtMostOnceExecution`, `ExhaustionImpliesExactCompletion`, `NoLostDriverWakeup`, and `NoUseAfterFree`

### Bounded Model-Checking Harnesses (`#[cfg(kani)]`)
- `crates/cauldrun-core/src/scratch.rs` (`verify_fission_alignment_and_disjointness`, `verify_fission_overflow_never_wraps_silently`)
- `crates/cauldrun-core/src/memory.rs` (`verify_memory_budget_conservation_and_no_underflow`, `verify_memory_budget_try_reserve_lanes_bounds`, `verify_memory_budget_try_reserve_lanes_u64_extremes`, `verify_memory_budget_raw_hooks_never_overflow_or_underflow`)

### Fuzzing Targets (`crates/cauldrun-cluster/fuzz/`)
- `fuzz_wire_frame` — binary wire framing & partial-read `FrameReader`
- `fuzz_mdns_packet` — RFC 6762 / RFC 6763 DNS-SD response decoder, pointer-loop guard, and TXT parser
- `fuzz_pairing_uri` — `cauldrun://pair?...` URI and 6-digit PIN parser
- `fuzz_encrypted_envelope` — `ChaCha20-Poly1305` `EncryptedEnvelope`, `AttestedClaims`, and `NodeTlsIdentity` binary decoders

Deterministic 20,000-invocation adversarial corpus smoke test:
```bash
cargo test -p cauldrun-cluster --test cr19_fuzz_and_routing --release
```

## Runtime Verification Gates (CI & Local)

```bash
# Miri strict-provenance (no_std+alloc core and pure cluster codecs)
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-core --no-default-features --features alloc
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-core --all-features
MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-cluster --lib -- blob::tests cas::tests crypto::tests::chacha20poly1305 mdns::tests::mdns_ protocol::tests

# Exhaustive loom concurrency models
RUSTFLAGS="--cfg loom" cargo test -p cauldrun-scheduler --test loom_concurrency --release

# Apple Metal debug layer + 100k soak & 60-digit exact oracle
MTL_DEBUG_LAYER=1 cargo test -p cauldrun-metal --all-features
cargo test -p cauldrun-metal --test soak_and_oracle --release -- --nocapture

# Multi-socket 64-256 core NUMA certification
cargo test -p cauldrun-scheduler --test cr15_numa_scale
```
