# Cauldrun

Zero-allocation parallel execution, topology-aware work-stealing, pure-Rust Apple Metal / dynamic-FFI AMD HIP compute runtimes, and TLS 1.3 mTLS owned-hardware clustering for Rust — *double, double, toil and threadpool.*

```toml
[dependencies]
cauldrun = "0.3"
```

Default features enable `scheduler` (`core` + `std`). Disable default features for `#![no_std]` + `alloc`, or enable `features = ["full"]` for `scheduler`, `metal`, `hip`, `cluster`, and `http-cas`.

## Crate Features

| Feature     | What it provides                                                                                                                                                                   |
|:----------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core`      | `#![forbid(unsafe_code)]` `no_std + alloc` `Executor`, `MemStack` fission, `Scratch`, `DeterministicFold`, `MemoryBudget` (incl. raw `try_reserve_raw`/`release_raw` allocator hooks), `hash::Sha256`, `ds` (`f64_to_ds` / `c64_to_dsc`), `shm` ring + `4 KB` `ShmArbiterPage` layout, `compute` (`ComputeGraph`, `MemoryArchitecture`, `MultiGpuBalancer`) |
| `std`       | `std::error::Error`, global governor/scheduler registration, and `CAULDRUN_DISABLE_{METAL,HIP}` / `CAULDRUN_ISOLATED` probes                                                       |
| `scheduler` | `WorkScheduler`, `Scope`, `ThreadPool`, topology/NUMA/QoS, `CancelToken`, `PauseBarrier`, `ThermalState`, `DesktopGpuYieldState`, OS idle/GPU-busy probes, zero-copy local SHM IPC (`ShmRing`/`ShmBulkArena`) + per-user lock-free `ShmArbiter`, `Sme2Governor`, `HardwareArbiter`, `calibrate_host` |
| `metal`     | Zero-copy Unified-Memory Apple Metal runtime, `MetalFlight`, `MTLIndirectCommandBuffer`-backed `MetalComputeGraph`, `MTLBinaryArchive` cache, LRU arena, `DS_FLOAT2_MSL_HEADER`    |
| `hip`       | Dynamic-FFI AMD HIP/ROCm runtime (zero build-time SDK), HSACO cache, `HipFlight`, `HipComputeGraph`, LRU arena, `DS_FLOAT2_HIP_HEADER`                                             |
| `cluster`   | `#![forbid(unsafe_code)]` `LocalCas` (pin ledger, LRU mark-and-sweep GC, streaming & resumable I/O), `DagExecutor` + `TaskReceiptCache` CAS memoization, audited `ChaCha20-Poly1305` AEAD envelopes, pure-Rust `rustls` TLS 1.3 mTLS (`PullCoordinator`/`PullWorker` with Ed25519 X.509 `AttestedClaims`, CRL/rotation, cost-tier routing, and checkpointed straggler speculation), SPAKE2 6-digit PIN pairing, live UDP multicast mDNS (`224.0.0.251:5353`), `< 50 ms` cancel, and `cauldrun-worker` daemon/service templates |
| `http-cas`  | Zero-SDK presigned HTTP/1.1 + TLS 1.3 `HttpPresignedCas` (`BlobStoreBackend`) for S3 / R2 / GCS / MinIO storing ciphertext-only envelopes                                         |
| `full`      | `scheduler` + `metal` + `hip` + `cluster` + `http-cas`                                                                                                                             |
| `trace`     | Opt-in zero-cost Chrome Trace (`chrome://tracing` / Perfetto) lock-free ring instrumentation                                                                                       |

## Runtime Environment Overrides

`CAULDRUN_FAST_LANES`, `CAULDRUN_ECORE_BATCH`, `CAULDRUN_SME2_UNITS`, `CAULDRUN_PIN_DOMAINS`, `CAULDRUN_PROFILE_CACHE`, `CAULDRUN_ISOLATED`, `CAULDRUN_DISABLE_METAL`, `CAULDRUN_METAL_CACHE_DIR`, `CAULDRUN_DISABLE_HIP`, `CAULDRUN_HIP_CACHE_DIR`.

## Verification & Proof Notes

Cauldrun's concurrency protocols, memory provenance, FFI boundaries, wire parsers, and ~48-bit double-single GPU math are verified by Miri (`-Zmiri-strict-provenance`), exhaustive `loom` models, ThreadSanitizer, `#[cfg(kani)]` harnesses, formal `TLA+` specs, `cargo-fuzz` harnesses, `100,000`-dispatch GPU soak tests, and 60-digit exact decimal GPU oracles:

- [`docs/proofs/README.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/README.md) — full verification index, [`scripts/verify_formal.sh`](https://github.com/witchcraft-eda/cauldrun/blob/main/scripts/verify_formal.sh), `#[cfg(kani)]` harnesses, `TLA+` specs (`docs/proofs/tla/`), and `cargo-fuzz` targets
- [`docs/proofs/memstack_fission.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/memstack_fission.md) — `MemStack` disjointness, `LANE_ALIGN`, overflow safety, `Scratch::Growable`, and `DeterministicFold`
- [`docs/proofs/scheduler_concurrency.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/scheduler_concurrency.md) — work-stealing deque, `JobSlot` epoch ABA-freedom, `CancelToken`, and unwind soundness
- [`docs/proofs/arbiter_and_sme2_liveness.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/arbiter_and_sme2_liveness.md) — `Sme2Governor` conservation/re-entrancy and `HardwareArbiter` sliding-TTL invariants
- [`docs/proofs/ds_float2_error_bounds.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/ds_float2_error_bounds.md) — Dekker/Knuth EFT bounds, `ds_sincos` / `ds_complex`, and 60-digit Metal oracle
- [`docs/proofs/metal_ffi_safety.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/metal_ffi_safety.md) — Objective-C ownership, pre-validation, and `MetalFlight` lifetime soundness
- [`docs/proofs/hip_ffi_and_ds_float2.md`](https://github.com/witchcraft-eda/cauldrun/blob/main/docs/proofs/hip_ffi_and_ds_float2.md) — dynamic HIP/ROCm FFI, `gfx1201` `ds_float2` accuracy, and 100k soak certification

## Measured Baselines & Examples

On **Apple M6** (`12` physical cores: `2 Super + 4 Performance + 6 Efficiency`, `SME2`, Metal UMA):
- `MemStack` 6-lane fission barrier: `1.41 µs` (`0` heap allocations)
- `Sme2Governor` acquire/drop: `4.8 ns` uncontended · `2.2 ns` re-entrant
- `Metal` empty command-buffer floor: `16.8 µs` · `SharedMetalArena` warm lease: `15.2 ns`

On **AMD Ryzen 7 9800X3D (Zen 5) + Radeon RX 9070 XT (`gfx1201`)**:
- `100,000` `ds_add` HIP dispatches: `1.31 s` (`76,091` dispatches/s, `0.00 MiB` VRAM drift, `< 1e-13` per-op `ds_float2` / `ds_complex` error)

See [`examples/`](https://github.com/witchcraft-eda/cauldrun/tree/main/examples) (`work_scheduler`, `hardware_arbiter`, `metal_compute`, `metal_flight`, `hip_compute`) and [`benches/runtime_bench.rs`](https://github.com/witchcraft-eda/cauldrun/blob/main/benches/runtime_bench.rs).

## License

`AGPL-3.0-or-later`. See [LICENSE](https://github.com/witchcraft-eda/cauldrun/blob/main/LICENSE).
