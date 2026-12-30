# Cauldrun

Zero-allocation parallel execution, topology-aware work-stealing, pure-Rust Apple Metal / dynamic-FFI AMD HIP compute runtimes, and TLS 1.3 mTLS owned-hardware clustering for Rust — *double, double, toil and threadpool.*

```toml
[dependencies]
cauldrun = "0.4"
```

Default features enable `scheduler` (`core` + `std`). Disable default features for `#![no_std]` + `alloc`, or enable `features = ["full"]` for `scheduler`, `metal`, `hip`, `cluster`, `http-cas`, and `wasm-workers`.

## Crate Features

| Feature        | What it provides                                                                                                                                                                   |
|:-------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core`         | `#![forbid(unsafe_code)]` `no_std + alloc` `Executor`, `MemStack` fission, `Scratch`, `DeterministicFold`, `MemoryBudget` (incl. raw `try_reserve_raw`/`release_raw` allocator hooks), `hash::Sha256`, `ds` (`f64_to_ds` / `c64_to_dsc`), `shm` ring + `4 KB` `ShmArbiterPage` layout, `compute` (`ComputeGraph`, `MemoryArchitecture`, `MultiGpuBalancer`, hardware GPU receipts), `HardwareWisdom` |
| `wasm-workers` | `#![forbid(unsafe_code)]` `no_std + alloc` `SharedArrayBuffer` `WasmWorkerBackend` (`ParallelBackend` + ABI-stable `AtomicU32` `WasmSharedRingHeader` / `WasmWorkerTaskSlot`) |
| `std`          | `std::error::Error`, global governor/scheduler registration, and `CAULDRUN_DISABLE_{METAL,HIP}` / `CAULDRUN_ISOLATED` probes                                                       |
| `scheduler`    | `WorkScheduler` (incl. speculative `race` / `try_for_each_short_circuit`), `ExecutionContext` (priority/cancel/deadline/pause/budget/lane-cap inheritance), `Scope`, `StreamPipeline` + `LatestSlot`, topology/NUMA/QoS, `Sme2Governor`, `HardwareArbiter`, `RooflineRecorder`, `HardwareWisdom`, `CodeArena` W^X JIT allocator, `MmapDiskCache`, `OocPager`, zero-copy SHM (`ShmRing`/`ShmBulkArena`/`ShmPinnedPool`/`ShmArbiter`), and OS syscall `sandbox` (`Seatbelt` / `landlock`+`seccomp-bpf` / Win32 Job-Object) |
| `metal`        | Zero-copy Unified-Memory Apple Metal runtime, dual `Interactive`/`Batch` hardware queues, `MetalSharedEvent` zero-spin waits, GPU-driven `dispatch_indirect` + multi-iteration `MTLIndirectCommandBuffer` `MetalComputeGraph`, `MTLCounterSampleBuffer` hardware GPU counters, `MTLIOCommandQueue` direct NVMe DMA, `MTLBinaryArchive` cache, LRU arena, `DS_FLOAT2_MSL_HEADER` |
| `hip`          | Dynamic-FFI AMD HIP/ROCm runtime (zero build-time SDK), HSACO cache, `HipFlight`, `HipComputeGraph` (in-place kernel param updates + repeat replay + hardware event timing), LRU arena, `DS_FLOAT2_HIP_HEADER` |
| `cluster`      | `#![forbid(unsafe_code)]` `LocalCas` (FastCDC delta sync, pin ledger, LRU GC, streaming & resumable I/O), static + dynamic `Ask/Tell` & conditional early-exit `DagExecutor` + `TaskReceiptCache`, `SimCluster` 64-bit-seeded fault-injection replay, `WorkerSandboxPolicy`, audited `ChaCha20-Poly1305` AEAD envelopes, pure-Rust `rustls` TLS 1.3 mTLS (`PullCoordinator`/`PullWorker` with Ed25519 X.509 `AttestedClaims`, `HardwareWisdom` heterogeneous routing, streaming `ChunkProgress` frames, CRL/rotation, cost-tier routing, and checkpointed straggler speculation), SPAKE2 6-digit PIN pairing, live UDP multicast mDNS (`224.0.0.251:5353`), `< 50 ms` cancel, and `cauldrun-worker` daemon/service templates |
| `http-cas`     | Zero-SDK presigned HTTP/1.1 + TLS 1.3 `HttpPresignedCas` (`BlobStoreBackend`) for S3 / R2 / GCS / MinIO storing ciphertext-only envelopes                                         |
| `full`         | `scheduler` + `metal` + `hip` + `cluster` + `http-cas` + `wasm-workers`                                                                                                            |
| `trace`        | Opt-in zero-cost Chrome Trace (`chrome://tracing` / Perfetto) lock-free ring instrumentation                                                                                       |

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

On **AMD Ryzen 7 9800X3D (Zen 5, 8 physical / 16 logical CPUs, 96 MiB L3) + Radeon RX 9070 XT (`gfx1201`)**:
- `MemStack` 8-lane fission barrier: `0.97 µs` (Windows) · `1.23 µs` (WSL2) (`0` heap allocations)
- Work-stealing `256×1` chunks: `5.3–6.0 ns/chunk` (`CCD LocalDomain`: `5.3 ns/chunk`, `cross_ccd = 0`, `0` heap allocations)
- `Sme2Governor` acquire/drop: `13.4 ns` uncontended · `5.5 ns` re-entrant · `HardwareArbiter` preemption `p50 = 1.9 µs` / `p99 = 18.8 µs`
- Local SHM IPC (`256 MiB`): `ShmBulkArena` zero-copy `0.16–0.18 µs` · `ShmRing` `64 KiB` stream `4.8–7.1 ms` (`38–56 GB/s`, `0` heap allocations) · `4 KB` `ShmArbiter` `0.28–0.38 ns` idle / `5.3–6.2 ns/op` under 8-thread contention
- `HipArena` `64 KiB` steady-state lease: `31.2–32.8 ns` (`0` stalls, `0` Rust heap allocations) · `HipGraphExec` 1,000-launch replay `44.2 µs` CPU enqueue (`12.5×` vs `HipFlight` on ROCm 7.2) · 3-stream `24×16 MiB` pipeline `59.2–62.3 ms` (`12.9–13.6 GB/s`)
- `100,000` `ds_add` HIP dispatches: `1.31 s` (`76,091` dispatches/s, `0.00 MiB` VRAM drift, `< 1e-13` per-op `ds_float2` / `ds_complex` error)

See [`examples/`](https://github.com/witchcraft-eda/cauldrun/tree/main/examples) (`work_scheduler`, `hardware_arbiter`, `metal_compute`, `metal_flight`, `hip_compute`) and [`benches/runtime_bench.rs`](https://github.com/witchcraft-eda/cauldrun/blob/main/benches/runtime_bench.rs).

## License

`AGPL-3.0-or-later`. See [LICENSE](https://github.com/witchcraft-eda/cauldrun/blob/main/LICENSE).
