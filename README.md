# Cauldrun

Parallel execution, topology-aware work-stealing, and Apple Metal compute for Rust — *double, double, toil and threadpool.*

This is a preview and mostly vibe-coded, so don't expect every concurrency edge case or numerical bound to be formally proven yet — once the API settles, the plan is to validate and work through the proofs.

```toml
[dependencies]
cauldrun = "0.2"
```

Default features enable `scheduler` (`core` + `std`). Disable default features for `#![no_std]` + `alloc`, or enable `features = ["full"]` for both `scheduler` and `metal`.

| Feature     | What it provides                                                                                             |
|:----------- |:------------------------------------------------------------------------------------------------------------ |
| `core`      | Safe `no_std + alloc` `Executor`, `MemStack` lane fission, `Scratch`, and governor traits                    |
| `std`       | `std::error::Error`, global governor/scheduler hooks, and `CAULDRUN_DISABLE_METAL`                           |
| `scheduler` | `WorkScheduler`, `ThreadPool`, topology/NUMA detection, `CancelToken`, `Sme2Governor`, and `HardwareArbiter` |
| `metal`     | Zero-copy Apple Metal compute runtime and ~48-bit double-single (`float2`) MSL helpers                       |
| `full`      | Both `scheduler` and `metal`                                                                                 |
| `trace`     | Zero-cost optional Chrome Trace (`chrome://tracing`) span instrumentation                                    |

Runtime overrides: `CAULDRUN_DISABLE_METAL`, `CAULDRUN_FAST_LANES`, `CAULDRUN_ECORE_BATCH`, `CAULDRUN_SME2_UNITS`, `CAULDRUN_PIN_DOMAINS`.

See [`examples/`](https://github.com/witchcraft-eda/cauldrun/tree/main/examples) (`work_scheduler`, `hardware_arbiter`, `metal_compute`) and [`benches/runtime_bench.rs`](https://github.com/witchcraft-eda/cauldrun/blob/main/benches/runtime_bench.rs).

## License

The AGPL license is a placeholder and while we won't restrict usage further in the future, we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches, but feel free to open a pull request so we can have that conversation together and resolve the license in the direction you would like it to go.
