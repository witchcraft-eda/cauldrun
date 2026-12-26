# cauldrun-hip

Zero-SDK-build-dependency AMD HIP/ROCm compute runtime, runtime `hiprtc` compiler with
SHA-256 on-disk HSACO caching, pinned-host asynchronous `HipFlight` pipelines, LRU buffer
arena, and ~48-bit double-single (`float2`) HIP device math primitives.

Dynamically loads `amdhip64` and `hiprtc` at runtime via C ABI FFI; compiles with identical
public types returning `HipError::Unavailable` / `None` on macOS, Miri, non-GPU hosts,
`docs.rs`, and when `CAULDRUN_DISABLE_HIP=1` is set.

```rust
use cauldrun_hip::{HipContext, ds_to_f64, f64_to_ds};

let ds = f64_to_ds(std::f64::consts::PI);
assert!((ds_to_f64(ds) - std::f64::consts::PI).abs() < 1e-13);

let _gpu_ready = HipContext::global().is_some();
```
