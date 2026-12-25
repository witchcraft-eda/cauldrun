# cauldrun-metal

Zero-copy Unified-Memory Apple Metal compute runtime and ~48-bit double-single (`float2`)
MSL helpers. Compiles as `MetalError::Unavailable` stubs on non-Apple targets.

```rust
use cauldrun_metal::{MetalContext, ds_to_f64, f64_to_ds};

let ds = f64_to_ds(std::f64::consts::PI);
assert!((ds_to_f64(ds) - std::f64::consts::PI).abs() < 1e-13);

let _gpu_ready = MetalContext::global().is_some();
```
