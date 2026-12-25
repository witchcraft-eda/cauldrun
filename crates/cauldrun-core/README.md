# cauldrun-core

Safe (`#![forbid(unsafe_code)]`), `#![no_std]` execution traits, `MemStack` lane fission,
and hardware arbitration hooks.

```rust
use cauldrun_core::{Executor, LANE_ALIGN, MemBuffer, Scratch, StackReq};

let mut buf = MemBuffer::new(StackReq::new_aligned::<u64>(16, LANE_ALIGN));
let mut scratch = Scratch::from(&mut buf);
let stack = scratch
    .try_as_stack(StackReq::new_aligned::<u64>(8, LANE_ALIGN))
    .unwrap();

let (left, right) = Executor::Seq.join(stack, |_, _| 20usize, |_, _| 22usize);
assert_eq!(left + right, 42);
```
