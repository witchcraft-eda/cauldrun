# cauldrun-scheduler

Topology-aware QoS work-stealing scheduler, `Sme2Governor`, and `HardwareArbiter`.

```rust
use cauldrun_scheduler::WorkScheduler;

let sum = WorkScheduler::global()
    .auto()
    .reduce_ordered_index(128, 16, || 0usize, |acc, i, _| acc + i, |a, b| a + b)
    .unwrap();

assert_eq!(sum, (0..128).sum::<usize>());
```
