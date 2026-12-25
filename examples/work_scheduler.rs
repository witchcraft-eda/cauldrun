//! Demonstrates `WorkScheduler`, fluent `Dispatch` / `auto()`, zero-allocation `MemStack`
//! lane fission, and cooperative `CancelToken` / `GenerationEpoch` cancellation.

use cauldrun::{
    GenerationEpoch, HardwareTopology, LANE_ALIGN, MemBuffer, MemStack, StackReq, WorkScheduler,
};

fn main() {
    let topo = HardwareTopology::detect();
    let sched = WorkScheduler::global();

    println!("Topology : {}", topo.summary_line());
    println!("Policy   : {}", sched.policy().summary_line());

    // 1. Fluent self-tuning parallel map + deterministic ordered reduction.
    let mut values: Vec<f64> = (0..4_096).map(|i| (i as f64 + 1.0) * 0.25).collect();
    sched
        .auto()
        .for_each_mut(&mut values, |v, _ctx| {
            *v = v.sin() * v.cos() + 1.0;
        })
        .expect("parallel transform");

    let sum = sched
        .interactive()
        .reduce_ordered(&values, 128, || 0.0_f64, |acc, &x, _| acc + x, |a, b| a + b)
        .expect("bit-identical ordered reduction");
    println!("Ordered reduction sum = {sum:.12}");

    // 2. Zero-allocation 128-byte-aligned MemStack lane fission via Executor.
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<f64>(64, LANE_ALIGN);
    let mut scratch = MemBuffer::new(exec.fission_scratch_req(per_lane));
    let stack = MemStack::new(&mut scratch);

    let lane_sums: Vec<std::sync::atomic::AtomicU64> = (0..8)
        .map(|_| std::sync::atomic::AtomicU64::new(0))
        .collect();
    exec.fission_for_each(lane_sums.len(), stack, |idx, _sub_exec, sub_stack| {
        assert_eq!((sub_stack.as_ptr() as usize) % LANE_ALIGN, 0);
        let (tmp, _) =
            sub_stack.make_aligned_with::<f64>(64, LANE_ALIGN, |k| (idx as f64 + 1.0) * (k as f64));
        let total: f64 = tmp.iter().copied().sum();
        lane_sums[idx].store(total.to_bits(), std::sync::atomic::Ordering::Relaxed);
    });
    let sums: Vec<f64> = lane_sums
        .iter()
        .map(|bits| f64::from_bits(bits.load(std::sync::atomic::Ordering::Relaxed)))
        .collect();
    println!("Fission lane sums = {sums:?}");

    // 3. Cooperative cancellation via GenerationEpoch.
    let epoch = GenerationEpoch::new();
    let gen0 = epoch.token_current();
    epoch.advance();

    let cancelled = sched
        .interactive()
        .cancel(gen0)
        .for_each_index(1_024, |_i, _ctx| {});
    println!("Stale epoch result = {cancelled:?}");
    assert!(cancelled.is_err());
}
