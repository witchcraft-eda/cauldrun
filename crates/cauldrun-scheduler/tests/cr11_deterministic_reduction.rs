//! Integration tests for CR11 thread-count-invariant deterministic fixed-arity tree reduction.

use cauldrun_core::{
    DeterministicBackend, DeterministicFold, Executor, LANE_ALIGN, MemBuffer, MemStack, StackReq,
};
use cauldrun_scheduler::WorkScheduler;

#[test]
fn deterministic_tree_reduction_is_bit_identical_across_thread_counts_and_skew() {
    // Non-associative IEEE-754 f64 dataset with large cancellation and wide dynamic range
    // so ANY difference in reduction tree shape produces different low mantissa bits.
    let data: Vec<f64> = (0..4_099)
        .map(|i| {
            let x = (i as f64) * 0.137_913_27 - 275.25;
            let sign = if i % 3 == 0 { 1.0 } else { -1.0 };
            sign * (1.0e9 + x * x * 1.0e-2) + ((i as f64) * 0.713 + 1.0).recip()
        })
        .collect();

    let leaf_size = 23usize;
    let fold_cfg = DeterministicFold::new(leaf_size);

    // 1. Canonical serial `Executor::Seq` reference.
    let mut seq_buf = MemBuffer::new(StackReq::new_aligned::<u8>(LANE_ALIGN, LANE_ALIGN));
    let canonical = fold_cfg.reduce_slice(
        Executor::Seq,
        MemStack::new(&mut seq_buf),
        &data,
        || 0.0_f64,
        |acc, &v, _| acc + v,
        |a, b| a + b,
    );

    // 2. `DeterministicBackend` replay across 1, 2, 4, 8 simulated lanes.
    for lanes in [1usize, 2, 4, 8] {
        let det = DeterministicBackend::new(lanes);
        let exec = det.executor();
        let mut buf = MemBuffer::new(
            exec.fission_scratch_req(StackReq::new_aligned::<u8>(LANE_ALIGN, LANE_ALIGN)),
        );

        let got = fold_cfg.reduce_slice(
            exec,
            MemStack::new(&mut buf),
            &data,
            || 0.0_f64,
            |acc, &v, _| acc + v,
            |a, b| a + b,
        );
        assert_eq!(got.to_bits(), canonical.to_bits());
    }

    // 3. Multi-threaded `WorkScheduler` across 1, 2, 4, 8, and `auto` lanes under heavy skew.
    let sched = WorkScheduler::isolated(8);

    for max_lanes in [1usize, 2, 4, 8] {
        let got = sched
            .interactive()
            .max_lanes(max_lanes)
            .reduce_deterministic_index(
                data.len(),
                leaf_size,
                || 0.0_f64,
                |acc, i, _| {
                    // Inject deterministic per-index latency skew to force heavy work stealing.
                    if i % 97 == 0 {
                        for _ in 0..80 {
                            std::hint::spin_loop();
                        }
                    }
                    acc + data[i]
                },
                |a, b| a + b,
            )
            .expect("deterministic reduction completes");

        assert_eq!(
            got.to_bits(),
            canonical.to_bits(),
            "bit mismatch at max_lanes={max_lanes}: got={got:.17e} canonical={canonical:.17e}"
        );
    }

    let auto_got = sched
        .auto()
        .reduce_deterministic(
            &data,
            leaf_size,
            || 0.0_f64,
            |acc, &v, _| acc + v,
            |a, b| a + b,
        )
        .expect("auto deterministic reduction completes");

    assert_eq!(auto_got.to_bits(), canonical.to_bits());

    // 4. Empty input returns identity cleanly.
    let empty_got = sched
        .interactive()
        .reduce_deterministic_index(0, leaf_size, || 42.5_f64, |acc, _, _| acc, |a, b| a + b)
        .expect("empty deterministic reduction");
    assert_eq!(empty_got.to_bits(), 42.5_f64.to_bits());
}
