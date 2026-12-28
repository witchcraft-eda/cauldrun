use super::scheduler::RunningMedian;

fn reference_median(samples: &[u64]) -> u64 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

#[test]
fn running_median_matches_exact_sorted_upper_median_across_sequences() {
    let sequences: &[Vec<u64>] = &[
        vec![10, 30, 20, 5, 25, 40, 15, 35],
        (1..=64).collect(),
        (1..=64).rev().collect(),
        vec![7, 7, 7, 1, 7, 99, 7, 1, 99, 7],
        (0..128).map(|i| ((i * 73 + 19) % 53) as u64 * 11).collect(),
    ];

    for seq in sequences {
        let mut tracker = RunningMedian::with_capacity(seq.len());
        assert_eq!(tracker.len(), 0);
        assert_eq!(tracker.median(), 0);

        let mut seen = Vec::with_capacity(seq.len());
        for &val in seq {
            seen.push(val);
            tracker.push(val);
            assert_eq!(tracker.len(), seen.len());
            assert_eq!(
                tracker.median(),
                reference_median(&seen),
                "RunningMedian diverged after inserting {val} (len={})",
                seen.len()
            );
        }
    }
}
