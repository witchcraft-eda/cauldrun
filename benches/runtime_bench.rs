//! Runtime micro-benchmarks for `cauldrun`:
//! - `WorkScheduler` fine-grain & coarse-grain dispatch (`1T` vs `FastPool` vs `FastPool + E-cores`)
//! - `MemStack` lane-fission zero-allocation throughput
//! - `Sme2Governor` uncontended & re-entrant acquire/release latency
//! - Apple Metal empty command-buffer dispatch floor and `SharedMetalArena` lease overhead

use cauldrun::metal::{MetalContext, SharedMetalArena};
use cauldrun::{
    HardwareTopology, LANE_ALIGN, LocalityPolicy, MemBuffer, MemStack, SchedulerPolicy,
    Sme2Governor, StackReq, WorkScheduler,
};
use std::hint::black_box;
use std::time::Instant;

fn bench_dispatch(sched: &WorkScheduler) {
    let n_fine = 4_096usize;
    let mut data = vec![1.0_f64; n_fine];

    // Warm up workers.
    sched
        .interactive()
        .for_each_mut(&mut data, |x, _| *x += 1.0)
        .unwrap();

    let iters = 200usize;
    let t_serial = Instant::now();
    for _ in 0..iters {
        sched
            .interactive()
            .max_lanes(1)
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_serial = t_serial.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_fast = Instant::now();
    for _ in 0..iters {
        sched
            .interactive()
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_fast = t_fast.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_batch = Instant::now();
    for _ in 0..iters {
        sched
            .batch(500)
            .for_each_mut(&mut data, |x, _| {
                *x = (*x * 1.000_001).sin() + 1.0;
            })
            .unwrap();
    }
    let us_batch = t_batch.elapsed().as_secs_f64() * 1e6 / iters as f64;

    black_box(&data);
    println!(
        "WorkScheduler 4096 sin() : 1T={us_serial:.1} us | FastPool={us_fast:.1} us ({:.2}x) | Batch={us_batch:.1} us ({:.2}x)",
        us_serial / us_fast,
        us_serial / us_batch,
    );
}

fn bench_fission(sched: &WorkScheduler) {
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<f64>(256, LANE_ALIGN);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
    let iters = 2_000usize;

    let t0 = Instant::now();
    for _ in 0..iters {
        let stack = MemStack::new(&mut buf);
        exec.fission_for_each(exec.lanes(), stack, |lane, _, sub_stack| {
            let (slice, _) = sub_stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
            slice[0].write(lane as f64);
            black_box(slice.as_ptr());
        });
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "MemStack lane fission ({} lanes): {us:.2} us / barrier",
        exec.lanes()
    );
}

fn bench_sme2_governor() {
    let gov = Sme2Governor::with_limit(3);
    let iters = 100_000usize;

    let t_uncontended = Instant::now();
    for _ in 0..iters {
        let p = gov.try_acquire().unwrap();
        black_box(&p);
    }
    let ns_uncontended = t_uncontended.elapsed().as_secs_f64() * 1e9 / iters as f64;

    let outer = gov.try_acquire().unwrap();
    let t_reentrant = Instant::now();
    for _ in 0..iters {
        let inner = gov.try_acquire().unwrap();
        black_box(&inner);
    }
    let ns_reentrant = t_reentrant.elapsed().as_secs_f64() * 1e9 / iters as f64;
    drop(outer);

    println!(
        "Sme2Governor acquire/drop : uncontended={ns_uncontended:.1} ns | re-entrant={ns_reentrant:.1} ns"
    );
}

fn bench_metal() {
    let Some(ctx) = MetalContext::global() else {
        println!("Metal benchmark skipped (Metal unavailable or CAULDRUN_DISABLE_METAL=1)");
        return;
    };

    ctx.dispatch_empty_noop().expect("warmup noop");

    let iters = 200usize;
    let t_noop = Instant::now();
    for _ in 0..iters {
        ctx.dispatch_empty_noop().expect("empty noop");
    }
    let us_noop = t_noop.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let arena = SharedMetalArena::new(ctx);
    let _warm = arena.lease::<f32>(4096).expect("warm lease");
    drop(_warm);

    let lease_iters = 50_000usize;
    let t_lease = Instant::now();
    for _ in 0..lease_iters {
        let lease = arena.lease::<f32>(4096).expect("pooled lease");
        black_box(lease.as_ptr());
    }
    let ns_lease = t_lease.elapsed().as_secs_f64() * 1e9 / lease_iters as f64;

    println!(
        "Metal ({}) : empty_noop={us_noop:.1} us | SharedMetalArena warm lease={ns_lease:.1} ns",
        ctx.device_name()
    );
}

fn bench_numa_locality() {
    let host = WorkScheduler::global();
    let lanes = host.fast_lanes().max(4);
    let half = (lanes / 2).max(1);
    let rem = lanes.saturating_sub(half).max(1);

    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.pin_workers_to_domains = false;
    policy.efficiency_lanes = 0;
    policy.use_ecores_for_coarse_batch = false;
    policy = policy.with_fast_domains(vec![half, rem], vec![0, 1]);

    let sched = WorkScheduler::with_policy(policy);
    let mut data = vec![1.0_f64; 16_384];
    sched.par_first_touch_fill(&mut data, 1.0);

    let iters = 100usize;
    let measure = |loc: LocalityPolicy, buf: &mut [f64]| -> f64 {
        let t0 = Instant::now();
        for _ in 0..iters {
            sched
                .batch(100)
                .fast_only()
                .locality(loc)
                .for_each_mut(buf, |x, _| {
                    *x = (*x * 1.000_000_1) + 0.25;
                })
                .unwrap();
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    let us_dom = measure(LocalityPolicy::LocalDomain, &mut data);
    let us_numa = measure(LocalityPolicy::LocalNuma, &mut data);
    let us_all = measure(LocalityPolicy::AllDomains, &mut data);
    black_box(&data);

    println!(
        "NUMA 2-node locality ({} lanes): LocalDomain={us_dom:.1} us | LocalNuma={us_numa:.1} us | AllDomains={us_all:.1} us",
        sched.fast_lanes()
    );
}

fn main() {
    let topo = HardwareTopology::detect();
    let sched = WorkScheduler::global();
    println!("cauldrun runtime_bench on {}", topo.summary_line());

    bench_dispatch(sched);
    bench_fission(sched);
    bench_sme2_governor();
    bench_numa_locality();
    bench_metal();
}
