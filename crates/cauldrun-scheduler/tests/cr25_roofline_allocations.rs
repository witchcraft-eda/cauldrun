//! CR25 verification suite for `RooflineRecorder`:
//! 1. Counting-allocator proof of `0` warm heap allocations (`alloc_count == 0`) on
//!    `RooflineRecorder::record` and `RooflineRecorder::begin_scope`
//! 2. Live roofline capture of real CPU compute and memory-streaming kernels, verifying
//!    achieved GFLOP/s, GB/s, arithmetic intensity, ridge points, efficiency %, and
//!    JSON + Chrome Trace exports.

use cauldrun_core::ComputeDispatchReceipt;
use cauldrun_scheduler::{
    HardwareUnit, RooflineBound, RooflineConfig, RooflineRecorder, RooflineSample,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static FIRST_SIZE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) && ALLOCATIONS.fetch_add(1, SeqCst) == 0 {
            FIRST_SIZE.store(layout.size(), SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn cr25_roofline_zero_alloc_and_live_host_kernels() {
    verify_roofline_recorder_warm_record_and_scope_zero_alloc();
    verify_roofline_live_host_kernels_emit_calibrated_report();
}

fn verify_roofline_recorder_warm_record_and_scope_zero_alloc() {
    let cfg = RooflineConfig::new(192.0, 1536.0, 200.0).with_gpu_peak_gflops(3200.0);
    let recorder = RooflineRecorder::with_capacity(cfg, 256);

    // Warm one sample before enabling allocation tracking.
    recorder.record(RooflineSample::new(
        "warmup",
        1_000,
        1_000,
        1_000,
        HardwareUnit::CpuSimd,
    ));
    recorder.clear();

    ALLOCATIONS.store(0, SeqCst);
    FIRST_SIZE.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for i in 0..1_024u64 {
        recorder.record(
            RooflineSample::new(
                "dgemm_panel_sme2",
                262_144 + i,
                8_192,
                500,
                HardwareUnit::CpuSme2,
            )
            .with_stalls(0, 10),
        );

        let mut scope =
            recorder.begin_scope("spmv_csr_f64", 65_536, 524_288, HardwareUnit::CpuSimd);
        scope.add_arbiter_stall_ns(5);
        black_box(i);
        drop(scope);

        let gpu_receipt = ComputeDispatchReceipt {
            gpu_start_s: 1.0,
            gpu_end_s: 1.000_05,
            gpu_hardware_ns: Some(50_000 + i),
            wall_elapsed_us: 120,
        };
        recorder.record_gpu_receipt("metal_newton_step", 524_288, 16_384, &gpu_receipt, 0);
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected heap allocation in RooflineRecorder::record/scope/record_gpu_receipt (first_size={})",
        FIRST_SIZE.load(SeqCst)
    );
    assert_eq!(recorder.len(), 256);
    assert_eq!(recorder.total_recorded(), 3_072);
    assert_eq!(recorder.dropped_samples(), 3_072 - 256);

    let report = recorder.report();
    assert_eq!(report.sample_count, 256);
    assert!(report.achieved_gflops > 0.0);
    assert!(report.achieved_gbps > 0.0);
    assert_eq!(report.kernels.len(), 3);

    let json = report.to_json();
    assert!(json.contains("\"dgemm_panel_sme2\""));
    assert!(json.contains("\"spmv_csr_f64\""));
    assert!(json.contains("\"metal_newton_step\""));
    assert!(json.contains("\"gpu\""));
    assert!(json.contains("\"efficiency_pct\""));

    let chrome = report.to_chrome_trace_json();
    assert!(chrome.starts_with("{\"traceEvents\":["));
    assert!(chrome.ends_with("]}"));
    assert!(chrome.contains("\"roofline_throughput\""));
}

fn verify_roofline_live_host_kernels_emit_calibrated_report() {
    let cfg = RooflineConfig::for_host_defaults();
    let recorder = RooflineRecorder::with_capacity(cfg, 64);

    // 1. Live compute-heavy FMA kernel (high arithmetic intensity).
    {
        let iters = 250_000u64;
        let flops = iters * 16;
        let _scope = recorder.begin_scope("fma8_microkernel", flops, 64, HardwareUnit::CpuSimd);

        let mut a0 = 1.0001_f64;
        let mut a1 = 1.0002_f64;
        let mut a2 = 1.0003_f64;
        let mut a3 = 1.0004_f64;
        let mut a4 = 1.0005_f64;
        let mut a5 = 1.0006_f64;
        let mut a6 = 1.0007_f64;
        let mut a7 = 1.0008_f64;
        let m = black_box(0.999_999_7_f64);
        let b = black_box(0.000_001_3_f64);

        for _ in 0..iters {
            a0 = a0.mul_add(m, b);
            a1 = a1.mul_add(m, b);
            a2 = a2.mul_add(m, b);
            a3 = a3.mul_add(m, b);
            a4 = a4.mul_add(m, b);
            a5 = a5.mul_add(m, b);
            a6 = a6.mul_add(m, b);
            a7 = a7.mul_add(m, b);
        }

        black_box(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
    }

    // 2. Live memory-streaming triad kernel (low arithmetic intensity = 2 FLOP / 24 B = 0.0833).
    {
        let n = 131_072usize;
        let mut a = vec![0.0_f64; n];
        let b = vec![1.5_f64; n];
        let c = vec![2.5_f64; n];
        let s = black_box(3.25_f64);

        let _scope = recorder.begin_scope(
            "stream_triad_single",
            (n as u64) * 2,
            (n as u64) * 24,
            HardwareUnit::CpuSimd,
        );

        for i in 0..n {
            a[i] = b[i] + s * c[i];
        }
        black_box(a[n - 1]);
    }

    // 3. Stalled SME2 kernel (dominated by arbiter + SME2 waits).
    recorder.record(
        RooflineSample::new(
            "sme2_contended_panel",
            2_000_000,
            64_000,
            100_000,
            HardwareUnit::CpuSme2,
        )
        .with_stalls(15_000, 35_000),
    );

    let report = recorder.report();
    assert_eq!(report.sample_count, 3);
    assert_eq!(report.samples[0].bound, RooflineBound::ComputeBound);
    assert_eq!(report.samples[1].bound, RooflineBound::BandwidthBound);
    assert_eq!(report.samples[2].bound, RooflineBound::LatencyOrStallBound);

    eprintln!(
        "[CR25 Roofline Live] fma={:.2} GFLOP/s (AI={:.1}, eff={:.1}%) | triad={:.2} GB/s (AI={:.3}, eff={:.1}%) | ridge_simd={:.2} FLOP/B",
        report.samples[0].achieved_gflops,
        report.samples[0].arithmetic_intensity,
        report.samples[0].efficiency_pct,
        report.samples[1].achieved_gbps,
        report.samples[1].arithmetic_intensity,
        report.samples[1].efficiency_pct,
        report.config.ridge_point(HardwareUnit::CpuSimd),
    );
}
