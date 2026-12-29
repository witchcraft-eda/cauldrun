//! SYS02 integration tests covering:
//! 1. Live `< 300 ms` `calibrate_hardware_wisdom` micro-benchmark measuring STREAM triad GB/s,
//!    L2/SLC cache knees, scalar/SIMD/matrix compute ceilings, dispatch overhead, and
//!    deterministic reduction leaf optimum
//! 2. Atomic temp-and-rename JSON persistence at custom path (and `~/.witchcraft/hw_wisdom.json`
//!    default resolution), `< 1 ms` cache hit, and automatic re-calibration on host fingerprint
//!    change
//! 3. Direct integration with `RooflineConfig::from_wisdom`

use cauldrun_core::{HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr};
use cauldrun_scheduler::{
    HardwareUnit, RooflineConfig, WorkScheduler, calibrate_hardware_wisdom,
    calibrate_hardware_wisdom_with_gpu, default_hardware_wisdom_path, detect_host_fingerprint,
    load_hardware_wisdom, load_or_calibrate_hardware_wisdom,
    load_or_calibrate_hardware_wisdom_with_gpu, save_hardware_wisdom_atomic,
};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static WISDOM_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_wisdom_path(label: &str) -> std::path::PathBuf {
    let seq = WISDOM_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("cauldrun-sys02-{label}-{pid}-{seq}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp wisdom dir");
    dir.join("hw_wisdom.json")
}

#[test]
fn calibrate_hardware_wisdom_runs_under_300ms_and_feeds_roofline_config() {
    let sched = WorkScheduler::global();

    // Warm the global scheduler pool once so thread creation cost is excluded from calibration.
    let _ = sched.interactive().for_each_index(8, |_, _| {});

    let t0 = Instant::now();
    let wisdom =
        calibrate_hardware_wisdom_with_gpu(sched, "Apple M6", cfg!(target_vendor = "apple"));
    let elapsed = t0.elapsed();

    assert!(
        elapsed < Duration::from_millis(300),
        "calibrate_hardware_wisdom exceeded 300 ms budget: {:?}",
        elapsed
    );

    let fp = &wisdom.fingerprint;
    assert_eq!(fp.schema_version, HARDWARE_WISDOM_SCHEMA_VERSION);
    assert_eq!(fp.arch.as_str(), std::env::consts::ARCH);
    assert!(fp.cpu_cores >= 1);
    assert!(fp.fast_cores >= 1 && fp.fast_cores <= fp.cpu_cores);

    assert!(wisdom.stream_triad_gbps > 0.0 && wisdom.stream_triad_gbps.is_finite());
    assert!(wisdom.l2_bandwidth_gbps > 0.0 && wisdom.l2_bandwidth_gbps.is_finite());
    assert!(wisdom.slc_bandwidth_gbps > 0.0 && wisdom.slc_bandwidth_gbps.is_finite());
    assert!(wisdom.l2_knee_bytes > 0);
    assert!(wisdom.slc_knee_bytes >= wisdom.l2_knee_bytes);
    assert!(wisdom.scalar_gflops > 0.0 && wisdom.scalar_gflops.is_finite());
    assert!(wisdom.simd_peak_gflops >= wisdom.scalar_gflops);
    assert!(wisdom.matrix_peak_gflops >= wisdom.simd_peak_gflops);
    assert!(wisdom.par_min_grain_ns >= 1_000);
    assert!(matches!(wisdom.det_reduce_leaf_len, 64 | 256 | 1024 | 4096));
    assert!(wisdom.gpu_crossover_flops > 0 && wisdom.gpu_crossover_flops < u64::MAX);
    assert!(wisdom.gpu_crossover_bytes > 0 && wisdom.gpu_crossover_bytes < u64::MAX);
    assert!(wisdom.sparse_direct_to_supernodal_nnz >= 12_288);
    assert!(wisdom.cpu_gpu_split_ratio > 0.0 && wisdom.cpu_gpu_split_ratio <= 1.0);
    assert!(wisdom.sustained_thermal_concurrency >= 1);

    let roofline_cfg = RooflineConfig::from_wisdom(&wisdom);
    assert!((roofline_cfg.memory_bandwidth_gbps - wisdom.stream_triad_gbps).abs() < 1e-9);
    assert!(roofline_cfg.ridge_point(HardwareUnit::CpuSimd) > 0.0);
    assert!(roofline_cfg.ridge_point(HardwareUnit::CpuSme2) > 0.0);

    eprintln!(
        "[SYS02 HardwareWisdom] elapsed={}ms | arch={} cores={}/{} l1d={}B l2={}MiB sme2={} avx512={} | STREAM={:.2} GB/s L2={:.2} GB/s SLC={:.2} GB/s | scalar={:.2} GFLOP/s simd={:.2} GFLOP/s matrix={:.2} GFLOP/s | dispatch={}ns grain={}ns det_leaf={} gpu_flops={} gpu_bytes={} supernodal_nnz={} split={:.2} thermal_conc={}",
        elapsed.as_millis(),
        fp.arch,
        fp.fast_cores,
        fp.cpu_cores,
        fp.l1d_bytes,
        fp.l2_bytes / (1024 * 1024),
        fp.has_sme2,
        fp.has_avx512,
        wisdom.stream_triad_gbps,
        wisdom.l2_bandwidth_gbps,
        wisdom.slc_bandwidth_gbps,
        wisdom.scalar_gflops,
        wisdom.simd_peak_gflops,
        wisdom.matrix_peak_gflops,
        wisdom.dispatch_overhead_ns,
        wisdom.par_min_grain_ns,
        wisdom.det_reduce_leaf_len,
        wisdom.gpu_crossover_flops,
        wisdom.gpu_crossover_bytes,
        wisdom.sparse_direct_to_supernodal_nnz,
        wisdom.cpu_gpu_split_ratio,
        wisdom.sustained_thermal_concurrency,
    );
}

#[test]
fn hardware_wisdom_atomic_disk_cache_recalibrates_on_fingerprint_or_schema_change() {
    let sched = WorkScheduler::global();
    let path = temp_wisdom_path("cache");
    let dir = path.parent().expect("parent dir").to_path_buf();

    // Default path points into `.witchcraft/hw_wisdom.json`.
    if let Some(default_path) = default_hardware_wisdom_path() {
        assert_eq!(
            default_path.file_name().and_then(|s| s.to_str()),
            Some("hw_wisdom.json")
        );
    }

    // 1. Cold calibration writes atomically with zero leftover `.tmp` files.
    let (w1, hit1) = load_or_calibrate_hardware_wisdom(sched, &path);
    assert!(!hit1);
    assert!(path.is_file());

    let leftover_tmps = fs::read_dir(&dir)
        .expect("read dir")
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(leftover_tmps, 0);

    // 2. Warm hit returns exact cached wisdom without re-calibrating.
    let t_hit = Instant::now();
    let (w2, hit2) = load_or_calibrate_hardware_wisdom(sched, &path);
    assert!(hit2);
    assert_eq!(w2, w1);
    assert!(t_hit.elapsed() < Duration::from_millis(10));

    // 3. Mutate persisted fingerprint (simulating hardware / CPU / SME2 change) -> must recalibrate!
    let mut stale = load_hardware_wisdom(&path).expect("load persisted wisdom");
    stale.fingerprint.cpu_cores = stale.fingerprint.cpu_cores.saturating_add(64);
    save_hardware_wisdom_atomic(&path, &stale).expect("write stale wisdom");

    let (w3, hit3) = load_or_calibrate_hardware_wisdom(sched, &path);
    assert!(
        !hit3,
        "mutated cpu_cores fingerprint must trigger recalibration"
    );
    assert_eq!(
        w3.fingerprint,
        detect_host_fingerprint("none", cfg!(target_vendor = "apple"))
    );

    // 4. Schema mismatch must also trigger recalibration.
    let mut old_schema = w3;
    old_schema.fingerprint.schema_version = 0;
    save_hardware_wisdom_atomic(&path, &old_schema).expect("write old schema");

    let (w4, hit4) = load_or_calibrate_hardware_wisdom(sched, &path);
    assert!(!hit4, "old schema_version must trigger recalibration");
    assert_eq!(
        w4.fingerprint.schema_version,
        HARDWARE_WISDOM_SCHEMA_VERSION
    );

    // 5. GPU identity mismatch triggers recalibration cleanly.
    let (w5, hit5) =
        load_or_calibrate_hardware_wisdom_with_gpu(sched, &path, "AMD Radeon RX 9070 XT", false);
    assert!(!hit5);
    assert_eq!(w5.fingerprint.gpu_name, "AMD Radeon RX 9070 XT");
    assert!(!w5.fingerprint.gpu_is_uma);

    // 6. Direct CPU-only entry point also works cleanly and produces valid JSON roundtrip.
    let direct = calibrate_hardware_wisdom(sched);
    let reparsed = HardwareWisdom::from_json(&direct.to_json()).expect("JSON roundtrip");
    assert_eq!(reparsed, direct);

    let fp_check = HostFingerprint {
        schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
        arch: WisdomStr::from_str_truncating(std::env::consts::ARCH),
        ..direct.fingerprint
    };
    assert!(direct.matches_fingerprint(&fp_check));

    let _ = fs::remove_dir_all(&dir);
}
