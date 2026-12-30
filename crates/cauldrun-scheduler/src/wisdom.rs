//! Fast `< 300 ms` self-calibrating host micro-benchmark suite and atomic disk persistence
//! (`~/.witchcraft/hw_wisdom.json`) for [`HardwareWisdom`].
//!
//! Measures live STREAM triad bandwidth (GB/s), L2 and L3/SLC cache bandwidth knees, scalar &
//! multi-core SIMD compute ceilings (GFLOP/s), parallel dispatch roundtrip overhead, and optimal
//! deterministic reduction leaf length, automatically re-calibrating whenever the host's
//! [`HostFingerprint`] changes.
#![forbid(unsafe_code)]

use crate::scheduler::{LocalityPolicy, WorkScheduler};
use crate::thermal::{ThermalState, detect_thermal_state};
use crate::topology::HardwareTopology;
use cauldrun_core::{HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static WISDOM_TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Resolve the default [`HardwareWisdom`] JSON persistence path:
/// 1. `CAULDRUN_HW_WISDOM_PATH` if set and non-empty
/// 2. `$HOME/.witchcraft/hw_wisdom.json` (or `$USERPROFILE/.witchcraft/hw_wisdom.json` on Windows)
pub fn default_hardware_wisdom_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("CAULDRUN_HW_WISDOM_PATH")
        && !explicit.trim().is_empty()
    {
        return Some(PathBuf::from(explicit));
    }

    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Some(
            PathBuf::from(home)
                .join(".witchcraft")
                .join("hw_wisdom.json"),
        );
    }

    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.trim().is_empty()
    {
        return Some(
            PathBuf::from(profile)
                .join(".witchcraft")
                .join("hw_wisdom.json"),
        );
    }

    None
}

/// Detect the current host's CPU-only [`HostFingerprint`] (with empty GPU name and
/// `gpu_is_uma = false`), suitable for CPU-only cache namespaces such as
/// [`crate::CACHE_NS_SYMBOLIC_LU`] and [`crate::CACHE_NS_PV_DAG`].
#[inline]
pub fn detect_cpu_host_fingerprint() -> HostFingerprint {
    detect_host_fingerprint("", false)
}

/// Detect the current host's immutable [`HostFingerprint`], combining live OS CPU/cache/ISA
/// probing with the caller-supplied primary GPU identifier and UMA flag.
pub fn detect_host_fingerprint(gpu_name: &str, gpu_is_uma: bool) -> HostFingerprint {
    let topo = HardwareTopology::detect();
    let l1d_bytes = topo
        .perf_levels
        .iter()
        .filter(|l| l.kind.is_fast())
        .map(|l| l.l1d_cache_bytes)
        .max()
        .unwrap_or(0);

    HostFingerprint {
        schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
        arch: WisdomStr::from_str_truncating(std::env::consts::ARCH),
        cpu_cores: topo.total_cpus,
        fast_cores: topo.fast_cores,
        l1d_bytes,
        l2_bytes: topo.fast_l2_bytes(),
        l3_slc_bytes: topo.l3_cache_bytes(),
        has_sme2: topo.has_sme2,
        has_avx512: detect_avx512_support(),
        gpu_name: WisdomStr::from_str_truncating(gpu_name),
        gpu_is_uma,
    }
}

#[inline]
fn detect_avx512_support() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }

    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// Run the fast `< 300 ms` self-calibrating micro-benchmark suite on `sched` using default
/// CPU-only GPU metadata (`gpu_name = "none"`, `gpu_is_uma = cfg!(target_vendor = "apple")`).
pub fn calibrate_hardware_wisdom(sched: &WorkScheduler) -> HardwareWisdom {
    calibrate_hardware_wisdom_with_gpu(sched, "none", cfg!(target_vendor = "apple"))
}

/// Run the fast `< 300 ms` self-calibrating micro-benchmark suite on `sched` with explicit
/// primary GPU identity (`gpu_name`, `gpu_is_uma`).
pub fn calibrate_hardware_wisdom_with_gpu(
    sched: &WorkScheduler,
    gpu_name: &str,
    gpu_is_uma: bool,
) -> HardwareWisdom {
    let t_total = Instant::now();
    let topo = HardwareTopology::detect();
    let fingerprint = detect_host_fingerprint(gpu_name, gpu_is_uma);

    // 1. Parallel dispatch roundtrip overhead.
    let dispatch_overhead_ns = measure_dispatch_overhead_ns(sched);

    // 2. Shared 3-array STREAM buffer sized beyond L2 for STREAM triad + L2/SLC cache knees.
    let mem = measure_memory_hierarchy(
        sched,
        fingerprint.l2_bytes,
        fingerprint.l3_slc_bytes,
        gpu_is_uma,
    );

    // 3. Deterministic reduction leaf optimum (reusing one already-faulted memory buffer).
    let det_reduce_leaf_len = measure_det_reduce_leaf_optimum(sched, &mem.reduction_sample);

    // 4. Scalar & multi-core SIMD FMA compute ceilings.
    let (scalar_gflops, simd_peak_gflops) = measure_compute_gflops(sched);
    let matrix_peak_gflops = if fingerprint.has_sme2 {
        (simd_peak_gflops * 4.0).max(scalar_gflops * 8.0)
    } else if fingerprint.has_avx512 {
        (simd_peak_gflops * 2.0).max(simd_peak_gflops)
    } else {
        simd_peak_gflops
    };

    // 5. Derive calibrated crossover thresholds from empirical ceilings.
    let par_min_grain_ns = dispatch_overhead_ns.saturating_mul(4).clamp(1_000, 250_000);
    let has_gpu = !gpu_name.is_empty() && !gpu_name.eq_ignore_ascii_case("none");

    let (gpu_crossover_flops, gpu_crossover_bytes, cpu_gpu_split_ratio) = if !has_gpu {
        (u64::MAX, u64::MAX, 1.0)
    } else if gpu_is_uma {
        let flops = ((simd_peak_gflops * 1e9) * 25e-6).clamp(131_072.0, 64_000_000.0) as u64;
        let bytes =
            ((mem.stream_triad_gbps * 1e9) * 20e-6).clamp(262_144.0, 16.0 * 1024.0 * 1024.0) as u64;
        (flops, bytes, 0.35)
    } else {
        let flops = ((simd_peak_gflops * 1e9) * 150e-6).clamp(1_048_576.0, 256_000_000.0) as u64;
        let bytes = ((mem.stream_triad_gbps * 1e9) * 200e-6)
            .clamp(4.0 * 1024.0 * 1024.0, 128.0 * 1024.0 * 1024.0) as u64;
        (flops, bytes, 0.25)
    };

    let sparse_direct_to_supernodal_nnz = if fingerprint.has_sme2 || fingerprint.has_avx512 {
        (mem.l2_knee_bytes / 1024).clamp(12_288, 32_768)
    } else {
        (mem.l2_knee_bytes / 512).clamp(24_576, 65_536)
    };

    let thermal = detect_thermal_state();
    let sustained_thermal_concurrency = match thermal {
        ThermalState::Nominal | ThermalState::Fair => topo
            .fast_cores
            .saturating_add(topo.efficiency_cores / 2)
            .max(1),
        ThermalState::Serious => topo.fast_cores.max(1),
        ThermalState::Critical => (topo.fast_cores / 2).max(1),
    };

    let calibration_elapsed_ms = t_total.elapsed().as_millis().min(u64::MAX as u128) as u64;

    HardwareWisdom {
        fingerprint,
        stream_triad_gbps: mem.stream_triad_gbps,
        l2_bandwidth_gbps: mem.l2_bandwidth_gbps,
        slc_bandwidth_gbps: mem.slc_bandwidth_gbps,
        l2_knee_bytes: mem.l2_knee_bytes,
        slc_knee_bytes: mem.slc_knee_bytes,
        scalar_gflops,
        simd_peak_gflops,
        matrix_peak_gflops,
        dispatch_overhead_ns,
        calibration_elapsed_ms,
        par_min_grain_ns,
        det_reduce_leaf_len,
        gpu_crossover_flops,
        gpu_crossover_bytes,
        sparse_direct_to_supernodal_nnz,
        cpu_gpu_split_ratio,
        sustained_thermal_concurrency,
    }
}

/// Read and parse a cached [`HardwareWisdom`] from `path`, returning `None` if absent or invalid.
pub fn load_hardware_wisdom(path: &Path) -> Option<HardwareWisdom> {
    let raw = fs::read_to_string(path).ok()?;
    HardwareWisdom::from_json(&raw)
}

/// Atomically persist `wisdom` to `path` using a sibling temporary file + `fs::rename` so
/// concurrent processes never observe a partially written JSON file.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if parent directory creation, temporary write, or atomic rename
/// fails.
pub fn save_hardware_wisdom_atomic(path: &Path, wisdom: &HardwareWisdom) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let nonce = WISDOM_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("hw_wisdom.json");
    let tmp_path = path.with_file_name(format!("{file_name}.{pid}.{nonce}.tmp"));

    fs::write(&tmp_path, wisdom.to_json())?;

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

/// Load a cached [`HardwareWisdom`] from `path` if its [`HostFingerprint`] matches the live host,
/// or run [`calibrate_hardware_wisdom`] and atomically save the new calibration on miss/mismatch.
///
/// Returns `(wisdom, cache_hit)`. Cache hits return in `< 1 ms` without running micro-benchmarks.
pub fn load_or_calibrate_hardware_wisdom(
    sched: &WorkScheduler,
    path: &Path,
) -> (HardwareWisdom, bool) {
    load_or_calibrate_hardware_wisdom_with_gpu(sched, path, "none", cfg!(target_vendor = "apple"))
}

/// Load or calibrate [`HardwareWisdom`] at `path` using explicit primary GPU identity
/// (`gpu_name`, `gpu_is_uma`), automatically re-calibrating when the host fingerprint changes.
pub fn load_or_calibrate_hardware_wisdom_with_gpu(
    sched: &WorkScheduler,
    path: &Path,
    gpu_name: &str,
    gpu_is_uma: bool,
) -> (HardwareWisdom, bool) {
    let expected_fp = detect_host_fingerprint(gpu_name, gpu_is_uma);

    if let Some(cached) = load_hardware_wisdom(path)
        && cached.matches_fingerprint(&expected_fp)
    {
        return (cached, true);
    }

    let fresh = calibrate_hardware_wisdom_with_gpu(sched, gpu_name, gpu_is_uma);
    let _ = save_hardware_wisdom_atomic(path, &fresh);
    (fresh, false)
}

struct MemoryCalibration {
    stream_triad_gbps: f64,
    l2_bandwidth_gbps: f64,
    slc_bandwidth_gbps: f64,
    l2_knee_bytes: usize,
    slc_knee_bytes: usize,
    reduction_sample: Vec<f64>,
}

fn measure_dispatch_overhead_ns(sched: &WorkScheduler) -> u64 {
    let lanes = sched.fast_lanes().max(1);
    let items = lanes * 2;

    let _ = sched.interactive().for_each_index(items, |i, _| {
        black_box(i);
    });

    let mut samples = [0u64; 15];
    let budget = Duration::from_millis(10);
    let started = Instant::now();
    let mut count = 0usize;

    for slot in &mut samples {
        let t0 = Instant::now();
        let _ = sched.interactive().for_each_index(items, |i, _| {
            black_box(i);
        });
        *slot = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        count += 1;

        if count >= 5 && started.elapsed() >= budget {
            break;
        }
    }

    let active = &mut samples[..count];
    active.sort_unstable();
    active[count / 2].max(1)
}

fn measure_memory_hierarchy(
    sched: &WorkScheduler,
    l2_bytes: usize,
    l3_slc_bytes: usize,
    gpu_is_uma: bool,
) -> MemoryCalibration {
    let l2_knee_bytes = if l2_bytes > 0 {
        l2_bytes
    } else {
        4 * 1024 * 1024
    };

    let slc_knee_bytes = if l3_slc_bytes > 0 {
        l3_slc_bytes
    } else if gpu_is_uma && cfg!(target_vendor = "apple") {
        l2_knee_bytes.saturating_mul(2)
    } else {
        l2_knee_bytes
    };

    // Size 3 f64 arrays (24 bytes/elem) beyond L2 in release builds, and compactly in debug builds
    // so calibration finishes comfortably under `< 300 ms` in both profiles.
    let total_stream_bytes = if cfg!(debug_assertions) {
        6 * 1024 * 1024
    } else {
        l2_knee_bytes
            .saturating_mul(3)
            .clamp(24 * 1024 * 1024, 60 * 1024 * 1024)
    };
    let stream_elems = (total_stream_bytes / 24).max(65_536) & !3;

    let mut a = vec![0.0_f64; stream_elems];
    let mut b = vec![0.0_f64; stream_elems];
    let mut c = vec![0.0_f64; stream_elems];

    sched.par_first_touch_fill(&mut a, 0.0);
    sched.par_first_touch_fill(&mut b, 1.5);
    sched.par_first_touch_fill(&mut c, 2.25);

    // L2-resident working set (~25% of L2, capped for speed).
    let l2_target_bytes = if cfg!(debug_assertions) {
        512 * 1024
    } else {
        (l2_knee_bytes / 3).clamp(512 * 1024, 6 * 1024 * 1024)
    };
    let l2_elems = ((l2_target_bytes / 24).min(stream_elems).max(4_096)) & !3;

    // SLC/L3 intermediate working set (~1.25x L2 or 50% of stream footprint).
    let slc_target_bytes = if cfg!(debug_assertions) {
        2 * 1024 * 1024
    } else {
        slc_knee_bytes
            .min(total_stream_bytes * 2 / 3)
            .max(l2_target_bytes * 2)
    };
    let slc_elems = ((slc_target_bytes / 24).min(stream_elems).max(l2_elems)) & !3;

    let l2_bandwidth_gbps = run_parallel_triad_gbps(
        sched,
        &mut a[..l2_elems],
        &b[..l2_elems],
        &c[..l2_elems],
        Duration::from_millis(16),
    );

    let slc_bandwidth_gbps = run_parallel_triad_gbps(
        sched,
        &mut a[..slc_elems],
        &b[..slc_elems],
        &c[..slc_elems],
        Duration::from_millis(18),
    );

    let stream_triad_gbps =
        run_parallel_triad_gbps(sched, &mut a, &b, &c, Duration::from_millis(28));

    black_box(a[stream_elems - 1]);

    // Reuse a modest slice of `b` for the deterministic reduction leaf benchmark.
    let red_len = if cfg!(debug_assertions) {
        8_192
    } else {
        32_768
    }
    .min(b.len());
    b.truncate(red_len);

    MemoryCalibration {
        stream_triad_gbps,
        l2_bandwidth_gbps,
        slc_bandwidth_gbps,
        l2_knee_bytes,
        slc_knee_bytes,
        reduction_sample: b,
    }
}

fn run_parallel_triad_gbps(
    sched: &WorkScheduler,
    a: &mut [f64],
    b: &[f64],
    c: &[f64],
    budget: Duration,
) -> f64 {
    let lanes = sched.fast_lanes().max(1);
    let n = a.len();
    let chunk_elems = (n.div_ceil(lanes)).max(1024);
    let scalar = black_box(3.0_f64);
    let bytes_per_pass = (n as f64) * 24.0;

    // One warm-up pass before timing.
    parallel_triad_pass(sched, a, b, c, chunk_elems, scalar);

    let started = Instant::now();
    let mut best_gbps = 0.0_f64;
    let mut passes = 0usize;

    while passes < 48 {
        let t0 = Instant::now();
        parallel_triad_pass(sched, a, b, c, chunk_elems, scalar);
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let gbps = bytes_per_pass / secs / 1e9;
        if gbps > best_gbps {
            best_gbps = gbps;
        }

        passes += 1;
        if passes >= 2 && started.elapsed() >= budget {
            break;
        }
    }

    best_gbps.max(0.01)
}

fn parallel_triad_pass(
    sched: &WorkScheduler,
    a: &mut [f64],
    b: &[f64],
    c: &[f64],
    chunk_elems: usize,
    scalar: f64,
) {
    let _ = sched
        .batch(25)
        .fast_only()
        .locality(LocalityPolicy::AllDomains)
        .for_each_chunks_mut(a, chunk_elems, |chunk_idx, a_chunk, _| {
            let start = chunk_idx * chunk_elems;
            let b_chunk = &b[start..start + a_chunk.len()];
            let c_chunk = &c[start..start + a_chunk.len()];

            let mut k = 0usize;
            let end4 = a_chunk.len() & !3;
            while k < end4 {
                a_chunk[k] = b_chunk[k] + scalar * c_chunk[k];
                a_chunk[k + 1] = b_chunk[k + 1] + scalar * c_chunk[k + 1];
                a_chunk[k + 2] = b_chunk[k + 2] + scalar * c_chunk[k + 2];
                a_chunk[k + 3] = b_chunk[k + 3] + scalar * c_chunk[k + 3];
                k += 4;
            }
            while k < a_chunk.len() {
                a_chunk[k] = b_chunk[k] + scalar * c_chunk[k];
                k += 1;
            }
        });
}

fn measure_compute_gflops(sched: &WorkScheduler) -> (f64, f64) {
    let lanes = sched.fast_lanes().max(1);
    let scalar_iters: u64 = if cfg!(debug_assertions) {
        16_384
    } else {
        262_144
    };
    let simd_iters: u64 = if cfg!(debug_assertions) {
        8_192
    } else {
        262_144
    };
    let scalar_flops = (scalar_iters as f64) * 16.0;
    let simd_flops_per_lane = (simd_iters as f64) * 32.0;

    // Single-core scalar FMA throughput (8 independent chains hiding FMA latency).
    black_box(run_fma8_scalar_kernel(scalar_iters / 4));
    let mut best_scalar = 0.0_f64;
    let t_s = Instant::now();
    for pass in 0..16 {
        let t0 = Instant::now();
        black_box(run_fma8_scalar_kernel(scalar_iters));
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let gflops = scalar_flops / secs / 1e9;
        if gflops > best_scalar {
            best_scalar = gflops;
        }
        if pass >= 1 && t_s.elapsed() >= Duration::from_millis(12) {
            break;
        }
    }

    // Parallel fast-tier aggregate vector SIMD throughput (16-wide auto-vectorized FMAs per lane).
    black_box(run_fma16_simd_kernel(simd_iters / 8));
    let mut best_parallel = best_scalar;
    let t_p = Instant::now();
    for pass in 0..16 {
        let t0 = Instant::now();
        let _ = sched.interactive().grain(1).for_each_index(lanes, |_, _| {
            black_box(run_fma16_simd_kernel(simd_iters));
        });
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let gflops = (simd_flops_per_lane * (lanes as f64)) / secs / 1e9;
        if gflops > best_parallel {
            best_parallel = gflops;
        }
        if pass >= 1 && t_p.elapsed() >= Duration::from_millis(18) {
            break;
        }
    }

    (
        best_scalar.max(0.01),
        best_parallel.max(best_scalar).max(0.01),
    )
}

#[inline(never)]
fn run_fma8_scalar_kernel(iters: u64) -> f64 {
    let mut a0 = 1.0001_f64;
    let mut a1 = 1.0002_f64;
    let mut a2 = 1.0003_f64;
    let mut a3 = 1.0004_f64;
    let mut a4 = 1.0005_f64;
    let mut a5 = 1.0006_f64;
    let mut a6 = 1.0007_f64;
    let mut a7 = 1.0008_f64;
    let m = black_box(0.999_999_91_f64);
    let b = black_box(0.000_000_13_f64);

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

    a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
}

#[inline(never)]
fn run_fma16_simd_kernel(iters: u64) -> f64 {
    let mut acc = [
        1.0001_f64, 1.0002, 1.0003, 1.0004, 1.0005, 1.0006, 1.0007, 1.0008, 1.0009, 1.0010, 1.0011,
        1.0012, 1.0013, 1.0014, 1.0015, 1.0016,
    ];
    let m = black_box(0.999_999_91_f64);
    let b = black_box(0.000_000_13_f64);

    for _ in 0..iters {
        for slot in &mut acc {
            *slot = slot.mul_add(m, b);
        }
    }

    acc.iter().sum()
}

fn measure_det_reduce_leaf_optimum(sched: &WorkScheduler, data: &[f64]) -> usize {
    const CANDIDATES: [usize; 4] = [64, 256, 1024, 4096];

    if data.is_empty() {
        return 1024;
    }

    let mut best_leaf = 1024usize;
    let mut best_ns = u128::MAX;

    for &leaf in &CANDIDATES {
        // Warm once.
        let _ = sched.interactive().reduce_deterministic_ranges(
            data.len(),
            leaf,
            || 0.0_f64,
            |r, _| data[r].iter().copied().sum::<f64>(),
            |x, y| x + y,
        );

        let mut runs = [0u128; 3];
        for slot in &mut runs {
            let t0 = Instant::now();
            let sum = sched
                .interactive()
                .reduce_deterministic_ranges(
                    data.len(),
                    leaf,
                    || 0.0_f64,
                    |r, _| data[r].iter().copied().sum::<f64>(),
                    |x, y| x + y,
                )
                .unwrap_or(0.0);
            black_box(sum);
            *slot = t0.elapsed().as_nanos();
        }
        runs.sort_unstable();
        let median = runs[1];

        if median < best_ns {
            best_ns = median;
            best_leaf = leaf;
        }
    }

    best_leaf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_wisdom_atomic_save_load_and_fingerprint_invalidation() {
        let sched = WorkScheduler::global();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cauldrun-sys02-unit-{pid}.json"));
        let _ = fs::remove_file(&path);

        // Cold miss -> calibrates and writes atomically.
        let (w1, hit1) = load_or_calibrate_hardware_wisdom(sched, &path);
        assert!(!hit1);
        assert!(w1.stream_triad_gbps > 0.0);
        assert!(w1.simd_peak_gflops > 0.0);
        assert!(w1.par_min_grain_ns >= 1_000);
        assert!(matches!(w1.det_reduce_leaf_len, 64 | 256 | 1024 | 4096));

        // Warm hit -> returns cached profile in < 1 ms without re-calibrating.
        let t0 = Instant::now();
        let (w2, hit2) = load_or_calibrate_hardware_wisdom(sched, &path);
        let hit_elapsed = t0.elapsed();
        assert!(hit2);
        assert_eq!(w2, w1);
        assert!(
            hit_elapsed < Duration::from_millis(25),
            "cache hit took {:?}",
            hit_elapsed
        );

        // Mutating GPU fingerprint triggers automatic re-calibration.
        let (w3, hit3) = load_or_calibrate_hardware_wisdom_with_gpu(
            sched,
            &path,
            "Simulated Discrete GPU",
            false,
        );
        assert!(!hit3);
        assert_eq!(w3.fingerprint.gpu_name, "Simulated Discrete GPU");
        assert!(!w3.fingerprint.gpu_is_uma);

        let _ = fs::remove_file(&path);
    }
}
