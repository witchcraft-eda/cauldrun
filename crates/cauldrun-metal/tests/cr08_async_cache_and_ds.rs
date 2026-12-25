//! Integration tests for CR08: asynchronous [`MetalFlight`] double-buffering, on-disk
//! `MTLBinaryArchive` caching, precompiled `.metallib` loading, hardware GPU timestamps,
//! intra-encoder memory barriers, [`SharedMetalArena`] LRU eviction, and live Metal accuracy
//! verification of `ds_sincos` and `ds_complex` (`dsc_*`).

use cauldrun_core::accelerator::{DeviceScheduler, JobPriority};
use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, METAL_PAGE_ALIGN, MetalBufferBinding, MetalBytesBinding, MetalContext,
    MetalDispatchSpec, MetalError, MtlSize, SharedMetalArena, ds_to_f64, f64_to_ds,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

fn unique_temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("cauldrun_cr08_{tag}_{}_{seq}", std::process::id()))
}

#[test]
fn metal_flight_async_double_buffering_and_drop_safety() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void scale_bias(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant float& bias [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        dst[gid] = metal::fma(src[gid], 1.75f, bias);
    }
}
"#;

    let pipe = ctx
        .get_or_compile_pipeline("cr08_async_scale_bias", msl, "scale_bias")
        .expect("compile scale_bias");

    let n = 4_096usize;
    let n_u32 = n as u32;
    let mut in_a = ctx.alloc_shared::<f32>(n).expect("alloc in_a");
    let mut out_a = ctx.alloc_shared::<f32>(n).expect("alloc out_a");
    let mut in_b = ctx.alloc_shared::<f32>(n).expect("alloc in_b");
    let out_b = ctx.alloc_shared::<f32>(n).expect("alloc out_b");

    // Double-buffer 6 batches so CPU prepares/verifies slot B while GPU executes slot A.
    for round in 0..3u32 {
        let bias_a = (round * 2 + 1) as f32;
        let bias_b = (round * 2 + 2) as f32;

        for (i, slot) in in_a.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 0.125 + bias_a;
        }

        // Launch batch A asynchronously.
        let flight_a = unsafe {
            ctx.dispatch_1d_async(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &in_a),
                    MetalBufferBinding::new(1, &out_a),
                ],
                &[
                    MetalBytesBinding::from_pod(2, &bias_a),
                    MetalBytesBinding::from_pod(3, &n_u32),
                ],
                n,
                0,
            )
        }
        .expect("dispatch batch A async");

        // Overlap CPU input preparation for batch B while batch A executes on the GPU.
        for (i, slot) in in_b.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 0.25 - bias_b;
        }

        // Launch batch B asynchronously while batch A may still be in flight.
        let flight_b = unsafe {
            ctx.dispatch_1d_async(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &in_b),
                    MetalBufferBinding::new(1, &out_b),
                ],
                &[
                    MetalBytesBinding::from_pod(2, &bias_b),
                    MetalBytesBinding::from_pod(3, &n_u32),
                ],
                n,
                0,
            )
        }
        .expect("dispatch batch B async");

        // Wait on A and verify CPU-side while B finishes.
        let receipt_a = flight_a.wait().expect("wait flight A");
        assert!(receipt_a.effective_elapsed_us() <= 5_000_000);

        let a_in = in_a.as_slice::<f32>(n);
        let a_out = out_a.as_slice::<f32>(n);
        for i in 0..n {
            let expected = a_in[i].mul_add(1.75, bias_a);
            assert!((a_out[i] - expected).abs() <= 1e-5 * expected.abs().max(1.0));
        }

        // Wait on B and verify.
        let receipt_b = flight_b.wait().expect("wait flight B");
        assert!(receipt_b.effective_elapsed_us() <= 5_000_000);

        let b_in = in_b.as_slice::<f32>(n);
        let b_out = out_b.as_slice::<f32>(n);
        for i in 0..n {
            let expected = b_in[i].mul_add(1.75, bias_b);
            assert!((b_out[i] - expected).abs() <= 1e-5 * expected.abs().max(1.0));
        }
    }

    // Verify drop-without-wait drains GPU execution before allowing CPU readback.
    out_a.as_mut_slice::<f32>(n).fill(-999.0);
    let drop_bias = 7.5f32;
    {
        let flight = unsafe {
            ctx.dispatch_1d_async(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &in_a),
                    MetalBufferBinding::new(1, &out_a),
                ],
                &[
                    MetalBytesBinding::from_pod(2, &drop_bias),
                    MetalBytesBinding::from_pod(3, &n_u32),
                ],
                n,
                0,
            )
        }
        .expect("dispatch drop-safety flight");

        let _ = flight.is_complete();
        drop(flight);
    }

    let a_in = in_a.as_slice::<f32>(n);
    let a_out = out_a.as_slice::<f32>(n);
    for i in 0..n {
        let expected = a_in[i].mul_add(1.75, drop_bias);
        assert!((a_out[i] - expected).abs() <= 1e-5 * expected.abs().max(1.0));
    }
}

#[test]
fn binary_archive_cold_miss_then_warm_disk_hit() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let cache_dir = unique_temp_dir("binarchive");
    let _ = std::fs::remove_dir_all(&cache_dir);

    let msl = r#"
#include <metal_stdlib>
kernel void cr08_cache_k1(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    x[gid] = x[gid] * 2.0f + 1.0f;
}

kernel void cr08_cache_k2(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    x[gid] = x[gid] - 3.0f;
}
"#;

    let misses_before = ctx.binary_archive_misses();
    let hits_before = ctx.binary_archive_hits();

    // 1. Cold compile writes the binary archive to `cache_dir`.
    let cold_pipes = ctx
        .compile_library_kernels_cached(
            &cache_dir,
            "cr08_binarchive_cold",
            msl,
            &["cr08_cache_k1", "cr08_cache_k2"],
            false,
        )
        .expect("cold cached compile");
    assert_eq!(cold_pipes.len(), 2);
    assert!(
        ctx.binary_archive_misses() > misses_before,
        "cold compile should record a binary archive miss"
    );

    let archive_files: Vec<_> = std::fs::read_dir(&cache_dir)
        .expect("read archive cache dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("archive"))
        .collect();
    assert_eq!(
        archive_files.len(),
        1,
        "expected exactly one serialized .metallib.archive file"
    );
    assert!(
        archive_files[0].metadata().expect("metadata").len() > 0,
        "serialized binary archive must be non-empty"
    );

    // 2. Reload with a different in-memory cache prefix so we bypass the HashMap and hit disk!
    let warm_pipes = ctx
        .compile_library_kernels_cached(
            &cache_dir,
            "cr08_binarchive_warm_reload",
            msl,
            &["cr08_cache_k1", "cr08_cache_k2"],
            false,
        )
        .expect("warm cached reload");
    assert_eq!(warm_pipes.len(), 2);
    assert!(
        ctx.binary_archive_hits() > hits_before,
        "second compile with fresh prefix must hit on-disk MTLBinaryArchive"
    );

    // Execute both reloaded pipelines to confirm the binary-archive PSOs work end-to-end.
    let n = 128usize;
    let mut buf = ctx.alloc_shared::<f32>(n).expect("alloc buf");
    for (i, slot) in buf.as_mut_slice::<f32>(n).iter_mut().enumerate() {
        *slot = i as f32;
    }

    let bindings = [MetalBufferBinding::new(0, &buf)];
    let passes = [
        MetalDispatchSpec {
            pipeline: &warm_pipes[0],
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &warm_pipes[1],
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: true,
        },
    ];

    // SAFETY: Valid single-buffer two-pass chain.
    unsafe { ctx.execute_batch(&passes) }.expect("execute warm binary archive pipelines");

    for (i, &got) in buf.as_slice::<f32>(n).iter().enumerate() {
        let expected = (i as f32) * 2.0 + 1.0 - 3.0;
        assert!((got - expected).abs() < 1e-6);
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn load_metallib_bytes_validation_and_live_execution() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    // Empty payload -> InvalidArgument.
    let empty_err = ctx
        .load_metallib_bytes("cr08_empty_metallib", &[], &["k"])
        .unwrap_err();
    assert!(matches!(empty_err, MetalError::InvalidArgument { .. }));

    // Corrupt payload -> CompileFailed.
    let bad_err = ctx
        .load_metallib_bytes("cr08_bad_metallib", b"not a valid metallib payload", &["k"])
        .unwrap_err();
    assert!(matches!(bad_err, MetalError::CompileFailed { .. }));

    // If Xcode Metal CLI toolchain (`xcrun -sdk macosx metal` + `metallib`) is available on this
    // host, build a real precompiled `.metallib` and verify `load_metallib_bytes` executes on GPU.
    let dir = unique_temp_dir("metallib_cli");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }

    let src_path = dir.join("add_one.metal");
    let air_path = dir.join("add_one.air");
    let lib_path = dir.join("add_one.metallib");

    let src = r#"
#include <metal_stdlib>
kernel void precompiled_add_seven(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    x[gid] += 7.0f;
}
"#;
    std::fs::write(&src_path, src).expect("write .metal source");

    let metal_ok = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-c"])
        .arg(&src_path)
        .arg("-o")
        .arg(&air_path)
        .output()
        .is_ok_and(|o| o.status.success());

    let metallib_ok = metal_ok
        && std::process::Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air_path)
            .arg("-o")
            .arg(&lib_path)
            .output()
            .is_ok_and(|o| o.status.success());

    if metallib_ok && let Ok(bytes) = std::fs::read(&lib_path) {
        let pipes = ctx
            .load_metallib_bytes("cr08_precompiled_test", &bytes, &["precompiled_add_seven"])
            .expect("load precompiled .metallib bytes");
        assert_eq!(pipes.len(), 1);

        let n = 64usize;
        let mut buf = ctx.alloc_shared::<f32>(n).expect("alloc buf");
        for (i, slot) in buf.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = i as f32;
        }

        // SAFETY: Valid single-buffer dispatch.
        unsafe { ctx.dispatch_1d(&pipes[0], &[MetalBufferBinding::new(0, &buf)], &[], n, 32) }
            .expect("dispatch precompiled metallib pipeline");

        for (i, &got) in buf.as_slice::<f32>(n).iter().enumerate() {
            assert!((got - (i as f32 + 7.0)).abs() < 1e-6);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hardware_gpu_timestamps_and_intra_encoder_memory_barrier() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void stage_init(
    device float* a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    a[gid] = float(gid) + 1.0f;
}

kernel void stage_reverse_read(
    device const float* a [[buffer(0)]],
    device float* b [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    // Read reversed index written by another threadgroup in `stage_init`.
    b[gid] = a[n - 1u - gid] * 3.0f;
}

kernel void stage_accum(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    a[gid] = a[gid] + b[gid];
}
"#;

    let pipes = ctx
        .compile_library_kernels(
            "cr08_barrier_stages",
            msl,
            &["stage_init", "stage_reverse_read", "stage_accum"],
        )
        .expect("compile barrier stage kernels");

    let n = 16_384usize;
    let n_u32 = n as u32;
    let a = ctx.alloc_shared::<f32>(n).expect("alloc a");
    let b = ctx.alloc_shared::<f32>(n).expect("alloc b");

    let bind_a = [MetalBufferBinding::new(0, &a)];
    let bind_ab = [
        MetalBufferBinding::new(0, &a),
        MetalBufferBinding::new(1, &b),
    ];
    let bytes_n = [MetalBytesBinding::from_pod(2, &n_u32)];

    let passes = [
        MetalDispatchSpec {
            pipeline: &pipes[0],
            buffers: &bind_a,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(256),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &pipes[1],
            buffers: &bind_ab,
            bytes: &bytes_n,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(256),
            memory_barrier: true,
        },
        MetalDispatchSpec {
            pipeline: &pipes[2],
            buffers: &bind_ab,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(256),
            memory_barrier: false,
        }
        .with_memory_barrier(),
    ];

    // SAFETY: Disjoint/ordered passes with exclusive GPU access until return.
    let receipt = unsafe { ctx.execute_batch_timed(&passes) }.expect("timed barrier batch");

    assert!(receipt.wall_elapsed_us <= 5_000_000);
    if receipt.gpu_start_s > 0.0 {
        assert!(receipt.gpu_end_s >= receipt.gpu_start_s);
        assert!(receipt.gpu_elapsed_s().is_some());
    }

    let got_a = a.as_slice::<f32>(n);
    for (i, &val) in got_a.iter().enumerate() {
        let a_init = (i as f32) + 1.0;
        let b_val = ((n - 1 - i) as f32 + 1.0) * 3.0;
        let expected = a_init + b_val;
        assert!(
            (val - expected).abs() < 1e-4,
            "barrier chain mismatch at {i}: got {val} expected {expected}"
        );
    }

    // Verify `execute_batch_with_arbiter_timed` forwards hardware slice durations to the arbiter.
    struct SliceRecordingArbiter {
        slices: AtomicU64,
        recorded_us: AtomicU64,
    }

    impl DeviceScheduler for SliceRecordingArbiter {
        fn slice_budget(&self, priority: JobPriority) -> Option<Duration> {
            matches!(priority, JobPriority::Batch).then_some(Duration::from_micros(250))
        }

        fn record_slice(&self, elapsed_us: u64) {
            self.slices.fetch_add(1, Ordering::Relaxed);
            self.recorded_us.fetch_add(elapsed_us, Ordering::Relaxed);
        }
    }

    let arbiter = SliceRecordingArbiter {
        slices: AtomicU64::new(0),
        recorded_us: AtomicU64::new(0),
    };

    // SAFETY: Same validated passes.
    let sliced_receipt =
        unsafe { ctx.execute_batch_with_arbiter_timed(&passes, JobPriority::Batch, &arbiter) }
            .expect("timed sliced arbiter batch");

    assert!(arbiter.slices.load(Ordering::Relaxed) >= 1);
    assert!(sliced_receipt.wall_elapsed_us <= 5_000_000);
}

#[test]
fn shared_arena_lru_working_set_eviction() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let budget = 2 * METAL_PAGE_ALIGN;
    let arena = SharedMetalArena::with_max_pooled_bytes(ctx, budget);
    assert_eq!(arena.max_pooled_bytes(), budget);

    // Lease three 1-page buffers simultaneously so all three allocate fresh MTLBuffers.
    let a = arena.lease_bytes(1024).expect("lease a");
    let b = arena.lease_bytes(1024).expect("lease b");
    let c = arena.lease_bytes(1024).expect("lease c");

    assert_eq!(arena.stats().total_allocations, 3);
    assert_eq!(arena.stats().pooled_buffers, 0);

    // Return a, then b -> fits exactly in the 2-page budget.
    drop(a);
    drop(b);
    let st_two = arena.stats();
    assert_eq!(st_two.pooled_buffers, 2);
    assert_eq!(st_two.pooled_bytes, budget);
    assert_eq!(st_two.evictions, 0);

    // Return c -> exceeds budget by 1 page, so oldest buffer (a) must be evicted.
    drop(c);
    let st_evict = arena.stats();
    assert_eq!(st_evict.pooled_buffers, 2);
    assert_eq!(st_evict.pooled_bytes, budget);
    assert_eq!(st_evict.evictions, 1);

    // Lease a buffer larger than the entire budget -> evicted immediately on return.
    let big = arena
        .lease_bytes(3 * METAL_PAGE_ALIGN)
        .expect("lease oversized buffer");
    drop(big);
    let st_big = arena.stats();
    assert_eq!(st_big.pooled_buffers, 2);
    assert_eq!(st_big.pooled_bytes, budget);
    assert_eq!(st_big.evictions, 2);

    // Shrinking the budget dynamically evicts immediately.
    arena.set_max_pooled_bytes(METAL_PAGE_ALIGN);
    let st_shrunk = arena.stats();
    assert_eq!(st_shrunk.pooled_buffers, 1);
    assert_eq!(st_shrunk.pooled_bytes, METAL_PAGE_ALIGN);
    assert_eq!(st_shrunk.evictions, 3);

    // Next 1-page lease still reuses the surviving pooled buffer with 0 extra allocations.
    let reused = arena.lease_bytes(512).expect("reuse surviving buffer");
    drop(reused);
    let st_final = arena.stats();
    assert_eq!(st_final.total_allocations, 4);
    assert_eq!(st_final.total_reuses, 1);
    assert!(st_final.pooled_bytes <= METAL_PAGE_ALIGN);
}

#[test]
fn ds_sincos_and_real_helpers_achieve_48bit_accuracy_on_gpu() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let mut msl = String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + 1024);
    msl.push_str("#include <metal_stdlib>\n");
    msl.push_str(DS_FLOAT2_MSL_HEADER);
    msl.push_str(
        r#"
kernel void test_ds_real(
    device const float2* x [[buffer(0)]],
    device const float2* y [[buffer(1)]],
    device const float2* z [[buffer(2)]],
    device float2* out_sin [[buffer(3)]],
    device float2* out_cos [[buffer(4)]],
    device float2* out_fma [[buffer(5)]],
    device float2* out_abs [[buffer(6)]],
    device float2* out_neg [[buffer(7)]],
    constant uint& n [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        ds_sincos_t sc = ds_sincos(x[gid]);
        out_sin[gid] = sc.s;
        out_cos[gid] = sc.c;
        out_fma[gid] = ds_fma(x[gid], y[gid], z[gid]);
        out_abs[gid] = ds_abs(x[gid]);
        out_neg[gid] = ds_neg(x[gid]);
    }
}
"#,
    );

    let pipe = ctx
        .compile_library_kernels_with_options("cr08_ds_real", &msl, &["test_ds_real"], false)
        .expect("compile test_ds_real")
        .pop()
        .expect("pipeline");

    let mut xs: Vec<f64> = vec![
        0.0,
        -0.0,
        1e-7,
        -1e-7,
        0.123_456_789_012_345,
        -std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_6,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        -std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
        -std::f64::consts::PI,
        3.0 * std::f64::consts::FRAC_PI_2,
        2.0 * std::f64::consts::PI,
        10.5,
        -37.123456789,
        1_000.25,
        -10_000.75,
        100_000.125,
        -100_000.375,
    ];

    // Sweep densely across [-8*pi, +8*pi] and FFT twiddle angles 2*pi*k/1024.
    for k in 0..512 {
        xs.push(-8.0 * std::f64::consts::PI + (k as f64) * (16.0 * std::f64::consts::PI / 511.0));
        xs.push(2.0 * std::f64::consts::PI * (k as f64) / 512.0);
    }

    let n = xs.len();
    let n_u32 = n as u32;

    let mut bx = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc bx");
    let mut by = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc by");
    let mut bz = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc bz");
    let out_sin = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc out_sin");
    let out_cos = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc out_cos");
    let out_fma = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc out_fma");
    let out_abs = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc out_abs");
    let out_neg = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc out_neg");

    for (i, &xv) in xs.iter().enumerate() {
        let yv = 1.375 - (i as f64) * 1e-3;
        let zv = -0.625 + (i as f64) * 5e-4;
        bx.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(xv);
        by.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(yv);
        bz.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(zv);
    }

    // SAFETY: Disjoint n-element float2 buffers with exclusive GPU access until return.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &bx),
                MetalBufferBinding::new(1, &by),
                MetalBufferBinding::new(2, &bz),
                MetalBufferBinding::new(3, &out_sin),
                MetalBufferBinding::new(4, &out_cos),
                MetalBufferBinding::new(5, &out_fma),
                MetalBufferBinding::new(6, &out_abs),
                MetalBufferBinding::new(7, &out_neg),
            ],
            &[MetalBytesBinding::from_pod(8, &n_u32)],
            n,
            0,
        )
    }
    .expect("dispatch test_ds_real");

    let sx = bx.as_slice::<[f32; 2]>(n);
    let sy = by.as_slice::<[f32; 2]>(n);
    let sz = bz.as_slice::<[f32; 2]>(n);
    let g_sin = out_sin.as_slice::<[f32; 2]>(n);
    let g_cos = out_cos.as_slice::<[f32; 2]>(n);
    let g_fma = out_fma.as_slice::<[f32; 2]>(n);
    let g_abs = out_abs.as_slice::<[f32; 2]>(n);
    let g_neg = out_neg.as_slice::<[f32; 2]>(n);

    let mut max_trig_err = 0.0_f64;
    let mut max_fma_rel = 0.0_f64;

    for i in 0..n {
        let x = ds_to_f64(sx[i]);
        let y = ds_to_f64(sy[i]);
        let z = ds_to_f64(sz[i]);

        let (want_s, want_c) = x.sin_cos();
        let got_s = ds_to_f64(g_sin[i]);
        let got_c = ds_to_f64(g_cos[i]);

        let err_s = (got_s - want_s).abs();
        let err_c = (got_c - want_c).abs();
        max_trig_err = max_trig_err.max(err_s).max(err_c);
        assert!(
            err_s < 1e-13 && err_c < 1e-13,
            "ds_sincos mismatch at i={i} (x={x}): sin err={err_s:.3e}, cos err={err_c:.3e}"
        );

        let unit = got_s * got_s + got_c * got_c;
        assert!(
            (unit - 1.0).abs() < 1e-13,
            "sin^2 + cos^2 != 1 at i={i} (x={x}): got {unit}"
        );

        let want_fma = x.mul_add(y, z);
        let got_fma = ds_to_f64(g_fma[i]);
        let scale = (x.abs() * y.abs() + z.abs()).max(1.0);
        let fma_rel = (got_fma - want_fma).abs() / scale;
        max_fma_rel = max_fma_rel.max(fma_rel);
        assert!(
            fma_rel < 1e-13,
            "ds_fma mismatch at i={i}: rel={fma_rel:.3e}"
        );

        assert_eq!(ds_to_f64(g_abs[i]), x.abs());
        assert_eq!(ds_to_f64(g_neg[i]), -x);
    }

    assert!(max_trig_err < 1e-13);
    assert!(max_fma_rel < 1e-13);
}

#[test]
fn ds_complex_ops_achieve_48bit_accuracy_on_gpu() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let mut msl = String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + 1400);
    msl.push_str("#include <metal_stdlib>\n");
    msl.push_str(DS_FLOAT2_MSL_HEADER);
    msl.push_str(
        r#"
kernel void test_ds_complex(
    device const ds_complex* a [[buffer(0)]],
    device const ds_complex* b [[buffer(1)]],
    device const ds_complex* c [[buffer(2)]],
    device const float2* theta [[buffer(3)]],
    device ds_complex* out_add [[buffer(4)]],
    device ds_complex* out_sub [[buffer(5)]],
    device ds_complex* out_mul [[buffer(6)]],
    device ds_complex* out_div [[buffer(7)]],
    device ds_complex* out_conj [[buffer(8)]],
    device float2* out_abs [[buffer(9)]],
    device ds_complex* out_fma [[buffer(10)]],
    device ds_complex* out_expi [[buffer(11)]],
    constant uint& n [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        ds_complex za = dsc_make(a[gid].re, a[gid].im);
        ds_complex zb = b[gid];
        ds_complex zc = c[gid];
        out_add[gid] = dsc_add(za, zb);
        out_sub[gid] = dsc_sub(za, zb);
        out_mul[gid] = dsc_mul(za, zb);
        out_div[gid] = dsc_div(za, zb);
        out_conj[gid] = dsc_conj(za);
        out_abs[gid] = dsc_abs(za);
        out_fma[gid] = dsc_fma(za, zb, zc);
        out_expi[gid] = dsc_exp_i(theta[gid]);
    }
}
"#,
    );

    let pipe = ctx
        .compile_library_kernels_with_options("cr08_ds_complex", &msl, &["test_ds_complex"], false)
        .expect("compile test_ds_complex")
        .pop()
        .expect("pipeline");

    type ComplexCase = ((f64, f64), (f64, f64), (f64, f64), f64);

    // Host complex test cases (re, im), including normal, near-zero, and extreme 1e±30 scaling!
    let cases: Vec<ComplexCase> = vec![
        ((1.25, -2.5), (0.75, 1.125), (-0.5, 0.25), 0.0),
        (
            (std::f64::consts::PI, -std::f64::consts::E),
            (-std::f64::consts::SQRT_2, 1.732_050_807_568_877),
            (0.577_123_456_789_012, -0.301_987_654_321_098),
            std::f64::consts::FRAC_PI_3,
        ),
        // Extreme large scale (`1e30`): tests `dsc_div` & `dsc_abs` exponent scaling without overflow.
        (
            (3.0e30, -4.0e30),
            (1.5e30, 2.0e30),
            (0.0, 0.0),
            2.0 * std::f64::consts::PI / 7.0,
        ),
        // Extreme small scale (`1e-30`): tests `dsc_div` & `dsc_abs` without underflow.
        ((3.0e-30, 4.0e-30), (-2.0e-30, 1.5e-30), (0.0, 0.0), -13.75),
        // Pure imaginary / pure real cases.
        ((0.0, 5.5), (0.0, -2.25), (1.0, -1.0), std::f64::consts::PI),
        (
            (7.25, 0.0),
            (-3.5, 0.0),
            (0.25, 0.5),
            -std::f64::consts::FRAC_PI_2,
        ),
    ];

    let n = cases.len();
    let n_u32 = n as u32;

    // Each `ds_complex` is two `float2`s = `[f32; 4]` (16-byte aligned).
    let mut ba = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc a");
    let mut bb = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc b");
    let mut bc = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc c");
    let mut bt = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc theta");

    let out_add = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_add");
    let out_sub = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_sub");
    let out_mul = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_mul");
    let out_div = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_div");
    let out_conj = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_conj");
    let out_abs = ctx.alloc_shared::<[f32; 2]>(n).expect("alloc out_abs");
    let out_fma = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_fma");
    let out_expi = ctx.alloc_shared::<[f32; 4]>(n).expect("alloc out_expi");

    let pack_c = |(re, im): (f64, f64)| -> [f32; 4] {
        let r = f64_to_ds(re);
        let i = f64_to_ds(im);
        [r[0], r[1], i[0], i[1]]
    };
    let unpack_c =
        |v: [f32; 4]| -> (f64, f64) { (ds_to_f64([v[0], v[1]]), ds_to_f64([v[2], v[3]])) };

    for (i, &(a, b, c, th)) in cases.iter().enumerate() {
        ba.as_mut_slice::<[f32; 4]>(n)[i] = pack_c(a);
        bb.as_mut_slice::<[f32; 4]>(n)[i] = pack_c(b);
        bc.as_mut_slice::<[f32; 4]>(n)[i] = pack_c(c);
        bt.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(th);
    }

    // SAFETY: Disjoint n-element buffers with exclusive GPU access until return.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &ba),
                MetalBufferBinding::new(1, &bb),
                MetalBufferBinding::new(2, &bc),
                MetalBufferBinding::new(3, &bt),
                MetalBufferBinding::new(4, &out_add),
                MetalBufferBinding::new(5, &out_sub),
                MetalBufferBinding::new(6, &out_mul),
                MetalBufferBinding::new(7, &out_div),
                MetalBufferBinding::new(8, &out_conj),
                MetalBufferBinding::new(9, &out_abs),
                MetalBufferBinding::new(10, &out_fma),
                MetalBufferBinding::new(11, &out_expi),
            ],
            &[MetalBytesBinding::from_pod(12, &n_u32)],
            n,
            0,
        )
    }
    .expect("dispatch test_ds_complex");

    let assert_complex_close = |label: &str, idx: usize, got: (f64, f64), want: (f64, f64)| {
        let mag = want.0.hypot(want.1).max(1e-30);
        let err = (got.0 - want.0).hypot(got.1 - want.1) / mag;
        assert!(
            err < 1e-13,
            "{label} mismatch at case {idx}: got={got:?}, want={want:?}, rel_err={err:.3e}"
        );
    };

    for i in 0..n {
        let a = unpack_c(ba.as_slice::<[f32; 4]>(n)[i]);
        let b = unpack_c(bb.as_slice::<[f32; 4]>(n)[i]);
        let c = unpack_c(bc.as_slice::<[f32; 4]>(n)[i]);
        let th = ds_to_f64(bt.as_slice::<[f32; 2]>(n)[i]);

        // Skip checking overflowed `dsc_mul`/`dsc_fma` on the 1e30/1e-30 extreme division cases
        // (1e30 * 1e30 = 1e60 exceeds FP32 exponent range `3.4e38`).
        let in_mul_range =
            a.0.hypot(a.1) * b.0.hypot(b.1) < 1e35 && a.0.hypot(a.1) * b.0.hypot(b.1) > 1e-35;

        assert_complex_close(
            "dsc_add",
            i,
            unpack_c(out_add.as_slice::<[f32; 4]>(n)[i]),
            (a.0 + b.0, a.1 + b.1),
        );
        assert_complex_close(
            "dsc_sub",
            i,
            unpack_c(out_sub.as_slice::<[f32; 4]>(n)[i]),
            (a.0 - b.0, a.1 - b.1),
        );
        assert_complex_close(
            "dsc_conj",
            i,
            unpack_c(out_conj.as_slice::<[f32; 4]>(n)[i]),
            (a.0, -a.1),
        );

        let want_abs = a.0.hypot(a.1);
        let got_abs = ds_to_f64(out_abs.as_slice::<[f32; 2]>(n)[i]);
        let abs_rel = (got_abs - want_abs).abs() / want_abs.max(1e-30);
        assert!(
            abs_rel < 1e-13,
            "dsc_abs mismatch at case {i}: got={got_abs} want={want_abs} rel={abs_rel:.3e}"
        );

        // Compute `a / b` in f64 cleanly using exponent scaling too.
        let denom = b.0 * b.0 + b.1 * b.1;
        let want_div = (
            (a.0 * b.0 + a.1 * b.1) / denom,
            (a.1 * b.0 - a.0 * b.1) / denom,
        );
        assert_complex_close(
            "dsc_div",
            i,
            unpack_c(out_div.as_slice::<[f32; 4]>(n)[i]),
            want_div,
        );

        if in_mul_range {
            let mul = (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
            assert_complex_close(
                "dsc_mul",
                i,
                unpack_c(out_mul.as_slice::<[f32; 4]>(n)[i]),
                mul,
            );
            assert_complex_close(
                "dsc_fma",
                i,
                unpack_c(out_fma.as_slice::<[f32; 4]>(n)[i]),
                (mul.0 + c.0, mul.1 + c.1),
            );
        }

        let (s, cs) = th.sin_cos();
        assert_complex_close(
            "dsc_exp_i",
            i,
            unpack_c(out_expi.as_slice::<[f32; 4]>(n)[i]),
            (cs, s),
        );
    }
}
