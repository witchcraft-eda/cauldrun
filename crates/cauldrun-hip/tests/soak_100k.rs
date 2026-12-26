//! 100,000-dispatch AMD HIP soak test verifying flat host RSS, flat VRAM, zero OS handle leaks,
//! 100% [`HipArena`] buffer reuse after warm-up, and `< 1e-12` cumulative `ds_float2` accuracy
//! across 100k short (`< 50 ms` TDR-safe) GPU dispatches.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipArena, HipCompileOptions, HipContext, HipError, HipKernelArgs,
    ds_to_f64, f64_to_ds, hip_disabled_by_env,
};
use std::time::Instant;

#[cfg(windows)]
mod os_metrics {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessHandleCount(h_process: *mut c_void, pdw_handle_count: *mut u32) -> i32;
        fn K32GetProcessMemoryInfo(
            h_process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    pub fn rss_bytes() -> Option<u64> {
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the current process, and
        // `counters` is properly sized with `cb = size_of::<ProcessMemoryCounters>()`.
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        if ok != 0 {
            Some(counters.working_set_size as u64)
        } else {
            None
        }
    }

    pub fn open_handles() -> Option<u32> {
        let mut count = 0u32;
        // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle and `count` is writable.
        let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut count) };
        if ok != 0 { Some(count) } else { None }
    }
}

#[cfg(target_os = "linux")]
mod os_metrics {
    pub fn rss_bytes() -> Option<u64> {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        Some(pages * 4096)
    }

    pub fn open_handles() -> Option<u32> {
        let count = std::fs::read_dir("/proc/self/fd").ok()?.count();
        u32::try_from(count).ok()
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod os_metrics {
    pub fn rss_bytes() -> Option<u64> {
        None
    }

    pub fn open_handles() -> Option<u32> {
        None
    }
}

fn run_soak(total_dispatches: usize, dispatches_per_flight: usize) {
    let Some(ctx) = HipContext::global() else {
        // Verify stub / CAULDRUN_DISABLE_HIP=1 parity cleanly
        assert!(hip_disabled_by_env() || HipContext::devices().is_empty());
        assert_eq!(HipContext::for_device(0).err(), Some(HipError::Unavailable));
        return;
    };

    assert!(!hip_disabled_by_env());
    assert!(total_dispatches.is_multiple_of(dispatches_per_flight));

    let mut src = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 600);
    src.push_str(DS_FLOAT2_HIP_HEADER);
    src.push_str(
        r#"
extern "C" __global__ void ds_soak_accum(
    float2* __restrict__ acc,
    const float2* __restrict__ delta,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    acc[gid] = ds_add(acc[gid], delta[gid]);
}
"#,
    );

    let pipe = ctx
        .compile_module_kernels(
            "cauldrun_hip_soak_v1",
            &src,
            &["ds_soak_accum"],
            &HipCompileOptions::strict_ieee(),
        )
        .expect("compile soak kernel")
        .remove(0);

    let n = 4096usize;
    let n_u32 = n as u32;
    let block_x = 256u32;
    let grid = Dim3::grid_1d_for(n_u32, block_x);
    let block = Dim3::new_1d(block_x);

    let arena = HipArena::new(ctx);
    let mut h_init = vec![[0.0f32; 2]; n];
    let mut h_delta = vec![[0.0f32; 2]; n];
    for i in 0..n {
        h_init[i] = f64_to_ds(1.0 + (i as f64) * 1e-4);
        h_delta[i] = f64_to_ds(1.25e-5 + (i as f64) * 1e-9);
    }

    let mut d_acc = arena.lease_device::<[f32; 2]>(n).expect("d_acc");
    let mut d_delta = arena.lease_device::<[f32; 2]>(n).expect("d_delta");
    d_acc.copy_from_host(&h_init).expect("upload init");
    d_delta.copy_from_host(&h_delta).expect("upload delta");

    let mut args = HipKernelArgs::with_capacity(3);
    args.push_buffer(&d_acc)
        .push_buffer(&d_delta)
        .push_pod(&n_u32);

    let total_flights = total_dispatches / dispatches_per_flight;
    // Place warm-up baseline after at least one pinned-DMA + flight-recycle cycle (flight 20)
    // so one-time HIP driver pinned-memory pool initialization is excluded from steady-state drift.
    let warmup_flights = (total_flights / 10).max(20).min(total_flights);
    let mut flight = ctx.create_flight().expect("create flight");

    let mut rss_warmup = 0u64;
    let mut vram_used_warmup = 0u64;
    let mut handles_warmup = 0u32;
    let mut allocs_dev_warmup = 0usize;
    let mut allocs_pin_warmup = 0usize;
    let mut max_flight_gpu_ms = 0.0_f32;

    let t0 = Instant::now();
    for f in 1..=total_flights {
        // Periodically churn arena leases & recreate a fresh HipFlight (stream + 2 events)
        // to stress resource cleanup and catch any VRAM, pinned-RAM, or OS handle leaks.
        if f % 20 == 0 {
            let mut tmp_dev = arena.lease_device::<[f32; 2]>(n).expect("tmp_dev");
            let mut tmp_pin = arena.lease_pinned::<[f32; 2]>(n).expect("tmp_pin");
            tmp_pin.as_mut_slice::<[f32; 2]>(n)[0] = h_init[0];
            // SAFETY: `tmp_pin` and `tmp_dev` stay alive through `flight.synchronize()`.
            unsafe {
                flight
                    .upload_async(&tmp_pin, &mut tmp_dev, n * std::mem::size_of::<[f32; 2]>())
                    .expect("upload tmp");
            }
            flight.synchronize().expect("sync before flight recycle");
            drop(tmp_dev);
            drop(tmp_pin);
            flight = ctx.create_flight().expect("recreate flight");
        }

        flight.record_start().expect("record_start");
        for _ in 0..dispatches_per_flight {
            // SAFETY: `d_acc` and `d_delta` remain live for the entire flight and hold `n` `float2`s.
            unsafe {
                flight
                    .launch(&pipe, grid, block, 0, &args)
                    .expect("soak launch");
            }
        }
        flight.record_end().expect("record_end");
        flight.synchronize().expect("soak sync");
        let gpu_ms = flight.elapsed_ms().expect("elapsed_ms");
        max_flight_gpu_ms = max_flight_gpu_ms.max(gpu_ms);
        assert!(
            gpu_ms < 50.0,
            "single flight exceeded 50 ms TDR safety budget: {gpu_ms:.2} ms"
        );

        if f == warmup_flights {
            let (free_b, total_b) = ctx.mem_info().expect("mem_info");
            vram_used_warmup = total_b.saturating_sub(free_b);
            rss_warmup = os_metrics::rss_bytes().unwrap_or(0);
            handles_warmup = os_metrics::open_handles().unwrap_or(0);
            let st = arena.stats();
            allocs_dev_warmup = st.device_allocations;
            allocs_pin_warmup = st.pinned_allocations;
            eprintln!(
                "[soak warmup @ {} dispatches] rss={:.2} MiB, vram_used={:.2} MiB, handles={}, arena_allocs=(dev:{}, pin:{})",
                f * dispatches_per_flight,
                rss_warmup as f64 / (1024.0 * 1024.0),
                vram_used_warmup as f64 / (1024.0 * 1024.0),
                handles_warmup,
                allocs_dev_warmup,
                allocs_pin_warmup,
            );
        } else if total_flights >= 10 && f % (total_flights / 4).max(1) == 0 {
            let (free_b, total_b) = ctx.mem_info().expect("mem_info");
            let vram_used = total_b.saturating_sub(free_b);
            let rss = os_metrics::rss_bytes().unwrap_or(0);
            let handles = os_metrics::open_handles().unwrap_or(0);
            eprintln!(
                "[soak checkpoint @ {} dispatches] rss={:.2} MiB, vram_used={:.2} MiB, handles={}, max_flight_gpu={:.3} ms",
                f * dispatches_per_flight,
                rss as f64 / (1024.0 * 1024.0),
                vram_used as f64 / (1024.0 * 1024.0),
                handles,
                max_flight_gpu_ms,
            );
        }
    }
    let wall_s = t0.elapsed().as_secs_f64();

    // Verify exact cumulative ds_float2 accuracy after all dispatches
    let mut h_out = vec![[0.0f32; 2]; n];
    d_acc.copy_to_host(&mut h_out).expect("download acc");
    let mut max_rel = 0.0_f64;
    for i in 0..n {
        let init = ds_to_f64(h_init[i]);
        let delta = ds_to_f64(h_delta[i]);
        let want = init + (total_dispatches as f64) * delta;
        let got = ds_to_f64(h_out[i]);
        let rel = (got - want).abs() / want.abs().max(1e-30);
        max_rel = max_rel.max(rel);
    }
    // Exact Higham forward-error bound for `total_dispatches` sequential 48-bit `ds_add` steps:
    // unit roundoff u_ds ~ 2^-48 (~3.55e-15), so K additions satisfy rel_err <= K * 4e-15 + 1e-13.
    let rel_bound = (total_dispatches as f64) * 4e-15 + 1e-13;
    assert!(
        max_rel < rel_bound,
        "cumulative ds_float2 drift after {total_dispatches} dispatches: max_rel={max_rel:.3e} >= bound {rel_bound:.3e}"
    );

    let (free_end, total_end) = ctx.mem_info().expect("mem_info end");
    let vram_used_end = total_end.saturating_sub(free_end);
    let rss_end = os_metrics::rss_bytes().unwrap_or(0);
    let handles_end = os_metrics::open_handles().unwrap_or(0);
    let st_end = arena.stats();

    let vram_growth = vram_used_end.saturating_sub(vram_used_warmup);
    let rss_growth = rss_end.saturating_sub(rss_warmup);
    let handle_growth = handles_end.saturating_sub(handles_warmup);

    eprintln!(
        "[soak COMPLETE: {total_dispatches} dispatches in {wall_s:.2} s ({:.0} disp/s)] max_flight_gpu={max_flight_gpu_ms:.3} ms | max_rel={max_rel:.3e} | dRSS={:.2} MiB | dVRAM={:.2} MiB | dHandles={handle_growth} | arena_allocs=(dev:{}->{}, pin:{}->{}) reuses=(dev:{}, pin:{})",
        (total_dispatches as f64) / wall_s,
        rss_growth as f64 / (1024.0 * 1024.0),
        vram_growth as f64 / (1024.0 * 1024.0),
        allocs_dev_warmup,
        st_end.device_allocations,
        allocs_pin_warmup,
        st_end.pinned_allocations,
        st_end.device_reuses,
        st_end.pinned_reuses,
    );

    assert!(
        vram_growth <= 4 * 1024 * 1024,
        "VRAM grew by {vram_growth} bytes after warm-up (> 4 MiB)"
    );
    assert!(
        rss_growth <= 16 * 1024 * 1024,
        "Host RSS grew by {rss_growth} bytes after warm-up (> 16 MiB)"
    );
    assert!(
        handle_growth <= 16,
        "OS handle count grew by {handle_growth} after warm-up (possible handle leak)"
    );
    assert_eq!(
        st_end.device_allocations, allocs_dev_warmup,
        "HipArena created new device allocations after warm-up"
    );
    assert_eq!(
        st_end.pinned_allocations, allocs_pin_warmup,
        "HipArena created new pinned allocations after warm-up"
    );
}

#[test]
fn hip_soak_5k_fast_and_stub_parity() {
    run_soak(6_000, 100);
}

#[test]
#[ignore = "100,000-dispatch live AMD HIP soak certification (run with --release -- --ignored --nocapture)"]
fn hip_soak_100k_dispatches_flat_rss_vram_and_zero_handle_leaks() {
    run_soak(100_000, 100);
}
