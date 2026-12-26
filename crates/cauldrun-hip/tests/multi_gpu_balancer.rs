//! Live AMD HIP (`gfx1201`) and stub integration tests for [`HipContext::all_devices`],
//! `hipMemGetInfo`, `hipDeviceCanAccessPeer`, and [`HipMultiGpuBalancer`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_core::compute::{ComputeBackendKind, GpuDispatchRequest};
use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, Dim3, HipCompileOptions, HipContext, HipKernelArgs, HipMultiGpuBalancer,
    ds_to_f64, f64_to_ds, hip_disabled_by_env,
};

#[test]
fn multi_gpu_balancer_binds_live_hip_devices_vram_peer_access_and_dispatches() {
    if hip_disabled_by_env() {
        assert!(HipContext::all_devices().is_empty());
        let bal = HipMultiGpuBalancer::discover();
        assert!(bal.is_empty());
        assert_eq!(bal.len(), 0);
        assert!(bal.peer_links().is_empty());
        assert_eq!(bal.select_best_device(&GpuDispatchRequest::default()), None);
        return;
    }

    let mut multi = HipMultiGpuBalancer::discover();
    let infos = HipContext::devices();
    if infos.is_empty() {
        assert!(multi.is_empty());
        return;
    }

    assert_eq!(multi.len(), infos.len());
    assert!(!multi.is_empty());

    // Every discovered GPU slot must have positive throughput weight and live `hipMemGetInfo`
    // free VRAM within reported capacity.
    for slot in multi.balancer().devices() {
        assert_eq!(slot.info.backend, ComputeBackendKind::Hip);
        assert!(slot.healthy);
        assert!(slot.throughput_weight >= 0.01);
        assert!(slot.info.vram_bytes > 0);
        assert!(
            slot.free_vram_bytes <= slot.info.vram_bytes,
            "free_vram_bytes ({}) exceeded total vram_bytes ({})",
            slot.free_vram_bytes,
            slot.info.vram_bytes
        );

        let ctx = multi
            .context_for(slot.device_id)
            .expect("context_for must resolve every slot");
        assert_eq!(ctx.device_id() as usize, slot.device_id);
        // Self-peer query must return Ok(false).
        assert!(
            !ctx.can_access_peer(ctx.device_id())
                .expect("self can_access_peer")
        );
        assert!(!multi.can_access_peer(slot.device_id, slot.device_id));
    }

    // Verify pairwise `hipDeviceCanAccessPeer` link table size == N * (N - 1).
    let n_devs = multi.len();
    assert_eq!(multi.peer_links().len(), n_devs * n_devs.saturating_sub(1));
    for link in multi.peer_links() {
        assert_ne!(link.src_device_id, link.dst_device_id);
        assert_eq!(
            multi.can_access_peer(link.src_device_id as usize, link.dst_device_id as usize),
            link.can_access_peer
        );
    }

    // Select the highest-scoring HIP GPU (must pick the discrete RX 9070 XT over any iGPU!).
    let req = GpuDispatchRequest {
        min_vram_bytes: 16 * 1024 * 1024,
        require_native_fp64: false,
        prefer_unified_memory: false,
        required_backend: Some(ComputeBackendKind::Hip),
    };
    let chosen_id = multi
        .acquire_device(&req, 32 * 1024 * 1024)
        .expect("should select best HIP GPU");
    let chosen_ctx = multi.context_for(chosen_id).expect("chosen context exists");
    if let Some(global_ctx) = HipContext::global()
        && !global_ctx.info().integrated
    {
        assert_eq!(
            chosen_ctx.device_id(),
            global_ctx.device_id(),
            "MultiGpuBalancer should pick the highest-throughput discrete HIP GPU"
        );
    }

    // Verify work-unit partitioning sums strictly to total_units across all eligible HIP GPUs.
    let partition = multi.partition_work_units(1000, &GpuDispatchRequest::default());
    let total_assigned: usize = partition.iter().map(|&(_, units)| units).sum();
    assert_eq!(total_assigned, 1000);

    // Execute a fast (< 1 ms) live `ds_float2` kernel on the selected `HipContext`, and verify
    // `refresh_vram()` refreshes live `hipMemGetInfo` cleanly while holding a 32 MiB buffer.
    let mut src = String::with_capacity(DS_FLOAT2_HIP_HEADER.len() + 400);
    src.push_str(DS_FLOAT2_HIP_HEADER);
    src.push_str(
        r#"
extern "C" __global__ void multigpu_ds_scale(
    const float2* __restrict__ inp,
    float2* __restrict__ out,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = ds_add(inp[gid], inp[gid]);
    }
}
"#,
    );
    let pipe = chosen_ctx
        .compile_module_kernels(
            "cauldrun_multigpu_ds_scale",
            &src,
            &["multigpu_ds_scale"],
            &HipCompileOptions::strict_ieee(),
        )
        .expect("compile multigpu_ds_scale")
        .remove(0);

    let n = 2048usize;
    let h_in: Vec<[f32; 2]> = (0..n)
        .map(|i| f64_to_ds(1.25 + (i as f64) * 1e-3))
        .collect();
    let d_in = chosen_ctx.upload_device(&h_in).expect("upload d_in");
    let d_out = chosen_ctx.alloc_device::<[f32; 2]>(n).expect("alloc d_out");
    let _vram_probe = chosen_ctx
        .alloc_device_bytes(32 * 1024 * 1024)
        .expect("alloc 32 MiB VRAM probe");

    let n_u32 = n as u32;
    let mut args = HipKernelArgs::with_capacity(3);
    args.push_buffer(&d_in).push_buffer(&d_out).push_pod(&n_u32);
    // SAFETY: Buffers remain alive through `launch_sync`.
    unsafe {
        chosen_ctx
            .launch_sync(
                &pipe,
                Dim3::grid_1d_for(n_u32, 256),
                Dim3::new_1d(256),
                0,
                &args,
            )
            .expect("launch multigpu_ds_scale");
    }

    let mut h_out = vec![[0.0f32; 2]; n];
    d_out.copy_to_host(&mut h_out).expect("download d_out");
    for i in [0, 17, n / 2, n - 1] {
        let want = 2.0 * ds_to_f64(h_in[i]);
        let got = ds_to_f64(h_out[i]);
        let rel = (got - want).abs() / want.abs().max(1e-30);
        assert!(rel < 1e-13, "multigpu ds mismatch at {i}: rel={rel:.3e}");
    }

    #[allow(clippy::drop_non_drop)] // HipBuffer is a zero-sized stub on macOS / non-HIP hosts.
    drop(_vram_probe);
    multi.release_device(chosen_id, 32 * 1024 * 1024);
    multi.refresh_vram();
    let refreshed_slot = multi
        .balancer()
        .devices()
        .iter()
        .find(|d| d.device_id == chosen_id)
        .expect("refreshed slot");
    assert!(refreshed_slot.healthy);
    assert_eq!(refreshed_slot.in_flight_jobs, 0);
    assert!(refreshed_slot.free_vram_bytes > 0);
}

#[test]
fn multi_gpu_balancer_respects_cauldrun_disable_hip_subprocess() {
    if hip_disabled_by_env() {
        assert!(HipContext::all_devices().is_empty());
        assert!(HipMultiGpuBalancer::discover().is_empty());
        return;
    }

    let exe = std::env::current_exe().expect("current test binary");
    let status = std::process::Command::new(&exe)
        .env("CAULDRUN_DISABLE_HIP", "1")
        .args([
            "--exact",
            "multi_gpu_balancer_binds_live_hip_devices_vram_peer_access_and_dispatches",
        ])
        .status()
        .expect("spawn CAULDRUN_DISABLE_HIP=1 child");
    assert!(
        status.success(),
        "CAULDRUN_DISABLE_HIP=1 multi-GPU stub check failed"
    );
}
