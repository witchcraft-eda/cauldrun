//! Integration tests for CR30 Metal runtime upgrades:
//! - $O(1)$ power-of-two size-classed `SharedMetalArena` with `MTLPurgeableStateVolatile`,
//!   drop-outside-mutex eviction, and `MemoryBudget` reservation coordination.
//! - `StorageModePrivate` + `MTLBlitCommandEncoder` (`blit_copy`) and `HazardTrackingModeUntracked`.
//! - `MTLDispatchTypeConcurrent` concurrent compute encoders with explicit `memory_barrier`.
//! - `MTLEvent` cross-command-buffer GPU synchronization without CPU waits between flights.
//! - `bf16_wmma` (`MTLGPUFamilyApple9`) hardware capability detection.

use cauldrun_core::MemoryBudget;
use cauldrun_core::compute::{ComputeBuffer, ComputeDevice};
use cauldrun_metal::{
    METAL_PAGE_ALIGN, MetalBufferBinding, MetalBufferOptions, MetalContext, MetalDispatchSpec,
    MetalDispatchType, MetalError, MetalHazardTrackingMode, MetalPurgeableState, MetalStorageMode,
    MtlSize, SharedMetalArena,
};
use std::sync::Arc;

#[test]
fn shared_metal_arena_size_classes_purgeable_state_and_memory_budget() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    // 1. Multi-class O(1) pooling across 16 KiB .. 1 MiB with zero extra allocations on churn.
    let arena = SharedMetalArena::new(ctx);
    let sizes = [
        4_096usize, 16_384, 24_000, 65_536, 100_000, 262_144, 500_000, 1_048_576,
    ];

    {
        let mut held = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            let lease = arena.lease_bytes(sz).expect("initial multi-class lease");
            assert_eq!(lease.logical_bytes(), sz);
            assert!(lease.byte_len() >= sz);
            assert_eq!(
                lease.set_purgeable_state(MetalPurgeableState::KeepCurrent),
                MetalPurgeableState::NonVolatile
            );
            held.push(lease);
        }
    }

    let after_cold = arena.stats();
    assert_eq!(after_cold.total_allocations, sizes.len());
    assert_eq!(after_cold.pooled_buffers, sizes.len());

    for round in 0..16usize {
        let req = sizes[round % sizes.len()];
        let lease = arena.lease_bytes(req).expect("warm O(1) size-class lease");
        assert_eq!(lease.logical_bytes(), req);
        assert_eq!(
            lease.set_purgeable_state(MetalPurgeableState::KeepCurrent),
            MetalPurgeableState::NonVolatile
        );
    }

    let after_warm = arena.stats();
    assert_eq!(after_warm.total_allocations, after_cold.total_allocations);
    assert_eq!(after_warm.total_reuses, 16);

    // 2. MemoryBudget coordination: enforces ceiling, trims idle buffers to fit, restores to 0.
    let limit = (3 * METAL_PAGE_ALIGN) as u64;
    let budget = Arc::new(MemoryBudget::new(limit));

    {
        let budgeted =
            SharedMetalArena::with_memory_budget(ctx, 3 * METAL_PAGE_ALIGN, Arc::clone(&budget));

        let a = budgeted.lease_bytes(1024).expect("lease a");
        let b = budgeted.lease_bytes(1024).expect("lease b");
        let c = budgeted.lease_bytes(1024).expect("lease c");
        assert_eq!(budget.used_bytes(), limit);

        // 4th concurrent page exceeds budget -> returns AllocationFailed cleanly.
        let oom = budgeted.lease_bytes(1024);
        assert!(matches!(oom, Err(MetalError::AllocationFailed { .. })));

        // Drop a and b into idle pool; requesting a 2-page buffer triggers trim_idle and succeeds!
        drop(a);
        drop(b);
        let d = budgeted
            .lease_bytes(2 * METAL_PAGE_ALIGN)
            .expect("trim_idle frees room in MemoryBudget for 2-page buffer");
        assert_eq!(budget.used_bytes(), limit);
        drop(c);
        drop(d);
    }

    assert_eq!(
        budget.used_bytes(),
        0,
        "dropping SharedMetalArena must release all MemoryBudget reservations"
    );
}

#[test]
fn private_storage_untracked_hazard_and_blit_copy_execute_cleanly() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void private_double(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = src[gid] * 2.0f + 5.0f;
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cr30_private_double", msl, "private_double")
        .expect("compile private_double");

    let n = 1024usize;
    let bytes = n * std::mem::size_of::<f32>();

    let mut stage_in = ctx
        .alloc_shared_untracked_bytes(bytes)
        .expect("alloc untracked shared staging input");
    assert_eq!(stage_in.storage_mode(), MetalStorageMode::Shared);
    assert_eq!(
        stage_in.hazard_tracking(),
        MetalHazardTrackingMode::Untracked
    );
    assert!(stage_in.is_cpu_accessible());

    for (i, slot) in stage_in.as_mut_slice::<f32>(n).iter_mut().enumerate() {
        *slot = (i as f32) * 0.5 - 10.0;
    }

    let priv_in = ctx.alloc_private::<f32>(n).expect("alloc private input");
    let priv_out = ctx
        .alloc_buffer_with_options(bytes, MetalBufferOptions::private_untracked())
        .expect("alloc private untracked output");
    assert_eq!(priv_in.storage_mode(), MetalStorageMode::Private);
    assert!(!priv_in.is_cpu_accessible());
    assert!(!priv_in.is_unified_memory());
    assert!(priv_in.as_unified_bytes().is_none());
    assert_eq!(priv_out.storage_mode(), MetalStorageMode::Private);
    assert_eq!(
        priv_out.hazard_tracking(),
        MetalHazardTrackingMode::Untracked
    );

    let stage_out = ctx.alloc_shared::<f32>(n).expect("alloc shared output");

    // Upload Shared -> Private, compute Private -> Private, download Private -> Shared.
    ctx.blit_copy(&stage_in, 0, &priv_in, 0, bytes)
        .expect("blit shared -> private");

    // SAFETY: `priv_in` and `priv_out` hold `n` f32s with exclusive GPU access until return.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &priv_in),
                MetalBufferBinding::new(1, &priv_out),
            ],
            &[],
            n,
            64,
        )
    }
    .expect("compute on StorageModePrivate buffers");

    ctx.blit_copy(&priv_out, 0, &stage_out, 0, bytes)
        .expect("blit private -> shared");

    let got = stage_out.as_slice::<f32>(n);
    let src = stage_in.as_slice::<f32>(n);
    for i in 0..n {
        let want = src[i] * 2.0 + 5.0;
        assert!(
            (got[i] - want).abs() < 1e-5,
            "private buffer compute mismatch at {i}: got={} want={want}",
            got[i]
        );
    }
}

#[test]
fn concurrent_dispatch_encoder_and_mtl_event_cross_command_sync_work() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void cr30_fill(
    device float* dst [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = float(gid) + 1.0f;
}

kernel void cr30_combine(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    out[gid] = a[gid] + b[gid] * 2.0f;
}

kernel void cr30_add_ten(
    device float* buf [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    buf[gid] += 10.0f;
}
"#;
    let pipes = ctx
        .compile_library_kernels(
            "cr30_concurrent_event",
            msl,
            &["cr30_fill", "cr30_combine", "cr30_add_ten"],
        )
        .expect("compile cr30 kernels");

    let n = 4096usize;
    let a = ctx.alloc_shared::<f32>(n).expect("alloc a");
    let b = ctx.alloc_shared::<f32>(n).expect("alloc b");
    let out = ctx.alloc_shared::<f32>(n).expect("alloc out");

    // 1. Concurrent encoder: fill `a` and `b` concurrently, then barrier before `combine`.
    let bind_a = [MetalBufferBinding::new(0, &a)];
    let bind_b = [MetalBufferBinding::new(0, &b)];
    let bind_comb = [
        MetalBufferBinding::new(0, &a),
        MetalBufferBinding::new(1, &b),
        MetalBufferBinding::new(2, &out),
    ];

    let passes = [
        MetalDispatchSpec {
            pipeline: &pipes[0],
            buffers: &bind_a,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &pipes[0],
            buffers: &bind_b,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &pipes[1],
            buffers: &bind_comb,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: true,
        },
    ];

    // SAFETY: Disjoint `a`/`b` concurrent writes synchronized by `memory_barrier: true` before read.
    let receipt = unsafe { ctx.execute_batch_concurrent(&passes) }.expect("concurrent batch");
    assert!(receipt.effective_elapsed_us() < 5_000_000);

    for (i, &v) in out.as_slice::<f32>(n).iter().enumerate() {
        let want = ((i as f32) + 1.0) * 3.0;
        assert!((v - want).abs() < 1e-4, "concurrent mismatch at {i}: {v}");
    }

    // 2. Cross-command-buffer `MTLEvent` chaining: Flight 1 signals v1, Flight 2 waits v1 & signals v2.
    let event = ctx.create_event().expect("create MTLEvent");
    let v1 = event.next_signal_value();
    let v2 = event.next_signal_value();
    assert_eq!(v1, 1);
    assert_eq!(v2, 2);
    assert_eq!(event.last_signaled_value(), 2);

    let bind_out = [MetalBufferBinding::new(0, &out)];
    let add_pass = [MetalDispatchSpec {
        pipeline: &pipes[2],
        buffers: &bind_out,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(n),
        threadgroup: MtlSize::new_1d(64),
        memory_barrier: false,
    }];

    // SAFETY: Flight 2 waits on `event == v1` signaled by Flight 1 before mutating `out`.
    let f1 = unsafe {
        ctx.dispatch_batch_async_with_events(
            &add_pass,
            None,
            Some((&event, v1)),
            MetalDispatchType::Serial,
        )
    }
    .expect("flight 1 signal v1");

    // SAFETY: Ordered strictly after `f1` via `MTLEvent` value `v1`.
    let f2 = unsafe {
        ctx.dispatch_batch_async_with_events(
            &add_pass,
            Some((&event, v1)),
            Some((&event, v2)),
            MetalDispatchType::Concurrent,
        )
    }
    .expect("flight 2 wait v1 signal v2");

    let _ = f1.wait().expect("wait f1");
    let _ = f2.wait().expect("wait f2");

    for (i, &v) in out.as_slice::<f32>(n).iter().enumerate() {
        let want = ((i as f32) + 1.0) * 3.0 + 20.0;
        assert!(
            (v - want).abs() < 1e-4,
            "event chain mismatch at {i}: got={v} want={want}"
        );
    }

    // 3. Verify `bf16_wmma` capability is wired consistently into `ComputeDevice::device_info`.
    let info = ctx.device_info();
    assert_eq!(info.bf16_wmma, ctx.supports_bf16_wmma());
    assert_eq!(info.fp16_wmma, ctx.supports_fp16_wmma());
}
