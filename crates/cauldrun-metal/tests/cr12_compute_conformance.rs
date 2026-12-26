//! CR12 backend-neutral [`cauldrun_core::compute`] trait conformance tests over live Apple Metal
//! (`MetalContext`, `SharedMetalBuffer`, `MetalPipeline`, `MetalFlight`, `SharedMetalArena`).

use cauldrun_core::compute::{
    ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeError, ComputeFlight,
    ComputePipeline,
};
use cauldrun_metal::{
    METAL_PAGE_ALIGN, MetalBufferBinding, MetalContext, MetalError, SharedMetalArena,
};

fn exercise_generic_device<D: ComputeDevice>(dev: &D) {
    let info = dev.device_info();
    assert_eq!(info.backend, ComputeBackendKind::Metal);
    assert!(!info.name.is_empty());
    assert!(info.max_working_set_bytes > 0);
    assert!(!info.native_fp64);

    let receipt = dev.sync_noop().expect("sync_noop should succeed");
    assert!(receipt.effective_elapsed_us() < 5_000_000);

    let mut buf = dev.alloc_bytes(1024).expect("alloc 1024 bytes");
    assert_eq!(buf.logical_bytes(), 1024);
    assert!(buf.byte_len() >= 1024);

    let payload: Vec<u8> = (0..1024).map(|i| (i * 37 + 13) as u8).collect();
    buf.write_bytes(&payload).expect("write_bytes");

    let mut readback = vec![0u8; 1024];
    buf.read_bytes(&mut readback).expect("read_bytes");
    assert_eq!(readback, payload);

    if buf.is_unified_memory() {
        let view = buf
            .as_unified_bytes()
            .expect("UMA buffer exposes zero-copy slice");
        assert_eq!(view, payload.as_slice());

        let mut_view = buf
            .as_unified_bytes_mut()
            .expect("UMA buffer exposes mutable zero-copy slice");
        mut_view[0] ^= 0xFF;

        let mut check = [0u8; 1];
        buf.read_bytes(&mut check).expect("read mutated byte");
        assert_eq!(check[0], payload[0] ^ 0xFF);
    }

    let oob_write = buf.write_bytes(&vec![0u8; 2048]);
    assert!(matches!(
        oob_write,
        Err(ComputeError::InvalidArgument { .. })
    ));

    let mut oob_read_dst = vec![0u8; 2048];
    let oob_read = buf.read_bytes(&mut oob_read_dst);
    assert!(matches!(
        oob_read,
        Err(ComputeError::InvalidArgument { .. })
    ));
}

fn exercise_generic_arena<A: ComputeArena>(arena: &A) {
    arena.set_max_pooled_bytes(METAL_PAGE_ALIGN * 2);
    assert_eq!(arena.max_pooled_bytes(), METAL_PAGE_ALIGN * 2);

    {
        let mut lease = arena.lease_bytes(512).expect("lease 512 bytes");
        assert_eq!(lease.logical_bytes(), 512);
        lease.write_bytes(&[0xAB; 512]).expect("write lease");
    }

    assert_eq!(arena.pooled_bytes(), METAL_PAGE_ALIGN);

    arena.trim_idle();
    assert_eq!(arena.pooled_bytes(), 0);
}

fn verify_pipeline_metadata<P: ComputePipeline>(pipe: &P) {
    assert!(pipe.max_threads_per_group() >= 64);
    assert!(pipe.warp_or_simd_width() >= 16);

    let group = pipe.recommended_1d_group(512);
    assert!(group >= 1 && group <= pipe.max_threads_per_group());
}

fn wait_generic_flight<F: ComputeFlight>(flight: F) -> u64 {
    let receipt = flight.wait().expect("generic flight wait");
    receipt.effective_elapsed_us()
}

#[test]
fn metal_implements_compute_device_arena_pipeline_and_flight_traits() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    exercise_generic_device(ctx);

    let arena = SharedMetalArena::new(ctx);
    exercise_generic_arena(&arena);

    let msl = r#"
#include <metal_stdlib>
kernel void cr12_scale_u32(
    device uint* buf [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    buf[gid] = buf[gid] * 3u + 7u;
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cr12_scale_u32", msl, "cr12_scale_u32")
        .expect("compile cr12_scale_u32");
    verify_pipeline_metadata(pipe.as_ref());

    let n = 256usize;
    let mut buf = ctx.alloc_shared::<u32>(n).expect("alloc u32 buffer");
    for (i, slot) in buf.as_mut_slice::<u32>(n).iter_mut().enumerate() {
        *slot = i as u32;
    }

    // SAFETY: `buf` holds `n` u32 elements, remains borrowed by `flight` until `wait`.
    let flight =
        unsafe { ctx.dispatch_1d_async(&pipe, &[MetalBufferBinding::new(0, &buf)], &[], n, 64) }
            .expect("async dispatch");

    let elapsed_us = wait_generic_flight(flight);
    assert!(elapsed_us < 5_000_000);

    for (i, &val) in buf.as_slice::<u32>(n).iter().enumerate() {
        assert_eq!(val, (i as u32) * 3 + 7);
    }
}

#[test]
fn metal_error_maps_cleanly_to_compute_error() {
    assert_eq!(
        ComputeError::from(MetalError::Unavailable),
        ComputeError::Unavailable
    );
    assert_eq!(
        ComputeError::from(MetalError::AllocationFailed { bytes: 4096 }),
        ComputeError::AllocationFailed { bytes: 4096 }
    );
    assert_eq!(
        ComputeError::from(MetalError::FunctionNotFound { kernel: "k".into() }),
        ComputeError::FunctionNotFound { kernel: "k".into() }
    );
}
