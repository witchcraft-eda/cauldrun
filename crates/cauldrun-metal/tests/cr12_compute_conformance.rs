//! CR12 backend-neutral [`cauldrun_core::compute`] trait conformance tests over live Apple Metal
//! (`MetalContext`, `SharedMetalBuffer`, `MetalPipeline`, `MetalFlight`, `SharedMetalArena`).

use cauldrun_core::compute::{
    ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeError, ComputeFlight,
    ComputeGraph, ComputePipeline, MemoryArchitecture,
};
use cauldrun_metal::{
    METAL_PAGE_ALIGN, MetalBufferBinding, MetalComputeGraph, MetalContext, MetalDispatchSpec,
    MetalError, MtlSize, SharedMetalArena,
};

fn exercise_generic_device<D: ComputeDevice>(dev: &D) {
    let info = dev.device_info();
    assert_eq!(info.backend, ComputeBackendKind::Metal);
    assert!(!info.name.is_empty());
    assert!(info.max_working_set_bytes > 0);
    assert!(!info.native_fp64);
    assert!(info.prefers_double_single());
    assert_eq!(info.wave_size, 32);
    assert!(info.lds_bytes_per_group >= 16_384);
    if info.unified_memory {
        assert_eq!(info.memory_architecture, MemoryArchitecture::Unified);
        assert_eq!(info.pcie_bandwidth_hint_gbps, 0.0);
    }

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

fn replay_generic_graph<G: ComputeGraph>(graph: &G, reps: usize) {
    assert!(!graph.is_empty());
    for _ in 0..reps {
        let receipt = graph.launch().expect("generic graph replay");
        assert!(receipt.effective_elapsed_us() < 5_000_000);
    }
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

    // Exercise replayable multi-pass `ComputeGraph` with intra-encoder memory barrier.
    let msl_graph = r#"
#include <metal_stdlib>
kernel void cr12_graph_add(device uint* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    buf[gid] += 1u;
}
kernel void cr12_graph_mul2(device uint* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    buf[gid] *= 2u;
}
"#;
    let pipes = ctx
        .compile_library_kernels(
            "cr12_graph_lib",
            msl_graph,
            &["cr12_graph_add", "cr12_graph_mul2"],
        )
        .expect("compile graph kernels");
    let mut gbuf = ctx.alloc_shared::<u32>(n).expect("alloc graph buf");
    gbuf.as_mut_slice::<u32>(n).fill(1);

    let bindings = [MetalBufferBinding::new(0, &gbuf)];
    let passes = [
        MetalDispatchSpec {
            pipeline: &pipes[0],
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &pipes[1],
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: true,
        },
    ];

    // SAFETY: `gbuf` is exclusively owned and remains borrowed for the lifetime of `graph`.
    let graph = unsafe { MetalComputeGraph::new(ctx, &passes) }.expect("build MetalComputeGraph");
    assert_eq!(graph.pass_count(), 2);
    assert!(
        graph.uses_indirect_command_buffer(),
        "Apple Silicon MetalComputeGraph should back eligible buffer-only passes with an MTLIndirectCommandBuffer"
    );
    replay_generic_graph(&graph, 3);
    drop(graph);

    // 1 -> (1+1)*2=4 -> (4+1)*2=10 -> (10+1)*2=22.
    assert!(gbuf.as_slice::<u32>(n).iter().all(|&v| v == 22));

    // Also verify a 20-pass alternating ICB chain under MTL_DEBUG_LAYER=1.
    let mut chain_buf = ctx.alloc_shared::<u32>(n).expect("alloc chain buf");
    chain_buf.as_mut_slice::<u32>(n).fill(0);
    let chain_bindings = [MetalBufferBinding::new(0, &chain_buf)];
    let mut chain_passes = Vec::with_capacity(20);
    for i in 0..20usize {
        chain_passes.push(MetalDispatchSpec {
            pipeline: &pipes[0],
            buffers: &chain_bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(n),
            threadgroup: MtlSize::new_1d(64),
            memory_barrier: i > 0,
        });
    }

    // SAFETY: `chain_buf` is exclusively owned and remains borrowed while `chain_graph` lives.
    let chain_graph =
        unsafe { MetalComputeGraph::new(ctx, &chain_passes) }.expect("build 20-pass ICB graph");
    assert!(chain_graph.uses_indirect_command_buffer());
    replay_generic_graph(&chain_graph, 5);
    drop(chain_graph);

    assert!(chain_buf.as_slice::<u32>(n).iter().all(|&v| v == 100));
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
