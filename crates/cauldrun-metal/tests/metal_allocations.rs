//! Verify zero Rust heap allocations inside steady-state Apple Silicon Metal compute hot paths:
//! `dispatch_empty_noop`, `execute_batch`, `execute_batch_timed` (with and without intra-encoder
//! memory barriers), `dispatch_batch_async` + `wait`, `MetalComputeGraph` ICB replay
//! (`launch_timed` and `launch_async`), and warm `SharedMetalArena` buffer leases.
use cauldrun_core::MemoryBudget;
use cauldrun_metal::{
    METAL_PAGE_ALIGN, MetalBufferBinding, MetalComputeGraph, MetalContext,
    MetalDispatchIndirectArgs, MetalDispatchSpec, MetalDispatchType, MetalIndirectDispatchSpec,
    MetalQueueKind, MtlSize, SharedMetalArena,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static FIRST_SIZE: AtomicUsize = AtomicUsize::new(0);
static FIRST_ALIGN: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) && ALLOCATIONS.fetch_add(1, SeqCst) == 0 {
            FIRST_SIZE.store(layout.size(), SeqCst);
            FIRST_ALIGN.store(layout.align(), SeqCst);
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
fn metal_steady_state_dispatch_graph_and_arena_are_zero_allocation() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void alloc_audit_bump(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < 64u) {
        x[gid] += 1.0f;
    }
}
"#;

    let pipe = ctx
        .get_or_compile_pipeline("metal_alloc_audit", msl, "alloc_audit_bump")
        .expect("compile alloc_audit_bump");

    let arena = SharedMetalArena::new(ctx);
    let mut buf = arena.lease::<f32>(64).expect("lease buf");
    buf.as_mut_slice::<f32>(64).fill(0.0);
    let bindings = [MetalBufferBinding::new(0, &buf)];

    let indirect_args = ctx
        .upload_shared(&[MetalDispatchIndirectArgs::new_1d(2)])
        .expect("upload indirect args");
    let indirect_spec = MetalIndirectDispatchSpec {
        pipeline: &pipe,
        buffers: &bindings,
        bytes: &[],
        threadgroup_mem: &[],
        indirect_buffer: &indirect_args,
        indirect_buffer_offset: 0,
        threadgroup: MtlSize::new_1d(32),
        memory_barrier: false,
    };

    let pass_plain = [MetalDispatchSpec {
        pipeline: &pipe,
        buffers: &bindings,
        bytes: &[],
        threadgroup_mem: &[],
        dispatch_by_threadgroups: false,
        grid: MtlSize::new_1d(64),
        threadgroup: MtlSize::new_1d(32),
        memory_barrier: false,
    }];

    let passes_with_barrier = [
        MetalDispatchSpec {
            pipeline: &pipe,
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(64),
            threadgroup: MtlSize::new_1d(32),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &pipe,
            buffers: &bindings,
            bytes: &[],
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_1d(64),
            threadgroup: MtlSize::new_1d(32),
            memory_barrier: true,
        },
    ];

    // SAFETY: `pipe` and `buf` outlive `graph` and `alloc_audit_bump` operates strictly on `0..64`.
    let graph = unsafe { MetalComputeGraph::new(ctx, &passes_with_barrier) }
        .expect("build MetalComputeGraph");

    // Pre-warm all `OnceLock` selector/capability caches, Metal runtime pools, and arena slabs.
    let budget = Arc::new(MemoryBudget::new(4 * 1024 * 1024));
    let budgeted_arena = SharedMetalArena::with_memory_budget(ctx, 1024 * 1024, budget);
    let warm_b = budgeted_arena
        .lease::<f32>(1024)
        .expect("warm budgeted lease");
    drop(warm_b);

    let event = ctx.create_event().expect("create event");
    let warm_lease = arena.lease::<f32>(1024).expect("warm arena lease");
    drop(warm_lease);
    ctx.dispatch_empty_noop().expect("warm noop");
    // SAFETY: Valid single-buffer passes with exclusive GPU access until completion.
    unsafe {
        ctx.execute_batch(&pass_plain).expect("warm plain batch");
        let _ = ctx
            .execute_batch_timed(&passes_with_barrier)
            .expect("warm barrier batch");
        let _ = ctx
            .execute_batch_concurrent(&passes_with_barrier)
            .expect("warm concurrent batch");
        let flight = ctx
            .dispatch_batch_async(&passes_with_barrier)
            .expect("warm async batch");
        let _ = flight.is_complete();
        let _ = flight.wait().expect("warm async wait");
        let ev_val = event.next_signal_value();
        let ev_flight = ctx
            .dispatch_batch_async_with_events(
                &pass_plain,
                None,
                Some((&event, ev_val)),
                MetalDispatchType::Concurrent,
            )
            .expect("warm event flight");
        let _ = ev_flight.wait().expect("warm event wait");
        let _ = ctx
            .dispatch_batch_on_queue(&pass_plain, MetalQueueKind::Interactive)
            .expect("warm interactive queue batch");
        let _ = ctx
            .dispatch_indirect(&indirect_spec)
            .expect("warm indirect dispatch");
    }
    let _ = graph.launch_timed().expect("warm graph timed");
    let _ = graph.execute_repeat(2).expect("warm graph repeat");
    let g_flight = graph.launch_async().expect("warm graph async");
    let _ = g_flight.wait().expect("warm graph async wait");

    let before = buf.as_slice::<f32>(64)[0];

    ALLOCATIONS.store(0, SeqCst);
    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    for _ in 0..8 {
        ctx.dispatch_empty_noop().expect("steady noop");

        // SAFETY: Valid single-buffer passes with exclusive GPU access until completion.
        unsafe {
            ctx.execute_batch(&pass_plain).expect("steady plain batch");
            let _ = ctx
                .execute_batch_timed(&passes_with_barrier)
                .expect("steady barrier batch");
            let _ = ctx
                .execute_batch_concurrent(&passes_with_barrier)
                .expect("steady concurrent batch");
            let flight = ctx
                .dispatch_batch_async(&passes_with_barrier)
                .expect("steady async batch");
            let _ = flight.is_complete();
            let _ = flight.wait().expect("steady async wait");
            let ev_val = event.next_signal_value();
            let ev_flight = ctx
                .dispatch_batch_async_with_events(
                    &pass_plain,
                    None,
                    Some((&event, ev_val)),
                    MetalDispatchType::Concurrent,
                )
                .expect("steady event flight");
            let _ = ev_flight.wait().expect("steady event wait");
            let _ = ctx
                .dispatch_batch_on_queue(&pass_plain, MetalQueueKind::Interactive)
                .expect("steady interactive queue batch");
            let _ = ctx
                .dispatch_indirect(&indirect_spec)
                .expect("steady indirect dispatch");
        }

        let _ = graph.launch_timed().expect("steady graph timed");
        let _ = graph.execute_repeat(2).expect("steady graph repeat");
        let gf = graph.launch_async().expect("steady graph async");
        let _ = gf.wait().expect("steady graph async wait");

        let lease = arena.lease::<f32>(1024).expect("steady arena lease");
        drop(lease);

        let b_lease = budgeted_arena
            .lease_bytes(METAL_PAGE_ALIGN)
            .expect("steady budgeted lease");
        drop(b_lease);
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected Metal hot-path Rust heap allocation: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );

    // Each of the 8 rounds executes 1 + 2 + 2 + 2 + 1 + 1 + 1 + 2 + 4 + 2 = 18 kernel passes -> +144.0 per element.
    let expected = before + 144.0;
    let vals = buf.as_slice::<f32>(64);
    assert!(vals.iter().all(|&v| (v - expected).abs() < 1e-4));
}
