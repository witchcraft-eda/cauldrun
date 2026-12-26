//! Verify zero Rust heap allocations inside steady-state `HipArena` slab leases,
//! `HipFlight::launch`, and `HipGraphExec` replay hot loops.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{Dim3, HipArena, HipContext, HipKernelArgs};
use std::alloc::{GlobalAlloc, Layout, System};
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
fn hip_arena_slab_lease_and_graph_replay_are_zero_allocation_in_steady_state() {
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let arena = HipArena::new(ctx);
    arena
        .prewarm_device_bytes(&[4096, 65_536])
        .expect("prewarm device slabs");
    arena
        .prewarm_pinned_bytes(&[4096])
        .expect("prewarm pinned slab");

    let src = r#"
extern "C" __global__ void hip_zero_alloc_bump(
    float* __restrict__ data,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        data[gid] += 1.0f;
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cauldrun_hip_zero_alloc_bump", src, "hip_zero_alloc_bump")
        .expect("compile zero-alloc bump");

    let n = 1024usize;
    let n_u32 = n as u32;
    let d_buf = ctx.alloc_device::<f32>(n).expect("alloc d_buf");
    let mut args = HipKernelArgs::with_capacity(2);
    args.push_buffer(&d_buf).push_pod(&n_u32);

    let flight = ctx.create_flight().expect("create flight");
    let grid = Dim3::grid_1d_for(n_u32, 256);
    let block = Dim3::new_1d(256);

    let graph_exec = if ctx.supports_graphs() {
        let g = ctx
            .capture_graph(|cap| {
                for _ in 0..8 {
                    // SAFETY: `d_buf` and `pipe` live across capture and all replays below.
                    unsafe { cap.launch(&pipe, grid, block, 0, &args)? };
                }
                Ok(())
            })
            .expect("capture graph");
        let exec = g.instantiate().expect("instantiate graph");
        exec.upload(&flight).expect("upload graph");
        flight.synchronize().expect("sync upload");
        // Warm up one replay before tracking.
        // SAFETY: `d_buf` and `pipe` stay alive through `launch_and_sync`.
        let _ = unsafe { exec.launch_and_sync(&flight).expect("warmup graph") };
        Some(exec)
    } else {
        None
    };

    // Warm up one direct flight launch and one arena lease before tracking.
    // SAFETY: `d_buf` stays alive through `synchronize()`.
    unsafe {
        flight
            .launch(&pipe, grid, block, 0, &args)
            .expect("warm launch");
    }
    flight.synchronize().expect("warm sync");
    {
        let _d = arena.lease_device_bytes(4096).expect("warm dev lease");
        let _p = arena.lease_pinned_bytes(4096).expect("warm pin lease");
    }

    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    // 1. Steady-state HipArena device & pinned slab lease hot loop.
    for _ in 0..256 {
        let dev = arena.lease_device_bytes(3000).expect("steady dev lease");
        let pin = arena.lease_pinned_bytes(3000).expect("steady pin lease");
        std::hint::black_box((dev.device_addr(), pin.as_ptr()));
    }

    // 2. Steady-state HipFlight::launch hot loop (using pre-built HipKernelArgs <= 16 args).
    for _ in 0..16 {
        // SAFETY: `d_buf` stays alive through `flight.synchronize()`.
        unsafe {
            flight
                .launch(&pipe, grid, block, 0, &args)
                .expect("steady launch");
        }
    }
    flight.synchronize().expect("steady flight sync");

    // 3. Steady-state HipGraphExec::launch & launch_and_sync hot loop.
    if let Some(ref exec) = graph_exec {
        for _ in 0..8 {
            // SAFETY: `d_buf` and `pipe` stay alive through `flight.synchronize()`.
            unsafe {
                exec.launch(&flight).expect("steady graph launch");
            }
        }
        flight.synchronize().expect("steady graph sync");

        for _ in 0..4 {
            // SAFETY: `d_buf` and `pipe` stay alive through `launch_and_sync`.
            let ms = unsafe {
                exec.launch_and_sync(&flight)
                    .expect("steady launch_and_sync")
            };
            assert!(ms.is_finite() && ms < 50.0);
        }
    }

    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "unexpected HIP hot-loop Rust alloc: first_size={}, first_align={}",
        FIRST_SIZE.load(SeqCst),
        FIRST_ALIGN.load(SeqCst)
    );
}
