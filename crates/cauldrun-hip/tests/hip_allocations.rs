//! Verify zero Rust heap allocations inside steady-state `HipArena` slab leases,
//! `HipPinnedPool` `4 KiB`-aligned standard & mapped leases, mapped zero-copy kernel readbacks,
//! `HipFlight::launch`, `HipGraphExec::update_kernel_node_params`, and `HipGraphExec` replay hot loops.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{
    Dim3, HipArena, HipContext, HipKernelArgs, HipPinnedPool, HipTripleBufferedPipeline,
    PinnedHostBuffer,
};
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
    let churn_sizes: [usize; 64] = std::array::from_fn(|i| (i + 1) * 4096);
    arena
        .prewarm_device_bytes(&churn_sizes)
        .expect("prewarm 64-size device slabs");
    arena
        .prewarm_pinned_bytes(&[4096, 65_536])
        .expect("prewarm pinned slabs");

    let pinned_pool = HipPinnedPool::new(ctx);
    pinned_pool
        .prewarm_bytes(&[4096, 65_536])
        .expect("prewarm pinned pool");
    let can_map = ctx.info().can_map_host_memory;
    if can_map {
        pinned_pool
            .prewarm_mapped_bytes(&[4096])
            .expect("prewarm mapped pinned pool");
    }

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
    let d_buf_alt = ctx.alloc_device::<f32>(n).expect("alloc d_buf_alt");
    let mapped_status = if can_map {
        Some(PinnedHostBuffer::new_mapped(ctx, 512).expect("alloc mapped status"))
    } else {
        None
    };

    let mut args = HipKernelArgs::with_capacity(2);
    args.push_buffer(&d_buf).push_pod(&n_u32);
    let mut alt_args = HipKernelArgs::with_capacity(2);
    alt_args.push_buffer(&d_buf_alt).push_pod(&n_u32);
    let mut mapped_args = HipKernelArgs::with_capacity(2);

    let flight = ctx.create_flight().expect("create flight");
    let grid = Dim3::grid_1d_for(n_u32, 256);
    let block = Dim3::new_1d(256);

    let mut triple_pipe =
        HipTripleBufferedPipeline::for_elements::<f32, f32>(ctx, n, n).expect("create triple pipe");
    let mut triple_args = HipKernelArgs::with_capacity(2);
    let pipe_bytes = n * std::mem::size_of::<f32>();
    // Warm up triple-buffered pipeline before tracking allocations.
    let _ = triple_pipe
        .run_batches(
            4,
            |_, pin_in| {
                pin_in.as_mut_slice::<f32>(n)[0] = 1.0;
                Ok(pipe_bytes)
            },
            |_, comp, _dev_in, dev_out| {
                triple_args.clear();
                triple_args.push_buffer(dev_out).push_pod(&n_u32);
                // SAFETY: `dev_out` belongs to `triple_pipe` and lives through sync.
                unsafe { comp.launch(&pipe, grid, block, 0, &triple_args)? };
                Ok(pipe_bytes)
            },
            |_, pin_out, _| {
                std::hint::black_box(pin_out.as_slice::<f32>(n)[0]);
                Ok(())
            },
        )
        .expect("warm triple pipe");

    let mut graph_exec = if ctx.supports_graphs() {
        let g = ctx
            .capture_graph(|cap| {
                for _ in 0..8 {
                    // SAFETY: `d_buf` and `pipe` live across capture and all replays below.
                    unsafe { cap.launch(&pipe, grid, block, 0, &args)? };
                }
                Ok(())
            })
            .expect("capture graph");
        let mut exec = g.instantiate().expect("instantiate graph");
        exec.upload(&flight).expect("upload graph");
        flight.synchronize().expect("sync upload");
        if exec.supports_kernel_param_update() {
            exec.update_kernel_node_params(0, &alt_args)
                .expect("warmup update_kernel_node_params");
            exec.update_kernel_node_params(0, &args)
                .expect("warmup restore params");
        }
        // Warm up one replay before tracking.
        // SAFETY: `d_buf` and `pipe` stay alive through `launch_and_sync`.
        let _ = unsafe { exec.launch_and_sync(&flight).expect("warmup graph") };
        Some(exec)
    } else {
        None
    };

    // Warm up direct flight launch, mapped write, arena lease, and pinned pool lease before tracking.
    // SAFETY: `d_buf` stays alive through `synchronize()`.
    unsafe {
        flight
            .launch(&pipe, grid, block, 0, &args)
            .expect("warm launch");
    }
    if let Some(ref mapped) = mapped_status {
        let m_u32 = 64u32;
        mapped_args.clear();
        mapped_args
            .push_mapped_pinned(mapped)
            .expect("warm push mapped")
            .push_pod(&m_u32);
        // SAFETY: `mapped` holds 512 B (`128` floats >= `64`) and lives through `synchronize()`.
        unsafe {
            flight
                .launch(&pipe, Dim3::new_1d(1), Dim3::new_1d(64), 0, &mapped_args)
                .expect("warm mapped launch");
        }
    }
    flight.synchronize().expect("warm sync");
    {
        let _d = arena.lease_device_bytes(4096).expect("warm dev lease");
        let _p = arena.lease_pinned_bytes(4096).expect("warm pin lease");
        let _pp = pinned_pool.lease_bytes(4096).expect("warm pool lease");
        if can_map {
            let _mp = pinned_pool
                .lease_mapped_bytes(512)
                .expect("warm mapped pool lease");
        }
    }

    FIRST_SIZE.store(0, SeqCst);
    FIRST_ALIGN.store(0, SeqCst);
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);

    // 1. Steady-state HipArena (64-size churn) & 4 KiB-aligned HipPinnedPool (standard + mapped).
    for i in 0..256usize {
        let dev = arena
            .lease_device_bytes(churn_sizes[i & 63])
            .expect("steady 64-size dev lease");
        let pin = arena.lease_pinned_bytes(3000).expect("steady pin lease");
        let pool_std = pinned_pool.lease_bytes(3000).expect("steady pool lease");
        std::hint::black_box((dev.device_addr(), pin.as_ptr(), pool_std.as_ptr()));
        if can_map {
            let pool_map = pinned_pool
                .lease_mapped_bytes(512)
                .expect("steady mapped pool lease");
            std::hint::black_box((pool_map.as_ptr(), pool_map.device_addr()));
        }
    }

    // 1b. Steady-state decoupled HipTripleBufferedPipeline hot loop (zero Rust heap allocations).
    let tel = triple_pipe
        .run_batches(
            8,
            |b, pin_in| {
                pin_in.as_mut_slice::<f32>(n)[0] = b as f32;
                Ok(pipe_bytes)
            },
            |_, comp, _dev_in, dev_out| {
                triple_args.clear();
                triple_args.push_buffer(dev_out).push_pod(&n_u32);
                // SAFETY: `dev_out` belongs to `triple_pipe` and lives through sync.
                unsafe { comp.launch(&pipe, grid, block, 0, &triple_args)? };
                Ok(pipe_bytes)
            },
            |_, pin_out, _| {
                std::hint::black_box(pin_out.as_slice::<f32>(n)[0]);
                Ok(())
            },
        )
        .expect("steady triple pipe");
    assert_eq!(tel.batches, 8);

    // 2. Steady-state mapped zero-copy PinnedHostBuffer kernel launch + direct host read hot loop.
    if let Some(ref mapped) = mapped_status {
        let m_u32 = 64u32;
        for _ in 0..8 {
            mapped_args.clear();
            mapped_args
                .push_mapped_pinned(mapped)
                .expect("steady push mapped")
                .push_pod(&m_u32);
            // SAFETY: `mapped` holds 512 B and stays alive through `flight.synchronize()`.
            unsafe {
                flight
                    .launch(&pipe, Dim3::new_1d(1), Dim3::new_1d(64), 0, &mapped_args)
                    .expect("steady mapped launch");
            }
        }
        flight.synchronize().expect("steady mapped sync");
        std::hint::black_box(mapped.as_slice::<f32>(64)[0]);
    }

    // 3. Steady-state HipFlight::launch hot loop (using pre-built HipKernelArgs <= 16 args).
    for _ in 0..16 {
        // SAFETY: `d_buf` stays alive through `flight.synchronize()`.
        unsafe {
            flight
                .launch(&pipe, grid, block, 0, &args)
                .expect("steady launch");
        }
    }
    flight.synchronize().expect("steady flight sync");

    // 4. Steady-state HipGraphExec::update_kernel_node_params + launch + launch_and_sync hot loop.
    if let Some(ref mut exec) = graph_exec {
        if exec.supports_kernel_param_update() {
            for iter in 0..32 {
                let target = if iter % 2 == 0 { &alt_args } else { &args };
                exec.update_kernel_node_params(0, target)
                    .expect("steady update_kernel_node_params");
            }
        }
        for _ in 0..8 {
            // SAFETY: `d_buf`, `d_buf_alt`, and `pipe` stay alive through `flight.synchronize()`.
            unsafe {
                exec.launch(&flight).expect("steady graph launch");
            }
        }
        flight.synchronize().expect("steady graph sync");

        for _ in 0..4 {
            // SAFETY: `d_buf`, `d_buf_alt`, and `pipe` stay alive through `launch_and_sync`.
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
