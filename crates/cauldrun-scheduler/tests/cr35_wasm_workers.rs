//! CR35 integration test verifying `WasmWorkerBackend` (`cauldrun-core::wasm_workers`) with a
//! persistent multi-threaded Web-Worker-style driver over the exact lock-free `AtomicU32`
//! `SharedArrayBuffer` ring protocol (`WasmSharedRingHeader` + `WasmWorkerTaskSlot`), lane
//! `MemStack` `LANE_ALIGN` fission, `DeterministicFold` bit-exactness, and cooperative
//! cancellation.

use cauldrun_core::{
    DeterministicFold, Executor, InlineWasmDriver, LANE_ALIGN, MemBuffer, MemStack, StackReq,
    WASM_HDR_IDX_EPOCH, WASM_HDR_IDX_HEAD, WASM_HDR_IDX_TAIL, WasmSharedRingHeader,
    WasmWorkerBackend, WasmWorkerDriver,
};
use std::mem::MaybeUninit;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

#[derive(Debug)]
struct NativeScopedWasmDriver {
    workers: usize,
    wake_calls: AtomicU32,
    yield_calls: AtomicU32,
}

impl NativeScopedWasmDriver {
    fn new(workers: usize) -> Self {
        Self {
            workers: workers.max(1),
            wake_calls: AtomicU32::new(0),
            yield_calls: AtomicU32::new(0),
        }
    }
}

impl WasmWorkerDriver for NativeScopedWasmDriver {
    fn worker_count(&self) -> usize {
        self.workers
    }

    fn wake_workers(&self, _header: &WasmSharedRingHeader) {
        self.wake_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn yield_main_thread(&self) {
        self.yield_calls.fetch_add(1, Ordering::Relaxed);
        std::thread::yield_now();
    }

    fn run_on_workers(
        &self,
        _header: &WasmSharedRingHeader,
        stack_buf: &mut [MaybeUninit<u8>],
        lane_bytes: &[usize],
        worker_fn: &(dyn Fn(usize, &mut MemStack) + Sync),
    ) {
        if lane_bytes.is_empty() {
            return;
        }

        std::thread::scope(|scope| {
            let (lane0, mut rest) = stack_buf.split_at_mut(lane_bytes[0]);

            for (idx, &bytes) in lane_bytes[1..].iter().enumerate() {
                let lane_id = idx + 1;
                let (chunk, tail) = rest.split_at_mut(bytes);
                rest = tail;

                scope.spawn(move || {
                    worker_fn(lane_id, MemStack::new(chunk));
                });
            }

            worker_fn(0, MemStack::new(lane0));
        });
    }

    fn join_on_workers(
        &self,
        _header: &WasmSharedRingHeader,
        left_stack: &mut MemStack,
        right_stack: &mut MemStack,
        left: &mut (dyn FnMut(&mut MemStack) + Send),
        right: &mut (dyn FnMut(&mut MemStack) + Send),
    ) {
        std::thread::scope(|scope| {
            let handle = scope.spawn(|| right(right_stack));
            left(left_stack);
            handle.join().expect("right worker panicked");
        });
    }
}

#[test]
fn cr35_wasm_worker_backend_parallel_claiming_fission_and_cancellation() {
    assert_eq!(WASM_HDR_IDX_HEAD, 16);
    assert_eq!(WASM_HDR_IDX_TAIL, 32);
    assert_eq!(WASM_HDR_IDX_EPOCH, 33);

    let backend = WasmWorkerBackend::new(NativeScopedWasmDriver::new(4));
    let exec = backend.executor();

    assert_eq!(exec.lanes(), 4);
    assert!(backend.header().is_valid());

    let per_lane = StackReq::new_aligned::<f64>(32, LANE_ALIGN);
    let mut mem = MemBuffer::new(exec.fission_scratch_req(per_lane));

    // 1. Multi-worker synchronization barrier proves real concurrent execution across 4 lanes.
    let sync_barrier = Barrier::new(4);
    let lane_hits = AtomicUsize::new(0);

    exec.fission_for_each(4, MemStack::new(&mut mem), |i, sub_exec, sub_stack| {
        assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
        assert!(sub_exec.is_in_parallel_scope());
        sync_barrier.wait();
        lane_hits.fetch_add(i + 1, Ordering::Relaxed);
    });
    assert_eq!(lane_hits.load(Ordering::Relaxed), 10);

    // 2. Dynamic lock-free claiming across 4096 items visits every index exactly once.
    let visits: Vec<AtomicUsize> = (0..4096).map(|_| AtomicUsize::new(0)).collect();
    exec.fission_for_each(4096, MemStack::new(&mut mem), |i, _, sub_stack| {
        assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
        let (buf, _) = sub_stack.make_aligned_uninit::<f64>(16, LANE_ALIGN);
        buf[0].write((i as f64) * 1.25);
        visits[i].fetch_add(1, Ordering::Relaxed);
    });

    assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
    assert!(backend.ring().is_dispatch_complete());
    assert!(backend.driver().wake_calls.load(Ordering::Relaxed) >= 2);

    // 3. Bit-exact IEEE-754 `DeterministicFold` matches `Executor::Seq` and `InlineWasmDriver`.
    let data: Vec<f64> = (0..2051)
        .map(|i| {
            let x = (i as f64) * 0.271_828 - 411.5;
            if i % 2 == 0 {
                1.0e6 + x * x * 1e-3
            } else {
                -1.0e6 + x * 0.5
            }
        })
        .collect();
    let fold = DeterministicFold::new(37);

    let mut seq_buf = MemBuffer::new(per_lane);
    let seq_sum = fold.reduce_slice(
        Executor::Seq,
        MemStack::new(&mut seq_buf),
        &data,
        || 0.0_f64,
        |acc, &v, _| acc + v,
        |a, b| a + b,
    );

    let par_sum = fold.reduce_slice(
        exec,
        MemStack::new(&mut mem),
        &data,
        || 0.0_f64,
        |acc, &v, _| acc + v,
        |a, b| a + b,
    );

    let inline_backend = WasmWorkerBackend::new(InlineWasmDriver::new(4));
    let mut inline_buf = MemBuffer::new(inline_backend.executor().fission_scratch_req(per_lane));
    let inline_sum = fold.reduce_slice(
        inline_backend.executor(),
        MemStack::new(&mut inline_buf),
        &data,
        || 0.0_f64,
        |acc, &v, _| acc + v,
        |a, b| a + b,
    );

    assert_eq!(par_sum.to_bits(), seq_sum.to_bits());
    assert_eq!(inline_sum.to_bits(), seq_sum.to_bits());

    // 4. Cooperative cancellation propagates across workers and halts remaining work.
    let done = AtomicUsize::new(0);
    exec.fission_for_each(16_384, MemStack::new(&mut mem), |_, _, _| {
        if done.fetch_add(1, Ordering::AcqRel) == 32 {
            backend.request_cancel();
        }
    });

    assert!(backend.header().is_cancelled());
    assert!(done.load(Ordering::Relaxed) < 16_384);
    backend.clear_cancel();
    assert!(!backend.header().is_cancelled());
}
