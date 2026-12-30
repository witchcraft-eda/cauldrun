//! Core zero-allocation execution traits, scratch arenas, and hardware arbitration interfaces.
//!
//! `cauldrun-core` is strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible (enable
//! the `std` feature, on by default, for process-wide governor/scheduler registration and
//! `CAULDRUN_DISABLE_METAL` environment probing).
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub mod accelerator;
#[cfg(feature = "alloc")]
pub mod compute;
pub mod coprocessor;
pub mod ds;
pub mod exec;
pub mod hash;
pub mod memory;
pub mod scratch;
pub mod shm;
pub mod trace;
#[cfg(feature = "alloc")]
pub mod wasm_workers;
pub mod wisdom;

#[cfg(feature = "alloc")]
pub use dyn_stack::MemBuffer;
pub use dyn_stack::{MemStack, StackReq};

pub use accelerator::{DeviceScheduler, JobPriority};
#[cfg(feature = "std")]
pub use accelerator::{
    device_scheduler, hip_disabled_by_env, isolated_by_env, metal_disabled_by_env,
    register_device_scheduler, register_metal_uma_probe, unified_memory_available,
};

#[cfg(feature = "alloc")]
pub use compute::{
    ComputeArena, ComputeBackendKind, ComputeBuffer, ComputeDevice, ComputeDeviceInfo,
    ComputeDispatchReceipt, ComputeError, ComputeFlight, ComputeGraph, ComputeGrid,
    ComputePipeline, GpuDeviceSlot, GpuDispatchRequest, HeterogeneousProfile, HeterogeneousSplit,
    HeterogeneousSplitter, HeterogeneousWorkload, MemoryArchitecture, MultiGpuBalancer,
};

pub use coprocessor::{
    CoprocessorThresholds, KernelPreference, MatrixUnitGovernor, MatrixUnitLease,
};
#[cfg(feature = "std")]
pub use coprocessor::{
    Sme2StreamingRegion, default_matrix_governor, enter_streaming_region,
    enter_streaming_region_with_hooks, is_sme2_streaming_active, register_default_matrix_governor,
    sme2_streaming_depth, try_enter_streaming_region,
};
pub use ds::{c64_to_dsc, checked_c64_to_dsc, checked_f64_to_ds, ds_to_f64, dsc_to_c64, f64_to_ds};

#[cfg(feature = "alloc")]
pub use exec::DeterministicBackend;
pub use exec::{Cancelled, DeterministicFold, Executor, Fission, ParallelBackend, ScratchMode};
pub use hash::Sha256;
pub use memory::{MemoryBudget, MemoryBudgetExceeded, MemoryReservation};
pub use scratch::{LANE_ALIGN, Scratch, ScratchError, fission_scratch_req_for_lanes};
pub use shm::{
    SHM_ARBITER_MAGIC, SHM_ARBITER_PAGE_BYTES, SHM_ARBITER_VERSION, SHM_FRAME_HEADER_BYTES,
    SHM_HEADER_ALIGN, SHM_HEADER_BYTES, SHM_KIND_BULK, SHM_KIND_RING, SHM_MIN_CAPACITY_BYTES,
    SHM_RING_MAGIC, SHM_RING_VERSION, ShmArbiterPage, ShmArbiterSnapshot, ShmError, ShmRingHeader,
    aligned_frame_bytes, checked_shm_bulk_total_bytes, checked_shm_ring_total_bytes,
    decode_frame_header, encode_frame_header, ring_read_bytes, ring_wrap_segments,
    ring_write_bytes,
};
#[cfg(feature = "alloc")]
pub use wasm_workers::{
    InlineWasmDriver, WASM_HDR_IDX_ACTIVE_WORKERS, WASM_HDR_IDX_CANCEL_FLAG,
    WASM_HDR_IDX_COMPLETED_TASKS, WASM_HDR_IDX_EPOCH, WASM_HDR_IDX_HEAD, WASM_HDR_IDX_MAGIC,
    WASM_HDR_IDX_SLOT_CAPACITY, WASM_HDR_IDX_TAIL, WASM_HDR_IDX_TOTAL_TASKS, WASM_HDR_IDX_VERSION,
    WASM_HDR_IDX_WORKER_COUNT, WASM_SLOT_CLAIMED, WASM_SLOT_DONE, WASM_SLOT_EMPTY,
    WASM_SLOT_IDX_CLAIMED_BY, WASM_SLOT_IDX_END, WASM_SLOT_IDX_EPOCH, WASM_SLOT_IDX_GRAIN,
    WASM_SLOT_IDX_NEXT_ITEM, WASM_SLOT_IDX_START, WASM_SLOT_IDX_STATE, WASM_SLOT_READY,
    WASM_UNCLAIMED_WORKER, WASM_WORKER_CACHELINE_BYTES, WASM_WORKER_RING_MAGIC,
    WASM_WORKER_RING_VERSION, WasmSharedRingHeader, WasmWorkerBackend, WasmWorkerDriver,
    WasmWorkerRing, WasmWorkerTaskSlot,
};
pub use wisdom::{HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr};

#[cfg(all(doctest, feature = "alloc"))]
#[doc = include_str!("../README.md")]
mod readme {}
