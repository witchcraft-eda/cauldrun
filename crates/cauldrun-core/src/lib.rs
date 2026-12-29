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
pub use wisdom::{HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr};

#[cfg(all(doctest, feature = "alloc"))]
#[doc = include_str!("../README.md")]
mod readme {}
