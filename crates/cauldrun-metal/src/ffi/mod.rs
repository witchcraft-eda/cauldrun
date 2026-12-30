//! Quarantined Objective-C and `Metal.framework` FFI layer (`#[cfg(all(target_vendor = "apple", not(miri)))]`).
//!
//! All `unsafe extern "C"` symbols (`MTLCreateSystemDefaultDevice`, `objc_getClass`,
//! `sel_registerName`, `objc_msgSend`, `objc_autoreleasePoolPush`, `objc_autoreleasePoolPop`,
//! `dispatch_data_create`, `dispatch_release`, `sysctlbyname`) and raw Objective-C message sends
//! live exclusively in this module. Sibling modules (`context`, `buffer`, `arena`, `dispatch`)
//! interact only through typed RAII handles.
//!
//! ## Objective-C `objc_msgSend` ABI Invariants
//! `objc_msgSend` is NOT a variadic C function: on arm64 and x86_64 Apple ABIs, every call site
//! MUST transmute `objc_msgSend` to the exact non-variadic `unsafe extern "C" fn(...) -> ...`
//! signature matching `(receiver: id, selector: SEL, ...args) -> Ret`, including struct-by-value
//! parameters such as [`MtlSize`] (`#[repr(C)]` matching Metal's 3-word `MTLSize`).
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(target_vendor = "apple", not(miri)))]
mod counters;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod device;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod dispatch;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod indirect;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod io;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod objc;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod pipeline;
#[cfg(all(target_vendor = "apple", not(miri)))]
mod resources;

#[cfg(all(target_vendor = "apple", not(miri)))]
pub(super) use device::{DeviceInfo, RawDevice};
#[cfg(all(target_vendor = "apple", not(miri)))]
pub(super) use io::{
    MTL_IO_PRIORITY_HIGH, MTL_IO_PRIORITY_LOW, MTL_IO_PRIORITY_NORMAL, RawIoFileHandle,
    RawIoLoadRange, RawIoQueue,
};
#[cfg(all(target_vendor = "apple", not(miri)))]
pub(super) use objc::{
    MTL_PURGEABLE_STATE_EMPTY, MTL_PURGEABLE_STATE_KEEP_CURRENT, MTL_PURGEABLE_STATE_NON_VOLATILE,
    MTL_PURGEABLE_STATE_VOLATILE, MTL_RESOURCE_HAZARD_TRACKING_MODE_DEFAULT,
    MTL_RESOURCE_HAZARD_TRACKING_MODE_TRACKED, MTL_RESOURCE_HAZARD_TRACKING_MODE_UNTRACKED,
    MTL_RESOURCE_STORAGE_MODE_PRIVATE, MTL_RESOURCE_STORAGE_MODE_SHARED,
};
#[cfg(all(target_vendor = "apple", not(miri)))]
pub(super) use resources::{
    RawEvent, RawFlight, RawIndirectGraph, RawPipeline, RawSharedBuffer, RawSharedEvent, RawTiming,
};
