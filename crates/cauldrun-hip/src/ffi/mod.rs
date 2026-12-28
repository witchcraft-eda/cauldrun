//! Quarantined dynamic C ABI FFI loader for AMD HIP (`amdhip64`) and `hiprtc`.
//!
//! Zero build-time ROCm SDK or `hipcc` dependencies: at runtime on Windows (`LoadLibraryExW`
//! / `GetProcAddress`) and Linux (`dlopen` / `dlsym`), this module probes the installed HIP
//! runtime and `hiprtc` shared libraries. On macOS, Miri, unsupported OSes, or hosts without
//! HIP drivers, initialization cleanly returns `None` without panicking.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod abi;
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod buffer;
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod dl;
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod graph;
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod module;
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod stream;
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod symbols;

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use buffer::{RawDeviceBuffer, RawPinnedBuffer};
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use graph::{CapturedKernelMeta, RawGraph, RawGraphExec};
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use module::{RawFunction, RawModule};
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use stream::{RawEvent, RawStream};
#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
pub(crate) use symbols::HipSymbols;
