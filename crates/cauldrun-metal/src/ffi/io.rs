//! Pure-Rust Objective-C FFI bindings to Apple Metal's `MTLIOCommandQueue` / `MTLIOCommandBuffer` /
//! `MTLIOFileHandle` direct NVMe-to-GPU DMA API (`macOS 13+` / Apple Silicon).
//!
//! Probes `MTLIOCommandQueueDescriptor` and `MTLDevice` IO selectors safely once via `OnceLock`
//! (`respondsToSelector:`) so older macOS versions or unsupported devices gracefully return
//! `false` / [`MetalError::Unavailable`] without throwing Objective-C exceptions.
#![deny(unsafe_op_in_unsafe_fn)]

use super::objc::{
    AutoreleasePool, Class, Id, OwnedId, Sel, file_url_for_path, msg_id, msg_void,
    nserror_description, nsstring, objc_getClass, objc_msgSend, objc_release, responds_to_selector,
    sel,
};
use super::resources::RawSharedBuffer;
use crate::MetalError;
use std::path::Path;
use std::sync::OnceLock;

/// `MTLIOPriorityHigh` (`0`).
pub(crate) const MTL_IO_PRIORITY_HIGH: isize = 0;

/// `MTLIOPriorityNormal` (`1`).
pub(crate) const MTL_IO_PRIORITY_NORMAL: isize = 1;

/// `MTLIOPriorityLow` (`2`).
pub(crate) const MTL_IO_PRIORITY_LOW: isize = 2;

/// `MTLIOCommandQueueTypeConcurrent` (`0`).
const MTL_IO_QUEUE_TYPE_CONCURRENT: isize = 0;

/// `MTLIOStatusPending` (`0`).
const MTL_IO_STATUS_PENDING: isize = 0;

/// `MTLIOStatusCancelled` (`1`).
const MTL_IO_STATUS_CANCELLED: isize = 1;

/// `MTLIOStatusError` (`2`).
const MTL_IO_STATUS_ERROR: isize = 2;

/// `MTLIOStatusComplete` (`3`).
const MTL_IO_STATUS_COMPLETE: isize = 3;

#[derive(Clone, Copy)]
struct IoSupport {
    supported: bool,
    use_new_file_handle_sel: bool,
}

struct IoSelectors {
    desc_cls: Class,
    alloc: Sel,
    init: Sel,
    set_priority: Sel,
    set_type: Sel,
    set_label: Sel,
    new_io_queue: Sel,
    new_io_file_handle: Sel,
    new_io_handle_legacy: Sel,
    command_buffer: Sel,
    load_buffer: Sel,
    commit: Sel,
    wait_until_completed: Sel,
    status: Sel,
    error: Sel,
}

// SAFETY: Objective-C `Class` and interned `SEL` pointers are process-wide immutable pointers.
unsafe impl Send for IoSelectors {}
unsafe impl Sync for IoSelectors {}

static IO_SELECTORS: OnceLock<IoSelectors> = OnceLock::new();
static IO_SUPPORT: OnceLock<IoSupport> = OnceLock::new();

#[inline]
fn io_sel() -> &'static IoSelectors {
    IO_SELECTORS.get_or_init(|| {
        // SAFETY: Every literal is a static NUL-terminated ASCII Objective-C class/selector name.
        unsafe {
            IoSelectors {
                desc_cls: objc_getClass(c"MTLIOCommandQueueDescriptor".as_ptr()),
                alloc: sel(b"alloc\0"),
                init: sel(b"init\0"),
                set_priority: sel(b"setPriority:\0"),
                set_type: sel(b"setType:\0"),
                set_label: sel(b"setLabel:\0"),
                new_io_queue: sel(b"newIOCommandQueueWithDescriptor:error:\0"),
                new_io_file_handle: sel(b"newIOFileHandleWithURL:error:\0"),
                new_io_handle_legacy: sel(b"newIOHandleWithURL:error:\0"),
                command_buffer: sel(b"commandBuffer\0"),
                load_buffer: sel(b"loadBuffer:offset:size:sourceHandle:sourceHandleOffset:\0"),
                commit: sel(b"commit\0"),
                wait_until_completed: sel(b"waitUntilCompleted\0"),
                status: sel(b"status\0"),
                error: sel(b"error\0"),
            }
        }
    })
}

#[inline]
fn probe_io_support(device: Id) -> IoSupport {
    *IO_SUPPORT.get_or_init(|| {
        let s = io_sel();
        if s.desc_cls.is_null() {
            return IoSupport {
                supported: false,
                use_new_file_handle_sel: false,
            };
        }

        // SAFETY: `device` is a live `id<MTLDevice>`; `respondsToSelector:` safely probes macOS
        // 13/14+ `MTLIOCommandQueue` selectors without throwing exceptions.
        unsafe {
            if !responds_to_selector(device, s.new_io_queue) {
                return IoSupport {
                    supported: false,
                    use_new_file_handle_sel: false,
                };
            }

            if responds_to_selector(device, s.new_io_file_handle) {
                IoSupport {
                    supported: true,
                    use_new_file_handle_sel: true,
                }
            } else if responds_to_selector(device, s.new_io_handle_legacy) {
                IoSupport {
                    supported: true,
                    use_new_file_handle_sel: false,
                }
            } else {
                IoSupport {
                    supported: false,
                    use_new_file_handle_sel: false,
                }
            }
        }
    })
}

/// Probe once whether `device` supports Apple's `MTLIOCommandQueue` direct NVMe-to-Metal DMA API.
#[inline]
pub(super) fn supports_io_command_queue(device: Id) -> bool {
    probe_io_support(device).supported
}

/// Raw load-range descriptor validated prior to FFI encoding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawIoLoadRange {
    pub(crate) file_offset: usize,
    pub(crate) dst_offset: usize,
    pub(crate) byte_len: usize,
}

/// Retained `id<MTLIOFileHandle>` handle pointing to a raw file on disk for direct DMA reads.
pub(crate) struct RawIoFileHandle {
    raw: Id,
}

// SAFETY: `MTLIOFileHandle` is documented `NS_SWIFT_SENDABLE` and safe for concurrent read loads
// across threads and `MTLIOCommandQueue` command buffers.
unsafe impl Send for RawIoFileHandle {}
unsafe impl Sync for RawIoFileHandle {}

impl Drop for RawIoFileHandle {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: Releases the `+1` retained `id<MTLIOFileHandle>`.
        unsafe { objc_release(self.raw) };
    }
}

/// Retained `id<MTLIOCommandQueue>` scheduling direct NVMe-to-`MTLBuffer` DMA command buffers.
pub(crate) struct RawIoQueue {
    raw: Id,
}

// SAFETY: `MTLIOCommandQueue` is documented `NS_SWIFT_SENDABLE` and thread-safe in Apple Metal.
unsafe impl Send for RawIoQueue {}
unsafe impl Sync for RawIoQueue {}

impl Drop for RawIoQueue {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();
        // SAFETY: Releases the `+1` retained `id<MTLIOCommandQueue>`.
        unsafe { objc_release(self.raw) };
    }
}

/// Create a new `+1` retained `MTLIOCommandQueue` on `device` with `raw_priority`.
pub(super) fn create_io_queue(device: Id, raw_priority: isize) -> Result<RawIoQueue, MetalError> {
    let support = probe_io_support(device);
    if !support.supported {
        return Err(MetalError::Unavailable);
    }

    let _pool = AutoreleasePool::push();
    let s = io_sel();

    // SAFETY: Allocates and initializes an `MTLIOCommandQueueDescriptor`, configures priority and
    // concurrent queue type, and calls `-[MTLDevice newIOCommandQueueWithDescriptor:error:]`.
    unsafe {
        let allocd = msg_id(s.desc_cls, s.alloc);
        if allocd.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "MTLIOCommandQueueDescriptor alloc returned null".into(),
            });
        }

        let desc_raw = msg_id(allocd, s.init);
        if desc_raw.is_null() {
            return Err(MetalError::ExecutionFailed {
                message: "MTLIOCommandQueueDescriptor init returned null".into(),
            });
        }
        let desc = OwnedId(desc_raw);

        let fn_set_isize: unsafe extern "C" fn(Id, Sel, isize) =
            std::mem::transmute(objc_msgSend as *const ());
        fn_set_isize(desc.as_raw(), s.set_priority, raw_priority);
        fn_set_isize(desc.as_raw(), s.set_type, MTL_IO_QUEUE_TYPE_CONCURRENT);

        let mut err: Id = std::ptr::null_mut();
        let fn_new_queue: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let queue = fn_new_queue(device, s.new_io_queue, desc.as_raw(), &mut err);

        if queue.is_null() {
            let message = nserror_description(err);
            return Err(MetalError::ExecutionFailed { message });
        }

        if responds_to_selector(queue, s.set_label)
            && let Ok(ns) = nsstring("cauldrun.metal.io")
        {
            let fn_set_label: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc_msgSend as *const ());
            fn_set_label(queue, s.set_label, ns);
        }

        Ok(RawIoQueue { raw: queue })
    }
}

/// Open a `+1` retained `MTLIOFileHandle` for `path` on `device`.
pub(super) fn open_io_file(device: Id, path: &Path) -> Result<RawIoFileHandle, MetalError> {
    let support = probe_io_support(device);
    if !support.supported {
        return Err(MetalError::Unavailable);
    }

    let _pool = AutoreleasePool::push();
    let s = io_sel();

    // SAFETY: Builds an autoreleased `NSURL` within `_pool` and invokes Apple's
    // `newIOFileHandleWithURL:error:` (macOS 14+) or `newIOHandleWithURL:error:` (macOS 13).
    unsafe {
        let url = file_url_for_path(path)?;
        let open_sel = if support.use_new_file_handle_sel {
            s.new_io_file_handle
        } else {
            s.new_io_handle_legacy
        };

        let mut err: Id = std::ptr::null_mut();
        let fn_open: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let handle = fn_open(device, open_sel, url, &mut err);

        if handle.is_null() {
            let message = nserror_description(err);
            return Err(MetalError::ExecutionFailed { message });
        }

        Ok(RawIoFileHandle { raw: handle })
    }
}

#[inline]
unsafe fn io_cmd_status(cmd: Id) -> isize {
    // SAFETY: `-[MTLIOCommandBuffer status]` returns `MTLIOStatus` (`NSInteger` = `isize`).
    let f: unsafe extern "C" fn(Id, Sel) -> isize =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(cmd, io_sel().status) }
}

/// Wait for a committed `MTLIOCommandBuffer`, cooperatively yielding CPU tasks if inside a
/// `WorkScheduler` parallel scope and guaranteeing completion even on unwind.
#[inline]
unsafe fn wait_io_command_buffer_cooperative(cmd: Id) {
    struct WaitIoOnDrop(Id);

    impl Drop for WaitIoOnDrop {
        fn drop(&mut self) {
            // SAFETY: `self.0` was committed; waiting before returning ensures DMA writes finish
            // before caller borrows end.
            unsafe { msg_void(self.0, io_sel().wait_until_completed) };
        }
    }

    let _wait = WaitIoOnDrop(cmd);
    if cauldrun_core::accelerator::device_scheduler().in_parallel_scope() {
        while unsafe { io_cmd_status(cmd) } == MTL_IO_STATUS_PENDING {
            if !cauldrun_core::accelerator::device_scheduler().try_yield() {
                break;
            }
        }
    }
}

impl RawIoQueue {
    /// Encode all `ranges` into a single `MTLIOCommandBuffer`, commit, and wait for DMA
    /// completion into `dst` with zero CPU bounce copies.
    pub(crate) fn load_ranges_into_buffer(
        &self,
        file: &RawIoFileHandle,
        dst: &mut RawSharedBuffer,
        ranges: &[RawIoLoadRange],
    ) -> Result<(), MetalError> {
        if ranges.is_empty() {
            return Ok(());
        }

        let _pool = AutoreleasePool::push();
        let s = io_sel();

        // SAFETY: `self.raw` is a live `MTLIOCommandQueue`, `file.raw` is a live
        // `MTLIOFileHandle`, `dst.raw` is exclusively borrowed (`&mut RawSharedBuffer`), and
        // caller pre-validated every `(file_offset, dst_offset, byte_len)` range.
        unsafe {
            let cmd = msg_id(self.raw, s.command_buffer);
            if cmd.is_null() {
                return Err(MetalError::ExecutionFailed {
                    message: "MTLIOCommandQueue::commandBuffer returned null".into(),
                });
            }

            let fn_load: unsafe extern "C" fn(Id, Sel, Id, usize, usize, Id, usize) =
                std::mem::transmute(objc_msgSend as *const ());

            for range in ranges {
                if range.byte_len == 0 {
                    continue;
                }

                fn_load(
                    cmd,
                    s.load_buffer,
                    dst.raw,
                    range.dst_offset,
                    range.byte_len,
                    file.raw,
                    range.file_offset,
                );
            }

            msg_void(cmd, s.commit);
            wait_io_command_buffer_cooperative(cmd);

            let status = io_cmd_status(cmd);
            match status {
                MTL_IO_STATUS_COMPLETE => Ok(()),
                MTL_IO_STATUS_ERROR => {
                    let message = nserror_description(msg_id(cmd, s.error));
                    Err(MetalError::ExecutionFailed { message })
                }
                MTL_IO_STATUS_CANCELLED => Err(MetalError::ExecutionFailed {
                    message: "MTLIOCommandBuffer was cancelled".into(),
                }),
                other => Err(MetalError::ExecutionFailed {
                    message: format!("MTLIOCommandBuffer ended with unexpected status {other}"),
                }),
            }
        }
    }
}
