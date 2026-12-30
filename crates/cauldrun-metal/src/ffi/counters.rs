use super::objc::{
    AutoreleasePool, Id, MTL_COUNTER_ERROR_VALUE, MTL_COUNTER_SAMPLING_POINT_AT_DISPATCH_BOUNDARY,
    MTL_COUNTER_SAMPLING_POINT_AT_STAGE_BOUNDARY, MTL_DISPATCH_TYPE_CONCURRENT,
    MTL_DISPATCH_TYPE_SERIAL, MTL_RESOURCE_STORAGE_MODE_SHARED, NsRange, OwnedId, Sel, hot_sel,
    msg_id, msg_ptr, msg_usize, nsstring, nsstring_to_string, objc_getClass, objc_msgSend,
    objc_release, responds_to_selector, sel,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Number of concurrent `(start, end)` timestamp sample pairs retained in one shared
/// `MTLCounterSampleBuffer` (`64` pairs = `128` sample slots, tracked lock-free via `AtomicU64`).
const COUNTER_PAIR_SLOTS: usize = 64;
const COUNTER_SAMPLE_COUNT: usize = COUNTER_PAIR_SLOTS * 2;
/// Minimum calibration window (`1 ms`) before locking in the GPU-tick-to-nanosecond scale factor.
const MIN_LOCK_CALIBRATION_NS: u64 = 1_000_000;

/// Active hardware counter sampling mechanism supported by the Metal device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CounterSamplingMode {
    /// Device supports `MTLCounterSamplingPointAtDispatchBoundary`
    /// (`-[MTLComputeCommandEncoder sampleCountersInBuffer:atSampleIndex:withBarrier:]`).
    DispatchBoundary,
    /// Device supports `MTLCounterSamplingPointAtStageBoundary`
    /// (`MTLComputePassDescriptor.sampleBufferAttachments[0]`).
    StageBoundary,
}

/// Lock-free, zero-allocation pool of `MTLCounterSampleBuffer` timestamp sample pairs.
pub(crate) struct RawCounterPool {
    device: Id,
    sample_buffer: Id,
    mode: CounterSamplingMode,
    free_slots: AtomicU64,
    supports_sample_timestamps: bool,
    cal_instant0: Instant,
    cal_cpu0: u64,
    cal_gpu0: u64,
    cal_num: AtomicU64,
    cal_den: AtomicU64,
}

// SAFETY: `MTLDevice` and `MTLCounterSampleBuffer` are thread-safe in Apple Metal; slot ownership
// is partitioned exclusively via atomic bitmask operations on `free_slots`.
unsafe impl Send for RawCounterPool {}
unsafe impl Sync for RawCounterPool {}

impl Drop for RawCounterPool {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::push();

        // SAFETY: Both `sample_buffer` and `device` hold `+1` retained references owned by `self`.
        unsafe {
            objc_release(self.sample_buffer);
            objc_release(self.device);
        }
    }
}

impl RawCounterPool {
    /// Probe `device` for `MTLCommonCounterSetTimestamp` and compute counter sampling support.
    ///
    /// Returns `Some(Arc<Self>)` when timestamp counter sampling is supported and a shared
    /// `MTLCounterSampleBuffer` was created, or `None` so callers fall back cleanly to
    /// `GPUStartTime` / `GPUEndTime`.
    pub(crate) fn try_new(device: Id) -> Option<Arc<Self>> {
        let _pool = AutoreleasePool::push();
        let s = hot_sel();

        // SAFETY: Probes optional macOS 10.15+ / 11.0+ counter sampling selectors before sending.
        let (mode, timestamp_set) = unsafe {
            let sel_counter_sets = sel(b"counterSets\0");
            let sel_new_csb = sel(b"newCounterSampleBufferWithDescriptor:error:\0");
            let sel_supports_cs = sel(b"supportsCounterSampling:\0");

            if !responds_to_selector(device, sel_counter_sets)
                || !responds_to_selector(device, sel_new_csb)
                || !responds_to_selector(device, sel_supports_cs)
            {
                return None;
            }

            let fn_supports: unsafe extern "C" fn(Id, Sel, usize) -> i8 =
                std::mem::transmute(objc_msgSend as *const ());

            let supports_dispatch = fn_supports(
                device,
                sel_supports_cs,
                MTL_COUNTER_SAMPLING_POINT_AT_DISPATCH_BOUNDARY,
            ) != 0;
            let supports_stage = fn_supports(
                device,
                sel_supports_cs,
                MTL_COUNTER_SAMPLING_POINT_AT_STAGE_BOUNDARY,
            ) != 0;

            let mode = if supports_dispatch {
                CounterSamplingMode::DispatchBoundary
            } else if supports_stage && !s.compute_pass_desc_cls.is_null() {
                CounterSamplingMode::StageBoundary
            } else {
                return None;
            };

            let sets = msg_id(device, sel_counter_sets);
            if sets.is_null() {
                return None;
            }

            let count = msg_usize(sets, sel(b"count\0"));
            let sel_obj_at = sel(b"objectAtIndex:\0");
            let sel_name = sel(b"name\0");
            let fn_obj_at: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const ());

            let mut found: Id = std::ptr::null_mut();

            for i in 0..count {
                let set = fn_obj_at(sets, sel_obj_at, i);
                if set.is_null() {
                    continue;
                }

                let name_ns = msg_id(set, sel_name);
                if nsstring_to_string(name_ns) == "timestamp" {
                    found = set;
                    break;
                }
            }

            if found.is_null() {
                return None;
            }

            (mode, found)
        };

        // SAFETY: Constructs `MTLCounterSampleBufferDescriptor` and allocates a shared
        // `MTLCounterSampleBuffer` with `COUNTER_SAMPLE_COUNT` timestamp slots.
        let sample_buffer = unsafe {
            let desc_cls = objc_getClass(c"MTLCounterSampleBufferDescriptor".as_ptr());
            if desc_cls.is_null() {
                return None;
            }

            let allocd = msg_id(desc_cls, sel(b"alloc\0"));
            let desc = OwnedId(if allocd.is_null() {
                std::ptr::null_mut()
            } else {
                msg_id(allocd, sel(b"init\0"))
            });
            if desc.as_raw().is_null() {
                return None;
            }

            let fn_set_id: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_set_usize: unsafe extern "C" fn(Id, Sel, usize) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_new_csb: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());

            fn_set_id(desc.as_raw(), sel(b"setCounterSet:\0"), timestamp_set);
            fn_set_usize(
                desc.as_raw(),
                sel(b"setStorageMode:\0"),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            );
            fn_set_usize(
                desc.as_raw(),
                sel(b"setSampleCount:\0"),
                COUNTER_SAMPLE_COUNT,
            );

            if let Ok(label_ns) = nsstring("cauldrun.timestamps") {
                fn_set_id(desc.as_raw(), sel(b"setLabel:\0"), label_ns);
            }

            let mut err: Id = std::ptr::null_mut();
            let sb = fn_new_csb(
                device,
                sel(b"newCounterSampleBufferWithDescriptor:error:\0"),
                desc.as_raw(),
                &mut err,
            );
            if sb.is_null() {
                return None;
            }

            OwnedId(sb)
        };

        // SAFETY: Probes `sampleTimestamps:gpuTimestamp:` once and captures initial calibration
        // anchor, plus retains `device` so `RawCounterPool` may outlive any borrow safely.
        let (supports_sample_timestamps, cal_instant0, cal_cpu0, cal_gpu0, retained_device) = unsafe {
            let can_sample_ts = responds_to_selector(device, s.sample_timestamps);
            let mut cpu0 = 0u64;
            let mut gpu0 = 0u64;
            let t0 = Instant::now();

            if can_sample_ts {
                let fn_ts: unsafe extern "C" fn(Id, Sel, *mut u64, *mut u64) =
                    std::mem::transmute(objc_msgSend as *const ());
                fn_ts(device, s.sample_timestamps, &mut cpu0, &mut gpu0);
            }

            let retained_device = msg_id(device, s.retain);
            (can_sample_ts, t0, cpu0, gpu0, retained_device)
        };

        Some(Arc::new(Self {
            device: retained_device,
            sample_buffer: sample_buffer.into_raw(),
            mode,
            free_slots: AtomicU64::new(u64::MAX),
            supports_sample_timestamps,
            cal_instant0,
            cal_cpu0,
            cal_gpu0,
            cal_num: AtomicU64::new(0),
            cal_den: AtomicU64::new(0),
        }))
    }

    /// Lock-free, zero-allocation acquisition of one `(start, end)` counter sample pair.
    #[inline]
    pub(crate) fn try_acquire(self: &Arc<Self>) -> Option<CounterSampleLease> {
        let mut mask = self.free_slots.load(Ordering::Acquire);

        while mask != 0 {
            let slot = mask.trailing_zeros() as u8;
            let bit = 1u64 << slot;

            match self.free_slots.compare_exchange_weak(
                mask,
                mask & !bit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(CounterSampleLease {
                        pool: Arc::clone(self),
                        slot,
                    });
                }
                Err(observed) => mask = observed,
            }
        }

        None
    }

    /// Convert a raw GPU counter timestamp delta into nanoseconds using `sampleTimestamps:`
    /// calibration (fall back to 1:1 nanoseconds when `sampleTimestamps:` is unavailable).
    #[inline]
    fn ticks_to_ns(&self, delta_ticks: u64) -> u64 {
        let den = self.cal_den.load(Ordering::Acquire);
        if den != 0 {
            let num = self.cal_num.load(Ordering::Relaxed);
            return scale_ticks(delta_ticks, num, den);
        }

        if !self.supports_sample_timestamps {
            return delta_ticks.max(1);
        }

        let mut cpu1 = 0u64;
        let mut gpu1 = 0u64;

        // SAFETY: `self.device` is retained and verified to respond to `sampleTimestamps:gpuTimestamp:`.
        unsafe {
            let fn_ts: unsafe extern "C" fn(Id, Sel, *mut u64, *mut u64) =
                std::mem::transmute(objc_msgSend as *const ());
            fn_ts(
                self.device,
                hot_sel().sample_timestamps,
                &mut cpu1,
                &mut gpu1,
            );
        }

        let wall_ns = self.cal_instant0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let d_cpu = cpu1.saturating_sub(self.cal_cpu0);
        let d_gpu = gpu1.saturating_sub(self.cal_gpu0);

        if d_gpu == 0 {
            return delta_ticks.max(1);
        }

        // Prefer `wall_ns` if `d_cpu` ever reports non-nanosecond units; on macOS `d_cpu` is
        // nanoseconds, so when `d_cpu` agrees closely with `wall_ns`, use the jitter-free `d_cpu`.
        let num = if d_cpu > 0 && wall_ns > 0 {
            let hi = d_cpu.max(wall_ns);
            let lo = d_cpu.min(wall_ns);
            if hi <= lo.saturating_mul(2) {
                d_cpu
            } else {
                wall_ns
            }
        } else if wall_ns > 0 {
            wall_ns
        } else {
            d_cpu.max(1)
        };

        if num >= MIN_LOCK_CALIBRATION_NS {
            self.cal_num.store(num, Ordering::Relaxed);
            self.cal_den.store(d_gpu, Ordering::Release);
        }

        scale_ticks(delta_ticks, num, d_gpu)
    }
}

#[inline]
fn scale_ticks(delta_ticks: u64, num: u64, den: u64) -> u64 {
    if den == 0 || num == 0 {
        return delta_ticks.max(1);
    }

    let scaled =
        (u128::from(delta_ticks) * u128::from(num) + u128::from(den) / 2) / u128::from(den);
    scaled.clamp(1, u128::from(u64::MAX)) as u64
}

/// Exclusive RAII lease of one `(start, end)` timestamp pair in [`RawCounterPool`].
///
/// Automatically returns its bit slot to `pool.free_slots` on `Drop` without allocating.
pub(crate) struct CounterSampleLease {
    pool: Arc<RawCounterPool>,
    slot: u8,
}

impl CounterSampleLease {
    #[inline]
    fn start_index(&self) -> usize {
        (self.slot as usize) * 2
    }

    #[inline]
    fn end_index(&self) -> usize {
        (self.slot as usize) * 2 + 1
    }

    /// Create a compute command encoder on `cmd` configured to capture the start/end hardware
    /// timestamp samples for this lease (using either dispatch-boundary `sampleCountersInBuffer:`
    /// or stage-boundary `MTLComputePassDescriptor` attachment).
    ///
    /// # Safety
    /// Caller holds an active [`AutoreleasePool`] and supplies a valid uncommitted `MTLCommandBuffer`.
    pub(crate) unsafe fn create_compute_encoder(&self, cmd: Id, concurrent: bool) -> Id {
        let s = hot_sel();

        match self.pool.mode {
            CounterSamplingMode::StageBoundary => {
                // SAFETY: Allocates autoreleased `MTLComputePassDescriptor` inside caller's pool
                // and configures `sampleBufferAttachments[0]` with this lease's exclusive slots.
                unsafe {
                    let pass_desc = msg_id(s.compute_pass_desc_cls, s.compute_pass_descriptor);
                    if pass_desc.is_null() {
                        return std::ptr::null_mut();
                    }

                    let fn_set_usize: unsafe extern "C" fn(Id, Sel, usize) =
                        std::mem::transmute(objc_msgSend as *const ());
                    let fn_set_id: unsafe extern "C" fn(Id, Sel, Id) =
                        std::mem::transmute(objc_msgSend as *const ());
                    let fn_obj_at: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                        std::mem::transmute(objc_msgSend as *const ());
                    let fn_enc_desc: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                        std::mem::transmute(objc_msgSend as *const ());

                    let disp_type = if concurrent {
                        MTL_DISPATCH_TYPE_CONCURRENT
                    } else {
                        MTL_DISPATCH_TYPE_SERIAL
                    };
                    fn_set_usize(pass_desc, s.set_dispatch_type, disp_type);

                    let attachments = msg_id(pass_desc, s.sample_buffer_attachments);
                    if !attachments.is_null() {
                        let att0 = fn_obj_at(attachments, s.object_at_indexed_subscript, 0);
                        if !att0.is_null() {
                            fn_set_id(att0, s.set_sample_buffer, self.pool.sample_buffer);
                            fn_set_usize(
                                att0,
                                s.set_start_of_encoder_sample_index,
                                self.start_index(),
                            );
                            fn_set_usize(att0, s.set_end_of_encoder_sample_index, self.end_index());
                        }
                    }

                    fn_enc_desc(cmd, s.compute_encoder_with_descriptor, pass_desc)
                }
            }
            CounterSamplingMode::DispatchBoundary => {
                // SAFETY: Creates standard serial/concurrent compute encoder and records the
                // start hardware timestamp via `sampleCountersInBuffer:atSampleIndex:withBarrier:`.
                let enc = unsafe {
                    if concurrent && responds_to_selector(cmd, s.compute_encoder_with_dispatch_type)
                    {
                        let fn_enc: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                            std::mem::transmute(objc_msgSend as *const ());
                        fn_enc(
                            cmd,
                            s.compute_encoder_with_dispatch_type,
                            MTL_DISPATCH_TYPE_CONCURRENT,
                        )
                    } else {
                        msg_id(cmd, s.compute_encoder)
                    }
                };

                if !enc.is_null() {
                    // SAFETY: Verified `MTLCounterSamplingPointAtDispatchBoundary` support at init.
                    unsafe {
                        let fn_sample: unsafe extern "C" fn(Id, Sel, Id, usize, i8) =
                            std::mem::transmute(objc_msgSend as *const ());
                        fn_sample(
                            enc,
                            s.sample_counters_in_buffer,
                            self.pool.sample_buffer,
                            self.start_index(),
                            1,
                        );
                    }
                }

                enc
            }
        }
    }

    /// Record the closing dispatch-boundary timestamp sample (no-op for stage-boundary mode,
    /// where `endOfEncoderSampleIndex` samples automatically on `endEncoding`).
    ///
    /// # Safety
    /// Caller supplies the active `MTLComputeCommandEncoder` created by [`Self::create_compute_encoder`]
    /// prior to calling `endEncoding`.
    #[inline]
    pub(crate) unsafe fn finish_compute_encoder(&self, enc: Id) {
        if self.pool.mode == CounterSamplingMode::DispatchBoundary {
            let s = hot_sel();

            // SAFETY: Verified `MTLCounterSamplingPointAtDispatchBoundary` support at init.
            unsafe {
                let fn_sample: unsafe extern "C" fn(Id, Sel, Id, usize, i8) =
                    std::mem::transmute(objc_msgSend as *const ());
                fn_sample(
                    enc,
                    s.sample_counters_in_buffer,
                    self.pool.sample_buffer,
                    self.end_index(),
                    1,
                );
            }
        }
    }

    /// Resolve this lease's `(start, end)` timestamp samples after GPU command buffer completion
    /// via `-[MTLCounterSampleBuffer resolveCounterRange:]`, returning elapsed GPU nanoseconds.
    ///
    /// # Safety
    /// Caller holds an active [`AutoreleasePool`] and guarantees the command buffer that wrote
    /// this lease's sample indices has finished executing on the GPU.
    pub(crate) unsafe fn resolve_ns(&self) -> Option<u64> {
        let s = hot_sel();
        let range = NsRange {
            location: self.start_index(),
            length: 2,
        };

        // SAFETY: `resolveCounterRange:` returns an autoreleased `NSData*` containing two packed
        // `MTLCounterResultTimestamp` (`u64`) values.
        let (t0, t1) = unsafe {
            let fn_resolve: unsafe extern "C" fn(Id, Sel, NsRange) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let data = fn_resolve(self.pool.sample_buffer, s.resolve_counter_range, range);
            if data.is_null() {
                return None;
            }

            let byte_len = msg_usize(data, s.data_length);
            if byte_len < std::mem::size_of::<u64>() * 2 {
                return None;
            }

            let ptr = msg_ptr(data, s.data_bytes).cast::<u64>();
            if ptr.is_null() {
                return None;
            }

            (
                std::ptr::read_unaligned(ptr),
                std::ptr::read_unaligned(ptr.add(1)),
            )
        };

        if t0 == MTL_COUNTER_ERROR_VALUE || t1 == MTL_COUNTER_ERROR_VALUE || t1 <= t0 {
            return None;
        }

        Some(self.pool.ticks_to_ns(t1 - t0))
    }
}

impl Drop for CounterSampleLease {
    #[inline]
    fn drop(&mut self) {
        self.pool
            .free_slots
            .fetch_or(1u64 << self.slot, Ordering::Release);
    }
}
