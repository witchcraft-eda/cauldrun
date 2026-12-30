//! Zero-allocation live hardware-counter Roofline profiler ([`RooflineRecorder`],
//! [`RooflineSample`], [`RooflineConfig`], [`RooflineBound`], and [`RooflineReport`]).
//!
//! Tracks floating-point operations, bytes moved, execution duration, hardware unit,
//! `HardwareArbiter` stall latency, and `Sme2Governor` permit wait latency inside a
//! fixed-capacity pre-allocated ring buffer with **zero heap allocations** on the hot recording
//! path. Produces live achieved GFLOP/s, GB/s, arithmetic intensity (FLOP/byte), ridge points,
//! roofline efficiency percentages, structured JSON summaries, and Perfetto / `chrome://tracing`
//! Chrome Trace exports.
#![forbid(unsafe_code)]

use crate::topology::HardwareTopology;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Default ring-buffer capacity (`1024` samples) for [`RooflineRecorder::new`].
pub const DEFAULT_ROOFLINE_CAPACITY: usize = 1024;

/// Hardware execution unit executing a profiled kernel sample.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HardwareUnit {
    /// Scalar CPU ALU / FPU pipeline.
    CpuScalar,
    /// Vector CPU SIMD unit (NEON, SVE, AVX2).
    #[default]
    CpuSimd,
    /// Wide x86 AVX-512 SIMD unit.
    CpuAvx512,
    /// Dedicated ARM SME2 / AMX matrix coprocessor.
    CpuSme2,
    /// Integrated or discrete GPU compute engine (Metal / HIP).
    Gpu,
}

impl HardwareUnit {
    /// Stable lowercase identifier for JSON and Chrome Trace reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuScalar => "cpu_scalar",
            Self::CpuSimd => "cpu_simd",
            Self::CpuAvx512 => "cpu_avx512",
            Self::CpuSme2 => "cpu_sme2",
            Self::Gpu => "gpu",
        }
    }
}

/// Roofline bottleneck classification for a kernel sample or aggregated kernel summary.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RooflineBound {
    /// Arithmetic intensity meets or exceeds the hardware ridge point (compute-ceiling bound).
    ComputeBound,
    /// Arithmetic intensity lies below the hardware ridge point (memory-bandwidth bound).
    BandwidthBound,
    /// Execution is dominated by arbiter stalls, SME2 permit contention, or tiny launch latency.
    LatencyOrStallBound,
}

impl RooflineBound {
    /// Stable lowercase identifier for JSON and Chrome Trace exports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ComputeBound => "compute_bound",
            Self::BandwidthBound => "bandwidth_bound",
            Self::LatencyOrStallBound => "latency_or_stall_bound",
        }
    }
}

/// Hardware roofline ceiling configuration (peak compute GFLOP/s and STREAM memory bandwidth GB/s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RooflineConfig {
    /// Host CPU scalar/vector SIMD peak compute ceiling in GFLOP/s (`> 0.0`).
    pub cpu_peak_gflops: f64,
    /// Host matrix / wide-SIMD (`SME2` or `AVX-512`) peak compute ceiling in GFLOP/s
    /// (`0.0` falls back to `cpu_peak_gflops`).
    pub sme2_avx512_peak_gflops: f64,
    /// Optional GPU compute peak ceiling in GFLOP/s (`0.0` falls back to `sme2_avx512_peak_gflops`).
    pub gpu_peak_gflops: f64,
    /// Measured STREAM triad memory bandwidth ceiling in GB/s (`> 0.0`).
    pub memory_bandwidth_gbps: f64,
    /// Minimum fraction of `elapsed_ns` spent in `arbiter_stall_ns + sme2_wait_ns` that classifies
    /// a sample as [`RooflineBound::LatencyOrStallBound`] (default `0.25`).
    pub stall_fraction_threshold: f64,
    /// Efficiency floor (`%` of roofline ceiling) below which short `< 5 µs` dispatches classify
    /// as [`RooflineBound::LatencyOrStallBound`] (default `15.0`).
    pub latency_efficiency_floor_pct: f64,
}

impl Default for RooflineConfig {
    fn default() -> Self {
        Self::for_host_defaults()
    }
}

impl RooflineConfig {
    /// Construct a [`RooflineConfig`] from explicit host compute and STREAM bandwidth ceilings.
    pub fn new(
        cpu_peak_gflops: f64,
        sme2_avx512_peak_gflops: f64,
        memory_bandwidth_gbps: f64,
    ) -> Self {
        let cpu = sanitize_positive(cpu_peak_gflops, 64.0);
        let wide = if sme2_avx512_peak_gflops.is_finite() && sme2_avx512_peak_gflops > 0.0 {
            sme2_avx512_peak_gflops
        } else {
            cpu
        };

        Self {
            cpu_peak_gflops: cpu,
            sme2_avx512_peak_gflops: wide,
            gpu_peak_gflops: 0.0,
            memory_bandwidth_gbps: sanitize_positive(memory_bandwidth_gbps, 50.0),
            stall_fraction_threshold: 0.25,
            latency_efficiency_floor_pct: 15.0,
        }
    }

    /// Derive a baseline [`RooflineConfig`] from live [`HardwareTopology::detect`].
    pub fn for_host_defaults() -> Self {
        let topo = HardwareTopology::detect();
        let fast = topo.fast_cores.max(1) as f64;
        let cpu_peak_gflops = fast * 32.0;
        let sme2_avx512_peak_gflops = if topo.has_sme2 {
            fast * 256.0
        } else {
            cpu_peak_gflops
        };
        let memory_bandwidth_gbps = if cfg!(target_vendor = "apple") {
            150.0
        } else {
            80.0
        };

        Self::new(
            cpu_peak_gflops,
            sme2_avx512_peak_gflops,
            memory_bandwidth_gbps,
        )
    }

    /// Derive a calibrated [`RooflineConfig`] directly from an empirically measured
    /// [`cauldrun_core::HardwareWisdom`] profile.
    pub fn from_wisdom(wisdom: &cauldrun_core::HardwareWisdom) -> Self {
        Self::new(
            wisdom.simd_peak_gflops,
            wisdom.matrix_peak_gflops,
            wisdom.stream_triad_gbps,
        )
    }

    /// Attach a GPU compute peak ceiling in GFLOP/s.
    #[must_use]
    #[inline]
    pub fn with_gpu_peak_gflops(mut self, gpu_peak_gflops: f64) -> Self {
        self.gpu_peak_gflops = if gpu_peak_gflops.is_finite() && gpu_peak_gflops > 0.0 {
            gpu_peak_gflops
        } else {
            0.0
        };
        self
    }

    /// Override the stall fraction threshold (`0.0..=1.0`) for [`RooflineBound::LatencyOrStallBound`].
    #[must_use]
    #[inline]
    pub fn with_stall_fraction_threshold(mut self, threshold: f64) -> Self {
        if threshold.is_finite() {
            self.stall_fraction_threshold = threshold.clamp(0.01, 1.0);
        }
        self
    }

    /// Effective compute ceiling in GFLOP/s for `unit`.
    #[inline]
    pub fn peak_gflops_for(&self, unit: HardwareUnit) -> f64 {
        let cpu = sanitize_positive(self.cpu_peak_gflops, 1.0);
        let wide = if self.sme2_avx512_peak_gflops.is_finite() && self.sme2_avx512_peak_gflops > 0.0
        {
            self.sme2_avx512_peak_gflops
        } else {
            cpu
        };

        match unit {
            HardwareUnit::CpuScalar => (cpu * 0.25).max(1.0),
            HardwareUnit::CpuSimd => cpu,
            HardwareUnit::CpuAvx512 | HardwareUnit::CpuSme2 => wide,
            HardwareUnit::Gpu => {
                if self.gpu_peak_gflops.is_finite() && self.gpu_peak_gflops > 0.0 {
                    self.gpu_peak_gflops
                } else {
                    wide
                }
            }
        }
    }

    /// Hardware roofline ridge point (`peak_gflops / memory_bandwidth_gbps`) in FLOP/byte for `unit`.
    #[inline]
    pub fn ridge_point(&self, unit: HardwareUnit) -> f64 {
        let bw = sanitize_positive(self.memory_bandwidth_gbps, 1.0);
        self.peak_gflops_for(unit) / bw
    }

    /// Theoretical roofline ceiling in GFLOP/s at `arithmetic_intensity` (FLOP/byte) for `unit`.
    #[inline]
    pub fn roofline_ceiling_gflops(&self, unit: HardwareUnit, arithmetic_intensity: f64) -> f64 {
        let peak = self.peak_gflops_for(unit);
        let bw = sanitize_positive(self.memory_bandwidth_gbps, 1.0);

        if !arithmetic_intensity.is_finite() {
            return peak;
        }

        let mem_bound = arithmetic_intensity.max(0.0) * bw;
        peak.min(mem_bound)
    }
}

/// One hardware-counter roofline kernel execution sample (plain `Copy`, zero heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RooflineSample {
    /// Static kernel identifier (e.g. `"dgemm_panel_sme2"`, `"spmv_csr_f64"`).
    pub kernel_name: &'static str,
    /// Floating-point operations executed by this sample.
    pub flops: u64,
    /// Total memory traffic (bytes read + written) moved by this sample.
    pub bytes_moved: u64,
    /// Total wall-clock or hardware execution duration in nanoseconds.
    pub elapsed_ns: u64,
    /// Hardware unit on which this kernel executed.
    pub hardware_unit: HardwareUnit,
    /// Time spent stalled waiting on [`crate::HardwareArbiter`] yield/slicing in nanoseconds.
    pub arbiter_stall_ns: u64,
    /// Time spent waiting for an [`crate::Sme2Governor`] matrix permit in nanoseconds.
    pub sme2_wait_ns: u64,
    /// Monotonic start timestamp in nanoseconds relative to the recorder epoch (`0` = auto-fill).
    pub timestamp_ns: u64,
}

impl RooflineSample {
    const EMPTY: Self = Self {
        kernel_name: "",
        flops: 0,
        bytes_moved: 0,
        elapsed_ns: 0,
        hardware_unit: HardwareUnit::CpuSimd,
        arbiter_stall_ns: 0,
        sme2_wait_ns: 0,
        timestamp_ns: 0,
    };

    /// Construct a [`RooflineSample`] with zero stall counters and auto-filled timestamp.
    #[inline]
    pub const fn new(
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
        elapsed_ns: u64,
        hardware_unit: HardwareUnit,
    ) -> Self {
        Self {
            kernel_name,
            flops,
            bytes_moved,
            elapsed_ns,
            hardware_unit,
            arbiter_stall_ns: 0,
            sme2_wait_ns: 0,
            timestamp_ns: 0,
        }
    }

    /// Construct a [`HardwareUnit::Gpu`] [`RooflineSample`] from a backend-neutral
    /// [`cauldrun_core::ComputeDispatchReceipt`].
    ///
    /// Prefers hardware GPU counter timestamps (`receipt.gpu_hardware_ns`, then
    /// `receipt.hardware_gpu_elapsed_ns()`) and falls back to
    /// `receipt.effective_elapsed_us().saturating_mul(1_000)` when hardware counters are absent.
    #[inline]
    pub fn from_gpu_receipt(
        kernel_name: &'static str,
        flops: u64,
        bytes: u64,
        receipt: &cauldrun_core::ComputeDispatchReceipt,
        arbiter_stall_ns: u64,
    ) -> Self {
        let elapsed_ns = receipt
            .gpu_hardware_ns
            .filter(|&ns| ns > 0)
            .or_else(|| receipt.hardware_gpu_elapsed_ns())
            .unwrap_or_else(|| receipt.effective_elapsed_us().saturating_mul(1_000));

        Self {
            kernel_name,
            flops,
            bytes_moved: bytes,
            elapsed_ns,
            hardware_unit: HardwareUnit::Gpu,
            arbiter_stall_ns,
            sme2_wait_ns: 0,
            timestamp_ns: 0,
        }
    }

    /// Attach `arbiter_stall_ns` and `sme2_wait_ns` contention timings to this sample.
    #[must_use]
    #[inline]
    pub const fn with_stalls(mut self, arbiter_stall_ns: u64, sme2_wait_ns: u64) -> Self {
        self.arbiter_stall_ns = arbiter_stall_ns;
        self.sme2_wait_ns = sme2_wait_ns;
        self
    }

    /// Attach an explicit monotonic start timestamp in nanoseconds.
    #[must_use]
    #[inline]
    pub const fn with_timestamp_ns(mut self, timestamp_ns: u64) -> Self {
        self.timestamp_ns = timestamp_ns;
        self
    }

    /// Achieved compute throughput in GFLOP/s (`flops / elapsed_ns`).
    #[inline]
    pub fn achieved_gflops(&self) -> f64 {
        if self.elapsed_ns == 0 {
            return 0.0;
        }

        (self.flops as f64) / (self.elapsed_ns as f64)
    }

    /// Achieved memory bandwidth in GB/s (`bytes_moved / elapsed_ns`).
    #[inline]
    pub fn achieved_gbps(&self) -> f64 {
        if self.elapsed_ns == 0 {
            return 0.0;
        }

        (self.bytes_moved as f64) / (self.elapsed_ns as f64)
    }

    /// Arithmetic intensity in FLOP/byte (`flops / bytes_moved`; `0.0` if both are zero,
    /// `f64::INFINITY` if `flops > 0` and `bytes_moved == 0`).
    #[inline]
    pub fn arithmetic_intensity(&self) -> f64 {
        if self.bytes_moved == 0 {
            if self.flops == 0 { 0.0 } else { f64::INFINITY }
        } else {
            (self.flops as f64) / (self.bytes_moved as f64)
        }
    }

    /// Combined arbiter stall and SME2 permit wait duration in nanoseconds.
    #[inline]
    pub const fn total_stall_ns(&self) -> u64 {
        self.arbiter_stall_ns.saturating_add(self.sme2_wait_ns)
    }

    /// Achieved percentage of the theoretical roofline ceiling (`0.0..`).
    #[inline]
    pub fn efficiency_pct(&self, config: &RooflineConfig) -> f64 {
        if self.elapsed_ns == 0 {
            return 0.0;
        }

        if self.flops == 0 && self.bytes_moved > 0 {
            let bw = sanitize_positive(config.memory_bandwidth_gbps, 1.0);
            return (self.achieved_gbps() / bw) * 100.0;
        }

        let ai = self.arithmetic_intensity();
        let ceiling = config.roofline_ceiling_gflops(self.hardware_unit, ai);
        if ceiling <= 0.0 || !ceiling.is_finite() {
            return 0.0;
        }

        (self.achieved_gflops() / ceiling) * 100.0
    }

    /// Classify this sample against `config` into [`RooflineBound`].
    #[inline]
    pub fn classify(&self, config: &RooflineConfig) -> RooflineBound {
        if self.elapsed_ns == 0 || (self.flops == 0 && self.bytes_moved == 0) {
            return RooflineBound::LatencyOrStallBound;
        }

        let stall_fraction = (self.total_stall_ns() as f64) / (self.elapsed_ns as f64);
        if stall_fraction >= config.stall_fraction_threshold {
            return RooflineBound::LatencyOrStallBound;
        }

        let eff = self.efficiency_pct(config);
        if self.elapsed_ns < 5_000 && eff < config.latency_efficiency_floor_pct {
            return RooflineBound::LatencyOrStallBound;
        }

        let ai = self.arithmetic_intensity();
        let ridge = config.ridge_point(self.hardware_unit);

        if ai >= ridge {
            RooflineBound::ComputeBound
        } else {
            RooflineBound::BandwidthBound
        }
    }
}

struct RingInner {
    config: RooflineConfig,
    slots: Box<[RooflineSample]>,
    mask: usize,
    write_count: u64,
}

/// Zero-allocation fixed-capacity ring buffer recording live [`RooflineSample`] telemetry across
/// concurrent CPU, SME2, and GPU kernel executions.
pub struct RooflineRecorder {
    epoch: Instant,
    ring: Mutex<RingInner>,
}

static GLOBAL_ROOFLINE: OnceLock<RooflineRecorder> = OnceLock::new();

impl std::fmt::Debug for RooflineRecorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("RooflineRecorder")
            .field("capacity", &guard.slots.len())
            .field("total_recorded", &guard.write_count)
            .field("config", &guard.config)
            .finish()
    }
}

impl RooflineRecorder {
    /// Return the process-wide shared [`RooflineRecorder`] initialized with
    /// [`RooflineConfig::for_host_defaults`].
    #[inline]
    pub fn global() -> &'static Self {
        GLOBAL_ROOFLINE.get_or_init(|| Self::new(RooflineConfig::for_host_defaults()))
    }

    /// Create a [`RooflineRecorder`] with [`DEFAULT_ROOFLINE_CAPACITY`] (`1024`) pre-allocated slots.
    pub fn new(config: RooflineConfig) -> Self {
        Self::with_capacity(config, DEFAULT_ROOFLINE_CAPACITY)
    }

    /// Create a [`RooflineRecorder`] whose ring capacity is rounded up to the next power of two
    /// (`>= 16`) and pre-allocated once up front.
    pub fn with_capacity(config: RooflineConfig, min_capacity: usize) -> Self {
        let cap = min_capacity.max(16).next_power_of_two();
        let slots = vec![RooflineSample::EMPTY; cap].into_boxed_slice();

        Self {
            epoch: Instant::now(),
            ring: Mutex::new(RingInner {
                config,
                slots,
                mask: cap - 1,
                write_count: 0,
            }),
        }
    }

    /// Return the active [`RooflineConfig`].
    pub fn config(&self) -> RooflineConfig {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).config
    }

    /// Update the [`RooflineConfig`] used for subsequent [`Self::report`] evaluations.
    pub fn set_config(&self, config: RooflineConfig) {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).config = config;
    }

    /// Ring-buffer slot capacity.
    pub fn capacity(&self) -> usize {
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .len()
    }

    /// Number of valid buffered samples currently retained in the ring (`<= capacity()`).
    pub fn len(&self) -> usize {
        let guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        (guard.write_count as usize).min(guard.slots.len())
    }

    /// Return `true` when no samples have been recorded since construction or [`Self::clear`].
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total number of samples recorded since construction or [`Self::clear`].
    pub fn total_recorded(&self) -> u64 {
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_count
    }

    /// Number of oldest samples overwritten because the ring buffer wrapped.
    pub fn dropped_samples(&self) -> u64 {
        let guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        guard.write_count.saturating_sub(guard.slots.len() as u64)
    }

    /// Record `sample` into the ring buffer with **zero heap allocations**.
    ///
    /// When `sample.timestamp_ns == 0`, fills a monotonic start timestamp derived from the
    /// recorder epoch minus `sample.elapsed_ns`.
    #[inline]
    pub fn record(&self, mut sample: RooflineSample) {
        if sample.timestamp_ns == 0 {
            let now_ns = self.epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            sample.timestamp_ns = now_ns.saturating_sub(sample.elapsed_ns);
        }

        let mut guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let idx = (guard.write_count as usize) & guard.mask;
        guard.slots[idx] = sample;
        guard.write_count = guard.write_count.wrapping_add(1);
    }

    /// Record a [`HardwareUnit::Gpu`] kernel execution directly from a
    /// [`cauldrun_core::ComputeDispatchReceipt`] with **zero heap allocations**.
    ///
    /// Prefers `receipt.gpu_hardware_ns` when present and falls back to
    /// `receipt.effective_elapsed_us() * 1_000`.
    #[inline]
    pub fn record_gpu_receipt(
        &self,
        kernel_name: &'static str,
        flops: u64,
        bytes: u64,
        receipt: &cauldrun_core::ComputeDispatchReceipt,
        arbiter_stall_ns: u64,
    ) {
        self.record(RooflineSample::from_gpu_receipt(
            kernel_name,
            flops,
            bytes,
            receipt,
            arbiter_stall_ns,
        ));
    }

    /// Begin a zero-allocation RAII timed [`RooflineScope`] that automatically records a
    /// [`RooflineSample`] into `self` on `Drop`.
    #[inline]
    pub fn begin_scope(
        &self,
        kernel_name: &'static str,
        flops: u64,
        bytes_moved: u64,
        hardware_unit: HardwareUnit,
    ) -> RooflineScope<'_> {
        let start_ns = self.epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        RooflineScope {
            recorder: self,
            kernel_name,
            flops,
            bytes_moved,
            hardware_unit,
            arbiter_stall_ns: 0,
            sme2_wait_ns: 0,
            start_ns,
            started: Instant::now(),
        }
    }

    /// Discard all buffered samples and reset counters without reallocating the ring buffer.
    pub fn clear(&self) {
        let mut guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        guard.write_count = 0;
    }

    /// Copy all currently buffered samples in chronological insertion order.
    pub fn snapshot(&self) -> Vec<RooflineSample> {
        let guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        snapshot_locked(&guard)
    }

    /// Build a live [`RooflineReport`] analyzing all currently buffered samples against the
    /// active [`RooflineConfig`].
    pub fn report(&self) -> RooflineReport {
        let (config, total_recorded, samples) = {
            let guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            (guard.config, guard.write_count, snapshot_locked(&guard))
        };

        RooflineReport::from_samples(config, total_recorded, &samples)
    }
}

fn snapshot_locked(guard: &RingInner) -> Vec<RooflineSample> {
    let cap = guard.slots.len();
    let total = guard.write_count as usize;
    let count = total.min(cap);
    let mut out = Vec::with_capacity(count);

    if count == 0 {
        return out;
    }

    let start = if total <= cap { 0 } else { total & guard.mask };
    for offset in 0..count {
        out.push(guard.slots[(start + offset) & guard.mask]);
    }

    out
}

/// Zero-allocation RAII timer recording one [`RooflineSample`] into a [`RooflineRecorder`] on drop.
pub struct RooflineScope<'a> {
    recorder: &'a RooflineRecorder,
    kernel_name: &'static str,
    flops: u64,
    bytes_moved: u64,
    hardware_unit: HardwareUnit,
    arbiter_stall_ns: u64,
    sme2_wait_ns: u64,
    start_ns: u64,
    started: Instant,
}

impl RooflineScope<'_> {
    /// Accumulate arbiter yield/slice stall nanoseconds observed during this kernel scope.
    #[inline]
    pub fn add_arbiter_stall_ns(&mut self, stall_ns: u64) {
        self.arbiter_stall_ns = self.arbiter_stall_ns.saturating_add(stall_ns);
    }

    /// Accumulate `Sme2Governor` permit wait nanoseconds observed during this kernel scope.
    #[inline]
    pub fn add_sme2_wait_ns(&mut self, wait_ns: u64) {
        self.sme2_wait_ns = self.sme2_wait_ns.saturating_add(wait_ns);
    }
}

impl Drop for RooflineScope<'_> {
    #[inline]
    fn drop(&mut self) {
        let elapsed_ns = self.started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.recorder.record(RooflineSample {
            kernel_name: self.kernel_name,
            flops: self.flops,
            bytes_moved: self.bytes_moved,
            elapsed_ns: elapsed_ns.max(1),
            hardware_unit: self.hardware_unit,
            arbiter_stall_ns: self.arbiter_stall_ns,
            sme2_wait_ns: self.sme2_wait_ns,
            timestamp_ns: self.start_ns,
        });
    }
}

/// Evaluated roofline metrics for a single [`RooflineSample`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RooflineSampleMetrics {
    /// Underlying raw hardware-counter sample.
    pub sample: RooflineSample,
    /// Achieved compute throughput in GFLOP/s.
    pub achieved_gflops: f64,
    /// Achieved memory bandwidth in GB/s.
    pub achieved_gbps: f64,
    /// Arithmetic intensity in FLOP/byte.
    pub arithmetic_intensity: f64,
    /// Ridge point for `sample.hardware_unit` in FLOP/byte.
    pub ridge_point: f64,
    /// Percentage of the theoretical roofline ceiling achieved (`0.0..`).
    pub efficiency_pct: f64,
    /// Bottleneck classification.
    pub bound: RooflineBound,
}

/// Per-`(kernel_name, hardware_unit)` aggregated roofline summary inside [`RooflineReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct RooflineKernelSummary {
    /// Kernel identifier.
    pub kernel_name: &'static str,
    /// Hardware unit on which these samples ran.
    pub hardware_unit: HardwareUnit,
    /// Number of samples aggregated into this summary.
    pub sample_count: usize,
    /// Total floating-point operations across all samples of this kernel.
    pub total_flops: u64,
    /// Total memory bytes moved across all samples of this kernel.
    pub total_bytes_moved: u64,
    /// Total elapsed execution time in nanoseconds.
    pub total_elapsed_ns: u64,
    /// Total arbiter stall time in nanoseconds.
    pub total_arbiter_stall_ns: u64,
    /// Total SME2 permit wait time in nanoseconds.
    pub total_sme2_wait_ns: u64,
    /// Aggregate achieved compute throughput in GFLOP/s.
    pub achieved_gflops: f64,
    /// Aggregate achieved memory bandwidth in GB/s.
    pub achieved_gbps: f64,
    /// Aggregate arithmetic intensity in FLOP/byte.
    pub arithmetic_intensity: f64,
    /// Hardware ridge point for `hardware_unit` in FLOP/byte.
    pub ridge_point: f64,
    /// Aggregate roofline efficiency percentage (`0.0..`).
    pub efficiency_pct: f64,
    /// Bottleneck classification of this kernel aggregate.
    pub bound: RooflineBound,
}

/// Comprehensive live Roofline analysis report produced by [`RooflineRecorder::report`].
#[derive(Clone, Debug, PartialEq)]
pub struct RooflineReport {
    /// Hardware ceiling configuration used for evaluation.
    pub config: RooflineConfig,
    /// Number of buffered samples analyzed in this report.
    pub sample_count: usize,
    /// Cumulative total samples ever recorded by the originating recorder.
    pub total_recorded: u64,
    /// Sum of floating-point operations across analyzed samples.
    pub total_flops: u64,
    /// Sum of memory traffic bytes across analyzed samples.
    pub total_bytes_moved: u64,
    /// Sum of elapsed kernel time in nanoseconds.
    pub total_elapsed_ns: u64,
    /// Sum of arbiter stall time in nanoseconds.
    pub total_arbiter_stall_ns: u64,
    /// Sum of SME2 permit wait time in nanoseconds.
    pub total_sme2_wait_ns: u64,
    /// Aggregate achieved compute throughput in GFLOP/s.
    pub achieved_gflops: f64,
    /// Aggregate achieved memory bandwidth in GB/s.
    pub achieved_gbps: f64,
    /// Aggregate arithmetic intensity in FLOP/byte.
    pub arithmetic_intensity: f64,
    /// Reference ridge point in FLOP/byte (CPU SIMD baseline, or primary unit ridge point).
    pub ridge_point: f64,
    /// Mean achieved roofline efficiency percentage across samples (`0.0..`).
    pub efficiency_pct: f64,
    /// Dominant bottleneck category across analyzed samples.
    pub dominant_bound: RooflineBound,
    /// Count of samples classified as [`RooflineBound::ComputeBound`].
    pub compute_bound_samples: usize,
    /// Count of samples classified as [`RooflineBound::BandwidthBound`].
    pub bandwidth_bound_samples: usize,
    /// Count of samples classified as [`RooflineBound::LatencyOrStallBound`].
    pub latency_or_stall_bound_samples: usize,
    /// Per-`(kernel_name, hardware_unit)` aggregated roofline metrics.
    pub kernels: Vec<RooflineKernelSummary>,
    /// Per-sample evaluated metrics in chronological order.
    pub samples: Vec<RooflineSampleMetrics>,
}

impl RooflineReport {
    /// Evaluate `samples` against `config` into a structured [`RooflineReport`].
    pub fn from_samples(
        config: RooflineConfig,
        total_recorded: u64,
        samples: &[RooflineSample],
    ) -> Self {
        let mut total_flops = 0u64;
        let mut total_bytes_moved = 0u64;
        let mut total_elapsed_ns = 0u64;
        let mut total_arbiter_stall_ns = 0u64;
        let mut total_sme2_wait_ns = 0u64;

        let mut compute_bound_samples = 0usize;
        let mut bandwidth_bound_samples = 0usize;
        let mut latency_or_stall_bound_samples = 0usize;
        let mut weighted_eff_sum = 0.0_f64;

        let mut evaluated = Vec::with_capacity(samples.len());
        let mut grouped: BTreeMap<(&'static str, HardwareUnit), KernelAcc> = BTreeMap::new();

        for &sample in samples {
            let achieved_gflops = sample.achieved_gflops();
            let achieved_gbps = sample.achieved_gbps();
            let arithmetic_intensity = sample.arithmetic_intensity();
            let ridge_point = config.ridge_point(sample.hardware_unit);
            let efficiency_pct = sample.efficiency_pct(&config);
            let bound = sample.classify(&config);

            total_flops = total_flops.saturating_add(sample.flops);
            total_bytes_moved = total_bytes_moved.saturating_add(sample.bytes_moved);
            total_elapsed_ns = total_elapsed_ns.saturating_add(sample.elapsed_ns);
            total_arbiter_stall_ns = total_arbiter_stall_ns.saturating_add(sample.arbiter_stall_ns);
            total_sme2_wait_ns = total_sme2_wait_ns.saturating_add(sample.sme2_wait_ns);
            weighted_eff_sum += efficiency_pct * (sample.elapsed_ns as f64);

            match bound {
                RooflineBound::ComputeBound => compute_bound_samples += 1,
                RooflineBound::BandwidthBound => bandwidth_bound_samples += 1,
                RooflineBound::LatencyOrStallBound => latency_or_stall_bound_samples += 1,
            }

            let acc = grouped
                .entry((sample.kernel_name, sample.hardware_unit))
                .or_default();
            acc.count += 1;
            acc.flops = acc.flops.saturating_add(sample.flops);
            acc.bytes_moved = acc.bytes_moved.saturating_add(sample.bytes_moved);
            acc.elapsed_ns = acc.elapsed_ns.saturating_add(sample.elapsed_ns);
            acc.arbiter_stall_ns = acc.arbiter_stall_ns.saturating_add(sample.arbiter_stall_ns);
            acc.sme2_wait_ns = acc.sme2_wait_ns.saturating_add(sample.sme2_wait_ns);

            evaluated.push(RooflineSampleMetrics {
                sample,
                achieved_gflops,
                achieved_gbps,
                arithmetic_intensity,
                ridge_point,
                efficiency_pct,
                bound,
            });
        }

        let mut kernels = Vec::with_capacity(grouped.len());
        for ((kernel_name, hardware_unit), acc) in grouped {
            let agg_sample = RooflineSample {
                kernel_name,
                flops: acc.flops,
                bytes_moved: acc.bytes_moved,
                elapsed_ns: acc.elapsed_ns,
                hardware_unit,
                arbiter_stall_ns: acc.arbiter_stall_ns,
                sme2_wait_ns: acc.sme2_wait_ns,
                timestamp_ns: 0,
            };

            kernels.push(RooflineKernelSummary {
                kernel_name,
                hardware_unit,
                sample_count: acc.count,
                total_flops: acc.flops,
                total_bytes_moved: acc.bytes_moved,
                total_elapsed_ns: acc.elapsed_ns,
                total_arbiter_stall_ns: acc.arbiter_stall_ns,
                total_sme2_wait_ns: acc.sme2_wait_ns,
                achieved_gflops: agg_sample.achieved_gflops(),
                achieved_gbps: agg_sample.achieved_gbps(),
                arithmetic_intensity: agg_sample.arithmetic_intensity(),
                ridge_point: config.ridge_point(hardware_unit),
                efficiency_pct: agg_sample.efficiency_pct(&config),
                bound: agg_sample.classify(&config),
            });
        }

        let achieved_gflops = if total_elapsed_ns == 0 {
            0.0
        } else {
            (total_flops as f64) / (total_elapsed_ns as f64)
        };

        let achieved_gbps = if total_elapsed_ns == 0 {
            0.0
        } else {
            (total_bytes_moved as f64) / (total_elapsed_ns as f64)
        };

        let arithmetic_intensity = if total_bytes_moved == 0 {
            if total_flops == 0 { 0.0 } else { f64::INFINITY }
        } else {
            (total_flops as f64) / (total_bytes_moved as f64)
        };

        let efficiency_pct = if total_elapsed_ns == 0 {
            0.0
        } else {
            weighted_eff_sum / (total_elapsed_ns as f64)
        };

        let dominant_bound = if latency_or_stall_bound_samples >= compute_bound_samples
            && latency_or_stall_bound_samples >= bandwidth_bound_samples
            && latency_or_stall_bound_samples > 0
        {
            RooflineBound::LatencyOrStallBound
        } else if compute_bound_samples >= bandwidth_bound_samples && compute_bound_samples > 0 {
            RooflineBound::ComputeBound
        } else if bandwidth_bound_samples > 0 {
            RooflineBound::BandwidthBound
        } else {
            RooflineBound::LatencyOrStallBound
        };

        let primary_unit = samples
            .first()
            .map_or(HardwareUnit::CpuSimd, |s| s.hardware_unit);

        Self {
            config,
            sample_count: samples.len(),
            total_recorded,
            total_flops,
            total_bytes_moved,
            total_elapsed_ns,
            total_arbiter_stall_ns,
            total_sme2_wait_ns,
            achieved_gflops,
            achieved_gbps,
            arithmetic_intensity,
            ridge_point: config.ridge_point(primary_unit),
            efficiency_pct,
            dominant_bound,
            compute_bound_samples,
            bandwidth_bound_samples,
            latency_or_stall_bound_samples,
            kernels,
            samples: evaluated,
        }
    }

    /// Serialize this report as a zero-dependency structured JSON summary.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512 + self.kernels.len() * 256);

        let _ = write!(
            out,
            concat!(
                "{{\n",
                "  \"sample_count\": {},\n",
                "  \"total_recorded\": {},\n",
                "  \"total_flops\": {},\n",
                "  \"total_bytes_moved\": {},\n",
                "  \"total_elapsed_ns\": {},\n",
                "  \"total_arbiter_stall_ns\": {},\n",
                "  \"total_sme2_wait_ns\": {},\n",
                "  \"achieved_gflops\": {:.3},\n",
                "  \"achieved_gbps\": {:.3},\n",
                "  \"arithmetic_intensity\": {},\n",
                "  \"ridge_point\": {:.3},\n",
                "  \"efficiency_pct\": {:.2},\n",
                "  \"dominant_bound\": \"{}\",\n",
                "  \"compute_bound_samples\": {},\n",
                "  \"bandwidth_bound_samples\": {},\n",
                "  \"latency_or_stall_bound_samples\": {},\n",
                "  \"config\": {{\n",
                "    \"cpu_peak_gflops\": {:.3},\n",
                "    \"sme2_avx512_peak_gflops\": {:.3},\n",
                "    \"gpu_peak_gflops\": {:.3},\n",
                "    \"memory_bandwidth_gbps\": {:.3}\n",
                "  }},\n",
                "  \"kernels\": ["
            ),
            self.sample_count,
            self.total_recorded,
            self.total_flops,
            self.total_bytes_moved,
            self.total_elapsed_ns,
            self.total_arbiter_stall_ns,
            self.total_sme2_wait_ns,
            finite_or_zero(self.achieved_gflops),
            finite_or_zero(self.achieved_gbps),
            format_json_float(self.arithmetic_intensity),
            finite_or_zero(self.ridge_point),
            finite_or_zero(self.efficiency_pct),
            self.dominant_bound.as_str(),
            self.compute_bound_samples,
            self.bandwidth_bound_samples,
            self.latency_or_stall_bound_samples,
            finite_or_zero(self.config.cpu_peak_gflops),
            finite_or_zero(self.config.sme2_avx512_peak_gflops),
            finite_or_zero(self.config.gpu_peak_gflops),
            finite_or_zero(self.config.memory_bandwidth_gbps),
        );

        for (idx, k) in self.kernels.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('\n');
            let _ = write!(
                out,
                concat!(
                    "    {{\"kernel\":\"{}\",\"unit\":\"{}\",\"samples\":{},",
                    "\"achieved_gflops\":{:.3},\"achieved_gbps\":{:.3},",
                    "\"arithmetic_intensity\":{},\"ridge_point\":{:.3},",
                    "\"efficiency_pct\":{:.2},\"bound\":\"{}\",",
                    "\"arbiter_stall_ns\":{},\"sme2_wait_ns\":{}}}"
                ),
                escape_json_str(k.kernel_name),
                k.hardware_unit.as_str(),
                k.sample_count,
                finite_or_zero(k.achieved_gflops),
                finite_or_zero(k.achieved_gbps),
                format_json_float(k.arithmetic_intensity),
                finite_or_zero(k.ridge_point),
                finite_or_zero(k.efficiency_pct),
                k.bound.as_str(),
                k.total_arbiter_stall_ns,
                k.total_sme2_wait_ns,
            );
        }

        if !self.kernels.is_empty() {
            out.push('\n');
            out.push_str("  ");
        }
        out.push_str("]\n}\n");
        out
    }

    /// Export all samples as zero-dependency Chrome Trace (`trace_event`) JSON compatible with
    /// `chrome://tracing` and Perfetto UI, emitting both duration spans (`"ph":"X"`) and live
    /// throughput counter series (`"ph":"C"`).
    pub fn to_chrome_trace_json(&self) -> String {
        let pid = std::process::id();
        let mut out = String::with_capacity(64 + self.samples.len() * 320);
        out.push_str("{\"traceEvents\":[");

        let mut first = true;
        for m in &self.samples {
            if !first {
                out.push(',');
            }
            first = false;

            let ts_us = (m.sample.timestamp_ns as f64) * 1e-3;
            let dur_us = (m.sample.elapsed_ns as f64) * 1e-3;
            let tid = unit_tid(m.sample.hardware_unit);

            let _ = write!(
                out,
                concat!(
                    "{{\"name\":\"{}\",\"cat\":\"roofline,{}\",\"ph\":\"X\",",
                    "\"pid\":{},\"tid\":{},\"ts\":{:.3},\"dur\":{:.3},\"args\":{{",
                    "\"flops\":{},\"bytes_moved\":{},\"achieved_gflops\":{:.3},",
                    "\"achieved_gbps\":{:.3},\"arithmetic_intensity\":{},",
                    "\"ridge_point\":{:.3},\"efficiency_pct\":{:.2},\"bound\":\"{}\",",
                    "\"arbiter_stall_ns\":{},\"sme2_wait_ns\":{}}}}}"
                ),
                escape_json_str(m.sample.kernel_name),
                m.sample.hardware_unit.as_str(),
                pid,
                tid,
                ts_us,
                dur_us,
                m.sample.flops,
                m.sample.bytes_moved,
                finite_or_zero(m.achieved_gflops),
                finite_or_zero(m.achieved_gbps),
                format_json_float(m.arithmetic_intensity),
                finite_or_zero(m.ridge_point),
                finite_or_zero(m.efficiency_pct),
                m.bound.as_str(),
                m.sample.arbiter_stall_ns,
                m.sample.sme2_wait_ns,
            );

            // Emit live GFLOP/s & GB/s counter track samples for Perfetto visualization.
            let _ = write!(
                out,
                concat!(
                    ",{{\"name\":\"roofline_throughput\",\"cat\":\"roofline\",\"ph\":\"C\",",
                    "\"pid\":{},\"ts\":{:.3},\"args\":{{\"gflops\":{:.3},\"gbps\":{:.3}}}}}"
                ),
                pid,
                ts_us + dur_us,
                finite_or_zero(m.achieved_gflops),
                finite_or_zero(m.achieved_gbps),
            );
        }

        out.push_str("]}");
        out
    }
}

#[derive(Default)]
struct KernelAcc {
    count: usize,
    flops: u64,
    bytes_moved: u64,
    elapsed_ns: u64,
    arbiter_stall_ns: u64,
    sme2_wait_ns: u64,
}

#[inline]
fn unit_tid(unit: HardwareUnit) -> u32 {
    match unit {
        HardwareUnit::CpuScalar => 1,
        HardwareUnit::CpuSimd => 2,
        HardwareUnit::CpuAvx512 => 3,
        HardwareUnit::CpuSme2 => 4,
        HardwareUnit::Gpu => 5,
    }
}

#[inline]
fn sanitize_positive(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn format_json_float(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "null".to_owned()
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roofline_classifies_compute_bandwidth_and_stall_bounds_accurately() {
        // Peak CPU SIMD = 200 GFLOP/s, SME2 = 1600 GFLOP/s, STREAM BW = 200 GB/s.
        // Ridge points: CpuSimd = 1.0 FLOP/B, CpuSme2 = 8.0 FLOP/B.
        let cfg = RooflineConfig::new(200.0, 1600.0, 200.0);
        let rec = RooflineRecorder::with_capacity(cfg, 32);

        // 1. Compute-bound SME2 GEMM: AI = 32 FLOP/B (>= 8.0), 1200 GFLOP/s (75% efficiency).
        rec.record(RooflineSample::new(
            "dgemm_sme2",
            1_200_000_000,
            37_500_000,
            1_000_000,
            HardwareUnit::CpuSme2,
        ));

        // 2. Bandwidth-bound SpMV: AI = 0.25 FLOP/B (< 1.0), 160 GB/s (80% efficiency).
        rec.record(RooflineSample::new(
            "spmv_csr_f64",
            40_000_000,
            160_000_000,
            1_000_000,
            HardwareUnit::CpuSimd,
        ));

        // 3. Stall-bound SME2 kernel: 40% spent waiting on SME2 permit.
        rec.record(
            RooflineSample::new(
                "lu_panel_stalled",
                500_000_000,
                16_000_000,
                1_000_000,
                HardwareUnit::CpuSme2,
            )
            .with_stalls(50_000, 350_000),
        );

        let report = rec.report();
        assert_eq!(report.sample_count, 3);
        assert_eq!(report.compute_bound_samples, 1);
        assert_eq!(report.bandwidth_bound_samples, 1);
        assert_eq!(report.latency_or_stall_bound_samples, 1);

        assert_eq!(report.samples[0].bound, RooflineBound::ComputeBound);
        assert!((report.samples[0].achieved_gflops - 1200.0).abs() < 1e-6);
        assert!((report.samples[0].efficiency_pct - 75.0).abs() < 1e-6);

        assert_eq!(report.samples[1].bound, RooflineBound::BandwidthBound);
        assert!((report.samples[1].achieved_gbps - 160.0).abs() < 1e-6);
        assert!((report.samples[1].efficiency_pct - 80.0).abs() < 1e-6);

        assert_eq!(report.samples[2].bound, RooflineBound::LatencyOrStallBound);

        let json = report.to_json();
        assert!(json.contains("\"kernel\":\"dgemm_sme2\""));
        assert!(json.contains("\"bound\":\"compute_bound\""));
        assert!(json.contains("\"bound\":\"bandwidth_bound\""));
        assert!(json.contains("\"bound\":\"latency_or_stall_bound\""));

        let trace = report.to_chrome_trace_json();
        assert!(trace.starts_with("{\"traceEvents\":["));
        assert!(trace.ends_with("]}"));
        assert!(trace.contains("\"name\":\"dgemm_sme2\""));
        assert!(trace.contains("\"name\":\"roofline_throughput\""));
    }

    #[test]
    fn roofline_ring_buffer_wraps_cleanly_without_losing_latest_samples() {
        let rec = RooflineRecorder::with_capacity(RooflineConfig::new(100.0, 400.0, 100.0), 16);
        assert_eq!(rec.capacity(), 16);

        for i in 0..40u64 {
            rec.record(RooflineSample::new(
                "stream_triad",
                2_000,
                24_000,
                1_000 + i,
                HardwareUnit::CpuSimd,
            ));
        }

        assert_eq!(rec.len(), 16);
        assert_eq!(rec.total_recorded(), 40);
        assert_eq!(rec.dropped_samples(), 24);

        let snap = rec.snapshot();
        assert_eq!(snap.len(), 16);
        assert_eq!(snap[0].elapsed_ns, 1_024);
        assert_eq!(snap[15].elapsed_ns, 1_039);
    }

    #[test]
    fn roofline_gpu_receipt_prefers_hardware_ns_and_falls_back_to_effective_us() {
        let cfg = RooflineConfig::new(200.0, 1600.0, 200.0).with_gpu_peak_gflops(4000.0);
        let rec = RooflineRecorder::with_capacity(cfg, 16);

        let hw_receipt = cauldrun_core::ComputeDispatchReceipt {
            gpu_start_s: 10.0,
            gpu_end_s: 10.001,
            gpu_hardware_ns: Some(250_000),
            wall_elapsed_us: 2_000,
        };
        let fallback_receipt = cauldrun_core::ComputeDispatchReceipt {
            gpu_start_s: 0.0,
            gpu_end_s: 0.0,
            gpu_hardware_ns: None,
            wall_elapsed_us: 500,
        };

        rec.record_gpu_receipt("metal_gemm", 500_000_000, 10_000_000, &hw_receipt, 1_000);
        rec.record_gpu_receipt("metal_spmv", 10_000_000, 80_000_000, &fallback_receipt, 0);

        let snap = rec.snapshot();
        assert_eq!(snap.len(), 2);

        assert_eq!(snap[0].hardware_unit, HardwareUnit::Gpu);
        assert_eq!(snap[0].elapsed_ns, 250_000);
        assert_eq!(snap[0].arbiter_stall_ns, 1_000);
        assert_eq!(snap[0].sme2_wait_ns, 0);

        assert_eq!(snap[1].hardware_unit, HardwareUnit::Gpu);
        assert_eq!(snap[1].elapsed_ns, 500_000);
        assert_eq!(snap[1].arbiter_stall_ns, 0);

        let report = rec.report();
        assert_eq!(report.sample_count, 2);
        assert!((report.samples[0].achieved_gflops - 2000.0).abs() < 1e-6);
        assert!((report.samples[1].achieved_gbps - 160.0).abs() < 1e-6);
    }
}
