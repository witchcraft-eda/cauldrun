//! Unified `#![no_std]`-compatible per-host [`HardwareWisdom`] auto-tuning calibration schema
//! (`#![forbid(unsafe_code)]`, optional `alloc` JSON serialization).
//!
//! Stores the immutable hardware [`HostFingerprint`], empirically measured STREAM triad and
//! L2/SLC cache bandwidth knees, scalar/SIMD/matrix compute ceilings, and calibrated crossover
//! thresholds shared across `cauldrun-scheduler`, `cauldrun-metal`/`cauldrun-hip`, and downstream
//! numerical solvers.
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
use alloc::format;
#[cfg(feature = "alloc")]
use alloc::string::String;
use core::fmt;

/// Current on-disk JSON schema version for [`HardwareWisdom`].
pub const HARDWARE_WISDOM_SCHEMA_VERSION: u32 = 1;

/// Fixed-capacity `#![no_std]` inline UTF-8 label string (`Copy`, zero heap allocation) so
/// [`HostFingerprint`] and [`HardwareWisdom`] remain usable in strict `no_std` environments
/// without requiring `alloc`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct WisdomStr<const N: usize> {
    buf: [u8; N],
    len: u8,
}

impl<const N: usize> Default for WisdomStr<N> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<const N: usize> WisdomStr<N> {
    /// Construct an empty [`WisdomStr`].
    #[inline]
    pub const fn empty() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    /// Construct a [`WisdomStr`] from `s`, truncating cleanly on a UTF-8 character boundary if
    /// `s.len()` exceeds `min(N, 255)`.
    pub fn from_str_truncating(s: &str) -> Self {
        let max_len = if N > 255 { 255 } else { N };
        let mut take = s.len().min(max_len);

        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }

        let mut buf = [0u8; N];
        buf[..take].copy_from_slice(&s.as_bytes()[..take]);

        Self {
            buf,
            len: take as u8,
        }
    }

    /// Borrow the stored UTF-8 string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        let n = (self.len as usize).min(N);
        core::str::from_utf8(&self.buf[..n]).unwrap_or("")
    }

    /// Length of the stored string in UTF-8 bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Return `true` when empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<const N: usize> AsRef<str> for WisdomStr<N> {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl<const N: usize> fmt::Debug for WisdomStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl<const N: usize> fmt::Display for WisdomStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<const N: usize> PartialEq<str> for WisdomStr<N> {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl<const N: usize> PartialEq<&str> for WisdomStr<N> {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

/// Immutable host hardware fingerprint invalidating cached [`HardwareWisdom`] automatically
/// whenever CPU architecture, core topology, cache hierarchy, ISA extensions, GPU device, or
/// schema version changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostFingerprint {
    /// On-disk calibration schema version ([`HARDWARE_WISDOM_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Target CPU architecture (`"aarch64"`, `"x86_64"`, etc.).
    pub arch: WisdomStr<32>,
    /// Total logical CPU cores reported by the OS.
    pub cpu_cores: usize,
    /// Physical fast-tier (`Super` + `Performance`) CPU cores.
    pub fast_cores: usize,
    /// Fast-tier L1 data cache capacity per core in bytes (`0` if unknown).
    pub l1d_bytes: usize,
    /// Fast-tier L2 cache capacity per cluster/core in bytes (`0` if unknown).
    pub l2_bytes: usize,
    /// Per-domain L3 or System Level Cache (SLC) capacity in bytes (`0` if not exposed).
    pub l3_slc_bytes: usize,
    /// Whether ARM Scalable Matrix Extension 2 (`SME2`) is supported.
    pub has_sme2: bool,
    /// Whether x86 `AVX-512` is supported.
    pub has_avx512: bool,
    /// Primary compute GPU device name (`"none"` when absent or disabled).
    pub gpu_name: WisdomStr<96>,
    /// `true` when the primary compute GPU shares coherent Unified Memory (`UMA`) with the CPU.
    pub gpu_is_uma: bool,
}

impl HostFingerprint {
    /// Return `true` if `self` matches `other` across schema version and every hardware dimension.
    #[inline]
    pub fn matches(&self, other: &Self) -> bool {
        self.schema_version == HARDWARE_WISDOM_SCHEMA_VERSION && self == other
    }
}

/// Unified per-host auto-tuning calibration profile storing host hardware identity, empirically
/// measured memory/compute ceilings, and calibrated crossover thresholds.
///
/// Fully `#![no_std]` and `Copy` (zero heap allocations); enable the `alloc` feature for
/// zero-dependency JSON serialization (`to_json` / `from_json`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareWisdom {
    /// Host hardware fingerprint used to validate cached wisdom files.
    pub fingerprint: HostFingerprint,
    /// Empirically measured multi-core STREAM triad memory bandwidth in GB/s.
    pub stream_triad_gbps: f64,
    /// Empirically measured L2-resident memory bandwidth in GB/s.
    pub l2_bandwidth_gbps: f64,
    /// Empirically measured L3/SLC-resident memory bandwidth in GB/s.
    pub slc_bandwidth_gbps: f64,
    /// Effective L2 cache working-set knee in bytes.
    pub l2_knee_bytes: usize,
    /// Effective L3 / System Level Cache working-set knee in bytes.
    pub slc_knee_bytes: usize,
    /// Empirically measured single-core scalar/vector FMA compute ceiling in GFLOP/s.
    pub scalar_gflops: f64,
    /// Empirically measured multi-core fast-tier SIMD compute ceiling in GFLOP/s.
    pub simd_peak_gflops: f64,
    /// Calibrated matrix / wide-SIMD (`SME2` or `AVX-512`) compute ceiling in GFLOP/s.
    pub matrix_peak_gflops: f64,
    /// Measured minimal parallel dispatch roundtrip overhead in nanoseconds.
    pub dispatch_overhead_ns: u64,
    /// Wall-clock calibration duration in milliseconds.
    pub calibration_elapsed_ms: u64,
    /// Calibrated minimum parallel work grain in nanoseconds before dispatching across lanes.
    pub par_min_grain_ns: u64,
    /// Calibrated optimal leaf slice length for zero-alloc deterministic tree reductions.
    pub det_reduce_leaf_len: usize,
    /// Minimum floating-point operation count before GPU offload beats CPU dispatch.
    pub gpu_crossover_flops: u64,
    /// Minimum working-set traffic bytes before memory-bound GPU offload beats CPU dispatch.
    pub gpu_crossover_bytes: u64,
    /// Sparse matrix `nnz` threshold transitioning from left/right direct to supernodal BLAS-3.
    pub sparse_direct_to_supernodal_nnz: usize,
    /// Calibrated fraction (`0.0..=1.0`) of hybrid CPU+GPU sweeps routed to the CPU.
    pub cpu_gpu_split_ratio: f64,
    /// Recommended sustained concurrency lane count under steady-state thermal load.
    pub sustained_thermal_concurrency: usize,
}

impl HardwareWisdom {
    /// Return `true` when this calibration matches `current_fingerprint` and current schema.
    #[inline]
    pub fn matches_fingerprint(&self, current_fingerprint: &HostFingerprint) -> bool {
        self.fingerprint.matches(current_fingerprint)
    }

    /// Roofline ridge point for multi-core CPU SIMD (`simd_peak_gflops / stream_triad_gbps`) in
    /// FLOP/byte.
    #[inline]
    pub fn ridge_point_simd(&self) -> f64 {
        let bw = if self.stream_triad_gbps.is_finite() && self.stream_triad_gbps > 0.0 {
            self.stream_triad_gbps
        } else {
            1.0
        };
        self.simd_peak_gflops / bw
    }

    /// Roofline ridge point for matrix / wide-SIMD (`matrix_peak_gflops / stream_triad_gbps`) in
    /// FLOP/byte.
    #[inline]
    pub fn ridge_point_matrix(&self) -> f64 {
        let bw = if self.stream_triad_gbps.is_finite() && self.stream_triad_gbps > 0.0 {
            self.stream_triad_gbps
        } else {
            1.0
        };
        self.matrix_peak_gflops / bw
    }

    /// Serialize this [`HardwareWisdom`] as human-readable JSON with zero external dependencies.
    #[cfg(feature = "alloc")]
    pub fn to_json(&self) -> String {
        let fp = &self.fingerprint;
        format!(
            concat!(
                "{{\n",
                "  \"schema_version\": {},\n",
                "  \"arch\": \"{}\",\n",
                "  \"cpu_cores\": {},\n",
                "  \"fast_cores\": {},\n",
                "  \"l1d_bytes\": {},\n",
                "  \"l2_bytes\": {},\n",
                "  \"l3_slc_bytes\": {},\n",
                "  \"has_sme2\": {},\n",
                "  \"has_avx512\": {},\n",
                "  \"gpu_name\": \"{}\",\n",
                "  \"gpu_is_uma\": {},\n",
                "  \"stream_triad_gbps\": {},\n",
                "  \"l2_bandwidth_gbps\": {},\n",
                "  \"slc_bandwidth_gbps\": {},\n",
                "  \"l2_knee_bytes\": {},\n",
                "  \"slc_knee_bytes\": {},\n",
                "  \"scalar_gflops\": {},\n",
                "  \"simd_peak_gflops\": {},\n",
                "  \"matrix_peak_gflops\": {},\n",
                "  \"dispatch_overhead_ns\": {},\n",
                "  \"calibration_elapsed_ms\": {},\n",
                "  \"par_min_grain_ns\": {},\n",
                "  \"det_reduce_leaf_len\": {},\n",
                "  \"gpu_crossover_flops\": {},\n",
                "  \"gpu_crossover_bytes\": {},\n",
                "  \"sparse_direct_to_supernodal_nnz\": {},\n",
                "  \"cpu_gpu_split_ratio\": {},\n",
                "  \"sustained_thermal_concurrency\": {}\n",
                "}}\n"
            ),
            fp.schema_version,
            escape_json(fp.arch.as_str()),
            fp.cpu_cores,
            fp.fast_cores,
            fp.l1d_bytes,
            fp.l2_bytes,
            fp.l3_slc_bytes,
            fp.has_sme2,
            fp.has_avx512,
            escape_json(fp.gpu_name.as_str()),
            fp.gpu_is_uma,
            finite_or_zero(self.stream_triad_gbps),
            finite_or_zero(self.l2_bandwidth_gbps),
            finite_or_zero(self.slc_bandwidth_gbps),
            self.l2_knee_bytes,
            self.slc_knee_bytes,
            finite_or_zero(self.scalar_gflops),
            finite_or_zero(self.simd_peak_gflops),
            finite_or_zero(self.matrix_peak_gflops),
            self.dispatch_overhead_ns,
            self.calibration_elapsed_ms,
            self.par_min_grain_ns,
            self.det_reduce_leaf_len,
            self.gpu_crossover_flops,
            self.gpu_crossover_bytes,
            self.sparse_direct_to_supernodal_nnz,
            finite_or_zero(self.cpu_gpu_split_ratio),
            self.sustained_thermal_concurrency,
        )
    }

    /// Parse a [`HardwareWisdom`] from JSON previously produced by [`Self::to_json`].
    #[cfg(feature = "alloc")]
    pub fn from_json(input: &str) -> Option<Self> {
        let mut schema_version = None;
        let mut arch = None;
        let mut cpu_cores = None;
        let mut fast_cores = None;
        let mut l1d_bytes = None;
        let mut l2_bytes = None;
        let mut l3_slc_bytes = None;
        let mut has_sme2 = None;
        let mut has_avx512 = None;
        let mut gpu_name = None;
        let mut gpu_is_uma = None;

        let mut stream_triad_gbps = None;
        let mut l2_bandwidth_gbps = None;
        let mut slc_bandwidth_gbps = None;
        let mut l2_knee_bytes = None;
        let mut slc_knee_bytes = None;
        let mut scalar_gflops = None;
        let mut simd_peak_gflops = None;
        let mut matrix_peak_gflops = None;
        let mut dispatch_overhead_ns = None;
        let mut calibration_elapsed_ms = None;

        let mut par_min_grain_ns = None;
        let mut det_reduce_leaf_len = None;
        let mut gpu_crossover_flops = None;
        let mut gpu_crossover_bytes = None;
        let mut sparse_direct_to_supernodal_nnz = None;
        let mut cpu_gpu_split_ratio = None;
        let mut sustained_thermal_concurrency = None;

        for raw_line in input.lines() {
            let line = raw_line.trim().trim_end_matches(',');
            let Some((raw_key, raw_val)) = line.split_once(':') else {
                continue;
            };
            let key = unquote_json(raw_key.trim())?;
            let val = raw_val.trim();

            match key.as_str() {
                "schema_version" => schema_version = val.parse::<u32>().ok(),
                "arch" => arch = unquote_json(val).map(|s| WisdomStr::from_str_truncating(&s)),
                "cpu_cores" => cpu_cores = val.parse::<usize>().ok(),
                "fast_cores" => fast_cores = val.parse::<usize>().ok(),
                "l1d_bytes" => l1d_bytes = val.parse::<usize>().ok(),
                "l2_bytes" => l2_bytes = val.parse::<usize>().ok(),
                "l3_slc_bytes" => l3_slc_bytes = val.parse::<usize>().ok(),
                "has_sme2" => has_sme2 = val.parse::<bool>().ok(),
                "has_avx512" => has_avx512 = val.parse::<bool>().ok(),
                "gpu_name" => {
                    gpu_name = unquote_json(val).map(|s| WisdomStr::from_str_truncating(&s));
                }
                "gpu_is_uma" => gpu_is_uma = val.parse::<bool>().ok(),
                "stream_triad_gbps" => stream_triad_gbps = parse_finite_f64(val),
                "l2_bandwidth_gbps" => l2_bandwidth_gbps = parse_finite_f64(val),
                "slc_bandwidth_gbps" => slc_bandwidth_gbps = parse_finite_f64(val),
                "l2_knee_bytes" => l2_knee_bytes = val.parse::<usize>().ok(),
                "slc_knee_bytes" => slc_knee_bytes = val.parse::<usize>().ok(),
                "scalar_gflops" => scalar_gflops = parse_finite_f64(val),
                "simd_peak_gflops" => simd_peak_gflops = parse_finite_f64(val),
                "matrix_peak_gflops" => matrix_peak_gflops = parse_finite_f64(val),
                "dispatch_overhead_ns" => dispatch_overhead_ns = val.parse::<u64>().ok(),
                "calibration_elapsed_ms" => calibration_elapsed_ms = val.parse::<u64>().ok(),
                "par_min_grain_ns" => par_min_grain_ns = val.parse::<u64>().ok(),
                "det_reduce_leaf_len" => det_reduce_leaf_len = val.parse::<usize>().ok(),
                "gpu_crossover_flops" => gpu_crossover_flops = val.parse::<u64>().ok(),
                "gpu_crossover_bytes" => gpu_crossover_bytes = val.parse::<u64>().ok(),
                "sparse_direct_to_supernodal_nnz" => {
                    sparse_direct_to_supernodal_nnz = val.parse::<usize>().ok();
                }
                "cpu_gpu_split_ratio" => cpu_gpu_split_ratio = parse_finite_f64(val),
                "sustained_thermal_concurrency" => {
                    sustained_thermal_concurrency = val.parse::<usize>().ok();
                }
                _ => {}
            }
        }

        Some(Self {
            fingerprint: HostFingerprint {
                schema_version: schema_version?,
                arch: arch?,
                cpu_cores: cpu_cores?,
                fast_cores: fast_cores?,
                l1d_bytes: l1d_bytes?,
                l2_bytes: l2_bytes?,
                l3_slc_bytes: l3_slc_bytes?,
                has_sme2: has_sme2?,
                has_avx512: has_avx512?,
                gpu_name: gpu_name?,
                gpu_is_uma: gpu_is_uma?,
            },
            stream_triad_gbps: stream_triad_gbps?,
            l2_bandwidth_gbps: l2_bandwidth_gbps?,
            slc_bandwidth_gbps: slc_bandwidth_gbps?,
            l2_knee_bytes: l2_knee_bytes?,
            slc_knee_bytes: slc_knee_bytes?,
            scalar_gflops: scalar_gflops?,
            simd_peak_gflops: simd_peak_gflops?,
            matrix_peak_gflops: matrix_peak_gflops?,
            dispatch_overhead_ns: dispatch_overhead_ns?,
            calibration_elapsed_ms: calibration_elapsed_ms?,
            par_min_grain_ns: par_min_grain_ns?,
            det_reduce_leaf_len: det_reduce_leaf_len?,
            gpu_crossover_flops: gpu_crossover_flops?,
            gpu_crossover_bytes: gpu_crossover_bytes?,
            sparse_direct_to_supernodal_nnz: sparse_direct_to_supernodal_nnz?,
            cpu_gpu_split_ratio: cpu_gpu_split_ratio?,
            sustained_thermal_concurrency: sustained_thermal_concurrency?,
        })
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[cfg(feature = "alloc")]
#[inline]
fn parse_finite_f64(val: &str) -> Option<f64> {
    let parsed = val.parse::<f64>().ok()?;
    parsed.is_finite().then_some(parsed)
}

#[cfg(feature = "alloc")]
fn escape_json(s: &str) -> String {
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

#[cfg(feature = "alloc")]
fn unquote_json(s: &str) -> Option<String> {
    let inner = s.strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }

    Some(out)
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn hardware_wisdom_json_roundtrips_and_validates_fingerprint() {
        let fp = HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("aarch64"),
            cpu_cores: 12,
            fast_cores: 6,
            l1d_bytes: 131_072,
            l2_bytes: 20_971_520,
            l3_slc_bytes: 0,
            has_sme2: true,
            has_avx512: false,
            gpu_name: WisdomStr::from_str_truncating("Apple M6 \"Pro\" \\ UMA"),
            gpu_is_uma: true,
        };

        let wisdom = HardwareWisdom {
            fingerprint: fp,
            stream_triad_gbps: 182.5,
            l2_bandwidth_gbps: 640.0,
            slc_bandwidth_gbps: 245.0,
            l2_knee_bytes: 20_971_520,
            slc_knee_bytes: 41_943_040,
            scalar_gflops: 34.2,
            simd_peak_gflops: 196.4,
            matrix_peak_gflops: 785.6,
            dispatch_overhead_ns: 920,
            calibration_elapsed_ms: 112,
            par_min_grain_ns: 3_680,
            det_reduce_leaf_len: 1024,
            gpu_crossover_flops: 4_910_000,
            gpu_crossover_bytes: 3_650_000,
            sparse_direct_to_supernodal_nnz: 20_480,
            cpu_gpu_split_ratio: 0.35,
            sustained_thermal_concurrency: 6,
        };

        let json = wisdom.to_json();
        let decoded = HardwareWisdom::from_json(&json).expect("decode HardwareWisdom");
        assert_eq!(decoded, wisdom);
        assert!(decoded.matches_fingerprint(&fp));

        let mut mutated = fp;
        mutated.has_sme2 = false;
        assert!(!decoded.matches_fingerprint(&mutated));
    }
}
