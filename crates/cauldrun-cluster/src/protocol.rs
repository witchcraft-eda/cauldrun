//! Binary wire framing, partial-read-safe TLS [`FrameReader`], capability advertisements,
//! job limits, and topology-independent deterministic chunk seeds.
#![forbid(unsafe_code)]

use crate::{BlobDigest, ClusterError};
use cauldrun_core::{HardwareWisdom, JobPriority};
use cauldrun_scheduler::ExecutionContext;
use std::io::{ErrorKind, Read, Write};
use std::time::Duration;

const WISDOM_LABEL_PREFIX: &str = "cauldrun.wisdom=";
const CHUNK_PROGRESS_WIRE_MAGIC: &[u8; 4] = b"CCPR";
const CHUNK_PROGRESS_WIRE_VERSION: u8 = 1;

/// Compact wire- and label-encoded summary of a worker peer's empirically calibrated
/// [`HardwareWisdom`], exchanged during cluster registration for heterogeneous peer routing.
#[derive(Clone, Debug, PartialEq)]
pub struct PeerHardwareSummary {
    /// Empirically measured multi-core fast-tier SIMD peak throughput in GFLOP/s.
    pub simd_peak_gflops: f64,
    /// Calibrated matrix / wide-SIMD (`SME2` or `AVX-512`) peak throughput in GFLOP/s.
    pub matrix_peak_gflops: f64,
    /// Empirically measured multi-core STREAM triad memory bandwidth in GB/s.
    pub stream_triad_gbps: f64,
    /// `true` when the primary compute GPU shares coherent Unified Memory (`UMA`) with the CPU.
    pub gpu_is_uma: bool,
    /// Whether ARM Scalable Matrix Extension 2 (`SME2`) is supported.
    pub has_sme2: bool,
    /// Whether x86 `AVX-512` is supported.
    pub has_avx512: bool,
    /// Whether Apple Metal compute is available.
    pub has_metal: bool,
    /// Whether AMD HIP/ROCm compute is available.
    pub has_hip: bool,
    /// Primary compute GPU device name (`"none"` when absent or disabled).
    pub gpu_name: String,
}

impl PeerHardwareSummary {
    /// Derive a compact [`PeerHardwareSummary`] from a calibrated [`HardwareWisdom`] profile
    /// and explicit GPU backend flags (`has_metal`, `has_hip`).
    pub fn from_hardware_wisdom(wisdom: &HardwareWisdom, has_metal: bool, has_hip: bool) -> Self {
        Self {
            simd_peak_gflops: sanitize_non_negative_f64(wisdom.simd_peak_gflops),
            matrix_peak_gflops: sanitize_non_negative_f64(wisdom.matrix_peak_gflops),
            stream_triad_gbps: sanitize_non_negative_f64(wisdom.stream_triad_gbps),
            gpu_is_uma: wisdom.fingerprint.gpu_is_uma,
            has_sme2: wisdom.fingerprint.has_sme2,
            has_avx512: wisdom.fingerprint.has_avx512,
            has_metal,
            has_hip,
            gpu_name: wisdom.fingerprint.gpu_name.as_str().to_owned(),
        }
    }

    /// Encode this summary into a single backward-compatible [`WorkerCapabilities::labels`] entry.
    pub fn encode_label(&self) -> String {
        format!(
            "{WISDOM_LABEL_PREFIX}v1;simd={};mat={};triad={};uma={};sme2={};avx512={};metal={};hip={};gpu={}",
            sanitize_non_negative_f64(self.simd_peak_gflops),
            sanitize_non_negative_f64(self.matrix_peak_gflops),
            sanitize_non_negative_f64(self.stream_triad_gbps),
            u8::from(self.gpu_is_uma),
            u8::from(self.has_sme2),
            u8::from(self.has_avx512),
            u8::from(self.has_metal),
            u8::from(self.has_hip),
            escape_label_value(&self.gpu_name),
        )
    }

    /// Decode a [`PeerHardwareSummary`] from a [`WorkerCapabilities::labels`] entry, returning
    /// `None` if the label does not carry a valid `cauldrun.wisdom=` payload.
    pub fn decode_label(label: &str) -> Option<Self> {
        let body = label.strip_prefix(WISDOM_LABEL_PREFIX)?;
        let mut parts = body.split(';');
        if parts.next()? != "v1" {
            return None;
        }

        let mut simd_peak_gflops = None;
        let mut matrix_peak_gflops = None;
        let mut stream_triad_gbps = None;
        let mut gpu_is_uma = None;
        let mut has_sme2 = None;
        let mut has_avx512 = None;
        let mut has_metal = None;
        let mut has_hip = None;
        let mut gpu_name = None;

        for field in parts {
            let (k, v) = field.split_once('=')?;
            match k {
                "simd" => simd_peak_gflops = parse_non_negative_f64(v),
                "mat" => matrix_peak_gflops = parse_non_negative_f64(v),
                "triad" => stream_triad_gbps = parse_non_negative_f64(v),
                "uma" => gpu_is_uma = parse_flag_bit(v),
                "sme2" => has_sme2 = parse_flag_bit(v),
                "avx512" => has_avx512 = parse_flag_bit(v),
                "metal" => has_metal = parse_flag_bit(v),
                "hip" => has_hip = parse_flag_bit(v),
                "gpu" => gpu_name = unescape_label_value(v),
                _ => {}
            }
        }

        Some(Self {
            simd_peak_gflops: simd_peak_gflops?,
            matrix_peak_gflops: matrix_peak_gflops?,
            stream_triad_gbps: stream_triad_gbps?,
            gpu_is_uma: gpu_is_uma?,
            has_sme2: has_sme2?,
            has_avx512: has_avx512?,
            has_metal: has_metal?,
            has_hip: has_hip?,
            gpu_name: gpu_name?,
        })
    }
}

#[inline]
fn sanitize_non_negative_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 { v } else { 0.0 }
}

#[inline]
fn parse_non_negative_f64(raw: &str) -> Option<f64> {
    let parsed = raw.parse::<f64>().ok()?;
    (parsed.is_finite() && parsed >= 0.0).then_some(parsed)
}

#[inline]
fn parse_flag_bit(raw: &str) -> Option<bool> {
    match raw {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

fn infer_gpu_backends_from_wisdom(
    wisdom: &HardwareWisdom,
    fallback_metal: bool,
    fallback_hip: bool,
) -> (bool, bool) {
    let gpu_lower = wisdom.fingerprint.gpu_name.as_str().to_ascii_lowercase();

    if gpu_lower.is_empty() || gpu_lower == "none" {
        return (false, false);
    }

    if gpu_lower.contains("apple") || gpu_lower.contains("metal") {
        return (true, false);
    }

    if gpu_lower.contains("amd")
        || gpu_lower.contains("radeon")
        || gpu_lower.contains("instinct")
        || gpu_lower.contains("gfx")
        || gpu_lower.contains("hip")
        || gpu_lower.contains("rocm")
        || gpu_lower.contains("rx ")
        || gpu_lower.contains("mi300")
        || gpu_lower.contains("mi250")
    {
        return (false, true);
    }

    (fallback_metal, fallback_hip)
}

fn escape_label_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());

    for b in raw.bytes() {
        match b {
            b'%' | b';' | b'=' | b'\r' | b'\n' => {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "%{b:02X}");
            }
            _ => out.push(b as char),
        }
    }

    out
}

fn unescape_label_value(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0usize;

    while idx < bytes.len() {
        if bytes[idx] == b'%' {
            if idx + 2 >= bytes.len() {
                return None;
            }
            let hi = decode_hex_nibble(bytes[idx + 1])?;
            let lo = decode_hex_nibble(bytes[idx + 2])?;
            out.push((hi << 4) | lo);
            idx += 3;
        } else {
            out.push(bytes[idx]);
            idx += 1;
        }
    }

    String::from_utf8(out).ok()
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Maximum wire frame payload size (`128 MiB`) accepted to prevent memory-exhaustion attacks.
pub const MAX_FRAME_BYTES: usize = 128 * 1024 * 1024;

/// Static hardware capabilities advertised by a remote worker during handshake.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerCapabilities {
    /// Human-readable identifier for this worker node.
    pub hostname: String,
    /// Target OS identifier (`"macos"`, `"linux"`, `"windows"`).
    pub os: String,
    /// Target CPU architecture (`"aarch64"`, `"x86_64"`).
    pub arch: String,
    /// Available logical/physical CPU cores on this worker.
    pub cpu_cores: u32,
    /// Total or budget-allocated RAM on this worker in bytes.
    pub ram_bytes: u64,
    /// Primary compute GPU VRAM / working-set bytes (`0` if CPU-only).
    pub vram_bytes: u64,
    /// Relative scheduling cost tier (`0` = owned local/LAN free hardware, higher = cloud/burst).
    pub cost_tier: u8,
    /// Whether Apple Metal compute is available on this worker.
    pub has_metal: bool,
    /// Whether AMD HIP/ROCm compute is available on this worker.
    pub has_hip: bool,
    /// Whether ARM SME2 matrix units are available on this worker.
    pub has_sme2: bool,
    /// Whether x86 AVX-512 SIMD units are available on this worker.
    pub has_avx512: bool,
    /// Free-form capability tags (e.g. `"mac-studio"`, `"linux-epyc"`, `"gfx1201"`).
    pub labels: Vec<String>,
}

impl WorkerCapabilities {
    /// Build a baseline capability advertisement for the local host.
    pub fn detect_local(hostname: impl Into<String>) -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map_or(1, |n| n.get().min(u32::MAX as usize) as u32);

        Self {
            hostname: hostname.into(),
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_cores,
            ram_bytes: 0,
            vram_bytes: 0,
            cost_tier: 0,
            has_metal: cfg!(target_vendor = "apple"),
            has_hip: false,
            has_sme2: false,
            has_avx512: false,
            labels: Vec::new(),
        }
    }

    /// Attach a capability label tag to this worker advertisement.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.labels.push(label.into());
        self
    }

    /// Set the scheduling cost tier (`0` = owned free hardware, higher = burst/cloud).
    #[must_use]
    pub const fn with_cost_tier(mut self, cost_tier: u8) -> Self {
        self.cost_tier = cost_tier;
        self
    }

    /// Set the advertised GPU VRAM working-set bytes.
    #[must_use]
    pub const fn with_vram_bytes(mut self, vram_bytes: u64) -> Self {
        self.vram_bytes = vram_bytes;
        self
    }

    /// Annotate this worker advertisement with its current [`crate::PowerThermalSnapshot`]
    /// using standardized non-breaking capability labels.
    #[must_use]
    pub fn with_power_thermal(mut self, snapshot: crate::PowerThermalSnapshot) -> Self {
        self.labels
            .retain(|l| !l.starts_with("cauldrun.power=") && !l.starts_with("cauldrun.thermal="));
        self.labels
            .extend(crate::policy::encode_power_thermal_labels(snapshot));
        self
    }

    /// Parse the advertised [`crate::PowerThermalSnapshot`] from this worker's capability labels.
    #[inline]
    pub fn power_thermal_snapshot(&self) -> crate::PowerThermalSnapshot {
        crate::policy::decode_power_thermal_labels(&self.labels)
    }

    /// Annotate this worker advertisement with calibrated [`HardwareWisdom`] telemetry and
    /// synchronize architecture, core count, ISA (`SME2` / `AVX-512`), and inferred GPU backend
    /// capability flags in a backward-compatible label entry.
    #[must_use]
    pub fn with_hardware_wisdom(mut self, wisdom: &HardwareWisdom) -> Self {
        let (has_metal, has_hip) =
            infer_gpu_backends_from_wisdom(wisdom, self.has_metal, self.has_hip);

        if !wisdom.fingerprint.arch.is_empty() {
            self.arch = wisdom.fingerprint.arch.as_str().to_owned();
        }
        if wisdom.fingerprint.cpu_cores > 0 {
            self.cpu_cores = wisdom.fingerprint.cpu_cores.min(u32::MAX as usize) as u32;
        }

        self.has_sme2 = wisdom.fingerprint.has_sme2;
        self.has_avx512 = wisdom.fingerprint.has_avx512;
        self.has_metal = has_metal;
        self.has_hip = has_hip;

        let summary = PeerHardwareSummary::from_hardware_wisdom(wisdom, has_metal, has_hip);
        self.with_hardware_summary(&summary)
    }

    /// Annotate this worker advertisement with an explicit [`PeerHardwareSummary`] and synchronize
    /// its ISA and GPU backend flags.
    #[must_use]
    pub fn with_hardware_summary(mut self, summary: &PeerHardwareSummary) -> Self {
        self.has_sme2 = summary.has_sme2;
        self.has_avx512 = summary.has_avx512;
        self.has_metal = summary.has_metal;
        self.has_hip = summary.has_hip;

        self.labels.retain(|l| !l.starts_with(WISDOM_LABEL_PREFIX));
        self.labels.push(summary.encode_label());
        self
    }

    /// Parse the advertised [`PeerHardwareSummary`] from this worker's capability labels,
    /// returning `None` for legacy peers that did not publish `HardwareWisdom` telemetry.
    pub fn hardware_wisdom_summary(&self) -> Option<PeerHardwareSummary> {
        self.labels
            .iter()
            .rev()
            .find_map(|label| PeerHardwareSummary::decode_label(label))
    }
}

/// Execution limits and retry policy enforced per remote job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobLimits {
    /// Maximum advisory memory ceiling per chunk in bytes (`0` = unbounded).
    pub max_memory_bytes: u64,
    /// Maximum wall-clock duration allowed for one chunk execution before timeout/retry.
    pub chunk_timeout: Duration,
    /// Maximum retry attempts per chunk when a worker disconnects or times out.
    pub max_retries: u32,
}

impl JobLimits {
    /// Derive [`JobLimits`] from a scheduler [`ExecutionContext`], mapping `ctx.remaining_time()`
    /// to [`Self::chunk_timeout`] (falling back to `default_timeout` when no deadline is set) and
    /// `ctx.memory_budget()` to [`Self::max_memory_bytes`] (`0` when unbounded).
    pub fn from_execution_context(
        ctx: &ExecutionContext,
        default_timeout: Duration,
        max_retries: u32,
    ) -> Self {
        let chunk_timeout = ctx.remaining_time().unwrap_or(default_timeout);
        let max_memory_bytes = ctx.memory_budget().map_or(0, |budget| budget.limit_bytes());

        Self {
            max_memory_bytes,
            chunk_timeout,
            max_retries,
        }
    }
}

impl Default for JobLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: 0,
            chunk_timeout: Duration::from_secs(30),
            max_retries: 3,
        }
    }
}

/// Specification for one idempotent unit of remote work inside a [`crate::ClusterJob`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkSpec {
    /// Stable zero-based idempotent chunk identifier within the job.
    pub chunk_id: u64,
    /// SHA-256 digests of shared read-only blobs required by this chunk.
    pub blob_digests: Vec<BlobDigest>,
    /// Opaque serialized chunk parameters (e.g., corner parameters or stimulus index).
    pub payload: Vec<u8>,
}

impl ChunkSpec {
    /// Create a chunk with no shared blob references.
    pub fn new(chunk_id: u64, payload: Vec<u8>) -> Self {
        Self {
            chunk_id,
            blob_digests: Vec::new(),
            payload,
        }
    }

    /// Create a chunk referencing one or more shared content-addressed blobs.
    pub fn with_blobs(chunk_id: u64, blob_digests: Vec<BlobDigest>, payload: Vec<u8>) -> Self {
        Self {
            chunk_id,
            blob_digests,
            payload,
        }
    }
}

/// Completed remote chunk output returned in canonical `chunk_id` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkResult {
    /// Idempotent chunk identifier matching [`ChunkSpec::chunk_id`].
    pub chunk_id: u64,
    /// Opaque serialized chunk result payload.
    pub payload: Vec<u8>,
}

/// Streaming progress update and optional thin-client payload frame emitted while remote chunks
/// execute and when they complete.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkProgress {
    /// Coordinator-assigned job identifier.
    pub job_id: u64,
    /// Chunk identifier associated with this progress update.
    pub chunk_id: u64,
    /// Number of chunks completed so far across the job.
    pub completed_chunks: usize,
    /// Total chunks in the job.
    pub total_chunks: usize,
    /// Fractional progress of `chunk_id` in `[0.0, 1.0]` (`1.0` upon chunk completion).
    pub fraction: f32,
    /// Monotonic per-chunk progress frame counter (`0, 1, 2, ...`).
    pub sequence: u64,
    /// Optional incremental waveform, telemetry, or thin-client payload bytes (bounded by
    /// [`MAX_FRAME_BYTES`]).
    pub payload: Vec<u8>,
    /// `true` when this frame marks the terminal progress update for `chunk_id`.
    pub is_final: bool,
}

impl ChunkProgress {
    /// Construct a fractional progress update with no inline payload.
    pub fn fraction(
        job_id: u64,
        chunk_id: u64,
        completed_chunks: usize,
        total_chunks: usize,
        fraction: f32,
    ) -> Self {
        let clamped = sanitize_progress_fraction(fraction);

        Self {
            job_id,
            chunk_id,
            completed_chunks,
            total_chunks,
            fraction: clamped,
            sequence: 0,
            payload: Vec::new(),
            is_final: clamped >= 1.0,
        }
    }

    /// Construct a streaming progress frame carrying an ordered `sequence` counter, optional
    /// thin-client `payload` bytes, and `is_final` terminal marker.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_frame(
        job_id: u64,
        chunk_id: u64,
        completed_chunks: usize,
        total_chunks: usize,
        fraction: f32,
        sequence: u64,
        payload: Vec<u8>,
        is_final: bool,
    ) -> Self {
        Self {
            job_id,
            chunk_id,
            completed_chunks,
            total_chunks,
            fraction: sanitize_progress_fraction(fraction),
            sequence,
            payload,
            is_final,
        }
    }

    /// Construct a terminal chunk-completion progress update (`fraction = 1.0`, `is_final = true`).
    pub fn completed(
        job_id: u64,
        chunk_id: u64,
        completed_chunks: usize,
        total_chunks: usize,
        sequence: u64,
    ) -> Self {
        Self {
            job_id,
            chunk_id,
            completed_chunks,
            total_chunks,
            fraction: 1.0,
            sequence,
            payload: Vec::new(),
            is_final: true,
        }
    }

    /// Encode this [`ChunkProgress`] into standalone bounded binary wire bytes suitable for
    /// thin-client streaming transport.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the encoded frame would exceed [`MAX_FRAME_BYTES`].
    pub fn to_wire_bytes(&self) -> Result<Vec<u8>, ClusterError> {
        let header_bytes: usize = 4 + 1 + 8 + 8 + 8 + 8 + 4 + 8 + 1 + 4;
        let total = header_bytes
            .checked_add(self.payload.len())
            .ok_or_else(|| ClusterError::Protocol {
                message: "ChunkProgress wire frame length overflow".into(),
            })?;

        if total > MAX_FRAME_BYTES {
            return Err(ClusterError::Protocol {
                message: format!(
                    "ChunkProgress wire frame {total} exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})"
                ),
            });
        }

        let fraction = sanitize_progress_fraction(self.fraction);
        let mut out = Vec::with_capacity(total);

        out.extend_from_slice(CHUNK_PROGRESS_WIRE_MAGIC);
        out.push(CHUNK_PROGRESS_WIRE_VERSION);
        out.extend_from_slice(&self.job_id.to_le_bytes());
        out.extend_from_slice(&self.chunk_id.to_le_bytes());
        out.extend_from_slice(&(self.completed_chunks as u64).to_le_bytes());
        out.extend_from_slice(&(self.total_chunks as u64).to_le_bytes());
        out.extend_from_slice(&fraction.to_bits().to_le_bytes());
        out.extend_from_slice(&self.sequence.to_le_bytes());
        out.push(u8::from(self.is_final));
        write_bytes(&mut out, &self.payload)?;

        Ok(out)
    }

    /// Decode a [`ChunkProgress`] previously encoded by [`Self::to_wire_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the header is invalid, truncated, exceeds
    /// [`MAX_FRAME_BYTES`], carries an invalid fraction or boolean tag, or has trailing bytes.
    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, ClusterError> {
        if bytes.len() > MAX_FRAME_BYTES {
            return Err(ClusterError::Protocol {
                message: format!(
                    "ChunkProgress wire frame {} exceeds MAX_FRAME_BYTES",
                    bytes.len()
                ),
            });
        }

        let mut cur = Cursor::new(bytes);

        if cur.take(4)? != CHUNK_PROGRESS_WIRE_MAGIC {
            return Err(ClusterError::Protocol {
                message: "invalid ChunkProgress wire magic".into(),
            });
        }

        let version = cur.read_u8()?;
        if version != CHUNK_PROGRESS_WIRE_VERSION {
            return Err(ClusterError::Protocol {
                message: format!("unsupported ChunkProgress wire version {version}"),
            });
        }

        let job_id = cur.read_u64()?;
        let chunk_id = cur.read_u64()?;
        let completed_chunks =
            usize::try_from(cur.read_u64()?).map_err(|_| ClusterError::Protocol {
                message: "ChunkProgress completed_chunks overflows usize".into(),
            })?;
        let total_chunks =
            usize::try_from(cur.read_u64()?).map_err(|_| ClusterError::Protocol {
                message: "ChunkProgress total_chunks overflows usize".into(),
            })?;
        let fraction = decode_progress_fraction(cur.read_u32()?)?;
        let sequence = cur.read_u64()?;
        let is_final = match cur.read_u8()? {
            0 => false,
            1 => true,
            other => {
                return Err(ClusterError::Protocol {
                    message: format!("invalid ChunkProgress is_final tag {other}"),
                });
            }
        };
        let payload = cur.read_bytes()?;

        if cur.remaining() != 0 {
            return Err(ClusterError::Protocol {
                message: format!(
                    "trailing {} bytes in ChunkProgress wire frame",
                    cur.remaining()
                ),
            });
        }

        Ok(Self {
            job_id,
            chunk_id,
            completed_chunks,
            total_chunks,
            fraction,
            sequence,
            payload,
            is_final,
        })
    }
}

#[inline]
pub(crate) fn sanitize_progress_fraction(fraction: f32) -> f32 {
    if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn decode_progress_fraction(bits: u32) -> Result<f32, ClusterError> {
    let f = f32::from_bits(bits);
    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
        return Err(ClusterError::Protocol {
            message: format!("invalid ChunkProgress fraction {f}"),
        });
    }
    Ok(f)
}

/// Derive a deterministic 64-bit RNG seed from `(job_seed, chunk_id)` via SplitMix64 mixing.
///
/// The resulting seed depends solely on `(job_seed, chunk_id)` and is strictly invariant to
/// cluster worker count, worker assignment, retry count, and network schedule.
#[inline]
pub const fn deterministic_chunk_seed(job_seed: u64, chunk_id: u64) -> u64 {
    let mut z = job_seed
        .wrapping_add(chunk_id.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WireMessage {
    Hello,
    HelloAck(WorkerCapabilities),
    CheckBlobs {
        digests: Vec<BlobDigest>,
    },
    MissingBlobs {
        digests: Vec<BlobDigest>,
    },
    PutBlob {
        digest: BlobDigest,
        data: Vec<u8>,
    },
    PutBlobAck {
        digest: BlobDigest,
        stored: bool,
    },
    RunChunk {
        job_id: u64,
        generation: u64,
        priority: JobPriority,
        chunk_id: u64,
        seed: u64,
        max_memory_bytes: u64,
        timeout_ms: u64,
        blob_digests: Vec<BlobDigest>,
        checkpoint_digest: Option<BlobDigest>,
        payload: Vec<u8>,
    },
    CancelJob {
        job_id: u64,
    },
    CancelChunk {
        job_id: u64,
        chunk_id: u64,
    },
    ChunkCheckpoint {
        job_id: u64,
        chunk_id: u64,
        checkpoint_digest: BlobDigest,
        data: Vec<u8>,
    },
    ChunkPaused {
        job_id: u64,
        chunk_id: u64,
        checkpoint_digest: Option<BlobDigest>,
    },
    ChunkProgress {
        job_id: u64,
        chunk_id: u64,
        fraction_bits: u32,
        sequence: u64,
        is_final: bool,
        payload: Vec<u8>,
    },
    ChunkCompleted {
        job_id: u64,
        chunk_id: u64,
        payload: Vec<u8>,
    },
    ChunkFailed {
        job_id: u64,
        chunk_id: u64,
        cancelled: bool,
        message: String,
    },
    Shutdown,
    RegisterPullWorker {
        capabilities: WorkerCapabilities,
    },
    RegisterAck {
        accepted: bool,
        message: String,
    },
}

const TAG_HELLO: u8 = 1;
const TAG_HELLO_ACK: u8 = 2;
const TAG_CHECK_BLOBS: u8 = 3;
const TAG_MISSING_BLOBS: u8 = 4;
const TAG_PUT_BLOB: u8 = 5;
const TAG_PUT_BLOB_ACK: u8 = 6;
const TAG_RUN_CHUNK: u8 = 7;
const TAG_CANCEL_JOB: u8 = 8;
const TAG_CHUNK_COMPLETED: u8 = 9;
const TAG_CHUNK_FAILED: u8 = 10;
const TAG_SHUTDOWN: u8 = 11;
const TAG_REGISTER_PULL: u8 = 12;
const TAG_REGISTER_ACK: u8 = 13;
const TAG_CANCEL_CHUNK: u8 = 14;
const TAG_CHUNK_CHECKPOINT: u8 = 15;
const TAG_CHUNK_PAUSED: u8 = 16;
const TAG_CHUNK_PROGRESS: u8 = 17;

/// Stateful partial-read-safe frame reader for short-timeout / non-blocking TLS 1.3 streams.
///
/// Preserves partial header and payload bytes across `WouldBlock` / `TimedOut` boundaries so
/// out-of-band cancellation polls never corrupt framing across multi-megabyte blob transfers.
#[derive(Debug, Default)]
pub(crate) struct FrameReader {
    len_buf: [u8; 4],
    len_read: usize,
    payload: Vec<u8>,
    payload_read: usize,
}

impl FrameReader {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Poll one complete [`WireMessage`] from `reader`.
    ///
    /// Returns `Ok(None)` when the underlying socket hits `WouldBlock` or `TimedOut`, preserving
    /// any partially received bytes for the next poll.
    pub(crate) fn poll_read_frame<R: Read>(
        &mut self,
        reader: &mut R,
    ) -> Result<Option<WireMessage>, ClusterError> {
        while self.len_read < 4 {
            match reader.read(&mut self.len_buf[self.len_read..]) {
                Ok(0) => {
                    return Err(ClusterError::Io(std::io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "peer closed stream during frame length",
                    )));
                }
                Ok(n) => self.len_read += n,
                Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Ok(None);
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => return Err(ClusterError::Io(err)),
            }
        }

        let target_len = u32::from_le_bytes(self.len_buf) as usize;
        if target_len == 0 || target_len > MAX_FRAME_BYTES {
            self.reset();
            return Err(ClusterError::Protocol {
                message: format!("invalid wire frame length {target_len}"),
            });
        }

        if self.payload.len() != target_len {
            self.payload = vec![0u8; target_len];
            self.payload_read = 0;
        }

        while self.payload_read < target_len {
            match reader.read(&mut self.payload[self.payload_read..]) {
                Ok(0) => {
                    return Err(ClusterError::Io(std::io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "peer closed stream during frame payload",
                    )));
                }
                Ok(n) => self.payload_read += n,
                Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Ok(None);
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => return Err(ClusterError::Io(err)),
            }
        }

        let frame = std::mem::take(&mut self.payload);
        self.reset();
        decode_message(&frame).map(Some)
    }

    fn reset(&mut self) {
        self.len_read = 0;
        self.payload_read = 0;
        self.payload.clear();
    }
}

pub(crate) fn encode_message(msg: &WireMessage) -> Result<Vec<u8>, ClusterError> {
    let mut buf = Vec::with_capacity(64);

    match msg {
        WireMessage::Hello => buf.push(TAG_HELLO),
        WireMessage::HelloAck(caps) => {
            buf.push(TAG_HELLO_ACK);
            write_capabilities(&mut buf, caps)?;
        }
        WireMessage::CheckBlobs { digests } => {
            buf.push(TAG_CHECK_BLOBS);
            write_digests(&mut buf, digests)?;
        }
        WireMessage::MissingBlobs { digests } => {
            buf.push(TAG_MISSING_BLOBS);
            write_digests(&mut buf, digests)?;
        }
        WireMessage::PutBlob { digest, data } => {
            buf.push(TAG_PUT_BLOB);
            buf.extend_from_slice(digest.as_bytes());
            write_bytes(&mut buf, data)?;
        }
        WireMessage::PutBlobAck { digest, stored } => {
            buf.push(TAG_PUT_BLOB_ACK);
            buf.extend_from_slice(digest.as_bytes());
            buf.push(u8::from(*stored));
        }
        WireMessage::RunChunk {
            job_id,
            generation,
            priority,
            chunk_id,
            seed,
            max_memory_bytes,
            timeout_ms,
            blob_digests,
            checkpoint_digest,
            payload,
        } => {
            buf.push(TAG_RUN_CHUNK);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&generation.to_le_bytes());
            buf.push(match priority {
                JobPriority::Interactive => 0,
                JobPriority::Batch => 1,
            });
            buf.extend_from_slice(&chunk_id.to_le_bytes());
            buf.extend_from_slice(&seed.to_le_bytes());
            buf.extend_from_slice(&max_memory_bytes.to_le_bytes());
            buf.extend_from_slice(&timeout_ms.to_le_bytes());
            write_digests(&mut buf, blob_digests)?;
            match checkpoint_digest {
                Some(d) => {
                    buf.push(1);
                    buf.extend_from_slice(d.as_bytes());
                }
                None => buf.push(0),
            }
            write_bytes(&mut buf, payload)?;
        }
        WireMessage::CancelJob { job_id } => {
            buf.push(TAG_CANCEL_JOB);
            buf.extend_from_slice(&job_id.to_le_bytes());
        }
        WireMessage::CancelChunk { job_id, chunk_id } => {
            buf.push(TAG_CANCEL_CHUNK);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&chunk_id.to_le_bytes());
        }
        WireMessage::ChunkCheckpoint {
            job_id,
            chunk_id,
            checkpoint_digest,
            data,
        } => {
            buf.push(TAG_CHUNK_CHECKPOINT);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&chunk_id.to_le_bytes());
            buf.extend_from_slice(checkpoint_digest.as_bytes());
            write_bytes(&mut buf, data)?;
        }
        WireMessage::ChunkPaused {
            job_id,
            chunk_id,
            checkpoint_digest,
        } => {
            buf.push(TAG_CHUNK_PAUSED);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&chunk_id.to_le_bytes());
            match checkpoint_digest {
                Some(d) => {
                    buf.push(1);
                    buf.extend_from_slice(d.as_bytes());
                }
                None => buf.push(0),
            }
        }
        WireMessage::ChunkProgress {
            job_id,
            chunk_id,
            fraction_bits,
            sequence,
            is_final,
            payload,
        } => {
            let safe_bits = sanitize_progress_fraction(f32::from_bits(*fraction_bits)).to_bits();
            buf.push(TAG_CHUNK_PROGRESS);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&chunk_id.to_le_bytes());
            buf.extend_from_slice(&safe_bits.to_le_bytes());
            buf.extend_from_slice(&sequence.to_le_bytes());
            buf.push(u8::from(*is_final));
            write_bytes(&mut buf, payload)?;
        }
        WireMessage::ChunkCompleted {
            job_id,
            chunk_id,
            payload,
        } => {
            buf.push(TAG_CHUNK_COMPLETED);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&chunk_id.to_le_bytes());
            write_bytes(&mut buf, payload)?;
        }
        WireMessage::ChunkFailed {
            job_id,
            chunk_id,
            cancelled,
            message,
        } => {
            buf.push(TAG_CHUNK_FAILED);
            buf.extend_from_slice(&job_id.to_le_bytes());
            buf.extend_from_slice(&chunk_id.to_le_bytes());
            buf.push(u8::from(*cancelled));
            write_str(&mut buf, message)?;
        }
        WireMessage::Shutdown => buf.push(TAG_SHUTDOWN),
        WireMessage::RegisterPullWorker { capabilities } => {
            buf.push(TAG_REGISTER_PULL);
            write_capabilities(&mut buf, capabilities)?;
        }
        WireMessage::RegisterAck { accepted, message } => {
            buf.push(TAG_REGISTER_ACK);
            buf.push(u8::from(*accepted));
            write_str(&mut buf, message)?;
        }
    }

    if buf.len() > MAX_FRAME_BYTES {
        return Err(ClusterError::Protocol {
            message: format!("encoded frame {} exceeds MAX_FRAME_BYTES", buf.len()),
        });
    }

    Ok(buf)
}

pub(crate) fn decode_message(bytes: &[u8]) -> Result<WireMessage, ClusterError> {
    let mut cur = Cursor::new(bytes);
    let tag = cur.read_u8()?;

    let msg = match tag {
        TAG_HELLO => WireMessage::Hello,
        TAG_HELLO_ACK => WireMessage::HelloAck(read_capabilities(&mut cur)?),
        TAG_CHECK_BLOBS => WireMessage::CheckBlobs {
            digests: cur.read_digests()?,
        },
        TAG_MISSING_BLOBS => WireMessage::MissingBlobs {
            digests: cur.read_digests()?,
        },
        TAG_PUT_BLOB => {
            let digest = cur.read_digest()?;
            let data = cur.read_bytes()?;
            WireMessage::PutBlob { digest, data }
        }
        TAG_PUT_BLOB_ACK => {
            let digest = cur.read_digest()?;
            let stored = cur.read_u8()? != 0;
            WireMessage::PutBlobAck { digest, stored }
        }
        TAG_RUN_CHUNK => {
            let job_id = cur.read_u64()?;
            let generation = cur.read_u64()?;
            let priority = match cur.read_u8()? {
                0 => JobPriority::Interactive,
                1 => JobPriority::Batch,
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!("invalid JobPriority wire tag {other}"),
                    });
                }
            };
            let chunk_id = cur.read_u64()?;
            let seed = cur.read_u64()?;
            let max_memory_bytes = cur.read_u64()?;
            let timeout_ms = cur.read_u64()?;
            let blob_digests = cur.read_digests()?;
            let checkpoint_digest = match cur.read_u8()? {
                0 => None,
                1 => Some(cur.read_digest()?),
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!("invalid checkpoint option tag {other}"),
                    });
                }
            };
            let payload = cur.read_bytes()?;

            WireMessage::RunChunk {
                job_id,
                generation,
                priority,
                chunk_id,
                seed,
                max_memory_bytes,
                timeout_ms,
                blob_digests,
                checkpoint_digest,
                payload,
            }
        }
        TAG_CANCEL_JOB => WireMessage::CancelJob {
            job_id: cur.read_u64()?,
        },
        TAG_CANCEL_CHUNK => WireMessage::CancelChunk {
            job_id: cur.read_u64()?,
            chunk_id: cur.read_u64()?,
        },
        TAG_CHUNK_CHECKPOINT => WireMessage::ChunkCheckpoint {
            job_id: cur.read_u64()?,
            chunk_id: cur.read_u64()?,
            checkpoint_digest: cur.read_digest()?,
            data: cur.read_bytes()?,
        },
        TAG_CHUNK_PAUSED => {
            let job_id = cur.read_u64()?;
            let chunk_id = cur.read_u64()?;
            let checkpoint_digest = match cur.read_u8()? {
                0 => None,
                1 => Some(cur.read_digest()?),
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!("invalid paused checkpoint option tag {other}"),
                    });
                }
            };
            WireMessage::ChunkPaused {
                job_id,
                chunk_id,
                checkpoint_digest,
            }
        }
        TAG_CHUNK_PROGRESS => {
            let job_id = cur.read_u64()?;
            let chunk_id = cur.read_u64()?;
            let fraction_bits = cur.read_u32()?;
            let _ = decode_progress_fraction(fraction_bits)?;
            let sequence = cur.read_u64()?;
            let is_final = match cur.read_u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!("invalid ChunkProgress wire is_final tag {other}"),
                    });
                }
            };
            let payload = cur.read_bytes()?;

            WireMessage::ChunkProgress {
                job_id,
                chunk_id,
                fraction_bits,
                sequence,
                is_final,
                payload,
            }
        }
        TAG_CHUNK_COMPLETED => WireMessage::ChunkCompleted {
            job_id: cur.read_u64()?,
            chunk_id: cur.read_u64()?,
            payload: cur.read_bytes()?,
        },
        TAG_CHUNK_FAILED => WireMessage::ChunkFailed {
            job_id: cur.read_u64()?,
            chunk_id: cur.read_u64()?,
            cancelled: cur.read_u8()? != 0,
            message: cur.read_string()?,
        },
        TAG_SHUTDOWN => WireMessage::Shutdown,
        TAG_REGISTER_PULL => WireMessage::RegisterPullWorker {
            capabilities: read_capabilities(&mut cur)?,
        },
        TAG_REGISTER_ACK => WireMessage::RegisterAck {
            accepted: cur.read_u8()? != 0,
            message: cur.read_string()?,
        },
        other => {
            return Err(ClusterError::Protocol {
                message: format!("unknown wire frame tag {other}"),
            });
        }
    };

    if cur.remaining() != 0 {
        return Err(ClusterError::Protocol {
            message: format!("trailing {} bytes in wire frame", cur.remaining()),
        });
    }

    Ok(msg)
}

pub(crate) fn write_frame<W: Write>(w: &mut W, msg: &WireMessage) -> Result<(), ClusterError> {
    let encoded = encode_message(msg)?;
    let len = u32::try_from(encoded.len()).map_err(|_| ClusterError::Protocol {
        message: "wire frame length exceeds u32".into(),
    })?;

    w.write_all(&len.to_le_bytes())?;
    w.write_all(&encoded)?;
    w.flush()?;
    Ok(())
}

/// Zero-copy borrowed framing for `WireMessage::PutBlob`, avoiding `data.to_vec()` and intermediate
/// encoding buffers while producing bit-identical wire bytes to `write_frame`.
pub(crate) fn write_put_blob_frame<W: Write>(
    w: &mut W,
    digest: BlobDigest,
    data: &[u8],
    flush: bool,
) -> Result<(), ClusterError> {
    let data_len = u32::try_from(data.len()).map_err(|_| ClusterError::Protocol {
        message: "PutBlob payload length exceeds u32".into(),
    })?;
    let payload_len = 1usize
        .checked_add(32)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| n.checked_add(data.len()))
        .ok_or_else(|| ClusterError::Protocol {
            message: "PutBlob wire frame length overflow".into(),
        })?;

    if payload_len > MAX_FRAME_BYTES {
        return Err(ClusterError::Protocol {
            message: format!("encoded frame {payload_len} exceeds MAX_FRAME_BYTES"),
        });
    }

    let frame_len = u32::try_from(payload_len).map_err(|_| ClusterError::Protocol {
        message: "wire frame length exceeds u32".into(),
    })?;

    let mut header = [0u8; 41];
    header[0..4].copy_from_slice(&frame_len.to_le_bytes());
    header[4] = TAG_PUT_BLOB;
    header[5..37].copy_from_slice(digest.as_bytes());
    header[37..41].copy_from_slice(&data_len.to_le_bytes());

    w.write_all(&header)?;
    w.write_all(data)?;
    if flush {
        w.flush()?;
    }

    Ok(())
}

pub(crate) fn read_frame<R: Read>(r: &mut R) -> Result<WireMessage, ClusterError> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;

    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(ClusterError::Protocol {
            message: format!("invalid wire frame length {len}"),
        });
    }

    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    decode_message(&payload)
}

fn write_u32_len(buf: &mut Vec<u8>, len: usize) -> Result<(), ClusterError> {
    let len_u32 = u32::try_from(len).map_err(|_| ClusterError::Protocol {
        message: "encoded field length exceeds u32".into(),
    })?;
    buf.extend_from_slice(&len_u32.to_le_bytes());
    Ok(())
}

fn write_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> Result<(), ClusterError> {
    write_u32_len(buf, bytes.len())?;
    buf.extend_from_slice(bytes);
    Ok(())
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> Result<(), ClusterError> {
    write_bytes(buf, s.as_bytes())
}

fn write_digests(buf: &mut Vec<u8>, digests: &[BlobDigest]) -> Result<(), ClusterError> {
    write_u32_len(buf, digests.len())?;
    for digest in digests {
        buf.extend_from_slice(digest.as_bytes());
    }
    Ok(())
}

fn write_capabilities(buf: &mut Vec<u8>, caps: &WorkerCapabilities) -> Result<(), ClusterError> {
    write_str(buf, &caps.hostname)?;
    write_str(buf, &caps.os)?;
    write_str(buf, &caps.arch)?;
    buf.extend_from_slice(&caps.cpu_cores.to_le_bytes());
    buf.extend_from_slice(&caps.ram_bytes.to_le_bytes());
    buf.extend_from_slice(&caps.vram_bytes.to_le_bytes());
    buf.push(caps.cost_tier);
    let flags = u8::from(caps.has_metal)
        | (u8::from(caps.has_hip) << 1)
        | (u8::from(caps.has_sme2) << 2)
        | (u8::from(caps.has_avx512) << 3);
    buf.push(flags);
    write_u32_len(buf, caps.labels.len())?;

    for label in &caps.labels {
        write_str(buf, label)?;
    }

    Ok(())
}

fn read_capabilities(cur: &mut Cursor<'_>) -> Result<WorkerCapabilities, ClusterError> {
    let hostname = cur.read_string()?;
    let os = cur.read_string()?;
    let arch = cur.read_string()?;
    let cpu_cores = cur.read_u32()?;
    let ram_bytes = cur.read_u64()?;
    let vram_bytes = cur.read_u64()?;
    let cost_tier = cur.read_u8()?;
    let flags = cur.read_u8()?;
    let label_count = cur.read_u32()? as usize;

    if label_count > 1024 {
        return Err(ClusterError::Protocol {
            message: format!("worker label count {label_count} exceeds limit 1024"),
        });
    }

    let mut labels = Vec::with_capacity(label_count);
    for _ in 0..label_count {
        labels.push(cur.read_string()?);
    }

    Ok(WorkerCapabilities {
        hostname,
        os,
        arch,
        cpu_cores,
        ram_bytes,
        vram_bytes,
        cost_tier,
        has_metal: (flags & 1) != 0,
        has_hip: (flags & 2) != 0,
        has_sme2: (flags & 4) != 0,
        has_avx512: (flags & 8) != 0,
        labels,
    })
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ClusterError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ClusterError::Protocol {
                message: "wire cursor overflow".into(),
            })?;
        if end > self.bytes.len() {
            return Err(ClusterError::Protocol {
                message: "truncated wire frame".into(),
            });
        }

        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ClusterError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, ClusterError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, ClusterError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, ClusterError> {
        let len = self.read_u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn read_string(&mut self) -> Result<String, ClusterError> {
        let raw = self.read_bytes()?;
        String::from_utf8(raw).map_err(|_| ClusterError::Protocol {
            message: "invalid UTF-8 in wire frame string".into(),
        })
    }

    fn read_digest(&mut self) -> Result<BlobDigest, ClusterError> {
        let raw = self.take(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(raw);
        Ok(BlobDigest::from_bytes(out))
    }

    fn read_digests(&mut self) -> Result<Vec<BlobDigest>, ClusterError> {
        let count = self.read_u32()? as usize;
        if count.saturating_mul(32) > self.remaining() {
            return Err(ClusterError::Protocol {
                message: "digest count exceeds remaining frame bytes".into(),
            });
        }

        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_digest()?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_messages_roundtrip_cleanly() {
        let digest = BlobDigest::compute(b"pdk-blob");
        let messages = [
            WireMessage::Hello,
            WireMessage::HelloAck(
                WorkerCapabilities::detect_local("mac-studio")
                    .with_label("m6")
                    .with_label("metal"),
            ),
            WireMessage::CheckBlobs {
                digests: vec![digest],
            },
            WireMessage::MissingBlobs {
                digests: vec![digest],
            },
            WireMessage::PutBlob {
                digest,
                data: vec![1, 2, 3, 4],
            },
            WireMessage::PutBlobAck {
                digest,
                stored: true,
            },
            WireMessage::RunChunk {
                job_id: 7,
                generation: 3,
                priority: JobPriority::Interactive,
                chunk_id: 11,
                seed: deterministic_chunk_seed(99, 11),
                max_memory_bytes: 1_000_000,
                timeout_ms: 5_000,
                blob_digests: vec![digest],
                checkpoint_digest: Some(digest),
                payload: b"params".to_vec(),
            },
            WireMessage::CancelJob { job_id: 7 },
            WireMessage::CancelChunk {
                job_id: 7,
                chunk_id: 11,
            },
            WireMessage::ChunkCheckpoint {
                job_id: 7,
                chunk_id: 11,
                checkpoint_digest: digest,
                data: b"ckpt".to_vec(),
            },
            WireMessage::ChunkPaused {
                job_id: 7,
                chunk_id: 11,
                checkpoint_digest: Some(digest),
            },
            WireMessage::ChunkProgress {
                job_id: 7,
                chunk_id: 11,
                fraction_bits: 0.6_f32.to_bits(),
                sequence: 3,
                is_final: false,
                payload: b"waveform-frame-3".to_vec(),
            },
            WireMessage::ChunkCompleted {
                job_id: 7,
                chunk_id: 11,
                payload: b"result".to_vec(),
            },
            WireMessage::ChunkFailed {
                job_id: 7,
                chunk_id: 11,
                cancelled: true,
                message: "cancelled".into(),
            },
            WireMessage::RegisterPullWorker {
                capabilities: WorkerCapabilities::detect_local("zen5"),
            },
            WireMessage::RegisterAck {
                accepted: true,
                message: String::new(),
            },
            WireMessage::Shutdown,
        ];

        for msg in &messages {
            let mut wire = Vec::new();
            write_frame(&mut wire, msg).expect("write frame");
            let decoded = read_frame(&mut wire.as_slice()).expect("read frame");
            assert_eq!(&decoded, msg);
        }
    }

    #[test]
    fn frame_reader_preserves_partial_bytes_across_wouldblock_interruptions() {
        struct DripReader {
            data: Vec<u8>,
            pos: usize,
            stall_next: bool,
        }

        impl Read for DripReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }

                self.stall_next = !self.stall_next;
                if self.stall_next {
                    return Err(std::io::Error::new(ErrorKind::WouldBlock, "drip stall"));
                }

                let take = 1.min(buf.len());
                buf[0] = self.data[self.pos];
                self.pos += take;
                Ok(take)
            }
        }

        let original = WireMessage::ChunkCompleted {
            job_id: 42,
            chunk_id: 9,
            payload: b"partial-tls-frame-payload".to_vec(),
        };
        let mut wire = Vec::new();
        write_frame(&mut wire, &original).unwrap();

        let mut drip = DripReader {
            data: wire,
            pos: 0,
            stall_next: false,
        };
        let mut reader = FrameReader::new();

        let mut got = None;
        for _ in 0..256 {
            if let Some(msg) = reader.poll_read_frame(&mut drip).unwrap() {
                got = Some(msg);
                break;
            }
        }

        assert_eq!(got, Some(original));
    }

    #[test]
    fn deterministic_chunk_seed_is_bijective_and_repeatable() {
        let s0 = deterministic_chunk_seed(12345, 0);
        let s1 = deterministic_chunk_seed(12345, 1);
        let s0_again = deterministic_chunk_seed(12345, 0);

        assert_eq!(s0, s0_again);
        assert_ne!(s0, s1);
        assert_ne!(
            deterministic_chunk_seed(12345, 7),
            deterministic_chunk_seed(54321, 7)
        );
    }

    #[test]
    fn write_put_blob_frame_matches_owned_wire_message_bit_for_bit() {
        let payload = b"zero-copy-borrowed-put-blob-payload-0123456789abcdef";
        let digest = BlobDigest::compute(payload);

        let mut owned_wire = Vec::new();
        write_frame(
            &mut owned_wire,
            &WireMessage::PutBlob {
                digest,
                data: payload.to_vec(),
            },
        )
        .expect("write owned frame");

        let mut borrowed_wire = Vec::new();
        write_put_blob_frame(&mut borrowed_wire, digest, payload, true)
            .expect("write borrowed frame");

        assert_eq!(borrowed_wire, owned_wire);

        let decoded = read_frame(&mut borrowed_wire.as_slice()).expect("decode borrowed frame");
        assert_eq!(
            decoded,
            WireMessage::PutBlob {
                digest,
                data: payload.to_vec(),
            }
        );
    }

    #[test]
    fn chunk_progress_wire_encoding_and_hardware_wisdom_summary_roundtrip() {
        let progress = ChunkProgress::stream_frame(
            17,
            3,
            1,
            8,
            0.75,
            4,
            b"thin-client-waveform-tile".to_vec(),
            true,
        );
        let wire = progress.to_wire_bytes().expect("encode ChunkProgress");
        let decoded = ChunkProgress::from_wire_bytes(&wire).expect("decode ChunkProgress");
        assert_eq!(decoded, progress);

        let frac = ChunkProgress::fraction(17, 4, 2, 8, 1.5);
        assert_eq!(frac.fraction, 1.0);
        assert!(frac.is_final);
        assert!(frac.payload.is_empty());

        let summary = PeerHardwareSummary {
            simd_peak_gflops: 912.5,
            matrix_peak_gflops: 1_450.25,
            stream_triad_gbps: 540.0,
            gpu_is_uma: true,
            has_sme2: true,
            has_avx512: false,
            has_metal: true,
            has_hip: false,
            gpu_name: "Apple M6 Max; UMA=100%".into(),
        };

        let caps = WorkerCapabilities::detect_local("mac-m6").with_hardware_summary(&summary);
        let parsed = caps
            .hardware_wisdom_summary()
            .expect("decode PeerHardwareSummary from capabilities");
        assert_eq!(parsed, summary);

        let plain_caps = WorkerCapabilities::detect_local("legacy-peer");
        assert_eq!(plain_caps.hardware_wisdom_summary(), None);
    }
}
