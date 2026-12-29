//! Pure-Rust normalized Gear-hash Content-Defined Chunking (`FastCDC`), fast LZ-block chunk
//! compression with automatic incompressible passthrough, and delta-sync manifest helpers.
//!
//! Editing a small slice anywhere inside a multi-megabyte structured or binary artifact (even
//! insertions or deletions that shift all subsequent byte offsets) changes only the chunks
//! immediately overlapping the edit, allowing peer CAS synchronization to transfer a tiny
//! delta fraction while reconstructing the full artifact with byte-identical `SHA-256`.
#![forbid(unsafe_code)]

use crate::{BlobDigest, ClusterError};
use cauldrun_core::hash::Sha256;
use std::collections::HashSet;

/// Four-byte magic prefix identifying serialized [`ChunkedBlobManifest`] records in `LocalCas`.
pub const CHUNKED_MANIFEST_MAGIC: &[u8; 4] = b"CFCM";

const CHUNKED_MANIFEST_VERSION: u8 = 1;
const MAX_MANIFEST_CHUNKS: usize = 4 * 1024 * 1024;
const MAX_DECOMPRESS_BYTES: usize = 64 * 1024 * 1024;

const CODEC_MODE_RAW: u8 = 0;
const CODEC_MODE_LZ: u8 = 1;
const CODEC_HEADER_LEN: usize = 5;

const LZ_MIN_MATCH: usize = 4;
const LZ_LAST_LITERALS: usize = 5;
const LZ_MFLIMIT: usize = 12;
const LZ_MAX_OFFSET: usize = u16::MAX as usize;
const LZ_HASH_LOG: usize = 12;
const LZ_HASH_SIZE: usize = 1 << LZ_HASH_LOG;

/// Deterministic 256-entry 64-bit Gear rolling-hash table synthesized via SplitMix64 at compile
/// time for uniform bit diffusion across all byte values.
const GEAR_TABLE: [u64; 256] = build_gear_table();

const fn build_gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut state: u64 = 0x243f_6a88_85a3_08d3;
    let mut i = 0usize;

    while i < 256 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        table[i] = z ^ (z >> 31);
        i += 1;
    }

    table
}

/// Build an upper-bit Gear cut-point mask with `bits` ones (`1..=63`).
///
/// Because `fp = (fp << 1).wrapping_add(GEAR[b])` shifts history toward higher bit positions,
/// masking the uppermost `bits` ensures every masked bit mixes `>= (64 - bits + 1)` recent bytes.
#[inline]
const fn upper_mask(bits: u32) -> u64 {
    if bits == 0 {
        return 0;
    }

    if bits >= 64 {
        return u64::MAX;
    }

    u64::MAX << (64 - bits)
}

/// Configuration parameters for normalized Gear-hash [`chunk_slice`] (`FastCDC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastCdcConfig {
    /// Minimum chunk size in bytes (`>= 64`, `<= avg_size`).
    pub min_size: usize,
    /// Target average chunk size in bytes (`>= min_size`, `<= max_size`).
    pub avg_size: usize,
    /// Maximum chunk size in bytes (`>= avg_size`, `<= 16 MiB`).
    pub max_size: usize,
    /// FastCDC normalization level (`0..=4`; `2` uses `mask_s` with `bits + 2` before `avg_size`
    /// and `mask_l` with `bits - 2` after `avg_size`, tightening chunk-size variance).
    pub normalization: u32,
    /// Whether `LocalCas::put_chunked_blob` compresses chunks with [`compress_chunk`], falling
    /// back automatically to zero-overhead raw storage for incompressible chunks.
    pub compress_chunks: bool,
}

impl Default for FastCdcConfig {
    #[inline]
    fn default() -> Self {
        Self {
            min_size: 16 * 1024,
            avg_size: 64 * 1024,
            max_size: 256 * 1024,
            normalization: 2,
            compress_chunks: true,
        }
    }
}

impl FastCdcConfig {
    /// Construct a validated [`FastCdcConfig`] with normalization level `2` and chunk compression
    /// enabled.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if bounds violate `64 <= min_size <= avg_size <= max_size`
    /// or `max_size > 16 MiB`.
    pub fn new(min_size: usize, avg_size: usize, max_size: usize) -> Result<Self, ClusterError> {
        let cfg = Self {
            min_size,
            avg_size,
            max_size,
            normalization: 2,
            compress_chunks: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Fine-grained preset (`4 KiB` min, `16 KiB` avg, `64 KiB` max) suited to small text
    /// netlists or rapid incremental edits.
    #[inline]
    pub const fn fine_grained() -> Self {
        Self {
            min_size: 4 * 1024,
            avg_size: 16 * 1024,
            max_size: 64 * 1024,
            normalization: 2,
            compress_chunks: true,
        }
    }

    /// Toggle automatic LZ-block chunk compression.
    #[must_use]
    #[inline]
    pub const fn with_compression(mut self, enabled: bool) -> Self {
        self.compress_chunks = enabled;
        self
    }

    /// Set the FastCDC normalization level (`0..=4`).
    #[must_use]
    #[inline]
    pub const fn with_normalization(mut self, level: u32) -> Self {
        self.normalization = level;
        self
    }

    /// Validate all chunking invariants before slicing or deserializing.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if any parameter is out of range.
    pub fn validate(&self) -> Result<(), ClusterError> {
        if self.min_size < 64 {
            return Err(ClusterError::Protocol {
                message: format!("FastCDC min_size {} must be >= 64", self.min_size),
            });
        }

        if self.avg_size < self.min_size || self.max_size < self.avg_size {
            return Err(ClusterError::Protocol {
                message: format!(
                    "FastCDC sizes must satisfy min ({}) <= avg ({}) <= max ({})",
                    self.min_size, self.avg_size, self.max_size
                ),
            });
        }

        if self.max_size > 16 * 1024 * 1024 {
            return Err(ClusterError::Protocol {
                message: format!("FastCDC max_size {} exceeds 16 MiB limit", self.max_size),
            });
        }

        if self.normalization > 4 {
            return Err(ClusterError::Protocol {
                message: format!(
                    "FastCDC normalization level {} exceeds maximum 4",
                    self.normalization
                ),
            });
        }

        Ok(())
    }

    #[inline]
    fn masks(&self) -> (u64, u64) {
        let bits = self.avg_size.ilog2().clamp(6, 24);
        let nc = self.normalization.min(bits.saturating_sub(2));
        let mask_s = upper_mask((bits + nc).min(48));
        let mask_l = upper_mask(bits.saturating_sub(nc).max(1));
        (mask_s, mask_l)
    }
}

/// Content-addressed reference to one variable-length `FastCDC` chunk inside a
/// [`ChunkedBlobManifest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkRef {
    /// SHA-256 digest of the uncompressed chunk bytes (canonical deduplication identity).
    pub digest: BlobDigest,
    /// SHA-256 digest of the chunk payload as stored in CAS (equals `digest` when uncompressed,
    /// or `SHA-256(compress_chunk(raw))` when `compressed == true`).
    pub stored_digest: BlobDigest,
    /// Byte offset of this chunk within the logical reassembled blob.
    pub offset: u64,
    /// Uncompressed chunk length in bytes.
    pub raw_len: u32,
    /// Stored/wire chunk length in bytes (`<= raw_len` when `compressed == true`).
    pub stored_len: u32,
    /// `true` when the CAS object at `stored_digest` is encoded with [`compress_chunk`].
    pub compressed: bool,
}

impl ChunkRef {
    /// Borrow this chunk's byte slice from the full source buffer `data`, returning `None` if
    /// bounds exceed `data.len()`.
    #[inline]
    pub fn slice<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        let start = usize::try_from(self.offset).ok()?;
        let end = start.checked_add(self.raw_len as usize)?;
        data.get(start..end)
    }
}

/// Ordered recipe describing a content-defined chunked blob, its full-blob `SHA-256`, and every
/// [`ChunkRef`] required for byte-identical reconstruction and delta CAS synchronization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkedBlobManifest {
    /// SHA-256 digest of the entire logical uncompressed blob.
    pub blob_digest: BlobDigest,
    /// Total logical uncompressed length in bytes.
    pub total_bytes: u64,
    /// `FastCDC` configuration used to partition this blob.
    pub config: FastCdcConfig,
    /// Contiguous sequence of content-defined chunks covering `0..total_bytes`.
    pub chunks: Vec<ChunkRef>,
}

impl ChunkedBlobManifest {
    /// Return `true` if `bytes` begins with [`CHUNKED_MANIFEST_MAGIC`].
    #[inline]
    pub fn is_manifest_bytes(bytes: &[u8]) -> bool {
        bytes.len() >= CHUNKED_MANIFEST_MAGIC.len() && &bytes[..4] == CHUNKED_MANIFEST_MAGIC
    }

    /// Return all unique CAS chunk `stored_digest`s referenced by this manifest in order of first
    /// appearance.
    pub fn unique_stored_digests(&self) -> Vec<BlobDigest> {
        let mut seen = HashSet::with_capacity(self.chunks.len());
        let mut out = Vec::with_capacity(self.chunks.len());

        for chunk in &self.chunks {
            if seen.insert(chunk.stored_digest) {
                out.push(chunk.stored_digest);
            }
        }

        out
    }

    /// Compute the deterministic `SHA-256` digest of this manifest's canonical binary encoding.
    pub fn manifest_digest(&self) -> BlobDigest {
        BlobDigest::compute(&self.to_bytes())
    }

    /// Return the manifest digest together with every unique chunk `stored_digest`, ready for
    /// [`crate::LocalCas::pin_tag`].
    pub fn all_cas_digests(&self) -> Vec<BlobDigest> {
        let mut out = Vec::with_capacity(self.chunks.len() + 1);
        out.push(self.manifest_digest());
        out.extend(self.unique_stored_digests());
        out
    }

    /// Total stored bytes across all unique chunks referenced by this manifest.
    pub fn unique_stored_bytes(&self) -> u64 {
        let mut seen = HashSet::with_capacity(self.chunks.len());
        let mut total = 0u64;

        for chunk in &self.chunks {
            if seen.insert(chunk.stored_digest) {
                total = total.saturating_add(u64::from(chunk.stored_len));
            }
        }

        total
    }

    /// Serialize this manifest into its canonical compact binary wire/CAS format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let approx_size = 64 + self.chunks.len() * 64;
        let mut buf = Vec::with_capacity(approx_size);

        buf.extend_from_slice(CHUNKED_MANIFEST_MAGIC);
        buf.push(CHUNKED_MANIFEST_VERSION);
        buf.extend_from_slice(self.blob_digest.as_bytes());
        buf.extend_from_slice(&self.total_bytes.to_le_bytes());
        buf.extend_from_slice(&(self.config.min_size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.avg_size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.max_size as u32).to_le_bytes());
        buf.extend_from_slice(&self.config.normalization.to_le_bytes());
        buf.push(u8::from(self.config.compress_chunks));
        buf.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());

        for chunk in &self.chunks {
            let distinct_stored = chunk.stored_digest != chunk.digest;
            let flags = u8::from(chunk.compressed) | (u8::from(distinct_stored) << 1);

            buf.push(flags);
            buf.extend_from_slice(chunk.digest.as_bytes());
            if distinct_stored {
                buf.extend_from_slice(chunk.stored_digest.as_bytes());
            }
            buf.extend_from_slice(&chunk.offset.to_le_bytes());
            buf.extend_from_slice(&chunk.raw_len.to_le_bytes());
            buf.extend_from_slice(&chunk.stored_len.to_le_bytes());
        }

        buf
    }

    /// Deserialize a [`ChunkedBlobManifest`] from bytes previously produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the header, version, configuration, chunk layout,
    /// or byte bounds are invalid or truncated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ClusterError> {
        let mut pos = 0usize;

        let take = |pos: &mut usize, n: usize| -> Result<&[u8], ClusterError> {
            let end = pos.checked_add(n).ok_or_else(|| ClusterError::Protocol {
                message: "chunked manifest cursor overflow".into(),
            })?;
            if end > bytes.len() {
                return Err(ClusterError::Protocol {
                    message: "truncated chunked blob manifest".into(),
                });
            }

            let slice = &bytes[*pos..end];
            *pos = end;
            Ok(slice)
        };

        let magic = take(&mut pos, 4)?;
        if magic != CHUNKED_MANIFEST_MAGIC {
            return Err(ClusterError::Protocol {
                message: "invalid chunked blob manifest magic".into(),
            });
        }

        let version = take(&mut pos, 1)?[0];
        if version != CHUNKED_MANIFEST_VERSION {
            return Err(ClusterError::Protocol {
                message: format!("unsupported chunked blob manifest version {version}"),
            });
        }

        let blob_digest = read_digest(take(&mut pos, 32)?)?;
        let total_bytes = read_u64_le(take(&mut pos, 8)?)?;
        let min_size = read_u32_le(take(&mut pos, 4)?)? as usize;
        let avg_size = read_u32_le(take(&mut pos, 4)?)? as usize;
        let max_size = read_u32_le(take(&mut pos, 4)?)? as usize;
        let normalization = read_u32_le(take(&mut pos, 4)?)?;
        let compress_chunks = take(&mut pos, 1)?[0] != 0;

        let config = FastCdcConfig {
            min_size,
            avg_size,
            max_size,
            normalization,
            compress_chunks,
        };
        config.validate()?;

        let chunk_count = read_u32_le(take(&mut pos, 4)?)? as usize;
        if chunk_count > MAX_MANIFEST_CHUNKS {
            return Err(ClusterError::Protocol {
                message: format!(
                    "chunked manifest count {chunk_count} exceeds limit {MAX_MANIFEST_CHUNKS}"
                ),
            });
        }

        let mut chunks = Vec::with_capacity(chunk_count);
        let mut expected_offset = 0u64;

        for _ in 0..chunk_count {
            let flags = take(&mut pos, 1)?[0];
            let compressed = (flags & 1) != 0;
            let distinct_stored = (flags & 2) != 0;

            let digest = read_digest(take(&mut pos, 32)?)?;
            let stored_digest = if distinct_stored {
                read_digest(take(&mut pos, 32)?)?
            } else {
                digest
            };

            let offset = read_u64_le(take(&mut pos, 8)?)?;
            let raw_len = read_u32_le(take(&mut pos, 4)?)?;
            let stored_len = read_u32_le(take(&mut pos, 4)?)?;

            if offset != expected_offset {
                return Err(ClusterError::Protocol {
                    message: format!(
                        "chunked manifest offset gap: expected {expected_offset}, got {offset}"
                    ),
                });
            }

            expected_offset = expected_offset
                .checked_add(u64::from(raw_len))
                .ok_or_else(|| ClusterError::Protocol {
                    message: "chunked manifest total length overflow".into(),
                })?;

            chunks.push(ChunkRef {
                digest,
                stored_digest,
                offset,
                raw_len,
                stored_len,
                compressed,
            });
        }

        if expected_offset != total_bytes {
            return Err(ClusterError::Protocol {
                message: format!(
                    "chunked manifest length mismatch: chunks sum to {expected_offset}, header declares {total_bytes}"
                ),
            });
        }

        if pos != bytes.len() {
            return Err(ClusterError::Protocol {
                message: "trailing bytes in chunked blob manifest".into(),
            });
        }

        Ok(Self {
            blob_digest,
            total_bytes,
            config,
            chunks,
        })
    }
}

/// Telemetry summary returned by [`crate::LocalCas::sync_delta_from_peer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSyncReport {
    /// Full-blob SHA-256 digest of the synchronized logical artifact.
    pub blob_digest: BlobDigest,
    /// SHA-256 digest of the synchronized [`ChunkedBlobManifest`].
    pub manifest_digest: BlobDigest,
    /// Total chunks referenced by the manifest.
    pub total_chunks: usize,
    /// Unique missing chunks transferred from the peer.
    pub chunks_transferred: usize,
    /// Chunks already cached locally (or deduplicated within the same manifest).
    pub chunks_reused: usize,
    /// Total wire bytes transferred from the peer (missing chunk payloads + manifest bytes when
    /// the manifest itself was not yet cached locally).
    pub bytes_transferred: u64,
    /// Logical uncompressed size of the complete artifact in bytes.
    pub total_logical_bytes: u64,
}

impl DeltaSyncReport {
    /// Fraction of logical blob bytes actually transferred over the wire (`0.0..`).
    #[inline]
    pub fn transfer_ratio(&self) -> f64 {
        if self.total_logical_bytes == 0 {
            return 0.0;
        }

        (self.bytes_transferred as f64) / (self.total_logical_bytes as f64)
    }
}

/// Partition `data` into content-defined chunks using normalized Gear-hash `FastCDC`, returning
/// a complete [`ChunkedBlobManifest`] containing per-chunk and full-blob `SHA-256` digests.
///
/// # Errors
///
/// Returns [`ClusterError::Protocol`] if `config` fails [`FastCdcConfig::validate`].
pub fn chunk_slice(
    data: &[u8],
    config: &FastCdcConfig,
) -> Result<ChunkedBlobManifest, ClusterError> {
    config.validate()?;

    let mut full_hasher = Sha256::new();
    let (mask_s, mask_l) = config.masks();

    if data.is_empty() {
        return Ok(ChunkedBlobManifest {
            blob_digest: BlobDigest::from_bytes(full_hasher.finalize()),
            total_bytes: 0,
            config: *config,
            chunks: Vec::new(),
        });
    }

    let approx_chunks = (data.len() / config.avg_size.max(1)).saturating_add(4);
    let mut chunks = Vec::with_capacity(approx_chunks);
    let mut offset = 0usize;

    while offset < data.len() {
        let cut = find_fastcdc_cut(data, offset, config, mask_s, mask_l);
        let slice = &data[offset..cut];
        let digest = BlobDigest::compute(slice);
        let raw_len = u32::try_from(slice.len()).map_err(|_| ClusterError::Protocol {
            message: "FastCDC chunk length exceeds u32".into(),
        })?;

        full_hasher.update(slice);

        chunks.push(ChunkRef {
            digest,
            stored_digest: digest,
            offset: offset as u64,
            raw_len,
            stored_len: raw_len,
            compressed: false,
        });

        offset = cut;
    }

    Ok(ChunkedBlobManifest {
        blob_digest: BlobDigest::from_bytes(full_hasher.finalize()),
        total_bytes: data.len() as u64,
        config: *config,
        chunks,
    })
}

#[inline]
fn find_fastcdc_cut(
    data: &[u8],
    start: usize,
    config: &FastCdcConfig,
    mask_s: u64,
    mask_l: u64,
) -> usize {
    let remaining = data.len() - start;
    if remaining <= config.min_size {
        return data.len();
    }

    let max_end = start + remaining.min(config.max_size);
    let normal_end = start + remaining.min(config.avg_size);
    let scan_start = start + config.min_size;

    // Pre-roll the 64 bytes immediately preceding `scan_start` so `fp` depends strictly on the
    // sliding 64-byte window `data[i-63..=i]` and re-synchronizes identically right after edits.
    let warm_start = scan_start.saturating_sub(64);
    let mut fp: u64 = 0;

    for &b in &data[warm_start..scan_start] {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[b as usize]);
    }

    let mut i = scan_start;
    while i < normal_end {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[data[i] as usize]);
        if (fp & mask_s) == 0 {
            return i + 1;
        }
        i += 1;
    }

    while i < max_end {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[data[i] as usize]);
        if (fp & mask_l) == 0 {
            return i + 1;
        }
        i += 1;
    }

    max_end
}

/// Return the deduplicated list of [`ChunkRef`] entries in `manifest` that are absent from
/// `known_digests` (checking both `stored_digest` and raw `digest`).
pub fn diff_missing_chunks(
    manifest: &ChunkedBlobManifest,
    known_digests: &HashSet<BlobDigest>,
) -> Vec<ChunkRef> {
    let mut requested = HashSet::new();
    let mut missing = Vec::new();

    for chunk in &manifest.chunks {
        let have =
            known_digests.contains(&chunk.stored_digest) || known_digests.contains(&chunk.digest);

        if !have && requested.insert(chunk.stored_digest) {
            missing.push(*chunk);
        }
    }

    missing
}

/// Reassemble the full uncompressed blob described by `manifest`, invoking `fetch_chunk` for each
/// chunk reference, transparently decompressing compressed chunks, and verifying both per-chunk
/// and full-blob `SHA-256` digests.
///
/// # Errors
///
/// Returns [`ClusterError::DigestMismatch`] if any chunk or the final reassembled blob fails
/// `SHA-256` verification, or [`ClusterError::Protocol`] if chunk lengths, offsets, or compressed
/// frames are malformed.
pub fn reassemble_from_chunks<B, F>(
    manifest: &ChunkedBlobManifest,
    mut fetch_chunk: F,
) -> Result<Vec<u8>, ClusterError>
where
    B: AsRef<[u8]>,
    F: FnMut(&ChunkRef) -> Result<B, ClusterError>,
{
    let total_usize =
        usize::try_from(manifest.total_bytes).map_err(|_| ClusterError::Protocol {
            message: format!(
                "manifest total_bytes {} exceeds addressable memory",
                manifest.total_bytes
            ),
        })?;

    let mut out = Vec::with_capacity(total_usize);
    let mut full_hasher = Sha256::new();

    for chunk in &manifest.chunks {
        if chunk.offset != out.len() as u64 {
            return Err(ClusterError::Protocol {
                message: format!(
                    "chunk offset mismatch during reassembly: expected {}, got {}",
                    out.len(),
                    chunk.offset
                ),
            });
        }

        let fetched = fetch_chunk(chunk)?;
        let raw_payload = fetched.as_ref();

        if chunk.compressed {
            let plain = decompress_chunk(raw_payload)?;
            verify_and_append_chunk(chunk, &plain, &mut out, &mut full_hasher)?;
        } else {
            verify_and_append_chunk(chunk, raw_payload, &mut out, &mut full_hasher)?;
        }
    }

    if out.len() as u64 != manifest.total_bytes {
        return Err(ClusterError::Protocol {
            message: format!(
                "reassembled length {} does not match manifest total_bytes {}",
                out.len(),
                manifest.total_bytes
            ),
        });
    }

    let actual_blob = BlobDigest::from_bytes(full_hasher.finalize());
    if actual_blob != manifest.blob_digest {
        return Err(ClusterError::DigestMismatch {
            expected: manifest.blob_digest,
            actual: actual_blob,
        });
    }

    Ok(out)
}

fn verify_and_append_chunk(
    chunk: &ChunkRef,
    plain: &[u8],
    out: &mut Vec<u8>,
    full_hasher: &mut Sha256,
) -> Result<(), ClusterError> {
    if plain.len() != chunk.raw_len as usize {
        return Err(ClusterError::Protocol {
            message: format!(
                "chunk {} length mismatch: expected {}, got {}",
                chunk.digest,
                chunk.raw_len,
                plain.len()
            ),
        });
    }

    let actual = BlobDigest::compute(plain);
    if actual != chunk.digest {
        return Err(ClusterError::DigestMismatch {
            expected: chunk.digest,
            actual,
        });
    }

    full_hasher.update(plain);
    out.extend_from_slice(plain);
    Ok(())
}

/// Compress a chunk using a fast, pure-Rust LZ4-style hash-table block codec with automatic
/// incompressible passthrough.
///
/// The returned frame begins with a 5-byte self-describing header (`[mode, raw_len_u32_le]`).
/// When the input does not compress strictly smaller than `input.len()`, this function aborts
/// early and emits a raw passthrough frame (`input.len() + 5` bytes).
pub fn compress_chunk(input: &[u8]) -> Vec<u8> {
    let raw_len = u32::try_from(input.len()).unwrap_or(u32::MAX);

    if let Some(lz_payload) = compress_lz_payload(input) {
        let mut out = Vec::with_capacity(CODEC_HEADER_LEN + lz_payload.len());
        out.push(CODEC_MODE_LZ);
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&lz_payload);
        return out;
    }

    let mut out = Vec::with_capacity(CODEC_HEADER_LEN + input.len());
    out.push(CODEC_MODE_RAW);
    out.extend_from_slice(&raw_len.to_le_bytes());
    out.extend_from_slice(input);
    out
}

/// Decompress a chunk previously produced by [`compress_chunk`].
///
/// # Errors
///
/// Returns [`ClusterError::Protocol`] if the frame is truncated, declares an unsupported mode,
/// exceeds maximum chunk bounds, or contains malformed back-references.
pub fn decompress_chunk(encoded: &[u8]) -> Result<Vec<u8>, ClusterError> {
    if encoded.len() < CODEC_HEADER_LEN {
        return Err(ClusterError::Protocol {
            message: "truncated compressed chunk header".into(),
        });
    }

    let mode = encoded[0];
    let raw_len = read_u32_le(&encoded[1..5])? as usize;

    if raw_len > MAX_DECOMPRESS_BYTES {
        return Err(ClusterError::Protocol {
            message: format!(
                "compressed chunk declares {raw_len} bytes, exceeding {MAX_DECOMPRESS_BYTES} limit"
            ),
        });
    }

    let payload = &encoded[CODEC_HEADER_LEN..];

    match mode {
        CODEC_MODE_RAW => {
            if payload.len() != raw_len {
                return Err(ClusterError::Protocol {
                    message: format!(
                        "raw chunk length mismatch: header declares {raw_len}, got {}",
                        payload.len()
                    ),
                });
            }

            Ok(payload.to_vec())
        }
        CODEC_MODE_LZ => decompress_lz_payload(payload, raw_len),
        other => Err(ClusterError::Protocol {
            message: format!("unknown chunk compression mode {other}"),
        }),
    }
}

/// Compress `input` into raw LZ4-style tokens only if `CODEC_HEADER_LEN + tokens.len() < input.len()`.
fn compress_lz_payload(input: &[u8]) -> Option<Vec<u8>> {
    let len = input.len();
    if len < LZ_MFLIMIT || len > (u32::MAX as usize - 1) {
        return None;
    }

    let budget = len.checked_sub(CODEC_HEADER_LEN)?;
    let mut out = Vec::with_capacity(budget.min(len));
    let mut table = [u32::MAX; LZ_HASH_SIZE];

    let match_limit = len - LZ_LAST_LITERALS;
    let mflimit = len - LZ_MFLIMIT;

    let mut anchor = 0usize;
    let mut ip = 0usize;

    while ip <= mflimit {
        if out.len() >= budget {
            return None;
        }

        let seq = u32::from_le_bytes([input[ip], input[ip + 1], input[ip + 2], input[ip + 3]]);
        let h = ((seq.wrapping_mul(2_654_435_761)) >> (32 - LZ_HASH_LOG)) as usize;
        let prev = table[h];
        table[h] = ip as u32;

        let matched = if prev != u32::MAX {
            let cand = prev as usize;
            let dist = ip - cand;

            if dist > 0
                && dist <= LZ_MAX_OFFSET
                && input[cand] == input[ip]
                && input[cand + 1] == input[ip + 1]
                && input[cand + 2] == input[ip + 2]
                && input[cand + 3] == input[ip + 3]
            {
                Some((cand, dist))
            } else {
                None
            }
        } else {
            None
        };

        let Some((cand, dist)) = matched else {
            let step = 1 + ((ip - anchor) >> 6);
            ip += step;
            continue;
        };

        let mut match_len = LZ_MIN_MATCH;
        while ip + match_len < match_limit && input[cand + match_len] == input[ip + match_len] {
            match_len += 1;
        }

        let lit_len = ip - anchor;
        let ml_extra = match_len - LZ_MIN_MATCH;

        let token = ((lit_len.min(15) as u8) << 4) | (ml_extra.min(15) as u8);
        out.push(token);

        if lit_len >= 15 {
            write_lz_length_ext(&mut out, lit_len - 15);
        }

        out.extend_from_slice(&input[anchor..ip]);
        out.extend_from_slice(&(dist as u16).to_le_bytes());

        if ml_extra >= 15 {
            write_lz_length_ext(&mut out, ml_extra - 15);
        }

        ip += match_len;
        anchor = ip;

        if ip <= mflimit && ip >= 2 {
            let back = ip - 2;
            let bseq = u32::from_le_bytes([
                input[back],
                input[back + 1],
                input[back + 2],
                input[back + 3],
            ]);
            let bh = ((bseq.wrapping_mul(2_654_435_761)) >> (32 - LZ_HASH_LOG)) as usize;
            table[bh] = back as u32;
        }
    }

    let final_lits = len - anchor;
    let final_token = (final_lits.min(15) as u8) << 4;
    out.push(final_token);

    if final_lits >= 15 {
        write_lz_length_ext(&mut out, final_lits - 15);
    }

    out.extend_from_slice(&input[anchor..]);

    if out.len() < budget { Some(out) } else { None }
}

#[inline]
fn write_lz_length_ext(out: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        out.push(255);
        extra -= 255;
    }

    out.push(extra as u8);
}

fn decompress_lz_payload(src: &[u8], expected_len: usize) -> Result<Vec<u8>, ClusterError> {
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;

    while pos < src.len() {
        let token = src[pos];
        pos += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = read_lz_length_ext(src, &mut pos, lit_len)?;
        }

        let lit_end = pos
            .checked_add(lit_len)
            .ok_or_else(|| ClusterError::Protocol {
                message: "LZ literal length overflow".into(),
            })?;
        if lit_end > src.len() {
            return Err(ClusterError::Protocol {
                message: "truncated LZ literals".into(),
            });
        }

        if out.len().saturating_add(lit_len) > expected_len {
            return Err(ClusterError::Protocol {
                message: "LZ literal run exceeds declared uncompressed length".into(),
            });
        }

        out.extend_from_slice(&src[pos..lit_end]);
        pos = lit_end;

        if pos == src.len() {
            if (token & 0x0f) != 0 {
                return Err(ClusterError::Protocol {
                    message: "truncated LZ match sequence at end of block".into(),
                });
            }
            break;
        }

        if pos + 2 > src.len() {
            return Err(ClusterError::Protocol {
                message: "truncated LZ match offset".into(),
            });
        }

        let offset = usize::from(u16::from_le_bytes([src[pos], src[pos + 1]]));
        pos += 2;

        if offset == 0 || offset > out.len() {
            return Err(ClusterError::Protocol {
                message: format!(
                    "invalid LZ match offset {offset} at output pos {}",
                    out.len()
                ),
            });
        }

        let mut match_len = usize::from(token & 0x0f) + LZ_MIN_MATCH;
        if (token & 0x0f) == 15 {
            match_len = read_lz_length_ext(src, &mut pos, match_len)?;
        }

        if out.len().saturating_add(match_len) > expected_len {
            return Err(ClusterError::Protocol {
                message: "LZ match exceeds declared uncompressed length".into(),
            });
        }

        if offset >= match_len {
            let start = out.len() - offset;
            out.extend_from_within(start..start + match_len);
        } else {
            let mut remaining = match_len;
            while remaining > 0 {
                let take = remaining.min(offset);
                let start = out.len() - offset;
                out.extend_from_within(start..start + take);
                remaining -= take;
            }
        }
    }

    if out.len() != expected_len {
        return Err(ClusterError::Protocol {
            message: format!(
                "decompressed LZ chunk length {} != declared {}",
                out.len(),
                expected_len
            ),
        });
    }

    Ok(out)
}

#[inline]
fn read_lz_length_ext(src: &[u8], pos: &mut usize, mut acc: usize) -> Result<usize, ClusterError> {
    loop {
        if *pos >= src.len() {
            return Err(ClusterError::Protocol {
                message: "truncated LZ length extension".into(),
            });
        }

        let b = src[*pos];
        *pos += 1;
        acc = acc
            .checked_add(usize::from(b))
            .ok_or_else(|| ClusterError::Protocol {
                message: "LZ extended length overflow".into(),
            })?;

        if b < 255 {
            return Ok(acc);
        }
    }
}

fn read_digest(slice: &[u8]) -> Result<BlobDigest, ClusterError> {
    let arr: [u8; 32] = slice.try_into().map_err(|_| ClusterError::Protocol {
        message: "invalid digest slice length".into(),
    })?;
    Ok(BlobDigest::from_bytes(arr))
}

fn read_u32_le(slice: &[u8]) -> Result<u32, ClusterError> {
    let arr: [u8; 4] = slice.try_into().map_err(|_| ClusterError::Protocol {
        message: "invalid u32 slice length".into(),
    })?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(slice: &[u8]) -> Result<u64, ClusterError> {
    let arr: [u8; 8] = slice.try_into().map_err(|_| ClusterError::Protocol {
        message: "invalid u64 slice length".into(),
    })?;
    Ok(u64::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz_codec_roundtrips_structured_repetitive_and_incompressible_inputs() {
        let empty = compress_chunk(b"");
        assert_eq!(decompress_chunk(&empty).unwrap(), b"");

        let tiny = b"abc123";
        let tiny_enc = compress_chunk(tiny);
        assert_eq!(tiny_enc[0], CODEC_MODE_RAW);
        assert_eq!(decompress_chunk(&tiny_enc).unwrap(), tiny);

        let rle = vec![0x42u8; 64 * 1024];
        let rle_enc = compress_chunk(&rle);
        assert_eq!(rle_enc[0], CODEC_MODE_LZ);
        assert!(rle_enc.len() < 1024);
        assert_eq!(decompress_chunk(&rle_enc).unwrap(), rle);

        let mut structured = Vec::with_capacity(64 * 1024);
        for i in 0..2048u32 {
            let line = format!("R{i:04} n{a} n{b} 12.500k\n", a = i % 64, b = (i + 1) % 64);
            structured.extend_from_slice(line.as_bytes());
        }
        let s_enc = compress_chunk(&structured);
        assert_eq!(s_enc[0], CODEC_MODE_LZ);
        assert!(s_enc.len() * 2 < structured.len());
        assert_eq!(decompress_chunk(&s_enc).unwrap(), structured);

        let mut pseudo_random = vec![0u8; 32 * 1024];
        let mut x: u64 = 0x1234_5678_9abc_def0;
        for b in &mut pseudo_random {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = (x >> 56) as u8;
        }
        let r_enc = compress_chunk(&pseudo_random);
        assert_eq!(r_enc[0], CODEC_MODE_RAW);
        assert_eq!(r_enc.len(), pseudo_random.len() + CODEC_HEADER_LEN);
        assert_eq!(decompress_chunk(&r_enc).unwrap(), pseudo_random);
    }

    #[test]
    fn fastcdc_manifest_binary_roundtrip_and_reassembly() {
        let mut data = vec![0u8; 512 * 1024 + 137];
        let mut state: u64 = 0xdead_beef_cafe_babe;
        for byte in &mut data {
            state = state
                .wrapping_mul(2_862_933_555_777_941_757)
                .wrapping_add(3);
            *byte = (state >> 56) as u8;
        }

        let cfg = FastCdcConfig::fine_grained();
        let manifest = chunk_slice(&data, &cfg).expect("chunk_slice");
        assert!(manifest.chunks.len() > 8);

        for chunk in &manifest.chunks[..manifest.chunks.len() - 1] {
            assert!(chunk.raw_len as usize >= cfg.min_size);
            assert!(chunk.raw_len as usize <= cfg.max_size);
        }

        let encoded = manifest.to_bytes();
        assert!(ChunkedBlobManifest::is_manifest_bytes(&encoded));
        let decoded = ChunkedBlobManifest::from_bytes(&encoded).expect("decode manifest");
        assert_eq!(decoded, manifest);

        let rebuilt = reassemble_from_chunks(&decoded, |c| {
            c.slice(&data)
                .map(|s| s.to_vec())
                .ok_or_else(|| ClusterError::Protocol {
                    message: "missing test chunk".into(),
                })
        })
        .expect("reassemble");
        assert_eq!(rebuilt, data);
    }
}
