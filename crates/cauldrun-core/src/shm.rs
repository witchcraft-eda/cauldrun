//! Portable `#![no_std]`, `#![forbid(unsafe_code)]` shared-memory IPC ring layout, header
//! verification, and bounds-checked wrap-around slice arithmetic.
//!
//! Used by `cauldrun-scheduler::shm` to map zero-copy shared-memory arenas across isolated local
//! processes (for sandboxed device-model workers and high-bandwidth waveform / mask-tile IPC)
//! while keeping every offset, alignment, and wrap-around calculation strictly verified under
//! Miri (`-Zmiri-strict-provenance`).
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
use alloc::string::String;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Magic header identifying an initialized Cauldrun shared-memory IPC region (`"CAULDRSH"`).
pub const SHM_RING_MAGIC: u64 = 0x4341_554C_4452_5348;

/// Wire layout version of [`ShmRingHeader`].
pub const SHM_RING_VERSION: u32 = 1;

/// Minimum ring data capacity (`4 KiB`, must be a power of two).
pub const SHM_MIN_CAPACITY_BYTES: usize = 4096;

/// Cacheline alignment (`64` bytes) separating header metadata, producer cursor, and consumer
/// cursor to eliminate false sharing across CPU cores.
pub const SHM_HEADER_ALIGN: usize = 64;

/// Total byte size of [`ShmRingHeader`] (`192` bytes = three 64-byte cache lines).
pub const SHM_HEADER_BYTES: usize = core::mem::size_of::<ShmRingHeader>();

/// Byte size of the per-frame header (`len: u32`, `tag: u32`, `seq: u64`) prepended to each
/// message in the SPSC ring (`16` bytes).
pub const SHM_FRAME_HEADER_BYTES: usize = 16;

/// Errors returned by shared-memory IPC layout validation and ring operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ShmError {
    /// Invalid region name, capacity, or argument.
    #[error("invalid shared-memory argument: {message}")]
    InvalidArgument {
        /// Human-readable explanation of the invalid argument.
        #[cfg(feature = "alloc")]
        message: String,
        /// Static diagnostic for `no_std` builds without `alloc`.
        #[cfg(not(feature = "alloc"))]
        message: &'static str,
    },

    /// Shared-memory header magic, version, or capacity did not match expected layout.
    #[error("corrupt or incompatible shared-memory header: {message}")]
    CorruptHeader {
        /// Diagnostic explaining the header mismatch.
        #[cfg(feature = "alloc")]
        message: String,
        /// Static diagnostic for `no_std` builds without `alloc`.
        #[cfg(not(feature = "alloc"))]
        message: &'static str,
    },

    /// SPSC ring does not have enough free space for this frame right now.
    #[error("shared-memory ring is full")]
    Full,

    /// Payload exceeds the maximum single-frame capacity of the ring.
    #[error("message length {len} exceeds ring capacity {capacity}")]
    MessageTooLarge {
        /// Requested message payload length in bytes.
        len: usize,
        /// Maximum usable ring capacity in bytes.
        capacity: usize,
    },

    /// Underlying OS shared-memory creation, open, resize, or mapping failed.
    #[error("OS shared-memory error: {message}")]
    OsError {
        /// OS diagnostic message.
        #[cfg(feature = "alloc")]
        message: String,
        /// Static diagnostic for `no_std` builds without `alloc`.
        #[cfg(not(feature = "alloc"))]
        message: &'static str,
    },
}

#[repr(C, align(64))]
struct ShmMetaLine {
    magic: AtomicU64,
    version: AtomicU32,
    kind: AtomicU32,
    data_capacity: AtomicU64,
    _pad: [u8; 40],
}

#[repr(C, align(64))]
struct ShmProducerLine {
    write_pos: AtomicU64,
    next_seq: AtomicU64,
    _pad: [u8; 48],
}

#[repr(C, align(64))]
struct ShmConsumerLine {
    read_pos: AtomicU64,
    ack_seq: AtomicU64,
    _pad: [u8; 48],
}

/// Three-cacheline (`192`-byte) shared-memory IPC control header mapped at byte offset `0` of
/// every [`crate::shm`] region.
///
/// Separate 64-byte cache lines isolate immutable metadata, producer atomic state (`write_pos` /
/// `next_seq`), and consumer atomic state (`read_pos` / `ack_seq`).
#[repr(C, align(64))]
pub struct ShmRingHeader {
    meta: ShmMetaLine,
    producer: ShmProducerLine,
    consumer: ShmConsumerLine,
}

const _: () = assert!(core::mem::size_of::<ShmRingHeader>() == 192);
const _: () = assert!(core::mem::align_of::<ShmRingHeader>() == 64);

/// Region role encoded in [`ShmRingHeader`].
pub const SHM_KIND_RING: u32 = 1;

/// Region role for zero-copy bulk payload buffers (`ShmBulkRegion`).
pub const SHM_KIND_BULK: u32 = 2;

impl ShmRingHeader {
    /// Initialize a freshly mapped zeroed header for `kind` and `data_capacity`, publishing
    /// [`SHM_RING_MAGIC`] with `Release` ordering last so readers synchronize cleanly.
    pub fn init(&self, kind: u32, data_capacity: u64) {
        self.meta.version.store(SHM_RING_VERSION, Ordering::Relaxed);
        self.meta.kind.store(kind, Ordering::Relaxed);
        self.meta
            .data_capacity
            .store(data_capacity, Ordering::Relaxed);
        self.producer.write_pos.store(0, Ordering::Relaxed);
        self.producer.next_seq.store(0, Ordering::Relaxed);
        self.consumer.read_pos.store(0, Ordering::Relaxed);
        self.consumer.ack_seq.store(0, Ordering::Relaxed);
        self.meta.magic.store(SHM_RING_MAGIC, Ordering::Release);
    }

    /// Validate that this header was initialized with [`SHM_RING_MAGIC`], [`SHM_RING_VERSION`],
    /// `expected_kind`, and `expected_capacity`.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::CorruptHeader`] if any header field mismatches.
    pub fn validate(&self, expected_kind: u32, expected_capacity: u64) -> Result<(), ShmError> {
        let magic = self.meta.magic.load(Ordering::Acquire);
        if magic != SHM_RING_MAGIC {
            return Err(corrupt_err("invalid SHM magic"));
        }

        let version = self.meta.version.load(Ordering::Relaxed);
        if version != SHM_RING_VERSION {
            return Err(corrupt_err("unsupported SHM version"));
        }

        let kind = self.meta.kind.load(Ordering::Relaxed);
        if kind != expected_kind {
            return Err(corrupt_err("SHM region kind mismatch"));
        }

        let cap = self.meta.data_capacity.load(Ordering::Relaxed);
        if cap != expected_capacity {
            return Err(corrupt_err("SHM region capacity mismatch"));
        }

        Ok(())
    }

    /// Monotonic byte offset written by the producer.
    #[inline]
    pub fn write_pos(&self, order: Ordering) -> u64 {
        self.producer.write_pos.load(order)
    }

    /// Update monotonic producer byte offset.
    #[inline]
    pub fn set_write_pos(&self, pos: u64, order: Ordering) {
        self.producer.write_pos.store(pos, order);
    }

    /// Producer publication sequence number (used by both ring frames and bulk handshakes).
    #[inline]
    pub fn next_seq(&self, order: Ordering) -> u64 {
        self.producer.next_seq.load(order)
    }

    /// Update producer sequence number.
    #[inline]
    pub fn set_next_seq(&self, seq: u64, order: Ordering) {
        self.producer.next_seq.store(seq, order);
    }

    /// Monotonic byte offset consumed by the consumer.
    #[inline]
    pub fn read_pos(&self, order: Ordering) -> u64 {
        self.consumer.read_pos.load(order)
    }

    /// Update monotonic consumer byte offset.
    #[inline]
    pub fn set_read_pos(&self, pos: u64, order: Ordering) {
        self.consumer.read_pos.store(pos, order);
    }

    /// Consumer acknowledgment sequence number.
    #[inline]
    pub fn ack_seq(&self, order: Ordering) -> u64 {
        self.consumer.ack_seq.load(order)
    }

    /// Update consumer acknowledgment sequence number.
    #[inline]
    pub fn set_ack_seq(&self, seq: u64, order: Ordering) {
        self.consumer.ack_seq.store(seq, order);
    }

    /// Capacity of the data region in bytes.
    #[inline]
    pub fn data_capacity(&self) -> u64 {
        self.meta.data_capacity.load(Ordering::Relaxed)
    }
}

/// Checked total byte length (`SHM_HEADER_BYTES + data_capacity`) for an SPSC shared-memory ring.
///
/// Requires `data_capacity >= SHM_MIN_CAPACITY_BYTES` and `data_capacity.is_power_of_two()`.
#[inline]
pub const fn checked_shm_ring_total_bytes(data_capacity: usize) -> Option<usize> {
    if data_capacity < SHM_MIN_CAPACITY_BYTES || !data_capacity.is_power_of_two() {
        return None;
    }

    SHM_HEADER_BYTES.checked_add(data_capacity)
}

/// Checked total byte length (`SHM_HEADER_BYTES + payload_bytes`) for a zero-copy bulk SHM arena.
#[inline]
pub const fn checked_shm_bulk_total_bytes(payload_bytes: usize) -> Option<usize> {
    if payload_bytes == 0 {
        return None;
    }

    SHM_HEADER_BYTES.checked_add(payload_bytes)
}

/// Total 8-byte-aligned ring footprint of a frame carrying `payload_len` bytes, or `None` on
/// overflow.
#[inline]
pub const fn aligned_frame_bytes(payload_len: usize) -> Option<usize> {
    let Some(raw) = SHM_FRAME_HEADER_BYTES.checked_add(payload_len) else {
        return None;
    };

    raw.checked_next_multiple_of(8)
}

/// Compute the two contiguous byte ranges `((start1, len1), (start2, len2))` inside a circular
/// buffer of power-of-two `capacity` starting at monotonic cursor `pos` for `len` bytes.
#[inline]
pub const fn ring_wrap_segments(
    pos: u64,
    len: usize,
    capacity: usize,
) -> ((usize, usize), (usize, usize)) {
    let mask = capacity - 1;
    let start = (pos as usize) & mask;
    let first = capacity - start;

    if len <= first {
        ((start, len), (0, 0))
    } else {
        ((start, first), (0, len - first))
    }
}

/// Encode a 16-byte little-endian [`ShmRingHeader`] frame header `(payload_len, tag, seq)`.
#[inline]
pub fn encode_frame_header(payload_len: u32, tag: u32, seq: u64) -> [u8; SHM_FRAME_HEADER_BYTES] {
    let mut out = [0u8; SHM_FRAME_HEADER_BYTES];
    out[0..4].copy_from_slice(&payload_len.to_le_bytes());
    out[4..8].copy_from_slice(&tag.to_le_bytes());
    out[8..16].copy_from_slice(&seq.to_le_bytes());
    out
}

/// Decode a 16-byte little-endian frame header into `(payload_len, tag, seq)`.
#[inline]
pub const fn decode_frame_header(raw: &[u8; SHM_FRAME_HEADER_BYTES]) -> (u32, u32, u64) {
    let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let tag = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let seq = u64::from_le_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    (len, tag, seq)
}

/// Copy `src` into circular buffer `ring` starting at monotonic offset `pos`.
#[inline]
pub fn ring_write_bytes(ring: &mut [u8], pos: u64, src: &[u8]) {
    let ((s1, l1), (s2, l2)) = ring_wrap_segments(pos, src.len(), ring.len());
    ring[s1..s1 + l1].copy_from_slice(&src[..l1]);
    if l2 > 0 {
        ring[s2..s2 + l2].copy_from_slice(&src[l1..l1 + l2]);
    }
}

/// Copy `dst.len()` bytes out of circular buffer `ring` starting at monotonic offset `pos`.
#[inline]
pub fn ring_read_bytes(ring: &[u8], pos: u64, dst: &mut [u8]) {
    let ((s1, l1), (s2, l2)) = ring_wrap_segments(pos, dst.len(), ring.len());
    dst[..l1].copy_from_slice(&ring[s1..s1 + l1]);
    if l2 > 0 {
        dst[l1..l1 + l2].copy_from_slice(&ring[s2..s2 + l2]);
    }
}

fn corrupt_err(msg: &'static str) -> ShmError {
    ShmError::CorruptHeader {
        #[cfg(feature = "alloc")]
        message: String::from(msg),
        #[cfg(not(feature = "alloc"))]
        message: msg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_header_validation_and_wrap_around_ring_io_work_under_miri() {
        let header = ShmRingHeader {
            meta: ShmMetaLine {
                magic: AtomicU64::new(0),
                version: AtomicU32::new(0),
                kind: AtomicU32::new(0),
                data_capacity: AtomicU64::new(0),
                _pad: [0; 40],
            },
            producer: ShmProducerLine {
                write_pos: AtomicU64::new(0),
                next_seq: AtomicU64::new(0),
                _pad: [0; 48],
            },
            consumer: ShmConsumerLine {
                read_pos: AtomicU64::new(0),
                ack_seq: AtomicU64::new(0),
                _pad: [0; 48],
            },
        };

        assert!(header.validate(SHM_KIND_RING, 4096).is_err());
        header.init(SHM_KIND_RING, 4096);
        assert!(header.validate(SHM_KIND_RING, 4096).is_ok());
        assert!(header.validate(SHM_KIND_BULK, 4096).is_err());
        assert!(header.validate(SHM_KIND_RING, 8192).is_err());

        assert_eq!(checked_shm_ring_total_bytes(4096), Some(192 + 4096));
        assert_eq!(checked_shm_ring_total_bytes(4095), None);
        assert_eq!(checked_shm_ring_total_bytes(6000), None);
        assert_eq!(checked_shm_bulk_total_bytes(0), None);
        assert_eq!(checked_shm_bulk_total_bytes(1024), Some(192 + 1024));

        // Wrap-around write and read across the end of a 64-byte ring.
        let mut ring = [0u8; 64];
        let payload = *b"hello-wrap-around-shm!";
        ring_write_bytes(&mut ring, 54, &payload);

        let mut recovered = [0u8; 22];
        ring_read_bytes(&ring, 54, &mut recovered);
        assert_eq!(recovered, payload);

        let hdr = encode_frame_header(1234, 7, 99);
        assert_eq!(decode_frame_header(&hdr), (1234, 7, 99));
        assert_eq!(aligned_frame_bytes(1), Some(24));
        assert_eq!(aligned_frame_bytes(8), Some(24));
        assert_eq!(aligned_frame_bytes(usize::MAX), None);
    }
}
