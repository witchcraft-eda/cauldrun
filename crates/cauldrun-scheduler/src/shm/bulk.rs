//! Zero-copy cross-process bulk payload shared-memory arena ([`ShmBulkArena`]).
#![deny(unsafe_op_in_unsafe_fn)]

use super::ShmRegion;
use cauldrun_core::shm::{SHM_KIND_BULK, ShmError, checked_shm_bulk_total_bytes};
use std::sync::atomic::Ordering;

/// Zero-copy cross-process bulk payload arena for exchanging `100 MiB+` waveforms, matrices, or
/// physical-verification mask tiles directly in shared RAM without copies or loopback sockets.
///
/// Uses atomic `publish(valid_len)` / `published_seq()` / `acknowledge(seq)` handshakes in the
/// 192-byte control header so producer and consumer processes synchronize strictly zero-copy.
#[derive(Debug)]
pub struct ShmBulkArena {
    region: ShmRegion,
    payload_capacity: usize,
}

impl ShmBulkArena {
    /// Create a new zero-copy [`ShmBulkArena`] holding up to `payload_capacity` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] or [`ShmError::OsError`].
    pub fn create(name: &str, payload_capacity: usize) -> Result<Self, ShmError> {
        let total = checked_shm_bulk_total_bytes(payload_capacity).ok_or_else(|| {
            ShmError::InvalidArgument {
                message: "ShmBulkArena payload_capacity must be > 0".into(),
            }
        })?;

        let region = ShmRegion::create(name, total)?;
        region.header().init(SHM_KIND_BULK, payload_capacity as u64);

        Ok(Self {
            region,
            payload_capacity,
        })
    }

    /// Open an existing zero-copy [`ShmBulkArena`] created by another process and verify its
    /// header and capacity.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`], [`ShmError::OsError`], or [`ShmError::CorruptHeader`].
    pub fn open(name: &str, payload_capacity: usize) -> Result<Self, ShmError> {
        let total = checked_shm_bulk_total_bytes(payload_capacity).ok_or_else(|| {
            ShmError::InvalidArgument {
                message: "ShmBulkArena payload_capacity must be > 0".into(),
            }
        })?;

        let region = ShmRegion::open(name, total)?;
        region
            .header()
            .validate(SHM_KIND_BULK, payload_capacity as u64)?;

        Ok(Self {
            region,
            payload_capacity,
        })
    }

    /// Shared-memory segment name.
    #[inline]
    pub fn name(&self) -> &str {
        self.region.name()
    }

    /// Maximum payload capacity in bytes.
    #[inline]
    pub const fn payload_capacity(&self) -> usize {
        self.payload_capacity
    }

    /// Return `true` if `2 MiB` huge pages were applied or advised on this arena's OS mapping
    /// (`MADV_HUGEPAGE` on Linux when `>= 2 MiB`; best-effort `SEC_LARGE_PAGES` on Windows;
    /// macOS applies best-effort `MADV_WILLNEED` prefaulting while reporting `false`).
    #[inline]
    pub const fn uses_huge_pages(&self) -> bool {
        self.region.uses_huge_pages()
    }

    /// Mutably borrow the shared payload buffer for zero-copy writing prior to [`Self::publish`].
    #[inline]
    pub fn payload_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self.region` owns `SHM_HEADER_BYTES + payload_capacity` mapped bytes and
        // `&mut self` guarantees exclusive access on this process side.
        unsafe { std::slice::from_raw_parts_mut(self.region.data_ptr(), self.payload_capacity) }
    }

    /// Publish `valid_len` written bytes to the consumer process with `Release` ordering,
    /// returning the new monotonic publication sequence number.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::MessageTooLarge`] if `valid_len > self.payload_capacity`.
    pub fn publish(&self, valid_len: usize) -> Result<u64, ShmError> {
        if valid_len > self.payload_capacity {
            return Err(ShmError::MessageTooLarge {
                len: valid_len,
                capacity: self.payload_capacity,
            });
        }

        let hdr = self.region.header();
        hdr.set_write_pos(valid_len as u64, Ordering::Relaxed);
        let next = hdr.next_seq(Ordering::Relaxed).wrapping_add(1);
        hdr.set_next_seq(next, Ordering::Release);
        Ok(next)
    }

    /// Poll the consumer's latest published `(seq, valid_len)` with `Acquire` ordering.
    #[inline]
    pub fn published(&self) -> (u64, usize) {
        let hdr = self.region.header();
        let seq = hdr.next_seq(Ordering::Acquire);
        let len = (hdr.write_pos(Ordering::Relaxed) as usize).min(self.payload_capacity);
        (seq, len)
    }

    /// Borrow the first `valid_len` published bytes strictly zero-copy after observing a new
    /// sequence number from [`Self::published`].
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `valid_len > self.payload_capacity`.
    #[inline]
    pub fn payload_slice(&self, valid_len: usize) -> Result<&[u8], ShmError> {
        if valid_len > self.payload_capacity {
            return Err(ShmError::InvalidArgument {
                message: format!(
                    "requested slice {valid_len} exceeds SHM bulk capacity {}",
                    self.payload_capacity
                ),
            });
        }

        // SAFETY: Caller synchronized via `published()` `Acquire` load and `valid_len` is in-bounds.
        Ok(unsafe { std::slice::from_raw_parts(self.region.data_ptr(), valid_len) })
    }

    /// Acknowledge consumption of publication `seq` with `Release` ordering.
    #[inline]
    pub fn acknowledge(&self, seq: u64) {
        self.region.header().set_ack_seq(seq, Ordering::Release);
    }

    /// Read the latest consumer acknowledgment sequence number with `Acquire` ordering.
    #[inline]
    pub fn acknowledged_seq(&self) -> u64 {
        self.region.header().ack_seq(Ordering::Acquire)
    }
}
