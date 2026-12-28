//! Lock-free SPSC shared-memory message ring ([`ShmRing`]) with AVX-512 non-temporal streaming stores.
#![deny(unsafe_op_in_unsafe_fn)]

use super::ShmRegion;
use crate::scheduler::CachePadded;
use cauldrun_core::shm::{
    SHM_FRAME_HEADER_BYTES, SHM_KIND_RING, ShmError, aligned_frame_bytes,
    checked_shm_ring_total_bytes, decode_frame_header, encode_frame_header, ring_read_bytes,
    ring_write_bytes,
};
use std::sync::atomic::{AtomicU64, Ordering};

/// Default ring capacity / bulk transfer threshold (`48 MiB`, matching `L3 / 2` on 96 MiB 3D
/// V-Cache Zen 5) above which `ShmRing` switches to AVX-512 non-temporal streaming stores
/// (`_mm512_stream_si512` / `vmovntdq` + `_mm_sfence()`) when `avx512f` is runtime-detected.
const DEFAULT_SHM_NT_THRESHOLD_BYTES: usize = 48 * 1024 * 1024;

/// Minimum auto-tuned non-temporal threshold (`16 MiB`, matching `L3 / 2` on 32 MiB Zen 5).
const MIN_SHM_NT_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

/// Minimum single-frame payload size (`4 KiB`) before issuing non-temporal streaming stores and
/// an `_mm_sfence()` barrier inside `ShmRing::try_send`.
const MIN_NT_PAYLOAD_BYTES: usize = 4096;

#[inline]
fn shm_nontemporal_threshold_bytes() -> usize {
    let l3 = crate::topology::HardwareTopology::host_l3_cache_bytes();
    if l3 > 0 {
        (l3 / 2).max(MIN_SHM_NT_THRESHOLD_BYTES)
    } else {
        DEFAULT_SHM_NT_THRESHOLD_BYTES
    }
}

#[inline]
fn detect_avx512f() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// Copy `len` bytes from `src` to `dst` using AVX-512 non-temporal streaming stores (`vmovntdq`)
/// for all 64-byte-aligned interior cache lines, bypassing Read-For-Ownership (RFO) cache
/// allocation on large Zen 5 shared-memory rings.
///
/// Caller MUST issue [`sfence_nontemporal`] before publishing any atomic `Release` cursor that
/// makes the written bytes visible to another thread or process.
///
/// # Safety
/// - `avx512f` must be supported by the host CPU.
/// - `src` must be valid for `len` readable bytes, `dst` must be valid for `len` writable bytes,
///   and the two regions must not overlap.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
unsafe fn copy_nontemporal_avx512_no_fence(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_stream_si512};

    if len < 128 {
        // SAFETY: Caller guarantees valid non-overlapping `src` and `dst` of `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }

    let prefix = dst.align_offset(64).min(len);
    if prefix > 0 {
        // SAFETY: `prefix <= len` bytes at the start of valid non-overlapping `src`/`dst`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, prefix) };
    }

    // SAFETY: Advancing both pointers by `prefix <= len` stays within bounds; `d` is now 64-byte aligned.
    let mut s = unsafe { src.add(prefix) };
    let mut d = unsafe { dst.add(prefix) };
    let mut rem = len - prefix;

    // 4x unrolled 512-bit streaming stores (256 B/iter) saturate Zen 5 write-combining buffers.
    while rem >= 256 {
        // SAFETY: `s..s+256` is readable (unaligned load allowed by `_mm512_loadu_si512`);
        // `d..d+256` is 64-byte aligned and writable within the caller-owned slice.
        unsafe {
            let v0 = _mm512_loadu_si512(s.cast::<__m512i>());
            let v1 = _mm512_loadu_si512(s.add(64).cast::<__m512i>());
            let v2 = _mm512_loadu_si512(s.add(128).cast::<__m512i>());
            let v3 = _mm512_loadu_si512(s.add(192).cast::<__m512i>());
            _mm512_stream_si512(d.cast::<__m512i>(), v0);
            _mm512_stream_si512(d.add(64).cast::<__m512i>(), v1);
            _mm512_stream_si512(d.add(128).cast::<__m512i>(), v2);
            _mm512_stream_si512(d.add(192).cast::<__m512i>(), v3);
            s = s.add(256);
            d = d.add(256);
        }
        rem -= 256;
    }

    while rem >= 64 {
        // SAFETY: `s..s+64` is readable and `d..d+64` is 64-byte aligned and writable.
        unsafe {
            let v = _mm512_loadu_si512(s.cast::<__m512i>());
            _mm512_stream_si512(d.cast::<__m512i>(), v);
            s = s.add(64);
            d = d.add(64);
        }
        rem -= 64;
    }

    if rem > 0 {
        // SAFETY: Trailing `rem < 64` bytes within valid non-overlapping `s` and `d`.
        unsafe { std::ptr::copy_nonoverlapping(s, d, rem) };
    }
}

/// Write `src` into circular buffer `ring` starting at monotonic cursor `pos` using AVX-512
/// non-temporal streaming stores followed by an `_mm_sfence()` global visibility fence.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
unsafe fn ring_write_bytes_nontemporal_avx512(ring: &mut [u8], pos: u64, src: &[u8]) {
    let cap = ring.len();
    let start = (pos as usize) & (cap - 1);
    let len = src.len();
    let base = ring.as_mut_ptr();

    if let Some(end) = start.checked_add(len)
        && end <= cap
    {
        // SAFETY: Caller guarantees `avx512f`; `start + len <= cap` so `[start..end)` is valid and
        // disjoint from `src` (`&mut [u8]` vs `&[u8]`).
        unsafe { copy_nontemporal_avx512_no_fence(base.add(start), src.as_ptr(), len) };
    } else {
        let first = cap - start;
        // SAFETY: Wrap-around split `[start..cap)` (`first` bytes) and `[0..len - first)`.
        unsafe {
            copy_nontemporal_avx512_no_fence(base.add(start), src.as_ptr(), first);
            copy_nontemporal_avx512_no_fence(base, src.as_ptr().add(first), len - first);
        }
    }

    // SAFETY: Orders all preceding non-temporal WC stores globally before the subsequent atomic
    // `Release` store on `ShmRingHeader::write_pos`.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// Lock-free single-producer / single-consumer (SPSC) zero-copy shared-memory IPC message ring
/// backed by [`ShmRegion`].
///
/// Transfers arbitrarily framed payloads across isolated OS processes at pure RAM bandwidth
/// without syscalls or loopback TCP copies. Local monotonic cursor shadows (`cached_read_pos` /
/// `cached_write_pos`) eliminate cross-core MESI cacheline bouncing on steady-state streaming.
#[derive(Debug)]
pub struct ShmRing {
    region: ShmRegion,
    data_capacity: usize,
    nt_threshold: usize,
    avx512f: bool,
    use_nontemporal: bool,
    cached_read_pos: CachePadded<AtomicU64>,
    cached_write_pos: CachePadded<AtomicU64>,
}

impl ShmRing {
    /// Create and initialize a new [`ShmRing`] with power-of-two `data_capacity` (`>= 4 KiB`).
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `data_capacity` is not a power of two `>= 4096`
    /// or [`ShmError::OsError`] on OS shared-memory failure.
    pub fn create(name: &str, data_capacity: usize) -> Result<Self, ShmError> {
        let total = checked_shm_ring_total_bytes(data_capacity).ok_or_else(|| {
            ShmError::InvalidArgument {
                message: format!(
                    "ShmRing data_capacity {data_capacity} must be a power of two >= 4096"
                ),
            }
        })?;

        let region = ShmRegion::create(name, total)?;
        region.header().init(SHM_KIND_RING, data_capacity as u64);
        let nt_threshold = shm_nontemporal_threshold_bytes();
        let avx512f = detect_avx512f();
        let use_nontemporal = avx512f && data_capacity >= nt_threshold;

        Ok(Self {
            region,
            data_capacity,
            nt_threshold,
            avx512f,
            use_nontemporal,
            cached_read_pos: CachePadded::new(AtomicU64::new(0)),
            cached_write_pos: CachePadded::new(AtomicU64::new(0)),
        })
    }

    /// Attach to an existing [`ShmRing`] created by another process and validate its header.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`], [`ShmError::OsError`], or [`ShmError::CorruptHeader`].
    pub fn open(name: &str, data_capacity: usize) -> Result<Self, ShmError> {
        let total = checked_shm_ring_total_bytes(data_capacity).ok_or_else(|| {
            ShmError::InvalidArgument {
                message: format!(
                    "ShmRing data_capacity {data_capacity} must be a power of two >= 4096"
                ),
            }
        })?;

        let region = ShmRegion::open(name, total)?;
        let hdr = region.header();
        hdr.validate(SHM_KIND_RING, data_capacity as u64)?;
        let r_init = hdr.read_pos(Ordering::Acquire);
        let w_init = hdr.write_pos(Ordering::Acquire);
        let nt_threshold = shm_nontemporal_threshold_bytes();
        let avx512f = detect_avx512f();
        let use_nontemporal = avx512f && data_capacity >= nt_threshold;

        Ok(Self {
            region,
            data_capacity,
            nt_threshold,
            avx512f,
            use_nontemporal,
            cached_read_pos: CachePadded::new(AtomicU64::new(r_init)),
            cached_write_pos: CachePadded::new(AtomicU64::new(w_init)),
        })
    }

    /// Shared-memory segment name for passing to a peer process.
    #[inline]
    pub fn name(&self) -> &str {
        self.region.name()
    }

    /// Usable circular ring buffer capacity in bytes.
    #[inline]
    pub const fn data_capacity(&self) -> usize {
        self.data_capacity
    }

    /// Return `true` when this ring automatically uses AVX-512 non-temporal streaming stores
    /// (`_mm512_stream_si512` / `vmovntdq` + `_mm_sfence()`) to bypass Read-For-Ownership cache
    /// pollution on bulk transfers (`data_capacity >= L3 / 2`, e.g., `>= 48 MiB` on 96 MiB X3D).
    #[inline]
    pub const fn uses_nontemporal_stores(&self) -> bool {
        self.use_nontemporal
    }

    /// Return the auto-tuned byte threshold (`L3 / 2`, or `48 MiB` fallback) at which bulk
    /// transfers switch to AVX-512 non-temporal streaming stores when `avx512f` is available.
    #[inline]
    pub const fn nontemporal_threshold_bytes(&self) -> usize {
        self.nt_threshold
    }

    /// Explicitly override whether bulk payloads (`>= 4 KiB`) use AVX-512 non-temporal streaming
    /// stores (`vmovntdq` + `_mm_sfence()`). Enabling has effect only when `avx512f` is supported
    /// by the host CPU.
    #[must_use]
    #[inline]
    pub const fn with_nontemporal_stores(mut self, enable: bool) -> Self {
        self.use_nontemporal = enable && self.avx512f;
        self
    }

    /// Bytes currently unread in the ring.
    #[inline]
    pub fn unread_bytes(&self) -> usize {
        let hdr = self.region.header();
        let w = hdr.write_pos(Ordering::Acquire);
        let r = hdr.read_pos(Ordering::Acquire);
        w.saturating_sub(r) as usize
    }

    /// Non-blocking SPSC send of `(tag, payload)`, returning the monotonic sequence number.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::MessageTooLarge`] if the framed payload cannot fit in `data_capacity`,
    /// or [`ShmError::Full`] if the consumer has not drained enough bytes yet.
    pub fn try_send(&self, tag: u32, payload: &[u8]) -> Result<u64, ShmError> {
        let frame_bytes = aligned_frame_bytes(payload.len()).ok_or(ShmError::MessageTooLarge {
            len: payload.len(),
            capacity: self.data_capacity,
        })?;

        if frame_bytes > self.data_capacity || payload.len() > u32::MAX as usize {
            return Err(ShmError::MessageTooLarge {
                len: payload.len(),
                capacity: self.data_capacity.saturating_sub(SHM_FRAME_HEADER_BYTES),
            });
        }

        let hdr = self.region.header();
        let w = hdr.write_pos(Ordering::Relaxed);
        let mut r = self.cached_read_pos.load(Ordering::Relaxed);
        let mut free = self
            .data_capacity
            .saturating_sub(w.saturating_sub(r) as usize);

        if frame_bytes > free {
            r = hdr.read_pos(Ordering::Acquire);
            self.cached_read_pos.store(r, Ordering::Relaxed);
            free = self
                .data_capacity
                .saturating_sub(w.saturating_sub(r) as usize);
            if frame_bytes > free {
                return Err(ShmError::Full);
            }
        }

        let seq = hdr.next_seq(Ordering::Relaxed);
        let frame_hdr = encode_frame_header(payload.len() as u32, tag, seq);

        // SAFETY: Producer exclusively owns the byte range `[w, w + frame_bytes)` because
        // `used + frame_bytes <= data_capacity` and the consumer only reads `< w`.
        let ring_mut =
            unsafe { std::slice::from_raw_parts_mut(self.region.data_ptr(), self.data_capacity) };
        let start = (w as usize) & (self.data_capacity - 1);
        let stream_nt = self.use_nontemporal && payload.len() >= MIN_NT_PAYLOAD_BYTES;

        if stream_nt {
            if start + SHM_FRAME_HEADER_BYTES <= self.data_capacity {
                ring_mut[start..start + SHM_FRAME_HEADER_BYTES].copy_from_slice(&frame_hdr);
            } else {
                ring_write_bytes(ring_mut, w, &frame_hdr);
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            {
                // SAFETY: `self.avx512f` was verified at ring construction via runtime CPUID;
                // `ring_write_bytes_nontemporal_avx512` issues `_mm_sfence()` before we publish
                // `write_pos` with `Ordering::Release` below.
                unsafe {
                    ring_write_bytes_nontemporal_avx512(
                        ring_mut,
                        w.wrapping_add(SHM_FRAME_HEADER_BYTES as u64),
                        payload,
                    );
                }
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            {
                ring_write_bytes(
                    ring_mut,
                    w.wrapping_add(SHM_FRAME_HEADER_BYTES as u64),
                    payload,
                );
            }
        } else {
            let contiguous_len = SHM_FRAME_HEADER_BYTES + payload.len();
            if start + contiguous_len <= self.data_capacity {
                ring_mut[start..start + SHM_FRAME_HEADER_BYTES].copy_from_slice(&frame_hdr);
                let p_start = start + SHM_FRAME_HEADER_BYTES;
                ring_mut[p_start..p_start + payload.len()].copy_from_slice(payload);
            } else {
                ring_write_bytes(ring_mut, w, &frame_hdr);
                ring_write_bytes(
                    ring_mut,
                    w.wrapping_add(SHM_FRAME_HEADER_BYTES as u64),
                    payload,
                );
            }
        }

        hdr.set_next_seq(seq.wrapping_add(1), Ordering::Relaxed);
        hdr.set_write_pos(w.wrapping_add(frame_bytes as u64), Ordering::Release);

        Ok(seq)
    }

    /// Non-blocking SPSC receive writing the next frame payload into `out` (reusing `out`'s
    /// capacity with zero redundant zero-fill), returning `Ok(Some((tag, seq)))` or `Ok(None)`
    /// when the ring is empty.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::CorruptHeader`] if a corrupted frame length exceeds available bytes.
    pub fn try_recv(&self, out: &mut Vec<u8>) -> Result<Option<(u32, u64)>, ShmError> {
        let hdr = self.region.header();
        let r = hdr.read_pos(Ordering::Relaxed);
        let mut w = self.cached_write_pos.load(Ordering::Relaxed);
        let mut avail = w.saturating_sub(r) as usize;

        if avail < SHM_FRAME_HEADER_BYTES {
            w = hdr.write_pos(Ordering::Acquire);
            self.cached_write_pos.store(w, Ordering::Relaxed);
            avail = w.saturating_sub(r) as usize;
            if avail == 0 {
                return Ok(None);
            }
            if avail < SHM_FRAME_HEADER_BYTES {
                return Err(ShmError::CorruptHeader {
                    message: "truncated frame header in SHM ring".into(),
                });
            }
        }

        // SAFETY: Consumer exclusively reads `[r, w)` published with `Release` by the producer.
        let ring =
            unsafe { std::slice::from_raw_parts(self.region.data_ptr(), self.data_capacity) };
        let start = (r as usize) & (self.data_capacity - 1);

        let mut raw_hdr = [0u8; SHM_FRAME_HEADER_BYTES];
        if start + SHM_FRAME_HEADER_BYTES <= self.data_capacity {
            raw_hdr.copy_from_slice(&ring[start..start + SHM_FRAME_HEADER_BYTES]);
        } else {
            ring_read_bytes(ring, r, &mut raw_hdr);
        }
        let (payload_len_u32, tag, seq) = decode_frame_header(&raw_hdr);
        let payload_len = payload_len_u32 as usize;

        let frame_bytes =
            aligned_frame_bytes(payload_len).ok_or_else(|| ShmError::CorruptHeader {
                message: "frame length overflow in SHM ring".into(),
            })?;

        if frame_bytes > avail {
            // Refresh producer write cursor once in case `cached_write_pos` lagged behind.
            w = hdr.write_pos(Ordering::Acquire);
            self.cached_write_pos.store(w, Ordering::Relaxed);
            avail = w.saturating_sub(r) as usize;
        }

        if frame_bytes > avail || frame_bytes > self.data_capacity {
            return Err(ShmError::CorruptHeader {
                message: format!("SHM frame size {frame_bytes} exceeds available bytes {avail}"),
            });
        }

        out.clear();
        out.reserve(payload_len);
        let p_start = (start + SHM_FRAME_HEADER_BYTES) & (self.data_capacity - 1);
        if p_start + payload_len <= self.data_capacity {
            out.extend_from_slice(&ring[p_start..p_start + payload_len]);
        } else {
            let first = self.data_capacity - p_start;
            out.extend_from_slice(&ring[p_start..self.data_capacity]);
            out.extend_from_slice(&ring[..payload_len - first]);
        }

        hdr.set_ack_seq(seq.wrapping_add(1), Ordering::Relaxed);
        hdr.set_read_pos(r.wrapping_add(frame_bytes as u64), Ordering::Release);

        Ok(Some((tag, seq)))
    }
}
