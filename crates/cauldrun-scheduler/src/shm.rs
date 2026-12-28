//! Cross-platform zero-copy local shared-memory IPC arena ([`ShmRegion`], [`ShmRing`], and
//! [`ShmBulkArena`]) for high-bandwidth same-host process isolation without loopback TCP copies.
//!
//! - **macOS & Linux:** POSIX `shm_open` / `ftruncate` / `mmap(MAP_SHARED)` / `munmap` /
//!   `shm_unlink` (zero external dependencies; enforces POSIX macOS `<= 30`-byte segment names).
//! - **Windows:** Win32 `CreateFileMappingW` / `OpenFileMappingW` / `MapViewOfFile` /
//!   `UnmapViewOfFile` / `CloseHandle`.
//! - **Miri:** Safe in-process registry backing for strict-provenance verification.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::scheduler::CachePadded;
use cauldrun_core::shm::{
    SHM_ARBITER_PAGE_BYTES, SHM_FRAME_HEADER_BYTES, SHM_HEADER_BYTES, SHM_KIND_BULK, SHM_KIND_RING,
    ShmArbiterPage, ShmArbiterSnapshot, ShmError, ShmRingHeader, aligned_frame_bytes,
    checked_shm_bulk_total_bytes, checked_shm_ring_total_bytes, decode_frame_header,
    encode_frame_header, ring_read_bytes, ring_write_bytes,
};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Maximum sanitized shared-memory identifier length (`28` ASCII bytes, leaving room for a
/// leading `/` within macOS's `PSHMNAMLEN = 31` limit).
pub const MAX_SHM_NAME_LEN: usize = 28;

/// Minimum mapping size (`2 MiB`) at which `ShmBulkArena` / `ShmRegion` requests OS huge-page
/// or prefault VM advice (`MADV_HUGEPAGE` on Linux; best-effort `MADV_WILLNEED` prefault on
/// macOS; best-effort `SEC_LARGE_PAGES` / `FILE_MAP_LARGE_PAGES` fallback on Windows).
#[cfg(all(
    any(target_os = "linux", target_os = "macos", target_os = "windows"),
    not(miri)
))]
const SHM_HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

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

fn validate_shm_name(name: &str) -> Result<String, ShmError> {
    let trimmed = name.trim_start_matches('/');
    if trimmed.is_empty()
        || trimmed.len() > MAX_SHM_NAME_LEN
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(ShmError::InvalidArgument {
            message: format!(
                "SHM name `{name}` must be 1..={MAX_SHM_NAME_LEN} ASCII [A-Za-z0-9._-] chars"
            ),
        });
    }

    Ok(trimmed.to_owned())
}

/// Raw OS-backed cross-process shared-memory mapping with RAII unmapping and owner cleanup.
pub struct ShmRegion {
    name: String,
    byte_len: usize,
    owner: bool,
    inner: PlatformShm,
}

// SAFETY: The mapped shared-memory region has a stable process-wide virtual address for the
// lifetime of `ShmRegion`; concurrent access to atomic headers/rings is synchronized by
// `ShmRing` / `ShmBulkArena` invariants.
unsafe impl Send for ShmRegion {}
// SAFETY: Concurrent shared references synchronize strictly via atomic `ShmRingHeader` cursors.
unsafe impl Sync for ShmRegion {}

impl ShmRegion {
    /// Create a brand-new OS shared-memory segment named `name` with `byte_len` zero-initialized
    /// bytes. The creating [`ShmRegion`] owns the segment and unlinks it automatically on `Drop`.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `name` or `byte_len` is invalid, or
    /// [`ShmError::OsError`] if OS shared-memory creation/mapping fails.
    pub fn create(name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0".into(),
            });
        }

        let inner = PlatformShm::create(&clean, byte_len)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: true,
            inner,
        })
    }

    /// Open an existing OS shared-memory segment previously created by another process (or the
    /// same process) with `byte_len` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError::InvalidArgument`] if `name` or `byte_len` is invalid, or
    /// [`ShmError::OsError`] if the segment does not exist or cannot be mapped.
    pub fn open(name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0".into(),
            });
        }

        let inner = PlatformShm::open(&clean, byte_len)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: false,
            inner,
        })
    }

    fn open_or_create(name: &str, byte_len: usize, unlink_on_drop: bool) -> Result<Self, ShmError> {
        let clean = validate_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::InvalidArgument {
                message: "SHM byte_len must be > 0".into(),
            });
        }

        let inner = PlatformShm::open_or_create(&clean, byte_len, unlink_on_drop)?;
        Ok(Self {
            name: clean,
            byte_len,
            owner: unlink_on_drop,
            inner,
        })
    }

    /// Sanitized shared-memory identifier passed to peer processes for [`Self::open`].
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Total mapped size in bytes.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Return `true` if this handle created the segment and will unlink it on `Drop`.
    #[inline]
    pub const fn is_owner(&self) -> bool {
        self.owner
    }

    /// Return `true` if OS `2 MiB` huge pages were applied or advised for this mapping
    /// (`MADV_HUGEPAGE` succeeded on Linux, or `SEC_LARGE_PAGES` / `FILE_MAP_LARGE_PAGES`
    /// succeeded on Windows). On macOS, `>= 2 MiB` mappings still apply best-effort
    /// `madvise(..., MADV_WILLNEED)` prefaulting while reporting `false` because XNU `shm_open`
    /// `MAP_SHARED` mappings do not back with 2 MiB superpages.
    #[inline]
    pub const fn uses_huge_pages(&self) -> bool {
        self.inner.uses_huge_pages()
    }

    /// Borrow the full mapped region as an immutable byte slice (caller must ensure no concurrent
    /// unsynchronized mutation from another process).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `inner.as_ptr()` is valid for `self.byte_len` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.inner.as_ptr(), self.byte_len) }
    }

    /// Mutably borrow the full mapped region (caller must ensure exclusive access while writing).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `inner.as_mut_ptr()` is valid for `self.byte_len` writable bytes and `&mut self`
        // guarantees no Rust aliases exist in this process.
        unsafe { std::slice::from_raw_parts_mut(self.inner.as_mut_ptr(), self.byte_len) }
    }

    #[inline]
    fn header(&self) -> &ShmRingHeader {
        debug_assert!(self.byte_len >= SHM_HEADER_BYTES);
        // SAFETY: OS `mmap` / `MapViewOfFile` returns page-aligned (>= 4096 B) pointers, which
        // strictly satisfy `align_of::<ShmRingHeader>() == 64`, and `byte_len >= 192`.
        unsafe { &*self.inner.as_ptr().cast::<ShmRingHeader>() }
    }

    #[inline]
    fn arbiter_page(&self) -> &ShmArbiterPage {
        debug_assert!(self.byte_len >= SHM_ARBITER_PAGE_BYTES);
        // SAFETY: OS `mmap` / `MapViewOfFile` (and Miri's 64-byte aligned backing) strictly
        // satisfy `align_of::<ShmArbiterPage>() == 64`, and `byte_len >= 4096`.
        unsafe { &*self.inner.as_ptr().cast::<ShmArbiterPage>() }
    }

    #[inline]
    fn data_ptr(&self) -> *mut u8 {
        // SAFETY: `self.byte_len > SHM_HEADER_BYTES` is enforced by callers (`ShmRing` /
        // `ShmBulkArena`).
        unsafe { self.inner.as_mut_ptr().add(SHM_HEADER_BYTES) }
    }
}

impl std::fmt::Debug for ShmRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmRegion")
            .field("name", &self.name)
            .field("byte_len", &self.byte_len)
            .field("owner", &self.owner)
            .finish()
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

/// Host-wide monotonic timestamp in nanoseconds (`>= 1`) shared across all processes on the
/// current machine (`CLOCK_MONOTONIC` on Unix, `GetTickCount64` on Windows).
#[inline]
pub fn shared_clock_now_ns() -> u64 {
    platform_monotonic_ns().max(1)
}

#[cfg(all(unix, not(miri)))]
#[inline]
fn platform_monotonic_ns() -> u64 {
    use std::ffi::{c_int, c_long};

    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: c_long,
    }

    #[cfg(target_os = "macos")]
    const CLOCK_MONOTONIC: c_int = 6;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_MONOTONIC: c_int = 1;

    unsafe extern "C" {
        fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    }

    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };

    // SAFETY: `ts` is a valid aligned stack buffer for `clock_gettime`.
    if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) } == 0 {
        let secs = u64::try_from(ts.tv_sec).unwrap_or(0);
        let nanos = u64::try_from(ts.tv_nsec).unwrap_or(0);
        secs.saturating_mul(1_000_000_000).saturating_add(nanos)
    } else {
        1
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
#[inline]
fn platform_monotonic_ns() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetTickCount64() -> u64;
    }

    // SAFETY: `GetTickCount64` takes no arguments and reads the host monotonic tick counter.
    unsafe { GetTickCount64() }.saturating_mul(1_000_000)
}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
#[inline]
fn platform_monotonic_ns() -> u64 {
    static MIRI_EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let base = MIRI_EPOCH.get_or_init(std::time::Instant::now);
    base.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

static GLOBAL_SHM_ARBITER: OnceLock<ShmArbiter> = OnceLock::new();

/// Optional `4 KB` per-user lock-free shared-memory arbiter enabling standalone processes
/// (such as CLI solvers or test binaries) to politely yield CPU lanes, SME2 permits, and GPU
/// slices to an active interactive workstation host with zero daemon dependency (`~1 ns` check).
///
/// Opt out completely via `CAULDRUN_ISOLATED=1` (or [`ShmArbiter::disabled`]) for hermetic CI,
/// isolated benchmarks, or deterministic unit tests.
#[derive(Debug)]
pub struct ShmArbiter {
    region: Option<ShmRegion>,
}

impl ShmArbiter {
    /// Default per-user `4 KB` shared-memory segment identifier (`cauldrun_arb_<uid>` on Unix,
    /// `cauldrun_arb` under Windows `Local\` logon namespace).
    pub fn default_segment_name() -> String {
        #[cfg(all(unix, not(miri)))]
        {
            unsafe extern "C" {
                fn geteuid() -> u32;
            }
            // SAFETY: `geteuid` takes no arguments and has no failure mode.
            let uid = unsafe { geteuid() };
            format!("cauldrun_arb_{uid}")
        }

        #[cfg(all(target_os = "windows", not(miri)))]
        {
            "cauldrun_arb".to_owned()
        }

        #[cfg(any(miri, not(any(unix, target_os = "windows"))))]
        {
            "cauldrun_arb_miri".to_owned()
        }
    }

    /// Process-wide singleton [`ShmArbiter`] initialized lazily from [`Self::open_default`].
    #[inline]
    pub fn global() -> &'static Self {
        GLOBAL_SHM_ARBITER.get_or_init(Self::open_default)
    }

    /// Construct an explicitly disabled no-op [`ShmArbiter`] (zero shared-memory mapping).
    #[inline]
    pub const fn disabled() -> Self {
        Self { region: None }
    }

    /// Open or create the per-user `4 KB` [`ShmArbiter`] page unless `CAULDRUN_ISOLATED=1` is set.
    ///
    /// Gracefully returns [`Self::disabled`] if the host sandbox denies shared-memory access so
    /// standalone binaries never fail to start.
    pub fn open_default() -> Self {
        if cauldrun_core::isolated_by_env() {
            return Self::disabled();
        }

        Self::open_named(&Self::default_segment_name()).unwrap_or_else(|_| Self::disabled())
    }

    /// Open or create a persistent shared `4 KB` [`ShmArbiter`] page named `name` (does not
    /// unlink the segment on `Drop` so peer processes continue observing published state).
    ///
    /// # Errors
    ///
    /// Returns [`ShmError`] if `name` is invalid, OS mapping fails, or the header is incompatible.
    pub fn open_named(name: &str) -> Result<Self, ShmError> {
        let region = ShmRegion::open_or_create(name, SHM_ARBITER_PAGE_BYTES, false)?;
        let page = region.arbiter_page();
        page.init_if_uninitialized();
        page.validate()?;

        Ok(Self {
            region: Some(region),
        })
    }

    /// Create a fresh ephemeral `4 KB` [`ShmArbiter`] page named `name` that automatically unlinks
    /// on `Drop` (ideal for isolated multi-process tests).
    ///
    /// # Errors
    ///
    /// Returns [`ShmError`] if `name` already exists or OS shared-memory creation fails.
    pub fn create_ephemeral(name: &str) -> Result<Self, ShmError> {
        let region = ShmRegion::create(name, SHM_ARBITER_PAGE_BYTES)?;
        let page = region.arbiter_page();
        page.init_if_uninitialized();
        page.validate()?;

        Ok(Self {
            region: Some(region),
        })
    }

    /// Attach to an existing `4 KB` [`ShmArbiter`] page named `name` without unlinking on `Drop`.
    ///
    /// # Errors
    ///
    /// Returns [`ShmError`] if the segment does not exist or its header fails validation.
    pub fn open_existing(name: &str) -> Result<Self, ShmError> {
        let region = ShmRegion::open(name, SHM_ARBITER_PAGE_BYTES)?;
        region.arbiter_page().validate()?;

        Ok(Self {
            region: Some(region),
        })
    }

    /// Return `true` if backed by a live shared-memory page (false when disabled/isolated).
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.region.is_some()
    }

    /// Underlying shared-memory segment name, or `None` when disabled.
    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.region.as_ref().map(ShmRegion::name)
    }

    #[inline]
    fn page(&self) -> Option<&ShmArbiterPage> {
        self.region.as_ref().map(ShmRegion::arbiter_page)
    }

    /// Fast `~1 ns` relaxed check whether an interactive host currently holds a live lease.
    ///
    /// Returns `false` immediately without reading any OS clock when disabled or when
    /// `interactive_lease_until_ns == 0`.
    #[inline]
    pub fn is_interactive_active(&self) -> bool {
        let Some(page) = self.page() else {
            return false;
        };

        let until = page.interactive_lease_until_ns();
        until != 0 && shared_clock_now_ns() < until
    }

    /// Raw relaxed `interactive_lease_until_ns` deadline (`0` when disabled or idle).
    #[inline]
    pub fn interactive_lease_until_ns(&self) -> u64 {
        self.page()
            .map_or(0, ShmArbiterPage::interactive_lease_until_ns)
    }

    /// Remaining interactive lease duration in milliseconds, rounded up (`0` when idle/disabled).
    #[inline]
    pub fn interactive_lease_remaining_ms(&self) -> u64 {
        let Some(page) = self.page() else {
            return 0;
        };

        let until = page.interactive_lease_until_ns();
        if until == 0 {
            return 0;
        }

        let now = shared_clock_now_ns();
        until.saturating_sub(now).div_ceil(1_000_000)
    }

    /// Extend the cross-process interactive lease deadline to at least `now + ttl`.
    #[inline]
    pub fn extend_interactive_lease(&self, ttl: Duration) {
        let Some(page) = self.page() else {
            return;
        };

        let ttl_ns = ttl.as_nanos().min(u64::MAX as u128) as u64;
        let deadline = shared_clock_now_ns().saturating_add(ttl_ns);
        page.extend_interactive_lease_until(deadline);
    }

    /// Clear `interactive_lease_until_ns` back to `0` when the interactive host becomes idle.
    #[inline]
    pub fn clear_interactive_lease(&self) {
        if let Some(page) = self.page() {
            page.clear_interactive_lease();
        }
    }

    /// Relaxed count of currently active SME2 permits reported across cooperating processes.
    #[inline]
    pub fn active_sme2_permits(&self) -> u64 {
        self.page().map_or(0, ShmArbiterPage::active_sme2_permits)
    }

    /// Increment `active_sme2_permits` by `delta`, returning the updated count.
    #[inline]
    pub fn add_sme2_permits(&self, delta: u64) -> u64 {
        self.page().map_or(0, |page| page.add_sme2_permits(delta))
    }

    /// Saturating decrement of `active_sme2_permits` by `delta`, returning the updated count.
    #[inline]
    pub fn sub_sme2_permits(&self, delta: u64) -> u64 {
        self.page().map_or(0, |page| page.sub_sme2_permits(delta))
    }

    /// Relaxed GPU yield epoch (`0` when disabled or never signaled).
    #[inline]
    pub fn gpu_yield_epoch(&self) -> u64 {
        self.page().map_or(0, ShmArbiterPage::gpu_yield_epoch)
    }

    /// Increment `gpu_yield_epoch`, returning the new epoch value.
    #[inline]
    pub fn bump_gpu_yield_epoch(&self) -> u64 {
        self.page().map_or(0, ShmArbiterPage::bump_gpu_yield_epoch)
    }

    /// Advisory committed RAM bytes reported across cooperating processes.
    #[inline]
    pub fn committed_ram_bytes(&self) -> u64 {
        self.page().map_or(0, ShmArbiterPage::committed_ram_bytes)
    }

    /// Saturating add `bytes` to `committed_ram_bytes`, returning the updated total.
    #[inline]
    pub fn add_committed_ram_bytes(&self, bytes: u64) -> u64 {
        self.page()
            .map_or(0, |page| page.add_committed_ram_bytes(bytes))
    }

    /// Saturating subtract `bytes` from `committed_ram_bytes`, returning the updated total.
    #[inline]
    pub fn sub_committed_ram_bytes(&self, bytes: u64) -> u64 {
        self.page()
            .map_or(0, |page| page.sub_committed_ram_bytes(bytes))
    }

    /// Capture a relaxed [`ShmArbiterSnapshot`] of all four coordination counters.
    #[inline]
    pub fn snapshot(&self) -> ShmArbiterSnapshot {
        self.page()
            .map_or_else(ShmArbiterSnapshot::default, ShmArbiterPage::snapshot)
    }
}

// ---- Platform Backends ----

#[cfg(all(unix, not(miri)))]
struct PlatformShm {
    ptr: *mut u8,
    len: usize,
    fd: i32,
    unlink_name: Option<std::ffi::CString>,
    huge_pages: bool,
}

#[cfg(all(target_os = "linux", not(miri)))]
fn advise_unix_bulk_pages(ptr: *mut std::ffi::c_void, byte_len: usize) -> bool {
    if byte_len < SHM_HUGE_PAGE_BYTES {
        return false;
    }

    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    unsafe extern "C" {
        fn madvise(
            addr: *mut std::ffi::c_void,
            length: usize,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }

    // SAFETY: `ptr` was returned page-aligned by `mmap` with mapped length `byte_len`;
    // `MADV_HUGEPAGE` is strictly advisory and never invalidates the mapping on failure.
    unsafe { madvise(ptr, byte_len, MADV_HUGEPAGE) == 0 }
}

#[cfg(all(target_os = "macos", not(miri)))]
fn advise_unix_bulk_pages(ptr: *mut std::ffi::c_void, byte_len: usize) -> bool {
    if byte_len < SHM_HUGE_PAGE_BYTES {
        return false;
    }

    // XNU restricts `VM_FLAGS_SUPERPAGE_SIZE_2MB` to `MAP_ANON` (not `MAP_SHARED` `shm_open`
    // file-backed descriptors, and unsupported on arm64). Best-effort `MADV_WILLNEED` prefaults
    // and advises keeping `>= 2 MiB` bulk arenas resident without failing mapping creation.
    const MADV_WILLNEED: std::ffi::c_int = 3;
    unsafe extern "C" {
        fn madvise(
            addr: *mut std::ffi::c_void,
            length: usize,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }

    // SAFETY: `ptr` was returned page-aligned by `mmap` with mapped length `byte_len`;
    // `MADV_WILLNEED` is strictly advisory and never invalidates the mapping on failure.
    let _ = unsafe { madvise(ptr, byte_len, MADV_WILLNEED) };
    false
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos")), not(miri)))]
#[inline]
fn advise_unix_bulk_pages(_ptr: *mut std::ffi::c_void, _byte_len: usize) -> bool {
    false
}

#[cfg(all(unix, not(miri)))]
impl PlatformShm {
    fn create(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        Self::open_inner(clean_name, byte_len, true, true)
    }

    fn open(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        Self::open_inner(clean_name, byte_len, false, false)
    }

    fn open_or_create(
        clean_name: &str,
        byte_len: usize,
        unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        use std::ffi::{CString, c_char, c_int, c_uint, c_void};
        use std::mem::ManuallyDrop;
        use std::os::fd::FromRawFd;

        match Self::open_inner(clean_name, byte_len, true, unlink_on_drop) {
            Ok(created) => return Ok(created),
            Err(_) => {
                // Fall through to open an already-existing segment (typical path once created).
            }
        }

        #[cfg(target_os = "macos")]
        const O_RDWR: c_int = 0x0002;
        #[cfg(target_os = "linux")]
        const O_RDWR: c_int = 0o2;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_RDWR: c_int = 0x0002;

        const PROT_READ: c_int = 0x1;
        const PROT_WRITE: c_int = 0x2;
        const MAP_SHARED: c_int = 0x1;

        #[cfg_attr(target_os = "linux", link(name = "rt"))]
        unsafe extern "C" {
            fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
            fn ftruncate(fd: c_int, length: i64) -> c_int;
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
            fn close(fd: c_int) -> c_int;
        }

        let posix_name =
            CString::new(format!("/{clean_name}")).map_err(|_| ShmError::InvalidArgument {
                message: "SHM name contains interior NUL".into(),
            })?;

        // SAFETY: `posix_name` is NUL-terminated; opening existing segment read-write.
        let fd = unsafe { shm_open(posix_name.as_ptr(), O_RDWR, 0o600 as c_uint) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("shm_open(`/{clean_name}`) failed: {err}"),
            });
        }

        // Wait briefly if a concurrent creator opened with `O_CREAT | O_EXCL` and has not yet
        // finished `ftruncate(fd, byte_len)`.
        let mut observed_len = 0u64;
        for _ in 0..50 {
            // SAFETY: Borrow `fd` without taking ownership (`ManuallyDrop`) solely to query `fstat`.
            let borrowed = ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(fd) });
            if let Ok(meta) = borrowed.metadata() {
                observed_len = meta.len();
                if observed_len >= byte_len as u64 {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }

        if observed_len < byte_len as u64
            && let Ok(len_i64) = i64::try_from(byte_len)
        {
            // SAFETY: Attempt recovery resize if a prior creator exited before `ftruncate`.
            let _ = unsafe { ftruncate(fd, len_i64) };
        }

        // SAFETY: Mapping `byte_len` bytes from offset 0 of valid shared-memory `fd`.
        let mapped = unsafe {
            mmap(
                std::ptr::null_mut(),
                byte_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };

        let map_failed = (!0usize) as *mut c_void;
        if mapped.is_null() || mapped == map_failed {
            let err = std::io::Error::last_os_error();
            // SAFETY: Close `fd` on mapping error.
            unsafe {
                close(fd);
            }
            return Err(ShmError::OsError {
                message: format!("mmap(`/{clean_name}`, {byte_len}) failed: {err}"),
            });
        }

        let huge_pages = advise_unix_bulk_pages(mapped, byte_len);

        Ok(Self {
            ptr: mapped.cast::<u8>(),
            len: byte_len,
            fd,
            unlink_name: unlink_on_drop.then_some(posix_name),
            huge_pages,
        })
    }

    fn open_inner(
        clean_name: &str,
        byte_len: usize,
        create: bool,
        unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        use std::ffi::{CString, c_char, c_int, c_uint, c_void};

        #[cfg(target_os = "macos")]
        const O_RDWR: c_int = 0x0002;
        #[cfg(target_os = "macos")]
        const O_CREAT: c_int = 0x0200;
        #[cfg(target_os = "macos")]
        const O_EXCL: c_int = 0x0800;

        #[cfg(target_os = "linux")]
        const O_RDWR: c_int = 0o2;
        #[cfg(target_os = "linux")]
        const O_CREAT: c_int = 0o100;
        #[cfg(target_os = "linux")]
        const O_EXCL: c_int = 0o200;

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_RDWR: c_int = 0x0002;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_CREAT: c_int = 0x0200;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        const O_EXCL: c_int = 0x0800;

        const PROT_READ: c_int = 0x1;
        const PROT_WRITE: c_int = 0x2;
        const MAP_SHARED: c_int = 0x1;

        #[cfg_attr(target_os = "linux", link(name = "rt"))]
        unsafe extern "C" {
            // Variadic declaration matches POSIX `int shm_open(const char *, int, ...)` — critical
            // on aarch64-apple-darwin where variadic args pass on the stack rather than registers.
            fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
            fn shm_unlink(name: *const c_char) -> c_int;
            fn ftruncate(fd: c_int, length: i64) -> c_int;
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
            fn close(fd: c_int) -> c_int;
        }

        let posix_name =
            CString::new(format!("/{clean_name}")).map_err(|_| ShmError::InvalidArgument {
                message: "SHM name contains interior NUL".into(),
            })?;

        let oflag = if create {
            O_CREAT | O_EXCL | O_RDWR
        } else {
            O_RDWR
        };

        // SAFETY: `posix_name` is a valid NUL-terminated C string; `0o600` passed as `c_uint`
        // matching POSIX `mode_t` promotion rules in variadic `shm_open`.
        let fd = unsafe { shm_open(posix_name.as_ptr(), oflag, 0o600 as c_uint) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("shm_open(`/{clean_name}`) failed: {err}"),
            });
        }

        if create {
            let len_i64 = i64::try_from(byte_len).map_err(|_| {
                // SAFETY: Clean up fd and unlinked segment on overflow error.
                unsafe {
                    close(fd);
                    shm_unlink(posix_name.as_ptr());
                }
                ShmError::InvalidArgument {
                    message: "SHM byte_len overflows off_t".into(),
                }
            })?;

            // SAFETY: `fd` is an open writable shared-memory descriptor.
            if unsafe { ftruncate(fd, len_i64) } != 0 {
                let err = std::io::Error::last_os_error();
                // SAFETY: Clean up fd and unlinked segment on error.
                unsafe {
                    close(fd);
                    shm_unlink(posix_name.as_ptr());
                }
                return Err(ShmError::OsError {
                    message: format!("ftruncate(`/{clean_name}`, {byte_len}) failed: {err}"),
                });
            }
        }

        // SAFETY: Mapping `byte_len` bytes from offset 0 of valid shared-memory `fd`.
        let mapped = unsafe {
            mmap(
                std::ptr::null_mut(),
                byte_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };

        let map_failed = (!0usize) as *mut c_void;
        if mapped.is_null() || mapped == map_failed {
            let err = std::io::Error::last_os_error();
            // SAFETY: Clean up fd and unlinked segment on mapping failure.
            unsafe {
                close(fd);
                if create {
                    shm_unlink(posix_name.as_ptr());
                }
            }
            return Err(ShmError::OsError {
                message: format!("mmap(`/{clean_name}`, {byte_len}) failed: {err}"),
            });
        }

        let huge_pages = advise_unix_bulk_pages(mapped, byte_len);

        Ok(Self {
            ptr: mapped.cast::<u8>(),
            len: byte_len,
            fd,
            unlink_name: (create && unlink_on_drop).then_some(posix_name),
            huge_pages,
        })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    const fn uses_huge_pages(&self) -> bool {
        self.huge_pages
    }
}

#[cfg(all(unix, not(miri)))]
impl Drop for PlatformShm {
    fn drop(&mut self) {
        use std::ffi::{c_char, c_int, c_void};

        #[cfg_attr(target_os = "linux", link(name = "rt"))]
        unsafe extern "C" {
            fn munmap(addr: *mut c_void, len: usize) -> c_int;
            fn close(fd: c_int) -> c_int;
            fn shm_unlink(name: *const c_char) -> c_int;
        }

        // SAFETY: `ptr` / `len` came directly from `mmap`, `fd` from `shm_open`, and
        // `unlink_name` is only set for the owning creator handle.
        unsafe {
            munmap(self.ptr.cast::<c_void>(), self.len);
            close(self.fd);
            if let Some(ref name) = self.unlink_name {
                shm_unlink(name.as_ptr());
            }
        }
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
struct PlatformShm {
    ptr: *mut u8,
    handle: *mut std::ffi::c_void,
    huge_pages: bool,
}

#[cfg(all(target_os = "windows", not(miri)))]
impl PlatformShm {
    fn open_or_create(
        clean_name: &str,
        byte_len: usize,
        _unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        // Windows `CreateFileMappingW` atomically opens an existing mapping or creates a new one.
        Self::create(clean_name, byte_len)
    }

    fn create(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        use std::ffi::c_void;

        const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
        const PAGE_READWRITE: u32 = 0x04;
        const SEC_COMMIT: u32 = 0x0800_0000;
        const SEC_LARGE_PAGES: u32 = 0x8000_0000;
        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        const FILE_MAP_LARGE_PAGES: u32 = 0x2000_0000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLargePageMinimum() -> usize;
            fn CreateFileMappingW(
                hfile: *mut c_void,
                attrs: *mut c_void,
                protect: u32,
                max_high: u32,
                max_low: u32,
                name: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                hmap: *mut c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut c_void;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        let wide: Vec<u16> = format!("Local\\{clean_name}")
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        // Best-effort 2 MiB large pages (`SEC_LARGE_PAGES` / `MEM_LARGE_PAGES` equivalent for
        // shared file mappings) when `byte_len >= 2 MiB` and the host grants `SeLockMemoryPrivilege`.
        if byte_len >= SHM_HUGE_PAGE_BYTES {
            // SAFETY: Read-only Win32 query returning the OS large-page size (2 MiB on x86_64) or 0.
            let lp_min = unsafe { GetLargePageMinimum() };
            if lp_min >= SHM_HUGE_PAGE_BYTES
                && lp_min.is_power_of_two()
                && let Some(rounded) = byte_len.checked_next_multiple_of(lp_min)
            {
                let r_u64 = rounded as u64;
                let r_high = (r_u64 >> 32) as u32;
                let r_low = (r_u64 & 0xFFFF_FFFF) as u32;
                // SAFETY: Valid UTF-16 NUL-terminated mapping name and pagefile-backed large-page section.
                let lp_handle = unsafe {
                    CreateFileMappingW(
                        INVALID_HANDLE_VALUE,
                        std::ptr::null_mut(),
                        PAGE_READWRITE | SEC_COMMIT | SEC_LARGE_PAGES,
                        r_high,
                        r_low,
                        wide.as_ptr(),
                    )
                };
                if !lp_handle.is_null() {
                    // SAFETY: Valid large-page file-mapping handle; maps full large-page section.
                    let lp_ptr = unsafe {
                        MapViewOfFile(
                            lp_handle,
                            FILE_MAP_ALL_ACCESS | FILE_MAP_LARGE_PAGES,
                            0,
                            0,
                            rounded,
                        )
                    };
                    if !lp_ptr.is_null() {
                        return Ok(Self {
                            ptr: lp_ptr.cast::<u8>(),
                            handle: lp_handle,
                            huge_pages: true,
                        });
                    }
                    // SAFETY: Clean up handle before falling back to standard 4 KiB pages.
                    unsafe {
                        CloseHandle(lp_handle);
                    }
                }
            }
        }

        let len_u64 = byte_len as u64;
        let high = (len_u64 >> 32) as u32;
        let low = (len_u64 & 0xFFFF_FFFF) as u32;

        // SAFETY: Valid UTF-16 NUL-terminated mapping name and pagefile-backed handle.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                high,
                low,
                wide.as_ptr(),
            )
        };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("CreateFileMappingW failed: {err}"),
            });
        }

        // SAFETY: Valid file-mapping handle.
        let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, byte_len) };
        if ptr.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(ShmError::OsError {
                message: format!("MapViewOfFile failed: {err}"),
            });
        }

        Ok(Self {
            ptr: ptr.cast::<u8>(),
            handle,
            huge_pages: false,
        })
    }

    fn open(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        use std::ffi::c_void;

        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        const FILE_MAP_LARGE_PAGES: u32 = 0x2000_0000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
            fn MapViewOfFile(
                hmap: *mut c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut c_void;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        let wide: Vec<u16> = format!("Local\\{clean_name}")
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        // SAFETY: Valid UTF-16 NUL-terminated mapping name.
        let handle = unsafe { OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, wide.as_ptr()) };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(ShmError::OsError {
                message: format!("OpenFileMappingW failed: {err}"),
            });
        }

        if byte_len >= SHM_HUGE_PAGE_BYTES {
            // SAFETY: Best-effort large-page view matching a `SEC_LARGE_PAGES` creator; falls back
            // cleanly to standard `MapViewOfFile` when the creator used 4 KiB pages.
            let lp_ptr = unsafe {
                MapViewOfFile(handle, FILE_MAP_ALL_ACCESS | FILE_MAP_LARGE_PAGES, 0, 0, 0)
            };
            if !lp_ptr.is_null() {
                return Ok(Self {
                    ptr: lp_ptr.cast::<u8>(),
                    handle,
                    huge_pages: true,
                });
            }
        }

        // SAFETY: Valid file-mapping handle.
        let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, byte_len) };
        if ptr.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(ShmError::OsError {
                message: format!("MapViewOfFile failed: {err}"),
            });
        }

        Ok(Self {
            ptr: ptr.cast::<u8>(),
            handle,
            huge_pages: false,
        })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    const fn uses_huge_pages(&self) -> bool {
        self.huge_pages
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
impl Drop for PlatformShm {
    fn drop(&mut self) {
        use std::ffi::c_void;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn UnmapViewOfFile(base: *const c_void) -> i32;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        // SAFETY: `ptr` came from `MapViewOfFile` and `handle` from `Create/OpenFileMappingW`.
        unsafe {
            UnmapViewOfFile(self.ptr.cast::<c_void>());
            CloseHandle(self.handle);
        }
    }
}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
struct MiriBacking {
    buf: std::cell::UnsafeCell<Vec<u128>>,
    byte_len: usize,
}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
// SAFETY: Synchronized via `ShmRingHeader` atomics identically to OS shared memory.
unsafe impl Send for MiriBacking {}
#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
// SAFETY: Synchronized via `ShmRingHeader` atomics identically to OS shared memory.
unsafe impl Sync for MiriBacking {}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
static MIRI_SHM_REGISTRY: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<MiriBacking>>>,
> = std::sync::OnceLock::new();

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
struct PlatformShm {
    backing: std::sync::Arc<MiriBacking>,
    unlink_name: Option<String>,
}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
impl PlatformShm {
    fn open_or_create(
        clean_name: &str,
        byte_len: usize,
        unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        let reg = MIRI_SHM_REGISTRY.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(clean_name) {
            if existing.byte_len < byte_len {
                return Err(ShmError::OsError {
                    message: "SHM segment smaller than requested size".into(),
                });
            }
            return Ok(Self {
                backing: std::sync::Arc::clone(existing),
                unlink_name: unlink_on_drop.then(|| clean_name.to_owned()),
            });
        }

        let words = byte_len.div_ceil(16) + 8;
        let backing = std::sync::Arc::new(MiriBacking {
            buf: std::cell::UnsafeCell::new(vec![0u128; words]),
            byte_len,
        });
        guard.insert(clean_name.to_owned(), std::sync::Arc::clone(&backing));

        Ok(Self {
            backing,
            unlink_name: unlink_on_drop.then(|| clean_name.to_owned()),
        })
    }

    fn create(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let reg = MIRI_SHM_REGISTRY.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(clean_name) {
            return Err(ShmError::OsError {
                message: format!("SHM segment `{clean_name}` already exists"),
            });
        }

        // Allocate with extra slack to guarantee 64-byte alignment inside the Vec.
        let words = byte_len.div_ceil(16) + 8;
        let backing = std::sync::Arc::new(MiriBacking {
            buf: std::cell::UnsafeCell::new(vec![0u128; words]),
            byte_len,
        });
        guard.insert(clean_name.to_owned(), std::sync::Arc::clone(&backing));

        Ok(Self {
            backing,
            unlink_name: Some(clean_name.to_owned()),
        })
    }

    fn open(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let reg = MIRI_SHM_REGISTRY.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        let Some(backing) = guard.get(clean_name) else {
            return Err(ShmError::OsError {
                message: format!("SHM segment `{clean_name}` not found"),
            });
        };
        if backing.byte_len < byte_len {
            return Err(ShmError::OsError {
                message: "SHM segment smaller than requested size".into(),
            });
        }

        Ok(Self {
            backing: std::sync::Arc::clone(backing),
            unlink_name: None,
        })
    }

    #[inline]
    fn aligned_ptr(&self) -> *mut u8 {
        // SAFETY: `MiriBacking` allocates 8 extra `u128` words so rounding up to 64-byte alignment
        // leaves at least `byte_len` valid bytes within the same allocation provenance.
        let base = unsafe { (*self.backing.buf.get()).as_mut_ptr().cast::<u8>() };
        let offset = base.align_offset(64);
        unsafe { base.add(offset) }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.aligned_ptr()
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        self.aligned_ptr()
    }

    #[inline]
    const fn uses_huge_pages(&self) -> bool {
        false
    }
}

#[cfg(any(miri, not(any(unix, target_os = "windows"))))]
impl Drop for PlatformShm {
    fn drop(&mut self) {
        if let Some(ref name) = self.unlink_name
            && let Some(reg) = MIRI_SHM_REGISTRY.get()
        {
            let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static SHM_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn unique_shm_name(prefix: &str) -> String {
        let seq = SHM_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id() % 100_000;
        format!("{prefix}_{pid}_{seq}")
    }

    #[test]
    fn shm_ring_roundtrips_framed_messages_with_wrap_around_and_backpressure() {
        let name = unique_shm_name("cr_ring");
        let producer = ShmRing::create(&name, 4096).expect("create ShmRing");
        let consumer = ShmRing::open(&name, 4096).expect("open ShmRing");

        let mut recv_buf = Vec::new();
        assert_eq!(consumer.try_recv(&mut recv_buf).unwrap(), None);

        // Send and receive 64 variable-length frames forcing multiple wrap-arounds across 4 KiB.
        for i in 0..64u32 {
            let payload: Vec<u8> = (0..(120 + (i as usize % 37)))
                .map(|b| ((b as u32 + i * 7) & 0xff) as u8)
                .collect();
            let seq = producer.try_send(i, &payload).expect("send frame");
            assert_eq!(seq, u64::from(i));

            let got = consumer.try_recv(&mut recv_buf).expect("recv frame");
            assert_eq!(got, Some((i, u64::from(i))));
            assert_eq!(recv_buf, payload);
        }

        // Verify backpressure (`ShmError::Full`) and oversize rejection (`ShmError::MessageTooLarge`).
        assert!(matches!(
            producer.try_send(0, &[0u8; 4096]),
            Err(ShmError::MessageTooLarge { .. })
        ));

        let chunk = vec![0x42u8; 1000];
        let mut sent = 0usize;
        while producer.try_send(1, &chunk).is_ok() {
            sent += 1;
        }
        assert!(sent >= 3);
        assert!(matches!(producer.try_send(1, &chunk), Err(ShmError::Full)));

        while consumer.try_recv(&mut recv_buf).unwrap().is_some() {}
        assert_eq!(consumer.unread_bytes(), 0);
    }

    #[test]
    fn shm_bulk_arena_publishes_and_reads_zero_copy_payload() {
        let name = unique_shm_name("cr_bulk");
        let mut writer = ShmBulkArena::create(&name, 1024 * 1024).expect("create bulk arena");
        let reader = ShmBulkArena::open(&name, 1024 * 1024).expect("open bulk arena");

        let buf = writer.payload_mut();
        for (i, slot) in buf[..65_536].iter_mut().enumerate() {
            *slot = ((i * 29 + 3) & 0xff) as u8;
        }

        let seq = writer.publish(65_536).expect("publish");
        assert_eq!(reader.published(), (seq, 65_536));

        let view = reader.payload_slice(65_536).expect("zero-copy view");
        assert_eq!(view[0], 3);
        assert_eq!(view[65_535], ((65_535 * 29 + 3) & 0xff) as u8);

        reader.acknowledge(seq);
        assert_eq!(writer.acknowledged_seq(), seq);
    }

    #[test]
    fn shm_arbiter_shares_lease_sme2_gpu_epoch_and_ram_lock_free() {
        let name = unique_shm_name("cr_arb");
        let host = ShmArbiter::create_ephemeral(&name).expect("create ephemeral ShmArbiter");
        let peer = ShmArbiter::open_existing(&name).expect("attach peer ShmArbiter");

        assert!(host.is_enabled());
        assert!(peer.is_enabled());
        assert!(!peer.is_interactive_active());
        assert_eq!(peer.interactive_lease_remaining_ms(), 0);

        host.extend_interactive_lease(Duration::from_millis(250));
        assert!(peer.is_interactive_active());
        assert!(peer.interactive_lease_remaining_ms() >= 1);

        assert_eq!(host.add_sme2_permits(2), 2);
        assert_eq!(peer.active_sme2_permits(), 2);
        assert_eq!(host.sub_sme2_permits(1), 1);
        assert_eq!(peer.active_sme2_permits(), 1);

        assert_eq!(host.bump_gpu_yield_epoch(), 1);
        assert_eq!(peer.gpu_yield_epoch(), 1);

        assert_eq!(
            host.add_committed_ram_bytes(64 * 1024 * 1024),
            64 * 1024 * 1024
        );
        assert_eq!(peer.committed_ram_bytes(), 64 * 1024 * 1024);
        assert_eq!(
            host.sub_committed_ram_bytes(32 * 1024 * 1024),
            32 * 1024 * 1024
        );
        assert_eq!(peer.committed_ram_bytes(), 32 * 1024 * 1024);

        host.clear_interactive_lease();
        assert!(!peer.is_interactive_active());

        let disabled = ShmArbiter::disabled();
        assert!(!disabled.is_enabled());
        disabled.extend_interactive_lease(Duration::from_secs(1));
        assert!(!disabled.is_interactive_active());
        assert_eq!(disabled.bump_gpu_yield_epoch(), 0);
    }

    #[cfg(not(miri))]
    #[test]
    fn shm_bulk_arena_huge_pages_and_large_ring_nontemporal_wrap_around() {
        // 1. 4 MiB (>= 2 MiB) ShmBulkArena exercises Linux `MADV_HUGEPAGE` / Windows large-page fallback.
        let bulk_name = unique_shm_name("cr_hp");
        let bulk_cap = 4 * 1024 * 1024;
        let mut writer = ShmBulkArena::create(&bulk_name, bulk_cap).expect("create 4 MiB bulk");
        let reader = ShmBulkArena::open(&bulk_name, bulk_cap).expect("open 4 MiB bulk");
        #[cfg(target_os = "linux")]
        assert!(
            writer.uses_huge_pages(),
            "Linux MADV_HUGEPAGE should succeed on >= 2 MiB ShmBulkArena"
        );
        {
            let dst = writer.payload_mut();
            dst[0] = 0x11;
            dst[2 * 1024 * 1024 - 1] = 0x22;
            dst[2 * 1024 * 1024] = 0x33;
            dst[bulk_cap - 1] = 0x44;
        }
        let seq = writer.publish(bulk_cap).expect("publish 4 MiB");
        assert_eq!(reader.published(), (seq, bulk_cap));
        let view = reader.payload_slice(bulk_cap).expect("view 4 MiB");
        assert_eq!(view[0], 0x11);
        assert_eq!(view[2 * 1024 * 1024 - 1], 0x22);
        assert_eq!(view[2 * 1024 * 1024], 0x33);
        assert_eq!(view[bulk_cap - 1], 0x44);

        // 2. 64 MiB (>= L3/2 = 48 MiB on 9800X3D) ShmRing exercises AVX-512 non-temporal streaming
        //    stores (`vmovntdq` + `_mm_sfence()`) with unaligned sizes & wrap-around!
        let ring_name = unique_shm_name("cr_nt");
        let ring_cap = 64 * 1024 * 1024;
        let tx = ShmRing::create(&ring_name, ring_cap).expect("create 64 MiB ShmRing");
        let rx = ShmRing::open(&ring_name, ring_cap).expect("open 64 MiB ShmRing");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && ring_cap >= tx.nontemporal_threshold_bytes()
        {
            assert!(
                tx.uses_nontemporal_stores(),
                "64 MiB ShmRing on AVX-512F host should enable non-temporal streaming stores"
            );
        }

        // Send > 64 MiB across unaligned frame lengths (forcing wrap-around + prefix/tail handling).
        let frame_len = 2 * 1024 * 1024 + 137; // awkward unaligned size > 2 MiB
        let mut payload = vec![0u8; frame_len];
        let mut recv = Vec::with_capacity(frame_len);
        for iter in 0..34u32 {
            // Fill deterministic markers across prefix, aligned body, and unaligned tail.
            let seed = (iter as u8).wrapping_mul(13).wrapping_add(5);
            payload[..128].fill(seed);
            payload[frame_len / 2] = seed ^ 0x5A;
            payload[frame_len - 128..].fill(seed ^ 0xA5);

            let got_seq = tx.try_send(iter, &payload).expect("nt send");
            let rec = rx.try_recv(&mut recv).expect("nt recv");
            assert_eq!(rec, Some((iter, got_seq)));
            assert_eq!(recv.len(), frame_len);
            assert_eq!(&recv[..128], &payload[..128]);
            assert_eq!(recv[frame_len / 2], seed ^ 0x5A);
            assert_eq!(&recv[frame_len - 128..], &payload[frame_len - 128..]);
        }
    }
}
