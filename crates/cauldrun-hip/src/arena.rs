//! Thread-safe LRU memory pools ([`HipArena`] and `4 KiB`-aligned [`HipPinnedPool`]) for
//! device-resident [`HipBuffer`] and page-locked [`PinnedHostBuffer`] leases.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::{
    HIP_BUFFER_ALIGN, HipBuffer, HipContext, HipError, PinnedHostBuffer, allocation_size,
    hip_disabled_by_env,
};
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};

/// OS page alignment (`4096` bytes) enforced for all [`HipPinnedPool`] pre-registered slabs.
pub const HIP_PINNED_PAGE_ALIGN: usize = 4096;

/// Default maximum idle VRAM cached in a [`HipArena`] (`512 MiB`).
const DEFAULT_MAX_DEVICE_IDLE_BYTES: usize = 512 * 1024 * 1024;
/// Default maximum idle page-locked host RAM cached in a [`HipArena`] or [`HipPinnedPool`] (`256 MiB`).
const DEFAULT_MAX_PINNED_IDLE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum size-class slab rounded up to a power of two (`16 MiB`).
/// Larger allocations round only to [`HIP_BUFFER_ALIGN`] (`256` bytes) or [`HIP_PINNED_PAGE_ALIGN`]
/// (`4096` bytes) to avoid excessive slack.
const MAX_POW2_SLAB_BYTES: usize = 16 * 1024 * 1024;

/// Power-of-two shift for [`HIP_BUFFER_ALIGN`] (`2^8 = 256` bytes).
const ARENA_MIN_CLASS_SHIFT: u32 = 8;
/// Number of power-of-two size classes from `256 B` (`2^8`) through `16 MiB` (`2^24`).
const ARENA_POW2_CLASSES: usize = 17;

/// Power-of-two shift for [`HIP_PINNED_PAGE_ALIGN`] (`2^12 = 4096` bytes).
const PINNED_MIN_CLASS_SHIFT: u32 = 12;
/// Number of power-of-two size classes from `4 KiB` (`2^12`) through `16 MiB` (`2^24`).
const PINNED_POW2_CLASSES: usize = 13;

trait PoolBuffer {
    fn byte_len(&self) -> usize;
}

impl PoolBuffer for HipBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        HipBuffer::byte_len(self)
    }
}

impl PoolBuffer for PinnedHostBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        PinnedHostBuffer::byte_len(self)
    }
}

/// Zero-allocation container for buffers evicted outside the pool mutex (`Empty` or `One` perform
/// zero Rust heap allocations; spills to `Vec` only when multiple buffers evict at once).
enum EvictedBuffers<B> {
    Empty,
    One(B),
    Many(Vec<B>),
}

impl<B> EvictedBuffers<B> {
    #[inline]
    fn push(&mut self, buf: B) {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => *self = Self::One(buf),
            Self::One(first) => *self = Self::Many(vec![first, buf]),
            Self::Many(mut vec) => {
                vec.push(buf);
                *self = Self::Many(vec);
            }
        }
    }
}

struct PooledEntry<B> {
    buf: B,
    last_used_tick: u64,
}

/// O(1) power-of-two size-classed [`VecDeque`] free list with O(1) global-LRU eviction.
///
/// Within every size-class deque, releases are pushed to the back (newest `last_used_tick`) and
/// leases pop from the back (MRU for hottest GPU TLB / cache locality), so `front()` is strictly
/// the least-recently-used entry in that class. A `u32` occupancy bitmask locates the smallest
/// fitting non-empty size class in a single `trailing_zeros` instruction, and global LRU eviction
/// inspects at most `NUM_CLASSES` (<= 17) deque fronts plus the non-pow2 `overflow` front.
struct SizeClassPool<B, const MIN_SHIFT: u32, const NUM_CLASSES: usize> {
    classes: [VecDeque<PooledEntry<B>>; NUM_CLASSES],
    overflow: VecDeque<PooledEntry<B>>,
    non_empty_mask: u32,
    count: usize,
}

impl<B: PoolBuffer, const MIN_SHIFT: u32, const NUM_CLASSES: usize>
    SizeClassPool<B, MIN_SHIFT, NUM_CLASSES>
{
    const MIN_SLAB_BYTES: usize = 1usize << MIN_SHIFT;
    const MAX_POW2_BYTES: usize = 1usize << (MIN_SHIFT + (NUM_CLASSES as u32) - 1);

    fn new() -> Self {
        debug_assert!(NUM_CLASSES > 0 && NUM_CLASSES <= 31);
        Self {
            classes: [const { VecDeque::new() }; NUM_CLASSES],
            overflow: VecDeque::new(),
            non_empty_mask: 0,
            count: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
    }

    #[inline]
    fn class_for_exact_capacity(cap: usize) -> Option<usize> {
        if cap.is_power_of_two() && cap >= Self::MIN_SLAB_BYTES && cap <= Self::MAX_POW2_BYTES {
            Some(cap.trailing_zeros() as usize - MIN_SHIFT as usize)
        } else {
            None
        }
    }

    #[inline]
    fn push(&mut self, buf: B, tick: u64) {
        let cap = buf.byte_len();
        let entry = PooledEntry {
            buf,
            last_used_tick: tick,
        };
        if let Some(cls) = Self::class_for_exact_capacity(cap) {
            self.classes[cls].push_back(entry);
            self.non_empty_mask |= 1u32 << cls;
        } else {
            self.overflow.push_back(entry);
        }
        self.count += 1;
    }

    #[inline]
    fn pop_best_fit(&mut self, aligned: usize, max_acceptable: usize) -> Option<B> {
        let mut pow2_hit: Option<(usize, usize)> = None;
        if aligned <= Self::MAX_POW2_BYTES && self.non_empty_mask != 0 {
            let min_pow2 = aligned.max(Self::MIN_SLAB_BYTES).next_power_of_two();
            let min_class = (min_pow2.trailing_zeros() - MIN_SHIFT) as usize;
            let max_shift = max_acceptable.max(Self::MIN_SLAB_BYTES).ilog2();
            let max_class = (max_shift - MIN_SHIFT).min((NUM_CLASSES - 1) as u32) as usize;
            if min_class <= max_class {
                let upper = (1u32 << (max_class + 1)) - 1;
                let lower = (1u32 << min_class) - 1;
                let hits = self.non_empty_mask & (upper & !lower);
                if hits != 0 {
                    let cls = hits.trailing_zeros() as usize;
                    pow2_hit = Some((cls, 1usize << (MIN_SHIFT + cls as u32)));
                }
            }
        }

        if self.overflow.is_empty() {
            let (cls, _) = pow2_hit?;
            let deque = &mut self.classes[cls];
            let entry = deque.pop_back()?;
            if deque.is_empty() {
                self.non_empty_mask &= !(1u32 << cls);
            }
            self.count -= 1;
            return Some(entry.buf);
        }

        let mut best_overflow: Option<(usize, usize)> = None;
        let cap_limit = pow2_hit.map_or(max_acceptable, |(_, sz)| sz - 1);
        if cap_limit >= aligned {
            for (idx, entry) in self.overflow.iter().enumerate().rev() {
                let len = entry.buf.byte_len();
                if len >= aligned
                    && len <= cap_limit
                    && best_overflow.is_none_or(|(_, best_len)| len < best_len)
                {
                    best_overflow = Some((idx, len));
                    if len == aligned {
                        break;
                    }
                }
            }
        }

        if let Some((idx, _)) = best_overflow {
            let entry = self.overflow.remove(idx)?;
            self.count -= 1;
            return Some(entry.buf);
        }

        let (cls, _) = pow2_hit?;
        let deque = &mut self.classes[cls];
        let entry = deque.pop_back()?;
        if deque.is_empty() {
            self.non_empty_mask &= !(1u32 << cls);
        }
        self.count -= 1;
        Some(entry.buf)
    }

    #[inline]
    fn oldest_location(&self) -> Option<(Option<usize>, u64)> {
        let mut best: Option<(Option<usize>, u64)> =
            self.overflow.front().map(|e| (None, e.last_used_tick));
        let mut mask = self.non_empty_mask;
        while mask != 0 {
            let cls = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(front) = self.classes[cls].front()
                && best.is_none_or(|(_, best_tick)| front.last_used_tick < best_tick)
            {
                best = Some((Some(cls), front.last_used_tick));
            }
        }
        best
    }

    #[inline]
    fn evict_at(&mut self, loc: Option<usize>) -> Option<B> {
        let entry = match loc {
            Some(cls) => {
                let deque = &mut self.classes[cls];
                let e = deque.pop_front()?;
                if deque.is_empty() {
                    self.non_empty_mask &= !(1u32 << cls);
                }
                e
            }
            None => self.overflow.pop_front()?,
        };
        self.count -= 1;
        Some(entry.buf)
    }

    #[inline]
    fn evict_oldest(&mut self) -> Option<B> {
        let (loc, _) = self.oldest_location()?;
        self.evict_at(loc)
    }

    fn drain_all(&mut self) -> Vec<B> {
        if self.count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.count);
        let mut mask = self.non_empty_mask;
        while mask != 0 {
            let cls = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            out.extend(self.classes[cls].drain(..).map(|e| e.buf));
        }
        self.non_empty_mask = 0;
        out.extend(self.overflow.drain(..).map(|e| e.buf));
        self.count = 0;
        out
    }
}

#[inline]
fn checked_align_pinned_page_bytes(bytes: usize) -> Result<usize, HipError> {
    let min = bytes.max(1);
    min.checked_next_multiple_of(HIP_PINNED_PAGE_ALIGN)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| HipError::InvalidArgument {
            message: "4 KiB-aligned HIP pinned allocation exceeds addressable size".into(),
        })
}

#[inline]
fn arena_slab_bytes(aligned: usize, max_idle_bytes: usize) -> usize {
    if aligned <= MAX_POW2_SLAB_BYTES
        && let Some(pow2) = aligned.checked_next_power_of_two()
        && pow2 <= max_idle_bytes.max(aligned)
    {
        return pow2;
    }
    aligned
}

/// Snapshot of [`HipArena`] allocation, reuse, and LRU eviction telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipArenaStats {
    /// Total `hipMalloc` device allocations created over the lifetime of this arena.
    pub device_allocations: usize,
    /// Total device leases satisfied by reusing a pooled buffer.
    pub device_reuses: usize,
    /// Total idle device buffers evicted under the LRU byte limit.
    pub device_evictions: usize,
    /// Device buffers currently idle in the pool.
    pub pooled_device_buffers: usize,
    /// Current idle device bytes retained in the pool.
    pub pooled_device_bytes: usize,
    /// High-water total bytes of device memory held by this arena.
    pub device_high_water_bytes: usize,
    /// Total `hipHostMalloc` pinned allocations created over the lifetime of this arena.
    pub pinned_allocations: usize,
    /// Total pinned leases satisfied by reusing a pooled buffer.
    pub pinned_reuses: usize,
    /// Total idle pinned buffers evicted under the LRU byte limit.
    pub pinned_evictions: usize,
    /// Pinned host buffers currently idle in the pool.
    pub pooled_pinned_buffers: usize,
    /// Current idle pinned host bytes retained in the pool.
    pub pooled_pinned_bytes: usize,
    /// High-water total bytes of pinned host memory held by this arena.
    pub pinned_high_water_bytes: usize,
}

struct ArenaPool {
    device_free: SizeClassPool<HipBuffer, ARENA_MIN_CLASS_SHIFT, ARENA_POW2_CLASSES>,
    pinned_free: SizeClassPool<PinnedHostBuffer, ARENA_MIN_CLASS_SHIFT, ARENA_POW2_CLASSES>,
    tick: u64,
    max_device_idle_bytes: usize,
    max_pinned_idle_bytes: usize,
    device_allocations: usize,
    device_reuses: usize,
    device_evictions: usize,
    device_live_bytes: usize,
    device_high_water_bytes: usize,
    device_idle_bytes: usize,
    pinned_allocations: usize,
    pinned_reuses: usize,
    pinned_evictions: usize,
    pinned_live_bytes: usize,
    pinned_high_water_bytes: usize,
    pinned_idle_bytes: usize,
}

impl ArenaPool {
    fn new(max_device_idle_bytes: usize, max_pinned_idle_bytes: usize) -> Self {
        Self {
            device_free: SizeClassPool::new(),
            pinned_free: SizeClassPool::new(),
            tick: 0,
            max_device_idle_bytes,
            max_pinned_idle_bytes,
            device_allocations: 0,
            device_reuses: 0,
            device_evictions: 0,
            device_live_bytes: 0,
            device_high_water_bytes: 0,
            device_idle_bytes: 0,
            pinned_allocations: 0,
            pinned_reuses: 0,
            pinned_evictions: 0,
            pinned_live_bytes: 0,
            pinned_high_water_bytes: 0,
            pinned_idle_bytes: 0,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn evict_device_lru(&mut self) -> EvictedBuffers<HipBuffer> {
        if self.device_idle_bytes <= self.max_device_idle_bytes {
            return EvictedBuffers::Empty;
        }
        let mut evicted = EvictedBuffers::Empty;
        while self.device_idle_bytes > self.max_device_idle_bytes {
            let Some(buf) = self.device_free.evict_oldest() else {
                break;
            };
            let len = buf.byte_len();
            self.device_idle_bytes = self.device_idle_bytes.saturating_sub(len);
            self.device_live_bytes = self.device_live_bytes.saturating_sub(len);
            self.device_evictions += 1;
            evicted.push(buf);
        }
        evicted
    }

    fn evict_pinned_lru(&mut self) -> EvictedBuffers<PinnedHostBuffer> {
        if self.pinned_idle_bytes <= self.max_pinned_idle_bytes {
            return EvictedBuffers::Empty;
        }
        let mut evicted = EvictedBuffers::Empty;
        while self.pinned_idle_bytes > self.max_pinned_idle_bytes {
            let Some(buf) = self.pinned_free.evict_oldest() else {
                break;
            };
            let len = buf.byte_len();
            self.pinned_idle_bytes = self.pinned_idle_bytes.saturating_sub(len);
            self.pinned_live_bytes = self.pinned_live_bytes.saturating_sub(len);
            self.pinned_evictions += 1;
            evicted.push(buf);
        }
        evicted
    }
}

/// Thread-safe LRU pool of [`HipBuffer`] (VRAM) and [`PinnedHostBuffer`] (page-locked host RAM)
/// allocations, eliminating steady-state `hipMalloc` / `hipHostMalloc` overhead.
pub struct HipArena {
    ctx: &'static HipContext,
    pool: Mutex<ArenaPool>,
}

impl HipArena {
    /// Create a new [`HipArena`] bound to `ctx` with automatic VRAM-aware LRU idle caps.
    pub fn new(ctx: &'static HipContext) -> Self {
        let vram_quarter =
            (ctx.info().total_global_mem / 4).min(DEFAULT_MAX_DEVICE_IDLE_BYTES as u64) as usize;
        let max_dev = vram_quarter.max(64 * 1024 * 1024);
        Self::with_limits(ctx, max_dev, DEFAULT_MAX_PINNED_IDLE_BYTES)
    }

    /// Create a new [`HipArena`] with explicit idle-memory eviction caps (in bytes).
    #[inline]
    pub fn with_limits(
        ctx: &'static HipContext,
        max_device_idle_bytes: usize,
        max_pinned_idle_bytes: usize,
    ) -> Self {
        Self {
            ctx,
            pool: Mutex::new(ArenaPool::new(max_device_idle_bytes, max_pinned_idle_bytes)),
        }
    }

    /// Return the process-wide global [`HipArena`] when HIP is available.
    #[inline]
    pub fn global() -> Option<&'static Self> {
        static GLOBAL_ARENA: OnceLock<Option<HipArena>> = OnceLock::new();
        if hip_disabled_by_env() {
            return None;
        }
        GLOBAL_ARENA
            .get_or_init(|| HipContext::global().map(HipArena::new))
            .as_ref()
    }

    /// Return the [`HipContext`] owning allocations in this arena.
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Return the current maximum idle device VRAM pool cap in bytes.
    #[inline]
    pub fn max_device_idle_bytes(&self) -> usize {
        let guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.max_device_idle_bytes
    }

    /// Update the maximum idle device VRAM pool cap, evicting least-recently-used idle buffers
    /// immediately if the current pool exceeds `max_bytes`.
    pub fn set_max_device_idle_bytes(&self, max_bytes: usize) {
        let evicted = {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.max_device_idle_bytes = max_bytes;
            guard.evict_device_lru()
        };
        drop(evicted);
    }

    /// Lease a device-resident [`HipBuffer`] with at least `min_bytes` capacity.
    ///
    /// Reuses the smallest idle pooled buffer (`<= 4x` size cap) when available, and rounds new
    /// allocations up to power-of-two size classes (up to `16 MiB`) to absorb minor size jitter
    /// without triggering `hipMalloc` synchronization stalls.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on size overflow, or
    /// [`HipError::AllocationFailed`] / [`HipError::Unavailable`] if `hipMalloc` fails.
    pub fn lease_device_bytes(&self, min_bytes: usize) -> Result<HipBufferLease<'_>, HipError> {
        let aligned = allocation_size(min_bytes)?;
        let max_acceptable = aligned.saturating_mul(4).max(HIP_BUFFER_ALIGN * 16);
        let max_idle = {
            if let Ok(mut guard) = self.pool.lock() {
                if let Some(mut buf) = guard.device_free.pop_best_fit(aligned, max_acceptable) {
                    guard.device_idle_bytes =
                        guard.device_idle_bytes.saturating_sub(buf.byte_len());
                    buf.set_logical_bytes(min_bytes);
                    guard.device_reuses += 1;
                    return Ok(HipBufferLease {
                        arena: self,
                        buf: Some(buf),
                    });
                }
                guard.max_device_idle_bytes
            } else {
                DEFAULT_MAX_DEVICE_IDLE_BYTES
            }
        };

        let slab_bytes = arena_slab_bytes(aligned, max_idle);
        let mut buf = self.ctx.alloc_device_bytes(slab_bytes)?;
        buf.set_logical_bytes(min_bytes);
        let cap = buf.byte_len();
        if let Ok(mut guard) = self.pool.lock() {
            guard.device_allocations += 1;
            guard.device_live_bytes = guard.device_live_bytes.saturating_add(cap);
            guard.device_high_water_bytes =
                guard.device_high_water_bytes.max(guard.device_live_bytes);
        }
        Ok(HipBufferLease {
            arena: self,
            buf: Some(buf),
        })
    }

    /// Lease a device-resident [`HipBuffer`] sized for at least `len` elements of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates allocation errors.
    pub fn lease_device<T: Copy>(&self, len: usize) -> Result<HipBufferLease<'_>, HipError> {
        let bytes =
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipArena::lease_device element count overflow".into(),
                })?;
        self.lease_device_bytes(bytes)
    }

    /// Lease a page-locked [`PinnedHostBuffer`] with at least `min_bytes` capacity.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on size overflow, or
    /// [`HipError::AllocationFailed`] / [`HipError::Unavailable`] if `hipHostMalloc` fails.
    pub fn lease_pinned_bytes(&self, min_bytes: usize) -> Result<PinnedBufferLease<'_>, HipError> {
        let aligned = allocation_size(min_bytes)?;
        let max_acceptable = aligned.saturating_mul(4).max(HIP_BUFFER_ALIGN * 16);
        let max_idle = {
            if let Ok(mut guard) = self.pool.lock() {
                if let Some(mut buf) = guard.pinned_free.pop_best_fit(aligned, max_acceptable) {
                    guard.pinned_idle_bytes =
                        guard.pinned_idle_bytes.saturating_sub(buf.byte_len());
                    buf.set_logical_bytes(min_bytes);
                    guard.pinned_reuses += 1;
                    return Ok(PinnedBufferLease {
                        arena: self,
                        buf: Some(buf),
                    });
                }
                guard.max_pinned_idle_bytes
            } else {
                DEFAULT_MAX_PINNED_IDLE_BYTES
            }
        };

        let slab_bytes = arena_slab_bytes(aligned, max_idle);
        let mut buf = self.ctx.alloc_pinned_bytes(slab_bytes)?;
        buf.set_logical_bytes(min_bytes);
        let cap = buf.byte_len();
        if let Ok(mut guard) = self.pool.lock() {
            guard.pinned_allocations += 1;
            guard.pinned_live_bytes = guard.pinned_live_bytes.saturating_add(cap);
            guard.pinned_high_water_bytes =
                guard.pinned_high_water_bytes.max(guard.pinned_live_bytes);
        }
        Ok(PinnedBufferLease {
            arena: self,
            buf: Some(buf),
        })
    }

    /// Pre-allocate and pool device buffers for each byte size in `sizes`, avoiding cold
    /// `hipMalloc` synchronization stalls during subsequent latency-sensitive solver loops.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`], [`HipError::AllocationFailed`], or
    /// [`HipError::Unavailable`] if any pre-allocation fails.
    pub fn prewarm_device_bytes(&self, sizes: &[usize]) -> Result<(), HipError> {
        let mut held = Vec::with_capacity(sizes.len());
        for &size in sizes {
            held.push(self.lease_device_bytes(size)?);
        }
        drop(held);
        Ok(())
    }

    /// Pre-allocate and pool page-locked host buffers for each byte size in `sizes`, avoiding
    /// cold `hipHostMalloc` overhead during subsequent streaming transfers.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`], [`HipError::AllocationFailed`], or
    /// [`HipError::Unavailable`] if any pre-allocation fails.
    pub fn prewarm_pinned_bytes(&self, sizes: &[usize]) -> Result<(), HipError> {
        let mut held = Vec::with_capacity(sizes.len());
        for &size in sizes {
            held.push(self.lease_pinned_bytes(size)?);
        }
        drop(held);
        Ok(())
    }

    /// Lease a page-locked [`PinnedHostBuffer`] sized for at least `len` elements of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates allocation errors.
    pub fn lease_pinned<T: Copy>(&self, len: usize) -> Result<PinnedBufferLease<'_>, HipError> {
        let bytes =
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipArena::lease_pinned element count overflow".into(),
                })?;
        self.lease_pinned_bytes(bytes)
    }

    /// Snapshot current pool allocation, reuse, and LRU eviction counters.
    pub fn stats(&self) -> HipArenaStats {
        let guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        HipArenaStats {
            device_allocations: guard.device_allocations,
            device_reuses: guard.device_reuses,
            device_evictions: guard.device_evictions,
            pooled_device_buffers: guard.device_free.len(),
            pooled_device_bytes: guard.device_idle_bytes,
            device_high_water_bytes: guard.device_high_water_bytes,
            pinned_allocations: guard.pinned_allocations,
            pinned_reuses: guard.pinned_reuses,
            pinned_evictions: guard.pinned_evictions,
            pooled_pinned_buffers: guard.pinned_free.len(),
            pooled_pinned_bytes: guard.pinned_idle_bytes,
            pinned_high_water_bytes: guard.pinned_high_water_bytes,
        }
    }

    /// Release all currently idle device and pinned host buffers back to the HIP runtime.
    pub fn trim_idle(&self) {
        let (dev_evicted, pin_evicted) = if let Ok(mut guard) = self.pool.lock() {
            let dev_freed = guard.device_idle_bytes;
            let dev_bufs = guard.device_free.drain_all();
            guard.device_idle_bytes = 0;
            guard.device_live_bytes = guard.device_live_bytes.saturating_sub(dev_freed);

            let pin_freed = guard.pinned_idle_bytes;
            let pin_bufs = guard.pinned_free.drain_all();
            guard.pinned_idle_bytes = 0;
            guard.pinned_live_bytes = guard.pinned_live_bytes.saturating_sub(pin_freed);
            (dev_bufs, pin_bufs)
        } else {
            (Vec::new(), Vec::new())
        };
        // Drop `hipFree` / `hipHostFree` outside the pool mutex so concurrent leases never stall.
        drop(dev_evicted);
        drop(pin_evicted);
    }
}

/// RAII lease handle for a device-resident [`HipBuffer`] borrowed from a [`HipArena`].
pub struct HipBufferLease<'a> {
    arena: &'a HipArena,
    buf: Option<HipBuffer>,
}

impl Deref for HipBufferLease<'_> {
    type Target = HipBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("active HipBufferLease")
    }
}

impl DerefMut for HipBufferLease<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("active HipBufferLease")
    }
}

impl Drop for HipBufferLease<'_> {
    fn drop(&mut self) {
        let evicted = if let Some(buf) = self.buf.take()
            && let Ok(mut guard) = self.arena.pool.lock()
        {
            let cap = buf.byte_len();
            let tick = guard.next_tick();
            guard.device_free.push(buf, tick);
            guard.device_idle_bytes = guard.device_idle_bytes.saturating_add(cap);
            guard.evict_device_lru()
        } else {
            EvictedBuffers::Empty
        };
        drop(evicted);
    }
}

/// RAII lease handle for a page-locked [`PinnedHostBuffer`] borrowed from a [`HipArena`].
pub struct PinnedBufferLease<'a> {
    arena: &'a HipArena,
    buf: Option<PinnedHostBuffer>,
}

impl Deref for PinnedBufferLease<'_> {
    type Target = PinnedHostBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("active PinnedBufferLease")
    }
}

impl DerefMut for PinnedBufferLease<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("active PinnedBufferLease")
    }
}

impl Drop for PinnedBufferLease<'_> {
    fn drop(&mut self) {
        let evicted = if let Some(buf) = self.buf.take()
            && let Ok(mut guard) = self.arena.pool.lock()
        {
            let cap = buf.byte_len();
            let tick = guard.next_tick();
            guard.pinned_free.push(buf, tick);
            guard.pinned_idle_bytes = guard.pinned_idle_bytes.saturating_add(cap);
            guard.evict_pinned_lru()
        } else {
            EvictedBuffers::Empty
        };
        drop(evicted);
    }
}

/// Snapshot of [`HipPinnedPool`] `4 KiB`-aligned allocation, reuse, and LRU eviction telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipPinnedPoolStats {
    /// Total standard `hipHostMalloc` slabs created over the lifetime of this pool.
    pub allocations: usize,
    /// Total standard pinned leases satisfied by reusing a pooled `4 KiB`-aligned slab.
    pub reuses: usize,
    /// Total zero-copy mapped (`hipHostMallocMapped`) slabs created over the lifetime of this pool.
    pub mapped_allocations: usize,
    /// Total zero-copy mapped leases satisfied by reusing a pooled `4 KiB`-aligned slab.
    pub mapped_reuses: usize,
    /// Total idle pinned slabs evicted under the LRU byte limit.
    pub evictions: usize,
    /// Standard pinned slabs currently idle in the pool.
    pub pooled_buffers: usize,
    /// Mapped pinned slabs currently idle in the pool.
    pub pooled_mapped_buffers: usize,
    /// Current idle pinned host bytes retained in the pool (standard + mapped).
    pub pooled_bytes: usize,
    /// High-water total bytes of pinned host memory held by this pool.
    pub high_water_bytes: usize,
}

struct PinnedPoolInner {
    free: SizeClassPool<PinnedHostBuffer, PINNED_MIN_CLASS_SHIFT, PINNED_POW2_CLASSES>,
    mapped_free: SizeClassPool<PinnedHostBuffer, PINNED_MIN_CLASS_SHIFT, PINNED_POW2_CLASSES>,
    tick: u64,
    max_idle_bytes: usize,
    allocations: usize,
    reuses: usize,
    mapped_allocations: usize,
    mapped_reuses: usize,
    evictions: usize,
    live_bytes: usize,
    high_water_bytes: usize,
    idle_bytes: usize,
}

impl PinnedPoolInner {
    fn new(max_idle_bytes: usize) -> Self {
        Self {
            free: SizeClassPool::new(),
            mapped_free: SizeClassPool::new(),
            tick: 0,
            max_idle_bytes,
            allocations: 0,
            reuses: 0,
            mapped_allocations: 0,
            mapped_reuses: 0,
            evictions: 0,
            live_bytes: 0,
            high_water_bytes: 0,
            idle_bytes: 0,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn evict_lru(&mut self) -> EvictedBuffers<PinnedHostBuffer> {
        if self.idle_bytes <= self.max_idle_bytes {
            return EvictedBuffers::Empty;
        }
        let mut evicted = EvictedBuffers::Empty;
        while self.idle_bytes > self.max_idle_bytes {
            let oldest_std = self.free.oldest_location();
            let oldest_map = self.mapped_free.oldest_location();

            let removed = match (oldest_std, oldest_map) {
                (Some((loc_s, t_s)), Some((loc_m, t_m))) => {
                    if t_s <= t_m {
                        self.free.evict_at(loc_s)
                    } else {
                        self.mapped_free.evict_at(loc_m)
                    }
                }
                (Some((loc_s, _)), None) => self.free.evict_at(loc_s),
                (None, Some((loc_m, _))) => self.mapped_free.evict_at(loc_m),
                (None, None) => None,
            };
            let Some(removed) = removed else {
                break;
            };
            let len = removed.byte_len();
            self.idle_bytes = self.idle_bytes.saturating_sub(len);
            self.live_bytes = self.live_bytes.saturating_sub(len);
            self.evictions += 1;
            evicted.push(removed);
        }
        evicted
    }
}

/// Thread-safe `4 KiB`-aligned pre-registered pinned host memory pool eliminating repeated
/// `hipHostMalloc` / `hipHostFree` driver stalls across high-throughput PCIe SDMA streaming
/// and zero-copy mapped GPU->host status readbacks.
///
/// Steady-state [`Self::lease_bytes`] and [`Self::lease_mapped_bytes`] hits perform zero OS
/// driver calls and zero Rust heap allocations.
pub struct HipPinnedPool {
    ctx: &'static HipContext,
    inner: Mutex<PinnedPoolInner>,
}

impl HipPinnedPool {
    /// Create a new `4 KiB`-aligned [`HipPinnedPool`] bound to `ctx` with a default `256 MiB`
    /// idle LRU cap.
    pub fn new(ctx: &'static HipContext) -> Self {
        Self::with_max_idle_bytes(ctx, DEFAULT_MAX_PINNED_IDLE_BYTES)
    }

    /// Create a new `4 KiB`-aligned [`HipPinnedPool`] with an explicit idle LRU eviction cap in
    /// bytes.
    #[inline]
    pub fn with_max_idle_bytes(ctx: &'static HipContext, max_idle_bytes: usize) -> Self {
        Self {
            ctx,
            inner: Mutex::new(PinnedPoolInner::new(max_idle_bytes)),
        }
    }

    /// Return the process-wide global [`HipPinnedPool`] when HIP is available.
    #[inline]
    pub fn global() -> Option<&'static Self> {
        static GLOBAL_PINNED_POOL: OnceLock<Option<HipPinnedPool>> = OnceLock::new();
        if hip_disabled_by_env() {
            return None;
        }
        GLOBAL_PINNED_POOL
            .get_or_init(|| HipContext::global().map(HipPinnedPool::new))
            .as_ref()
    }

    /// Return the [`HipContext`] owning allocations in this pool.
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Return the configured maximum idle pinned host memory cap in bytes.
    #[inline]
    pub fn max_idle_bytes(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.max_idle_bytes
    }

    /// Update the maximum idle pinned host memory cap, immediately evicting oldest idle slabs
    /// if the pool exceeds `max_bytes`.
    pub fn set_max_idle_bytes(&self, max_bytes: usize) {
        let evicted = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.max_idle_bytes = max_bytes;
            guard.evict_lru()
        };
        drop(evicted);
    }

    /// Pre-allocate and pool `4 KiB`-aligned standard pinned buffers for each byte size in `sizes`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`], [`HipError::AllocationFailed`], or
    /// [`HipError::Unavailable`] if any pre-allocation fails.
    pub fn prewarm_bytes(&self, sizes: &[usize]) -> Result<(), HipError> {
        let mut held = Vec::with_capacity(sizes.len());
        for &size in sizes {
            held.push(self.lease_bytes(size)?);
        }
        drop(held);
        Ok(())
    }

    /// Pre-allocate and pool `4 KiB`-aligned zero-copy mapped pinned buffers (`hipHostMallocMapped`)
    /// for each byte size in `sizes`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`],
    /// [`HipError::AllocationFailed`], or [`HipError::ExecutionFailed`] if any pre-allocation fails.
    pub fn prewarm_mapped_bytes(&self, sizes: &[usize]) -> Result<(), HipError> {
        let mut held = Vec::with_capacity(sizes.len());
        for &size in sizes {
            held.push(self.lease_mapped_bytes(size)?);
        }
        drop(held);
        Ok(())
    }

    /// Lease a `4 KiB`-aligned page-locked [`PinnedHostBuffer`] with at least `min_bytes` capacity.
    ///
    /// Rounds new allocations to `4 KiB`-multiple power-of-two size classes up to `16 MiB` (and
    /// exact `4 KiB` multiples above `16 MiB`), reusing idle slabs within `4x` capacity with zero
    /// driver stalls and zero Rust heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on size overflow, or
    /// [`HipError::AllocationFailed`] / [`HipError::Unavailable`] if `hipHostMalloc` fails.
    pub fn lease_bytes(&self, min_bytes: usize) -> Result<HipPinnedPoolLease<'_>, HipError> {
        let aligned = checked_align_pinned_page_bytes(min_bytes)?;
        let max_acceptable = aligned.saturating_mul(4).max(HIP_PINNED_PAGE_ALIGN * 4);
        let max_idle = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut buf) = guard.free.pop_best_fit(aligned, max_acceptable) {
                guard.idle_bytes = guard.idle_bytes.saturating_sub(buf.byte_len());
                buf.set_logical_bytes(min_bytes);
                guard.reuses += 1;
                return Ok(HipPinnedPoolLease {
                    pool: self,
                    buf: Some(buf),
                    mapped: false,
                });
            }
            guard.max_idle_bytes
        };

        let slab_bytes = arena_slab_bytes(aligned, max_idle);
        let mut buf = self.ctx.alloc_pinned_bytes(slab_bytes)?;
        buf.set_logical_bytes(min_bytes);
        let cap = buf.byte_len();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.allocations += 1;
            guard.live_bytes = guard.live_bytes.saturating_add(cap);
            guard.high_water_bytes = guard.high_water_bytes.max(guard.live_bytes);
        }
        Ok(HipPinnedPoolLease {
            pool: self,
            buf: Some(buf),
            mapped: false,
        })
    }

    /// Lease a `4 KiB`-aligned page-locked [`PinnedHostBuffer`] sized for at least `len` elements
    /// of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates allocation errors.
    pub fn lease<T: Copy>(&self, len: usize) -> Result<HipPinnedPoolLease<'_>, HipError> {
        let bytes =
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipPinnedPool::lease element count overflow".into(),
                })?;
        self.lease_bytes(bytes)
    }

    /// Lease a `4 KiB`-aligned zero-copy GPU-mapped [`PinnedHostBuffer`] (`hipHostMallocMapped` +
    /// `hipHostGetDevicePointer`) with at least `min_bytes` capacity.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`],
    /// [`HipError::AllocationFailed`], or [`HipError::ExecutionFailed`] if mapped host memory
    /// allocation fails.
    pub fn lease_mapped_bytes(&self, min_bytes: usize) -> Result<HipPinnedPoolLease<'_>, HipError> {
        let aligned = checked_align_pinned_page_bytes(min_bytes)?;
        let max_acceptable = aligned.saturating_mul(4).max(HIP_PINNED_PAGE_ALIGN * 4);
        let max_idle = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut buf) = guard.mapped_free.pop_best_fit(aligned, max_acceptable) {
                guard.idle_bytes = guard.idle_bytes.saturating_sub(buf.byte_len());
                buf.set_logical_bytes(min_bytes);
                guard.mapped_reuses += 1;
                return Ok(HipPinnedPoolLease {
                    pool: self,
                    buf: Some(buf),
                    mapped: true,
                });
            }
            guard.max_idle_bytes
        };

        let slab_bytes = arena_slab_bytes(aligned, max_idle);
        let mut buf = PinnedHostBuffer::new_mapped(self.ctx, slab_bytes)?;
        buf.set_logical_bytes(min_bytes);
        let cap = buf.byte_len();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.mapped_allocations += 1;
            guard.live_bytes = guard.live_bytes.saturating_add(cap);
            guard.high_water_bytes = guard.high_water_bytes.max(guard.live_bytes);
        }
        Ok(HipPinnedPoolLease {
            pool: self,
            buf: Some(buf),
            mapped: true,
        })
    }

    /// Lease a `4 KiB`-aligned zero-copy GPU-mapped [`PinnedHostBuffer`] sized for at least `len`
    /// elements of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on byte-length overflow, or propagates errors from
    /// [`Self::lease_mapped_bytes`].
    pub fn lease_mapped<T: Copy>(&self, len: usize) -> Result<HipPinnedPoolLease<'_>, HipError> {
        let bytes =
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| HipError::InvalidArgument {
                    message: "HipPinnedPool::lease_mapped element count overflow".into(),
                })?;
        self.lease_mapped_bytes(bytes)
    }

    /// Snapshot current pool allocation, reuse, and LRU eviction counters.
    pub fn stats(&self) -> HipPinnedPoolStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        HipPinnedPoolStats {
            allocations: guard.allocations,
            reuses: guard.reuses,
            mapped_allocations: guard.mapped_allocations,
            mapped_reuses: guard.mapped_reuses,
            evictions: guard.evictions,
            pooled_buffers: guard.free.len(),
            pooled_mapped_buffers: guard.mapped_free.len(),
            pooled_bytes: guard.idle_bytes,
            high_water_bytes: guard.high_water_bytes,
        }
    }

    /// Release all currently idle standard and mapped pinned host buffers back to the HIP runtime.
    pub fn trim_idle(&self) {
        let (std_evicted, map_evicted) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let freed = guard.idle_bytes;
            let std_bufs = guard.free.drain_all();
            let map_bufs = guard.mapped_free.drain_all();
            guard.idle_bytes = 0;
            guard.live_bytes = guard.live_bytes.saturating_sub(freed);
            (std_bufs, map_bufs)
        };
        drop(std_evicted);
        drop(map_evicted);
    }
}

/// RAII lease handle for a `4 KiB`-aligned [`PinnedHostBuffer`] borrowed from a [`HipPinnedPool`].
pub struct HipPinnedPoolLease<'a> {
    pool: &'a HipPinnedPool,
    buf: Option<PinnedHostBuffer>,
    mapped: bool,
}

impl Deref for HipPinnedPoolLease<'_> {
    type Target = PinnedHostBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("active HipPinnedPoolLease")
    }
}

impl DerefMut for HipPinnedPoolLease<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("active HipPinnedPoolLease")
    }
}

impl Drop for HipPinnedPoolLease<'_> {
    fn drop(&mut self) {
        let evicted = if let Some(buf) = self.buf.take()
            && let Ok(mut guard) = self.pool.inner.lock()
        {
            let cap = buf.byte_len();
            let tick = guard.next_tick();
            if self.mapped {
                guard.mapped_free.push(buf, tick);
            } else {
                guard.free.push(buf, tick);
            }
            guard.idle_bytes = guard.idle_bytes.saturating_add(cap);
            guard.evict_lru()
        } else {
            EvictedBuffers::Empty
        };
        drop(evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct FakeBuf {
        id: usize,
        len: usize,
    }

    impl PoolBuffer for FakeBuf {
        #[inline]
        fn byte_len(&self) -> usize {
            self.len
        }
    }

    #[test]
    fn size_class_pool_best_fit_mru_and_exact_lru_eviction() {
        let mut pool: SizeClassPool<FakeBuf, ARENA_MIN_CLASS_SHIFT, ARENA_POW2_CLASSES> =
            SizeClassPool::new();

        // Populate across multiple power-of-two classes and an oversized/non-pow2 overflow entry.
        pool.push(FakeBuf { id: 1, len: 4096 }, 10);
        pool.push(FakeBuf { id: 2, len: 16_384 }, 20);
        pool.push(FakeBuf { id: 3, len: 4096 }, 30);
        pool.push(FakeBuf { id: 4, len: 6144 }, 25); // non-pow2 -> overflow
        pool.push(
            FakeBuf {
                id: 5,
                len: 32 * 1024 * 1024,
            },
            40,
        ); // > 16 MiB -> overflow
        assert_eq!(pool.len(), 5);

        // Request 4096 -> must pop MRU (id 3, tick 30) from 4096 class.
        let got = pool.pop_best_fit(4096, 16_384).expect("fit 4096");
        assert_eq!(got, FakeBuf { id: 3, len: 4096 });

        // Request 5120 -> overflow 6144 is tighter than 16_384 pow2 class!
        let got2 = pool.pop_best_fit(5120, 20_480).expect("fit 5120");
        assert_eq!(got2, FakeBuf { id: 4, len: 6144 });

        // Request 256 -> smallest fitting class within <= 4096 is 4096 (id 1).
        let got3 = pool.pop_best_fit(256, 4096).expect("fit 256");
        assert_eq!(got3, FakeBuf { id: 1, len: 4096 });

        // Request 256 again -> 16_384 exceeds max_acceptable=4096 -> None!
        assert_eq!(pool.pop_best_fit(256, 4096), None);

        // Request 24 MiB -> hits oversized 32 MiB overflow buffer.
        let got4 = pool
            .pop_best_fit(24 * 1024 * 1024, 96 * 1024 * 1024)
            .expect("fit 24 MiB");
        assert_eq!(
            got4,
            FakeBuf {
                id: 5,
                len: 32 * 1024 * 1024
            }
        );

        // Re-insert with staggered ticks across classes and verify strict global-LRU eviction order.
        pool.push(FakeBuf { id: 10, len: 256 }, 50);
        pool.push(
            FakeBuf {
                id: 11,
                len: 65_536,
            },
            51,
        );
        pool.push(FakeBuf { id: 12, len: 256 }, 52);
        pool.push(
            FakeBuf {
                id: 13,
                len: 20 * 1024 * 1024,
            },
            53,
        );

        // Remaining ticks: id 2 (20), id 10 (50), id 11 (51), id 12 (52), id 13 (53).
        let evicted_ids: Vec<usize> =
            std::iter::from_fn(|| pool.evict_oldest().map(|b| b.id)).collect();
        assert_eq!(evicted_ids, vec![2, 10, 11, 12, 13]);
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.non_empty_mask, 0);
    }

    #[test]
    fn size_class_pool_handles_64_size_churn_and_drain() {
        let mut pool: SizeClassPool<FakeBuf, ARENA_MIN_CLASS_SHIFT, ARENA_POW2_CLASSES> =
            SizeClassPool::new();
        let mut tick = 0u64;
        for i in 0..64usize {
            let aligned = (i + 1) * 4096;
            let slab = arena_slab_bytes(aligned, DEFAULT_MAX_DEVICE_IDLE_BYTES);
            tick += 1;
            pool.push(FakeBuf { id: i, len: slab }, tick);
        }
        assert_eq!(pool.len(), 64);

        for iter in 0..512usize {
            let aligned = ((iter % 64) + 1) * 4096;
            let max_acc = aligned.saturating_mul(4).max(HIP_BUFFER_ALIGN * 16);
            let buf = pool
                .pop_best_fit(aligned, max_acc)
                .expect("64-size churn must always hit");
            assert!(buf.len >= aligned && buf.len <= max_acc);
            tick += 1;
            pool.push(buf, tick);
        }
        assert_eq!(pool.len(), 64);

        let drained = pool.drain_all();
        assert_eq!(drained.len(), 64);
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.non_empty_mask, 0);
    }
}
