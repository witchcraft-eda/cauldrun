//! $O(1)$ power-of-two size-classed, LRU working-set-budgeted pool ([`SharedMetalArena`]) of
//! `16 KiB`-page-aligned Unified-Memory [`SharedMetalBuffer`] leases with `MTLPurgeableStateVolatile`
//! idle page hints, drop-outside-mutex eviction, and optional [`MemoryBudget`] coordination.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{
    METAL_PAGE_ALIGN, MetalContext, MetalError, MetalPurgeableState, SharedMetalBuffer,
    allocation_size, metal_disabled_by_env,
};
use cauldrun_core::MemoryBudget;
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, OnceLock};

/// Fallback idle-pool cap (`256 MiB`) when a device reports `0` for recommended working set.
const FALLBACK_MAX_POOLED_BYTES: usize = 256 * 1024 * 1024;
/// Power-of-two shift for [`METAL_PAGE_ALIGN`] (`2^14 = 16 KiB`).
const MIN_CLASS_SHIFT: u32 = 14;
/// Number of power-of-two size classes from `16 KiB` (`2^14`) through `256 MiB` (`2^28`).
const POW2_CLASSES: usize = 15;
/// Maximum slab size rounded up to a power of two (`16 MiB`); larger buffers round to `16 KiB`.
const MAX_POW2_SLAB_BYTES: usize = 16 * 1024 * 1024;

/// Snapshot of [`SharedMetalArena`] allocation, reuse, and LRU eviction telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalArenaStats {
    /// Total `MTLBuffer` allocations created over the lifetime of this arena.
    pub total_allocations: usize,
    /// Total leases satisfied by reusing a pooled `16 KiB`-page-aligned buffer (`0` new allocs).
    pub total_reuses: usize,
    /// Number of buffers currently idle in the free-list pool.
    pub pooled_buffers: usize,
    /// Total bytes currently held idle in the free-list pool.
    pub pooled_bytes: usize,
    /// High-water total bytes of live `MTLResourceStorageModeShared` memory.
    pub high_water_bytes: usize,
    /// Total idle buffers evicted to stay within the working-set budget.
    pub evictions: usize,
}

/// Zero-allocation container for evicted buffers dropped outside the pool mutex (`Empty` or `One`
/// incur zero Rust heap allocations; spills to `Vec` only when multiple buffers evict at once).
enum EvictedBuffers {
    Empty,
    One(SharedMetalBuffer),
    Many(Vec<SharedMetalBuffer>),
}

impl EvictedBuffers {
    #[inline]
    fn push(&mut self, buf: SharedMetalBuffer) {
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

struct PooledEntry {
    buf: SharedMetalBuffer,
    last_used_tick: u64,
}

/// $O(1)$ power-of-two size-classed free list with `u32` occupancy bitmask lookup and $O(1)$
/// global-LRU eviction (inspecting at most `POW2_CLASSES <= 15` deque fronts plus `overflow`).
struct SizeClassPool {
    classes: [VecDeque<PooledEntry>; POW2_CLASSES],
    overflow: VecDeque<PooledEntry>,
    non_empty_mask: u32,
    count: usize,
}

impl SizeClassPool {
    const MIN_SLAB_BYTES: usize = 1usize << MIN_CLASS_SHIFT;
    const MAX_POW2_BYTES: usize = 1usize << (MIN_CLASS_SHIFT + (POW2_CLASSES as u32) - 1);

    fn new() -> Self {
        Self {
            classes: [const { VecDeque::new() }; POW2_CLASSES],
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
        if cap.is_power_of_two() && (Self::MIN_SLAB_BYTES..=Self::MAX_POW2_BYTES).contains(&cap) {
            Some(cap.trailing_zeros() as usize - MIN_CLASS_SHIFT as usize)
        } else {
            None
        }
    }

    #[inline]
    fn push(&mut self, buf: SharedMetalBuffer, tick: u64) {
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
    fn pop_best_fit(&mut self, aligned: usize, max_acceptable: usize) -> Option<SharedMetalBuffer> {
        let mut pow2_hit: Option<(usize, usize)> = None;

        if aligned <= Self::MAX_POW2_BYTES && self.non_empty_mask != 0 {
            let min_pow2 = aligned.max(Self::MIN_SLAB_BYTES).next_power_of_two();
            let min_class = (min_pow2.trailing_zeros() - MIN_CLASS_SHIFT) as usize;
            let max_shift = max_acceptable.max(Self::MIN_SLAB_BYTES).ilog2();
            let max_class = (max_shift - MIN_CLASS_SHIFT).min((POW2_CLASSES - 1) as u32) as usize;

            if min_class <= max_class {
                let upper = (1u32 << (max_class + 1)) - 1;
                let lower = (1u32 << min_class) - 1;
                let hits = self.non_empty_mask & (upper & !lower);
                if hits != 0 {
                    let cls = hits.trailing_zeros() as usize;
                    pow2_hit = Some((cls, 1usize << (MIN_CLASS_SHIFT + cls as u32)));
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
    fn evict_oldest(&mut self) -> Option<SharedMetalBuffer> {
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

        let (loc, _) = best?;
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

    fn drain_all(&mut self) -> Vec<SharedMetalBuffer> {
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
fn arena_slab_bytes(aligned: usize, max_pooled_bytes: usize) -> usize {
    if aligned <= MAX_POW2_SLAB_BYTES
        && let Some(pow2) = aligned.checked_next_power_of_two()
        && pow2 <= max_pooled_bytes.max(aligned)
    {
        return pow2;
    }

    aligned
}

struct ArenaPool {
    free: SizeClassPool,
    tick: u64,
    total_allocations: usize,
    total_reuses: usize,
    pooled_bytes: usize,
    live_bytes: usize,
    high_water_bytes: usize,
    max_pooled_bytes: usize,
    evictions: usize,
}

impl ArenaPool {
    fn new(max_pooled_bytes: usize) -> Self {
        Self {
            free: SizeClassPool::new(),
            tick: 0,
            total_allocations: 0,
            total_reuses: 0,
            pooled_bytes: 0,
            live_bytes: 0,
            high_water_bytes: 0,
            max_pooled_bytes,
            evictions: 0,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn evict_to_budget(&mut self) -> (EvictedBuffers, usize) {
        if self.pooled_bytes <= self.max_pooled_bytes {
            return (EvictedBuffers::Empty, 0);
        }

        let mut evicted = EvictedBuffers::Empty;
        let mut evicted_bytes = 0usize;

        while self.pooled_bytes > self.max_pooled_bytes {
            let Some(buf) = self.free.evict_oldest() else {
                self.pooled_bytes = 0;
                break;
            };

            let len = buf.byte_len();
            self.pooled_bytes = self.pooled_bytes.saturating_sub(len);
            self.live_bytes = self.live_bytes.saturating_sub(len);
            self.evictions = self.evictions.saturating_add(1);
            evicted_bytes = evicted_bytes.saturating_add(len);
            evicted.push(buf);
        }

        (evicted, evicted_bytes)
    }
}

/// Thread-safe, $O(1)$ size-classed, LRU-budgeted pool of `16 KiB`-page-aligned
/// `MTLResourceStorageModeShared` Unified-Memory buffers (`0` per-solve `MTLBuffer` reallocations,
/// `0` CPU↔GPU memory copies, `MTLPurgeableStateVolatile` on idle pooled buffers, drop-outside-mutex
/// eviction, and optional [`MemoryBudget`] coordination).
pub struct SharedMetalArena {
    ctx: &'static MetalContext,
    pool: Mutex<ArenaPool>,
    purgeable_idle: bool,
    budget: Option<Arc<MemoryBudget>>,
}

impl SharedMetalArena {
    /// Compute the default idle-pool working-set cap (`25%` of `recommended_max_working_set_size`).
    #[inline]
    pub fn default_max_pooled_bytes(ctx: &MetalContext) -> usize {
        let ws = ctx.recommended_max_working_set_size();
        if ws == 0 {
            return FALLBACK_MAX_POOLED_BYTES;
        }

        let quarter = ws / 4;
        (quarter.min(usize::MAX as u64) as usize).max(METAL_PAGE_ALIGN)
    }

    /// Create a new isolated [`SharedMetalArena`] bound to `ctx` with the default working-set cap.
    #[inline]
    pub fn new(ctx: &'static MetalContext) -> Self {
        Self::with_max_pooled_bytes(ctx, Self::default_max_pooled_bytes(ctx))
    }

    /// Create a new isolated [`SharedMetalArena`] bound to `ctx` with an explicit idle-pool byte cap.
    ///
    /// When returning a leased buffer would cause idle pooled bytes to exceed `max_pooled_bytes`,
    /// the least-recently-used idle buffers are evicted automatically outside the pool mutex.
    /// Passing `0` disables idle pooling so returned buffers are freed immediately.
    #[inline]
    pub fn with_max_pooled_bytes(ctx: &'static MetalContext, max_pooled_bytes: usize) -> Self {
        Self {
            ctx,
            pool: Mutex::new(ArenaPool::new(max_pooled_bytes)),
            purgeable_idle: true,
            budget: None,
        }
    }

    /// Create a new isolated [`SharedMetalArena`] coordinated with a shared [`MemoryBudget`].
    ///
    /// Live allocations (active + idle pooled) reserve bytes from `budget`, automatically
    /// trimming idle pooled buffers under pressure and releasing bytes back to `budget` whenever
    /// buffers are evicted, trimmed, purged, or when this arena drops.
    #[inline]
    pub fn with_memory_budget(
        ctx: &'static MetalContext,
        max_pooled_bytes: usize,
        budget: Arc<MemoryBudget>,
    ) -> Self {
        Self {
            ctx,
            pool: Mutex::new(ArenaPool::new(max_pooled_bytes)),
            purgeable_idle: true,
            budget: Some(budget),
        }
    }

    /// Configure whether idle pooled buffers transition to `MTLPurgeableStateVolatile` while
    /// sitting in the free list (enabled by default).
    #[must_use]
    #[inline]
    pub const fn with_purgeable_idle(mut self, enabled: bool) -> Self {
        self.purgeable_idle = enabled;
        self
    }

    /// Borrow the optional [`MemoryBudget`] coordinated with this arena.
    #[inline]
    pub fn memory_budget(&self) -> Option<&Arc<MemoryBudget>> {
        self.budget.as_ref()
    }

    /// Return the process-wide global [`SharedMetalArena`] when Metal is available.
    #[inline]
    pub fn global() -> Option<&'static Self> {
        static GLOBAL_ARENA: OnceLock<Option<SharedMetalArena>> = OnceLock::new();
        if metal_disabled_by_env() {
            return None;
        }

        GLOBAL_ARENA
            .get_or_init(|| MetalContext::global().map(SharedMetalArena::new))
            .as_ref()
    }

    /// Return the device context that owns the pooled allocations.
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Return the current maximum idle-pool working-set cap in bytes.
    #[inline]
    pub fn max_pooled_bytes(&self) -> usize {
        let guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.max_pooled_bytes
    }

    /// Update the idle-pool byte cap, immediately evicting the oldest idle buffers outside the
    /// pool mutex if needed.
    pub fn set_max_pooled_bytes(&self, max_pooled_bytes: usize) {
        let (evicted, evicted_bytes) = {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.max_pooled_bytes = max_pooled_bytes;
            guard.evict_to_budget()
        };

        drop(evicted);
        if evicted_bytes > 0
            && let Some(ref budget) = self.budget
        {
            budget.release_raw(evicted_bytes as u64);
        }
    }

    /// Lease a `16 KiB`-page-aligned shared buffer with at least `min_bytes` capacity.
    ///
    /// Reuses the smallest fitting idle power-of-two size class (`<= 4x` size cap) in $O(1)$
    /// with zero `MTLBuffer` allocations and zero Rust heap allocations on steady-state solves.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `min_bytes` overflows page alignment, or
    /// [`MetalError::AllocationFailed`] / [`MetalError::Unavailable`] if buffer allocation or
    /// [`MemoryBudget`] reservation fails.
    pub fn lease_bytes(&self, min_bytes: usize) -> Result<SharedBufferLease<'_>, MetalError> {
        let aligned = allocation_size(min_bytes)?;
        let max_acceptable = aligned.saturating_mul(4).max(METAL_PAGE_ALIGN * 4);

        let max_idle = loop {
            let popped = {
                let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(buf) = guard.free.pop_best_fit(aligned, max_acceptable) {
                    let cap = buf.byte_len();
                    guard.pooled_bytes = guard.pooled_bytes.saturating_sub(cap);
                    guard.total_reuses += 1;
                    Ok(buf)
                } else {
                    Err(guard.max_pooled_bytes)
                }
            };

            match popped {
                Ok(mut buf) => {
                    if self.purgeable_idle {
                        let prev = buf.set_purgeable_state(MetalPurgeableState::NonVolatile);
                        if prev == MetalPurgeableState::Empty {
                            // Backing pages were reclaimed by macOS VM while volatile; drop and retry.
                            let cap = buf.byte_len();
                            {
                                let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                                guard.total_reuses = guard.total_reuses.saturating_sub(1);
                                guard.live_bytes = guard.live_bytes.saturating_sub(cap);
                                guard.evictions = guard.evictions.saturating_add(1);
                            }

                            drop(buf);
                            if let Some(ref budget) = self.budget {
                                budget.release_raw(cap as u64);
                            }
                            continue;
                        }
                    }

                    let cap = buf.byte_len();
                    assert!(min_bytes <= cap);
                    buf.set_logical_bytes(min_bytes);

                    return Ok(SharedBufferLease {
                        arena: self,
                        buf: Some(buf),
                    });
                }
                Err(cap_limit) => break cap_limit,
            }
        };

        let slab_bytes = arena_slab_bytes(aligned, max_idle);

        if let Some(ref budget) = self.budget
            && budget.try_reserve_raw(slab_bytes as u64).is_err()
        {
            self.trim_idle();
            if budget.try_reserve_raw(slab_bytes as u64).is_err() {
                return Err(MetalError::AllocationFailed { bytes: slab_bytes });
            }
        }

        let mut buf = match self.ctx.alloc_shared_bytes(slab_bytes) {
            Ok(b) => b,
            Err(err) => {
                if let Some(ref budget) = self.budget {
                    budget.release_raw(slab_bytes as u64);
                }
                return Err(err);
            }
        };

        let cap = buf.byte_len();
        assert!(min_bytes <= cap);
        buf.set_logical_bytes(min_bytes);

        {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.total_allocations += 1;
            guard.live_bytes = guard.live_bytes.saturating_add(cap);
            guard.high_water_bytes = guard.high_water_bytes.max(guard.live_bytes);
        }

        Ok(SharedBufferLease {
            arena: self,
            buf: Some(buf),
        })
    }

    /// Lease a `16 KiB`-page-aligned shared buffer sized for at least `len` elements of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `len * size_of::<T>()` overflows, or propagates
    /// allocation errors from [`Self::lease_bytes`].
    pub fn lease<T: Copy>(&self, len: usize) -> Result<SharedBufferLease<'_>, MetalError> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            MetalError::InvalidArgument {
                message: "arena lease element count overflow".into(),
            }
        })?;
        self.lease_bytes(bytes)
    }

    /// Snapshot current allocation, reuse, and eviction counts.
    pub fn stats(&self) -> MetalArenaStats {
        let guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        MetalArenaStats {
            total_allocations: guard.total_allocations,
            total_reuses: guard.total_reuses,
            pooled_buffers: guard.free.len(),
            pooled_bytes: guard.pooled_bytes,
            high_water_bytes: guard.high_water_bytes,
            evictions: guard.evictions,
        }
    }

    /// Release all currently idle pooled buffers outside the pool mutex (e.g., on memory pressure).
    pub fn trim_idle(&self) {
        let (evicted, freed) = {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let freed = guard.pooled_bytes;
            let bufs = guard.free.drain_all();
            guard.pooled_bytes = 0;
            guard.live_bytes = guard.live_bytes.saturating_sub(freed);
            (bufs, freed)
        };

        drop(evicted);
        if freed > 0
            && let Some(ref budget) = self.budget
        {
            budget.release_raw(freed as u64);
        }
    }
}

impl Drop for SharedMetalArena {
    fn drop(&mut self) {
        let remaining = self
            .pool
            .get_mut()
            .map_or(0, |pool| std::mem::take(&mut pool.live_bytes));

        if remaining > 0
            && let Some(ref budget) = self.budget
        {
            budget.release_raw(remaining as u64);
        }
    }
}

/// RAII lease handle for a [`SharedMetalBuffer`] borrowed from a [`SharedMetalArena`].
/// Automatically transitions the buffer to `MTLPurgeableStateVolatile` and returns it to the
/// $O(1)$ size-class free list on drop (`0` reallocations), evicting oldest idle buffers outside
/// the pool mutex if the working-set cap would be exceeded.
pub struct SharedBufferLease<'a> {
    arena: &'a SharedMetalArena,
    buf: Option<SharedMetalBuffer>,
}

impl Deref for SharedBufferLease<'_> {
    type Target = SharedMetalBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("active SharedBufferLease")
    }
}

impl DerefMut for SharedBufferLease<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("active SharedBufferLease")
    }
}

impl Drop for SharedBufferLease<'_> {
    fn drop(&mut self) {
        let Some(buf) = self.buf.take() else {
            return;
        };

        let cap = buf.byte_len();
        if self.arena.purgeable_idle {
            let _ = buf.set_purgeable_state(MetalPurgeableState::Volatile);
        }

        let (evicted, evicted_bytes) = {
            let mut guard = self.arena.pool.lock().unwrap_or_else(|e| e.into_inner());

            if cap > guard.max_pooled_bytes {
                guard.live_bytes = guard.live_bytes.saturating_sub(cap);
                guard.evictions = guard.evictions.saturating_add(1);
                (EvictedBuffers::One(buf), cap)
            } else {
                let tick = guard.next_tick();
                guard.pooled_bytes = guard.pooled_bytes.saturating_add(cap);
                guard.free.push(buf, tick);
                guard.evict_to_budget()
            }
        };

        // Drop evicted `MTLBuffer`s and release `MemoryBudget` strictly outside the pool mutex.
        drop(evicted);
        if evicted_bytes > 0
            && let Some(ref budget) = self.arena.budget
        {
            budget.release_raw(evicted_bytes as u64);
        }
    }
}
