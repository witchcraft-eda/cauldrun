//! LRU working-set-budgeted pool ([`SharedMetalArena`]) of `16 KiB`-page-aligned
//! Unified-Memory [`SharedMetalBuffer`] leases.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{
    METAL_PAGE_ALIGN, MetalContext, MetalError, SharedMetalBuffer, allocation_size,
    metal_disabled_by_env,
};
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};

/// Fallback idle-pool cap (`256 MiB`) when a device reports `0` for recommended working set.
const FALLBACK_MAX_POOLED_BYTES: usize = 256 * 1024 * 1024;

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

struct ArenaPool {
    /// Ordered oldest (front) to most-recently-returned (back) for LRU eviction.
    free: VecDeque<SharedMetalBuffer>,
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
            free: VecDeque::new(),
            total_allocations: 0,
            total_reuses: 0,
            pooled_bytes: 0,
            live_bytes: 0,
            high_water_bytes: 0,
            max_pooled_bytes,
            evictions: 0,
        }
    }

    fn evict_to_budget(&mut self) {
        while self.pooled_bytes > self.max_pooled_bytes {
            let Some(evicted) = self.free.pop_front() else {
                self.pooled_bytes = 0;
                break;
            };

            let len = evicted.byte_len();
            self.pooled_bytes = self.pooled_bytes.saturating_sub(len);
            self.live_bytes = self.live_bytes.saturating_sub(len);
            self.evictions = self.evictions.saturating_add(1);
        }
    }
}

/// Thread-safe, LRU-budgeted pool of `16 KiB`-page-aligned `MTLResourceStorageModeShared`
/// Unified-Memory buffers (`0` per-solve `MTLBuffer` reallocations and `0` CPU↔GPU memory copies).
pub struct SharedMetalArena {
    ctx: &'static MetalContext,
    pool: Mutex<ArenaPool>,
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
    /// the least-recently-used idle buffers are evicted automatically. Passing `0` disables idle
    /// pooling so returned buffers are freed immediately.
    #[inline]
    pub fn with_max_pooled_bytes(ctx: &'static MetalContext, max_pooled_bytes: usize) -> Self {
        Self {
            ctx,
            pool: Mutex::new(ArenaPool::new(max_pooled_bytes)),
        }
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

    /// Update the idle-pool byte cap, immediately evicting the oldest idle buffers if needed.
    pub fn set_max_pooled_bytes(&self, max_pooled_bytes: usize) {
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.max_pooled_bytes = max_pooled_bytes;
        guard.evict_to_budget();
    }

    /// Lease a `16 KiB`-page-aligned shared buffer with at least `min_bytes` capacity.
    /// Reuses the smallest available pooled buffer (`<= 4x` size cap) with zero `MTLBuffer`
    /// allocations on steady-state solves.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `min_bytes` overflows page alignment, or
    /// [`MetalError::AllocationFailed`] / [`MetalError::Unavailable`] if buffer allocation fails.
    pub fn lease_bytes(&self, min_bytes: usize) -> Result<SharedBufferLease<'_>, MetalError> {
        let aligned = allocation_size(min_bytes)?;
        let max_acceptable = aligned.saturating_mul(4).max(METAL_PAGE_ALIGN * 4);

        {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut best_idx: Option<usize> = None;
            let mut best_len = usize::MAX;

            for (idx, buf) in guard.free.iter().enumerate() {
                let len = buf.byte_len();
                if len >= aligned && len <= max_acceptable && len < best_len {
                    best_len = len;
                    best_idx = Some(idx);
                }
            }

            if let Some(idx) = best_idx {
                let mut buf = guard.free.remove(idx).expect("validated index");
                let cap = buf.byte_len();
                assert!(min_bytes <= cap);
                buf.set_logical_bytes(min_bytes);
                guard.pooled_bytes = guard.pooled_bytes.saturating_sub(cap);
                guard.total_reuses += 1;

                return Ok(SharedBufferLease {
                    arena: self,
                    buf: Some(buf),
                });
            }
        }

        let mut buf = self.ctx.alloc_shared_bytes(min_bytes)?;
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

    /// Release all currently idle pooled buffers (e.g., on memory pressure).
    pub fn trim_idle(&self) {
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let freed = guard.pooled_bytes;
        guard.free.clear();
        guard.pooled_bytes = 0;
        guard.live_bytes = guard.live_bytes.saturating_sub(freed);
    }
}

/// RAII lease handle for a [`SharedMetalBuffer`] borrowed from a [`SharedMetalArena`].
/// Automatically returns the buffer to the arena free-list on drop (`0` reallocations),
/// evicting oldest idle buffers if the arena working-set cap would be exceeded.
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
        let mut guard = self.arena.pool.lock().unwrap_or_else(|e| e.into_inner());

        if cap > guard.max_pooled_bytes {
            guard.live_bytes = guard.live_bytes.saturating_sub(cap);
            guard.evictions = guard.evictions.saturating_add(1);
            drop(buf);
            return;
        }

        guard.pooled_bytes = guard.pooled_bytes.saturating_add(cap);
        guard.free.push_back(buf);
        guard.evict_to_budget();
    }
}
