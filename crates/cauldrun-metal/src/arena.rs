//! Grow-only high-water-mark pool ([`SharedMetalArena`]) of `16 KiB`-page-aligned
//! Unified-Memory [`SharedMetalBuffer`] leases.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{
    METAL_PAGE_ALIGN, MetalContext, MetalError, SharedMetalBuffer, allocation_size,
    metal_disabled_by_env,
};
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};

/// Snapshot of [`SharedMetalArena`] allocation & reuse telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalArenaStats {
    /// Total `MTLBuffer` allocations created over the lifetime of this arena.
    pub total_allocations: usize,
    /// Total leases satisfied by reusing a pooled `16 KiB`-page-aligned buffer (`0` new allocs).
    pub total_reuses: usize,
    /// Number of buffers currently idle in the free-list pool.
    pub pooled_buffers: usize,
    /// High-water total bytes of pooled `MTLResourceStorageModeShared` memory.
    pub high_water_bytes: usize,
}

#[derive(Default)]
struct ArenaPool {
    free: Vec<SharedMetalBuffer>,
    total_allocations: usize,
    total_reuses: usize,
    live_bytes: usize,
    high_water_bytes: usize,
}

/// Thread-safe, grow-only high-water-mark pool of `16 KiB`-page-aligned
/// `MTLResourceStorageModeShared` Unified-Memory buffers (`0` per-solve `MTLBuffer`
/// reallocations and `0` CPU↔GPU memory copies).
pub struct SharedMetalArena {
    ctx: &'static MetalContext,
    pool: Mutex<ArenaPool>,
}

impl SharedMetalArena {
    /// Create a new isolated [`SharedMetalArena`] bound to `ctx`.
    #[inline]
    pub fn new(ctx: &'static MetalContext) -> Self {
        Self {
            ctx,
            pool: Mutex::new(ArenaPool::default()),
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
        if let Ok(mut guard) = self.pool.lock() {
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
                let mut buf = guard.free.swap_remove(idx);
                assert!(min_bytes <= buf.byte_len());
                buf.set_logical_bytes(min_bytes);
                guard.total_reuses += 1;
                return Ok(SharedBufferLease {
                    arena: self,
                    buf: Some(buf),
                });
            }
        }
        let mut buf = self.ctx.alloc_shared_bytes(min_bytes)?;
        assert!(min_bytes <= buf.byte_len());
        buf.set_logical_bytes(min_bytes);
        let cap = buf.byte_len();
        if let Ok(mut guard) = self.pool.lock() {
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

    /// Snapshot current allocation and reuse counts.
    pub fn stats(&self) -> MetalArenaStats {
        let guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        MetalArenaStats {
            total_allocations: guard.total_allocations,
            total_reuses: guard.total_reuses,
            pooled_buffers: guard.free.len(),
            high_water_bytes: guard.high_water_bytes,
        }
    }

    /// Release all currently idle pooled buffers (e.g., on memory pressure).
    pub fn trim_idle(&self) {
        if let Ok(mut guard) = self.pool.lock() {
            let freed: usize = guard.free.iter().map(SharedMetalBuffer::byte_len).sum();
            guard.free.clear();
            guard.live_bytes = guard.live_bytes.saturating_sub(freed);
        }
    }
}

/// RAII lease handle for a [`SharedMetalBuffer`] borrowed from a [`SharedMetalArena`].
/// Automatically returns the buffer to the arena free-list on drop (`0` reallocations).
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
        if let Some(buf) = self.buf.take()
            && let Ok(mut guard) = self.arena.pool.lock()
        {
            guard.free.push(buf);
        }
    }
}
