//! Lock-free cooperative [`MemoryBudget`] and RAII [`MemoryReservation`] guards for
//! OOM-safe adaptive concurrency throttling (`no_std` compatible).
#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU64, Ordering};

/// Error returned when a [`MemoryBudget`] cannot satisfy a requested byte reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "memory budget exceeded: requested {requested_bytes} bytes, used {used_bytes} / {limit_bytes} bytes"
)]
pub struct MemoryBudgetExceeded {
    /// Bytes requested by the failing reservation.
    pub requested_bytes: u64,
    /// Bytes already reserved in the budget at the time of rejection.
    pub used_bytes: u64,
    /// Configured hard ceiling of the budget in bytes.
    pub limit_bytes: u64,
}

/// Lock-free atomic memory-pressure budget tracking active solver, scratch, and GPU-arena
/// reservations against a configured hard ceiling.
///
/// Parallel sweeps can call [`Self::try_reserve_lanes`] to dynamically throttle concurrency
/// (for example running `4` heavy corners instead of `12` that would OOM-kill the process)
/// or fail cleanly with [`MemoryBudgetExceeded`] before exhausting system RAM.
#[derive(Debug)]
pub struct MemoryBudget {
    used_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    limit_bytes: AtomicU64,
}

impl MemoryBudget {
    /// Create a new [`MemoryBudget`] with a hard ceiling of `limit_bytes`.
    #[inline]
    pub const fn new(limit_bytes: u64) -> Self {
        Self {
            used_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            limit_bytes: AtomicU64::new(limit_bytes),
        }
    }

    /// Currently reserved bytes across all live [`MemoryReservation`] guards.
    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    /// High-water mark of reserved bytes observed over the lifetime of this budget.
    #[inline]
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Acquire)
    }

    /// Configured hard byte ceiling.
    #[inline]
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes.load(Ordering::Acquire)
    }

    /// Remaining reservable bytes (`limit_bytes.saturating_sub(used_bytes)`).
    #[inline]
    pub fn available_bytes(&self) -> u64 {
        self.limit_bytes().saturating_sub(self.used_bytes())
    }

    /// Update the hard byte ceiling dynamically (does not revoke already-live reservations).
    #[inline]
    pub fn set_limit_bytes(&self, limit_bytes: u64) {
        self.limit_bytes.store(limit_bytes, Ordering::Release);
    }

    /// Reset the recorded high-water peak to the current [`Self::used_bytes`].
    #[inline]
    pub fn reset_peak(&self) {
        let used = self.used_bytes.load(Ordering::Acquire);
        self.peak_bytes.store(used, Ordering::Release);
    }

    /// Non-reserving advisory estimate of how many lanes (`0..=requested_lanes`) currently fit
    /// within [`Self::available_bytes`] at `per_lane_bytes` each.
    #[inline]
    pub fn recommended_lanes(&self, requested_lanes: usize, per_lane_bytes: u64) -> usize {
        let req = requested_lanes.max(1);
        if per_lane_bytes == 0 {
            return req;
        }

        let avail = self.available_bytes();
        (avail / per_lane_bytes).min(req as u64) as usize
    }

    /// Atomically reserve `bytes` from this budget, returning an RAII [`MemoryReservation`] guard.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryBudgetExceeded`] if `used_bytes + bytes` would overflow `u64` or exceed
    /// [`Self::limit_bytes`].
    pub fn try_reserve(&self, bytes: u64) -> Result<MemoryReservation<'_>, MemoryBudgetExceeded> {
        if bytes == 0 {
            return Ok(MemoryReservation {
                budget: self,
                bytes: 0,
            });
        }

        let limit = self.limit_bytes.load(Ordering::Acquire);
        let mut cur = self.used_bytes.load(Ordering::Acquire);

        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return Err(MemoryBudgetExceeded {
                    requested_bytes: bytes,
                    used_bytes: cur,
                    limit_bytes: limit,
                });
            };

            if next > limit {
                return Err(MemoryBudgetExceeded {
                    requested_bytes: bytes,
                    used_bytes: cur,
                    limit_bytes: limit,
                });
            }

            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    return Ok(MemoryReservation {
                        budget: self,
                        bytes,
                    });
                }
                Err(observed) => cur = observed,
            }
        }
    }

    /// Atomically reserve the largest feasible lane count in `1..=requested_lanes` where each
    /// lane consumes `per_lane_bytes`.
    ///
    /// Enables parallel corner sweeps to scale concurrency down smoothly under memory pressure
    /// instead of exceeding the hard ceiling.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryBudgetExceeded`] if even `1` lane (`per_lane_bytes`) cannot fit within
    /// the remaining budget.
    pub fn try_reserve_lanes(
        &self,
        requested_lanes: usize,
        per_lane_bytes: u64,
    ) -> Result<(usize, MemoryReservation<'_>), MemoryBudgetExceeded> {
        let req = requested_lanes.max(1);
        if per_lane_bytes == 0 {
            return Ok((
                req,
                MemoryReservation {
                    budget: self,
                    bytes: 0,
                },
            ));
        }

        let limit = self.limit_bytes.load(Ordering::Acquire);
        let mut cur = self.used_bytes.load(Ordering::Acquire);

        loop {
            let avail = limit.saturating_sub(cur);
            let fit = (avail / per_lane_bytes).min(req as u64) as usize;

            if fit == 0 {
                return Err(MemoryBudgetExceeded {
                    requested_bytes: per_lane_bytes,
                    used_bytes: cur,
                    limit_bytes: limit,
                });
            }

            let total_bytes = (fit as u64).saturating_mul(per_lane_bytes);
            let Some(next) = cur.checked_add(total_bytes) else {
                return Err(MemoryBudgetExceeded {
                    requested_bytes: total_bytes,
                    used_bytes: cur,
                    limit_bytes: limit,
                });
            };

            if next > limit {
                cur = self.used_bytes.load(Ordering::Acquire);
                continue;
            }

            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    return Ok((
                        fit,
                        MemoryReservation {
                            budget: self,
                            bytes: total_bytes,
                        },
                    ));
                }
                Err(observed) => cur = observed,
            }
        }
    }
}

/// RAII byte reservation backed by a [`MemoryBudget`].
///
/// Automatically returns its reserved bytes to the parent [`MemoryBudget`] on `Drop`
/// (including across early returns, cancellations, and panic unwinds).
#[derive(Debug)]
pub struct MemoryReservation<'a> {
    budget: &'a MemoryBudget,
    bytes: u64,
}

impl MemoryReservation<'_> {
    /// Bytes currently held by this reservation.
    #[inline]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Shrink this reservation down to `new_bytes` (no-op if `new_bytes >= self.bytes()`),
    /// immediately returning the excess bytes to the parent [`MemoryBudget`].
    #[inline]
    pub fn shrink(&mut self, new_bytes: u64) {
        if new_bytes < self.bytes {
            let delta = self.bytes - new_bytes;
            self.bytes = new_bytes;
            self.budget.used_bytes.fetch_sub(delta, Ordering::AcqRel);
        }
    }

    /// Explicitly release all reserved bytes back to the parent [`MemoryBudget`].
    #[inline]
    pub fn release(self) {
        drop(self);
    }
}

impl Drop for MemoryReservation<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget
                .used_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_budget_reserves_shrinks_throttles_and_conserves_on_drop() {
        let budget = MemoryBudget::new(1024);

        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(budget.available_bytes(), 1024);
        assert_eq!(budget.recommended_lanes(12, 256), 4);

        let mut r1 = budget.try_reserve(300).expect("reserve 300");
        assert_eq!(budget.used_bytes(), 300);
        assert_eq!(budget.peak_bytes(), 300);

        let (lanes, r2) = budget
            .try_reserve_lanes(12, 256)
            .expect("throttle lanes to fit remaining 724 bytes");
        assert_eq!(lanes, 2);
        assert_eq!(r2.bytes(), 512);
        assert_eq!(budget.used_bytes(), 812);
        assert_eq!(budget.peak_bytes(), 812);

        // Even 1 lane of 256 bytes cannot fit in remaining 212 bytes.
        let err = budget
            .try_reserve_lanes(4, 256)
            .expect_err("must reject when 1 lane exceeds remaining budget");
        assert_eq!(err.requested_bytes, 256);
        assert_eq!(err.used_bytes, 812);
        assert_eq!(err.limit_bytes, 1024);

        r1.shrink(100);
        assert_eq!(r1.bytes(), 100);
        assert_eq!(budget.used_bytes(), 612);

        drop(r2);
        assert_eq!(budget.used_bytes(), 100);

        r1.release();
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(budget.peak_bytes(), 812);
    }

    #[test]
    fn memory_budget_rejects_u64_overflow_without_modifying_used_bytes() {
        let budget = MemoryBudget::new(u64::MAX);
        let _hold = budget.try_reserve(128).expect("initial reserve");

        let err = budget
            .try_reserve(u64::MAX)
            .expect_err("u64 overflow must be rejected");
        assert_eq!(err.used_bytes, 128);
        assert_eq!(budget.used_bytes(), 128);
    }
}
