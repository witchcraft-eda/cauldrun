//! Domain-neutral hardware coprocessor (e.g. Apple `SME2`) governance interfaces and
//! zero-allocation RAII permit leases.
#![forbid(unsafe_code)]

use core::fmt;
use core::marker::PhantomData;
#[cfg(feature = "std")]
use std::sync::OnceLock;

/// Domain-neutral hardware-calibrated coprocessor crossover thresholds supplied by a
/// [`crate::ParallelBackend`] or [`MatrixUnitGovernor`].
///
/// Linear-algebra-specific cutoffs (such as supernode amalgamation width or mixed-precision
/// dimensions) intentionally remain in downstream solver crates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoprocessorThresholds {
    /// Maximum worker lanes allowed to parallelize a single intra-operation kernel call.
    pub max_intra_lanes: usize,
    /// Minimum floating-point operations before splitting a single kernel call across lanes.
    pub intra_min_flops: usize,
    /// Maximum operations eligible to spill onto per-core vector SIMD (e.g. NEON / AVX2) when
    /// shared hardware matrix units (e.g. Apple `SME2`) are saturated.
    pub vector_spillover_max_flops: usize,
}

impl CoprocessorThresholds {
    /// Conservative portable defaults used when no host scheduler policy is registered.
    pub const DEFAULT: Self = Self {
        max_intra_lanes: 4,
        intra_min_flops: 262_144,
        vector_spillover_max_flops: 2_097_152,
    };
}

impl Default for CoprocessorThresholds {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Zero-allocation RAII lease representing active ownership of a shared hardware matrix
/// coprocessor permit (such as an Apple `SME2` streaming matrix unit).
///
/// Intentionally `!Send` and `!Sync` because re-entrant permit ownership is tracked per thread.
#[derive(Debug)]
pub struct MatrixUnitLease<'a> {
    governor: Option<&'a dyn MatrixUnitGovernor>,
    reentrant: bool,
    _local: PhantomData<*const ()>,
}

impl<'a> MatrixUnitLease<'a> {
    /// Borrow `governor` until this thread drops the lease and releases the permit.
    #[inline]
    pub fn new(governor: &'a dyn MatrixUnitGovernor, reentrant: bool) -> Self {
        Self {
            governor: Some(governor),
            reentrant,
            _local: PhantomData,
        }
    }

    /// Construct an unthrottled lease used when no governor is bound to the executor.
    #[inline]
    pub const fn unthrottled() -> Self {
        Self {
            governor: None,
            reentrant: false,
            _local: PhantomData,
        }
    }
}

impl Drop for MatrixUnitLease<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(governor) = self.governor {
            governor.release(self.reentrant);
        }
    }
}

/// Object-safe hardware matrix-unit governor interface implemented by host schedulers
/// (such as `cauldrun-scheduler`) so leaf compute kernels can arbitrate shared coprocessors
/// without depending on the scheduler crate.
pub trait MatrixUnitGovernor: Sync + fmt::Debug {
    /// Record one batched coprocessor operation, if statistics are enabled.
    fn record_batch(&self) {}

    /// Return a permit on the thread that acquired it.
    fn release(&self, reentrant: bool);

    /// Calibrated coprocessor crossover thresholds for the host machine.
    fn thresholds(&self) -> CoprocessorThresholds {
        CoprocessorThresholds::DEFAULT
    }

    /// Non-blocking attempt to acquire a matrix-unit permit.
    fn try_acquire(&self) -> Option<MatrixUnitLease<'_>>;

    /// Acquire a matrix-unit permit, or return `None` when the unit is busy and `work_flops`
    /// should spill onto per-core vector SIMD pipelines instead.
    fn acquire_or_spill(&self, work_flops: usize) -> Option<MatrixUnitLease<'_>>;
}

#[cfg(feature = "std")]
static DEFAULT_MATRIX_GOVERNOR: OnceLock<&'static dyn MatrixUnitGovernor> = OnceLock::new();

/// Register a process-wide default [`MatrixUnitGovernor`]. First registration wins.
#[cfg(feature = "std")]
#[inline]
pub fn register_default_matrix_governor(governor: &'static dyn MatrixUnitGovernor) {
    if DEFAULT_MATRIX_GOVERNOR.get().is_none() {
        let _ = DEFAULT_MATRIX_GOVERNOR.set(governor);
    }
}

/// Return the registered process-wide [`MatrixUnitGovernor`], if any.
#[cfg(feature = "std")]
#[inline]
pub fn default_matrix_governor() -> Option<&'static dyn MatrixUnitGovernor> {
    DEFAULT_MATRIX_GOVERNOR.get().copied()
}

/// Optional per-executor kernel dispatch override for reproducibility and benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KernelPreference {
    /// Choose automatically according to workload shape and available permits.
    #[default]
    Auto,
    /// Portable scalar path.
    Scalar,
    /// Per-core vector SIMD path (e.g. NEON / AVX2).
    Vector,
    /// Native shared matrix unit (e.g. Apple `SME2`) when supported.
    MatrixUnit,
}
