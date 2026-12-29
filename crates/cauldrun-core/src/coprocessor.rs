//! Domain-neutral hardware coprocessor (e.g. Apple `SME2`) governance interfaces and
//! zero-allocation RAII permit leases.
#![forbid(unsafe_code)]

use core::fmt;
use core::marker::PhantomData;
#[cfg(feature = "std")]
use std::cell::Cell;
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

#[cfg(feature = "std")]
std::thread_local! {
    /// Per-thread nesting depth of active [`Sme2StreamingRegion`] guards.
    /// Pure `Copy` type (no `Drop`, zero macOS TLS destructor heap allocation).
    static SME2_STREAMING_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Return `true` when the calling thread is currently inside an active [`Sme2StreamingRegion`].
///
/// Downstream micro-kernels can branch on this `< 1 ns` thread-local check to invoke `_nostart`
/// streaming micro-kernels without paying repeated `smstart`/`smstop` transition overhead on
/// every kernel call inside a fused chain.
#[cfg(feature = "std")]
#[inline]
pub fn is_sme2_streaming_active() -> bool {
    SME2_STREAMING_DEPTH.with(Cell::get) > 0
}

/// Return the current per-thread [`Sme2StreamingRegion`] nesting depth (`0` when inactive).
#[cfg(feature = "std")]
#[inline]
pub fn sme2_streaming_depth() -> u32 {
    SME2_STREAMING_DEPTH.with(Cell::get)
}

/// RAII streaming-mode region guard amortizing hardware `SME2` permit acquisition and
/// `smstart`/`smstop` region boundaries across a fused multi-kernel chain.
///
/// - The outermost entry (`0 -> 1`) holds a [`MatrixUnitLease`], marks
///   [`is_sme2_streaming_active()`] as `true`, and runs an optional `on_enter` boundary hook once.
/// - Nested entries (`depth >= 1`) increment the thread-local nesting counter with **zero**
///   atomic operations and **zero** duplicate boundary transitions (`is_outermost() == false`).
/// - On `Drop`, the outermost guard restores [`is_sme2_streaming_active()`] to `false`, invokes
///   the optional `on_exit` hook once, and releases the underlying [`MatrixUnitLease`] cleanly
///   even across panic unwinds.
///
/// Intentionally `!Send` and `!Sync` because streaming mode and nesting depth are thread-local.
#[cfg(feature = "std")]
pub struct Sme2StreamingRegion<'a> {
    _lease: Option<MatrixUnitLease<'a>>,
    outermost: bool,
    depth: u32,
    on_exit: Option<fn()>,
    _local: PhantomData<*const ()>,
}

#[cfg(feature = "std")]
impl fmt::Debug for Sme2StreamingRegion<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sme2StreamingRegion")
            .field("outermost", &self.outermost)
            .field("depth", &self.depth)
            .field("has_exit_hook", &self.on_exit.is_some())
            .finish()
    }
}

#[cfg(feature = "std")]
impl<'a> Sme2StreamingRegion<'a> {
    /// Enter a streaming region backed by an already-acquired [`MatrixUnitLease`].
    #[inline]
    pub fn from_lease(lease: MatrixUnitLease<'a>) -> Self {
        let prev = SME2_STREAMING_DEPTH.with(Cell::get);
        let depth = prev.saturating_add(1);
        SME2_STREAMING_DEPTH.with(|c| c.set(depth));

        Self {
            _lease: Some(lease),
            outermost: prev == 0,
            depth,
            on_exit: None,
            _local: PhantomData,
        }
    }

    /// Enter a streaming region backed by `lease`, invoking `on_enter` once on the outermost
    /// (`0 -> 1`) transition and `on_exit` once when the outermost guard drops (`1 -> 0`).
    ///
    /// Nested calls inside an already-active region skip both hooks while holding `lease`.
    #[inline]
    pub fn from_lease_with_hooks(
        lease: MatrixUnitLease<'a>,
        on_enter: fn(),
        on_exit: fn(),
    ) -> Self {
        let prev = SME2_STREAMING_DEPTH.with(Cell::get);
        let outermost = prev == 0;

        if outermost {
            on_enter();
        }

        let depth = prev.saturating_add(1);
        SME2_STREAMING_DEPTH.with(|c| c.set(depth));

        Self {
            _lease: Some(lease),
            outermost,
            depth,
            on_exit: outermost.then_some(on_exit),
            _local: PhantomData,
        }
    }

    /// Construct a zero-atomic nested guard when this thread is already inside a streaming region.
    #[inline]
    pub(crate) fn enter_nested() -> Option<Self> {
        let prev = SME2_STREAMING_DEPTH.with(Cell::get);
        if prev == 0 {
            return None;
        }

        let depth = prev.saturating_add(1);
        SME2_STREAMING_DEPTH.with(|c| c.set(depth));

        Some(Self {
            _lease: None,
            outermost: false,
            depth,
            on_exit: None,
            _local: PhantomData,
        })
    }

    /// Return `true` if this guard owns the outermost (`0 -> 1`) streaming-region transition.
    #[inline]
    pub const fn is_outermost(&self) -> bool {
        self.outermost
    }

    /// Nesting depth (`>= 1`) active immediately after this guard was constructed.
    #[inline]
    pub const fn nesting_depth(&self) -> u32 {
        self.depth
    }
}

#[cfg(feature = "std")]
impl Drop for Sme2StreamingRegion<'_> {
    #[inline]
    fn drop(&mut self) {
        SME2_STREAMING_DEPTH.with(|c| c.set(c.get().saturating_sub(1)));

        if self.outermost
            && let Some(exit) = self.on_exit
        {
            exit();
        }
    }
}

/// Enter an [`Sme2StreamingRegion`] using the process-wide default [`MatrixUnitGovernor`]
/// (or an unthrottled lease if no governor has been registered).
///
/// Nested calls on the same thread incur zero atomic operations and zero heap allocations.
#[cfg(feature = "std")]
#[inline]
pub fn enter_streaming_region() -> Sme2StreamingRegion<'static> {
    if let Some(nested) = Sme2StreamingRegion::enter_nested() {
        return nested;
    }

    let lease = match default_matrix_governor() {
        Some(gov) => gov
            .acquire_or_spill(usize::MAX)
            .unwrap_or_else(MatrixUnitLease::unthrottled),
        None => MatrixUnitLease::unthrottled(),
    };

    Sme2StreamingRegion::from_lease(lease)
}

/// Non-blocking attempt to enter an [`Sme2StreamingRegion`] using the process-wide default
/// [`MatrixUnitGovernor`].
///
/// Nested calls on the same thread always succeed immediately with zero atomic operations.
#[cfg(feature = "std")]
#[inline]
pub fn try_enter_streaming_region() -> Option<Sme2StreamingRegion<'static>> {
    if let Some(nested) = Sme2StreamingRegion::enter_nested() {
        return Some(nested);
    }

    let lease = match default_matrix_governor() {
        Some(gov) => gov.try_acquire()?,
        None => MatrixUnitLease::unthrottled(),
    };

    Some(Sme2StreamingRegion::from_lease(lease))
}

/// Enter an [`Sme2StreamingRegion`] with explicit outermost `on_enter` / `on_exit` boundary hooks.
#[cfg(feature = "std")]
#[inline]
pub fn enter_streaming_region_with_hooks(
    on_enter: fn(),
    on_exit: fn(),
) -> Sme2StreamingRegion<'static> {
    if let Some(nested) = Sme2StreamingRegion::enter_nested() {
        return nested;
    }

    let lease = match default_matrix_governor() {
        Some(gov) => gov
            .acquire_or_spill(usize::MAX)
            .unwrap_or_else(MatrixUnitLease::unthrottled),
        None => MatrixUnitLease::unthrottled(),
    };

    Sme2StreamingRegion::from_lease_with_hooks(lease, on_enter, on_exit)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn streaming_region_tracks_nesting_and_runs_hooks_only_at_outer_boundary() {
        static ENTERS: AtomicUsize = AtomicUsize::new(0);
        static EXITS: AtomicUsize = AtomicUsize::new(0);

        fn hook_enter() {
            ENTERS.fetch_add(1, Ordering::Relaxed);
        }

        fn hook_exit() {
            EXITS.fetch_add(1, Ordering::Relaxed);
        }

        assert!(!is_sme2_streaming_active());
        assert_eq!(sme2_streaming_depth(), 0);

        {
            let outer = Sme2StreamingRegion::from_lease_with_hooks(
                MatrixUnitLease::unthrottled(),
                hook_enter,
                hook_exit,
            );
            assert!(outer.is_outermost());
            assert_eq!(outer.nesting_depth(), 1);
            assert!(is_sme2_streaming_active());
            assert_eq!(sme2_streaming_depth(), 1);
            assert_eq!(ENTERS.load(Ordering::Relaxed), 1);
            assert_eq!(EXITS.load(Ordering::Relaxed), 0);

            {
                let inner = enter_streaming_region_with_hooks(hook_enter, hook_exit);
                assert!(!inner.is_outermost());
                assert_eq!(inner.nesting_depth(), 2);
                assert!(is_sme2_streaming_active());
                assert_eq!(sme2_streaming_depth(), 2);
                assert_eq!(ENTERS.load(Ordering::Relaxed), 1);
            }

            assert!(is_sme2_streaming_active());
            assert_eq!(sme2_streaming_depth(), 1);
            assert_eq!(EXITS.load(Ordering::Relaxed), 0);
        }

        assert!(!is_sme2_streaming_active());
        assert_eq!(sme2_streaming_depth(), 0);
        assert_eq!(ENTERS.load(Ordering::Relaxed), 1);
        assert_eq!(EXITS.load(Ordering::Relaxed), 1);
    }
}
