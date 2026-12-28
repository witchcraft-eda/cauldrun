//! Cross-process monotonic clock and lock-free `4 KB` shared-memory workstation arbiter ([`ShmArbiter`]).
#![deny(unsafe_op_in_unsafe_fn)]

use super::ShmRegion;
use cauldrun_core::shm::{SHM_ARBITER_PAGE_BYTES, ShmArbiterPage, ShmArbiterSnapshot, ShmError};
use std::sync::OnceLock;
use std::time::Duration;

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
