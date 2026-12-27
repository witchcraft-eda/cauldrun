//! 3D HIP grid/block dimensions ([`Dim3`]), `hiprtc` compilation options ([`HipCompileOptions`]),
//! cache telemetry ([`HipCacheStats`]), and compiled kernel handles ([`HipPipeline`]).
#![deny(unsafe_op_in_unsafe_fn)]

/// 3D grid or workgroup (block) dimension matching HIP's `(x, y, z)` launch geometry.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim3 {
    /// Extent along the x axis.
    pub x: u32,
    /// Extent along the y axis.
    pub y: u32,
    /// Extent along the z axis.
    pub z: u32,
}

impl Dim3 {
    /// Construct a 1D dimension `(x, 1, 1)`.
    #[inline]
    pub const fn new_1d(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// Construct a 2D dimension `(x, y, 1)`.
    #[inline]
    pub const fn new_2d(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    /// Construct a 3D dimension `(x, y, z)`.
    #[inline]
    pub const fn new_3d(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Total threads/blocks volume `x * y * z`, returning `None` on overflow.
    #[inline]
    pub const fn checked_volume(self) -> Option<u64> {
        let xy = (self.x as u64).checked_mul(self.y as u64);
        match xy {
            Some(v) => v.checked_mul(self.z as u64),
            None => None,
        }
    }

    /// Compute the 1D grid dimension (`ceil(total_threads / block_x)`) for a given block size.
    #[inline]
    pub const fn grid_1d_for(total_threads: u32, block_x: u32) -> Self {
        let bx = if block_x == 0 { 1 } else { block_x };
        Self::new_1d(total_threads.div_ceil(bx))
    }
}

/// Compiler options for runtime `hiprtc` kernel compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipCompileOptions {
    /// If `false`, passes `-ffp-contract=off` (and disables unsafe math optimizations) so Knuth
    /// `TwoSum` and Dekker `TwoProd` error-free transformations in `DS_FLOAT2_HIP_HEADER` remain
    /// IEEE-754 exact.
    pub fast_math: bool,
    /// Additional compiler flags appended after `--offload-arch=<gfxXXXX>` and optimization flags.
    pub extra_flags: Vec<String>,
}

impl Default for HipCompileOptions {
    #[inline]
    fn default() -> Self {
        Self::fast_math()
    }
}

impl HipCompileOptions {
    /// Default optimized compilation options (`-O3`, FMA contraction allowed).
    #[inline]
    pub fn fast_math() -> Self {
        Self {
            fast_math: true,
            extra_flags: Vec::new(),
        }
    }

    /// Strict IEEE-754 compilation options (`-O3 -ffp-contract=off`, required for `ds_float2`).
    #[inline]
    pub fn strict_ieee() -> Self {
        Self {
            fast_math: false,
            extra_flags: Vec::new(),
        }
    }

    /// Append an extra `hiprtc` compiler flag (e.g., `"-DWARP_SIZE=32"`).
    #[must_use]
    pub fn with_flag(mut self, flag: impl Into<String>) -> Self {
        self.extra_flags.push(flag.into());
        self
    }

    /// Return the default RDNA 4 (`gfx12*`) `hiprtc` wave32 + `VOPD` dual-issue optimization flags.
    ///
    /// Uses `-mno-wavefrontsize64` (Clang/HIPRTC spelling disabling wave64 for RDNA 4 wave32)
    /// together with `-mllvm -amdgpu-enable-vopd=true`.
    #[inline]
    pub const fn rdna4_vopd_flags() -> &'static [&'static str] {
        &["-mno-wavefrontsize64", "-mllvm", "-amdgpu-enable-vopd=true"]
    }

    /// Return `true` if `base_arch` targets an RDNA 4 (`gfx12*`) GPU.
    #[inline]
    pub(crate) fn is_rdna4_arch(base_arch: &str) -> bool {
        base_arch
            .trim()
            .as_bytes()
            .get(..5)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"gfx12"))
    }

    /// Materialize the exact `hiprtc` option list for target architecture `base_arch`,
    /// automatically enabling RDNA 4 wave32 + `VOPD` flags on `gfx12*` when `include_rdna4_opt`
    /// is `true`.
    #[cfg_attr(
        not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
        allow(dead_code)
    )]
    pub(crate) fn to_hiprtc_flags_with_rdna4(
        &self,
        base_arch: &str,
        include_rdna4_opt: bool,
    ) -> Vec<String> {
        let mut flags = Vec::with_capacity(8 + self.extra_flags.len());
        if !base_arch.is_empty() {
            flags.push(format!("--offload-arch={base_arch}"));
        }
        flags.push("-O3".to_string());
        if !self.fast_math {
            flags.push("-ffp-contract=off".to_string());
        }
        if include_rdna4_opt && Self::is_rdna4_arch(base_arch) {
            let has_wave_flag = self
                .extra_flags
                .iter()
                .any(|f| f.contains("wavefrontsize64"));
            let has_vopd_flag = self
                .extra_flags
                .iter()
                .any(|f| f.contains("amdgpu-enable-vopd"));
            if !has_wave_flag {
                flags.push("-mno-wavefrontsize64".to_string());
            }
            if !has_vopd_flag {
                flags.push("-mllvm".to_string());
                flags.push("-amdgpu-enable-vopd=true".to_string());
            }
        }
        flags.extend(self.extra_flags.iter().cloned());
        flags
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdna4_vopd_flags_apply_only_to_gfx12_and_respect_overrides() {
        let opts = HipCompileOptions::strict_ieee();
        let gfx12 = opts.to_hiprtc_flags_with_rdna4("gfx1201", true);
        assert!(gfx12.iter().any(|f| f == "--offload-arch=gfx1201"));
        assert!(gfx12.iter().any(|f| f == "-ffp-contract=off"));
        assert!(gfx12.iter().any(|f| f == "-mno-wavefrontsize64"));
        assert!(
            gfx12
                .windows(2)
                .any(|w| w[0] == "-mllvm" && w[1] == "-amdgpu-enable-vopd=true")
        );

        let gfx12_disabled = opts.to_hiprtc_flags_with_rdna4("gfx1201", false);
        assert!(!gfx12_disabled.iter().any(|f| f == "-mno-wavefrontsize64"));
        assert!(
            !gfx12_disabled
                .iter()
                .any(|f| f == "-amdgpu-enable-vopd=true")
        );

        let cdna = opts.to_hiprtc_flags_with_rdna4("gfx942", true);
        assert!(!cdna.iter().any(|f| f == "-mno-wavefrontsize64"));
        assert!(!cdna.iter().any(|f| f == "-amdgpu-enable-vopd=true"));

        let custom = opts.with_flag("-mwavefrontsize64");
        let gfx12_custom = custom.to_hiprtc_flags_with_rdna4("gfx1201", true);
        assert!(!gfx12_custom.iter().any(|f| f == "-mno-wavefrontsize64"));
        assert!(gfx12_custom.iter().any(|f| f == "-mwavefrontsize64"));
    }
}

/// Snapshot of [`crate::HipContext`] pipeline / HSACO cache statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipCacheStats {
    /// Pipeline lookups satisfied from the in-memory `HashMap`.
    pub memory_hits: usize,
    /// Modules loaded directly from the SHA-256 on-disk `.hsaco` cache (skipped `hiprtc`).
    pub disk_hits: usize,
    /// Fresh runtime `hiprtc` compilations performed in this context.
    pub compilations: usize,
}

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(miri)))]
mod imp {
    use crate::ffi::RawFunction;

    /// Cached compiled HIP compute kernel handle (`hipFunction_t` + owning `hipModule_t`).
    pub struct HipPipeline {
        raw: RawFunction,
        wavefront_size: usize,
        name: String,
    }

    impl HipPipeline {
        pub(crate) fn new(raw: RawFunction, wavefront_size: u32, name: String) -> Self {
            Self {
                raw,
                wavefront_size: wavefront_size.max(32) as usize,
                name,
            }
        }

        #[inline]
        pub(crate) fn raw_function(&self) -> &RawFunction {
            &self.raw
        }

        /// Kernel entry-point symbol name.
        #[inline]
        pub fn name(&self) -> &str {
            &self.name
        }

        /// Maximum total threads in one workgroup / block for this kernel.
        #[inline]
        pub fn max_threads_per_block(&self) -> usize {
            self.raw.max_threads_per_block
        }

        /// Hardware wavefront width (`32` on RDNA, `64` on CDNA).
        #[inline]
        pub fn wavefront_size(&self) -> usize {
            self.wavefront_size
        }

        /// Choose a valid 1D block size (`<= max_threads_per_block`, multiple of `wavefront_size`).
        #[inline]
        pub fn recommended_1d_block_size(&self, total_threads: usize) -> u32 {
            let max_blk = self.raw.max_threads_per_block.clamp(1, 256);
            let wave = self.wavefront_size.max(32);
            let chosen = if total_threads <= wave {
                wave.min(max_blk)
            } else if total_threads <= max_blk {
                (total_threads.div_ceil(wave) * wave).min(max_blk)
            } else {
                max_blk
            };
            chosen.max(1) as u32
        }
    }
}

#[cfg(not(all(any(target_os = "windows", target_os = "linux"), not(miri))))]
mod imp {
    /// Cross-platform fallback stub for [`HipPipeline`] on targets without HIP.
    pub struct HipPipeline;

    impl HipPipeline {
        /// Kernel entry-point symbol name.
        #[inline]
        pub fn name(&self) -> &str {
            ""
        }

        /// Maximum threads per block (`0` on stub targets).
        #[inline]
        pub fn max_threads_per_block(&self) -> usize {
            0
        }

        /// Hardware wavefront width (`0` on stub targets).
        #[inline]
        pub fn wavefront_size(&self) -> usize {
            0
        }

        /// Return `1` on stub targets.
        #[inline]
        pub fn recommended_1d_block_size(&self, _total_threads: usize) -> u32 {
            1
        }
    }
}

pub use imp::HipPipeline;
