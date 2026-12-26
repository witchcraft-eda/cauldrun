//! AMD HIP GPU device metadata, architecture classification (`RDNA` vs `CDNA`),
//! and native `FP64` vs double-single (`ds_float2`) precision heuristics.
#![forbid(unsafe_code)]

use std::fmt;

/// Broad AMD GPU architecture family parsed from `hipDeviceProp_t::gcnArchName`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HipArchFamily {
    /// Datacenter / compute-oriented CDNA (`gfx906`, `gfx908`, `gfx90a`, `gfx94x`, `gfx95x`)
    /// with full- or half-rate native IEEE-754 `FP64`.
    Cdna,
    /// Consumer / workstation RDNA (`gfx10xx`, `gfx11xx`, `gfx12xx`) with wave32 execution
    /// and throttled native `FP64` (~1/16 to 1/64 of `FP32`).
    Rdna,
    /// Other or unrecognized AMD/HIP architecture.
    Other,
}

/// Recommended high-precision execution strategy for a HIP device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HipFp64Preference {
    /// Use native hardware IEEE-754 `double` (`FP64`) kernels (CDNA GPUs).
    NativeFp64,
    /// Use ~48-bit double-single (`float2`) GPU kernels paired with host `FP64` polish (RDNA GPUs).
    DoubleSingle,
}

/// Queried properties and compute heuristics for one AMD HIP device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipDeviceInfo {
    /// Zero-based HIP device ordinal (`0..device_count`).
    pub device_id: i32,
    /// Human-readable device name (`hipDeviceProp_t::name`).
    pub name: String,
    /// Raw GCN / RDNA target string (`hipDeviceProp_t::gcnArchName`, e.g. `"gfx1201"` or `"gfx942:sramecc+:xnack-"`).
    pub gcn_arch_name: String,
    /// Compute capability major version (`hipDeviceProp_t::major`).
    pub major: i32,
    /// Compute capability minor version (`hipDeviceProp_t::minor`).
    pub minor: i32,
    /// Hardware wavefront / warp width (`32` on RDNA, `64` on CDNA).
    pub wavefront_size: u32,
    /// Number of multiprocessors (WGPs on RDNA, CUs on CDNA).
    pub multi_processor_count: u32,
    /// Local Data Share (LDS / shared memory) per block in bytes.
    pub shared_mem_per_block: usize,
    /// Maximum LDS per multiprocessor in bytes.
    pub shared_mem_per_multiprocessor: usize,
    /// Maximum total threads in a single workgroup / block.
    pub max_threads_per_block: u32,
    /// Maximum threads per block dimension `(x, y, z)`.
    pub max_threads_dim: [u32; 3],
    /// Maximum grid dimensions `(x, y, z)`.
    pub max_grid_size: [u32; 3],
    /// Total device global memory (VRAM) in bytes.
    pub total_global_mem: u64,
    /// Device L2 cache size in bytes (`0` if unreported).
    pub l2_cache_size: usize,
    /// Peak shader clock rate in kHz.
    pub clock_rate_khz: u32,
    /// Peak memory clock rate in kHz.
    pub memory_clock_rate_khz: u32,
    /// Global memory bus width in bits.
    pub memory_bus_width_bits: u32,
    /// Whether this device is an integrated APU (`true`) or discrete GPU (`false`).
    pub integrated: bool,
    /// Whether the PCIe BAR exposes all device VRAM to the host (`isLargeBar`).
    pub large_bar: bool,
    /// Whether the device supports mapping pinned host memory.
    pub can_map_host_memory: bool,
    /// Number of asynchronous copy engines (`asyncEngineCount`).
    pub async_engine_count: u32,
}

impl HipDeviceInfo {
    /// Return the base `gfxXXXX` architecture name without target feature suffixes
    /// (for example `"gfx942:sramecc+:xnack-"` -> `"gfx942"`).
    #[inline]
    pub fn base_arch(&self) -> &str {
        self.gcn_arch_name
            .split(':')
            .next()
            .unwrap_or(&self.gcn_arch_name)
            .trim()
    }

    /// Classify the GPU architecture family (`Cdna`, `Rdna`, or `Other`).
    pub fn arch_family(&self) -> HipArchFamily {
        let arch = self.base_arch().to_ascii_lowercase();
        if arch.starts_with("gfx10") || arch.starts_with("gfx11") || arch.starts_with("gfx12") {
            return HipArchFamily::Rdna;
        }
        if arch.starts_with("gfx9") {
            // Exclude integrated Vega APUs (gfx902/gfx909/gfx90c) whose FP64 is throttled.
            if self.integrated || matches!(arch.as_str(), "gfx902" | "gfx909" | "gfx90c") {
                return HipArchFamily::Other;
            }
            if matches!(
                arch.as_str(),
                "gfx906" | "gfx908" | "gfx90a" | "gfx940" | "gfx941" | "gfx942" | "gfx950"
            ) || !self.integrated
            {
                return HipArchFamily::Cdna;
            }
        }
        match self.major {
            10..=12 => HipArchFamily::Rdna,
            9 if !self.integrated => HipArchFamily::Cdna,
            _ => HipArchFamily::Other,
        }
    }

    /// Return `true` if this device is a compute/datacenter CDNA GPU (`gfx906`/`gfx908`/`gfx90a`/`gfx94x`/`gfx95x`).
    #[inline]
    pub fn is_cdna(&self) -> bool {
        self.arch_family() == HipArchFamily::Cdna
    }

    /// Return `true` if this device belongs to the RDNA family (`gfx10`/`gfx11`/`gfx12`).
    #[inline]
    pub fn is_rdna(&self) -> bool {
        self.arch_family() == HipArchFamily::Rdna
    }

    /// Return `true` if this device is RDNA 4 (`gfx12xx`, e.g. Radeon RX 9070 XT `gfx1201`).
    #[inline]
    pub fn is_rdna4(&self) -> bool {
        let arch = self.base_arch().to_ascii_lowercase();
        arch.starts_with("gfx12") || self.major == 12
    }

    /// Return `true` if the architecture provides wave32 WMMA matrix instructions (`FP16`/`BF16`)
    /// (RDNA 3 `gfx11xx` and RDNA 4 `gfx12xx`).
    #[inline]
    pub fn supports_wmma_f16(&self) -> bool {
        let arch = self.base_arch().to_ascii_lowercase();
        arch.starts_with("gfx11") || arch.starts_with("gfx12") || matches!(self.major, 11 | 12)
    }

    /// Estimated hardware `FP64 / FP32` ALU throughput ratio derived from `gcnArchName`.
    ///
    /// - CDNA 2/3/4 (`gfx90a`, `gfx94x`, `gfx95x`): `0.5`–`1.0` (native FP64 preferred)
    /// - CDNA 1 / Vega 20 (`gfx906`, `gfx908`): `0.25`–`0.5` (native FP64 preferred)
    /// - RDNA 2/3/4 (`gfx10xx`, `gfx11xx`, `gfx12xx`): `1/16`–`1/32` (`ds_float2` preferred)
    pub fn estimated_fp64_to_fp32_ratio(&self) -> f32 {
        let arch = self.base_arch().to_ascii_lowercase();
        if arch.starts_with("gfx94") || arch.starts_with("gfx95") || arch == "gfx90a" {
            return 0.5;
        }
        if arch == "gfx908" || arch == "gfx906" {
            return 0.25;
        }
        if arch.starts_with("gfx12") || arch.starts_with("gfx11") {
            return 1.0 / 32.0;
        }
        if arch.starts_with("gfx10") {
            return 1.0 / 16.0;
        }
        if self.is_cdna() { 0.5 } else { 1.0 / 32.0 }
    }

    /// Return `true` when native hardware `FP64` should be preferred over double-single `float2`.
    #[inline]
    pub fn prefers_native_fp64(&self) -> bool {
        self.estimated_fp64_to_fp32_ratio() >= 0.25
    }

    /// Return the recommended high-precision kernel mode for this device.
    #[inline]
    pub fn fp64_preference(&self) -> HipFp64Preference {
        if self.prefers_native_fp64() {
            HipFp64Preference::NativeFp64
        } else {
            HipFp64Preference::DoubleSingle
        }
    }

    /// Compute a ranking score used to pick the default compute GPU when multiple HIP devices
    /// are present (strictly prefers discrete GPUs over integrated APUs, then compute capacity).
    #[cfg_attr(
        not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
        allow(dead_code)
    )]
    pub(crate) fn selection_score(&self) -> (u8, u8, u64, u64) {
        let discrete = u8::from(!self.integrated);
        let family_rank = match self.arch_family() {
            HipArchFamily::Cdna => 3,
            HipArchFamily::Rdna => 2,
            HipArchFamily::Other => 1,
        };
        let compute = u64::from(self.multi_processor_count.max(1))
            .saturating_mul(u64::from(self.clock_rate_khz.max(1)));
        (discrete, family_rank, compute, self.total_global_mem)
    }

    /// Concise single-line human summary for diagnostics and benchmark reports.
    pub fn summary_line(&self) -> String {
        let vram_gib = self.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0);
        let lds_kib = self.shared_mem_per_block / 1024;
        format!(
            "HIP[{}] {} ({}, {:?}, wave{}, {} MP, {} KiB LDS, {:.2} GiB VRAM, fp64={:?})",
            self.device_id,
            self.name,
            self.base_arch(),
            self.arch_family(),
            self.wavefront_size,
            self.multi_processor_count,
            lds_kib,
            vram_gib,
            self.fp64_preference(),
        )
    }
}

impl fmt::Display for HipDeviceInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary_line())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_device(
        name: &str,
        arch: &str,
        major: i32,
        integrated: bool,
        mps: u32,
    ) -> HipDeviceInfo {
        HipDeviceInfo {
            device_id: 0,
            name: name.into(),
            gcn_arch_name: arch.into(),
            major,
            minor: 0,
            wavefront_size: if major >= 10 { 32 } else { 64 },
            multi_processor_count: mps,
            shared_mem_per_block: 65_536,
            shared_mem_per_multiprocessor: 65_536,
            max_threads_per_block: 1024,
            max_threads_dim: [1024, 1024, 1024],
            max_grid_size: [2_147_483_647, 65_536, 65_536],
            total_global_mem: 16 * 1024 * 1024 * 1024,
            l2_cache_size: 8 * 1024 * 1024,
            clock_rate_khz: 2_400_000,
            memory_clock_rate_khz: 1_259_000,
            memory_bus_width_bits: 256,
            integrated,
            large_bar: !integrated,
            can_map_host_memory: true,
            async_engine_count: 2,
        }
    }

    #[test]
    fn arch_heuristics_distinguish_rdna4_igpu_and_cdna() {
        let rx9070xt = sample_device("AMD Radeon RX 9070 XT", "gfx1201", 12, false, 32);
        let igpu = sample_device("AMD Radeon(TM) Graphics", "gfx1036", 10, true, 1);
        let mi300x = sample_device(
            "AMD Instinct MI300X",
            "gfx942:sramecc+:xnack-",
            9,
            false,
            304,
        );
        let vega_apu = sample_device("AMD Radeon Vega", "gfx90c", 9, true, 8);

        assert!(rx9070xt.is_rdna());
        assert!(rx9070xt.is_rdna4());
        assert!(rx9070xt.supports_wmma_f16());
        assert!(!rx9070xt.prefers_native_fp64());
        assert_eq!(rx9070xt.fp64_preference(), HipFp64Preference::DoubleSingle);

        assert_eq!(mi300x.base_arch(), "gfx942");
        assert!(mi300x.is_cdna());
        assert!(mi300x.prefers_native_fp64());
        assert_eq!(mi300x.fp64_preference(), HipFp64Preference::NativeFp64);

        assert!(!vega_apu.is_cdna());
        assert!(!vega_apu.prefers_native_fp64());

        assert!(rx9070xt.selection_score() > igpu.selection_score());
    }
}
