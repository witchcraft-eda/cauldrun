//! Fast self-calibrating host microbenchmark profile ([`HostProfile`]) with zero-dependency
//! JSON cache persistence (`~/.cache/cauldrun/host_profile.json` by default).
#![forbid(unsafe_code)]

use crate::policy::SchedulerPolicy;
use crate::scheduler::WorkScheduler;
use crate::topology::HardwareTopology;
use cauldrun_core::{LANE_ALIGN, MemBuffer, MemStack, StackReq};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Current on-disk JSON schema version for [`HostProfile`].
pub const HOST_PROFILE_SCHEMA_VERSION: u32 = 1;

static PROFILE_TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Empirically calibrated host performance profile cached per `(cpu_brand, os_arch, total_cpus, gpu_name)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostProfile {
    /// On-disk schema version ([`HOST_PROFILE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Detected CPU brand string (`HardwareTopology::cpu_brand`).
    pub cpu_brand: String,
    /// Target OS and CPU architecture key (e.g. `"macos-aarch64"`).
    pub os_arch: String,
    /// Total logical CPUs reported by the OS.
    pub total_cpus: usize,
    /// Primary compute GPU device name (or `"none"` when GPU probing is disabled/absent).
    pub gpu_name: String,
    /// Calibrated concurrent hardware matrix-unit (`SME2`) limit `K_sme2*`.
    pub measured_k_sme2: usize,
    /// Measured minimal parallel dispatch roundtrip crossover in nanoseconds.
    pub dispatch_crossover_ns: u64,
    /// Measured `MemStack` lane-fission barrier latency in nanoseconds.
    pub fission_barrier_ns: u64,
    /// Measured L1-resident pointer-stride loop latency per 256 accesses in nanoseconds.
    pub l1_stride_ns: u64,
    /// Measured L2/SLC-resident pointer-stride loop latency per 256 accesses in nanoseconds.
    pub l2_stride_ns: u64,
    /// Measured empty GPU command-buffer launch floor in microseconds (`0` when unavailable).
    pub gpu_launch_floor_us: u64,
}

impl HostProfile {
    /// Host OS/architecture fingerprint tag (`"<os>-<arch>"`).
    pub fn current_os_arch() -> String {
        format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
    }

    /// Return `true` if this cached profile matches the supplied host hardware fingerprint.
    pub fn matches_fingerprint(
        &self,
        cpu_brand: &str,
        os_arch: &str,
        total_cpus: usize,
        gpu_name: &str,
    ) -> bool {
        self.schema_version == HOST_PROFILE_SCHEMA_VERSION
            && self.cpu_brand == cpu_brand
            && self.os_arch == os_arch
            && self.total_cpus == total_cpus
            && self.gpu_name == gpu_name
    }

    /// Serialize this profile as human-readable JSON (zero external serializer dependencies).
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"schema_version\": {},\n",
                "  \"cpu_brand\": \"{}\",\n",
                "  \"os_arch\": \"{}\",\n",
                "  \"total_cpus\": {},\n",
                "  \"gpu_name\": \"{}\",\n",
                "  \"measured_k_sme2\": {},\n",
                "  \"dispatch_crossover_ns\": {},\n",
                "  \"fission_barrier_ns\": {},\n",
                "  \"l1_stride_ns\": {},\n",
                "  \"l2_stride_ns\": {},\n",
                "  \"gpu_launch_floor_us\": {}\n",
                "}}\n"
            ),
            self.schema_version,
            escape_json(&self.cpu_brand),
            escape_json(&self.os_arch),
            self.total_cpus,
            escape_json(&self.gpu_name),
            self.measured_k_sme2,
            self.dispatch_crossover_ns,
            self.fission_barrier_ns,
            self.l1_stride_ns,
            self.l2_stride_ns,
            self.gpu_launch_floor_us,
        )
    }

    /// Parse a [`HostProfile`] from JSON previously produced by [`Self::to_json`].
    pub fn from_json(input: &str) -> Option<Self> {
        let mut schema_version = None;
        let mut cpu_brand = None;
        let mut os_arch = None;
        let mut total_cpus = None;
        let mut gpu_name = None;
        let mut measured_k_sme2 = None;
        let mut dispatch_crossover_ns = None;
        let mut fission_barrier_ns = None;
        let mut l1_stride_ns = None;
        let mut l2_stride_ns = None;
        let mut gpu_launch_floor_us = None;

        for raw_line in input.lines() {
            let line = raw_line.trim().trim_end_matches(',');
            let Some((raw_key, raw_val)) = line.split_once(':') else {
                continue;
            };
            let key = unquote_json(raw_key.trim())?;
            let val = raw_val.trim();

            match key.as_str() {
                "schema_version" => schema_version = val.parse::<u32>().ok(),
                "cpu_brand" => cpu_brand = unquote_json(val),
                "os_arch" => os_arch = unquote_json(val),
                "total_cpus" => total_cpus = val.parse::<usize>().ok(),
                "gpu_name" => gpu_name = unquote_json(val),
                "measured_k_sme2" => measured_k_sme2 = val.parse::<usize>().ok(),
                "dispatch_crossover_ns" => dispatch_crossover_ns = val.parse::<u64>().ok(),
                "fission_barrier_ns" => fission_barrier_ns = val.parse::<u64>().ok(),
                "l1_stride_ns" => l1_stride_ns = val.parse::<u64>().ok(),
                "l2_stride_ns" => l2_stride_ns = val.parse::<u64>().ok(),
                "gpu_launch_floor_us" => gpu_launch_floor_us = val.parse::<u64>().ok(),
                _ => {}
            }
        }

        Some(Self {
            schema_version: schema_version?,
            cpu_brand: cpu_brand?,
            os_arch: os_arch?,
            total_cpus: total_cpus?,
            gpu_name: gpu_name?,
            measured_k_sme2: measured_k_sme2?,
            dispatch_crossover_ns: dispatch_crossover_ns?,
            fission_barrier_ns: fission_barrier_ns?,
            l1_stride_ns: l1_stride_ns?,
            l2_stride_ns: l2_stride_ns?,
            gpu_launch_floor_us: gpu_launch_floor_us?,
        })
    }
}

/// Resolve the default host-profile JSON cache path:
/// 1. `CAULDRUN_PROFILE_CACHE` if set and non-empty
/// 2. `$XDG_CACHE_HOME/cauldrun/host_profile.json`
/// 3. `$HOME/.cache/cauldrun/host_profile.json`
pub fn default_host_profile_cache_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("CAULDRUN_PROFILE_CACHE")
        && !explicit.trim().is_empty()
    {
        return Some(PathBuf::from(explicit));
    }

    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(
            PathBuf::from(xdg)
                .join("cauldrun")
                .join("host_profile.json"),
        );
    }

    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Some(
            PathBuf::from(home)
                .join(".cache")
                .join("cauldrun")
                .join("host_profile.json"),
        );
    }

    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
        && !local_app_data.trim().is_empty()
    {
        return Some(
            PathBuf::from(local_app_data)
                .join("cauldrun")
                .join("host_profile.json"),
        );
    }

    None
}

/// Run the fast host calibration microbenchmarks directly (bypassing any on-disk cache).
pub fn calibrate_host_fresh_with_gpu(gpu_name: &str, gpu_launch_floor_us: u64) -> HostProfile {
    let topo = HardwareTopology::detect();
    let policy = SchedulerPolicy::default_for_host();
    let sched = WorkScheduler::global();

    let fission_barrier_ns = measure_fission_barrier_ns(sched);
    let dispatch_crossover_ns = measure_dispatch_crossover_ns(sched);
    let l1_stride_ns = measure_stride_ns(16 * 1024);
    let l2_stride_ns = measure_stride_ns(4 * 1024 * 1024);

    HostProfile {
        schema_version: HOST_PROFILE_SCHEMA_VERSION,
        cpu_brand: topo.cpu_brand.clone(),
        os_arch: HostProfile::current_os_arch(),
        total_cpus: topo.total_cpus,
        gpu_name: gpu_name.to_owned(),
        measured_k_sme2: policy.max_concurrent_sme2,
        dispatch_crossover_ns,
        fission_barrier_ns,
        l1_stride_ns,
        l2_stride_ns,
        gpu_launch_floor_us,
    }
}

/// Load a cached [`HostProfile`] from `cache_path` when its hardware fingerprint matches
/// `(cpu_brand, os_arch, total_cpus, gpu_name)`, or calibrate fresh and write the cache
/// atomically on miss.
///
/// Returns `(profile, cache_hit)`. On cache hit, neither CPU microbenchmarks nor
/// `measure_gpu_floor` are executed, keeping startup overhead strictly `< 1 ms`.
pub fn calibrate_host_with_cache(
    cache_path: &Path,
    gpu_name: &str,
    measure_gpu_floor: impl FnOnce() -> u64,
) -> (HostProfile, bool) {
    let topo = HardwareTopology::detect();
    let os_arch = HostProfile::current_os_arch();

    if let Ok(raw) = fs::read_to_string(cache_path)
        && let Some(cached) = HostProfile::from_json(&raw)
        && cached.matches_fingerprint(&topo.cpu_brand, &os_arch, topo.total_cpus, gpu_name)
    {
        return (cached, true);
    }

    let gpu_floor = measure_gpu_floor();
    let profile = calibrate_host_fresh_with_gpu(gpu_name, gpu_floor);
    let _ = write_profile_atomic(cache_path, &profile);

    (profile, false)
}

/// Calibrate or load the cached CPU-only [`HostProfile`] from [`default_host_profile_cache_path`].
pub fn calibrate_host_cpu() -> HostProfile {
    if let Some(path) = default_host_profile_cache_path() {
        calibrate_host_with_cache(&path, "none", || 0).0
    } else {
        calibrate_host_fresh_with_gpu("none", 0)
    }
}

fn measure_fission_barrier_ns(sched: &WorkScheduler) -> u64 {
    let exec = sched.fast_executor();
    let per_lane = StackReq::new_aligned::<u64>(32, LANE_ALIGN);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));

    // Warm up once.
    {
        let stack = MemStack::new(&mut buf);
        exec.fission_for_each(exec.lanes(), stack, |lane, _, sub| {
            let (s, _) = sub.make_aligned_uninit::<u64>(16, LANE_ALIGN);
            s[0].write(lane as u64);
            black_box(s.as_ptr());
        });
    }

    let iters = 32u64;
    let t0 = Instant::now();
    for _ in 0..iters {
        let stack = MemStack::new(&mut buf);
        exec.fission_for_each(exec.lanes(), stack, |lane, _, sub| {
            let (s, _) = sub.make_aligned_uninit::<u64>(16, LANE_ALIGN);
            s[0].write(lane as u64);
            black_box(s.as_ptr());
        });
    }

    ((t0.elapsed().as_nanos() / u128::from(iters)).min(u64::MAX as u128) as u64).max(1)
}

fn measure_dispatch_crossover_ns(sched: &WorkScheduler) -> u64 {
    let lanes = sched.fast_lanes().max(1);

    let _ = sched.interactive().for_each_index(lanes * 4, |i, _| {
        black_box(i);
    });

    let iters = 24u64;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = sched.interactive().for_each_index(lanes * 4, |i, _| {
            black_box(i);
        });
    }

    ((t0.elapsed().as_nanos() / u128::from(iters)).min(u64::MAX as u128) as u64).max(1)
}

fn measure_stride_ns(region_bytes: usize) -> u64 {
    let elems = (region_bytes / std::mem::size_of::<usize>()).max(64);
    let stride = (128 / std::mem::size_of::<usize>()).max(1);
    let mut ring = vec![0usize; elems];

    for (i, slot) in ring.iter_mut().enumerate() {
        *slot = (i + stride) % elems;
    }

    let steps = 256usize;
    let mut idx = 0usize;
    let t0 = Instant::now();
    for _ in 0..steps {
        idx = ring[idx];
    }
    black_box(idx);

    (t0.elapsed().as_nanos().min(u64::MAX as u128) as u64).max(1)
}

fn write_profile_atomic(path: &Path, profile: &HostProfile) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let nonce = PROFILE_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = path.with_extension(format!("json.{pid}.{nonce}.tmp"));

    fs::write(&tmp, profile.to_json())?;
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    Ok(())
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

fn unquote_json(s: &str) -> Option<String> {
    let inner = s.strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_profile_json_roundtrips_escaped_strings_and_fingerprint() {
        let profile = HostProfile {
            schema_version: HOST_PROFILE_SCHEMA_VERSION,
            cpu_brand: "Apple M6 \"Pro\" \\ Dev".into(),
            os_arch: "macos-aarch64".into(),
            total_cpus: 12,
            gpu_name: "Apple M6".into(),
            measured_k_sme2: 3,
            dispatch_crossover_ns: 950,
            fission_barrier_ns: 1_410,
            l1_stride_ns: 120,
            l2_stride_ns: 840,
            gpu_launch_floor_us: 17,
        };

        let json = profile.to_json();
        let decoded = HostProfile::from_json(&json).expect("decode HostProfile");
        assert_eq!(decoded, profile);
        assert!(decoded.matches_fingerprint(
            "Apple M6 \"Pro\" \\ Dev",
            "macos-aarch64",
            12,
            "Apple M6"
        ));
        assert!(!decoded.matches_fingerprint(
            "Apple M6 \"Pro\" \\ Dev",
            "macos-aarch64",
            12,
            "RTX"
        ));
    }
}
