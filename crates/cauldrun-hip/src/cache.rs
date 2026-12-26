//! Atomic on-disk HSACO code-object cache keyed by [`cauldrun_core::hash::Sha256`].
#![forbid(unsafe_code)]

use cauldrun_core::hash::{Sha256, encode_hex as hex_digest};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg_attr(
    not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
    allow(dead_code)
)]
const CACHE_FORMAT_VERSION: &str = "cauldrun-hip-hsaco-v1";

#[cfg_attr(
    not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
    allow(dead_code)
)]
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compute a stable SHA-256 cache key over architecture, `hiprtc` version, options, and HIP source.
#[cfg_attr(
    not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
    allow(dead_code)
)]
pub(crate) fn hsaco_cache_key(
    arch: &str,
    hiprtc_version: (i32, i32),
    options: &[String],
    source: &str,
) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_FORMAT_VERSION.as_bytes());
    h.update(&[0]);
    h.update(arch.as_bytes());
    h.update(&[0]);
    h.update(&hiprtc_version.0.to_le_bytes());
    h.update(&hiprtc_version.1.to_le_bytes());
    for opt in options {
        h.update(opt.as_bytes());
        h.update(&[0]);
    }
    h.update(&[0xff]);
    h.update(source.as_bytes());
    hex_digest(&h.finalize())
}

/// Resolve the on-disk HSACO cache directory (`CAULDRUN_HIP_CACHE_DIR` or platform temp cache).
#[cfg_attr(
    not(all(any(target_os = "windows", target_os = "linux"), not(miri))),
    allow(dead_code)
)]
pub(crate) fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("CAULDRUN_HIP_CACHE_DIR") {
        let trimmed = explicit.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    Some(std::env::temp_dir().join("cauldrun-hip-hsaco-cache"))
}

/// Attempt to load a cached `.hsaco` code object from disk.
#[cfg_attr(
    not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
    allow(dead_code)
)]
pub(crate) fn read_cached_hsaco(cache_dir: &Path, key: &str) -> Option<Vec<u8>> {
    let path = cache_dir.join(format!("{key}.hsaco"));
    let bytes = fs::read(path).ok()?;
    // Valid ELF HSACO binaries always start with 0x7f 'E' 'L' 'F'.
    if bytes.len() >= 64 && &bytes[..4] == b"\x7fELF" {
        Some(bytes)
    } else {
        None
    }
}

/// Atomically persist a compiled `.hsaco` binary to disk (best-effort; never fails compilation).
#[cfg_attr(
    not(any(all(any(target_os = "windows", target_os = "linux"), not(miri)), test)),
    allow(dead_code)
)]
pub(crate) fn write_cached_hsaco(cache_dir: &Path, key: &str, hsaco: &[u8]) {
    if hsaco.len() < 64 || &hsaco[..4] != b"\x7fELF" {
        return;
    }
    if fs::create_dir_all(cache_dir).is_err() {
        return;
    }
    let final_path = cache_dir.join(format!("{key}.hsaco"));
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = cache_dir.join(format!(".{key}.{}.{seq}.tmp", std::process::id()));
    let Ok(mut file) = fs::File::create(&tmp_path) else {
        return;
    };
    if file.write_all(hsaco).is_err() || file.flush().is_err() {
        let _ = fs::remove_file(&tmp_path);
        return;
    }
    drop(file);
    if fs::rename(&tmp_path, &final_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_test_vectors() {
        let empty = Sha256::new().finalize();
        assert_eq!(
            hex_digest(&empty),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex_digest(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h2 = Sha256::new();
        h2.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex_digest(&h2.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hsaco_cache_roundtrip_and_key_sensitivity() {
        let k1 = hsaco_cache_key("gfx1201", (7, 2), &["-O3".into()], "kernel a");
        let k2 = hsaco_cache_key(
            "gfx1201",
            (7, 2),
            &["-O3".into(), "-ffp-contract=off".into()],
            "kernel a",
        );
        let k3 = hsaco_cache_key("gfx942", (7, 2), &["-O3".into()], "kernel a");
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);

        let dir =
            std::env::temp_dir().join(format!("cauldrun_hip_cache_unit_{}", std::process::id()));
        let mut fake_elf = vec![0u8; 128];
        fake_elf[..4].copy_from_slice(b"\x7fELF");
        fake_elf[4..8].copy_from_slice(&[2, 1, 1, 0]);
        write_cached_hsaco(&dir, &k1, &fake_elf);
        let got = read_cached_hsaco(&dir, &k1).expect("cached hsaco");
        assert_eq!(got, fake_elf);
        let _ = fs::remove_dir_all(&dir);
    }
}
