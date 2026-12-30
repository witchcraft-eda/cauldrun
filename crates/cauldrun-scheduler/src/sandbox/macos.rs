//! macOS Seatbelt (`sandbox-exec -p <SBPL>` and `sandbox_init`) backend with an injection-safe
//! Sandbox Profile Language (SBPL) renderer.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{SandboxError, SandboxProfile, sanitize_shm_name, validate_profile_path};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Escape a validated UTF-8 string for safe embedding inside an SBPL double-quoted string literal.
///
/// Rejects ASCII control characters (`< 0x20` or `0x7f`) so injected newlines, NULs, or raw
/// control sequences can never break out of SBPL expressions.
///
/// # Errors
///
/// Returns [`SandboxError::InvalidProfile`] if `raw` contains forbidden control characters.
pub fn escape_sbpl_string(raw: &str) -> Result<String, SandboxError> {
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(SandboxError::InvalidProfile {
            message: "SBPL string contains forbidden control characters".into(),
        });
    }

    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }

    Ok(out)
}

/// Render an injection-safe macOS Seatbelt `(version 1) (deny default)` SBPL profile from
/// `profile` and an optional target `executable_path`.
///
/// Allows only:
/// - minimal macOS runtime/dyld libraries (`/usr/lib`, `/System/Library`, `/System/Cryptexes`,
///   `/System/Volumes/Preboot/Cryptexes`, `/private/var/db/dyld`, `/Library/Apple`) and
///   `/dev/{null,zero,random,urandom}`,
/// - the target `executable_path` (if provided) for `process-exec`, `file-read*`, and
///   `file-map-executable`,
/// - explicit `allow_read_paths` (read + executable mapping for plugins/libraries),
/// - explicit `allow_write_paths` (read + write),
/// - explicit `allow_shm_names` via `ipc-posix-shm*`,
/// - `network*` **only** when `profile.allow_network == true`.
///
/// `/etc/passwd`, `$HOME`, arbitrary shared-memory segments, and all network sockets remain
/// kernel-denied by `(deny default)`.
///
/// # Errors
///
/// Returns [`SandboxError::InvalidProfile`] if `profile` or `executable_path` fails validation.
pub fn render_sbpl_profile(
    profile: &SandboxProfile,
    executable_path: Option<&Path>,
) -> Result<String, SandboxError> {
    profile.validate()?;

    let mut sbpl = String::with_capacity(2048);
    sbpl.push_str("(version 1)\n");
    sbpl.push_str("(deny default)\n");
    sbpl.push_str("(allow process-info* (target self))\n");
    sbpl.push_str("(allow signal (target self))\n");
    sbpl.push_str("(allow sysctl-read)\n");

    let mut metadata_ancestors: BTreeSet<String> = BTreeSet::new();
    for base in [
        "/usr",
        "/System",
        "/System/Volumes",
        "/System/Volumes/Preboot",
        "/Library",
        "/private",
        "/private/var",
        "/private/var/db",
        "/dev",
    ] {
        metadata_ancestors.insert(base.to_owned());
    }

    let mut exec_literals: BTreeSet<String> = BTreeSet::new();
    if let Some(exe) = executable_path {
        let _ = validate_profile_path(exe, "executable_path")?;
        for expanded in expand_path_variants(exe) {
            if let Some(s) = expanded.to_str() {
                exec_literals.insert(s.to_owned());
                collect_ancestors(&expanded, &mut metadata_ancestors);
            }
        }
    }

    let mut read_literals: BTreeSet<String> = BTreeSet::new();
    let mut read_subpaths: BTreeSet<String> = BTreeSet::new();
    for path in &profile.allow_read_paths {
        let is_existing_file = path.is_file();
        for expanded in expand_path_variants(path) {
            if let Some(s) = expanded.to_str() {
                if is_existing_file {
                    read_literals.insert(s.to_owned());
                } else {
                    read_subpaths.insert(s.to_owned());
                }
                collect_ancestors(&expanded, &mut metadata_ancestors);
            }
        }
    }

    let mut write_literals: BTreeSet<String> = BTreeSet::new();
    let mut write_subpaths: BTreeSet<String> = BTreeSet::new();
    for path in &profile.allow_write_paths {
        let is_existing_file = path.is_file();
        for expanded in expand_path_variants(path) {
            if let Some(s) = expanded.to_str() {
                if is_existing_file {
                    write_literals.insert(s.to_owned());
                } else {
                    write_subpaths.insert(s.to_owned());
                }
                collect_ancestors(&expanded, &mut metadata_ancestors);
            }
        }
    }

    if !exec_literals.is_empty() {
        sbpl.push_str("(allow process-exec\n");
        for exe in &exec_literals {
            let escaped = escape_sbpl_string(exe)?;
            let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
        }
        sbpl.push_str(")\n");
    }

    sbpl.push_str("(allow file-map-executable\n");
    for sys in [
        "/usr/lib",
        "/System/Library",
        "/System/Cryptexes",
        "/System/Volumes/Preboot/Cryptexes",
        "/Library/Apple",
    ] {
        let _ = writeln!(sbpl, "  (subpath \"{sys}\")");
    }
    for exe in &exec_literals {
        let escaped = escape_sbpl_string(exe)?;
        let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
    }
    for p in &read_literals {
        let escaped = escape_sbpl_string(p)?;
        let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
    }
    for p in &read_subpaths {
        let escaped = escape_sbpl_string(p)?;
        let _ = writeln!(sbpl, "  (subpath \"{escaped}\")");
    }
    sbpl.push_str(")\n");

    sbpl.push_str("(allow file-read*\n");
    for lit in ["/", "/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"] {
        let _ = writeln!(sbpl, "  (literal \"{lit}\")");
    }
    for sys in [
        "/usr/lib",
        "/System/Library",
        "/System/Cryptexes",
        "/System/Volumes/Preboot/Cryptexes",
        "/private/var/db/dyld",
        "/Library/Apple",
    ] {
        let _ = writeln!(sbpl, "  (subpath \"{sys}\")");
    }
    for exe in &exec_literals {
        let escaped = escape_sbpl_string(exe)?;
        let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
    }
    for p in &read_literals {
        let escaped = escape_sbpl_string(p)?;
        let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
    }
    for p in &read_subpaths {
        let escaped = escape_sbpl_string(p)?;
        let _ = writeln!(sbpl, "  (subpath \"{escaped}\")");
    }
    for p in &write_literals {
        let escaped = escape_sbpl_string(p)?;
        let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
    }
    for p in &write_subpaths {
        let escaped = escape_sbpl_string(p)?;
        let _ = writeln!(sbpl, "  (subpath \"{escaped}\")");
    }
    sbpl.push_str(")\n");

    if !metadata_ancestors.is_empty() {
        sbpl.push_str("(allow file-read-metadata\n");
        for dir in &metadata_ancestors {
            let escaped = escape_sbpl_string(dir)?;
            let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
        }
        sbpl.push_str(")\n");
    }

    sbpl.push_str("(allow file-write-data (literal \"/dev/null\"))\n");

    if !write_literals.is_empty() || !write_subpaths.is_empty() {
        sbpl.push_str("(allow file-write*\n");
        for p in &write_literals {
            let escaped = escape_sbpl_string(p)?;
            let _ = writeln!(sbpl, "  (literal \"{escaped}\")");
        }
        for p in &write_subpaths {
            let escaped = escape_sbpl_string(p)?;
            let _ = writeln!(sbpl, "  (subpath \"{escaped}\")");
        }
        sbpl.push_str(")\n");
    }

    if !profile.allow_shm_names.is_empty() {
        let mut clean_names: BTreeSet<String> = BTreeSet::new();
        for name in &profile.allow_shm_names {
            clean_names.insert(sanitize_shm_name(name)?);
        }

        sbpl.push_str("(allow ipc-posix-shm*\n");
        for clean in &clean_names {
            let escaped = escape_sbpl_string(clean)?;
            let _ = writeln!(sbpl, "  (ipc-posix-name \"/{escaped}\")");
            let _ = writeln!(sbpl, "  (ipc-posix-name \"{escaped}\")");
        }
        sbpl.push_str(")\n");
    }

    if profile.allow_network {
        sbpl.push_str("(allow network*)\n");
    } else if profile.allow_unix_ipc && (!write_literals.is_empty() || !write_subpaths.is_empty()) {
        sbpl.push_str("(allow network-outbound\n");
        for p in &write_literals {
            let escaped = escape_sbpl_string(p)?;
            let _ = writeln!(sbpl, "  (local unix-socket (literal \"{escaped}\"))");
        }
        for p in &write_subpaths {
            let escaped = escape_sbpl_string(p)?;
            let _ = writeln!(sbpl, "  (local unix-socket (subpath \"{escaped}\"))");
        }
        sbpl.push_str(")\n");

        sbpl.push_str("(allow network-inbound\n");
        for p in &write_literals {
            let escaped = escape_sbpl_string(p)?;
            let _ = writeln!(sbpl, "  (local unix-socket (literal \"{escaped}\"))");
        }
        for p in &write_subpaths {
            let escaped = escape_sbpl_string(p)?;
            let _ = writeln!(sbpl, "  (local unix-socket (subpath \"{escaped}\"))");
        }
        sbpl.push_str(")\n");
    }

    Ok(sbpl)
}

fn expand_path_variants(path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(2);
    out.push(path.to_path_buf());

    if let Ok(canon) = std::fs::canonicalize(path) {
        if canon != path {
            out.push(canon);
        }
    } else if let Some(parent) = path.parent()
        && let Some(file_name) = path.file_name()
        && let Ok(canon_parent) = std::fs::canonicalize(parent)
    {
        let joined = canon_parent.join(file_name);
        if joined != path {
            out.push(joined);
        }
    }

    out
}

fn collect_ancestors(path: &Path, ancestors: &mut BTreeSet<String>) {
    let mut cursor = path.parent();

    while let Some(parent) = cursor {
        if let Some(s) = parent.to_str()
            && !s.is_empty()
            && s != "/"
        {
            ancestors.insert(s.to_owned());
        }
        cursor = parent.parent();
    }
}

#[cfg(all(target_os = "macos", not(miri)))]
pub(crate) fn spawn_sandboxed(
    cmd: &mut super::SandboxedCommand,
) -> Result<super::SandboxedChild, SandboxError> {
    use super::{PreparedUnixRlimits, SandboxBackend, SandboxedChild, resolve_executable_path};
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";

    if !Path::new(SANDBOX_EXEC_PATH).exists() {
        return Err(SandboxError::Unsupported {
            message: format!("{SANDBOX_EXEC_PATH} is not available on this macOS host"),
        });
    }

    let resolved_exe = resolve_executable_path(&cmd.program, cmd.current_dir.as_deref());
    let sbpl = render_sbpl_profile(&cmd.profile, resolved_exe.as_deref())?;
    let rlimits = PreparedUnixRlimits::from_profile(&cmd.profile);

    let mut command = Command::new(SANDBOX_EXEC_PATH);
    command
        .arg("-p")
        .arg(&sbpl)
        .arg(&cmd.program)
        .args(&cmd.args);
    cmd.apply_common_settings(&mut command);

    if !rlimits.is_empty() {
        // SAFETY: Closure invokes only async-signal-safe `getrlimit`/`setrlimit` on stack structs
        // between `fork` and `execve`.
        unsafe {
            command.pre_exec(move || {
                rlimits
                    .apply_async_signal_safe()
                    .map_err(std::io::Error::from_raw_os_error)
            });
        }
    }

    let child = command.spawn().map_err(|source| SandboxError::Os {
        context: "spawn sandbox-exec",
        source,
    })?;

    Ok(SandboxedChild::new(child, SandboxBackend::MacOsSeatbelt))
}

#[cfg(all(target_os = "macos", not(miri)))]
pub(crate) fn confine_current_process(
    profile: &SandboxProfile,
) -> Result<super::SandboxBackend, SandboxError> {
    use super::{PreparedUnixRlimits, SandboxBackend};
    use std::ffi::{CStr, CString, c_char, c_int};

    unsafe extern "C" {
        fn sandbox_init(profile: *const c_char, flags: u64, errorbuf: *mut *mut c_char) -> c_int;
        fn sandbox_free_error(errorbuf: *mut c_char);
    }

    let current_exe = std::env::current_exe().ok();
    let sbpl = render_sbpl_profile(profile, current_exe.as_deref())?;
    let c_sbpl = CString::new(sbpl).map_err(|_| SandboxError::InvalidProfile {
        message: "rendered SBPL profile contains interior NUL".into(),
    })?;

    let rlimits = PreparedUnixRlimits::from_profile(profile);
    if !rlimits.is_empty() {
        // SAFETY: Applies valid stack-allocated `Rlimit` ceilings to the current process.
        unsafe {
            rlimits
                .apply_async_signal_safe()
                .map_err(|errno| SandboxError::Os {
                    context: "setrlimit",
                    source: std::io::Error::from_raw_os_error(errno),
                })?;
        }
    }

    let mut error_buf: *mut c_char = std::ptr::null_mut();

    // SAFETY: `c_sbpl` is NUL-terminated; `flags = 0` passes a raw SBPL profile string;
    // `error_buf` is freed via `sandbox_free_error` when non-null.
    let rc = unsafe { sandbox_init(c_sbpl.as_ptr(), 0, &mut error_buf) };
    if rc != 0 {
        let detail = if error_buf.is_null() {
            "sandbox_init returned non-zero status".to_owned()
        } else {
            // SAFETY: Non-null `error_buf` was allocated by `sandbox_init` as a C string.
            let msg = unsafe { CStr::from_ptr(error_buf) }
                .to_string_lossy()
                .into_owned();
            // SAFETY: Free `error_buf` allocated by `sandbox_init`.
            unsafe {
                sandbox_free_error(error_buf);
            }
            msg
        };

        return Err(SandboxError::Os {
            context: "sandbox_init",
            source: std::io::Error::other(detail),
        });
    }

    Ok(SandboxBackend::MacOsSeatbelt)
}
