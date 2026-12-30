//! OS-enforced process and syscall confinement across macOS (Seatbelt SBPL), Linux
//! (Landlock LSM + `PR_SET_NO_NEW_PRIVS` + seccomp-BPF + `setrlimit`), and Windows
//! (Win32 Job Objects + AppContainer / restricted token helpers).
//!
//! Designed so untrusted or third-party worker processes (such as `.osdi` device models,
//! embedded scripting engines, or cluster worker subprocesses) execute with zero ambient
//! filesystem or network authority while retaining high-bandwidth zero-copy IPC over explicitly
//! allow-listed [`crate::ShmBulkArena`] / [`crate::ShmRing`] shared-memory segments.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod linux;
pub mod macos;
pub mod windows;

use crate::shm::MAX_SHM_NAME_LEN;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, ExitStatus, Output, Stdio};

/// Active OS process-confinement backend selected for the host platform.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SandboxBackend {
    /// macOS Seatbelt profile enforcement (`sandbox-exec -p <SBPL>` / `sandbox_init`).
    MacOsSeatbelt,
    /// Linux Landlock LSM + `PR_SET_NO_NEW_PRIVS` + seccomp-BPF + `setrlimit`.
    LinuxLandlockSeccomp,
    /// Windows Job Object (`CreateJobObjectW` / `SetInformationJobObject`) + AppContainer /
    /// restricted token confinement.
    WindowsJobAppContainer,
    /// Host platform or execution mode (e.g. Miri) does not provide OS syscall confinement.
    Unsupported,
}

impl SandboxBackend {
    /// Stable lowercase identifier for telemetry, logs, and attested claims.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacOsSeatbelt => "macos-seatbelt",
            Self::LinuxLandlockSeccomp => "linux-landlock-seccomp",
            Self::WindowsJobAppContainer => "windows-job-appcontainer",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Return the OS confinement [`SandboxBackend`] compiled for the current host target.
#[inline]
pub const fn current_sandbox_backend() -> SandboxBackend {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        SandboxBackend::MacOsSeatbelt
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        SandboxBackend::LinuxLandlockSeccomp
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        SandboxBackend::WindowsJobAppContainer
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    )))]
    {
        SandboxBackend::Unsupported
    }
}

/// Errors returned while validating, constructing, or enforcing a [`SandboxProfile`].
#[non_exhaustive]
#[derive(Debug)]
pub enum SandboxError {
    /// Profile paths, shared-memory names, or resource limits failed safety validation.
    InvalidProfile {
        /// Human-readable explanation of the invalid field.
        message: String,
    },
    /// Underlying OS syscall, FFI call, or child process spawn failed.
    Os {
        /// Short operation label describing which OS step failed.
        context: &'static str,
        /// Underlying OS I/O error.
        source: std::io::Error,
    },
    /// Required OS confinement mechanism (e.g. Linux Landlock kernel support) is unavailable.
    Unsupported {
        /// Diagnostic explaining why confinement is unavailable on this host.
        message: String,
    },
}

impl SandboxError {
    /// Return `true` if this error indicates the host lacks a required OS confinement backend.
    #[inline]
    pub const fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported { .. })
    }
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProfile { message } => write!(f, "invalid sandbox profile: {message}"),
            Self::Os { context, source } => write!(f, "sandbox OS error ({context}): {source}"),
            Self::Unsupported { message } => write!(f, "sandbox unsupported: {message}"),
        }
    }
}

impl std::error::Error for SandboxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Os { source, .. } => Some(source),
            Self::InvalidProfile { .. } | Self::Unsupported { .. } => None,
        }
    }
}

/// Declarative least-privilege OS confinement policy applied to a child or current process.
///
/// Defaults to deny-all filesystem (outside minimal OS runtime libraries), deny-all network
/// (`allow_network = false`), and deny-all shared memory unless explicitly allow-listed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SandboxProfile {
    /// Files or directory subtrees explicitly permitted for read-only access.
    pub allow_read_paths: Vec<PathBuf>,
    /// Files or directory subtrees explicitly permitted for read+write access.
    pub allow_write_paths: Vec<PathBuf>,
    /// Explicit shared-memory segment names permitted for zero-copy IPC (`[A-Za-z0-9._-]`,
    /// `1..=28` bytes, with or without a leading `/`).
    pub allow_shm_names: Vec<String>,
    /// Whether network socket creation and traffic are permitted (`false` by default).
    pub allow_network: bool,
    /// Whether local Unix-domain IPC (`AF_UNIX` sockets inside `allow_write_paths` on macOS,
    /// `sendmsg`/`recvmsg` for pre-connected `SCM_RIGHTS` socketpairs on Linux) is permitted
    /// while TCP/UDP networking remains denied (`false` by default).
    pub allow_unix_ipc: bool,
    /// Optional memory ceiling in bytes (`RLIMIT_AS` on Unix; Job memory limit on Windows).
    pub max_memory_bytes: Option<u64>,
    /// Optional CPU time ceiling in seconds (`RLIMIT_CPU` on Unix; Job user-time limit on Windows).
    pub max_cpu_seconds: Option<u64>,
    /// Optional concurrent process limit (`RLIMIT_NPROC` on Unix; Job active-process limit on Windows).
    pub max_processes: Option<u32>,
}

impl SandboxProfile {
    /// Construct a strict deny-by-default [`SandboxProfile`] (`allow_network = false`, zero
    /// explicit paths, zero SHM segments, no resource overrides).
    #[inline]
    pub fn strict() -> Self {
        Self::default()
    }

    /// Permit read-only access to `path` (file or directory subtree).
    #[must_use]
    pub fn with_read_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.allow_read_paths.push(path.into());
        self
    }

    /// Permit read+write access to `path` (file or directory subtree).
    #[must_use]
    pub fn with_write_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.allow_write_paths.push(path.into());
        self
    }

    /// Permit zero-copy shared-memory IPC access to segment `name`.
    #[must_use]
    pub fn with_shm_name(mut self, name: impl Into<String>) -> Self {
        self.allow_shm_names.push(name.into());
        self
    }

    /// Enable or disable network socket access (`false` by default).
    #[must_use]
    pub const fn with_network(mut self, allow_network: bool) -> Self {
        self.allow_network = allow_network;
        self
    }

    /// Enable or disable local Unix-domain IPC (`AF_UNIX` / `SCM_RIGHTS`) while keeping
    /// TCP/UDP networking denied (`false` by default).
    #[must_use]
    pub const fn with_unix_ipc(mut self, allow_unix_ipc: bool) -> Self {
        self.allow_unix_ipc = allow_unix_ipc;
        self
    }

    /// Configure an OS-enforced memory ceiling in bytes.
    #[must_use]
    pub const fn with_max_memory_bytes(mut self, max_memory_bytes: u64) -> Self {
        self.max_memory_bytes = Some(max_memory_bytes);
        self
    }

    /// Configure an OS-enforced CPU time limit in seconds.
    #[must_use]
    pub const fn with_max_cpu_seconds(mut self, max_cpu_seconds: u64) -> Self {
        self.max_cpu_seconds = Some(max_cpu_seconds);
        self
    }

    /// Configure an OS-enforced concurrent process limit.
    #[must_use]
    pub const fn with_max_processes(mut self, max_processes: u32) -> Self {
        self.max_processes = Some(max_processes);
        self
    }

    /// Validate all paths, shared-memory identifiers, and resource limits before confinement.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidProfile`] if any path is empty or contains NUL/control
    /// characters, if any shared-memory name violates ASCII `[A-Za-z0-9._-]` (`1..=28` bytes),
    /// or if a configured resource limit is zero.
    pub fn validate(&self) -> Result<(), SandboxError> {
        for path in &self.allow_read_paths {
            validate_profile_path(path, "allow_read_paths")?;
        }

        for path in &self.allow_write_paths {
            validate_profile_path(path, "allow_write_paths")?;
        }

        for name in &self.allow_shm_names {
            let _ = sanitize_shm_name(name)?;
        }

        if self.max_memory_bytes == Some(0) {
            return Err(SandboxError::InvalidProfile {
                message: "max_memory_bytes must be > 0 when set".into(),
            });
        }

        if self.max_cpu_seconds == Some(0) {
            return Err(SandboxError::InvalidProfile {
                message: "max_cpu_seconds must be > 0 when set".into(),
            });
        }

        if self.max_processes == Some(0) {
            return Err(SandboxError::InvalidProfile {
                message: "max_processes must be > 0 when set".into(),
            });
        }

        Ok(())
    }
}

/// Validate and normalize a shared-memory segment identifier (stripping any single leading `/`).
///
/// # Errors
///
/// Returns [`SandboxError::InvalidProfile`] if `name` is empty, exceeds [`MAX_SHM_NAME_LEN`],
/// or contains characters outside `[A-Za-z0-9._-]`.
pub(crate) fn sanitize_shm_name(name: &str) -> Result<String, SandboxError> {
    let trimmed = name.strip_prefix('/').unwrap_or(name);

    if trimmed.is_empty()
        || trimmed.len() > MAX_SHM_NAME_LEN
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(SandboxError::InvalidProfile {
            message: format!(
                "SHM name `{name}` must be 1..={MAX_SHM_NAME_LEN} ASCII [A-Za-z0-9._-] chars"
            ),
        });
    }

    Ok(trimmed.to_owned())
}

pub(crate) fn validate_profile_path<'a>(
    path: &'a Path,
    field: &str,
) -> Result<&'a str, SandboxError> {
    let raw = path.to_str().ok_or_else(|| SandboxError::InvalidProfile {
        message: format!("{field} entry must be valid UTF-8"),
    })?;

    if raw.is_empty() {
        return Err(SandboxError::InvalidProfile {
            message: format!("{field} entry must not be empty"),
        });
    }

    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(SandboxError::InvalidProfile {
            message: format!("{field} entry `{raw}` contains forbidden control characters"),
        });
    }

    Ok(raw)
}

/// Process builder that launches a child command confined under a [`SandboxProfile`].
#[derive(Debug)]
pub struct SandboxedCommand {
    pub(crate) program: OsString,
    pub(crate) args: Vec<OsString>,
    pub(crate) envs: Vec<(OsString, Option<OsString>)>,
    pub(crate) env_clear: bool,
    pub(crate) current_dir: Option<PathBuf>,
    pub(crate) stdin: Option<Stdio>,
    pub(crate) stdout: Option<Stdio>,
    pub(crate) stderr: Option<Stdio>,
    pub(crate) profile: SandboxProfile,
}

impl SandboxedCommand {
    /// Create a new [`SandboxedCommand`] for `program` confined by `profile`.
    pub fn new(program: impl AsRef<OsStr>, profile: SandboxProfile) -> Self {
        Self {
            program: program.as_ref().to_os_string(),
            args: Vec::new(),
            envs: Vec::new(),
            env_clear: false,
            current_dir: None,
            stdin: None,
            stdout: None,
            stderr: None,
            profile,
        }
    }

    /// Append a single argument to pass to the confined child program.
    pub fn arg(&mut self, arg: impl AsRef<OsStr>) -> &mut Self {
        self.args.push(arg.as_ref().to_os_string());
        self
    }

    /// Append multiple arguments to pass to the confined child program.
    pub fn args<I, S>(&mut self, args: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        for arg in args {
            self.args.push(arg.as_ref().to_os_string());
        }
        self
    }

    /// Set or override an environment variable for the confined child process.
    pub fn env(&mut self, key: impl AsRef<OsStr>, val: impl AsRef<OsStr>) -> &mut Self {
        self.envs.push((
            key.as_ref().to_os_string(),
            Some(val.as_ref().to_os_string()),
        ));
        self
    }

    /// Remove an inherited environment variable from the confined child process.
    pub fn env_remove(&mut self, key: impl AsRef<OsStr>) -> &mut Self {
        self.envs.push((key.as_ref().to_os_string(), None));
        self
    }

    /// Clear all inherited environment variables before applying explicit [`Self::env`] entries.
    pub fn env_clear(&mut self) -> &mut Self {
        self.env_clear = true;
        self.envs.clear();
        self
    }

    /// Set the working directory for the confined child process.
    pub fn current_dir(&mut self, dir: impl AsRef<Path>) -> &mut Self {
        self.current_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Configure the child process's standard input handle.
    pub fn stdin(&mut self, cfg: Stdio) -> &mut Self {
        self.stdin = Some(cfg);
        self
    }

    /// Configure the child process's standard output handle.
    pub fn stdout(&mut self, cfg: Stdio) -> &mut Self {
        self.stdout = Some(cfg);
        self
    }

    /// Configure the child process's standard error handle.
    pub fn stderr(&mut self, cfg: Stdio) -> &mut Self {
        self.stderr = Some(cfg);
        self
    }

    /// Borrow the active [`SandboxProfile`].
    #[inline]
    pub fn profile(&self) -> &SandboxProfile {
        &self.profile
    }

    /// Mutably borrow the active [`SandboxProfile`].
    #[inline]
    pub fn profile_mut(&mut self) -> &mut SandboxProfile {
        &mut self.profile
    }

    /// Spawn this command under OS-enforced syscall/process confinement.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidProfile`], [`SandboxError::Unsupported`], or
    /// [`SandboxError::Os`] if validation or OS confinement fails.
    pub fn spawn(&mut self) -> Result<SandboxedChild, SandboxError> {
        spawn_sandboxed(self)
    }

    /// Spawn this command with piped stdout/stderr, wait for completion, and collect [`Output`].
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError`] if confinement, spawning, or waiting fails.
    pub fn output(&mut self) -> Result<Output, SandboxError> {
        if self.stdout.is_none() {
            self.stdout = Some(Stdio::piped());
        }

        if self.stderr.is_none() {
            self.stderr = Some(Stdio::piped());
        }

        let child = self.spawn()?;
        child.wait_with_output().map_err(|source| SandboxError::Os {
            context: "wait_with_output",
            source,
        })
    }

    /// Spawn this command, wait for completion, and return its [`ExitStatus`].
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError`] if confinement, spawning, or waiting fails.
    pub fn status(&mut self) -> Result<ExitStatus, SandboxError> {
        let mut child = self.spawn()?;
        child.wait().map_err(|source| SandboxError::Os {
            context: "wait",
            source,
        })
    }

    #[cfg(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    ))]
    pub(crate) fn apply_common_settings(&mut self, command: &mut std::process::Command) {
        if self.env_clear {
            command.env_clear();
        }

        for (key, value) in &self.envs {
            match value {
                Some(v) => {
                    command.env(key, v);
                }
                None => {
                    command.env_remove(key);
                }
            }
        }

        if let Some(ref dir) = self.current_dir {
            command.current_dir(dir);
        }

        if let Some(stdin) = self.stdin.take() {
            command.stdin(stdin);
        }

        if let Some(stdout) = self.stdout.take() {
            command.stdout(stdout);
        }

        if let Some(stderr) = self.stderr.take() {
            command.stderr(stderr);
        }
    }
}

/// Handle to a running OS-confined child process plus any platform confinement resource handles
/// (such as a Win32 Job Object handle that terminates the process tree on drop).
#[derive(Debug)]
pub struct SandboxedChild {
    child: Child,
    backend: SandboxBackend,
    #[cfg(all(target_os = "windows", not(miri)))]
    _job_guard: Option<windows::JobHandle>,
}

impl SandboxedChild {
    #[cfg(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
    ))]
    pub(crate) fn new(child: Child, backend: SandboxBackend) -> Self {
        Self { child, backend }
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    pub(crate) fn with_windows_job(child: Child, job: windows::JobHandle) -> Self {
        Self {
            child,
            backend: SandboxBackend::WindowsJobAppContainer,
            _job_guard: Some(job),
        }
    }

    /// Return the OS process identifier (PID) of the confined child.
    #[inline]
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Return the [`SandboxBackend`] enforcing confinement on this child.
    #[inline]
    pub const fn backend(&self) -> SandboxBackend {
        self.backend
    }

    /// Borrow the child's piped stdin handle, if configured.
    #[inline]
    pub fn stdin(&mut self) -> Option<&mut ChildStdin> {
        self.child.stdin.as_mut()
    }

    /// Take ownership of the child's piped stdin handle, if configured.
    #[inline]
    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.child.stdin.take()
    }

    /// Take ownership of the child's piped stdout handle, if configured.
    #[inline]
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    /// Take ownership of the child's piped stderr handle, if configured.
    #[inline]
    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    /// Borrow the underlying [`std::process::Child`].
    #[inline]
    pub fn child(&self) -> &Child {
        &self.child
    }

    /// Mutably borrow the underlying [`std::process::Child`].
    #[inline]
    pub fn child_mut(&mut self) -> &mut Child {
        &mut self.child
    }

    /// Wait for the confined child to exit and return its [`ExitStatus`].
    ///
    /// # Errors
    ///
    /// Propagates any [`std::io::Error`] returned by [`Child::wait`].
    pub fn wait(&mut self) -> std::io::Result<ExitStatus> {
        self.child.wait()
    }

    /// Non-blocking poll for child completion.
    ///
    /// # Errors
    ///
    /// Propagates any [`std::io::Error`] returned by [`Child::try_wait`].
    pub fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        self.child.try_wait()
    }

    /// Wait for the confined child to exit while draining its piped stdout and stderr.
    ///
    /// # Errors
    ///
    /// Propagates any [`std::io::Error`] returned by [`Child::wait_with_output`].
    pub fn wait_with_output(self) -> std::io::Result<Output> {
        #[cfg(all(target_os = "windows", not(miri)))]
        let _keep_job_alive = self._job_guard;

        self.child.wait_with_output()
    }

    /// Forcefully terminate the confined child process.
    ///
    /// # Errors
    ///
    /// Propagates any [`std::io::Error`] returned by [`Child::kill`].
    pub fn kill(&mut self) -> std::io::Result<()> {
        self.child.kill()
    }
}

/// Spawn `cmd` under the host platform's OS-enforced process confinement backend.
///
/// # Errors
///
/// Returns [`SandboxError::InvalidProfile`] if `cmd.profile()` fails validation,
/// [`SandboxError::Unsupported`] if the host platform lacks a supported confinement backend,
/// or [`SandboxError::Os`] if spawning or applying kernel confinement fails.
pub fn spawn_sandboxed(cmd: &mut SandboxedCommand) -> Result<SandboxedChild, SandboxError> {
    cmd.profile.validate()?;

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        macos::spawn_sandboxed(cmd)
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        linux::spawn_sandboxed(cmd)
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        windows::spawn_sandboxed(cmd)
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    )))]
    {
        let _ = cmd;
        Err(SandboxError::Unsupported {
            message: format!(
                "no OS process sandbox backend available for `{}`",
                std::env::consts::OS
            ),
        })
    }
}

/// Irreversibly apply `profile` confinement to the **current** process via the host OS kernel.
///
/// - **macOS:** applies `setrlimit` ceilings and installs the rendered Seatbelt SBPL profile via
///   `sandbox_init`.
/// - **Linux:** applies `setrlimit`, `PR_SET_NO_NEW_PRIVS`, Landlock LSM filesystem rules, and
///   a seccomp-BPF network-denial filter (when `!profile.allow_network`).
/// - **Windows:** assigns the current process to a configured Win32 Job Object.
///
/// # Errors
///
/// Returns [`SandboxError::InvalidProfile`], [`SandboxError::Unsupported`], or
/// [`SandboxError::Os`] if confinement fails.
pub fn confine_current_process(profile: &SandboxProfile) -> Result<SandboxBackend, SandboxError> {
    profile.validate()?;

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        macos::confine_current_process(profile)
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        linux::confine_current_process(profile)
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        windows::confine_current_process(profile)
    }

    #[cfg(not(any(
        all(target_os = "macos", not(miri)),
        all(target_os = "linux", not(miri)),
        all(target_os = "windows", not(miri)),
    )))]
    {
        Err(SandboxError::Unsupported {
            message: format!(
                "no OS process sandbox backend available for `{}`",
                std::env::consts::OS
            ),
        })
    }
}

#[cfg(all(unix, not(miri)))]
pub(crate) fn resolve_executable_path(
    program: &OsStr,
    current_dir: Option<&Path>,
) -> Option<PathBuf> {
    let raw = Path::new(program);

    if raw.components().count() > 1 || raw.is_absolute() {
        let candidate = if raw.is_absolute() {
            raw.to_path_buf()
        } else if let Some(dir) = current_dir {
            dir.join(raw)
        } else {
            std::env::current_dir().ok()?.join(raw)
        };

        return Some(candidate);
    }

    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(raw);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), not(miri)))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedUnixRlimits {
    pub(crate) cpu_seconds: Option<u64>,
    pub(crate) max_processes: Option<u64>,
    pub(crate) memory_bytes: Option<u64>,
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), not(miri)))]
impl PreparedUnixRlimits {
    pub(crate) fn from_profile(profile: &SandboxProfile) -> Self {
        Self {
            cpu_seconds: profile.max_cpu_seconds,
            max_processes: profile.max_processes.map(u64::from),
            memory_bytes: profile.max_memory_bytes,
        }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.cpu_seconds.is_none() && self.max_processes.is_none() && self.memory_bytes.is_none()
    }

    /// Async-signal-safe `setrlimit` application suitable for `pre_exec` hooks and in-process
    /// confinement.
    ///
    /// # Safety
    ///
    /// Invokes POSIX `getrlimit`/`setrlimit` directly with valid stack-allocated `Rlimit` structs.
    pub(crate) unsafe fn apply_async_signal_safe(&self) -> Result<(), i32> {
        #[repr(C)]
        struct Rlimit {
            rlim_cur: u64,
            rlim_max: u64,
        }

        #[cfg(target_os = "macos")]
        const RLIMIT_CPU: std::ffi::c_int = 0;
        #[cfg(target_os = "macos")]
        const RLIMIT_AS: std::ffi::c_int = 5;
        #[cfg(target_os = "macos")]
        const RLIMIT_NPROC: std::ffi::c_int = 7;

        #[cfg(target_os = "linux")]
        const RLIMIT_CPU: std::ffi::c_int = 0;
        #[cfg(target_os = "linux")]
        const RLIMIT_NPROC: std::ffi::c_int = 6;
        #[cfg(target_os = "linux")]
        const RLIMIT_AS: std::ffi::c_int = 9;

        unsafe extern "C" {
            fn getrlimit(resource: std::ffi::c_int, rlp: *mut Rlimit) -> std::ffi::c_int;
            fn setrlimit(resource: std::ffi::c_int, rlp: *const Rlimit) -> std::ffi::c_int;
        }

        let apply_one = |resource: std::ffi::c_int, limit: u64| -> Result<(), i32> {
            let mut cur = Rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };

            // SAFETY: `cur` is a valid writable `Rlimit` struct on the stack.
            if unsafe { getrlimit(resource, &mut cur) } != 0 {
                return Err(last_errno_async_signal_safe());
            }

            let clamped = if cur.rlim_max == u64::MAX {
                limit
            } else {
                limit.min(cur.rlim_max)
            };

            let next = Rlimit {
                rlim_cur: clamped,
                rlim_max: clamped,
            };

            // SAFETY: `next` is a valid readable `Rlimit` struct clamped to `<= cur.rlim_max`.
            if unsafe { setrlimit(resource, &next) } != 0 {
                return Err(last_errno_async_signal_safe());
            }

            Ok(())
        };

        if let Some(secs) = self.cpu_seconds {
            apply_one(RLIMIT_CPU, secs)?;
        }

        if let Some(procs) = self.max_processes {
            apply_one(RLIMIT_NPROC, procs)?;
        }

        if let Some(bytes) = self.memory_bytes {
            apply_one(RLIMIT_AS, bytes)?;
        }

        Ok(())
    }
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), not(miri)))]
pub(crate) fn last_errno_async_signal_safe() -> i32 {
    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn __error() -> *mut std::ffi::c_int;
    }

    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn __errno_location() -> *mut std::ffi::c_int;
    }

    #[cfg(target_os = "macos")]
    // SAFETY: `__error()` returns a valid thread-local `errno` pointer on macOS.
    unsafe {
        *__error()
    }

    #[cfg(target_os = "linux")]
    // SAFETY: `__errno_location()` returns a valid thread-local `errno` pointer on Linux.
    unsafe {
        *__errno_location()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_profile_validates_paths_shm_names_and_resource_limits() {
        let valid = SandboxProfile::strict()
            .with_read_path("/tmp/model.osdi")
            .with_write_path("/tmp/scratch")
            .with_shm_name("/cr24_bulk_01")
            .with_max_memory_bytes(512 * 1024 * 1024)
            .with_max_cpu_seconds(30)
            .with_max_processes(8);

        assert!(valid.validate().is_ok());
        assert!(!valid.allow_network);

        let bad_shm = SandboxProfile::strict().with_shm_name("evil\") (allow default) (\"");
        assert!(matches!(
            bad_shm.validate(),
            Err(SandboxError::InvalidProfile { .. })
        ));

        let bad_ctrl = SandboxProfile::strict().with_read_path("/tmp/bad\n(allow default)");
        assert!(matches!(
            bad_ctrl.validate(),
            Err(SandboxError::InvalidProfile { .. })
        ));

        let zero_mem = SandboxProfile::strict().with_max_memory_bytes(0);
        assert!(matches!(
            zero_mem.validate(),
            Err(SandboxError::InvalidProfile { .. })
        ));

        let zero_cpu = SandboxProfile::strict().with_max_cpu_seconds(0);
        assert!(matches!(
            zero_cpu.validate(),
            Err(SandboxError::InvalidProfile { .. })
        ));

        let zero_procs = SandboxProfile::strict().with_max_processes(0);
        assert!(matches!(
            zero_procs.validate(),
            Err(SandboxError::InvalidProfile { .. })
        ));
    }

    #[test]
    fn macos_sbpl_renderer_is_deny_default_and_injection_safe() {
        let profile = SandboxProfile::strict()
            .with_read_path("/tmp/weird\"quote\\slash(paren)")
            .with_write_path("/tmp/out_dir")
            .with_shm_name("cr24_seg_1");

        let sbpl = macos::render_sbpl_profile(&profile, Some(Path::new("/usr/local/bin/worker")))
            .expect("render injection-safe SBPL");

        assert!(sbpl.contains("(version 1)"));
        assert!(sbpl.contains("(deny default)"));
        assert!(sbpl.contains("(ipc-posix-name \"/cr24_seg_1\")"));
        assert!(sbpl.contains("\\\"quote\\\\slash(paren)"));
        assert!(!sbpl.contains("(allow network*)"));
        assert!(!sbpl.contains("/etc/passwd"));

        let net_profile = profile.with_network(true);
        let net_sbpl =
            macos::render_sbpl_profile(&net_profile, None).expect("render networked SBPL");

        assert!(net_sbpl.contains("(allow network*)"));
    }

    fn eval_cbpf(program: &[linux::SockFilter], nr: u32, arch: u32) -> u32 {
        let mut pc = 0usize;
        let mut acc = 0u32;

        while pc < program.len() {
            let ins = program[pc];
            pc += 1;

            match ins.code {
                // BPF_LD | BPF_W | BPF_ABS
                0x20 => {
                    acc = match ins.k {
                        0 => nr,
                        4 => arch,
                        other => panic!("unexpected seccomp_data offset {other}"),
                    };
                }
                // BPF_JMP | BPF_JEQ | BPF_K
                0x15 => {
                    if acc == ins.k {
                        pc += usize::from(ins.jt);
                    } else {
                        pc += usize::from(ins.jf);
                    }
                }
                // BPF_RET | BPF_K
                0x06 => return ins.k,
                other => panic!("unexpected BPF opcode {other:#x}"),
            }
        }

        panic!("BPF program terminated without RET");
    }

    #[test]
    fn linux_seccomp_network_filter_encodes_valid_cbpf_for_x86_64_and_aarch64() {
        let x86 = linux::build_network_deny_bpf(linux::LinuxSeccompArch::X86_64);
        let arm = linux::build_network_deny_bpf(linux::LinuxSeccompArch::Aarch64);

        const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
        const AUDIT_ARCH_AARCH64: u32 = 0xC000_00B7;

        // Blocked network syscalls return EPERM; non-network syscalls return ALLOW; alien arch returns EPERM.
        for nr in [41, 42, 43, 44, 45, 46, 47, 49, 50, 53, 288, 299, 307] {
            assert_eq!(
                eval_cbpf(&x86, nr, AUDIT_ARCH_X86_64),
                linux::SECCOMP_RET_ERRNO_EPERM
            );
        }
        for nr in [0, 1, 9, 202, 231] {
            assert_eq!(
                eval_cbpf(&x86, nr, AUDIT_ARCH_X86_64),
                linux::SECCOMP_RET_ALLOW
            );
        }
        assert_eq!(
            eval_cbpf(&x86, 0, AUDIT_ARCH_AARCH64),
            linux::SECCOMP_RET_ERRNO_EPERM
        );

        for nr in [
            198, 199, 200, 201, 202, 203, 206, 207, 211, 212, 242, 243, 269,
        ] {
            assert_eq!(
                eval_cbpf(&arm, nr, AUDIT_ARCH_AARCH64),
                linux::SECCOMP_RET_ERRNO_EPERM
            );
        }
        for nr in [63, 64, 94, 222] {
            assert_eq!(
                eval_cbpf(&arm, nr, AUDIT_ARCH_AARCH64),
                linux::SECCOMP_RET_ALLOW
            );
        }
        assert_eq!(
            eval_cbpf(&arm, 63, AUDIT_ARCH_X86_64),
            linux::SECCOMP_RET_ERRNO_EPERM
        );
    }

    #[test]
    fn windows_appcontainer_spec_maps_network_capabilities_and_local_shm_names() {
        let strict = SandboxProfile::strict()
            .with_shm_name("/cr24_bulk_win")
            .with_read_path("C:\\models\\bsim.osdi");
        let spec_strict =
            windows::WindowsAppContainerSpec::from_profile("cauldrun.worker.1", &strict)
                .expect("build strict AppContainer spec");

        assert!(spec_strict.capability_names().is_empty());
        assert_eq!(
            spec_strict.win32_shm_object_names(),
            vec!["Local\\cr24_bulk_win".to_owned()]
        );

        let networked = strict.with_network(true);
        let spec_net =
            windows::WindowsAppContainerSpec::from_profile("cauldrun.worker.net", &networked)
                .expect("build networked AppContainer spec");

        assert_eq!(
            spec_net.capability_names(),
            vec!["internetClient", "privateNetworkClientServer"]
        );
    }
}
