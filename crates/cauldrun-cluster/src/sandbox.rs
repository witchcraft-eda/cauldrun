//! `#![forbid(unsafe_code)]` cluster worker process confinement wrappers connecting
//! [`cauldrun_scheduler::sandbox`] with [`cauldrun_scheduler::ShmBulkArena`] and
//! [`cauldrun_scheduler::ShmRing`] zero-copy shared-memory IPC.
//!
//! Enables `.osdi` compact device-model runners, embedded Ruby/scripting hosts, and cluster
//! compute subprocesses to execute inside kernel-enforced OS sandboxes (macOS Seatbelt, Linux
//! Landlock + seccomp-BPF, Windows Job Object + AppContainer) with zero ambient filesystem or
//! network access while exchanging `100 MiB+` payloads over explicitly allow-listed SHM segments.
#![forbid(unsafe_code)]

pub use cauldrun_scheduler::sandbox::{
    SandboxBackend, SandboxError, SandboxProfile, SandboxedChild, SandboxedCommand,
    confine_current_process, current_sandbox_backend, spawn_sandboxed,
};

use cauldrun_scheduler::{ShmBulkArena, ShmRing};
use std::ffi::OsStr;
use std::path::PathBuf;

/// Environment variable passing the allow-listed [`ShmBulkArena`] segment name to a confined child.
pub const ENV_SHM_BULK_NAME: &str = "CAULDRUN_SHM_BULK_NAME";

/// Environment variable passing the allow-listed [`ShmBulkArena`] payload capacity in bytes.
pub const ENV_SHM_BULK_BYTES: &str = "CAULDRUN_SHM_BULK_BYTES";

/// Environment variable passing an allow-listed [`ShmRing`] segment name to a confined child.
pub const ENV_SHM_RING_NAME: &str = "CAULDRUN_SHM_RING_NAME";

/// Environment variable identifying the [`WorkerSandboxRole`] of a confined child process.
pub const ENV_SANDBOX_ROLE: &str = "CAULDRUN_SANDBOX_ROLE";

/// Workload classification selecting least-privilege defaults for a [`WorkerSandboxPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkerSandboxRole {
    /// Untrusted or third-party `.osdi` compact device-model shared library evaluator.
    OsdiModel,
    /// Embedded Ruby / scripting engine executing layout or PDK scripts.
    RubyScript,
    /// Isolated distributed cluster compute worker subprocess.
    #[default]
    ClusterWorker,
    /// Caller-defined confined worker workload.
    Custom,
}

impl WorkerSandboxRole {
    /// Stable lowercase identifier propagated via [`ENV_SANDBOX_ROLE`].
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OsdiModel => "osdi-model",
            Self::RubyScript => "ruby-script",
            Self::ClusterWorker => "cluster-worker",
            Self::Custom => "custom",
        }
    }
}

/// Safe, composable confinement policy binding a [`SandboxProfile`] to zero-copy
/// [`ShmBulkArena`] / [`ShmRing`] IPC handles for `.osdi`, Ruby, and cluster worker subprocesses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerSandboxPolicy {
    role: WorkerSandboxRole,
    profile: SandboxProfile,
}

impl WorkerSandboxPolicy {
    /// Construct a strict deny-by-default policy for a [`WorkerSandboxRole::ClusterWorker`]
    /// (`allow_network = false`, zero ambient filesystem paths, zero SHM segments).
    #[inline]
    pub fn strict_worker() -> Self {
        Self {
            role: WorkerSandboxRole::ClusterWorker,
            profile: SandboxProfile::strict(),
        }
    }

    /// Construct a least-privilege confinement policy for an `.osdi` device-model worker
    /// permitting read-only access to `model_path`, optional read+write `scratch_dir`, and zero
    /// network access.
    pub fn for_osdi_model(model_path: impl Into<PathBuf>, scratch_dir: Option<PathBuf>) -> Self {
        let mut profile = SandboxProfile::strict().with_read_path(model_path);

        if let Some(dir) = scratch_dir {
            profile = profile.with_write_path(dir);
        }

        Self {
            role: WorkerSandboxRole::OsdiModel,
            profile,
        }
    }

    /// Construct a least-privilege confinement policy for an embedded Ruby/scripting worker
    /// permitting read-only access to `script_dir`, optional read+write `scratch_dir`, and zero
    /// network access.
    pub fn for_ruby_script(script_dir: impl Into<PathBuf>, scratch_dir: Option<PathBuf>) -> Self {
        let mut profile = SandboxProfile::strict().with_read_path(script_dir);

        if let Some(dir) = scratch_dir {
            profile = profile.with_write_path(dir);
        }

        Self {
            role: WorkerSandboxRole::RubyScript,
            profile,
        }
    }

    /// Wrap an arbitrary caller-constructed [`SandboxProfile`] under [`WorkerSandboxRole::Custom`].
    #[inline]
    pub const fn custom(profile: SandboxProfile) -> Self {
        Self {
            role: WorkerSandboxRole::Custom,
            profile,
        }
    }

    /// Return the configured [`WorkerSandboxRole`].
    #[inline]
    pub const fn role(&self) -> WorkerSandboxRole {
        self.role
    }

    /// Borrow the underlying [`SandboxProfile`].
    #[inline]
    pub const fn profile(&self) -> &SandboxProfile {
        &self.profile
    }

    /// Consume this policy and return the underlying [`SandboxProfile`].
    #[inline]
    pub fn into_profile(self) -> SandboxProfile {
        self.profile
    }

    /// Permit read-only access to `path` (file or directory subtree).
    #[must_use]
    pub fn with_read_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.profile.allow_read_paths.push(path.into());
        self
    }

    /// Permit read+write access to `path` (file or directory subtree).
    #[must_use]
    pub fn with_write_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.profile.allow_write_paths.push(path.into());
        self
    }

    /// Allow-list the shared-memory segment owned or opened by `arena`.
    #[must_use]
    pub fn with_bulk_arena(mut self, arena: &ShmBulkArena) -> Self {
        self.attach_bulk_arena(arena);
        self
    }

    /// Allow-list the shared-memory segment owned or opened by `ring`.
    #[must_use]
    pub fn with_shm_ring(mut self, ring: &ShmRing) -> Self {
        self.attach_shm_ring(ring);
        self
    }

    /// Allow-list an explicit shared-memory segment identifier.
    #[must_use]
    pub fn with_shm_name(mut self, name: impl Into<String>) -> Self {
        self.attach_shm_name(name);
        self
    }

    /// Enable or disable network socket access (`false` by default).
    #[must_use]
    pub const fn with_network(mut self, allow_network: bool) -> Self {
        self.profile.allow_network = allow_network;
        self
    }

    /// Configure OS-enforced memory, CPU, and process-count ceilings.
    #[must_use]
    pub const fn with_resource_limits(
        mut self,
        max_memory_bytes: Option<u64>,
        max_cpu_seconds: Option<u64>,
        max_processes: Option<u32>,
    ) -> Self {
        self.profile.max_memory_bytes = max_memory_bytes;
        self.profile.max_cpu_seconds = max_cpu_seconds;
        self.profile.max_processes = max_processes;
        self
    }

    /// Mutably attach `arena`'s shared-memory segment name to this policy (idempotent).
    pub fn attach_bulk_arena(&mut self, arena: &ShmBulkArena) -> &mut Self {
        self.attach_shm_name(arena.name())
    }

    /// Mutably attach `ring`'s shared-memory segment name to this policy (idempotent).
    pub fn attach_shm_ring(&mut self, ring: &ShmRing) -> &mut Self {
        self.attach_shm_name(ring.name())
    }

    /// Mutably attach an explicit shared-memory segment name to this policy (idempotent).
    pub fn attach_shm_name(&mut self, name: impl Into<String>) -> &mut Self {
        let name = name.into();
        let clean = name.strip_prefix('/').unwrap_or(&name);

        if !self
            .profile
            .allow_shm_names
            .iter()
            .any(|existing| existing.strip_prefix('/').unwrap_or(existing) == clean)
        {
            self.profile.allow_shm_names.push(name);
        }

        self
    }

    /// Validate the underlying [`SandboxProfile`].
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidProfile`] if any path, SHM name, or limit is invalid.
    pub fn validate(&self) -> Result<(), SandboxError> {
        self.profile.validate()
    }

    /// Construct a [`SandboxedCommand`] for `program` pre-configured with this policy and
    /// [`ENV_SANDBOX_ROLE`].
    pub fn command(&self, program: impl AsRef<OsStr>) -> SandboxedCommand {
        let mut cmd = SandboxedCommand::new(program, self.profile.clone());
        cmd.env(ENV_SANDBOX_ROLE, self.role.as_str());
        cmd
    }

    /// Construct a [`SandboxedCommand`] for `program` that automatically allow-lists `arena`'s
    /// POSIX/Win32 shared-memory segment and exports [`ENV_SHM_BULK_NAME`] +
    /// [`ENV_SHM_BULK_BYTES`].
    pub fn command_for_bulk_arena(
        &self,
        program: impl AsRef<OsStr>,
        arena: &ShmBulkArena,
    ) -> SandboxedCommand {
        let mut policy = self.clone();
        policy.attach_bulk_arena(arena);

        let mut cmd = policy.command(program);
        cmd.env(ENV_SHM_BULK_NAME, arena.name());
        cmd.env(ENV_SHM_BULK_BYTES, arena.payload_capacity().to_string());
        cmd
    }

    /// Construct a [`SandboxedCommand`] allow-listing both a zero-copy [`ShmBulkArena`] and a
    /// control-plane [`ShmRing`], exporting [`ENV_SHM_BULK_NAME`], [`ENV_SHM_BULK_BYTES`], and
    /// [`ENV_SHM_RING_NAME`].
    pub fn command_for_bulk_and_ring(
        &self,
        program: impl AsRef<OsStr>,
        arena: &ShmBulkArena,
        ring: &ShmRing,
    ) -> SandboxedCommand {
        let mut policy = self.clone();
        policy.attach_bulk_arena(arena);
        policy.attach_shm_ring(ring);

        let mut cmd = policy.command(program);
        cmd.env(ENV_SHM_BULK_NAME, arena.name());
        cmd.env(ENV_SHM_BULK_BYTES, arena.payload_capacity().to_string());
        cmd.env(ENV_SHM_RING_NAME, ring.name());
        cmd
    }

    /// Irreversibly confine the **current** process using this policy's [`SandboxProfile`].
    ///
    /// # Errors
    ///
    /// Propagates any [`SandboxError`] returned by [`confine_current_process`].
    pub fn confine_current_process(&self) -> Result<SandboxBackend, SandboxError> {
        confine_current_process(&self.profile)
    }
}

impl Default for WorkerSandboxPolicy {
    fn default() -> Self {
        Self::strict_worker()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_sandbox_policy_wires_osdi_ruby_and_shm_names_safely() {
        let osdi = WorkerSandboxPolicy::for_osdi_model("/opt/pdk/bsimcmg.osdi", None)
            .with_shm_name("cr24_osdi_bulk")
            .with_shm_name("/cr24_osdi_bulk");

        assert_eq!(osdi.role(), WorkerSandboxRole::OsdiModel);
        assert!(!osdi.profile().allow_network);
        assert_eq!(osdi.profile().allow_shm_names.len(), 1);
        assert!(osdi.validate().is_ok());

        let ruby = WorkerSandboxPolicy::for_ruby_script(
            "/opt/scripts/drc",
            Some(PathBuf::from("/tmp/drc_out")),
        )
        .with_resource_limits(Some(512 * 1024 * 1024), Some(60), Some(4));

        assert_eq!(ruby.role(), WorkerSandboxRole::RubyScript);
        assert_eq!(ruby.profile().allow_read_paths.len(), 1);
        assert_eq!(ruby.profile().allow_write_paths.len(), 1);
        assert_eq!(ruby.profile().max_cpu_seconds, Some(60));
        assert!(ruby.validate().is_ok());
    }
}
