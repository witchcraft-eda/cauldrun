//! Linux kernel confinement backend using raw Landlock LSM syscalls (`landlock_create_ruleset`,
//! `landlock_add_rule`, `landlock_restrict_self`), `prctl(PR_SET_NO_NEW_PRIVS)`, a classic
//! `seccomp-bpf` filter blocking socket/network syscalls when `!allow_network`, and `setrlimit`.
#![deny(unsafe_op_in_unsafe_fn)]

/// Linux classic BPF (`struct sock_filter`) instruction used for `seccomp-bpf` filters.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SockFilter {
    /// BPF opcode (`BPF_LD`, `BPF_JMP`, `BPF_RET`, ...).
    pub code: u16,
    /// Jump offset when branch condition is true.
    pub jt: u8,
    /// Jump offset when branch condition is false.
    pub jf: u8,
    /// Generic multi-use constant / offset operand.
    pub k: u32,
}

/// Target Linux CPU architecture selecting syscall numbers and `AUDIT_ARCH_*` constants for
/// [`build_network_deny_bpf`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinuxSeccompArch {
    /// 64-bit x86 (`AUDIT_ARCH_X86_64`).
    X86_64,
    /// 64-bit ARM (`AUDIT_ARCH_AARCH64`).
    Aarch64,
}

/// `SECCOMP_RET_ALLOW` return action permitting non-blocked syscalls.
pub const SECCOMP_RET_ALLOW: u32 = 0x7FFF_0000;

/// `SECCOMP_RET_ERRNO | EPERM (1)` return action rejecting blocked network syscalls with
/// `PermissionDenied`.
pub const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0001;

const BPF_LD: u16 = 0x00;
const BPF_W: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_JMP: u16 = 0x05;
const BPF_JEQ: u16 = 0x10;
const BPF_K: u16 = 0x00;
const BPF_RET: u16 = 0x06;

const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
const AUDIT_ARCH_AARCH64: u32 = 0xC000_00B7;

/// Linux `x86_64` network-related syscall numbers denied when `!SandboxProfile::allow_network`.
const X86_64_NETWORK_SYSCALLS: &[u32] = &[
    41,  // socket
    42,  // connect
    43,  // accept
    44,  // sendto
    45,  // recvfrom
    46,  // sendmsg
    47,  // recvmsg
    49,  // bind
    50,  // listen
    53,  // socketpair
    288, // accept4
    299, // recvmmsg
    307, // sendmmsg
];

/// Linux `aarch64` network-related syscall numbers denied when `!SandboxProfile::allow_network`.
const AARCH64_NETWORK_SYSCALLS: &[u32] = &[
    198, // socket
    199, // socketpair
    200, // bind
    201, // listen
    202, // accept
    203, // connect
    206, // sendto
    207, // recvfrom
    211, // sendmsg
    212, // recvmsg
    242, // accept4
    243, // recvmmsg
    269, // sendmmsg
];

/// Linux `x86_64` network-related syscall numbers denied when `!SandboxProfile::allow_network`
/// and `SandboxProfile::allow_unix_ipc == true` (permits `sendmsg`/`recvmsg` on pre-connected
/// `AF_UNIX` socketpairs for `SCM_RIGHTS` FD passing while still denying all socket creation and
/// TCP/UDP networking).
const X86_64_NETWORK_SYSCALLS_ALLOW_UNIX_IPC: &[u32] = &[
    41,  // socket
    42,  // connect
    43,  // accept
    44,  // sendto
    45,  // recvfrom
    49,  // bind
    50,  // listen
    53,  // socketpair
    288, // accept4
    299, // recvmmsg
    307, // sendmmsg
];

/// Linux `aarch64` network-related syscall numbers denied when `!SandboxProfile::allow_network`
/// and `SandboxProfile::allow_unix_ipc == true`.
const AARCH64_NETWORK_SYSCALLS_ALLOW_UNIX_IPC: &[u32] = &[
    198, // socket
    199, // socketpair
    200, // bind
    201, // listen
    202, // accept
    203, // connect
    206, // sendto
    207, // recvfrom
    242, // accept4
    243, // recvmmsg
    269, // sendmmsg
];

/// Build a classic `seccomp-bpf` filter program for `arch` that rejects socket/network syscalls
/// with `EPERM` (`SECCOMP_RET_ERRNO | 1`) and permits all other syscalls.
///
/// The filter first verifies `seccomp_data.arch` (offset `4`) against the expected `AUDIT_ARCH_*`
/// constant so compat/alien-ABI syscalls cannot bypass the syscall-number table.
pub fn build_network_deny_bpf(arch: LinuxSeccompArch) -> Vec<SockFilter> {
    build_network_deny_bpf_with_unix_ipc(arch, false)
}

/// Build a classic `seccomp-bpf` network-denial filter for `arch`, optionally permitting
/// `sendmsg`/`recvmsg` on pre-connected `AF_UNIX` socketpairs (`SCM_RIGHTS`) when
/// `allow_unix_ipc` is `true` while still rejecting all socket creation and TCP/UDP calls.
pub fn build_network_deny_bpf_with_unix_ipc(
    arch: LinuxSeccompArch,
    allow_unix_ipc: bool,
) -> Vec<SockFilter> {
    let (audit_arch, blocked) = match (arch, allow_unix_ipc) {
        (LinuxSeccompArch::X86_64, false) => (AUDIT_ARCH_X86_64, X86_64_NETWORK_SYSCALLS),
        (LinuxSeccompArch::Aarch64, false) => (AUDIT_ARCH_AARCH64, AARCH64_NETWORK_SYSCALLS),
        (LinuxSeccompArch::X86_64, true) => {
            (AUDIT_ARCH_X86_64, X86_64_NETWORK_SYSCALLS_ALLOW_UNIX_IPC)
        }
        (LinuxSeccompArch::Aarch64, true) => {
            (AUDIT_ARCH_AARCH64, AARCH64_NETWORK_SYSCALLS_ALLOW_UNIX_IPC)
        }
    };

    let mut prog = Vec::with_capacity(blocked.len() + 5);
    let deny_idx = blocked.len() + 4;

    // [0] Load seccomp_data.arch (offset 4).
    prog.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: 4,
    });

    // [1] If arch matches, continue to [2]; else jump to final EPERM instruction.
    prog.push(SockFilter {
        code: BPF_JMP | BPF_JEQ | BPF_K,
        jt: 0,
        jf: (deny_idx - 2) as u8,
        k: audit_arch,
    });

    // [2] Load seccomp_data.nr (offset 0).
    prog.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: 0,
    });

    // [3 .. 3 + blocked.len()] Compare against each blocked network syscall number.
    for (idx, &nr) in blocked.iter().enumerate() {
        let cur_idx = 3 + idx;
        let jump_to_deny = (deny_idx - (cur_idx + 1)) as u8;
        prog.push(SockFilter {
            code: BPF_JMP | BPF_JEQ | BPF_K,
            jt: jump_to_deny,
            jf: 0,
            k: nr,
        });
    }

    // [deny_idx - 1] Default allow for non-network syscalls.
    prog.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ALLOW,
    });

    // [deny_idx] Reject matched network syscall (or mismatched arch) with EPERM.
    prog.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ERRNO_EPERM,
    });

    prog
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use super::{LinuxSeccompArch, SockFilter, build_network_deny_bpf_with_unix_ipc};
    use crate::sandbox::{
        PreparedUnixRlimits, SandboxBackend, SandboxError, SandboxProfile, SandboxedChild,
        SandboxedCommand, last_errno_async_signal_safe, resolve_executable_path, sanitize_shm_name,
    };
    use std::collections::BTreeSet;
    use std::ffi::{CString, c_char, c_int, c_long, c_ulong, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const SYS_LANDLOCK_CREATE_RULESET: c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: c_long = 446;

    #[cfg(target_arch = "x86_64")]
    const SYS_SECCOMP: c_long = 317;
    #[cfg(target_arch = "aarch64")]
    const SYS_SECCOMP: c_long = 277;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const SYS_SECCOMP: c_long = -1;

    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const LANDLOCK_ACCESS_FS_EXECUTE: u64 = 1 << 0;
    const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
    const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
    const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
    const LANDLOCK_ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
    const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
    const LANDLOCK_ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
    const LANDLOCK_ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
    const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 8;
    const LANDLOCK_ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
    const LANDLOCK_ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
    const LANDLOCK_ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
    const LANDLOCK_ACCESS_FS_MAKE_SYM: u64 = 1 << 12;

    const LANDLOCK_ABI_V1_ALL: u64 = LANDLOCK_ACCESS_FS_EXECUTE
        | LANDLOCK_ACCESS_FS_WRITE_FILE
        | LANDLOCK_ACCESS_FS_READ_FILE
        | LANDLOCK_ACCESS_FS_READ_DIR
        | LANDLOCK_ACCESS_FS_REMOVE_DIR
        | LANDLOCK_ACCESS_FS_REMOVE_FILE
        | LANDLOCK_ACCESS_FS_MAKE_CHAR
        | LANDLOCK_ACCESS_FS_MAKE_DIR
        | LANDLOCK_ACCESS_FS_MAKE_REG
        | LANDLOCK_ACCESS_FS_MAKE_SOCK
        | LANDLOCK_ACCESS_FS_MAKE_FIFO
        | LANDLOCK_ACCESS_FS_MAKE_BLOCK
        | LANDLOCK_ACCESS_FS_MAKE_SYM;

    const LANDLOCK_READ_DIR_ACCESS: u64 =
        LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
    const LANDLOCK_READ_FILE_ACCESS: u64 =
        LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE;
    const LANDLOCK_WRITE_FILE_ACCESS: u64 =
        LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE;

    const PR_SET_NO_NEW_PRIVS: c_int = 38;
    const SECCOMP_SET_MODE_FILTER: c_ulong = 1;

    const O_PATH: c_int = 0o10_000_000;
    const O_CLOEXEC: c_int = 0o2_000_000;
    const ENOSYS: i32 = 38;
    const EOPNOTSUPP: i32 = 95;

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn prctl(option: c_int, ...) -> c_int;
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    #[derive(Clone, Copy)]
    struct OpenedLandlockRule {
        fd: c_int,
        access: u64,
    }

    struct PreparedLandlock {
        rules: Vec<OpenedLandlockRule>,
    }

    impl Drop for PreparedLandlock {
        fn drop(&mut self) {
            for rule in &self.rules {
                // SAFETY: Every `fd` in `self.rules` was opened by `open(..., O_PATH | O_CLOEXEC)`.
                unsafe {
                    close(rule.fd);
                }
            }
        }
    }

    fn current_seccomp_arch() -> Result<LinuxSeccompArch, SandboxError> {
        #[cfg(target_arch = "x86_64")]
        {
            Ok(LinuxSeccompArch::X86_64)
        }

        #[cfg(target_arch = "aarch64")]
        {
            Ok(LinuxSeccompArch::Aarch64)
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Err(SandboxError::Unsupported {
                message: format!(
                    "seccomp-bpf network filter is not implemented for Linux arch `{}`",
                    std::env::consts::ARCH
                ),
            })
        }
    }

    fn probe_landlock_abi() -> Result<c_long, SandboxError> {
        // SAFETY: Querying Landlock ABI version with NULL attr and size 0 is read-only.
        let version = unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                std::ptr::null::<c_void>(),
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION,
            )
        };

        if version < 0 {
            let errno = last_errno_async_signal_safe();
            if errno == ENOSYS || errno == EOPNOTSUPP {
                return Err(SandboxError::Unsupported {
                    message: "Linux Landlock LSM is not supported or enabled by this kernel".into(),
                });
            }

            return Err(SandboxError::Os {
                context: "landlock_create_ruleset(VERSION)",
                source: std::io::Error::from_raw_os_error(errno),
            });
        }

        Ok(version)
    }

    fn open_rule_fd(
        path: &Path,
        writable: bool,
    ) -> Result<Option<OpenedLandlockRule>, SandboxError> {
        let Ok(meta) = std::fs::metadata(path) else {
            return Ok(None);
        };

        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            SandboxError::InvalidProfile {
                message: format!("path `{}` contains interior NUL", path.display()),
            }
        })?;

        // SAFETY: `c_path` is a valid NUL-terminated path; `O_PATH | O_CLOEXEC` opens a path fd.
        let fd = unsafe { open(c_path.as_ptr(), O_PATH | O_CLOEXEC) };
        if fd < 0 {
            return Ok(None);
        }

        let access = match (meta.is_dir(), writable) {
            (true, true) => LANDLOCK_ABI_V1_ALL,
            (true, false) => LANDLOCK_READ_DIR_ACCESS,
            (false, true) => LANDLOCK_WRITE_FILE_ACCESS,
            (false, false) => LANDLOCK_READ_FILE_ACCESS,
        };

        Ok(Some(OpenedLandlockRule { fd, access }))
    }

    fn prepare_landlock(
        profile: &SandboxProfile,
        executable_path: Option<&Path>,
    ) -> Result<PreparedLandlock, SandboxError> {
        let mut read_paths: BTreeSet<PathBuf> = BTreeSet::new();
        for sys in [
            "/usr",
            "/lib",
            "/lib64",
            "/bin",
            "/etc/ld.so.cache",
            "/etc/ld.so.conf",
            "/etc/ld.so.conf.d",
            "/dev/null",
            "/dev/zero",
            "/dev/random",
            "/dev/urandom",
            "/proc/self",
        ] {
            read_paths.insert(PathBuf::from(sys));
        }

        if let Some(exe) = executable_path {
            read_paths.insert(exe.to_path_buf());
            if let Ok(canon) = std::fs::canonicalize(exe) {
                read_paths.insert(canon);
            }
        }

        for p in &profile.allow_read_paths {
            read_paths.insert(p.clone());
            if let Ok(canon) = std::fs::canonicalize(p) {
                read_paths.insert(canon);
            }
        }

        let mut write_paths: BTreeSet<PathBuf> = BTreeSet::new();
        write_paths.insert(PathBuf::from("/dev/null"));

        for p in &profile.allow_write_paths {
            write_paths.insert(p.clone());
            if let Ok(canon) = std::fs::canonicalize(p) {
                write_paths.insert(canon);
            }
        }

        for shm_name in &profile.allow_shm_names {
            let clean = sanitize_shm_name(shm_name)?;
            let seg_path = PathBuf::from(format!("/dev/shm/{clean}"));
            if seg_path.exists() {
                write_paths.insert(seg_path);
            } else {
                write_paths.insert(PathBuf::from("/dev/shm"));
            }
        }

        let mut prepared = PreparedLandlock { rules: Vec::new() };

        for path in &read_paths {
            if write_paths.contains(path) {
                continue;
            }
            if let Some(rule) = open_rule_fd(path, false)? {
                prepared.rules.push(rule);
            }
        }

        for path in &write_paths {
            if let Some(rule) = open_rule_fd(path, true)? {
                prepared.rules.push(rule);
            }
        }

        Ok(prepared)
    }

    /// Async-signal-safe confinement sequence applying `setrlimit`, `PR_SET_NO_NEW_PRIVS`,
    /// Landlock ruleset restriction, and optional `seccomp-bpf` network denial.
    ///
    /// # Safety
    ///
    /// `rules` must contain valid open `O_PATH` file descriptors and `seccomp_prog` (if non-empty)
    /// must contain a valid classic BPF program with `len <= u16::MAX`.
    unsafe fn apply_confinement_async_signal_safe(
        rlimits: &PreparedUnixRlimits,
        rules: &[OpenedLandlockRule],
        seccomp_prog: &[SockFilter],
    ) -> Result<(), i32> {
        if !rlimits.is_empty() {
            // SAFETY: Caller ensures async-signal-safe context with stack-only `Rlimit` calls.
            unsafe {
                rlimits.apply_async_signal_safe()?;
            }
        }

        // SAFETY: `PR_SET_NO_NEW_PRIVS` with arg2 = 1 requires no pointers and is async-signal-safe.
        if unsafe {
            prctl(
                PR_SET_NO_NEW_PRIVS,
                1 as c_ulong,
                0 as c_ulong,
                0 as c_ulong,
                0 as c_ulong,
            )
        } != 0
        {
            return Err(last_errno_async_signal_safe());
        }

        let attr = LandlockRulesetAttr {
            handled_access_fs: LANDLOCK_ABI_V1_ALL,
        };

        // SAFETY: Valid `LandlockRulesetAttr` pointer and byte size.
        let ruleset_fd = unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                &attr as *const LandlockRulesetAttr,
                std::mem::size_of::<LandlockRulesetAttr>(),
                0u32,
            )
        } as c_int;

        if ruleset_fd < 0 {
            return Err(last_errno_async_signal_safe());
        }

        for rule in rules {
            let path_attr = LandlockPathBeneathAttr {
                allowed_access: rule.access,
                parent_fd: rule.fd,
            };

            // SAFETY: Valid `ruleset_fd` and packed `LandlockPathBeneathAttr` pointer.
            let rc = unsafe {
                syscall(
                    SYS_LANDLOCK_ADD_RULE,
                    ruleset_fd,
                    LANDLOCK_RULE_PATH_BENEATH,
                    &path_attr as *const LandlockPathBeneathAttr,
                    0u32,
                )
            };

            if rc != 0 {
                let err = last_errno_async_signal_safe();
                // SAFETY: Closing our owned `ruleset_fd` before returning error.
                unsafe {
                    close(ruleset_fd);
                }
                return Err(err);
            }
        }

        // SAFETY: `PR_SET_NO_NEW_PRIVS` is already set; restrict current task with `ruleset_fd`.
        let restrict_rc = unsafe { syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0u32) };
        let restrict_err = if restrict_rc != 0 {
            Some(last_errno_async_signal_safe())
        } else {
            None
        };

        // SAFETY: `ruleset_fd` is no longer needed once `landlock_restrict_self` returns.
        unsafe {
            close(ruleset_fd);
        }

        if let Some(err) = restrict_err {
            return Err(err);
        }

        if !seccomp_prog.is_empty() {
            let prog = SockFprog {
                len: seccomp_prog.len() as u16,
                filter: seccomp_prog.as_ptr(),
            };

            // SAFETY: `PR_SET_NO_NEW_PRIVS` is enabled and `prog` points to valid `SockFilter` slice.
            if unsafe {
                syscall(
                    SYS_SECCOMP,
                    SECCOMP_SET_MODE_FILTER,
                    0 as c_ulong,
                    &prog as *const SockFprog,
                )
            } != 0
            {
                return Err(last_errno_async_signal_safe());
            }
        }

        Ok(())
    }

    pub(crate) fn spawn_sandboxed(
        cmd: &mut SandboxedCommand,
    ) -> Result<SandboxedChild, SandboxError> {
        let _ = probe_landlock_abi()?;

        let seccomp_prog = if cmd.profile.allow_network {
            Vec::new()
        } else {
            build_network_deny_bpf_with_unix_ipc(
                current_seccomp_arch()?,
                cmd.profile.allow_unix_ipc,
            )
        };

        let resolved_exe = resolve_executable_path(&cmd.program, cmd.current_dir.as_deref());
        let prepared_landlock = prepare_landlock(&cmd.profile, resolved_exe.as_deref())?;
        let rlimits = PreparedUnixRlimits::from_profile(&cmd.profile);

        // Copy raw rule descriptors for the async-signal-safe `pre_exec` closure while
        // `prepared_landlock` remains alive in the parent across `spawn()`.
        let rules_copy: Vec<OpenedLandlockRule> = prepared_landlock.rules.clone();

        let mut command = Command::new(&cmd.program);
        command.args(&cmd.args);
        cmd.apply_common_settings(&mut command);

        // SAFETY: `pre_exec` invokes only async-signal-safe raw syscalls (`setrlimit`, `prctl`,
        // `landlock_*`, `seccomp`) using pre-allocated slices and pre-opened `O_PATH` fds.
        unsafe {
            command.pre_exec(move || {
                apply_confinement_async_signal_safe(&rlimits, &rules_copy, &seccomp_prog)
                    .map_err(std::io::Error::from_raw_os_error)
            });
        }

        let spawn_result = command.spawn();
        drop(prepared_landlock);

        let child = spawn_result.map_err(|source| SandboxError::Os {
            context: "spawn linux landlock+seccomp child",
            source,
        })?;

        Ok(SandboxedChild::new(
            child,
            SandboxBackend::LinuxLandlockSeccomp,
        ))
    }

    pub(crate) fn confine_current_process(
        profile: &SandboxProfile,
    ) -> Result<SandboxBackend, SandboxError> {
        let _ = probe_landlock_abi()?;

        let seccomp_prog = if profile.allow_network {
            Vec::new()
        } else {
            build_network_deny_bpf_with_unix_ipc(current_seccomp_arch()?, profile.allow_unix_ipc)
        };

        let current_exe = std::env::current_exe().ok();
        let prepared_landlock = prepare_landlock(profile, current_exe.as_deref())?;
        let rlimits = PreparedUnixRlimits::from_profile(profile);

        // SAFETY: `prepared_landlock.rules` holds valid `O_PATH` fds and `seccomp_prog` is valid cBPF.
        let result = unsafe {
            apply_confinement_async_signal_safe(&rlimits, &prepared_landlock.rules, &seccomp_prog)
        };
        drop(prepared_landlock);

        result.map_err(|errno| {
            if errno == ENOSYS || errno == EOPNOTSUPP {
                SandboxError::Unsupported {
                    message: "Linux Landlock or seccomp-bpf is unsupported by this kernel".into(),
                }
            } else {
                SandboxError::Os {
                    context: "confine_current_process (linux)",
                    source: std::io::Error::from_raw_os_error(errno),
                }
            }
        })?;

        Ok(SandboxBackend::LinuxLandlockSeccomp)
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) use imp::{confine_current_process, spawn_sandboxed};
