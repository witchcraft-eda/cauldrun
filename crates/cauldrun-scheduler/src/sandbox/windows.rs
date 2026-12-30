//! Windows zero-dependency Win32 FFI confinement backend (`CreateJobObjectW`,
//! `SetInformationJobObject`, `AssignProcessToJobObject`) plus AppContainer and restricted-token
//! profile helpers.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{SandboxError, SandboxProfile, sanitize_shm_name};
use std::path::PathBuf;

/// Declarative Windows AppContainer security profile specification derived from a
/// [`SandboxProfile`], describing container naming, Win32 `Local\<name>` shared-memory section
/// names, and requested Windows capability SIDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsAppContainerSpec {
    /// Sanitized AppContainer profile identifier (e.g. `"cauldrun.worker.osdi"`).
    pub profile_name: String,
    /// Human-readable display name passed to `CreateAppContainerProfile`.
    pub display_name: String,
    /// Whether outbound/private-network AppContainer capabilities are granted (`false` by default).
    pub allow_network: bool,
    /// Read-only filesystem paths authorized for the container ACL.
    pub allow_read_paths: Vec<PathBuf>,
    /// Read+write filesystem paths authorized for the container ACL.
    pub allow_write_paths: Vec<PathBuf>,
    /// Sanitized shared-memory segment names mapped under `Local\<name>`.
    pub allow_shm_names: Vec<String>,
}

impl WindowsAppContainerSpec {
    /// Build a validated [`WindowsAppContainerSpec`] from a [`SandboxProfile`].
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidProfile`] if `profile_name` is invalid or `profile` fails
    /// validation.
    pub fn from_profile(
        profile_name: impl Into<String>,
        profile: &SandboxProfile,
    ) -> Result<Self, SandboxError> {
        profile.validate()?;

        let profile_name = profile_name.into();
        if profile_name.is_empty()
            || profile_name.len() > 64
            || !profile_name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(SandboxError::InvalidProfile {
                message: format!(
                    "Windows AppContainer profile name `{profile_name}` must be 1..=64 ASCII [A-Za-z0-9._-] chars"
                ),
            });
        }

        let mut clean_shm = Vec::with_capacity(profile.allow_shm_names.len());
        for name in &profile.allow_shm_names {
            clean_shm.push(sanitize_shm_name(name)?);
        }

        Ok(Self {
            display_name: format!("Cauldrun Sandbox ({profile_name})"),
            profile_name,
            allow_network: profile.allow_network,
            allow_read_paths: profile.allow_read_paths.clone(),
            allow_write_paths: profile.allow_write_paths.clone(),
            allow_shm_names: clean_shm,
        })
    }

    /// Return the Windows capability names required for this AppContainer (`empty` when
    /// `!allow_network`, denying all outbound/inbound sockets).
    pub fn capability_names(&self) -> Vec<&'static str> {
        if self.allow_network {
            vec!["internetClient", "privateNetworkClientServer"]
        } else {
            Vec::new()
        }
    }

    /// Return Win32 `Local\<name>` shared-memory object names matching `cauldrun_scheduler::shm`.
    pub fn win32_shm_object_names(&self) -> Vec<String> {
        self.allow_shm_names
            .iter()
            .map(|clean| format!("Local\\{clean}"))
            .collect()
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
mod imp {
    use super::WindowsAppContainerSpec;
    use crate::sandbox::{
        SandboxBackend, SandboxError, SandboxProfile, SandboxedChild, SandboxedCommand,
    };
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Command;
    use std::sync::{Mutex, OnceLock};

    const JOB_OBJECT_BASIC_UI_RESTRICTIONS: u32 = 4;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;

    const JOB_OBJECT_LIMIT_JOB_TIME: u32 = 0x0000_0004;
    const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
    const JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION: u32 = 0x0000_0400;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    const JOB_OBJECT_UILIMIT_HANDLES: u32 = 0x0000_0001;
    const JOB_OBJECT_UILIMIT_READCLIPBOARD: u32 = 0x0000_0002;
    const JOB_OBJECT_UILIMIT_WRITECLIPBOARD: u32 = 0x0000_0004;
    const JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS: u32 = 0x0000_0008;
    const JOB_OBJECT_UILIMIT_DISPLAYSETTINGS: u32 = 0x0000_0010;
    const JOB_OBJECT_UILIMIT_GLOBALATOMS: u32 = 0x0000_0020;
    const JOB_OBJECT_UILIMIT_DESKTOP: u32 = 0x0000_0040;
    const JOB_OBJECT_UILIMIT_EXITWINDOWS: u32 = 0x0000_0080;

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_DUPLICATE: u32 = 0x0002;
    const TOKEN_ASSIGN_PRIMARY: u32 = 0x0001;
    const DISABLE_MAX_PRIVILEGE: u32 = 0x0001;

    const HRESULT_ALREADY_EXISTS: i32 = 0x8007_00B7u32 as i32;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JobObjectBasicUiRestrictions {
        ui_restrictions_class: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn CreateRestrictedToken(
            existing_token: *mut c_void,
            flags: u32,
            disable_sid_count: u32,
            sids_to_disable: *const c_void,
            delete_privilege_count: u32,
            privileges_to_delete: *const c_void,
            restricted_sid_count: u32,
            sids_to_restrict: *const c_void,
            new_token: *mut *mut c_void,
        ) -> i32;
        fn FreeSid(sid: *mut c_void) -> *mut c_void;
    }

    #[link(name = "userenv")]
    unsafe extern "system" {
        fn CreateAppContainerProfile(
            app_container_name: *const u16,
            display_name: *const u16,
            description: *const u16,
            capabilities: *const c_void,
            capability_count: u32,
            sid_app_container: *mut *mut c_void,
        ) -> i32;
        fn DeriveAppContainerSidFromAppContainerName(
            app_container_name: *const u16,
            sid_app_container: *mut *mut c_void,
        ) -> i32;
    }

    /// RAII wrapper around a Win32 Job Object `HANDLE`.
    #[derive(Debug)]
    pub(crate) struct JobHandle {
        raw: *mut c_void,
    }

    // SAFETY: Win32 kernel `HANDLE`s are process-global opaque handles safe to transfer or synchronize.
    unsafe impl Send for JobHandle {}
    // SAFETY: Win32 kernel `HANDLE`s are thread-safe kernel object references.
    unsafe impl Sync for JobHandle {}

    impl Drop for JobHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` is an owned handle returned by `CreateJobObjectW`.
                unsafe {
                    CloseHandle(self.raw);
                }
            }
        }
    }

    /// RAII wrapper around a Windows AppContainer SID allocated by `userenv.dll`.
    #[derive(Debug)]
    pub struct AppContainerSid {
        raw: *mut c_void,
    }

    impl AppContainerSid {
        /// Return the raw `PSID` pointer for Win32 `SECURITY_CAPABILITIES` setup.
        #[inline]
        pub fn as_ptr(&self) -> *mut c_void {
            self.raw
        }
    }

    impl Drop for AppContainerSid {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `CreateAppContainerProfile` or
                // `DeriveAppContainerSidFromAppContainerName`.
                unsafe {
                    FreeSid(self.raw);
                }
            }
        }
    }

    /// RAII wrapper around a restricted Win32 access token created via `CreateRestrictedToken`.
    #[derive(Debug)]
    pub struct RestrictedTokenHandle {
        raw: *mut c_void,
    }

    impl RestrictedTokenHandle {
        /// Return the raw Win32 `HANDLE` for `CreateProcessAsUserW`.
        #[inline]
        pub fn as_raw_handle(&self) -> *mut c_void {
            self.raw
        }
    }

    impl Drop for RestrictedTokenHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` is an owned Win32 token handle from `CreateRestrictedToken`.
                unsafe {
                    CloseHandle(self.raw);
                }
            }
        }
    }

    fn encode_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Create or derive an AppContainer SID matching `spec` via `userenv.dll`.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::Os`] if both `CreateAppContainerProfile` and
    /// `DeriveAppContainerSidFromAppContainerName` fail.
    pub fn ensure_appcontainer_sid(
        spec: &WindowsAppContainerSpec,
    ) -> Result<AppContainerSid, SandboxError> {
        let name_w = encode_wide(&spec.profile_name);
        let display_w = encode_wide(&spec.display_name);
        let desc_w = encode_wide("Cauldrun OS-confined worker container");
        let mut sid: *mut c_void = std::ptr::null_mut();

        // SAFETY: All wide strings are NUL-terminated UTF-16 buffers and `sid` is a valid out-ptr.
        let hr = unsafe {
            CreateAppContainerProfile(
                name_w.as_ptr(),
                display_w.as_ptr(),
                desc_w.as_ptr(),
                std::ptr::null(),
                0,
                &mut sid,
            )
        };

        if hr == HRESULT_ALREADY_EXISTS {
            // SAFETY: Valid NUL-terminated container name and out-pointer.
            let hr2 =
                unsafe { DeriveAppContainerSidFromAppContainerName(name_w.as_ptr(), &mut sid) };
            if hr2 < 0 || sid.is_null() {
                return Err(SandboxError::Os {
                    context: "DeriveAppContainerSidFromAppContainerName",
                    source: std::io::Error::from_raw_os_error(hr2),
                });
            }
        } else if hr < 0 || sid.is_null() {
            return Err(SandboxError::Os {
                context: "CreateAppContainerProfile",
                source: std::io::Error::from_raw_os_error(hr),
            });
        }

        Ok(AppContainerSid { raw: sid })
    }

    /// Create a privilege-stripped Win32 restricted token from the current process token using
    /// `DISABLE_MAX_PRIVILEGE`.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::Os`] if opening or restricting the process token fails.
    pub fn create_restricted_token() -> Result<RestrictedTokenHandle, SandboxError> {
        let mut process_token: *mut c_void = std::ptr::null_mut();

        // SAFETY: `GetCurrentProcess()` returns a valid pseudo-handle; `process_token` is out-ptr.
        if unsafe {
            OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_QUERY | TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY,
                &mut process_token,
            )
        } == 0
        {
            return Err(SandboxError::Os {
                context: "OpenProcessToken",
                source: std::io::Error::last_os_error(),
            });
        }

        let mut restricted: *mut c_void = std::ptr::null_mut();

        // SAFETY: `process_token` is an open token handle; `restricted` is a valid out-pointer.
        let ok = unsafe {
            CreateRestrictedToken(
                process_token,
                DISABLE_MAX_PRIVILEGE,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &mut restricted,
            )
        };

        // SAFETY: Close original process token handle regardless of result.
        unsafe {
            CloseHandle(process_token);
        }

        if ok == 0 || restricted.is_null() {
            return Err(SandboxError::Os {
                context: "CreateRestrictedToken",
                source: std::io::Error::last_os_error(),
            });
        }

        Ok(RestrictedTokenHandle { raw: restricted })
    }

    fn create_configured_job(
        profile: &SandboxProfile,
        kill_on_close: bool,
    ) -> Result<JobHandle, SandboxError> {
        // SAFETY: Anonymous job object creation with null security attributes and name.
        let raw = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if raw.is_null() {
            return Err(SandboxError::Os {
                context: "CreateJobObjectW",
                source: std::io::Error::last_os_error(),
            });
        }

        let job = JobHandle { raw };

        let mut ext = JobObjectExtendedLimitInformation::default();
        let mut flags = JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;

        if kill_on_close {
            flags |= JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        }

        if let Some(mem_bytes) = profile.max_memory_bytes {
            let mem = usize::try_from(mem_bytes).unwrap_or(usize::MAX);
            ext.process_memory_limit = mem;
            ext.job_memory_limit = mem;
            flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY;
        }

        if let Some(max_procs) = profile.max_processes {
            ext.basic_limit_information.active_process_limit = max_procs;
            flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
        }

        if let Some(cpu_secs) = profile.max_cpu_seconds {
            // Win32 Job time limits use 100-nanosecond intervals.
            let ticks = i64::try_from(cpu_secs.saturating_mul(10_000_000)).unwrap_or(i64::MAX);
            ext.basic_limit_information.per_job_user_time_limit = ticks;
            flags |= JOB_OBJECT_LIMIT_JOB_TIME;
        }

        ext.basic_limit_information.limit_flags = flags;

        // SAFETY: `job.raw` is a valid job handle and `ext` matches `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
        if unsafe {
            SetInformationJobObject(
                job.raw,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                (&ext as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        } == 0
        {
            return Err(SandboxError::Os {
                context: "SetInformationJobObject(ExtendedLimit)",
                source: std::io::Error::last_os_error(),
            });
        }

        let ui = JobObjectBasicUiRestrictions {
            ui_restrictions_class: JOB_OBJECT_UILIMIT_HANDLES
                | JOB_OBJECT_UILIMIT_READCLIPBOARD
                | JOB_OBJECT_UILIMIT_WRITECLIPBOARD
                | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
                | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
                | JOB_OBJECT_UILIMIT_GLOBALATOMS
                | JOB_OBJECT_UILIMIT_DESKTOP
                | JOB_OBJECT_UILIMIT_EXITWINDOWS,
        };

        // SAFETY: `job.raw` is valid and `ui` matches `JOBOBJECT_BASIC_UI_RESTRICTIONS`.
        if unsafe {
            SetInformationJobObject(
                job.raw,
                JOB_OBJECT_BASIC_UI_RESTRICTIONS,
                (&ui as *const JobObjectBasicUiRestrictions).cast::<c_void>(),
                std::mem::size_of::<JobObjectBasicUiRestrictions>() as u32,
            )
        } == 0
        {
            return Err(SandboxError::Os {
                context: "SetInformationJobObject(BasicUIRestrictions)",
                source: std::io::Error::last_os_error(),
            });
        }

        Ok(job)
    }

    pub(crate) fn spawn_sandboxed(
        cmd: &mut SandboxedCommand,
    ) -> Result<SandboxedChild, SandboxError> {
        let job = create_configured_job(&cmd.profile, true)?;

        let mut command = Command::new(&cmd.program);
        command.args(&cmd.args);
        cmd.apply_common_settings(&mut command);

        let mut child = command.spawn().map_err(|source| SandboxError::Os {
            context: "spawn windows job child",
            source,
        })?;

        // SAFETY: `job.raw` and `child.as_raw_handle()` are valid Win32 kernel handles.
        if unsafe { AssignProcessToJobObject(job.raw, child.as_raw_handle()) } == 0 {
            let source = std::io::Error::last_os_error();
            let _ = child.kill();
            let _ = child.wait();
            return Err(SandboxError::Os {
                context: "AssignProcessToJobObject",
                source,
            });
        }

        Ok(SandboxedChild::with_windows_job(child, job))
    }

    static SELF_JOBS: OnceLock<Mutex<Vec<JobHandle>>> = OnceLock::new();

    pub(crate) fn confine_current_process(
        profile: &SandboxProfile,
    ) -> Result<SandboxBackend, SandboxError> {
        let job = create_configured_job(profile, false)?;

        // SAFETY: `job.raw` is a valid job handle and `GetCurrentProcess()` returns the current
        // process pseudo-handle.
        if unsafe { AssignProcessToJobObject(job.raw, GetCurrentProcess()) } == 0 {
            return Err(SandboxError::Os {
                context: "AssignProcessToJobObject(self)",
                source: std::io::Error::last_os_error(),
            });
        }

        let store = SELF_JOBS.get_or_init(|| Mutex::new(Vec::new()));
        store.lock().unwrap_or_else(|e| e.into_inner()).push(job);

        Ok(SandboxBackend::WindowsJobAppContainer)
    }
}

#[cfg(all(target_os = "windows", not(miri)))]
pub use imp::{
    AppContainerSid, RestrictedTokenHandle, create_restricted_token, ensure_appcontainer_sid,
};
#[cfg(all(target_os = "windows", not(miri)))]
pub(crate) use imp::{JobHandle, confine_current_process, spawn_sandboxed};
