use super::abi::{HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, HIP_SUCCESS, HipFunction, HipModule};
use super::symbols::HipSymbols;
use crate::HipError;
use std::ffi::{CString, c_int};
use std::ptr;
use std::sync::Arc;

// ---- RAII Device Module ----

pub(crate) struct RawModule {
    syms: Arc<HipSymbols>,
    device_id: i32,
    raw: HipModule,
}

// SAFETY: Loaded `hipModule_t` code objects are immutable across host threads once loaded.
unsafe impl Send for RawModule {}
unsafe impl Sync for RawModule {}

impl RawModule {
    pub(crate) fn load_hsaco(
        syms: &Arc<HipSymbols>,
        device_id: i32,
        label: &str,
        hsaco: &[u8],
    ) -> Result<Arc<Self>, HipError> {
        syms.ensure_device(device_id)?;
        let mut module: HipModule = ptr::null_mut();
        // SAFETY: `hsaco` is a valid byte buffer containing a compiled HSACO ELF image.
        let rc = unsafe { (syms.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
        if rc != HIP_SUCCESS || module.is_null() {
            return Err(HipError::CompileFailed {
                kernel: label.into(),
                message: format!(
                    "hipModuleLoadData failed: {} (code {rc})",
                    syms.error_string(rc)
                ),
            });
        }
        Ok(Arc::new(Self {
            syms: Arc::clone(syms),
            device_id,
            raw: module,
        }))
    }

    pub(crate) fn get_function(
        self: &Arc<Self>,
        fn_name: &str,
        default_max_threads: u32,
    ) -> Result<RawFunction, HipError> {
        self.syms.ensure_device(self.device_id)?;
        let c_fn = CString::new(fn_name).map_err(|_| HipError::InvalidArgument {
            message: "interior NUL byte in HIP kernel function name".into(),
        })?;
        let mut func: HipFunction = ptr::null_mut();
        // SAFETY: `self.raw` is a valid loaded `hipModule_t` and `c_fn` is NUL-terminated.
        let rc = unsafe { (self.syms.hip_module_get_function)(&mut func, self.raw, c_fn.as_ptr()) };
        if rc != HIP_SUCCESS || func.is_null() {
            return Err(HipError::FunctionNotFound {
                kernel: fn_name.into(),
            });
        }
        let mut max_threads = default_max_threads as usize;
        if let Some(get_attr) = self.syms.hip_func_get_attribute {
            let mut val: c_int = 0;
            // SAFETY: Valid `hipFunction_t` handle and documented attribute constant `0`.
            if unsafe { get_attr(&mut val, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func) }
                == HIP_SUCCESS
                && val > 0
            {
                max_threads = val as usize;
            }
        }
        Ok(RawFunction {
            _module: Arc::clone(self),
            raw: func,
            max_threads_per_block: max_threads,
            launch_lock: std::sync::Mutex::new(()),
        })
    }
}

impl Drop for RawModule {
    fn drop(&mut self) {
        let _ = self.syms.ensure_device(self.device_id);
        // SAFETY: `self.raw` is uniquely owned by this `RawModule` (all `RawFunction`s hold
        // an `Arc<RawModule>` so none can outlive it).
        unsafe {
            let _ = (self.syms.hip_module_unload)(self.raw);
        }
    }
}

pub(crate) struct RawFunction {
    _module: Arc<RawModule>,
    pub(crate) raw: HipFunction,
    pub(crate) max_threads_per_block: usize,
    /// Serializes host-side `hipModuleLaunchKernel` argument packing on the same
    /// `hipFunction_t` handle (ROCm CLR mutates internal kernarg staging state per function
    /// during enqueue); does NOT serialize asynchronous GPU execution across streams.
    pub(crate) launch_lock: std::sync::Mutex<()>,
}

// SAFETY: `hipFunction_t` is an immutable handle kept alive by `_module: Arc<RawModule>`.
unsafe impl Send for RawFunction {}
unsafe impl Sync for RawFunction {}
