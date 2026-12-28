use super::device::RawDevice;
use super::objc::{
    AutoreleasePool, Class, Id, MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS,
    MTL_PIPELINE_OPTION_NONE, OwnedId, Sel, dispatch_data_create, dispatch_release,
    file_url_for_path, msg_id, nserror_description, nsstring, objc_getClass, objc_msgSend,
    responds_to_selector, sel,
};
use super::resources::{RawLibrary, RawPipeline};
use crate::MetalError;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_ARCHIVE_SEQ: AtomicU64 = AtomicU64::new(0);

impl RawDevice {
    pub(crate) fn compile_library(
        &self,
        kernel_label: &str,
        msl_source: &str,
        fast_math: bool,
    ) -> Result<RawLibrary, MetalError> {
        let _pool = AutoreleasePool::push();
        // SAFETY: `AutoreleasePool` is active on this stack frame.
        let src_ns = unsafe { nsstring(msl_source)? };
        let mut opts_obj: Id = std::ptr::null_mut();

        if !fast_math {
            // SAFETY: Allocates `MTLCompileOptions` and sets `fastMathEnabled = NO` (`0i8`).
            unsafe {
                let opts_cls = objc_getClass(c"MTLCompileOptions".as_ptr());
                if !opts_cls.is_null() {
                    let allocd = msg_id(opts_cls, sel(b"alloc\0"));
                    if !allocd.is_null() {
                        opts_obj = msg_id(allocd, sel(b"init\0"));
                        if !opts_obj.is_null() {
                            let set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                                std::mem::transmute(objc_msgSend as *const ());
                            set_bool(opts_obj, sel(b"setFastMathEnabled:\0"), 0);
                        }
                    }
                }
            }
        }

        let _opts_guard = OwnedId(opts_obj);
        let mut err_obj: Id = std::ptr::null_mut();
        // SAFETY: `-[MTLDevice newLibraryWithSource:options:error:]` takes `(Id, Sel, Id, Id, *mut Id) -> Id`.
        let new_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        let lib = unsafe {
            new_lib(
                self.device,
                sel(b"newLibraryWithSource:options:error:\0"),
                src_ns,
                _opts_guard.as_raw(),
                &mut err_obj,
            )
        };

        if lib.is_null() {
            let message = unsafe { nserror_description(err_obj) };
            return Err(MetalError::CompileFailed {
                kernel: kernel_label.into(),
                message,
            });
        }

        Ok(RawLibrary { raw: lib })
    }

    pub(crate) fn load_library_from_bytes(
        &self,
        kernel_label: &str,
        metallib_bytes: &[u8],
    ) -> Result<RawLibrary, MetalError> {
        if metallib_bytes.is_empty() {
            return Err(MetalError::InvalidArgument {
                message: "metallib byte buffer must not be empty".into(),
            });
        }

        let _pool = AutoreleasePool::push();

        // SAFETY: `dispatch_data_create` with `NULL` queue and `NULL`
        // (`DISPATCH_DATA_DESTRUCTOR_DEFAULT`) copies `metallib_bytes` into a GCD-managed
        // `dispatch_data_t` object, released immediately after `newLibraryWithData:error:`.
        let data = unsafe {
            dispatch_data_create(
                metallib_bytes.as_ptr().cast::<c_void>(),
                metallib_bytes.len(),
                std::ptr::null_mut(),
                std::ptr::null(),
            )
        };
        if data.is_null() {
            return Err(MetalError::CompileFailed {
                kernel: kernel_label.into(),
                message: "dispatch_data_create returned null".into(),
            });
        }

        let mut err_obj: Id = std::ptr::null_mut();
        // SAFETY: `-[MTLDevice newLibraryWithData:error:]` takes `(Id, Sel, *mut c_void, *mut Id) -> Id`.
        let new_lib: unsafe extern "C" fn(Id, Sel, *mut c_void, *mut Id) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        let lib = unsafe {
            new_lib(
                self.device,
                sel(b"newLibraryWithData:error:\0"),
                data,
                &mut err_obj,
            )
        };
        // SAFETY: Releases the GCD `dispatch_data_t` created above.
        unsafe { dispatch_release(data) };

        if lib.is_null() {
            let message = unsafe { nserror_description(err_obj) };
            return Err(MetalError::CompileFailed {
                kernel: kernel_label.into(),
                message,
            });
        }

        Ok(RawLibrary { raw: lib })
    }

    pub(crate) fn create_compute_pipeline(
        &self,
        lib: &RawLibrary,
        fn_name: &str,
    ) -> Result<RawPipeline, MetalError> {
        let _pool = AutoreleasePool::push();
        let func = self.lookup_function(lib, fn_name)?;

        // Prefer `MTLComputePipelineDescriptor` with `supportIndirectCommandBuffers = YES`
        // so compiled pipelines can participate directly in `MTLIndirectCommandBuffer` graphs.
        let pso_desc_cls = unsafe { objc_getClass(c"MTLComputePipelineDescriptor".as_ptr()) };
        let can_use_desc = !pso_desc_cls.is_null()
            && unsafe {
                responds_to_selector(
                    self.device,
                    sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                )
            };

        if can_use_desc {
            let (raw, pso_err) = unsafe {
                let allocd = msg_id(pso_desc_cls, sel(b"alloc\0"));
                let desc = OwnedId(if allocd.is_null() {
                    std::ptr::null_mut()
                } else {
                    msg_id(allocd, sel(b"init\0"))
                });

                if desc.as_raw().is_null() {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                } else {
                    let fn_set_id: unsafe extern "C" fn(Id, Sel, Id) =
                        std::mem::transmute(objc_msgSend as *const ());
                    let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                        std::mem::transmute(objc_msgSend as *const ());
                    let fn_new_pso_desc: unsafe extern "C" fn(
                        Id,
                        Sel,
                        Id,
                        usize,
                        *mut Id,
                        *mut Id,
                    ) -> Id = std::mem::transmute(objc_msgSend as *const ());

                    fn_set_id(desc.as_raw(), sel(b"setComputeFunction:\0"), func.as_raw());
                    let sel_icb = sel(b"setSupportIndirectCommandBuffers:\0");
                    if responds_to_selector(desc.as_raw(), sel_icb) {
                        fn_set_bool(desc.as_raw(), sel_icb, 1);
                    }

                    let mut err: Id = std::ptr::null_mut();
                    let pso = fn_new_pso_desc(
                        self.device,
                        sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                        desc.as_raw(),
                        MTL_PIPELINE_OPTION_NONE,
                        std::ptr::null_mut(),
                        &mut err,
                    );
                    (pso, err)
                }
            };

            if !raw.is_null() {
                return Ok(unsafe { RawPipeline::from_owned_pso(OwnedId(raw)) });
            }

            // If descriptor creation failed on an older GPU, fall through to basic function
            // pipeline creation before returning an error.
            let _ = pso_err;
        }

        let mut pso_err: Id = std::ptr::null_mut();
        // SAFETY: `-[MTLDevice newComputePipelineStateWithFunction:error:]` takes `(Id, Sel, Id, *mut Id) -> Id`.
        let new_pso: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        let raw = unsafe {
            new_pso(
                self.device,
                sel(b"newComputePipelineStateWithFunction:error:\0"),
                func.as_raw(),
                &mut pso_err,
            )
        };
        if raw.is_null() {
            let message = unsafe { nserror_description(pso_err) };
            return Err(MetalError::CompileFailed {
                kernel: fn_name.into(),
                message,
            });
        }

        // SAFETY: `raw` is a newly created `+1` `MTLComputePipelineState`.
        Ok(unsafe { RawPipeline::from_owned_pso(OwnedId(raw)) })
    }

    /// Create compute pipelines for `fn_names` backed by an on-disk `MTLBinaryArchive` at
    /// `archive_path`. Returns `(pipelines, true)` on a verified binary-archive cache hit, or
    /// `(pipelines, false)` when pipelines were compiled and serialized into a fresh archive.
    pub(crate) fn create_compute_pipelines_cached(
        &self,
        lib: &RawLibrary,
        fn_names: &[&str],
        archive_path: &Path,
    ) -> Result<(Vec<RawPipeline>, bool), MetalError> {
        let _pool = AutoreleasePool::push();

        let mut funcs = Vec::with_capacity(fn_names.len());
        for &fn_name in fn_names {
            funcs.push(self.lookup_function(lib, fn_name)?);
        }

        // SAFETY: Probes optional macOS 11+ `MTLBinaryArchive` classes and selectors.
        let (arch_desc_cls, pso_desc_cls, ns_array_cls, supported) = unsafe {
            let arch_desc_cls = objc_getClass(c"MTLBinaryArchiveDescriptor".as_ptr());
            let pso_desc_cls = objc_getClass(c"MTLComputePipelineDescriptor".as_ptr());
            let ns_array_cls = objc_getClass(c"NSArray".as_ptr());
            let has_new_arch =
                responds_to_selector(self.device, sel(b"newBinaryArchiveWithDescriptor:error:\0"));
            let has_new_pso = responds_to_selector(
                self.device,
                sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
            );
            let ok = !arch_desc_cls.is_null()
                && !pso_desc_cls.is_null()
                && !ns_array_cls.is_null()
                && has_new_arch
                && has_new_pso;
            (arch_desc_cls, pso_desc_cls, ns_array_cls, ok)
        };

        if !supported {
            let mut out = Vec::with_capacity(fn_names.len());
            for &fn_name in fn_names {
                out.push(self.create_compute_pipeline(lib, fn_name)?);
            }
            return Ok((out, false));
        }

        // SAFETY: Transmutes `objc_msgSend` for binary-archive and pipeline-descriptor calls.
        let (fn_set_id, fn_new_arch, fn_array_with_obj, fn_new_pso_desc, fn_add_fn, fn_serialize) = unsafe {
            let fn_set_id: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_new_arch: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_array_with_obj: unsafe extern "C" fn(Class, Sel, Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_new_pso_desc: unsafe extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_add_fn: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> i8 =
                std::mem::transmute(objc_msgSend as *const ());
            let fn_serialize: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> i8 =
                std::mem::transmute(objc_msgSend as *const ());

            (
                fn_set_id,
                fn_new_arch,
                fn_array_with_obj,
                fn_new_pso_desc,
                fn_add_fn,
                fn_serialize,
            )
        };

        // 1. Try loading an existing archive and strictly verifying hits via
        //    `MTLPipelineOptionFailOnBinaryArchiveMiss`.
        if archive_path.is_file()
            && let Ok(url) = unsafe { file_url_for_path(archive_path) }
        {
            let loaded_arch = unsafe {
                let allocd = msg_id(arch_desc_cls, sel(b"alloc\0"));
                let desc = OwnedId(if allocd.is_null() {
                    std::ptr::null_mut()
                } else {
                    msg_id(allocd, sel(b"init\0"))
                });

                if !desc.as_raw().is_null() {
                    fn_set_id(desc.as_raw(), sel(b"setUrl:\0"), url);
                    let mut err: Id = std::ptr::null_mut();
                    let arch = fn_new_arch(
                        self.device,
                        sel(b"newBinaryArchiveWithDescriptor:error:\0"),
                        desc.as_raw(),
                        &mut err,
                    );
                    OwnedId(arch)
                } else {
                    OwnedId(std::ptr::null_mut())
                }
            };

            if !loaded_arch.as_raw().is_null() {
                let arch_array = unsafe {
                    fn_array_with_obj(
                        ns_array_cls,
                        sel(b"arrayWithObject:\0"),
                        loaded_arch.as_raw(),
                    )
                };

                if !arch_array.is_null() {
                    let mut hit_pipes = Vec::with_capacity(fn_names.len());
                    let mut all_hit = true;

                    for func in &funcs {
                        let pso_raw = unsafe {
                            let allocd = msg_id(pso_desc_cls, sel(b"alloc\0"));
                            let pso_desc = OwnedId(if allocd.is_null() {
                                std::ptr::null_mut()
                            } else {
                                msg_id(allocd, sel(b"init\0"))
                            });

                            if pso_desc.as_raw().is_null() {
                                std::ptr::null_mut()
                            } else {
                                fn_set_id(
                                    pso_desc.as_raw(),
                                    sel(b"setComputeFunction:\0"),
                                    func.as_raw(),
                                );
                                let sel_icb = sel(b"setSupportIndirectCommandBuffers:\0");
                                if responds_to_selector(pso_desc.as_raw(), sel_icb) {
                                    let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                                        std::mem::transmute(objc_msgSend as *const ());
                                    fn_set_bool(pso_desc.as_raw(), sel_icb, 1);
                                }
                                fn_set_id(
                                    pso_desc.as_raw(),
                                    sel(b"setBinaryArchives:\0"),
                                    arch_array,
                                );
                                let mut pso_err: Id = std::ptr::null_mut();
                                fn_new_pso_desc(
                                    self.device,
                                    sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                                    pso_desc.as_raw(),
                                    MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS,
                                    std::ptr::null_mut(),
                                    &mut pso_err,
                                )
                            }
                        };

                        if pso_raw.is_null() {
                            all_hit = false;
                            break;
                        }

                        hit_pipes.push(unsafe { RawPipeline::from_owned_pso(OwnedId(pso_raw)) });
                    }

                    if all_hit {
                        return Ok((hit_pipes, true));
                    }
                }
            }
        }

        // 2. Cache miss (or stale/corrupt file): compile pipelines and populate a fresh archive.
        let fresh_arch = unsafe {
            let allocd = msg_id(arch_desc_cls, sel(b"alloc\0"));
            let desc = OwnedId(if allocd.is_null() {
                std::ptr::null_mut()
            } else {
                msg_id(allocd, sel(b"init\0"))
            });

            if !desc.as_raw().is_null() {
                let mut err: Id = std::ptr::null_mut();
                let arch = fn_new_arch(
                    self.device,
                    sel(b"newBinaryArchiveWithDescriptor:error:\0"),
                    desc.as_raw(),
                    &mut err,
                );
                OwnedId(arch)
            } else {
                OwnedId(std::ptr::null_mut())
            }
        };

        let mut out = Vec::with_capacity(fn_names.len());
        let mut added_any = false;

        for (&fn_name, func) in fn_names.iter().zip(funcs.iter()) {
            let (pso_raw, pso_err) = unsafe {
                let allocd = msg_id(pso_desc_cls, sel(b"alloc\0"));
                let pso_desc = OwnedId(if allocd.is_null() {
                    std::ptr::null_mut()
                } else {
                    msg_id(allocd, sel(b"init\0"))
                });

                if pso_desc.as_raw().is_null() {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                } else {
                    fn_set_id(
                        pso_desc.as_raw(),
                        sel(b"setComputeFunction:\0"),
                        func.as_raw(),
                    );
                    let sel_icb = sel(b"setSupportIndirectCommandBuffers:\0");
                    if responds_to_selector(pso_desc.as_raw(), sel_icb) {
                        let fn_set_bool: unsafe extern "C" fn(Id, Sel, i8) =
                            std::mem::transmute(objc_msgSend as *const ());
                        fn_set_bool(pso_desc.as_raw(), sel_icb, 1);
                    }

                    if !fresh_arch.as_raw().is_null() {
                        let mut add_err: Id = std::ptr::null_mut();
                        let added = fn_add_fn(
                            fresh_arch.as_raw(),
                            sel(b"addComputePipelineFunctionsWithDescriptor:error:\0"),
                            pso_desc.as_raw(),
                            &mut add_err,
                        );
                        if added != 0 {
                            added_any = true;
                        }
                    }

                    let mut pso_err: Id = std::ptr::null_mut();
                    let pso = fn_new_pso_desc(
                        self.device,
                        sel(b"newComputePipelineStateWithDescriptor:options:reflection:error:\0"),
                        pso_desc.as_raw(),
                        MTL_PIPELINE_OPTION_NONE,
                        std::ptr::null_mut(),
                        &mut pso_err,
                    );
                    (pso, pso_err)
                }
            };

            if pso_raw.is_null() {
                let message = unsafe { nserror_description(pso_err) };
                return Err(MetalError::CompileFailed {
                    kernel: fn_name.into(),
                    message,
                });
            }

            out.push(unsafe { RawPipeline::from_owned_pso(OwnedId(pso_raw)) });
        }

        // Best-effort atomic serialization into `archive_path` (temp file + rename).
        if added_any
            && !fresh_arch.as_raw().is_null()
            && let Some(parent) = archive_path.parent()
            && std::fs::create_dir_all(parent).is_ok()
        {
            let seq = TMP_ARCHIVE_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(
                ".{}.tmp.{}.{seq}",
                archive_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("archive"),
                std::process::id(),
            );
            let tmp_path = parent.join(tmp_name);

            if let Ok(tmp_url) = unsafe { file_url_for_path(&tmp_path) } {
                let mut ser_err: Id = std::ptr::null_mut();
                let ok = unsafe {
                    fn_serialize(
                        fresh_arch.as_raw(),
                        sel(b"serializeToURL:error:\0"),
                        tmp_url,
                        &mut ser_err,
                    ) != 0
                };

                if ok {
                    if std::fs::rename(&tmp_path, archive_path).is_err() {
                        let _ = std::fs::remove_file(&tmp_path);
                    }
                } else {
                    let _ = std::fs::remove_file(&tmp_path);
                }
            }
        }

        Ok((out, false))
    }

    fn lookup_function(&self, lib: &RawLibrary, fn_name: &str) -> Result<OwnedId, MetalError> {
        // SAFETY: Caller holds an active `AutoreleasePool`.
        let fn_ns = unsafe { nsstring(fn_name)? };
        // SAFETY: `-[MTLLibrary newFunctionWithName:]` takes `(Id, Sel, Id) -> Id`.
        let new_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        let func = unsafe { new_fn(lib.raw, sel(b"newFunctionWithName:\0"), fn_ns) };
        if func.is_null() {
            return Err(MetalError::FunctionNotFound {
                kernel: fn_name.into(),
            });
        }

        Ok(OwnedId(func))
    }
}
