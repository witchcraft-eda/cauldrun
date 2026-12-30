//! Safe in-process registry shared-memory backend for Miri and non-Unix/Windows targets.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_core::shm::ShmError;

struct MiriBacking {
    buf: std::cell::UnsafeCell<Vec<u128>>,
    byte_len: usize,
    align: usize,
}

// SAFETY: Synchronized via `ShmRingHeader` atomics identically to OS shared memory.
unsafe impl Send for MiriBacking {}
// SAFETY: Synchronized via `ShmRingHeader` atomics identically to OS shared memory.
unsafe impl Sync for MiriBacking {}

static MIRI_SHM_REGISTRY: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<MiriBacking>>>,
> = std::sync::OnceLock::new();

pub(super) struct PlatformShm {
    backing: std::sync::Arc<MiriBacking>,
    unlink_name: Option<String>,
}

impl PlatformShm {
    pub(super) fn open_or_create(
        clean_name: &str,
        byte_len: usize,
        unlink_on_drop: bool,
    ) -> Result<Self, ShmError> {
        let reg = MIRI_SHM_REGISTRY.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(clean_name) {
            if existing.byte_len < byte_len {
                return Err(ShmError::OsError {
                    message: "SHM segment smaller than requested size".into(),
                });
            }
            return Ok(Self {
                backing: std::sync::Arc::clone(existing),
                unlink_name: unlink_on_drop.then(|| clean_name.to_owned()),
            });
        }

        let words = byte_len.div_ceil(16) + 8;
        let backing = std::sync::Arc::new(MiriBacking {
            buf: std::cell::UnsafeCell::new(vec![0u128; words]),
            byte_len,
            align: 64,
        });
        guard.insert(clean_name.to_owned(), std::sync::Arc::clone(&backing));

        Ok(Self {
            backing,
            unlink_name: unlink_on_drop.then(|| clean_name.to_owned()),
        })
    }

    pub(super) fn create(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        Self::create_aligned(clean_name, byte_len, 64)
    }

    pub(super) fn create_aligned(
        clean_name: &str,
        byte_len: usize,
        align: usize,
    ) -> Result<Self, ShmError> {
        let reg = MIRI_SHM_REGISTRY.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(clean_name) {
            return Err(ShmError::OsError {
                message: format!("SHM segment `{clean_name}` already exists"),
            });
        }

        let eff_align = align.max(64);
        // Allocate with extra slack to guarantee `eff_align`-byte alignment inside the Vec.
        let words = byte_len.saturating_add(eff_align).div_ceil(16) + 8;
        let backing = std::sync::Arc::new(MiriBacking {
            buf: std::cell::UnsafeCell::new(vec![0u128; words]),
            byte_len,
            align: eff_align,
        });
        guard.insert(clean_name.to_owned(), std::sync::Arc::clone(&backing));

        Ok(Self {
            backing,
            unlink_name: Some(clean_name.to_owned()),
        })
    }

    pub(super) fn open_aligned(
        clean_name: &str,
        byte_len: usize,
        _align: usize,
    ) -> Result<Self, ShmError> {
        Self::open(clean_name, byte_len)
    }

    pub(super) fn open(clean_name: &str, byte_len: usize) -> Result<Self, ShmError> {
        let reg = MIRI_SHM_REGISTRY.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        let Some(backing) = guard.get(clean_name) else {
            return Err(ShmError::OsError {
                message: format!("SHM segment `{clean_name}` not found"),
            });
        };
        if backing.byte_len < byte_len {
            return Err(ShmError::OsError {
                message: "SHM segment smaller than requested size".into(),
            });
        }

        Ok(Self {
            backing: std::sync::Arc::clone(backing),
            unlink_name: None,
        })
    }

    #[inline]
    fn aligned_ptr(&self) -> *mut u8 {
        // SAFETY: `MiriBacking` allocates `align` extra bytes so rounding up to `self.backing.align`
        // leaves at least `byte_len` valid bytes within the same allocation provenance.
        let base = unsafe { (*self.backing.buf.get()).as_mut_ptr().cast::<u8>() };
        let offset = base.align_offset(self.backing.align);
        unsafe { base.add(offset) }
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *const u8 {
        self.aligned_ptr()
    }

    #[inline]
    pub(super) fn as_mut_ptr(&self) -> *mut u8 {
        self.aligned_ptr()
    }

    #[inline]
    pub(super) const fn uses_huge_pages(&self) -> bool {
        false
    }
}

impl Drop for PlatformShm {
    fn drop(&mut self) {
        if let Some(ref name) = self.unlink_name
            && let Some(reg) = MIRI_SHM_REGISTRY.get()
        {
            let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(name);
        }
    }
}
