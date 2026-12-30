//! Sprint CR31 integration and certification tests for:
//! - [`CodeArena`]: live W^X native machine-code execution, `MemoryBudget` tracking & exhaustion,
//!   concurrent emit/execute, and zero-leak drop accounting.
//! - [`MmapDiskCache`]: multi-thread + multi-process concurrent put/get/evict stress with 0 torn
//!   reads, corruption self-healing, LRU quota caps, and `< 50 µs` warm `mmap` cache hits.
//! - [`ShmPinnedPool`]: 16 KB alignment, counting-allocator `alloc_count == 0` proof across 1,000
//!   write/commit/pin/drop cycles, wraparound-under-pinning protection, and multi-threaded stress.

use cauldrun_core::{HARDWARE_WISDOM_SCHEMA_VERSION, HostFingerprint, Sha256, WisdomStr};
use cauldrun_scheduler::{
    CACHE_NS_GSD1, CACHE_NS_MTL_BINARY_ARCHIVE, CACHE_NS_PV_DAG, CodeArena, CodeArenaConfig,
    JitError, MMAP_CACHE_HEADER_BYTES, MemoryBudget, MmapCacheConfig, MmapCacheError,
    MmapDiskCache, SHM_PINNED_PAGE_ALIGN, ShmPinnedPool, ShmPinnedTicket,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct ThreadCountingAlloc;

static ANY_THREAD_TRACKING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_FIRST_SIZE: Cell<usize> = const { Cell::new(0) };
    static THREAD_FIRST_ALIGN: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: ThreadCountingAlloc = ThreadCountingAlloc;

#[inline]
fn record_thread_alloc(layout: Layout) {
    if !ANY_THREAD_TRACKING.load(Ordering::Relaxed) {
        return;
    }

    let _ = TRACK_THIS_THREAD.try_with(|tracking| {
        if tracking.get() {
            let _ = THREAD_ALLOC_COUNT.try_with(|count| {
                let prev = count.get();
                count.set(prev + 1);
                if prev == 0 {
                    let _ = THREAD_FIRST_SIZE.try_with(|s| s.set(layout.size()));
                    let _ = THREAD_FIRST_ALIGN.try_with(|a| a.set(layout.align()));
                }
            });
        }
    });
}

// SAFETY: Delegates directly to `std::alloc::System` while recording per-thread allocation counts.
unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_thread_alloc(layout);
        // SAFETY: Forwarded directly to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_thread_alloc(layout);
        // SAFETY: Forwarded directly to `System::alloc_zeroed`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_thread_alloc(Layout::from_size_align(new_size, layout.align()).unwrap_or(layout));
        // SAFETY: Forwarded directly to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded directly to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_tag(prefix: &str) -> String {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() % 100_000;
    format!("{prefix}_{pid}_{seq}")
}

fn synthetic_fingerprint(gpu: &str) -> HostFingerprint {
    HostFingerprint {
        schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
        arch: WisdomStr::from_str_truncating(std::env::consts::ARCH),
        cpu_cores: 12,
        fast_cores: 8,
        l1d_bytes: 131_072,
        l2_bytes: 16_777_216,
        l3_slc_bytes: 33_554_432,
        has_sme2: cfg!(target_arch = "aarch64"),
        has_avx512: false,
        gpu_name: WisdomStr::from_str_truncating(gpu),
        gpu_is_uma: cfg!(target_vendor = "apple"),
    }
}

/// Return native `extern "C" fn(i32, i32) -> i32` machine code computing `a + b`.
#[cfg(target_arch = "aarch64")]
fn native_add_i32_code() -> &'static [u8] {
    // `add x0, x0, x1` (0x8B01_0000); `ret` (0xD65F_03C0)
    &[0x00, 0x00, 0x01, 0x8B, 0xC0, 0x03, 0x5F, 0xD6]
}

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
fn native_add_i32_code() -> &'static [u8] {
    // SysV ABI: `lea eax, [rdi + rsi]; ret`
    &[0x8D, 0x04, 0x37, 0xC3]
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
fn native_add_i32_code() -> &'static [u8] {
    // Win64 ABI: `lea eax, [rcx + rdx]; ret`
    &[0x8D, 0x04, 0x11, 0xC3]
}

/// Return native `extern "C" fn(i32, i32) -> i32` machine code computing `a - b`.
#[cfg(target_arch = "aarch64")]
fn native_sub_i32_code() -> &'static [u8] {
    // `sub x0, x0, x1` (0xCB01_0000); `ret` (0xD65F_03C0)
    &[0x00, 0x00, 0x01, 0xCB, 0xC0, 0x03, 0x5F, 0xD6]
}

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
fn native_sub_i32_code() -> &'static [u8] {
    // SysV ABI: `mov eax, edi; sub eax, esi; ret`
    &[0x89, 0xF8, 0x29, 0xF0, 0xC3]
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
fn native_sub_i32_code() -> &'static [u8] {
    // Win64 ABI: `mov eax, ecx; sub eax, edx; ret`
    &[0x89, 0xC8, 0x29, 0xD0, 0xC3]
}

#[test]
fn code_arena_emits_executes_native_code_tracks_memory_budget_and_has_zero_leaks() {
    if !CodeArena::is_supported() {
        assert!(matches!(
            CodeArena::with_defaults(),
            Err(JitError::Unavailable { .. })
        ));
        return;
    }

    let page = cauldrun_scheduler::os_page_size();
    let slab_bytes = (64 * 1024usize).max(page * 2);
    let budget = Arc::new(MemoryBudget::new(slab_bytes as u64));

    let arena =
        CodeArena::new(CodeArenaConfig::new(slab_bytes).with_memory_budget(Arc::clone(&budget)))
            .expect("create CodeArena");
    let tracker = arena.tracker();

    let add_bytes = native_add_i32_code();
    let sub_bytes = native_sub_i32_code();

    let add_alloc = arena
        .allocate_and_seal(add_bytes.len(), 16, |writable| {
            writable.copy_from_slice(add_bytes);
        })
        .expect("allocate and seal add kernel");

    let sub_alloc = arena
        .allocate_and_seal(sub_bytes.len(), 16, |writable| {
            writable.copy_from_slice(sub_bytes);
        })
        .expect("allocate and seal sub kernel");

    assert_eq!(add_alloc.as_ptr().addr() % 16, 0);
    assert_eq!(add_alloc.as_slice(), add_bytes);
    assert_eq!(sub_alloc.as_slice(), sub_bytes);

    // SAFETY: `add_bytes` and `sub_bytes` are valid native `extern "C" fn(i32, i32) -> i32`
    // machine code sequences sealed inside live `CodeAllocation` handles.
    let add_fn: extern "C" fn(i32, i32) -> i32 = unsafe { add_alloc.as_fn() };
    let sub_fn: extern "C" fn(i32, i32) -> i32 = unsafe { sub_alloc.as_fn() };

    let sum = add_fn(19, 23);
    let diff = sub_fn(50, 8);
    assert_eq!(sum, 42);
    assert_eq!(diff, 42);

    eprintln!(
        "[CR31 CodeArena] arch={} add(19, 23)={} sub(50, 8)={} budget_used={}/{} slab_count={}",
        std::env::consts::ARCH,
        sum,
        diff,
        budget.used_bytes(),
        budget.limit_bytes(),
        arena.stats().slab_count
    );

    let stats_live = arena.stats();
    assert_eq!(stats_live.live_allocations, 2);
    assert_eq!(stats_live.active_bytes, add_bytes.len() + sub_bytes.len());
    assert_eq!(stats_live.slab_count, 1);
    assert_eq!(budget.used_bytes(), slab_bytes as u64);

    // Requesting a huge allocation that forces a 2nd slab must hit `MemoryBudgetExceeded`.
    let oversized_err = arena
        .allocate_and_seal(slab_bytes, 16, |buf| buf.fill(0))
        .expect_err("second slab must exceed 1-slab MemoryBudget");
    assert!(matches!(oversized_err, JitError::MemoryBudgetExceeded(_)));
    assert_eq!(budget.used_bytes(), slab_bytes as u64);

    // Concurrent execution across worker threads while another thread emits fresh code.
    let arena_shared = Arc::new(
        CodeArena::new(CodeArenaConfig::new(slab_bytes * 2)).expect("create shared arena"),
    );
    let shared_tracker = arena_shared.tracker();
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let a = Arc::clone(&arena_shared);
            std::thread::spawn(move || {
                for iter in 0..8i32 {
                    let code = a
                        .allocate_and_seal(add_bytes.len(), 16, |w| w.copy_from_slice(add_bytes))
                        .expect("concurrent emit");
                    // SAFETY: Valid `extern "C" fn(i32, i32) -> i32` sealed for `code`'s lifetime.
                    let f: extern "C" fn(i32, i32) -> i32 = unsafe { code.as_fn() };
                    assert_eq!(f(19 + tid, 23 + iter), 42 + tid + iter);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("worker thread joined cleanly");
    }

    drop(arena_shared);
    assert!(shared_tracker.is_clean());

    // Dropping allocations and arena releases 100% of MemoryBudget and leaves zero leaks.
    drop(add_alloc);
    drop(sub_alloc);
    assert_eq!(budget.used_bytes(), 0);
    assert!(tracker.is_clean());

    drop(arena);
    assert!(tracker.is_clean());
    assert_eq!(tracker.stats().total_allocations, 2);
    assert_eq!(tracker.stats().total_deallocations, 2);
    assert_eq!(
        tracker.stats().total_slabs_allocated,
        tracker.stats().total_slabs_freed
    );
}

fn build_tagged_payload(worker_id: u32, seq: u32, payload_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; payload_len];
    out[0..4].copy_from_slice(&0xC0DE_CAFEu32.to_le_bytes());
    out[4..8].copy_from_slice(&worker_id.to_le_bytes());
    out[8..12].copy_from_slice(&seq.to_le_bytes());

    let fill = ((worker_id.wrapping_mul(31) ^ seq.wrapping_mul(17)) & 0xFF) as u8;
    for (idx, byte) in out[12..].iter_mut().enumerate() {
        *byte = fill.wrapping_add((idx & 0xFF) as u8);
    }

    out
}

fn verify_tagged_payload(data: &[u8]) -> bool {
    if data.len() < 12 {
        return false;
    }

    let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    if magic != 0xC0DE_CAFE {
        return false;
    }

    let worker_id = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let seq = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
    let fill = ((worker_id.wrapping_mul(31) ^ seq.wrapping_mul(17)) & 0xFF) as u8;

    data[12..]
        .iter()
        .enumerate()
        .all(|(idx, &b)| b == fill.wrapping_add((idx & 0xFF) as u8))
}

#[test]
fn mmap_disk_cache_multiprocess_stress_corruption_lru_and_warm_hit_latency() {
    // Child worker entry point for real multi-process concurrent put/get/evict stress.
    if let Ok(cache_dir) = std::env::var("CAULDRUN_CR31_CACHE_CHILD_DIR") {
        let worker_id: u32 = std::env::var("CAULDRUN_CR31_CACHE_WORKER_ID")
            .unwrap_or_else(|_| "1".into())
            .parse()
            .expect("worker_id");

        let fp = synthetic_fingerprint("Apple M6 Pro");
        let cache = MmapDiskCache::open(
            MmapCacheConfig::new(PathBuf::from(cache_dir))
                .with_max_entries(12)
                .with_max_bytes(256 * 1024),
        )
        .expect("child open MmapDiskCache");

        for iter in 0..48u32 {
            let key_slot = (iter + worker_id * 3) % 16;
            let key_digest = Sha256::digest(&key_slot.to_le_bytes());
            let payload_len = 1024 + ((iter as usize % 7) * 512);
            let payload = build_tagged_payload(worker_id, iter, payload_len);

            cache
                .put(CACHE_NS_PV_DAG, &fp, key_digest, &payload)
                .expect("child put");

            let read_slot = (iter.wrapping_add(5)) % 16;
            let read_digest = Sha256::digest(&read_slot.to_le_bytes());
            if let Some(entry) = cache
                .get(CACHE_NS_PV_DAG, &fp, read_digest)
                .expect("child get")
            {
                assert!(
                    verify_tagged_payload(entry.as_slice()),
                    "torn or corrupted payload observed in child worker {worker_id}"
                );
            }
        }

        return;
    }

    let root = std::env::temp_dir().join(format!("cauldrun-cr31-cache-{}", unique_tag("it")));
    let _ = fs::remove_dir_all(&root);

    let fp = synthetic_fingerprint("Apple M6 Pro");

    // 1. Multi-process + multi-thread concurrent put/get/evict stress test (0 torn reads).
    let stress_dir = root.join("stress");
    let stress_cache = Arc::new(
        MmapDiskCache::open(
            MmapCacheConfig::new(&stress_dir)
                .with_max_entries(12)
                .with_max_bytes(256 * 1024),
        )
        .expect("open stress cache"),
    );

    let exe = std::env::current_exe().expect("current test exe");
    let mut children = Vec::new();

    for cid in 1..=2u32 {
        let child = Command::new(&exe)
            .env("CAULDRUN_CR31_CACHE_CHILD_DIR", &stress_dir)
            .env("CAULDRUN_CR31_CACHE_WORKER_ID", cid.to_string())
            .args([
                "--exact",
                "mmap_disk_cache_multiprocess_stress_corruption_lru_and_warm_hit_latency",
            ])
            .spawn()
            .expect("spawn cache stress child");
        children.push(child);
    }

    let torn_reads = Arc::new(AtomicUsize::new(0));
    let verified_reads = Arc::new(AtomicUsize::new(0));
    let mut threads = Vec::new();

    for tid in 10..14u32 {
        let c = Arc::clone(&stress_cache);
        let torn = Arc::clone(&torn_reads);
        let verified = Arc::clone(&verified_reads);
        threads.push(std::thread::spawn(move || {
            for iter in 0..48u32 {
                let slot = (iter + tid) % 16;
                let digest = Sha256::digest(&slot.to_le_bytes());
                let payload = build_tagged_payload(tid, iter, 2048 + ((iter as usize % 5) * 256));
                c.put(CACHE_NS_PV_DAG, &fp, digest, &payload)
                    .expect("thread put");

                for probe in 0..4u32 {
                    let r_digest = Sha256::digest(&((slot + probe) % 16).to_le_bytes());
                    if let Some(entry) = c.get(CACHE_NS_PV_DAG, &fp, r_digest).expect("thread get")
                    {
                        if verify_tagged_payload(entry.as_slice()) {
                            verified.fetch_add(1, Ordering::Relaxed);
                        } else {
                            torn.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }));
    }

    for t in threads {
        t.join().expect("cache stress thread joined");
    }

    for mut child in children {
        let status = child.wait().expect("wait cache child");
        assert!(status.success(), "cache stress child exited with {status}");
    }

    assert_eq!(
        torn_reads.load(Ordering::SeqCst),
        0,
        "must have 0 torn reads"
    );
    assert!(verified_reads.load(Ordering::SeqCst) > 0);

    // Final quota invariants hold after multi-process convergence.
    let _ = stress_cache.enforce_quota().expect("enforce final quota");
    let (disk_entries, disk_bytes) = stress_cache.disk_usage();
    assert!(disk_entries <= 12, "disk_entries={disk_entries} > 12");
    assert!(
        disk_bytes <= 256 * 1024,
        "disk_bytes={disk_bytes} > 256 KiB"
    );

    // 2. Corruption self-healing (bit-flip, truncation, bad magic) & EntryTooLarge check.
    let corrupt_dir = root.join("corrupt");
    let corrupt_cache = MmapDiskCache::open(
        MmapCacheConfig::new(&corrupt_dir)
            .with_max_entries(8)
            .with_max_bytes(4096)
            .with_quarantine_corrupt(true),
    )
    .expect("open corrupt cache");

    let k_flip = Sha256::digest(b"flip");
    let k_trunc = Sha256::digest(b"trunc");
    let k_magic = Sha256::digest(b"magic");

    corrupt_cache
        .put(CACHE_NS_GSD1, &fp, k_flip, &[0x5Au8; 512])
        .expect("put flip");
    corrupt_cache
        .put(CACHE_NS_GSD1, &fp, k_trunc, &[0xA5u8; 512])
        .expect("put trunc");
    corrupt_cache
        .put(CACHE_NS_GSD1, &fp, k_magic, &[0x3Cu8; 512])
        .expect("put magic");

    // Reject oversized entry cleanly.
    assert!(matches!(
        corrupt_cache.put(CACHE_NS_GSD1, &fp, Sha256::digest(b"big"), &[0u8; 5000]),
        Err(MmapCacheError::EntryTooLarge { .. })
    ));

    // Inject 3 distinct corruptions on disk.
    let flip_path = corrupt_cache.entry_path(CACHE_NS_GSD1, &fp, k_flip);
    let mut flip_raw = fs::read(&flip_path).unwrap();
    flip_raw[MMAP_CACHE_HEADER_BYTES + 17] ^= 0x01;
    fs::write(&flip_path, &flip_raw).unwrap();

    let trunc_path = corrupt_cache.entry_path(CACHE_NS_GSD1, &fp, k_trunc);
    fs::write(&trunc_path, &flip_raw[..20]).unwrap();

    let magic_path = corrupt_cache.entry_path(CACHE_NS_GSD1, &fp, k_magic);
    let mut magic_raw = fs::read(&magic_path).unwrap();
    magic_raw[0] = b'X';
    fs::write(&magic_path, &magic_raw).unwrap();

    assert!(
        corrupt_cache
            .get(CACHE_NS_GSD1, &fp, k_flip)
            .unwrap()
            .is_none()
    );
    assert!(
        corrupt_cache
            .get(CACHE_NS_GSD1, &fp, k_trunc)
            .unwrap()
            .is_none()
    );
    assert!(
        corrupt_cache
            .get(CACHE_NS_GSD1, &fp, k_magic)
            .unwrap()
            .is_none()
    );
    assert_eq!(corrupt_cache.stats().corrupt_entries, 3);
    assert!(!flip_path.exists() && !trunc_path.exists() && !magic_path.exists());

    let quarantined_count = fs::read_dir(corrupt_dir.join("quarantine"))
        .unwrap()
        .count();
    assert_eq!(quarantined_count, 3);

    // 3. LRU max_bytes & max_entries quota enforcement.
    let lru_dir = root.join("lru");
    let entry_payload = vec![0x77u8; 1024];
    let single_entry_disk = (MMAP_CACHE_HEADER_BYTES + entry_payload.len()) as u64;
    let lru_cache = MmapDiskCache::open(
        MmapCacheConfig::new(&lru_dir)
            .with_max_entries(16)
            .with_max_bytes(single_entry_disk * 3),
    )
    .expect("open lru cache");

    let keys: Vec<[u8; 32]> = (0..5u32)
        .map(|i| Sha256::digest(&i.to_le_bytes()))
        .collect();
    lru_cache
        .put(CACHE_NS_GSD1, &fp, keys[0], &entry_payload)
        .unwrap();
    lru_cache
        .put(CACHE_NS_GSD1, &fp, keys[1], &entry_payload)
        .unwrap();
    lru_cache
        .put(CACHE_NS_GSD1, &fp, keys[2], &entry_payload)
        .unwrap();

    // Access keys[0] so keys[1] becomes LRU.
    assert!(
        lru_cache
            .get(CACHE_NS_GSD1, &fp, keys[0])
            .unwrap()
            .is_some()
    );

    // Put keys[3] -> evicts keys[1], keeps keys[0], keys[2], keys[3].
    lru_cache
        .put(CACHE_NS_GSD1, &fp, keys[3], &entry_payload)
        .unwrap();
    assert!(
        lru_cache
            .get(CACHE_NS_GSD1, &fp, keys[1])
            .unwrap()
            .is_none()
    );
    assert!(
        lru_cache
            .get(CACHE_NS_GSD1, &fp, keys[0])
            .unwrap()
            .is_some()
    );

    let (lru_count, lru_bytes) = lru_cache.disk_usage();
    assert_eq!(lru_count, 3);
    assert!(lru_bytes <= single_entry_disk * 3);

    // 4. Warm mmap cache hit latency certification (< 50 us).
    let warm_dir = root.join("warm");
    let warm_cache = MmapDiskCache::open(MmapCacheConfig::new(&warm_dir)).expect("open warm cache");
    let warm_key = Sha256::digest(b"metal-binary-archive-kernel-v1");
    let warm_payload: Vec<u8> = (0..65_536usize)
        .map(|i| ((i * 13 + 7) & 0xFF) as u8)
        .collect();

    warm_cache
        .put(CACHE_NS_MTL_BINARY_ARCHIVE, &fp, warm_key, &warm_payload)
        .expect("put warm payload");

    // Cold load verifies SHA-256 and establishes verified read-only mmap view.
    let first_hit = warm_cache
        .get(CACHE_NS_MTL_BINARY_ARCHIVE, &fp, warm_key)
        .expect("cold get")
        .expect("cold hit");
    assert!(first_hit.is_mmap_backed());
    assert_eq!(first_hit.as_slice(), warm_payload.as_slice());
    drop(first_hit);

    const SAMPLES: usize = 500;
    let mut latencies_ns = Vec::with_capacity(SAMPLES);

    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        let hit = warm_cache
            .get(CACHE_NS_MTL_BINARY_ARCHIVE, &fp, warm_key)
            .expect("warm get")
            .expect("warm hit");
        let byte0 = std::hint::black_box(hit.as_slice()[0]);
        let byte_last = std::hint::black_box(hit.as_slice()[warm_payload.len() - 1]);
        assert_eq!(byte0, warm_payload[0]);
        assert_eq!(byte_last, warm_payload[warm_payload.len() - 1]);
        drop(hit);
        latencies_ns.push(t0.elapsed().as_nanos() as u64);
    }

    latencies_ns.sort_unstable();
    let median_us = latencies_ns[SAMPLES / 2] as f64 / 1_000.0;
    let p95_us = latencies_ns[(SAMPLES * 95) / 100] as f64 / 1_000.0;
    let mean_us = (latencies_ns.iter().copied().sum::<u64>() as f64) / (SAMPLES as f64) / 1_000.0;

    eprintln!(
        "[CR31 MmapDiskCache] verified_reads={} torn_reads=0 warm_hit median={median_us:.2}us mean={mean_us:.2}us p95={p95_us:.2}us (64 KiB payload)",
        verified_reads.load(Ordering::SeqCst)
    );

    assert!(
        median_us < 50.0,
        "warm mmap cache hit median {median_us:.2} us exceeded 50 us budget"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn shm_pinned_pool_zero_allocations_1000_cycles_wraparound_and_mt_stress() {
    let pool_name = unique_tag("cr31_za");
    let pool = ShmPinnedPool::create(&pool_name, 8, 8192).expect("create ShmPinnedPool");

    // Warm thread-local tracking state and verify our counting allocator detects a real alloc.
    ANY_THREAD_TRACKING.store(true, Ordering::SeqCst);
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    let canary = std::hint::black_box(Box::new(0xDEAD_BEEFu64));
    TRACK_THIS_THREAD.with(|t| t.set(false));
    assert!(
        THREAD_ALLOC_COUNT.with(|c| c.get()) >= 1,
        "counting allocator must detect heap allocations"
    );
    drop(canary);

    // Warm one cycle before enabling zero-alloc measurement.
    {
        let mut wg = pool.try_acquire_write().expect("warm write");
        assert_eq!(wg.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
        wg.as_mut_slice()[..16].fill(0x11);
        let ticket = wg.commit(16);
        let rg = pool.try_pin_read(ticket).expect("warm read");
        assert_eq!(rg.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
        assert_eq!(rg.as_slice(), &[0x11u8; 16]);
    }

    // 1. Counting-allocator proof: alloc_count == 0 across 1,000 write/commit/pin/drop cycles.
    THREAD_FIRST_SIZE.with(|s| s.set(0));
    THREAD_FIRST_ALIGN.with(|a| a.set(0));
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));

    for iter in 0..1_000u32 {
        let len = 64 + ((iter as usize * 37) % 4096);
        let marker = (iter & 0xFF) as u8;

        let mut wg = pool.try_acquire_write().expect("acquire write slot");
        assert_eq!(wg.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
        let dst = wg.as_mut_slice();
        dst[0] = marker;
        dst[len - 1] = marker ^ 0x5A;
        let ticket = wg.commit(len);

        let rg = pool.try_pin_read(ticket).expect("pin committed ticket");
        assert_eq!(rg.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
        let view = rg.as_slice();
        assert_eq!(view.len(), len);
        assert_eq!(view[0], marker);
        assert_eq!(view[len - 1], marker ^ 0x5A);
        drop(rg);

        // Also exercise uncommitted drop rollback on every 10th cycle (must stay 0-alloc).
        if iter.is_multiple_of(10) {
            let abort_guard = pool.try_acquire_write().expect("acquire abort slot");
            drop(abort_guard);
        }
    }

    TRACK_THIS_THREAD.with(|t| t.set(false));
    let alloc_count = THREAD_ALLOC_COUNT.with(|c| c.get());
    let first_size = THREAD_FIRST_SIZE.with(|s| s.get());
    let first_align = THREAD_FIRST_ALIGN.with(|a| a.get());

    eprintln!(
        "[CR31 ShmPinnedPool] 1000 write/commit/pin/drop cycles alloc_count={alloc_count} slot_stride={} align={SHM_PINNED_PAGE_ALIGN}",
        pool.slot_stride()
    );

    assert_eq!(
        alloc_count, 0,
        "unexpected heap allocation inside ShmPinnedPool steady-state loop: first_size={first_size}, first_align={first_align}"
    );

    // 2. Wraparound-under-pinning test: pinned slots are skipped; stale tickets return None.
    let wrap_name = unique_tag("cr31_pw");
    let wrap_pool = ShmPinnedPool::create(&wrap_name, 4, 4096).expect("create 4-slot pool");

    let mut initial_tickets = Vec::new();
    for i in 0..4u8 {
        let mut wg = wrap_pool.try_acquire_write().expect("init slot");
        wg.as_mut_slice()[..32].fill(0xC0 + i);
        initial_tickets.push(wg.commit(32));
    }

    // Pin slots 0 and 2 (simulating two in-flight Metal GPU buffers).
    let pin0 = wrap_pool.try_pin_read(initial_tickets[0]).expect("pin 0");
    let pin2 = wrap_pool.try_pin_read(initial_tickets[2]).expect("pin 2");
    assert_eq!(wrap_pool.pinned_slot_count(), 2);

    // Write 16 times across the 4-slot pool -> must strictly skip slots 0 and 2 every wraparound.
    for cycle in 0..16u8 {
        let mut wg = wrap_pool
            .try_acquire_write()
            .expect("must find unpinned slot");
        assert_ne!(wg.slot_index(), initial_tickets[0].slot_index);
        assert_ne!(wg.slot_index(), initial_tickets[2].slot_index);
        wg.as_mut_slice()[..32].fill(cycle);
        let _ = wg.commit(32);
    }

    // Pinned buffers are untouched; overwritten slots' stale tickets return `None`.
    assert_eq!(pin0.as_slice(), &[0xC0u8; 32]);
    assert_eq!(pin2.as_slice(), &[0xC2u8; 32]);
    assert!(wrap_pool.try_pin_read(initial_tickets[1]).is_none());
    assert!(wrap_pool.try_pin_read(initial_tickets[3]).is_none());

    drop(pin0);
    drop(pin2);
    assert_eq!(wrap_pool.pinned_slot_count(), 0);

    // 3. Multi-threaded producer + concurrent reader stress test across 8 slots.
    let mt_name = unique_tag("cr31_mt");
    let mt_pool = Arc::new(ShmPinnedPool::create(&mt_name, 8, 2048).expect("create MT pool"));
    let mailbox: Arc<Mutex<Vec<ShmPinnedTicket>>> = Arc::new(Mutex::new(Vec::new()));
    let writers_done = Arc::new(AtomicBool::new(false));
    let pinned_verified = Arc::new(AtomicUsize::new(0));
    let stale_rejected = Arc::new(AtomicUsize::new(0));

    let mut writer_handles = Vec::new();
    for wid in 0..2u32 {
        let p = Arc::clone(&mt_pool);
        let mb = Arc::clone(&mailbox);
        writer_handles.push(std::thread::spawn(move || {
            for seq in 0..400u32 {
                let mut wg = loop {
                    if let Some(g) = p.try_acquire_write() {
                        break g;
                    }
                    std::thread::yield_now();
                };

                let payload = build_tagged_payload(wid, seq, 512);
                wg.as_mut_slice()[..512].copy_from_slice(&payload);
                let ticket = wg.commit(512);

                let mut guard = mb.lock().unwrap();
                guard.push(ticket);
            }
        }));
    }

    let mut reader_handles = Vec::new();
    for _ in 0..4 {
        let p = Arc::clone(&mt_pool);
        let mb = Arc::clone(&mailbox);
        let done = Arc::clone(&writers_done);
        let verified = Arc::clone(&pinned_verified);
        let stale = Arc::clone(&stale_rejected);
        reader_handles.push(std::thread::spawn(move || {
            let mut cursor = 0usize;

            loop {
                let next_ticket = {
                    let guard = mb.lock().unwrap();
                    if cursor < guard.len() {
                        let t = guard[cursor];
                        cursor += 1;
                        Some(t)
                    } else {
                        None
                    }
                };

                if let Some(ticket) = next_ticket {
                    if let Some(rg) = p.try_pin_read(ticket) {
                        assert_eq!(rg.as_ptr().addr() % SHM_PINNED_PAGE_ALIGN, 0);
                        assert!(
                            verify_tagged_payload(rg.as_slice()),
                            "pinned slot payload corrupted under concurrent writers!"
                        );
                        verified.fetch_add(1, Ordering::Relaxed);
                        // Hold pin briefly to force writers to skip across wraparound.
                        if cursor.is_multiple_of(17) {
                            std::thread::sleep(Duration::from_micros(50));
                        }
                        drop(rg);
                    } else {
                        stale.fetch_add(1, Ordering::Relaxed);
                    }
                } else if done.load(Ordering::Acquire) {
                    break;
                } else {
                    std::thread::yield_now();
                }
            }
        }));
    }

    for h in writer_handles {
        h.join().expect("writer joined");
    }
    writers_done.store(true, Ordering::Release);

    for h in reader_handles {
        h.join().expect("reader joined");
    }

    assert_eq!(mt_pool.pinned_slot_count(), 0);
    assert!(pinned_verified.load(Ordering::SeqCst) > 0);
    eprintln!(
        "[CR31 ShmPinnedPool MT] verified_pins={} stale_rejected={} final_pinned={}",
        pinned_verified.load(Ordering::SeqCst),
        stale_rejected.load(Ordering::SeqCst),
        mt_pool.pinned_slot_count()
    );
}
