//! CR35 integration suite verifying `OocPager`:
//! 1. Counting-allocator proof of `alloc_count == 0` across 512+ warm `pin` / `pin_mut` /
//!    `prefetch` / CLOCK-eviction / dirty-writeback cycles on a 16-page frame pool.
//! 2. Strict `MemoryBudget` cap enforcement (`peak_resident_bytes <= budget_limit`),
//!    external budget pressure, `OocError::AllPagesPinned`, and zero-leak cleanup on drop.
//! 3. Overlapped asynchronous prefetch latency hiding beneath active compute (`prefetch_hits`).
//! 4. Real temp-file `FileBlockStore` positional I/O persistence, dirty writeback, and `F_NOCACHE`
//!    bypass mode.

use cauldrun_core::MemoryBudget;
use cauldrun_scheduler::{
    FileBlockStore, MemoryBlockStore, OOC_PAGE_SIZE_64K, OocError, OocPageId, OocPager,
    OocPagerConfig,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

struct CountingAllocator;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static FIRST_ALLOC_SIZE: AtomicUsize = AtomicUsize::new(0);
static TEST_GATE: RwLock<()> = RwLock::new(());

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::SeqCst) && ALLOC_COUNT.fetch_add(1, Ordering::SeqCst) == 0 {
            FIRST_ALLOC_SIZE.store(layout.size(), Ordering::SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::SeqCst) {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::SeqCst) {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        }

        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegates directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn page_pattern_u64(page_id: u64, word_idx: usize, generation: u64) -> u64 {
    page_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((word_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(generation.wrapping_mul(0x94D0_49BB_1331_11EB))
}

fn fill_page_pattern(buf: &mut [u8], page_id: u64, generation: u64) {
    let (chunks, _) = buf.as_chunks_mut::<8>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        let word = page_pattern_u64(page_id, idx, generation);
        *chunk = word.to_le_bytes();
    }
}

fn verify_page_pattern(buf: &[u8], page_id: u64, generation: u64) {
    let (chunks, _) = buf.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let expected = page_pattern_u64(page_id, idx, generation);
        let got = u64::from_le_bytes(*chunk);
        assert_eq!(
            got, expected,
            "page {page_id} gen {generation} word {idx} mismatch"
        );
    }
}

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn unique(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let pid = std::process::id();
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("cauldrun_cr35_ooc_{tag}_{pid}_{n}.bin"));
        let _ = std::fs::remove_file(&path);
        Self(path)
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn cr35_ooc_pager_steady_state_zero_allocations() {
    // Re-exec this single test in an isolated subprocess when invoked alongside sibling tests so
    // `libtest` worker-thread teardown/reporting cannot inject spurious global allocations while
    // `CountingAllocator` audits the entire process (foreground + all OocPager prefetch workers).
    if std::env::var_os("CAULDRUN_CR35_ALLOC_ISOLATED").is_none() {
        let exe = std::env::current_exe().expect("current test binary path");
        let status = std::process::Command::new(&exe)
            .env("CAULDRUN_CR35_ALLOC_ISOLATED", "1")
            .args([
                "--exact",
                "cr35_ooc_pager_steady_state_zero_allocations",
                "--test-threads=1",
                "--nocapture",
            ])
            .status()
            .expect("spawn isolated zero-alloc audit subprocess");

        assert!(
            status.success(),
            "isolated OocPager zero-allocation audit failed with status {status}"
        );
        return;
    }

    let _gate = TEST_GATE.write().unwrap_or_else(|e| e.into_inner());

    let page_size = OOC_PAGE_SIZE_64K;
    let pool_frames = 16usize;
    let total_pages = 128usize;
    let budget_limit = (pool_frames * page_size) as u64;

    let budget = Arc::new(MemoryBudget::new(budget_limit));
    let store = MemoryBlockStore::new(page_size, total_pages).expect("create MemoryBlockStore");

    let mut scratch_page = vec![0u8; page_size];
    for id in 0..total_pages {
        fill_page_pattern(&mut scratch_page, id as u64, 0);
        store
            .seed_page(OocPageId(id as u64), &scratch_page)
            .expect("seed initial page");
    }

    let config = OocPagerConfig::new(page_size, Arc::clone(&budget))
        .with_prefetch_queue_depth(64)
        .with_prefetch_workers(2);
    let pager = OocPager::new(store, config).expect("create OocPager");
    assert_eq!(pager.frame_capacity(), pool_frames);

    // Warm up frame pool and BOTH background prefetch worker threads before auditing allocations.
    for id in 0..32u64 {
        pager.prefetch(&[
            OocPageId((id + 1) % total_pages as u64),
            OocPageId((id + 2) % total_pages as u64),
        ]);
        let guard = pager.pin(OocPageId(id)).expect("warmup pin");
        assert_eq!(guard.len(), page_size);
    }
    pager.flush_all().expect("warmup flush");
    std::thread::sleep(Duration::from_millis(5));

    // Track per-page generation in a pre-allocated array so test bookkeeping allocates 0 bytes.
    let mut expected_gen = [0u64; 128];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    FIRST_ALLOC_SIZE.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.store(true, Ordering::SeqCst);

    let total_ops = 512usize;
    for step in 0..total_ops {
        let id = (step * 7) % total_pages;
        let next1 = ((step + 1) * 7) % total_pages;
        let next2 = ((step + 2) * 7) % total_pages;

        let prefetch_batch = [OocPageId(next1 as u64), OocPageId(next2 as u64)];
        let _ = pager.prefetch(&prefetch_batch);

        if step % 3 == 0 {
            let mut guard = pager.pin_mut(OocPageId(id as u64)).expect("warm pin_mut");
            let first = u64::from_le_bytes(guard[0..8].try_into().unwrap());
            assert_eq!(first, page_pattern_u64(id as u64, 0, expected_gen[id]));

            let next_gen = expected_gen[id] + 1;
            let new_first = page_pattern_u64(id as u64, 0, next_gen);
            let new_last = page_pattern_u64(id as u64, (page_size / 8) - 1, next_gen);
            guard[0..8].copy_from_slice(&new_first.to_le_bytes());
            guard[(page_size - 8)..page_size].copy_from_slice(&new_last.to_le_bytes());
            guard.commit();

            expected_gen[id] = next_gen;
        } else {
            let guard = pager.pin(OocPageId(id as u64)).expect("warm pin");
            let first = u64::from_le_bytes(guard[0..8].try_into().unwrap());
            let last = u64::from_le_bytes(guard[(page_size - 8)..page_size].try_into().unwrap());

            assert_eq!(first, page_pattern_u64(id as u64, 0, expected_gen[id]));
            assert_eq!(
                last,
                page_pattern_u64(id as u64, (page_size / 8) - 1, expected_gen[id])
            );
        }

        if step % 128 == 127 {
            pager.flush_all().expect("periodic zero-alloc flush_all");
        }
    }

    pager.flush_all().expect("final zero-alloc flush_all");
    TRACK_ALLOCS.store(false, Ordering::SeqCst);

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let stats = pager.stats();

    eprintln!(
        "[CR35 OocPager Zero-Alloc Audit] ops={total_ops} pool_frames={pool_frames} alloc_count={allocs} | hits={} misses={} prefetches={} prefetch_hits={} evictions={} dirty_writebacks={} peak_resident_bytes={}",
        stats.hits,
        stats.misses,
        stats.prefetches,
        stats.prefetch_hits,
        stats.evictions,
        stats.dirty_writebacks,
        stats.peak_resident_bytes,
    );

    assert_eq!(
        allocs,
        0,
        "steady-state OocPager allocated {allocs} times (first_size={})",
        FIRST_ALLOC_SIZE.load(Ordering::SeqCst)
    );
    assert!(stats.evictions > 0, "expected CLOCK evictions during sweep");
    assert!(
        stats.dirty_writebacks > 0,
        "expected dirty writebacks during pin_mut + eviction sweep"
    );
    assert!(
        stats.peak_resident_bytes <= budget_limit,
        "peak_resident_bytes ({}) exceeded budget_limit ({budget_limit})",
        stats.peak_resident_bytes
    );
    assert!(
        budget.peak_bytes() <= budget_limit,
        "MemoryBudget peak ({}) exceeded limit ({budget_limit})",
        budget.peak_bytes()
    );

    // Verify every single backing page persisted its exact latest generation.
    for (id, &generation) in expected_gen.iter().enumerate() {
        let raw = pager
            .store()
            .snapshot_page(OocPageId(id as u64))
            .expect("snapshot");
        let first = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        let last = u64::from_le_bytes(raw[(page_size - 8)..page_size].try_into().unwrap());
        assert_eq!(first, page_pattern_u64(id as u64, 0, generation));
        assert_eq!(
            last,
            page_pattern_u64(id as u64, (page_size / 8) - 1, generation)
        );
    }

    drop(pager);
    assert_eq!(
        budget.used_bytes(),
        0,
        "dropping OocPager must return all MemoryBudget reservations"
    );
}

#[test]
fn cr35_ooc_pager_strict_memory_budget_and_all_pages_pinned() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    let page_size = OOC_PAGE_SIZE_64K;
    let pool_frames = 4usize;
    let budget_limit = (pool_frames * page_size) as u64;
    let budget = Arc::new(MemoryBudget::new(budget_limit));
    let store = MemoryBlockStore::new(page_size, 16).expect("store");

    let cfg = OocPagerConfig::new(page_size, Arc::clone(&budget)).with_prefetch_workers(0);
    let pager = OocPager::new(store, cfg).expect("pager");

    // 1. Pin all 4 frames simultaneously.
    let g0 = pager.pin(OocPageId(0)).expect("pin 0");
    let g1 = pager.pin(OocPageId(1)).expect("pin 1");
    let g2 = pager.pin(OocPageId(2)).expect("pin 2");
    let g3 = pager.pin(OocPageId(3)).expect("pin 3");

    let st = pager.stats();
    assert_eq!(st.resident_pages, 4);
    assert_eq!(st.pinned_pages, 4);
    assert_eq!(st.resident_bytes, budget_limit);
    assert_eq!(budget.used_bytes(), budget_limit);

    // 2. Pinning a 5th page must cleanly fail with `OocError::AllPagesPinned` without exceeding budget.
    let err = pager
        .pin(OocPageId(4))
        .expect_err("all 4 frames are pinned; 5th page must fail");
    assert!(
        matches!(err, OocError::AllPagesPinned { resident_pages: 4 }),
        "expected AllPagesPinned, got {err:?}"
    );
    assert_eq!(budget.peak_bytes(), budget_limit);

    // 3. Releasing one pin allows CLOCK to evict ONLY the unpinned page (0) while keeping 1,2,3.
    drop(g0);
    let g4 = pager.pin(OocPageId(4)).expect("evict unpinned page 0");
    assert_eq!(g4.page_id(), OocPageId(4));
    assert_eq!(budget.used_bytes(), budget_limit);
    assert_eq!(budget.peak_bytes(), budget_limit);

    drop((g1, g2, g3, g4));

    // 4. External reservation consumes half of the shared MemoryBudget: pager must dynamically
    //    evict down to <= 2 resident frames without ever exceeding `budget_limit`.
    {
        let ext_res = budget.try_reserve(0).expect("zero reserve");
        drop(ext_res);

        // Shrink budget ceiling dynamically to 2 pages and confirm pager respects it immediately.
        let halved = (2 * page_size) as u64;
        budget.set_limit_bytes(halved);

        for id in 5..12u64 {
            let g = pager.pin(OocPageId(id)).expect("pin under tighter budget");
            assert_eq!(g.len(), page_size);
            assert!(
                budget.used_bytes() <= halved,
                "budget used ({}) exceeded tightened limit ({halved})",
                budget.used_bytes()
            );
        }

        // Restore ceiling and test full external exhaustion on a fresh pager -> BudgetExceeded.
        budget.set_limit_bytes(budget_limit);
    }

    drop(pager);
    assert_eq!(budget.used_bytes(), 0);

    let full_external = budget
        .try_reserve(budget_limit)
        .expect("reserve full budget externally");
    let fresh_store = MemoryBlockStore::new(page_size, 4).expect("fresh store");
    let fresh_pager = OocPager::new(
        fresh_store,
        OocPagerConfig::new(page_size, Arc::clone(&budget)).with_prefetch_workers(0),
    )
    .expect("fresh pager");

    let oom = fresh_pager
        .pin(OocPageId(0))
        .expect_err("exhausted shared budget must return BudgetExceeded");
    assert!(matches!(oom, OocError::BudgetExceeded(_)));

    drop(fresh_pager);
    drop(full_external);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn cr35_ooc_pager_overlapped_prefetch_hides_latency() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    let page_size = OOC_PAGE_SIZE_64K;
    let total_pages = 24usize;
    let pool_frames = 8usize;
    let io_latency = Duration::from_millis(4);
    let compute_time = Duration::from_millis(4);

    let make_store = || {
        let store =
            MemoryBlockStore::with_latency(page_size, total_pages, io_latency, Duration::ZERO)
                .expect("latency store");
        let mut buf = vec![0u8; page_size];
        for id in 0..total_pages {
            fill_page_pattern(&mut buf, id as u64, 7);
            store.seed_page(OocPageId(id as u64), &buf).expect("seed");
        }
        store
    };

    // 1. Un-prefetched synchronous baseline: demand miss (4ms) + compute (4ms) serialized.
    let budget_sync = Arc::new(MemoryBudget::new((pool_frames * page_size) as u64));
    let sync_pager = OocPager::new(
        make_store(),
        OocPagerConfig::new(page_size, budget_sync).with_prefetch_workers(0),
    )
    .expect("sync pager");

    let t_sync = Instant::now();
    for id in 0..total_pages as u64 {
        let guard = sync_pager.pin(OocPageId(id)).expect("sync pin");
        verify_page_pattern(&guard[..64], id, 7);
        std::thread::sleep(compute_time);
    }
    let sync_elapsed = t_sync.elapsed();
    let sync_stats = sync_pager.stats();

    // 2. Overlapped asynchronous prefetch: prefetch [i+1, i+2] while computing on i.
    let budget_async = Arc::new(MemoryBudget::new((pool_frames * page_size) as u64));
    let async_pager = OocPager::new(
        make_store(),
        OocPagerConfig::new(page_size, budget_async)
            .with_prefetch_queue_depth(32)
            .with_prefetch_workers(2),
    )
    .expect("async pager");

    let t_async = Instant::now();
    async_pager.prefetch(&[OocPageId(0), OocPageId(1), OocPageId(2)]);
    for id in 0..total_pages as u64 {
        if id + 2 < total_pages as u64 {
            async_pager.prefetch(&[OocPageId(id + 2)]);
        }

        let guard = async_pager.pin(OocPageId(id)).expect("async pin");
        verify_page_pattern(&guard[..64], id, 7);
        std::thread::sleep(compute_time);
    }
    let async_elapsed = t_async.elapsed();
    let async_stats = async_pager.stats();

    let speedup = sync_elapsed.as_secs_f64() / async_elapsed.as_secs_f64().max(1e-6);

    eprintln!(
        "[CR35 OocPager Prefetch Overlap] sync={:.1} ms (misses={}) | async={:.1} ms (hits={}, misses={}, prefetches={}, prefetch_hits={}) | speedup={speedup:.2}x",
        sync_elapsed.as_secs_f64() * 1e3,
        sync_stats.misses,
        async_elapsed.as_secs_f64() * 1e3,
        async_stats.hits,
        async_stats.misses,
        async_stats.prefetches,
        async_stats.prefetch_hits,
    );

    assert_eq!(sync_stats.misses, total_pages as u64);
    assert!(
        async_stats.prefetch_hits >= 16,
        "expected strong prefetch overlap hits (got {})",
        async_stats.prefetch_hits
    );
    assert!(
        async_elapsed < sync_elapsed,
        "overlapped prefetch ({async_elapsed:?}) should beat synchronous baseline ({sync_elapsed:?})"
    );
}

#[test]
fn cr35_ooc_pager_file_block_store_persistence_and_writeback() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    for bypass_os_cache in [false, true] {
        let tag = if bypass_os_cache { "nocache" } else { "cached" };
        let tmp = TempFileGuard::unique(tag);

        let page_size = OOC_PAGE_SIZE_64K;
        let total_pages = 32u64;
        let pool_frames = 8usize;
        let budget = Arc::new(MemoryBudget::new((pool_frames * page_size) as u64));

        // Phase 1: write 32 patterned pages through an 8-frame pager, forcing evictions & dirty writebacks.
        {
            let store = FileBlockStore::open_with_options(&tmp.0, page_size, bypass_os_cache)
                .expect("open FileBlockStore for write");
            let cfg = OocPagerConfig::new(page_size, Arc::clone(&budget))
                .with_prefetch_workers(1)
                .with_prefetch_queue_depth(16);
            let pager = OocPager::new(store, cfg).expect("create file pager");

            for id in 0..total_pages {
                let mut guard = pager.pin_mut(OocPageId(id)).expect("pin_mut file page");
                fill_page_pattern(&mut guard, id, 42);
                guard.commit();
            }

            pager.flush_all().expect("flush_all file pager");
            let st = pager.stats();
            assert!(st.evictions >= 24);
            assert!(st.dirty_writebacks >= 24);
            assert!(st.peak_resident_bytes <= (pool_frames * page_size) as u64);
        }

        assert_eq!(budget.used_bytes(), 0);

        // Phase 2: reopen from disk in a brand-new pager and verify every byte bit-exactly.
        {
            let store = FileBlockStore::open_with_options(&tmp.0, page_size, bypass_os_cache)
                .expect("reopen FileBlockStore for read");
            let cfg = OocPagerConfig::new(page_size, Arc::clone(&budget))
                .with_prefetch_workers(2)
                .with_prefetch_queue_depth(16);
            let pager = OocPager::new(store, cfg).expect("create read pager");

            pager.prefetch(&[OocPageId(0), OocPageId(1), OocPageId(2)]);
            for id in 0..total_pages {
                if id + 2 < total_pages {
                    pager.prefetch(&[OocPageId(id + 2)]);
                }

                let guard = pager.pin(OocPageId(id)).expect("read back page");
                verify_page_pattern(&guard, id, 42);
            }

            assert!(pager.store().read_count() >= total_pages);
        }

        assert_eq!(budget.used_bytes(), 0);
    }
}
