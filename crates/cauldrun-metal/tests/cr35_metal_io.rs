//! CR35 live Apple Silicon integration test verifying direct NVMe-to-Metal Unified Memory DMA
//! via `MTLIOCommandQueue` (`MetalIoQueue` + `MetalIoFileHandle`) under `MTL_DEBUG_LAYER=1` and
//! graceful `CAULDRUN_DISABLE_METAL=1` degradation.

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalError, MetalIoLoadRange,
    MetalIoPriority, metal_disabled_by_env,
};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn unique(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let pid = std::process::id();
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("cauldrun_cr35_metal_io_{tag}_{pid}_{n}.bin"));
        let _ = std::fs::remove_file(&path);
        Self(path)
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[inline]
fn pattern_f32(index: usize) -> f32 {
    let page = (index / 65_536) as f32;
    let lane = (index % 65_536) as f32;
    page * 100.0 + lane * 0.003_906_25 - 42.5
}

#[test]
fn cr35_metal_io_nvme_to_shared_buffer_and_compute_kernel() {
    let Some(ctx) = MetalContext::global() else {
        if metal_disabled_by_env() {
            eprintln!(
                "[CR35 MetalIO] CAULDRUN_DISABLE_METAL=1 active -> skipping live GPU DMA test"
            );
        }
        return;
    };

    let supported = ctx.supports_io_command_queue();
    assert!(
        supported,
        "Apple Silicon macOS 13+ should support MTLIOCommandQueue (device={})",
        ctx.device_name()
    );

    // 1. Write a 4 MiB patterned f32 waveform/matrix binary file (16 * 256 KiB pages).
    let page_bytes: usize = 256 * 1024;
    let page_count: usize = 16;
    let total_bytes: usize = page_bytes * page_count;
    let total_elems: usize = total_bytes / std::mem::size_of::<f32>();

    let mut host_bytes = vec![0u8; total_bytes];
    let (chunks, _) = host_bytes.as_chunks_mut::<4>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        *chunk = pattern_f32(idx).to_le_bytes();
    }

    let tmp = TempFileGuard::unique("4mib_waveform");
    {
        let mut file = File::create(&tmp.0).expect("create 4 MiB binary test file");
        file.write_all(&host_bytes)
            .expect("write 4 MiB binary test file");
        file.sync_all().expect("sync 4 MiB binary test file");
    }

    let io_queue = ctx
        .create_io_queue(MetalIoPriority::High)
        .expect("create high-priority MetalIoQueue");
    assert_eq!(io_queue.priority(), MetalIoPriority::High);

    let normal_queue = ctx
        .create_io_queue(MetalIoPriority::Normal)
        .expect("create normal-priority MetalIoQueue");
    assert_eq!(normal_queue.priority(), MetalIoPriority::Normal);

    let io_file = ctx
        .open_io_file(&tmp.0)
        .expect("open MetalIoFileHandle for 4 MiB file");
    assert_eq!(io_file.file_len(), total_bytes as u64);
    assert_eq!(io_file.path(), tmp.0.as_path());

    // 2. Direct NVMe -> SharedMetalBuffer full 4 MiB DMA load (zero CPU bounce copies!).
    let mut gpu_in = ctx
        .alloc_shared::<f32>(total_elems)
        .expect("alloc 4 MiB input SharedMetalBuffer");
    let gpu_out = ctx
        .alloc_shared::<f32>(total_elems)
        .expect("alloc 4 MiB output SharedMetalBuffer");

    io_queue
        .load_into_shared_buffer(&io_file, 0, &mut gpu_in, 0, total_bytes)
        .expect("direct NVMe -> SharedMetalBuffer 4 MiB load");

    // Verify 100% bit-exact DMA payload landed in Unified Memory.
    let loaded = gpu_in.as_slice::<f32>(total_elems);
    for (idx, &got) in loaded.iter().enumerate() {
        let expected = pattern_f32(idx);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "4 MiB DMA payload mismatch at f32 index {idx}: got {got} expected {expected}"
        );
    }

    // 3. Run a live Metal compute kernel directly over the DMA-loaded SharedMetalBuffer!
    let msl = r#"
#include <metal_stdlib>
kernel void cr35_io_fma(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        dst[gid] = metal::fma(src[gid], 2.5f, -1.25f);
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cr35_io_fma", msl, "cr35_io_fma")
        .expect("compile cr35_io_fma kernel");

    let count_u32 = total_elems as u32;
    // SAFETY: Distinct `total_elems`-element buffers; exclusive GPU access during sync dispatch.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &gpu_in),
                MetalBufferBinding::new(1, &gpu_out),
            ],
            &[MetalBytesBinding::from_pod(2, &count_u32)],
            total_elems,
            256,
        )
    }
    .expect("dispatch cr35_io_fma over DMA-loaded buffer");

    let computed = gpu_out.as_slice::<f32>(total_elems);
    for (idx, &got) in computed.iter().enumerate() {
        let expected = pattern_f32(idx).mul_add(2.5f32, -1.25f32);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "Metal compute output mismatch at index {idx}: got {got} expected {expected}"
        );
    }

    // 4. Batched multi-range gather load (4 non-contiguous 256 KiB pages in ONE MTLIOCommandBuffer).
    let selected_pages: [usize; 4] = [15, 3, 11, 0];
    let gather_bytes = selected_pages.len() * page_bytes;
    let gather_elems = gather_bytes / std::mem::size_of::<f32>();

    let mut gather_in = ctx
        .alloc_shared::<f32>(gather_elems)
        .expect("alloc 1 MiB gather buffer");
    let gather_out = ctx
        .alloc_shared::<f32>(gather_elems)
        .expect("alloc 1 MiB gather output buffer");

    let ranges: Vec<MetalIoLoadRange> = selected_pages
        .iter()
        .enumerate()
        .map(|(dst_slot, &src_page)| {
            MetalIoLoadRange::new(
                (src_page * page_bytes) as u64,
                dst_slot * page_bytes,
                page_bytes,
            )
        })
        .collect();

    let batch_loaded = io_queue
        .load_ranges_into_shared_buffer(&io_file, &mut gather_in, &ranges)
        .expect("batched 4-range MTLIOCommandBuffer load");
    assert_eq!(batch_loaded, gather_bytes);

    let gather_count_u32 = gather_elems as u32;
    // SAFETY: Distinct `gather_elems`-element buffers; exclusive GPU access during sync dispatch.
    unsafe {
        ctx.dispatch_1d(
            &pipe,
            &[
                MetalBufferBinding::new(0, &gather_in),
                MetalBufferBinding::new(1, &gather_out),
            ],
            &[MetalBytesBinding::from_pod(2, &gather_count_u32)],
            gather_elems,
            256,
        )
    }
    .expect("dispatch cr35_io_fma over multi-range gather buffer");

    let elems_per_page = page_bytes / std::mem::size_of::<f32>();
    let gather_got = gather_out.as_slice::<f32>(gather_elems);
    for (dst_slot, &src_page) in selected_pages.iter().enumerate() {
        for off in 0..elems_per_page {
            let dst_idx = dst_slot * elems_per_page + off;
            let src_idx = src_page * elems_per_page + off;
            let expected = pattern_f32(src_idx).mul_add(2.5f32, -1.25f32);
            assert_eq!(
                gather_got[dst_idx].to_bits(),
                expected.to_bits(),
                "multi-range gather mismatch at dst_slot={dst_slot} src_page={src_page} off={off}"
            );
        }
    }

    // 5. Bounds & error pre-validation (clean Err without tripping MTL_DEBUG_LAYER=1).
    let missing_path = tmp.0.with_extension("nonexistent");
    assert!(matches!(
        ctx.open_io_file(&missing_path),
        Err(MetalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        io_queue.load_into_shared_buffer(&io_file, total_bytes as u64, &mut gather_in, 0, 16),
        Err(MetalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        io_queue.load_into_shared_buffer(&io_file, 0, &mut gather_in, gather_bytes, 16),
        Err(MetalError::InvalidArgument { .. })
    ));
    io_queue
        .load_into_shared_buffer(&io_file, 0, &mut gather_in, 0, 0)
        .expect("zero-byte DMA load must succeed as a no-op");

    let stats = io_queue.stats();
    assert_eq!(stats.commands_submitted, 2);
    assert_eq!(stats.load_ops, 5);
    assert_eq!(stats.bytes_loaded, (total_bytes + gather_bytes) as u64);

    eprintln!(
        "[CR35 MetalIO Live Apple Silicon] device={} supports_io={} commands={} load_ops={} bytes_loaded={} elapsed_us={} avg_bw={:.2} GB/s",
        ctx.device_name(),
        supported,
        stats.commands_submitted,
        stats.load_ops,
        stats.bytes_loaded,
        stats.total_elapsed_us,
        stats.average_bandwidth_gbps(),
    );
}

#[test]
fn cr35_metal_io_respects_disable_metal_env() {
    if metal_disabled_by_env() {
        assert!(MetalContext::global().is_none());
        assert!(!MetalContext::is_available());
    }
}
