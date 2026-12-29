//! CR23 end-to-end tests covering:
//! 1. Normalized Gear-hash `FastCDC` delta CAS sync on a `32 MiB` structured/binary blob with a
//!    `0.5%` middle edit (both in-place modification and byte-shifting insertion), proving `< 2%`
//!    wire transfer and byte-identical `SHA-256` reconstruction
//! 2. `LocalCas` crash-safe GC pinning preservation for chunked manifests across disk reload
//! 3. `SingleTransferPanelBuffer` / `PanelLease` concurrent receiver-side single-transfer
//!    deduplication and immediate eviction on last expected lease drop

use cauldrun_cluster::{
    BlobDigest, BlobStoreBackend, ClusterError, FastCdcConfig, LocalCas, PanelKey, RetentionPolicy,
    SingleTransferPanelBuffer, chunk_slice, compress_chunk, decompress_chunk, diff_missing_chunks,
    reassemble_from_chunks,
};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

static CR23_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    let id = CR23_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("cauldrun-cr23-{label}-{pid}-{id}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Build a deterministic `32 MiB` structured/binary blob modeling a mixed circuit netlist +
/// binary waveform / parasitic table (high-entropy numeric records + repeating structural frames).
fn build_32mib_structured_binary_blob() -> Vec<u8> {
    const TOTAL_BYTES: usize = 32 * 1024 * 1024;
    let mut buf = Vec::with_capacity(TOTAL_BYTES);
    let mut rng: u64 = 0x517c_c1b7_2722_0a95;
    let mut rec: u32 = 0;

    while buf.len() < TOTAL_BYTES {
        let header = rec.to_le_bytes();
        buf.extend_from_slice(&header);

        // Mix structured tags with deterministic high-entropy f64-like binary payloads so chunks
        // are genuinely distinct across the entire 32 MiB span.
        let tag = [b'W', b'F', b'0' + (rec % 10) as u8, b':'];
        buf.extend_from_slice(&tag);

        for _ in 0..7 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            buf.extend_from_slice(&rng.to_le_bytes());
        }

        rec = rec.wrapping_add(1);
    }

    buf.truncate(TOTAL_BYTES);
    buf
}

#[test]
fn fastcdc_32mib_half_percent_middle_edit_transfers_under_two_percent_with_exact_sha256() {
    let base_blob = build_32mib_structured_binary_blob();
    let base_sha = BlobDigest::compute(&base_blob);

    // Edit 0.5% (160 KiB) directly in the middle of the 32 MiB blob.
    let edit_len = base_blob.len() / 200; // exact 0.5% = 167,772 bytes
    let mid = base_blob.len() / 2;

    let mut edited_inplace = base_blob.clone();
    for (i, slot) in edited_inplace[mid..mid + edit_len].iter_mut().enumerate() {
        *slot ^= 0xA5u8.wrapping_add((i as u8).wrapping_mul(17));
    }
    let edited_sha = BlobDigest::compute(&edited_inplace);
    assert_ne!(base_sha, edited_sha);

    // Also build a byte-shifting insertion (inserts 0.5% new bytes in the middle, shifting the
    // entire trailing 16 MiB!). Fixed-size chunking would transfer ~50%, while FastCDC stays < 2%.
    let mut inserted_blob = Vec::with_capacity(base_blob.len() + edit_len);
    inserted_blob.extend_from_slice(&base_blob[..mid]);
    for i in 0..edit_len {
        inserted_blob.push(((i.wrapping_mul(31) ^ (i >> 5)) & 0xff) as u8);
    }
    inserted_blob.extend_from_slice(&base_blob[mid..]);
    let inserted_sha = BlobDigest::compute(&inserted_blob);

    let cfg = FastCdcConfig::default(); // 16 KiB min / 64 KiB avg / 256 KiB max, NC=2
    let peer_cas = LocalCas::in_memory();
    let local_cas = LocalCas::in_memory();
    let retention = RetentionPolicy::DiskCache { max_ttl: None };

    // Seed both peers with the base 32 MiB artifact.
    let (base_manifest_digest, base_manifest) = peer_cas
        .put_chunked_blob(&base_blob, &cfg, retention)
        .expect("put base chunked blob");
    let initial_sync = local_cas
        .sync_delta_from_peer(&peer_cas, &base_manifest, retention)
        .expect("initial sync");
    assert_eq!(initial_sync.blob_digest, base_sha);
    assert_eq!(initial_sync.manifest_digest, base_manifest_digest);

    // 1. In-place 0.5% edit delta sync.
    let (edit_manifest_digest, edit_manifest) = peer_cas
        .put_chunked_blob(&edited_inplace, &cfg, retention)
        .expect("put edited chunked blob");

    let missing_before = local_cas.missing_chunk_digests(&edit_manifest);
    assert!(!missing_before.is_empty());
    assert!(missing_before.len() < edit_manifest.chunks.len() / 20);

    let delta_inplace = local_cas
        .sync_delta_from_peer(&peer_cas, &edit_manifest, retention)
        .expect("delta sync in-place edit");

    assert_eq!(delta_inplace.blob_digest, edited_sha);
    assert!(
        delta_inplace.transfer_ratio() < 0.02,
        "expected < 2.0% delta transfer for 0.5% in-place edit, got {:.3}% ({} / {} bytes, {}/{} chunks)",
        delta_inplace.transfer_ratio() * 100.0,
        delta_inplace.bytes_transferred,
        delta_inplace.total_logical_bytes,
        delta_inplace.chunks_transferred,
        delta_inplace.total_chunks
    );

    let rebuilt_inplace = local_cas
        .get_chunked_blob(&edit_manifest_digest)
        .expect("reassemble edited blob")
        .expect("edited manifest present");
    assert_eq!(BlobDigest::compute(&rebuilt_inplace), edited_sha);
    assert_eq!(rebuilt_inplace, edited_inplace);

    // 2. Byte-shifting 0.5% insertion delta sync.
    let (ins_manifest_digest, ins_manifest) = peer_cas
        .put_chunked_blob(&inserted_blob, &cfg, retention)
        .expect("put inserted chunked blob");
    let delta_insert = local_cas
        .sync_delta_from_peer(&peer_cas, &ins_manifest, retention)
        .expect("delta sync insertion edit");

    assert_eq!(delta_insert.blob_digest, inserted_sha);
    assert!(
        delta_insert.transfer_ratio() < 0.02,
        "expected < 2.0% delta transfer for 0.5% byte-shifting insertion, got {:.3}% ({} / {} bytes, {}/{} chunks)",
        delta_insert.transfer_ratio() * 100.0,
        delta_insert.bytes_transferred,
        delta_insert.total_logical_bytes,
        delta_insert.chunks_transferred,
        delta_insert.total_chunks
    );

    let rebuilt_insert = local_cas
        .get_chunked_blob(&ins_manifest_digest)
        .expect("reassemble inserted blob")
        .expect("inserted manifest present");
    assert_eq!(BlobDigest::compute(&rebuilt_insert), inserted_sha);
    assert_eq!(rebuilt_insert, inserted_blob);

    eprintln!(
        "[CR23 FastCDC 32 MiB] inplace_edit={:.3}% ({} B, {}/{} chunks) | insert_shift={:.3}% ({} B, {}/{} chunks)",
        delta_inplace.transfer_ratio() * 100.0,
        delta_inplace.bytes_transferred,
        delta_inplace.chunks_transferred,
        delta_inplace.total_chunks,
        delta_insert.transfer_ratio() * 100.0,
        delta_insert.bytes_transferred,
        delta_insert.chunks_transferred,
        delta_insert.total_chunks,
    );
}

#[test]
fn local_cas_gc_preserves_pinned_chunked_blobs_across_disk_restart() {
    let dir = temp_dir("gc-pin");
    let cfg = FastCdcConfig::fine_grained();
    let retention = RetentionPolicy::DiskCache { max_ttl: None };

    let mut payload_pinned = vec![0u8; 256 * 1024];
    for (i, slot) in payload_pinned.iter_mut().enumerate() {
        *slot = ((i.wrapping_mul(17) ^ (i >> 4)) & 0xff) as u8;
    }
    let pinned_sha = BlobDigest::compute(&payload_pinned);

    let mut payload_unpinned = vec![0u8; 256 * 1024];
    for (i, slot) in payload_unpinned.iter_mut().enumerate() {
        *slot = ((i.wrapping_mul(29) ^ (i >> 3) ^ 0x55) & 0xff) as u8;
    }

    let pinned_manifest_digest;
    let unpinned_manifest_digest;

    {
        let cas = LocalCas::with_disk_dir(dir.clone());
        let (m_pin, _) = cas
            .put_chunked_blob(&payload_pinned, &cfg, retention)
            .expect("put pinned");
        let (m_unpin, _) = cas
            .put_chunked_blob(&payload_unpinned, &cfg, retention)
            .expect("put unpinned");

        // Pin ONLY the manifest digest: GC must transitively protect every referenced chunk!
        cas.pin_tag("tapeout-chunked", &[m_pin])
            .expect("pin chunked manifest digest");

        pinned_manifest_digest = m_pin;
        unpinned_manifest_digest = m_unpin;
    }

    // Reopen from disk to prove pins.ledger + manifest inspection survive restart!
    let reopened = LocalCas::with_disk_dir(dir.clone());
    let gc = reopened.gc_all_unpinned().expect("gc all unpinned");

    assert!(gc.blobs_reclaimed > 0);
    assert!(gc.pinned_preserved > 1);
    assert!(!reopened.contains(&unpinned_manifest_digest));

    let rebuilt = reopened
        .get_chunked_blob(&pinned_manifest_digest)
        .expect("reconstruct pinned chunked blob after GC")
        .expect("pinned manifest preserved");
    assert_eq!(BlobDigest::compute(&rebuilt), pinned_sha);
    assert_eq!(rebuilt, payload_pinned);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fastcdc_diff_missing_chunks_and_corruption_detection() {
    let mut data = Vec::with_capacity(128 * 1024);
    for i in 0..4096u32 {
        data.extend_from_slice(format!("M{i:04} d g s b nmos w=1u l=0.18u\n").as_bytes());
    }

    let cfg = FastCdcConfig::fine_grained();
    let manifest = chunk_slice(&data, &cfg).expect("chunk_slice");
    assert!(manifest.chunks.len() >= 4);

    let mut known = HashSet::new();
    known.insert(manifest.chunks[0].stored_digest);
    known.insert(manifest.chunks[1].stored_digest);

    let missing = diff_missing_chunks(&manifest, &known);
    assert!(missing.len() <= manifest.chunks.len() - 2);
    assert!(
        !missing
            .iter()
            .any(|c| c.digest == manifest.chunks[0].digest)
    );

    // Corrupting a single byte in one chunk must fail SHA-256 verification cleanly.
    let err = reassemble_from_chunks(&manifest, |c| {
        let mut bytes = c.slice(&data).expect("chunk slice").to_vec();
        if c.offset == 0 {
            bytes[0] ^= 0xff;
        }
        Ok(bytes)
    });
    assert!(matches!(err, Err(ClusterError::DigestMismatch { .. })));

    // Verify chunk codec roundtrip and malformed input rejection.
    let compressed = compress_chunk(&data[..32 * 1024]);
    assert!(compressed.len() < 16 * 1024);
    assert_eq!(decompress_chunk(&compressed).unwrap(), &data[..32 * 1024]);
    assert!(decompress_chunk(&compressed[..3]).is_err());
}

#[test]
fn single_transfer_panel_buffer_deduplicates_16_consumers_and_isolates_epochs() {
    let buffer = SingleTransferPanelBuffer::with_capacity(32);
    let consumers = 16usize;
    let fetches = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(Barrier::new(consumers));

    let k_epoch1 = PanelKey::new(101, 1);
    let k_epoch2 = PanelKey::new(101, 2);

    let handles: Vec<_> = (0..consumers)
        .map(|tid| {
            let buf = buffer.clone();
            let fetches = Arc::clone(&fetches);
            let start = Arc::clone(&start_barrier);

            thread::spawn(move || {
                start.wait();

                let lease1 = buf
                    .get_or_fetch(k_epoch1, consumers, || -> Result<Vec<u8>, ()> {
                        fetches.fetch_add(1, Ordering::SeqCst);
                        let mut panel = vec![0u8; 64 * 1024];
                        panel[0] = 0x11;
                        panel[65_535] = 0x22;
                        Ok(panel)
                    })
                    .expect("lease epoch 1");

                assert_eq!(lease1[0], 0x11);
                assert_eq!(lease1[65_535], 0x22);
                let ptr1 = lease1.as_ptr() as usize;

                // Epoch 2 for the same panel_id is completely isolated from epoch 1.
                let lease2 = buf
                    .get_or_fetch(k_epoch2, consumers, || -> Result<Vec<u8>, ()> {
                        fetches.fetch_add(1, Ordering::SeqCst);
                        Ok(vec![0x99u8; 16 * 1024])
                    })
                    .expect("lease epoch 2");
                assert_eq!(lease2[0], 0x99);
                let ptr2 = lease2.as_ptr() as usize;

                if tid % 2 == 0 {
                    drop(lease1);
                    drop(lease2);
                } else {
                    drop(lease2);
                    drop(lease1);
                }

                (ptr1, ptr2)
            })
        })
        .collect();

    let results: Vec<(usize, usize)> = handles
        .into_iter()
        .map(|h| h.join().expect("join"))
        .collect();

    // Strictly 2 total transfers (1 for epoch 1, 1 for epoch 2) across 32 total acquisitions!
    assert_eq!(fetches.load(Ordering::SeqCst), 2);
    assert!(results.iter().all(|&(p1, _)| p1 == results[0].0));
    assert!(results.iter().all(|&(_, p2)| p2 == results[0].1));

    // All slots released immediately when the final leases dropped.
    assert_eq!(buffer.resident_panels(), 0);
    assert_eq!(buffer.resident_bytes(), 0);

    let stats = buffer.stats();
    assert_eq!(stats.transfers, 2);
    assert_eq!(stats.evictions, 2);
    assert_eq!(stats.hits, (consumers - 1) as u64 * 2);
    assert_eq!(stats.bytes_transferred, (64 + 16) * 1024);
}
