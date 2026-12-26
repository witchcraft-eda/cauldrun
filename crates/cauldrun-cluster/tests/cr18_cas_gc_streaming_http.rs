//! CR18 end-to-end tests covering:
//! 1. Constant-memory streaming `put_reader` / `get_writer` and chunked `ChaCha20-Poly1305`
//!    `put_encrypted_reader` / `get_decrypted_writer` over multi-megabyte streams
//! 2. Crash-resilient `ResumableUpload` resuming from persisted partial byte offset
//! 3. Crash-safe `pins.ledger` named retention tags + bounded-disk LRU mark-and-sweep GC
//!    (`gc_unreferenced`) under concurrent reads/writes
//! 4. End-to-end loopback HTTP/1.1 mock S3/MinIO object store (`HttpPresignedCas`) proving
//!    object storage stores ONLY authenticated ciphertext

use cauldrun_cluster::{
    BlobDigest, BlobStoreBackend, ClusterError, EnvelopeKey, LocalCas, RetentionPolicy,
};
use cauldrun_core::hash::Sha256;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_cas_dir(label: &str) -> PathBuf {
    let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("cauldrun-cr18-{label}-{pid}-{id}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp cas dir");
    dir
}

/// Deterministic streaming generator emitting `total_bytes` without ever allocating the full
/// stream in RAM (models multi-gigabyte waveform pyramids / DSPF parasitic files).
struct PatternStreamReader {
    remaining: u64,
    offset: u64,
}

impl PatternStreamReader {
    fn new(total_bytes: u64) -> Self {
        Self {
            remaining: total_bytes,
            offset: 0,
        }
    }
}

impl Read for PatternStreamReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }

        let n = (buf.len() as u64).min(self.remaining) as usize;
        for (i, slot) in buf[..n].iter_mut().enumerate() {
            let pos = self.offset + i as u64;
            *slot = ((pos.wrapping_mul(131) ^ (pos >> 8) ^ 0x5A) & 0xff) as u8;
        }

        self.offset += n as u64;
        self.remaining -= n as u64;
        Ok(n)
    }
}

/// Streaming sink computing SHA-256 and byte count without retaining data in RAM.
struct HashingSink {
    hasher: Sha256,
    bytes: u64,
}

impl HashingSink {
    fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    fn finish(self) -> (BlobDigest, u64) {
        (BlobDigest::from_bytes(self.hasher.finalize()), self.bytes)
    }
}

impl Write for HashingSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.hasher.update(buf);
        self.bytes = self.bytes.saturating_add(buf.len() as u64);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn streaming_plain_and_encrypted_cas_roundtrip_multi_megabyte_artifacts_without_ram_buffering() {
    let dir = temp_cas_dir("streaming");
    let cas = LocalCas::with_disk_dir(dir.clone());
    let stream_size: u64 = 16 * 1024 * 1024 + 13_371; // 16+ MiB unaligned size

    // 1. Plaintext streaming ingest + streaming verified readback.
    let mut src = PatternStreamReader::new(stream_size);
    let (digest, written) = cas
        .put_reader(&mut src, RetentionPolicy::DiskCache { max_ttl: None })
        .expect("stream ingest 16 MiB");
    assert_eq!(written, stream_size);
    // Persistent disk streaming never loads the full blob into in-memory HashMap!
    assert_eq!(cas.persistent_stats().total_bytes, 0);

    let mut sink = HashingSink::new();
    let streamed_out = cas
        .get_writer(&digest, &mut sink)
        .expect("stream readback")
        .expect("blob exists");
    let (read_digest, read_bytes) = sink.finish();
    assert_eq!(streamed_out, stream_size);
    assert_eq!(read_bytes, stream_size);
    assert_eq!(read_digest, digest);

    // 2. Streaming chunked ChaCha20-Poly1305 AEAD encryption & decryption.
    let dek = EnvelopeKey::generate().expect("gen DEK");
    let kek = EnvelopeKey::generate().expect("gen KEK");
    let wrong_kek = EnvelopeKey::generate().expect("gen wrong KEK");

    let mut enc_src = PatternStreamReader::new(3 * 1024 * 1024 + 777);
    let (ct_digest, pt_digest, pt_bytes) = cas
        .put_encrypted_reader(
            &mut enc_src,
            b"waveform-pyramid-aad",
            &dek,
            [0x33u8; 12],
            &[("personal", &kek)],
            RetentionPolicy::DiskCache { max_ttl: None },
        )
        .expect("stream encrypt");
    assert_eq!(pt_bytes, 3 * 1024 * 1024 + 777);
    assert_ne!(ct_digest, pt_digest);

    let mut dec_sink = HashingSink::new();
    let (dec_digest, dec_bytes) = cas
        .get_decrypted_writer(&ct_digest, "personal", &kek, &mut dec_sink)
        .expect("stream decrypt");
    let (sink_digest, sink_bytes) = dec_sink.finish();
    assert_eq!(dec_bytes, pt_bytes);
    assert_eq!(sink_bytes, pt_bytes);
    assert_eq!(dec_digest, pt_digest);
    assert_eq!(sink_digest, pt_digest);

    // Unauthorized zone & wrong KEK fail cleanly.
    let mut dummy = HashingSink::new();
    assert!(matches!(
        cas.get_decrypted_writer(&ct_digest, "untrusted", &wrong_kek, &mut dummy),
        Err(ClusterError::UnauthorizedTrustZone { .. })
    ));
    assert!(matches!(
        cas.get_decrypted_writer(&ct_digest, "personal", &wrong_kek, &mut dummy),
        Err(ClusterError::EnvelopeAuthFailed)
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resumable_upload_recovers_from_interrupted_transfer_and_verifies_sha256() {
    let dir = temp_cas_dir("resumable");
    let cas = LocalCas::with_disk_dir(dir.clone());

    let full_payload: Vec<u8> = (0..1_500_000usize)
        .map(|i| ((i * 37 + 11) & 0xff) as u8)
        .collect();
    let expected = BlobDigest::compute(&full_payload);

    // Phase 1: Upload first 600 KB, then drop upload handle simulating Wi-Fi disconnect.
    {
        let mut up = cas
            .begin_resumable_upload("dspf-netlist-run7", Some(expected))
            .expect("begin upload");
        assert_eq!(up.committed_bytes(), 0);
        let pos = up.append_chunk(0, &full_payload[..600_000]).unwrap();
        assert_eq!(pos, 600_000);
        // Out-of-order offset is rejected cleanly.
        assert!(up.append_chunk(0, b"dup").is_err());
    }

    // Phase 2: Re-open same upload_id, automatically resume from 600_000, upload rest, finish.
    let mut resumed = cas
        .begin_resumable_upload("dspf-netlist-run7", Some(expected))
        .expect("resume upload");
    assert_eq!(resumed.committed_bytes(), 600_000);
    let end_pos = resumed
        .append_chunk(600_000, &full_payload[600_000..])
        .unwrap();
    assert_eq!(end_pos, full_payload.len() as u64);

    let (final_digest, total_len) = resumed.finish().expect("finish resumable upload");
    assert_eq!(final_digest, expected);
    assert_eq!(total_len, full_payload.len() as u64);
    assert!(cas.contains(&expected));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn crash_safe_pin_ledger_and_lru_gc_preserve_pinned_tags_under_concurrency() {
    let dir = temp_cas_dir("gc-pins");

    let (d_pinned, d_old, d_recent) = {
        let cas = LocalCas::with_disk_dir_and_quota(dir.clone(), 120 * 1024);

        let d_pinned = cas.put_with_retention(
            vec![0xAAu8; 64 * 1024],
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        let d_old = cas.put_with_retention(
            vec![0xBBu8; 64 * 1024],
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        let d_recent = cas.put_with_retention(
            vec![0xCCu8; 40 * 1024],
            RetentionPolicy::DiskCache { max_ttl: None },
        );

        cas.pin_tag("tapeout-rev1", &[d_pinned])
            .expect("persist pin tag");
        assert!(cas.is_pinned(&d_pinned));

        // Touch `d_recent` so `d_old` is strictly older in LRU order.
        let _ = cas.get_plain(&d_recent);

        let report = cas
            .gc_unreferenced()
            .expect("run LRU GC under 120 KiB quota");
        assert_eq!(report.blobs_reclaimed, 1);
        assert_eq!(report.bytes_reclaimed, 64 * 1024);
        assert_eq!(report.pinned_preserved, 1);
        assert!(report.remaining_bytes <= 120 * 1024);

        assert!(cas.contains(&d_pinned));
        assert!(cas.contains(&d_recent));
        assert!(!cas.contains(&d_old));

        (d_pinned, d_old, d_recent)
    };

    // Simulate process restart: reopen disk directory and verify `pins.ledger` survived!
    let reopened = Arc::new(LocalCas::with_disk_dir(dir.clone()));
    assert!(reopened.is_pinned(&d_pinned));
    assert!(reopened.pinned_tags().contains_key("tapeout-rev1"));
    assert!(!reopened.contains(&d_old));

    // Concurrent reads/writes alongside repeated GC must NEVER reclaim pinned blobs.
    let mut handles = Vec::new();
    for tid in 0..4u8 {
        let cas_c = Arc::clone(&reopened);
        handles.push(thread::spawn(move || {
            for iter in 0..16u8 {
                let b = vec![tid.wrapping_add(iter); 4096];
                let _ = cas_c.put_with_retention(b, RetentionPolicy::DiskCache { max_ttl: None });
                assert!(cas_c.get_plain(&d_pinned).is_some());
                let _ = cas_c.gc_all_unpinned();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert!(reopened.contains(&d_pinned));
    assert!(!reopened.contains(&d_recent));

    // Unpinning `tapeout-rev1` allows GC to reclaim it cleanly.
    assert!(reopened.unpin_tag("tapeout-rev1").unwrap());
    let final_gc = reopened.gc_all_unpinned().unwrap();
    assert!(final_gc.blobs_reclaimed >= 1);
    assert!(!reopened.contains(&d_pinned));

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "http-cas")]
#[test]
fn http_presigned_cas_stores_only_authenticated_ciphertext_on_mock_object_store() {
    use cauldrun_cluster::{HttpPresignedCas, StaticPrefixUrlProvider};
    use std::collections::HashMap;
    use std::io::ErrorKind;
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let bucket: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock S3/MinIO server");
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let srv_stop = Arc::clone(&stop);
    let srv_bucket = Arc::clone(&bucket);

    let srv_thread = thread::spawn(move || {
        while !srv_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));

                    let mut req_buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let mut header_end = None;

                    while header_end.is_none() {
                        match stream.read(&mut tmp) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                req_buf.extend_from_slice(&tmp[..n]);
                                header_end = req_buf.windows(4).position(|w| w == b"\r\n\r\n");
                            }
                        }
                    }

                    let Some(end) = header_end else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&req_buf[..end]).into_owned();
                    let mut lines = head.split("\r\n");
                    let req_line = lines.next().unwrap_or("");
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("/");
                    let key = path.split('?').next().unwrap_or(path).to_owned();

                    let mut content_len = 0usize;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }

                    let mut body = req_buf[end + 4..].to_vec();
                    while body.len() < content_len {
                        match stream.read(&mut tmp) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => body.extend_from_slice(&tmp[..n]),
                        }
                    }
                    body.truncate(content_len);

                    match method {
                        "PUT" => {
                            srv_bucket.lock().unwrap().insert(key, body);
                            let _ = stream.write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                        "HEAD" => {
                            let found = srv_bucket.lock().unwrap().get(&key).map(Vec::len);
                            if let Some(len) = found {
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            } else {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                            }
                        }
                        "GET" => {
                            let found = srv_bucket.lock().unwrap().get(&key).cloned();
                            if let Some(data) = found {
                                let head = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    data.len()
                                );
                                let _ = stream.write_all(head.as_bytes());
                                let _ = stream.write_all(&data);
                            } else {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                            }
                        }
                        "DELETE" => {
                            let existed = srv_bucket.lock().unwrap().remove(&key).is_some();
                            if existed {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n",
                                );
                            } else {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                            }
                        }
                        _ => {
                            let _ = stream.write_all(
                                b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                    }
                    let _ = stream.flush();
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
    });

    let provider =
        StaticPrefixUrlProvider::new(format!("http://{addr}/cauldrun-cas")).with_query("sig=mock");
    let http_cas = HttpPresignedCas::new(provider).with_timeout(Duration::from_secs(5));

    let secret_pdk = b"SUPER-SECRET-3NM-FOUNDRY-BSIMCMG-PARAMETERS";
    let dek = EnvelopeKey::generate().expect("gen DEK");
    let kek = EnvelopeKey::generate().expect("gen KEK");

    let (env_digest, pt_digest) = http_cas
        .put_encrypted(
            secret_pdk,
            b"bucket=r2-encrypted",
            &dek,
            [9u8; 12],
            &[("vpc-kms", &kek)],
        )
        .expect("upload encrypted envelope to mock HTTP CAS");

    assert_ne!(env_digest, pt_digest);
    assert!(http_cas.contains(&env_digest));
    assert!(http_cas.missing(&[env_digest]).is_empty());

    // Inspect raw bytes stored in the mock S3/MinIO bucket: plaintext MUST NOT appear!
    {
        let map = bucket.lock().unwrap();
        let stored_key = format!("/cauldrun-cas/{}", env_digest.to_hex());
        let stored_bytes = map.get(&stored_key).expect("object present in mock bucket");
        assert!(
            !stored_bytes.windows(7).any(|w| w == b"FOUNDRY"),
            "object storage must NEVER see plaintext!"
        );
    }

    // Download and decrypt via HttpPresignedCas.
    let recovered = http_cas
        .get_decrypted(&env_digest, "vpc-kms", &kek)
        .expect("decrypt from HTTP CAS");
    assert_eq!(recovered.as_slice(), secret_pdk);

    // Tampering with stored object bytes on the untrusted object store is caught immediately!
    {
        let mut map = bucket.lock().unwrap();
        let stored_key = format!("/cauldrun-cas/{}", env_digest.to_hex());
        let entry = map.get_mut(&stored_key).unwrap();
        let last = entry.len() - 1;
        entry[last] ^= 0xFF;
    }
    assert!(matches!(
        http_cas.get(&env_digest),
        Err(ClusterError::DigestMismatch { .. })
    ));

    // Delete cleanly.
    assert!(http_cas.delete(&env_digest).expect("delete object"));
    assert!(!http_cas.contains(&env_digest));
    assert_eq!(http_cas.get(&env_digest).unwrap(), None);

    stop.store(true, Ordering::Release);
    srv_thread.join().unwrap();
}
