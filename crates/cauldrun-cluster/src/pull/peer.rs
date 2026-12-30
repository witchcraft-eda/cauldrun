use super::TLS_POLL_TIMEOUT;
use crate::policy::AttestedClaims;
use crate::protocol::{FrameReader, WireMessage, write_frame, write_put_blob_frame};
use crate::tls::extract_claims_from_cert_der;
use crate::{BlobDigest, ClusterError, WorkerCapabilities};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{ErrorKind, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PUT_BLOB_MAX_IN_FLIGHT_FRAMES: usize = 16;
const PUT_BLOB_MAX_IN_FLIGHT_BYTES: usize = 4 * 1024 * 1024;

pub(super) struct TlsPeerIo {
    stream: StreamOwned<ServerConnection, TcpStream>,
    reader: FrameReader,
}

impl TlsPeerIo {
    pub(super) fn write_msg(&mut self, msg: &WireMessage) -> Result<(), ClusterError> {
        write_frame(&mut self.stream, msg)
    }

    fn write_put_blob_borrowed(
        &mut self,
        digest: BlobDigest,
        data: &[u8],
        flush: bool,
    ) -> Result<(), ClusterError> {
        write_put_blob_frame(&mut self.stream, digest, data, flush)
    }

    fn flush(&mut self) -> Result<(), ClusterError> {
        self.stream.flush()?;
        Ok(())
    }

    pub(super) fn poll_msg(&mut self) -> Result<Option<WireMessage>, ClusterError> {
        self.reader.poll_read_frame(&mut self.stream)
    }

    fn read_msg_blocking(&mut self, timeout: Duration) -> Result<WireMessage, ClusterError> {
        let deadline = Instant::now() + timeout;

        loop {
            if let Some(msg) = self.poll_msg()? {
                return Ok(msg);
            }

            if Instant::now() >= deadline {
                return Err(ClusterError::Io(std::io::Error::new(
                    ErrorKind::TimedOut,
                    "timed out waiting for pull worker frame",
                )));
            }
        }
    }
}

enum PendingCancel {
    Job(u64),
    Chunk(u64, u64),
}

pub(super) struct RegisteredPullPeer {
    pub(super) cert_serial: Vec<u8>,
    pub(super) claims: AttestedClaims,
    pub(super) capabilities: WorkerCapabilities,
    pub(super) io: Mutex<TlsPeerIo>,
    pending_cancels: Mutex<Vec<PendingCancel>>,
    synced_blobs: Mutex<HashSet<BlobDigest>>,
    pub(super) alive: AtomicBool,
}

impl RegisteredPullPeer {
    pub(super) fn request_cancel(&self, job_id: u64) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }

        if let Ok(mut pending) = self.pending_cancels.lock() {
            pending.push(PendingCancel::Job(job_id));
        }

        if let Ok(mut io) = self.io.try_lock() {
            self.flush_pending_cancels_locked(&mut io);
        }
    }

    pub(super) fn request_cancel_chunk(&self, job_id: u64, chunk_id: u64) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }

        if let Ok(mut pending) = self.pending_cancels.lock() {
            pending.push(PendingCancel::Chunk(job_id, chunk_id));
        }

        if let Ok(mut io) = self.io.try_lock() {
            self.flush_pending_cancels_locked(&mut io);
        }
    }

    pub(super) fn flush_pending_cancels_locked(&self, io: &mut TlsPeerIo) {
        let items = {
            let mut pending = self
                .pending_cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *pending)
        };

        for item in items {
            let msg = match item {
                PendingCancel::Job(job_id) => WireMessage::CancelJob { job_id },
                PendingCancel::Chunk(job_id, chunk_id) => {
                    WireMessage::CancelChunk { job_id, chunk_id }
                }
            };
            let _ = io.write_msg(&msg);
        }
    }

    pub(super) fn ensure_blobs_synced_locked(
        &self,
        io: &mut TlsPeerIo,
        digests: &[BlobDigest],
        blobs: &HashMap<BlobDigest, Arc<[u8]>>,
        extra_blob: Option<(BlobDigest, &Arc<[u8]>)>,
    ) -> Result<u64, ClusterError> {
        let mut to_check = Vec::new();
        {
            let synced = self.synced_blobs.lock().unwrap_or_else(|e| e.into_inner());
            for &d in digests {
                if !synced.contains(&d) && !to_check.contains(&d) {
                    to_check.push(d);
                }
            }
            if let Some((d, _)) = extra_blob
                && !synced.contains(&d)
                && !to_check.contains(&d)
            {
                to_check.push(d);
            }
        }

        if to_check.is_empty() {
            return Ok(0);
        }

        io.write_msg(&WireMessage::CheckBlobs {
            digests: to_check.clone(),
        })?;

        let missing = loop {
            match io.read_msg_blocking(Duration::from_secs(10))? {
                WireMessage::MissingBlobs { digests } => break digests,
                // Drain late messages from an earlier superseded speculative attempt.
                WireMessage::ChunkCompleted { .. }
                | WireMessage::ChunkFailed { .. }
                | WireMessage::ChunkCheckpoint { .. }
                | WireMessage::ChunkPaused { .. }
                | WireMessage::ChunkProgress { .. } => continue,
                other => {
                    return Err(ClusterError::Protocol {
                        message: format!(
                            "expected MissingBlobs from pull worker `{}`, got {other:?}",
                            self.claims.node_id
                        ),
                    });
                }
            }
        };

        let mut pending_uploads: Vec<(BlobDigest, &Arc<[u8]>)> = Vec::with_capacity(missing.len());
        for digest in missing {
            let data = if let Some((extra_d, extra_bytes)) = extra_blob
                && extra_d == digest
            {
                extra_bytes
            } else {
                blobs.get(&digest).ok_or_else(|| ClusterError::Protocol {
                    message: format!("chunk references unknown local blob {digest}"),
                })?
            };
            pending_uploads.push((digest, data));
        }

        // Pipeline `PutBlob` frames up to `PUT_BLOB_MAX_IN_FLIGHT_FRAMES` / `4 MiB` in-flight
        // with zero-copy borrowed framing, eliminating `data.to_vec()` copies and `N * RTT` stalls.
        let mut in_flight: VecDeque<(BlobDigest, usize)> =
            VecDeque::with_capacity(PUT_BLOB_MAX_IN_FLIGHT_FRAMES);
        let mut in_flight_bytes = 0usize;
        let mut next_send = 0usize;
        let mut uploaded = 0u64;

        while next_send < pending_uploads.len() || !in_flight.is_empty() {
            let mut sent_any = false;
            while next_send < pending_uploads.len() {
                let (digest, data) = pending_uploads[next_send];
                let blob_len = data.len();

                if !in_flight.is_empty()
                    && (in_flight.len() >= PUT_BLOB_MAX_IN_FLIGHT_FRAMES
                        || in_flight_bytes.saturating_add(blob_len) > PUT_BLOB_MAX_IN_FLIGHT_BYTES)
                {
                    break;
                }

                io.write_put_blob_borrowed(digest, data, false)?;
                in_flight.push_back((digest, blob_len));
                in_flight_bytes = in_flight_bytes.saturating_add(blob_len);
                next_send += 1;
                sent_any = true;
            }

            if sent_any {
                io.flush()?;
            }

            if let Some((expected_digest, expected_len)) = in_flight.front().copied() {
                loop {
                    match io.read_msg_blocking(Duration::from_secs(30))? {
                        WireMessage::PutBlobAck {
                            digest: ack_digest, ..
                        } if ack_digest == expected_digest => {
                            in_flight.pop_front();
                            in_flight_bytes = in_flight_bytes.saturating_sub(expected_len);
                            uploaded += 1;
                            break;
                        }
                        WireMessage::ChunkCompleted { .. }
                        | WireMessage::ChunkCheckpoint { .. }
                        | WireMessage::ChunkPaused { .. }
                        | WireMessage::ChunkProgress { .. } => continue,
                        WireMessage::ChunkFailed { job_id, .. } if job_id != 0 => continue,
                        other => {
                            return Err(ClusterError::Protocol {
                                message: format!(
                                    "expected PutBlobAck for {expected_digest} from pull worker `{}`, got {other:?}",
                                    self.claims.node_id
                                ),
                            });
                        }
                    }
                }
            }
        }

        {
            let mut synced = self.synced_blobs.lock().unwrap_or_else(|e| e.into_inner());
            for d in to_check {
                synced.insert(d);
            }
        }

        Ok(uploaded)
    }
}

pub(super) fn accept_mtls_worker(
    mut stream: TcpStream,
    server_cfg: Arc<ServerConfig>,
) -> Result<Arc<RegisteredPullPeer>, ClusterError> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut conn = ServerConnection::new(server_cfg).map_err(|err| ClusterError::Tls {
        message: format!("failed to initialize TLS server connection: {err}"),
    })?;

    while conn.is_handshaking() {
        conn.complete_io(&mut stream)
            .map_err(|err| ClusterError::Tls {
                message: format!("TLS 1.3 mTLS client handshake rejected: {err}"),
            })?;
    }

    let leaf_cert = conn
        .peer_certificates()
        .and_then(|certs| certs.first())
        .ok_or_else(|| ClusterError::InvalidAttestation {
            message: "peer presented no client certificate during TLS 1.3 mTLS handshake".into(),
        })?;

    let (cert_serial, claims) = extract_claims_from_cert_der(leaf_cert.as_ref())?;

    let _ = stream.set_read_timeout(Some(TLS_POLL_TIMEOUT));
    let _ = stream.set_write_timeout(None);

    let mut io = TlsPeerIo {
        stream: StreamOwned::new(conn, stream),
        reader: FrameReader::new(),
    };

    match io.read_msg_blocking(Duration::from_secs(5))? {
        WireMessage::RegisterPullWorker { capabilities } => {
            io.write_msg(&WireMessage::RegisterAck {
                accepted: true,
                message: String::new(),
            })?;

            Ok(Arc::new(RegisteredPullPeer {
                cert_serial,
                claims,
                capabilities,
                io: Mutex::new(io),
                pending_cancels: Mutex::new(Vec::new()),
                synced_blobs: Mutex::new(HashSet::new()),
                alive: AtomicBool::new(true),
            }))
        }
        other => Err(ClusterError::Protocol {
            message: format!("expected RegisterPullWorker after mTLS handshake, got {other:?}"),
        }),
    }
}
