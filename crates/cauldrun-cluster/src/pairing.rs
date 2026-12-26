//! SPAKE2 Password-Authenticated Key Exchange (PAKE) for 1-time 6-digit PIN pairing, minting
//! cryptographically attested Ed25519 X.509 v3 [`NodeTlsIdentity`] certificates without SSH keys
//! or offline brute-force exposure on shared Wi-Fi networks.
#![forbid(unsafe_code)]

use crate::ClusterError;
use crate::crypto::{
    EnvelopeKey, aead_open, aead_seal, constant_time_eq, fill_random, hmac_sha256, random_nonce,
};
use crate::policy::{AttestedClaims, AttestedIdentity, TrustRoot};
use crate::tls::NodeTlsIdentity;
use spake2::{Ed25519Group, Identity, Password, Spake2};
use std::collections::BTreeMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use zeroize::Zeroizing;

const SPAKE2_ID_COORDINATOR: &[u8] = b"cauldrun-spake2-coordinator-v2";
const SPAKE2_ID_WORKER: &[u8] = b"cauldrun-spake2-worker-v2";
const MAX_FAILED_PAIR_ATTEMPTS: u32 = 3;
const MAX_PAIR_WIRE_BYTES: usize = 256 * 1024;
const PAIR_AAD_CREDENTIALS: &[u8] = b"cauldrun-spake2-credentials-v2";

/// Validate that `pin` is strictly 6 ASCII digits (`000000..=999999`).
///
/// # Errors
///
/// Returns [`ClusterError::PairingFailed`] if `pin` is not exactly 6 ASCII digits.
pub fn validate_six_digit_pin(pin: &str) -> Result<(), ClusterError> {
    if pin.len() == 6 && pin.bytes().all(|b| b.is_ascii_digit()) {
        Ok(())
    } else {
        Err(ClusterError::PairingFailed {
            message: "pairing PIN must be exactly 6 ASCII digits".into(),
        })
    }
}

/// Active coordinator-side SPAKE2 ephemeral handshake state for one pairing attempt.
pub struct Spake2CoordinatorExchange {
    state: Spake2<Ed25519Group>,
}

/// Active worker-side SPAKE2 ephemeral handshake state for one pairing attempt.
pub struct Spake2WorkerHandshake {
    state: Spake2<Ed25519Group>,
}

impl Spake2WorkerHandshake {
    /// Start a worker-side SPAKE2 PAKE handshake using the user-supplied 6-digit `pin`,
    /// returning `(handshake_state, outbound_worker_message)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if `pin` is not 6 ASCII digits.
    pub fn start(pin: &str) -> Result<(Self, Vec<u8>), ClusterError> {
        validate_six_digit_pin(pin)?;

        let (state, outbound_msg) = Spake2::<Ed25519Group>::start_b(
            &Password::new(pin.as_bytes()),
            &Identity::new(SPAKE2_ID_COORDINATOR),
            &Identity::new(SPAKE2_ID_WORKER),
        );

        Ok((Self { state }, outbound_msg))
    }

    /// Complete the SPAKE2 key agreement with the coordinator's `coordinator_msg`, deriving the
    /// shared 256-bit [`EnvelopeKey`] and the worker's 32-byte key-confirmation MAC.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if `coordinator_msg` is malformed.
    pub fn finish(
        self,
        coordinator_msg: &[u8],
        node_id: &str,
    ) -> Result<(EnvelopeKey, [u8; 32]), ClusterError> {
        let shared_raw = Zeroizing::new(self.state.finish(coordinator_msg).map_err(|_| {
            ClusterError::PairingFailed {
                message: "invalid SPAKE2 coordinator message".into(),
            }
        })?);

        let session_key = derive_spake2_session_key(&shared_raw);
        let confirm = compute_worker_confirm(&session_key, node_id);

        Ok((session_key, confirm))
    }

    /// Verify the coordinator's mutual key-confirmation MAC in constant time.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if mutual authentication fails.
    pub fn verify_coordinator_confirm(
        session_key: &EnvelopeKey,
        node_id: &str,
        coordinator_confirm: &[u8; 32],
    ) -> Result<(), ClusterError> {
        let expected = compute_coordinator_confirm(session_key, node_id);
        if !constant_time_eq(&expected, coordinator_confirm) {
            return Err(ClusterError::PairingFailed {
                message: "coordinator SPAKE2 mutual key confirmation failed".into(),
            });
        }

        Ok(())
    }
}

/// Result returned by [`PairingSession::complete_spake2_and_issue_cert`] upon successful SPAKE2
/// mutual authentication.
#[derive(Debug)]
pub struct PairingGrant {
    /// Freshly minted Ed25519 X.509 v3 TLS 1.3 mTLS identity bundle for the worker.
    pub tls_identity: NodeTlsIdentity,
    /// Standalone Ed25519-signed [`AttestedIdentity`] matching `tls_identity.claims`.
    pub attested_identity: AttestedIdentity,
    /// Shared SPAKE2 session key used to AEAD-encrypt `tls_identity` in transit.
    pub session_key: EnvelopeKey,
    /// Coordinator's mutual key-confirmation MAC returned to the worker.
    pub coordinator_confirm: [u8; 32],
}

/// Single-use SPAKE2 6-digit PIN pairing session held by a coordinator to mint a new worker
/// Ed25519 X.509 [`NodeTlsIdentity`] without SSH keys or offline PIN brute-force exposure.
///
/// Enforces:
/// - Online-only SPAKE2 key agreement (an eavesdropper cannot offline brute-force the 6-digit PIN),
/// - Strict single-use atomic consumption on success (replay impossible),
/// - Automatic permanent lockout after `3` failed online guesses,
/// - Strict TTL expiry and zone-escalation prevention.
pub struct PairingSession {
    pin: Zeroizing<String>,
    zone: String,
    expires_at_s: u64,
    consumed: AtomicBool,
    failed_attempts: AtomicU32,
}

impl std::fmt::Debug for PairingSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PairingSession")
            .field("pin", &"[REDACTED]")
            .field("zone", &self.zone)
            .field("expires_at_s", &self.expires_at_s)
            .field("consumed", &self.consumed.load(Ordering::Relaxed))
            .field(
                "failed_attempts",
                &self.failed_attempts.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl PairingSession {
    /// Create a single-use SPAKE2 pairing session from a 6-digit `pin`, default trust `zone`,
    /// and validity window `ttl` starting at `now_epoch_s`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if `pin` is not 6 ASCII digits.
    pub fn new(
        pin: &str,
        zone: impl Into<String>,
        now_epoch_s: u64,
        ttl: Duration,
    ) -> Result<Self, ClusterError> {
        validate_six_digit_pin(pin)?;
        let expires_at_s = now_epoch_s.saturating_add(ttl.as_secs().max(1));

        Ok(Self {
            pin: Zeroizing::new(pin.to_owned()),
            zone: zone.into(),
            expires_at_s,
            consumed: AtomicBool::new(false),
            failed_attempts: AtomicU32::new(0),
        })
    }

    /// Generate a cryptographically random 6-digit PIN + [`PairingSession`] for the `"personal"`
    /// trust zone using the OS CSPRNG.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if OS entropy fails.
    pub fn generate_for_personal_zone(ttl: Duration) -> Result<(String, Self), ClusterError> {
        let mut raw = [0u8; 4];
        fill_random(&mut raw)?;

        let num = u32::from_le_bytes(raw) % 1_000_000;
        let pin = format!("{num:06}");
        let session = Self::new(&pin, "personal", current_unix_seconds(), ttl)?;

        Ok((pin, session))
    }

    /// Return `true` if this 1-time pairing session has already been consumed or locked out.
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
            || self.failed_attempts.load(Ordering::Acquire) >= MAX_FAILED_PAIR_ATTEMPTS
    }

    /// Begin a coordinator-side SPAKE2 key-exchange attempt, returning `(exchange, outbound_msg)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if the session is expired, already consumed, or
    /// locked out after excessive failed attempts.
    pub fn begin_spake2_exchange(
        &self,
        now_epoch_s: u64,
    ) -> Result<(Spake2CoordinatorExchange, Vec<u8>), ClusterError> {
        self.check_usable(now_epoch_s)?;

        let (state, outbound_msg) = Spake2::<Ed25519Group>::start_a(
            &Password::new(self.pin.as_bytes()),
            &Identity::new(SPAKE2_ID_COORDINATOR),
            &Identity::new(SPAKE2_ID_WORKER),
        );

        Ok((Spake2CoordinatorExchange { state }, outbound_msg))
    }

    /// Complete the SPAKE2 exchange, verify `worker_confirm` in constant time, consume this
    /// 1-time PIN atomically, and mint a real Ed25519 X.509 [`NodeTlsIdentity`] in `self.zone`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if expired, locked out, already consumed, or
    /// SPAKE2 key confirmation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn complete_spake2_and_issue_cert(
        &self,
        exchange: Spake2CoordinatorExchange,
        root: &TrustRoot,
        node_id: &str,
        extra_labels: BTreeMap<String, String>,
        worker_msg: &[u8],
        worker_confirm: &[u8; 32],
        now_epoch_s: u64,
    ) -> Result<PairingGrant, ClusterError> {
        self.check_usable(now_epoch_s)?;

        let shared_raw = match exchange.state.finish(worker_msg) {
            Ok(bytes) => Zeroizing::new(bytes),
            Err(_) => {
                self.failed_attempts.fetch_add(1, Ordering::AcqRel);
                return Err(ClusterError::PairingFailed {
                    message: "malformed worker SPAKE2 message".into(),
                });
            }
        };

        let session_key = derive_spake2_session_key(&shared_raw);
        let expected_confirm = compute_worker_confirm(&session_key, node_id);

        if !constant_time_eq(&expected_confirm, worker_confirm) {
            self.failed_attempts.fetch_add(1, Ordering::AcqRel);
            return Err(ClusterError::PairingFailed {
                message: "invalid 6-digit SPAKE2 pairing PIN".into(),
            });
        }

        if self.consumed.swap(true, Ordering::AcqRel) {
            return Err(ClusterError::PairingFailed {
                message: "1-time pairing PIN has already been consumed".into(),
            });
        }

        let mut claims = AttestedClaims::personal(node_id).with_validity(now_epoch_s, 0);
        claims.labels.insert("zone".into(), self.zone.clone());

        for (k, v) in extra_labels {
            // Never allow an untrusted joining peer to escalate out of the pairing session's zone.
            if k != "zone" {
                claims.labels.insert(k, v);
            }
        }

        let attested_identity = root.attest(claims.clone());
        let tls_identity = root.issue_worker_cert(claims)?;
        let coordinator_confirm = compute_coordinator_confirm(&session_key, node_id);

        Ok(PairingGrant {
            tls_identity,
            attested_identity,
            session_key,
            coordinator_confirm,
        })
    }

    fn check_usable(&self, now_epoch_s: u64) -> Result<(), ClusterError> {
        if now_epoch_s > self.expires_at_s {
            return Err(ClusterError::PairingFailed {
                message: "pairing PIN session expired".into(),
            });
        }

        if self.consumed.load(Ordering::Acquire) {
            return Err(ClusterError::PairingFailed {
                message: "1-time pairing PIN has already been consumed".into(),
            });
        }

        if self.failed_attempts.load(Ordering::Acquire) >= MAX_FAILED_PAIR_ATTEMPTS {
            return Err(ClusterError::PairingFailed {
                message: "pairing PIN locked out after too many failed attempts".into(),
            });
        }

        Ok(())
    }
}

/// Ephemeral TCP SPAKE2 pairing server that conducts a live 6-digit PIN PAKE exchange and
/// delivers the minted Ed25519 X.509 [`NodeTlsIdentity`] encrypted under `ChaCha20-Poly1305`.
///
/// Automatically stops listening once the single-use PIN is consumed or locked out.
pub struct PairingServer {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl PairingServer {
    /// Bind a live SPAKE2 [`PairingServer`] on `addr` minting credentials signed by `root`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Io`] if binding `addr` fails.
    pub fn bind(
        addr: SocketAddr,
        root: TrustRoot,
        session: Arc<PairingSession>,
    ) -> Result<Self, ClusterError> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let sd = Arc::clone(&shutdown);

        let handle = thread::Builder::new()
            .name("cauldrun-spake2-pair-srv".into())
            .spawn(move || {
                while !sd.load(Ordering::Acquire) && !session.is_exhausted() {
                    match listener.accept() {
                        Ok((mut stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_nodelay(true);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

                            let _ = handle_pairing_connection(&mut stream, &root, &session);
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(ClusterError::Io)?;

        Ok(Self {
            local_addr,
            shutdown,
            thread: Some(handle),
        })
    }

    /// Socket address this SPAKE2 pairing server is listening on.
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Shut down the pairing server and join its listener thread.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PairingServer {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

/// Client helper performing a live SPAKE2 6-digit PIN pairing exchange against a [`PairingServer`].
pub struct PairingClient;

impl PairingClient {
    /// Connect to `pair_addr`, perform SPAKE2 mutual authentication using `pin`, decrypt the
    /// freshly minted Ed25519 X.509 [`NodeTlsIdentity`], and return it ready for TLS 1.3 mTLS.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if the PIN is rejected, expired, or mutual
    /// confirmation fails, or [`ClusterError::Io`] on transport errors.
    pub fn pair(
        pair_addr: SocketAddr,
        pin: &str,
        node_id: &str,
        extra_labels: BTreeMap<String, String>,
    ) -> Result<NodeTlsIdentity, ClusterError> {
        let (worker_spake, worker_msg) = Spake2WorkerHandshake::start(pin)?;

        let mut stream = TcpStream::connect_timeout(&pair_addr, Duration::from_secs(5))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

        // Step 1: Receive coordinator SPAKE2 outbound message.
        let coord_msg = read_pair_blob(&mut stream)?;

        // Step 2: Finish SPAKE2 and send (worker_msg, node_id, extra_labels, worker_confirm).
        let (session_key, worker_confirm) = worker_spake.finish(&coord_msg, node_id)?;

        let mut req = Vec::new();
        push_len_bytes(&mut req, &worker_msg);
        push_len_bytes(&mut req, node_id.as_bytes());
        req.extend_from_slice(&(extra_labels.len() as u32).to_le_bytes());
        for (k, v) in &extra_labels {
            push_len_bytes(&mut req, k.as_bytes());
            push_len_bytes(&mut req, v.as_bytes());
        }
        req.extend_from_slice(&worker_confirm);
        write_pair_blob(&mut stream, &req)?;

        // Step 3: Receive status byte + (coordinator_confirm || nonce || AEAD-encrypted identity).
        let resp = read_pair_blob(&mut stream)?;
        if resp.is_empty() {
            return Err(ClusterError::PairingFailed {
                message: "empty pairing response".into(),
            });
        }

        if resp[0] == 0 {
            let reason = String::from_utf8_lossy(&resp[1..]).into_owned();
            return Err(ClusterError::PairingFailed { message: reason });
        }

        if resp.len() < 1 + 32 + 12 + 16 {
            return Err(ClusterError::PairingFailed {
                message: "truncated pairing grant response".into(),
            });
        }

        let mut coord_confirm = [0u8; 32];
        coord_confirm.copy_from_slice(&resp[1..33]);
        Spake2WorkerHandshake::verify_coordinator_confirm(&session_key, node_id, &coord_confirm)?;

        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(&resp[33..45]);
        let ciphertext = &resp[45..];

        let plaintext = Zeroizing::new(aead_open(
            &session_key,
            &nonce,
            PAIR_AAD_CREDENTIALS,
            ciphertext,
        )?);
        NodeTlsIdentity::from_bytes(&plaintext)
    }
}

fn handle_pairing_connection(
    stream: &mut TcpStream,
    root: &TrustRoot,
    session: &PairingSession,
) -> Result<(), ClusterError> {
    let now_s = current_unix_seconds();
    let (exchange, coord_msg) = session.begin_spake2_exchange(now_s)?;
    write_pair_blob(stream, &coord_msg)?;

    let req = read_pair_blob(stream)?;
    let parsed = parse_worker_pair_request(&req)?;

    match session.complete_spake2_and_issue_cert(
        exchange,
        root,
        &parsed.node_id,
        parsed.extra_labels,
        &parsed.worker_msg,
        &parsed.worker_confirm,
        current_unix_seconds(),
    ) {
        Ok(grant) => {
            let serialized = grant.tls_identity.to_bytes();
            let nonce = random_nonce()?;
            let encrypted = aead_seal(
                &grant.session_key,
                &nonce,
                PAIR_AAD_CREDENTIALS,
                &serialized,
            )?;

            let mut resp = Vec::with_capacity(1 + 32 + 12 + encrypted.len());
            resp.push(1u8);
            resp.extend_from_slice(&grant.coordinator_confirm);
            resp.extend_from_slice(&nonce);
            resp.extend_from_slice(&encrypted);
            write_pair_blob(stream, &resp)?;
            Ok(())
        }
        Err(err) => {
            let mut resp = Vec::new();
            resp.push(0u8);
            resp.extend_from_slice(err.to_string().as_bytes());
            let _ = write_pair_blob(stream, &resp);
            Err(err)
        }
    }
}

struct WorkerPairRequest {
    worker_msg: Vec<u8>,
    node_id: String,
    extra_labels: BTreeMap<String, String>,
    worker_confirm: [u8; 32],
}

fn parse_worker_pair_request(req: &[u8]) -> Result<WorkerPairRequest, ClusterError> {
    let mut pos = 0usize;

    let worker_msg = take_len_bytes(req, &mut pos)?;
    let node_id_raw = take_len_bytes(req, &mut pos)?;
    let node_id = String::from_utf8(node_id_raw).map_err(|_| ClusterError::PairingFailed {
        message: "invalid UTF-8 node_id in pairing request".into(),
    })?;

    let count_slice = take_slice(req, &mut pos, 4)?;
    let label_count = u32::from_le_bytes(count_slice.try_into().unwrap()) as usize;
    if label_count > 64 {
        return Err(ClusterError::PairingFailed {
            message: "excessive label count in pairing request".into(),
        });
    }

    let mut labels = BTreeMap::new();
    for _ in 0..label_count {
        let k = String::from_utf8(take_len_bytes(req, &mut pos)?).map_err(|_| {
            ClusterError::PairingFailed {
                message: "invalid UTF-8 label key in pairing request".into(),
            }
        })?;
        let v = String::from_utf8(take_len_bytes(req, &mut pos)?).map_err(|_| {
            ClusterError::PairingFailed {
                message: "invalid UTF-8 label value in pairing request".into(),
            }
        })?;
        labels.insert(k, v);
    }

    let confirm_slice = take_slice(req, &mut pos, 32)?;
    let mut confirm = [0u8; 32];
    confirm.copy_from_slice(confirm_slice);

    if pos != req.len() {
        return Err(ClusterError::PairingFailed {
            message: "trailing bytes in pairing request".into(),
        });
    }

    Ok(WorkerPairRequest {
        worker_msg,
        node_id,
        extra_labels: labels,
        worker_confirm: confirm,
    })
}

fn write_pair_blob(w: &mut impl Write, data: &[u8]) -> Result<(), ClusterError> {
    let len = u32::try_from(data.len()).map_err(|_| ClusterError::Protocol {
        message: "pairing blob exceeds u32".into(),
    })?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(data)?;
    w.flush()?;
    Ok(())
}

fn read_pair_blob(r: &mut impl Read) -> Result<Vec<u8>, ClusterError> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_PAIR_WIRE_BYTES {
        return Err(ClusterError::PairingFailed {
            message: format!("invalid pairing frame length {len}"),
        });
    }

    let mut data = vec![0u8; len];
    r.read_exact(&mut data)?;
    Ok(data)
}

fn push_len_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn take_slice<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], ClusterError> {
    let end = pos
        .checked_add(n)
        .ok_or_else(|| ClusterError::PairingFailed {
            message: "pairing cursor overflow".into(),
        })?;
    if end > bytes.len() {
        return Err(ClusterError::PairingFailed {
            message: "truncated pairing payload".into(),
        });
    }

    let s = &bytes[*pos..end];
    *pos = end;
    Ok(s)
}

fn take_len_bytes(bytes: &[u8], pos: &mut usize) -> Result<Vec<u8>, ClusterError> {
    let len = u32::from_le_bytes(take_slice(bytes, pos, 4)?.try_into().unwrap()) as usize;
    Ok(take_slice(bytes, pos, len)?.to_vec())
}

fn derive_spake2_session_key(shared_secret: &[u8]) -> EnvelopeKey {
    EnvelopeKey::derive_from_secret(shared_secret, b"cauldrun-spake2-session-key-v2")
}

fn compute_worker_confirm(session_key: &EnvelopeKey, node_id: &str) -> [u8; 32] {
    let mut msg = Vec::with_capacity(32 + node_id.len());
    msg.extend_from_slice(b"cauldrun-spake2-worker-confirm:");
    msg.extend_from_slice(node_id.as_bytes());
    hmac_sha256(session_key.as_bytes(), &msg)
}

fn compute_coordinator_confirm(session_key: &EnvelopeKey, node_id: &str) -> [u8; 32] {
    let mut msg = Vec::with_capacity(32 + node_id.len());
    msg.extend_from_slice(b"cauldrun-spake2-coord-confirm:");
    msg.extend_from_slice(node_id.as_bytes());
    hmac_sha256(session_key.as_bytes(), &msg)
}

pub(crate) fn current_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spake2_six_digit_pin_session_mints_once_and_blocks_wrong_pin_and_replay() {
        let root = TrustRoot::derive(b"home-cluster-root");
        let session = PairingSession::new("739204", "personal", 1_000, Duration::from_secs(300))
            .expect("create SPAKE2 pairing session");

        // Wrong PIN fails mutual confirmation without consuming the session on first typo.
        let (bad_ex, coord_msg_1) = session.begin_spake2_exchange(1_010).expect("begin 1");
        let (bad_worker, bad_w_msg) = Spake2WorkerHandshake::start("000000").expect("start bad");
        let (_bad_key, bad_confirm) = bad_worker.finish(&coord_msg_1, "zen5").expect("finish bad");

        assert!(matches!(
            session.complete_spake2_and_issue_cert(
                bad_ex,
                &root,
                "zen5",
                BTreeMap::new(),
                &bad_w_msg,
                &bad_confirm,
                1_010,
            ),
            Err(ClusterError::PairingFailed { .. })
        ));

        // Correct PIN completes SPAKE2 mutual auth and issues real Ed25519 X.509 credentials.
        let (good_ex, coord_msg_2) = session.begin_spake2_exchange(1_012).expect("begin 2");
        let (good_worker, good_w_msg) = Spake2WorkerHandshake::start("739204").expect("start good");
        let (worker_key, good_confirm) = good_worker
            .finish(&coord_msg_2, "zen5")
            .expect("finish good");

        let mut extra = BTreeMap::new();
        extra.insert("gpu".into(), "rx9070xt".into());
        extra.insert("zone".into(), "escalated".into()); // Must be ignored!

        let grant = session
            .complete_spake2_and_issue_cert(
                good_ex,
                &root,
                "zen5",
                extra,
                &good_w_msg,
                &good_confirm,
                1_012,
            )
            .expect("first valid SPAKE2 pairing succeeds");

        Spake2WorkerHandshake::verify_coordinator_confirm(
            &worker_key,
            "zen5",
            &grant.coordinator_confirm,
        )
        .expect("worker verifies coordinator confirm");

        assert_eq!(grant.session_key, worker_key);
        assert!(root.verify(&grant.attested_identity, 1_020).is_ok());
        assert_eq!(grant.tls_identity.claims.zone(), Some("personal"));
        assert_eq!(
            grant
                .tls_identity
                .claims
                .labels
                .get("gpu")
                .map(String::as_str),
            Some("rx9070xt")
        );

        // Replay of the same 1-time PIN must fail immediately!
        assert!(matches!(
            session.begin_spake2_exchange(1_013),
            Err(ClusterError::PairingFailed { .. })
        ));
    }

    #[test]
    fn spake2_session_locks_out_after_three_wrong_online_guesses() {
        let root = TrustRoot::derive(b"lockout-root");
        let session = PairingSession::new("482913", "personal", 2_000, Duration::from_secs(300))
            .expect("create session");

        for attempt in 0..3 {
            let (ex, c_msg) = session.begin_spake2_exchange(2_000 + attempt).unwrap();
            let (w, w_msg) = Spake2WorkerHandshake::start("999999").unwrap();
            let (_k, confirm) = w.finish(&c_msg, "attacker").unwrap();
            assert!(
                session
                    .complete_spake2_and_issue_cert(
                        ex,
                        &root,
                        "attacker",
                        BTreeMap::new(),
                        &w_msg,
                        &confirm,
                        2_000 + attempt,
                    )
                    .is_err()
            );
        }

        assert!(session.is_exhausted());
        assert!(session.begin_spake2_exchange(2_005).is_err());
    }

    #[test]
    fn live_tcp_spake2_pairing_server_and_client_exchange_encrypted_tls_identity() {
        let root = TrustRoot::derive(b"live-spake2-root");
        let (pin, session) =
            PairingSession::generate_for_personal_zone(Duration::from_secs(60)).expect("gen pin");
        let server = PairingServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            root.clone(),
            Arc::new(session),
        )
        .expect("bind PairingServer");

        let mut labels = BTreeMap::new();
        labels.insert("gpu".into(), "metal-m6".into());

        let identity = PairingClient::pair(server.local_addr(), &pin, "mac-m6", labels)
            .expect("live SPAKE2 pairing succeeds");

        assert_eq!(identity.claims.node_id, "mac-m6");
        assert_eq!(identity.claims.zone(), Some("personal"));
        assert_eq!(identity.ca_cert_der, root.ca_cert_der());

        server.shutdown();
    }
}
