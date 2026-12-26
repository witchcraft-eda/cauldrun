//! Zero-config mDNS (`_cauldrun._tcp.local.`) discovery metadata and 1-time 6-digit PIN / QR
//! pairing handshakes minting cryptographically attested [`crate::AttestedIdentity`] credentials.
#![forbid(unsafe_code)]

use crate::ClusterError;
use crate::crypto::{constant_time_eq, hkdf_sha256_extract, hmac_sha256};
use crate::policy::{AttestedClaims, AttestedIdentity, TrustRoot};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Standard DNS-SD / mDNS service type announced by local Cauldrun coordinators.
pub const MDNS_SERVICE_TYPE: &str = "_cauldrun._tcp.local.";

/// mDNS / DNS-SD service discovery announcement emitted by a local coordinator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdnsAnnouncement {
    /// Human-readable coordinator instance name (e.g. `"aurora-mac-studio"`).
    pub service_name: String,
    /// Hostname or IP literal reachable on LAN / Tailscale / WireGuard.
    pub host: String,
    /// Coordinator TCP port listening for outbound worker connections.
    pub port: u16,
    /// Public commitment fingerprint of the coordinator's [`TrustRoot`].
    pub coordinator_fingerprint: String,
    /// Default trust zone minted by this coordinator (e.g. `"personal"`).
    pub zone: String,
}

impl MdnsAnnouncement {
    /// Encode DNS-SD TXT key=value records (RFC 6763 length-prefixed strings).
    pub fn encode_txt_records(&self) -> Vec<u8> {
        let pairs = [
            format!("svc={}", self.service_name),
            format!("host={}", self.host),
            format!("port={}", self.port),
            format!("fp={}", self.coordinator_fingerprint),
            format!("zone={}", self.zone),
            "v=1".to_owned(),
        ];

        let mut out = Vec::new();
        for entry in pairs {
            let bytes = entry.as_bytes();
            let len = bytes.len().min(255) as u8;
            out.push(len);
            out.extend_from_slice(&bytes[..len as usize]);
        }
        out
    }

    /// Decode an [`MdnsAnnouncement`] from RFC 6763 DNS-SD TXT records.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if records are truncated or missing required fields.
    pub fn decode_txt_records(mut raw: &[u8]) -> Result<Self, ClusterError> {
        let mut map = BTreeMap::new();

        while !raw.is_empty() {
            let len = raw[0] as usize;
            raw = &raw[1..];
            if len > raw.len() {
                return Err(ClusterError::Protocol {
                    message: "truncated mDNS TXT record".into(),
                });
            }

            let entry = std::str::from_utf8(&raw[..len]).map_err(|_| ClusterError::Protocol {
                message: "invalid UTF-8 in mDNS TXT record".into(),
            })?;
            raw = &raw[len..];

            if let Some((k, v)) = entry.split_once('=') {
                map.insert(k.to_owned(), v.to_owned());
            }
        }

        let service_name = map.remove("svc").ok_or_else(|| ClusterError::Protocol {
            message: "missing `svc` in mDNS TXT record".into(),
        })?;
        let host = map.remove("host").ok_or_else(|| ClusterError::Protocol {
            message: "missing `host` in mDNS TXT record".into(),
        })?;
        let port = map
            .remove("port")
            .and_then(|p| p.parse::<u16>().ok())
            .ok_or_else(|| ClusterError::Protocol {
                message: "missing or invalid `port` in mDNS TXT record".into(),
            })?;
        let coordinator_fingerprint = map.remove("fp").ok_or_else(|| ClusterError::Protocol {
            message: "missing `fp` in mDNS TXT record".into(),
        })?;
        let zone = map.remove("zone").unwrap_or_else(|| "personal".to_owned());

        Ok(Self {
            service_name,
            host,
            port,
            coordinator_fingerprint,
            zone,
        })
    }

    /// Format a compact QR-code / clipboard pairing URI carrying a 1-time 6-digit PIN.
    pub fn to_pairing_uri(&self, pin: &str) -> String {
        format!(
            "cauldrun://pair?host={}&port={}&pin={}&fp={}&zone={}&svc={}",
            self.host, self.port, pin, self.coordinator_fingerprint, self.zone, self.service_name
        )
    }

    /// Parse a `cauldrun://pair?...` URI back into `(MdnsAnnouncement, pin)`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if the URI scheme or required parameters are invalid.
    pub fn parse_pairing_uri(uri: &str) -> Result<(Self, String), ClusterError> {
        let query =
            uri.strip_prefix("cauldrun://pair?")
                .ok_or_else(|| ClusterError::PairingFailed {
                    message: "pairing URI must start with `cauldrun://pair?`".into(),
                })?;

        let mut map = BTreeMap::new();
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                map.insert(k, v);
            }
        }

        let host = map
            .get("host")
            .copied()
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing `host` in pairing URI".into(),
            })?;
        let port = map
            .get("port")
            .and_then(|p| p.parse::<u16>().ok())
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing or invalid `port` in pairing URI".into(),
            })?;
        let pin = map
            .get("pin")
            .copied()
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing `pin` in pairing URI".into(),
            })?;
        validate_six_digit_pin(pin)?;

        let fp = map
            .get("fp")
            .copied()
            .ok_or_else(|| ClusterError::PairingFailed {
                message: "missing `fp` in pairing URI".into(),
            })?;
        let zone = map.get("zone").copied().unwrap_or("personal");
        let svc = map.get("svc").copied().unwrap_or("cauldrun-coordinator");

        Ok((
            Self {
                service_name: svc.to_owned(),
                host: host.to_owned(),
                port,
                coordinator_fingerprint: fp.to_owned(),
                zone: zone.to_owned(),
            },
            pin.to_owned(),
        ))
    }
}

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

/// Single-use 6-digit PIN pairing session held by a coordinator to mint a new worker
/// [`AttestedIdentity`] without SSH keys or manual certificate distribution.
#[derive(Debug)]
pub struct PairingSession {
    pin_prk: [u8; 32],
    challenge: [u8; 32],
    zone: String,
    expires_at_s: u64,
    consumed: AtomicBool,
}

impl PairingSession {
    /// Create a single-use pairing session from a 6-digit `pin`, random/unique `challenge`,
    /// default trust `zone`, and validity window `ttl` starting at `now_epoch_s`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if `pin` is not 6 ASCII digits.
    pub fn new(
        pin: &str,
        challenge: [u8; 32],
        zone: impl Into<String>,
        now_epoch_s: u64,
        ttl: Duration,
    ) -> Result<Self, ClusterError> {
        validate_six_digit_pin(pin)?;
        let pin_prk = hkdf_sha256_extract(&challenge, pin.as_bytes());
        let expires_at_s = now_epoch_s.saturating_add(ttl.as_secs().max(1));

        Ok(Self {
            pin_prk,
            challenge,
            zone: zone.into(),
            expires_at_s,
            consumed: AtomicBool::new(false),
        })
    }

    /// Generate a fresh 6-digit PIN + [`PairingSession`] using current system time and process ID.
    pub fn generate_for_personal_zone(ttl: Duration) -> (String, Self) {
        let now_s = current_unix_seconds();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut seed = Vec::with_capacity(32);
        seed.extend_from_slice(&nanos.to_le_bytes());
        seed.extend_from_slice(&std::process::id().to_le_bytes());
        let hash = *crate::BlobDigest::compute(&seed).as_bytes();

        let num = u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]) % 1_000_000;
        let pin = format!("{num:06}");
        let session = Self::new(&pin, hash, "personal", now_s, ttl)
            .expect("generated 6-digit PIN is always valid");
        (pin, session)
    }

    /// 32-byte nonce challenge sent to the joining worker during the pairing exchange.
    #[inline]
    pub const fn challenge(&self) -> &[u8; 32] {
        &self.challenge
    }

    /// Compute the worker's mutual proof for `(pin, challenge, node_id)`.
    pub fn compute_worker_proof(pin: &str, challenge: &[u8; 32], node_id: &str) -> [u8; 32] {
        let prk = hkdf_sha256_extract(challenge, pin.as_bytes());
        let mut msg = Vec::with_capacity(24 + node_id.len());
        msg.extend_from_slice(b"cauldrun-pair-proof-v1:");
        msg.extend_from_slice(node_id.as_bytes());
        hmac_sha256(&prk, &msg)
    }

    /// Verify `worker_proof`, consume this 1-time PIN atomically, and mint an [`AttestedIdentity`]
    /// signed by `root` in this session's trust zone.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PairingFailed`] if the PIN was already used, expired, or `worker_proof`
    /// does not match.
    pub fn verify_and_mint(
        &self,
        root: &TrustRoot,
        node_id: &str,
        extra_labels: BTreeMap<String, String>,
        worker_proof: &[u8; 32],
        now_epoch_s: u64,
    ) -> Result<AttestedIdentity, ClusterError> {
        if now_epoch_s > self.expires_at_s {
            return Err(ClusterError::PairingFailed {
                message: "pairing PIN session expired".into(),
            });
        }

        let mut msg = Vec::with_capacity(24 + node_id.len());
        msg.extend_from_slice(b"cauldrun-pair-proof-v1:");
        msg.extend_from_slice(node_id.as_bytes());
        let expected = hmac_sha256(&self.pin_prk, &msg);

        if !constant_time_eq(&expected, worker_proof) {
            return Err(ClusterError::PairingFailed {
                message: "invalid 6-digit pairing PIN proof".into(),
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
            // Do not allow an untrusted peer to escalate out of the pairing session's zone.
            if k != "zone" {
                claims.labels.insert(k, v);
            }
        }

        Ok(root.attest(claims))
    }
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
    fn mdns_txt_and_pairing_uri_roundtrip_cleanly() {
        let ann = MdnsAnnouncement {
            service_name: "mac-studio".into(),
            host: "192.168.1.42".into(),
            port: 9443,
            coordinator_fingerprint: "0123456789abcdef".into(),
            zone: "personal".into(),
        };

        let txt = ann.encode_txt_records();
        let decoded = MdnsAnnouncement::decode_txt_records(&txt).expect("decode TXT");
        assert_eq!(decoded, ann);

        let uri = ann.to_pairing_uri("482913");
        let (parsed, pin) = MdnsAnnouncement::parse_pairing_uri(&uri).expect("parse URI");
        assert_eq!(parsed, ann);
        assert_eq!(pin, "482913");
        assert_eq!(MDNS_SERVICE_TYPE, "_cauldrun._tcp.local.");
    }

    #[test]
    fn six_digit_pin_session_mints_once_and_blocks_replay_or_wrong_pin() {
        let root = TrustRoot::derive(b"home-cluster-root");
        let session = PairingSession::new(
            "739204",
            [9u8; 32],
            "personal",
            1_000,
            Duration::from_secs(300),
        )
        .expect("create pairing session");

        let bad_proof = PairingSession::compute_worker_proof("000000", session.challenge(), "zen5");
        assert!(matches!(
            session.verify_and_mint(&root, "zen5", BTreeMap::new(), &bad_proof, 1_010),
            Err(ClusterError::PairingFailed { .. })
        ));

        let good_proof =
            PairingSession::compute_worker_proof("739204", session.challenge(), "zen5");
        let mut extra = BTreeMap::new();
        extra.insert("gpu".into(), "rx9070xt".into());
        extra.insert("zone".into(), "escalated".into()); // Must be ignored!

        let identity = session
            .verify_and_mint(&root, "zen5", extra, &good_proof, 1_010)
            .expect("first pairing succeeds");
        assert!(root.verify(&identity, 1_020).is_ok());
        assert_eq!(identity.claims.zone(), Some("personal"));
        assert_eq!(
            identity.claims.labels.get("gpu").map(String::as_str),
            Some("rx9070xt")
        );

        // Replay of the same 1-time PIN must fail!
        assert!(matches!(
            session.verify_and_mint(&root, "zen5", BTreeMap::new(), &good_proof, 1_011),
            Err(ClusterError::PairingFailed { .. })
        ));
    }
}
