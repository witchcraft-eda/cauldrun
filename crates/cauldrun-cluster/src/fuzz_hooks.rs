//! Panic-free fuzzing entry points exercising every untrusted wire, DNS-SD, URI, and
//! cryptographic envelope parser in `cauldrun-cluster`.
//!
//! Invoked both by the `cargo-fuzz` targets under `crates/cauldrun-cluster/fuzz/` and by
//! deterministic adversarial corpus tests.
#![forbid(unsafe_code)]

use crate::crypto::EncryptedEnvelope;
use crate::dag::DagNodeReceipt;
use crate::mdns::{MdnsAnnouncement, decode_mdns_response, is_mdns_service_query};
use crate::pairing::validate_six_digit_pin;
use crate::policy::AttestedClaims;
use crate::protocol::{ChunkProgress, FrameReader, PeerHardwareSummary, decode_message};
use crate::tls::NodeTlsIdentity;

/// Feed arbitrary untrusted bytes into the binary wire-frame decoder, streaming `FrameReader`,
/// standalone [`ChunkProgress`] framing decoder, and [`PeerHardwareSummary`] label parser.
///
/// Must NEVER panic on any input slice.
pub fn fuzz_decode_wire_frame(input: &[u8]) {
    let _ = decode_message(input);
    let _ = ChunkProgress::from_wire_bytes(input);

    if let Ok(s) = std::str::from_utf8(input) {
        let _ = PeerHardwareSummary::decode_label(s);
    }

    let mut reader = FrameReader::new();
    let mut cursor = input;
    let _ = reader.poll_read_frame(&mut cursor);
}

/// Feed arbitrary untrusted UDP payload bytes into the RFC 6762 / RFC 6763 mDNS response decoder,
/// query detector, and TXT record parser.
///
/// Must NEVER panic or loop infinitely on any input slice.
pub fn fuzz_decode_mdns_packet(input: &[u8]) {
    let _ = is_mdns_service_query(input);
    let _ = decode_mdns_response(input);
    let _ = MdnsAnnouncement::decode_txt_records(input);
}

/// Feed arbitrary untrusted bytes into the `cauldrun://pair?...` URI parser and 6-digit PIN
/// validator.
///
/// Must NEVER panic on any input slice.
pub fn fuzz_parse_pairing_uri(input: &[u8]) {
    if let Ok(s) = std::str::from_utf8(input) {
        let _ = MdnsAnnouncement::parse_pairing_uri(s);
        let _ = validate_six_digit_pin(s);
    }
}

/// Feed arbitrary untrusted bytes into the [`EncryptedEnvelope`], [`AttestedClaims`], and
/// [`NodeTlsIdentity`] binary decoders.
///
/// Must NEVER panic on any input slice.
pub fn fuzz_decode_encrypted_envelope(input: &[u8]) {
    let _ = EncryptedEnvelope::from_bytes(input);
    let _ = AttestedClaims::from_canonical_bytes(input);
    let _ = NodeTlsIdentity::from_bytes(input);
    let _ = DagNodeReceipt::from_canonical_bytes(input);
}
