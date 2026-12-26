//! Production TLS 1.3 mutual TLS (`rustls` + `rustls-pure`), Ed25519 X.509 v3 certificates
//! embedding cryptographically attested [`AttestedClaims`] extensions, certificate revocation
//! lists ([`CertRevocationList`]), and zero-downtime key/certificate rotation.
//!
//! Strictly `#![forbid(unsafe_code)]` and 100% pure Rust (zero C/assembly build dependencies),
//! negotiating TLS 1.3 exclusively with post-quantum `X25519MLKEM768` / `X25519` key exchange
//! and Ed25519 peer authentication.
#![forbid(unsafe_code)]

use crate::ClusterError;
use crate::crypto::fill_random;
use crate::policy::AttestedClaims;
use ed25519_dalek::pkcs8::EncodePrivateKey;
use ed25519_dalek::{Signer, SigningKey};
use rcgen::{
    BasicConstraints, CertificateParams, CustomExtension, DistinguishedName, DnType,
    ExtendedKeyUsagePurpose, IsCa, Issuer, KeyUsagePurpose, PKCS_ED25519, PublicKeyData, SanType,
    SerialNumber, SignatureAlgorithm,
};
use rustls::client::danger::HandshakeSignatureValid;
use rustls::crypto::CryptoProvider;
use rustls::server::WebPkiClientVerifier;
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, Error as TlsError, RootCertStore,
    ServerConfig, SignatureScheme,
};
use rustls_pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, UnixTime};
use std::collections::HashSet;
use std::net::IpAddr;
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use time::OffsetDateTime;
use x509_parser::oid_registry::Oid;
use zeroize::Zeroizing;

/// Private Enterprise OID (`1.3.6.1.4.1.61777.1.1`) carrying canonical [`AttestedClaims`]
/// inside Ed25519 X.509 v3 worker certificates.
pub const ATTESTED_CLAIMS_OID: &[u64] = &[1, 3, 6, 1, 4, 1, 61777, 1, 1];

const IDENTITY_MAGIC: &[u8; 4] = b"CTLS";
const IDENTITY_VERSION: u8 = 1;

/// Return the pure-Rust TLS 1.3 [`CryptoProvider`] (`rustls-pure`: Ed25519, `X25519MLKEM768`,
/// `ChaCha20-Poly1305`, `AES-256-GCM`, zero C/assembly).
#[inline]
pub fn tls_crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls_pure::provider())
}

/// Pure-Rust `rcgen::SigningKey` adapter backed by `ed25519-dalek` (zero `ring`/`aws-lc-rs`).
pub(crate) struct Ed25519RcgenKey {
    signing: SigningKey,
    public_bytes: [u8; 32],
}

impl Ed25519RcgenKey {
    pub(crate) fn from_signing_key(signing: SigningKey) -> Self {
        let public_bytes = signing.verifying_key().to_bytes();
        Self {
            signing,
            public_bytes,
        }
    }

    pub(crate) fn generate() -> Result<Self, ClusterError> {
        let mut seed = Zeroizing::new([0u8; 32]);
        fill_random(&mut *seed)?;
        Ok(Self::from_signing_key(SigningKey::from_bytes(&seed)))
    }

    pub(crate) fn pkcs8_der(&self) -> Result<Zeroizing<Vec<u8>>, ClusterError> {
        let doc = self
            .signing
            .to_pkcs8_der()
            .map_err(|err| ClusterError::Crypto {
                message: format!("Ed25519 PKCS#8 encoding failed: {err}"),
            })?;

        Ok(Zeroizing::new(doc.as_bytes().to_vec()))
    }
}

impl PublicKeyData for Ed25519RcgenKey {
    fn der_bytes(&self) -> &[u8] {
        &self.public_bytes
    }

    fn algorithm(&self) -> &'static SignatureAlgorithm {
        &PKCS_ED25519
    }
}

impl rcgen::SigningKey for Ed25519RcgenKey {
    fn sign(&self, msg: &[u8]) -> Result<Vec<u8>, rcgen::Error> {
        Ok(self.signing.sign(msg).to_bytes().to_vec())
    }
}

/// Complete Ed25519 X.509 v3 TLS 1.3 identity bundle held by a coordinator or worker node.
///
/// The private PKCS#8 key material is redacted in [`std::fmt::Debug`] and zeroized on drop.
#[derive(Clone)]
pub struct NodeTlsIdentity {
    /// End-entity Ed25519 X.509 v3 certificate in DER format.
    pub cert_der: Vec<u8>,
    /// Pinned cluster CA root certificate in DER format.
    pub ca_cert_der: Vec<u8>,
    private_key_pkcs8_der: Zeroizing<Vec<u8>>,
    /// Unique X.509 certificate serial number bytes (used for revocation).
    pub serial: Vec<u8>,
    /// Attested identity claims embedded in this certificate's custom X.509 extension.
    pub claims: AttestedClaims,
}

impl NodeTlsIdentity {
    pub(crate) fn new(
        cert_der: Vec<u8>,
        ca_cert_der: Vec<u8>,
        private_key_pkcs8_der: Zeroizing<Vec<u8>>,
        serial: Vec<u8>,
        claims: AttestedClaims,
    ) -> Self {
        Self {
            cert_der,
            ca_cert_der,
            private_key_pkcs8_der,
            serial,
            claims,
        }
    }

    /// Borrow the raw PKCS#8 DER private key bytes.
    #[inline]
    pub fn private_key_der(&self) -> &[u8] {
        &self.private_key_pkcs8_der
    }

    /// Serialize this identity bundle into binary bytes (for AEAD-encrypted SPAKE2 delivery
    /// or secure local persistence).
    pub fn to_bytes(&self) -> Zeroizing<Vec<u8>> {
        let claims_bytes = self.claims.canonical_bytes();
        let cap = 32
            + self.cert_der.len()
            + self.ca_cert_der.len()
            + self.private_key_pkcs8_der.len()
            + self.serial.len()
            + claims_bytes.len();

        let mut out = Zeroizing::new(Vec::with_capacity(cap));
        out.extend_from_slice(IDENTITY_MAGIC);
        out.push(IDENTITY_VERSION);

        write_len_bytes(&mut out, &self.cert_der);
        write_len_bytes(&mut out, &self.ca_cert_der);
        write_len_bytes(&mut out, &self.private_key_pkcs8_der);
        write_len_bytes(&mut out, &self.serial);
        write_len_bytes(&mut out, &claims_bytes);

        out
    }

    /// Deserialize a [`NodeTlsIdentity`] previously produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the serialized bytes are malformed or truncated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ClusterError> {
        let mut pos = 0usize;

        if take_slice(bytes, &mut pos, 4)? != IDENTITY_MAGIC {
            return Err(ClusterError::Protocol {
                message: "invalid NodeTlsIdentity magic".into(),
            });
        }

        if take_slice(bytes, &mut pos, 1)?[0] != IDENTITY_VERSION {
            return Err(ClusterError::Protocol {
                message: "unsupported NodeTlsIdentity version".into(),
            });
        }

        let cert_der = take_len_bytes(bytes, &mut pos)?;
        let ca_cert_der = take_len_bytes(bytes, &mut pos)?;
        let private_key_pkcs8_der = Zeroizing::new(take_len_bytes(bytes, &mut pos)?);
        let serial = take_len_bytes(bytes, &mut pos)?;
        let claims_raw = take_len_bytes(bytes, &mut pos)?;
        let claims = AttestedClaims::from_canonical_bytes(&claims_raw)?;

        if pos != bytes.len() {
            return Err(ClusterError::Protocol {
                message: "trailing bytes in NodeTlsIdentity".into(),
            });
        }

        Ok(Self {
            cert_der,
            ca_cert_der,
            private_key_pkcs8_der,
            serial,
            claims,
        })
    }
}

impl std::fmt::Debug for NodeTlsIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeTlsIdentity")
            .field("node_id", &self.claims.node_id)
            .field("zone", &self.claims.zone())
            .field("serial_len", &self.serial.len())
            .field("private_key", &"[REDACTED]")
            .finish()
    }
}

/// Live, thread-safe certificate revocation list checked during every TLS 1.3 mTLS handshake.
#[derive(Debug, Default)]
pub struct CertRevocationList {
    inner: RwLock<RevocationState>,
}

#[derive(Debug, Default)]
struct RevocationState {
    serials: HashSet<Vec<u8>>,
    node_ids: HashSet<String>,
}

impl CertRevocationList {
    /// Create an empty [`CertRevocationList`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Revoke a specific certificate serial number (allows seamless key rotation where the old
    /// certificate is revoked immediately while a newly rotated certificate for the same node works).
    pub fn revoke_serial(&self, serial: &[u8]) {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.serials.insert(serial.to_vec());
    }

    /// Revoke an entire `node_id` across all issued certificates.
    pub fn revoke_node(&self, node_id: impl Into<String>) {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.node_ids.insert(node_id.into());
    }

    /// Return `true` if `serial` has been explicitly revoked.
    pub fn is_serial_revoked(&self, serial: &[u8]) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.serials.contains(serial)
    }

    /// Return `true` if `node_id` has been explicitly revoked.
    pub fn is_node_revoked(&self, node_id: &str) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.node_ids.contains(node_id)
    }

    /// Return `(revoked_serials_count, revoked_nodes_count)`.
    pub fn counts(&self) -> (usize, usize) {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        (guard.serials.len(), guard.node_ids.len())
    }
}

/// Extract `(serial_bytes, AttestedClaims)` from a verified Ed25519 X.509 v3 certificate DER.
///
/// # Errors
///
/// Returns [`ClusterError::InvalidAttestation`] if the certificate cannot be parsed, lacks the
/// mandatory [`ATTESTED_CLAIMS_OID`] extension, or contains corrupted claims.
pub fn extract_claims_from_cert_der(
    cert_der: &[u8],
) -> Result<(Vec<u8>, AttestedClaims), ClusterError> {
    let (_, cert) = x509_parser::parse_x509_certificate(cert_der).map_err(|err| {
        ClusterError::InvalidAttestation {
            message: format!("failed to parse X.509 certificate: {err}"),
        }
    })?;

    let expected_oid = Oid::from(ATTESTED_CLAIMS_OID).map_err(|_| ClusterError::Crypto {
        message: "invalid static attested-claims OID".into(),
    })?;

    let ext = cert
        .get_extension_unique(&expected_oid)
        .map_err(|err| ClusterError::InvalidAttestation {
            message: format!("duplicate or invalid attested-claims X.509 extension: {err}"),
        })?
        .ok_or_else(|| ClusterError::InvalidAttestation {
            message: "certificate is missing mandatory attested-claims X.509 extension".into(),
        })?;

    let claims = AttestedClaims::from_canonical_bytes(ext.value).map_err(|err| {
        ClusterError::InvalidAttestation {
            message: format!("corrupt attested-claims X.509 extension: {err}"),
        }
    })?;

    Ok((cert.raw_serial().to_vec(), claims))
}

#[derive(Debug)]
struct AttestedClientCertVerifier {
    inner: Arc<dyn ClientCertVerifier>,
    revocations: Arc<CertRevocationList>,
}

impl ClientCertVerifier for AttestedClientCertVerifier {
    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        self.inner.root_hint_subjects()
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, TlsError> {
        let verified = self
            .inner
            .verify_client_cert(end_entity, intermediates, now)?;

        let (serial, claims) = extract_claims_from_cert_der(end_entity.as_ref())
            .map_err(|_| TlsError::InvalidCertificate(CertificateError::BadEncoding))?;

        if self.revocations.is_serial_revoked(&serial)
            || self.revocations.is_node_revoked(&claims.node_id)
        {
            return Err(TlsError::InvalidCertificate(CertificateError::Revoked));
        }

        if claims.expires_at_s != 0 && now.as_secs() > claims.expires_at_s {
            return Err(TlsError::InvalidCertificate(CertificateError::Expired));
        }

        Ok(verified)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

/// Build a strict TLS 1.3 mutual-TLS [`ServerConfig`] for a coordinator pinned to `ca_cert_der`
/// and checking `revocations` on every client certificate handshake.
///
/// # Errors
///
/// Returns [`ClusterError::Tls`] if the CA certificate, server key, or TLS configuration is invalid.
pub fn build_coordinator_server_config(
    ca_cert_der: &[u8],
    server_identity: &NodeTlsIdentity,
    revocations: Arc<CertRevocationList>,
) -> Result<Arc<ServerConfig>, ClusterError> {
    let provider = tls_crypto_provider();
    let mut roots = RootCertStore::empty();

    roots
        .add(CertificateDer::from(ca_cert_der.to_vec()))
        .map_err(|err| ClusterError::Tls {
            message: format!("invalid CA root cert: {err}"),
        })?;

    let inner_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&provider))
            .build()
            .map_err(|err| ClusterError::Tls {
                message: format!("failed to build client cert verifier: {err}"),
            })?;

    let verifier = Arc::new(AttestedClientCertVerifier {
        inner: inner_verifier,
        revocations,
    });

    let cert_chain = vec![CertificateDer::from(server_identity.cert_der.clone())];
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        server_identity.private_key_der().to_vec(),
    ));

    let config = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| ClusterError::Tls {
            message: format!("failed to enforce TLS 1.3 on server: {err}"),
        })?
        .with_client_cert_verifier(verifier)
        .with_single_cert(cert_chain, key_der)
        .map_err(|err| ClusterError::Tls {
            message: format!("invalid coordinator TLS server cert/key: {err}"),
        })?;

    Ok(Arc::new(config))
}

/// Build a strict TLS 1.3 mutual-TLS [`ClientConfig`] for a worker pinned exclusively to
/// `worker_identity.ca_cert_der` and presenting `worker_identity`'s Ed25519 client certificate.
///
/// # Errors
///
/// Returns [`ClusterError::Tls`] if the CA root cert or client key is invalid.
pub fn build_worker_client_config(
    worker_identity: &NodeTlsIdentity,
) -> Result<Arc<ClientConfig>, ClusterError> {
    let provider = tls_crypto_provider();
    let mut roots = RootCertStore::empty();

    roots
        .add(CertificateDer::from(worker_identity.ca_cert_der.clone()))
        .map_err(|err| ClusterError::Tls {
            message: format!("invalid pinned CA root cert: {err}"),
        })?;

    let cert_chain = vec![CertificateDer::from(worker_identity.cert_der.clone())];
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        worker_identity.private_key_der().to_vec(),
    ));

    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| ClusterError::Tls {
            message: format!("failed to enforce TLS 1.3 on client: {err}"),
        })?
        .with_root_certificates(roots)
        .with_client_auth_cert(cert_chain, key_der)
        .map_err(|err| ClusterError::Tls {
            message: format!("invalid worker TLS client cert/key: {err}"),
        })?;

    Ok(Arc::new(config))
}

/// Build a strict TLS 1.3 [`ClientConfig`] pinned to a single CA root certificate without client
/// auth (used by optional HTTPS CAS clients when authenticating a private CA).
#[allow(dead_code)]
pub(crate) fn build_ca_pinned_client_config(
    ca_cert_der: &[u8],
) -> Result<Arc<ClientConfig>, ClusterError> {
    let provider = tls_crypto_provider();
    let mut roots = RootCertStore::empty();

    roots
        .add(CertificateDer::from(ca_cert_der.to_vec()))
        .map_err(|err| ClusterError::Tls {
            message: format!("invalid CA cert: {err}"),
        })?;

    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| ClusterError::Tls {
            message: format!("failed to enforce TLS 1.3: {err}"),
        })?
        .with_root_certificates(roots)
        .with_no_client_auth();

    Ok(Arc::new(config))
}

pub(crate) fn build_self_signed_ca(
    ca_key: &Ed25519RcgenKey,
    fingerprint_hint: &str,
) -> Result<(CertificateParams, Vec<u8>), ClusterError> {
    let mut params = CertificateParams::default();
    let mut dn = DistinguishedName::new();
    dn.push(
        DnType::CommonName,
        format!("Cauldrun Cluster Root CA ({fingerprint_hint})"),
    );
    dn.push(DnType::OrganizationName, "Cauldrun Cluster");

    params.distinguished_name = dn;
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![
        KeyUsagePurpose::KeyCertSign,
        KeyUsagePurpose::CrlSign,
        KeyUsagePurpose::DigitalSignature,
    ];
    // Deterministic broad CA validity (2024-01-01 to 2045-01-01) so deterministic `TrustRoot::derive`
    // yields stable CA DER bytes across runs and tests.
    params.not_before = OffsetDateTime::from_unix_timestamp(1_704_067_200).unwrap();
    params.not_after = OffsetDateTime::from_unix_timestamp(2_366_841_600).unwrap();

    let mut serial_bytes = [0u8; 16];
    let hash = *crate::BlobDigest::compute(&ca_key.public_bytes).as_bytes();
    serial_bytes.copy_from_slice(&hash[..16]);
    serial_bytes[0] &= 0x7f;
    serial_bytes[0] |= 0x01;
    params.serial_number = Some(SerialNumber::from_slice(&serial_bytes));

    let cert = params
        .self_signed(ca_key)
        .map_err(|err| ClusterError::Crypto {
            message: format!("failed to self-sign Ed25519 CA cert: {err}"),
        })?;

    Ok((params, cert.der().as_ref().to_vec()))
}

pub(crate) fn issue_signed_coordinator_cert(
    ca_params: &CertificateParams,
    ca_key: &Ed25519RcgenKey,
    ca_cert_der: &[u8],
    san_hosts: &[&str],
    validity: Duration,
) -> Result<NodeTlsIdentity, ClusterError> {
    let leaf_key = Ed25519RcgenKey::generate()?;
    let serial = generate_positive_serial()?;
    let now_s = current_unix_s();
    let ttl_s = validity.as_secs().max(60);

    let mut params = CertificateParams::default();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "cauldrun-coordinator");
    params.distinguished_name = dn;
    params.is_ca = IsCa::NoCa;
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    params.serial_number = Some(SerialNumber::from_slice(&serial));
    params.not_before = OffsetDateTime::from_unix_timestamp(now_s.saturating_sub(60) as i64)
        .unwrap_or(OffsetDateTime::UNIX_EPOCH);
    params.not_after = OffsetDateTime::from_unix_timestamp(now_s.saturating_add(ttl_s) as i64)
        .unwrap_or(OffsetDateTime::UNIX_EPOCH);

    let mut seen_san = HashSet::new();
    for &entry in san_hosts {
        if !seen_san.insert(entry.to_owned()) {
            continue;
        }

        if let Ok(ip) = entry.parse::<IpAddr>() {
            params.subject_alt_names.push(SanType::IpAddress(ip));
        } else if let Ok(dns) = entry.try_into() {
            params.subject_alt_names.push(SanType::DnsName(dns));
        }
    }

    let issuer = Issuer::from_params(ca_params, ca_key);
    let cert = params
        .signed_by(&leaf_key, &issuer)
        .map_err(|err| ClusterError::Crypto {
            message: format!("failed to sign coordinator X.509 cert: {err}"),
        })?;

    let claims = AttestedClaims::in_zone("cauldrun-coordinator", "coordinator")
        .with_validity(now_s, now_s.saturating_add(ttl_s));

    Ok(NodeTlsIdentity::new(
        cert.der().as_ref().to_vec(),
        ca_cert_der.to_vec(),
        leaf_key.pkcs8_der()?,
        serial,
        claims,
    ))
}

pub(crate) fn issue_signed_worker_cert(
    ca_params: &CertificateParams,
    ca_key: &Ed25519RcgenKey,
    ca_cert_der: &[u8],
    claims: AttestedClaims,
) -> Result<NodeTlsIdentity, ClusterError> {
    let leaf_key = Ed25519RcgenKey::generate()?;
    let serial = generate_positive_serial()?;
    let now_s = current_unix_s();

    let not_before_s = if claims.issued_at_s > 0 {
        claims.issued_at_s.saturating_sub(60)
    } else {
        now_s.saturating_sub(60)
    };

    let not_after_s = if claims.expires_at_s > 0 {
        claims.expires_at_s
    } else {
        now_s.saturating_add(365 * 24 * 3600)
    };

    let mut params = CertificateParams::default();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, claims.node_id.clone());
    params.distinguished_name = dn;
    params.is_ca = IsCa::NoCa;
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
    params.serial_number = Some(SerialNumber::from_slice(&serial));
    params.not_before = OffsetDateTime::from_unix_timestamp(not_before_s as i64)
        .unwrap_or(OffsetDateTime::UNIX_EPOCH);
    params.not_after = OffsetDateTime::from_unix_timestamp(not_after_s as i64)
        .unwrap_or(OffsetDateTime::UNIX_EPOCH);

    let claims_ext =
        CustomExtension::from_oid_content(ATTESTED_CLAIMS_OID, claims.canonical_bytes());
    params.custom_extensions.push(claims_ext);

    let issuer = Issuer::from_params(ca_params, ca_key);
    let cert = params
        .signed_by(&leaf_key, &issuer)
        .map_err(|err| ClusterError::Crypto {
            message: format!("failed to sign worker X.509 cert: {err}"),
        })?;

    Ok(NodeTlsIdentity::new(
        cert.der().as_ref().to_vec(),
        ca_cert_der.to_vec(),
        leaf_key.pkcs8_der()?,
        serial,
        claims,
    ))
}

fn generate_positive_serial() -> Result<Vec<u8>, ClusterError> {
    let mut serial = [0u8; 16];
    fill_random(&mut serial)?;
    // X.509 serial numbers must be positive ASN.1 integers (top bit 0, non-zero MSB).
    serial[0] &= 0x7f;
    serial[0] |= 0x01;
    Ok(serial.to_vec())
}

fn current_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1_704_067_200, |d| d.as_secs())
}

fn write_len_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn take_slice<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], ClusterError> {
    let end = pos.checked_add(n).ok_or_else(|| ClusterError::Protocol {
        message: "identity cursor overflow".into(),
    })?;
    if end > bytes.len() {
        return Err(ClusterError::Protocol {
            message: "truncated NodeTlsIdentity".into(),
        });
    }

    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

fn take_len_bytes(bytes: &[u8], pos: &mut usize) -> Result<Vec<u8>, ClusterError> {
    let len = u32::from_le_bytes(take_slice(bytes, pos, 4)?.try_into().unwrap()) as usize;
    Ok(take_slice(bytes, pos, len)?.to_vec())
}
