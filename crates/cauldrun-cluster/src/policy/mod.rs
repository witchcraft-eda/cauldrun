//! Fine-grained cryptographically attested Trust-Zone policies ([`AttestedClaims`],
//! [`AttestedIdentity`], [`TrustRoot`], [`ArtifactPolicy`]), strict policy intersection
//! (`PDK ∩ netlist ∩ project`), Ed25519 X.509 v3 certificate issuance & rotation, and clean
//! [`PolicyEngine`] / [`NodeProvisioner`] trait seams for delayed commercial Kubernetes /
//! Slurm / LSF cluster tiers.
#![forbid(unsafe_code)]

pub mod power_thermal;

pub use power_thermal::{
    FleetPacingMode, OsPowerThermalProbe, PowerSource, PowerThermalHysteresis,
    PowerThermalHysteresisConfig, PowerThermalProbe, PowerThermalSnapshot,
    SimulatedPowerThermalProbe, ThermalPressure, decode_power_thermal_labels,
    encode_power_thermal_labels,
};

use crate::crypto::{EnvelopeKey, random_bytes_32};
use crate::tls::{
    Ed25519RcgenKey, NodeTlsIdentity, build_self_signed_ca, issue_signed_coordinator_cert,
    issue_signed_worker_cert,
};
use crate::{BlobDigest, ClusterError};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier};
use rcgen::CertificateParams;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

const CLAIMS_PREFIX: &[u8] = b"cauldrun-claims-v1:";
const MAX_CLAIMS_LABELS: usize = 256;

/// Cryptographic Ed25519 cluster CA root minting and verifying attested X.509 v3 certificates
/// and standalone signed [`AttestedIdentity`] tokens.
///
/// The private Ed25519 root key is automatically zeroized on drop via `ed25519-dalek`.
#[derive(Clone)]
pub struct TrustRoot {
    signing_key: SigningKey,
    ca_params: CertificateParams,
    ca_cert_der: Vec<u8>,
}

impl TrustRoot {
    /// Generate a fresh random Ed25519 [`TrustRoot`] CA from the OS CSPRNG.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if OS entropy fails.
    pub fn generate() -> Result<Self, ClusterError> {
        let seed = random_bytes_32()?;
        Ok(Self::from_bytes(seed))
    }

    /// Construct a [`TrustRoot`] Ed25519 CA deterministically from a 32-byte root seed.
    pub fn from_bytes(secret: [u8; 32]) -> Self {
        let signing_key = SigningKey::from_bytes(&secret);
        let fingerprint_hint = verifying_key_fingerprint(&signing_key);
        let rcgen_key = Ed25519RcgenKey::from_signing_key(signing_key.clone());

        let (ca_params, ca_cert_der) = build_self_signed_ca(&rcgen_key, &fingerprint_hint)
            .expect("self-signed Ed25519 CA construction is infallible");

        Self {
            signing_key,
            ca_params,
            ca_cert_der,
        }
    }

    /// Derive a [`TrustRoot`] Ed25519 CA deterministically from a passphrase or organization seed.
    pub fn derive(seed: &[u8]) -> Self {
        let key = EnvelopeKey::derive_from_secret(seed, b"cauldrun-trust-root-ed25519-v2");
        Self::from_bytes(*key.as_bytes())
    }

    /// Stable public fingerprint (16 lowercase hex chars of SHA-256 over the Ed25519 root public
    /// key) advertised in mDNS discovery records and pairing URIs.
    pub fn fingerprint(&self) -> String {
        verifying_key_fingerprint(&self.signing_key)
    }

    /// DER-encoded self-signed Ed25519 X.509 v3 CA certificate for TLS 1.3 root pinning.
    #[inline]
    pub fn ca_cert_der(&self) -> &[u8] {
        &self.ca_cert_der
    }

    /// Issue a fresh Ed25519 X.509 v3 server certificate for a [`crate::PullCoordinator`] covering
    /// `san_hosts` (IP literals and/or DNS hostnames) for `validity`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if key generation or X.509 signing fails.
    pub fn issue_coordinator_cert(
        &self,
        san_hosts: &[&str],
        validity: Duration,
    ) -> Result<NodeTlsIdentity, ClusterError> {
        let ca_key = Ed25519RcgenKey::from_signing_key(self.signing_key.clone());

        issue_signed_coordinator_cert(
            &self.ca_params,
            &ca_key,
            &self.ca_cert_der,
            san_hosts,
            validity,
        )
    }

    /// Issue a fresh Ed25519 X.509 v3 client certificate embedding `claims` inside the custom
    /// [`crate::ATTESTED_CLAIMS_OID`] extension for TLS 1.3 mTLS authentication.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if key generation or X.509 signing fails.
    pub fn issue_worker_cert(
        &self,
        claims: AttestedClaims,
    ) -> Result<NodeTlsIdentity, ClusterError> {
        let ca_key = Ed25519RcgenKey::from_signing_key(self.signing_key.clone());

        issue_signed_worker_cert(&self.ca_params, &ca_key, &self.ca_cert_der, claims)
    }

    /// Issue a rotated Ed25519 X.509 v3 client certificate with a brand-new keypair and unique
    /// serial number for `new_claims`.
    ///
    /// Callers may immediately revoke the previous certificate's `serial` in the coordinator's
    /// [`crate::CertRevocationList`] while keeping the node online on its rotated credentials.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Crypto`] if key generation or X.509 signing fails.
    pub fn rotate_worker_cert(
        &self,
        new_claims: AttestedClaims,
    ) -> Result<NodeTlsIdentity, ClusterError> {
        self.issue_worker_cert(new_claims)
    }

    /// Cryptographically attest `claims` into a standalone Ed25519-signed [`AttestedIdentity`].
    pub fn attest(&self, claims: AttestedClaims) -> AttestedIdentity {
        let canonical = claims.canonical_bytes();
        let signature = self.signing_key.sign(&canonical).to_bytes();

        AttestedIdentity { claims, signature }
    }

    /// Verify a standalone [`AttestedIdentity`]'s Ed25519 signature and check expiration against
    /// `now_epoch_s` (`expires_at_s == 0` means non-expiring).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::InvalidAttestation`] if the Ed25519 signature fails verification
    /// or the identity is expired.
    pub fn verify(
        &self,
        identity: &AttestedIdentity,
        now_epoch_s: u64,
    ) -> Result<(), ClusterError> {
        let canonical = identity.claims.canonical_bytes();
        let sig = Signature::from_bytes(&identity.signature);
        let verifying_key = self.signing_key.verifying_key();

        if verifying_key.verify(&canonical, &sig).is_err() {
            return Err(ClusterError::InvalidAttestation {
                message: format!(
                    "Ed25519 attestation signature invalid for node `{}`",
                    identity.claims.node_id
                ),
            });
        }

        if identity.claims.expires_at_s != 0 && now_epoch_s > identity.claims.expires_at_s {
            return Err(ClusterError::InvalidAttestation {
                message: format!(
                    "attestation for node `{}` expired at {}",
                    identity.claims.node_id, identity.claims.expires_at_s
                ),
            });
        }

        Ok(())
    }
}

fn verifying_key_fingerprint(key: &SigningKey) -> String {
    let pub_bytes = key.verifying_key().to_bytes();
    let digest = BlobDigest::compute(&pub_bytes);

    digest.as_bytes()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl std::fmt::Debug for TrustRoot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustRoot")
            .field("fingerprint", &self.fingerprint())
            .finish()
    }
}

/// Cryptographically bound identity claims embedded in a worker or storage peer's Ed25519 X.509
/// v3 certificate extension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttestedClaims {
    /// Unique peer identifier (e.g. `"mac-m6-studio"`, `"zen5-rx9070xt"`).
    pub node_id: String,
    /// Attested key/value trust-zone labels (`zone`, `storage`, `ephemeral`, `sandbox`, etc.).
    pub labels: BTreeMap<String, String>,
    /// Unix timestamp (seconds) when attested.
    pub issued_at_s: u64,
    /// Optional expiration Unix timestamp (`0` = non-expiring).
    pub expires_at_s: u64,
}

impl AttestedClaims {
    /// Zero-config personal/home trust-zone claims (`zone = "personal"`).
    pub fn personal(node_id: impl Into<String>) -> Self {
        let mut labels = BTreeMap::new();
        labels.insert("zone".into(), "personal".into());
        labels.insert("storage".into(), "local".into());
        labels.insert("ephemeral".into(), "false".into());
        labels.insert("sandbox".into(), "process".into());

        Self {
            node_id: node_id.into(),
            labels,
            issued_at_s: 0,
            expires_at_s: 0,
        }
    }

    /// Create claims with a custom `node_id` and `zone`.
    pub fn in_zone(node_id: impl Into<String>, zone: impl Into<String>) -> Self {
        let mut labels = BTreeMap::new();
        labels.insert("zone".into(), zone.into());

        Self {
            node_id: node_id.into(),
            labels,
            issued_at_s: 0,
            expires_at_s: 0,
        }
    }

    /// Add or override an attested label before signing.
    #[must_use]
    pub fn with_label(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.labels.insert(key.into(), value.into());
        self
    }

    /// Set issue and expiration timestamps (seconds since Unix epoch).
    #[must_use]
    pub const fn with_validity(mut self, issued_at_s: u64, expires_at_s: u64) -> Self {
        self.issued_at_s = issued_at_s;
        self.expires_at_s = expires_at_s;
        self
    }

    /// Convenience accessor for the `"zone"` label.
    #[inline]
    pub fn zone(&self) -> Option<&str> {
        self.labels.get("zone").map(String::as_str)
    }

    /// Canonical binary encoding embedded in X.509 extensions and signed by [`TrustRoot`].
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.node_id.len());

        out.extend_from_slice(CLAIMS_PREFIX);
        out.extend_from_slice(&(self.node_id.len() as u32).to_le_bytes());
        out.extend_from_slice(self.node_id.as_bytes());
        out.extend_from_slice(&self.issued_at_s.to_le_bytes());
        out.extend_from_slice(&self.expires_at_s.to_le_bytes());
        out.extend_from_slice(&(self.labels.len() as u32).to_le_bytes());

        for (k, v) in &self.labels {
            out.extend_from_slice(&(k.len() as u32).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        }

        out
    }

    /// Decode canonical [`AttestedClaims`] bytes previously produced by [`Self::canonical_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the buffer has an invalid header, is truncated,
    /// contains non-UTF-8 strings, exceeds label count limits, or has trailing bytes.
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, ClusterError> {
        let mut pos = 0usize;

        let take = |pos: &mut usize, n: usize| -> Result<&[u8], ClusterError> {
            let end = pos.checked_add(n).ok_or_else(|| ClusterError::Protocol {
                message: "claims cursor overflow".into(),
            })?;
            if end > bytes.len() {
                return Err(ClusterError::Protocol {
                    message: "truncated attested claims".into(),
                });
            }

            let slice = &bytes[*pos..end];
            *pos = end;
            Ok(slice)
        };

        if take(&mut pos, CLAIMS_PREFIX.len())? != CLAIMS_PREFIX {
            return Err(ClusterError::Protocol {
                message: "invalid attested claims prefix".into(),
            });
        }

        let node_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let node_id = String::from_utf8(take(&mut pos, node_len)?.to_vec()).map_err(|_| {
            ClusterError::Protocol {
                message: "invalid UTF-8 node_id in attested claims".into(),
            }
        })?;

        let issued_at_s = u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap());
        let expires_at_s = u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap());
        let label_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;

        if label_count > MAX_CLAIMS_LABELS {
            return Err(ClusterError::Protocol {
                message: format!(
                    "attested claims label count {label_count} exceeds limit {MAX_CLAIMS_LABELS}"
                ),
            });
        }

        let mut labels = BTreeMap::new();
        for _ in 0..label_count {
            let k_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
            let k = String::from_utf8(take(&mut pos, k_len)?.to_vec()).map_err(|_| {
                ClusterError::Protocol {
                    message: "invalid UTF-8 label key in attested claims".into(),
                }
            })?;

            let v_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
            let v = String::from_utf8(take(&mut pos, v_len)?.to_vec()).map_err(|_| {
                ClusterError::Protocol {
                    message: "invalid UTF-8 label value in attested claims".into(),
                }
            })?;

            labels.insert(k, v);
        }

        if pos != bytes.len() {
            return Err(ClusterError::Protocol {
                message: "trailing bytes in attested claims".into(),
            });
        }

        Ok(Self {
            node_id,
            labels,
            issued_at_s,
            expires_at_s,
        })
    }
}

/// Standalone Ed25519-signed peer identity carrying [`AttestedClaims`] authenticated by a
/// [`TrustRoot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttestedIdentity {
    /// Attested peer claims.
    pub claims: AttestedClaims,
    /// 64-byte Ed25519 signature binding `claims` to the issuing [`TrustRoot`].
    pub signature: [u8; 64],
}

/// Declarative key/value selector matching attested peer labels (`zone`, `storage`, `sandbox`, ...).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LabelSelector {
    /// Required exact `key = value` pairs.
    pub required: BTreeMap<String, String>,
}

impl LabelSelector {
    /// Empty selector matching every attested node.
    #[inline]
    pub fn any() -> Self {
        Self::default()
    }

    /// Selector matching nodes in a specific trust `zone`.
    pub fn zone(zone: impl Into<String>) -> Self {
        Self::any().with("zone", zone)
    }

    /// Add a required `key = value` label constraint.
    #[must_use]
    pub fn with(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.required.insert(key.into(), value.into());
        self
    }

    /// Return `true` when `claims` satisfies every required key/value pair.
    pub fn matches(&self, claims: &AttestedClaims) -> bool {
        self.required
            .iter()
            .all(|(k, v)| claims.labels.get(k).is_some_and(|actual| actual == v))
    }

    /// Strict conjunction of two selectors, failing loudly on contradictory values for the same key.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`] if `self` and `other` require different values for
    /// the same label key.
    pub fn intersect(&self, other: &Self) -> Result<Self, ClusterError> {
        let mut merged = self.required.clone();

        for (k, v) in &other.required {
            if let Some(existing) = merged.get(k) {
                if existing != v {
                    return Err(ClusterError::PolicyConflict {
                        message: format!(
                            "conflicting label selector for `{k}`: `{existing}` vs `{v}`"
                        ),
                    });
                }
            } else {
                merged.insert(k.clone(), v.clone());
            }
        }

        Ok(Self { required: merged })
    }
}

/// Storage persistence and lifetime rule for an artifact or job.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionPolicy {
    /// Content may be cached on disk (optionally bounded by `max_ttl`).
    DiskCache {
        /// Optional maximum retention TTL (`None` = indefinite cache).
        max_ttl: Option<Duration>,
    },
    /// Content must remain strictly in RAM / `tmpfs` and NEVER be written to disk.
    RamOnly {
        /// Wipe immediately when the job ends (`ttl = "job_end"`).
        ttl_job_end: bool,
    },
}

impl RetentionPolicy {
    /// Compute the strictest retention constraint satisfying both `self` and `other`.
    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::RamOnly { ttl_job_end: a }, Self::RamOnly { ttl_job_end: b }) => Self::RamOnly {
                ttl_job_end: a || b,
            },
            (Self::RamOnly { ttl_job_end }, Self::DiskCache { .. })
            | (Self::DiskCache { .. }, Self::RamOnly { ttl_job_end }) => {
                Self::RamOnly { ttl_job_end }
            }
            (Self::DiskCache { max_ttl: a }, Self::DiskCache { max_ttl: b }) => {
                let min_ttl = match (a, b) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                };
                Self::DiskCache { max_ttl: min_ttl }
            }
        }
    }
}

/// Three-dimensional declarative trust-zone policy attached to any artifact (PDK, netlist,
/// project) or distributed job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactPolicy {
    /// Dimension 1: where execution is permitted to run.
    pub compute_selector: LabelSelector,
    /// Dimension 2a: which storage tiers may hold the artifact.
    pub storage_selector: LabelSelector,
    /// Dimension 2b: disk cache vs. `RamOnly` (`ttl = "job_end"`) retention rule.
    pub retention: RetentionPolicy,
    /// Dimension 3a: whether client-side envelope encryption is mandatory before network/disk I/O.
    pub require_envelope_encryption: bool,
    /// Dimension 3b: trust zones authorized to receive DEK unwrap keys (empty = unconstrained).
    pub allowed_key_zones: BTreeSet<String>,
}

impl ArtifactPolicy {
    /// Zero-config default policy for solo/home paired hardware (`zone = "personal"`).
    pub fn default_personal() -> Self {
        Self {
            compute_selector: LabelSelector::zone("personal"),
            storage_selector: LabelSelector::zone("personal"),
            retention: RetentionPolicy::DiskCache { max_ttl: None },
            require_envelope_encryption: false,
            allowed_key_zones: BTreeSet::new(),
        }
    }

    /// Strict foundry/NDA PDK preset: pinned to `zone`, RAM-only (`ttl_job_end`), mandatory
    /// client-side envelope encryption, and key unwrap restricted strictly to `zone`.
    pub fn strict_foundry(zone: impl Into<String>) -> Self {
        let z = zone.into();
        let mut key_zones = BTreeSet::new();
        key_zones.insert(z.clone());

        Self {
            compute_selector: LabelSelector::zone(z.clone()),
            storage_selector: LabelSelector::zone(z),
            retention: RetentionPolicy::RamOnly { ttl_job_end: true },
            require_envelope_encryption: true,
            allowed_key_zones: key_zones,
        }
    }

    /// Compute the strict intersection of two policies (`self ∩ other`).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`] if compute selectors, storage selectors, or
    /// `allowed_key_zones` have an empty/contradictory intersection.
    pub fn intersect(&self, other: &Self) -> Result<Self, ClusterError> {
        let compute_selector = self.compute_selector.intersect(&other.compute_selector)?;
        let storage_selector = self.storage_selector.intersect(&other.storage_selector)?;
        let retention = self.retention.intersect(other.retention);
        let require_envelope_encryption =
            self.require_envelope_encryption || other.require_envelope_encryption;

        let allowed_key_zones = match (
            self.allowed_key_zones.is_empty(),
            other.allowed_key_zones.is_empty(),
        ) {
            (true, true) => BTreeSet::new(),
            (true, false) => other.allowed_key_zones.clone(),
            (false, true) => self.allowed_key_zones.clone(),
            (false, false) => {
                let inter: BTreeSet<String> = self
                    .allowed_key_zones
                    .intersection(&other.allowed_key_zones)
                    .cloned()
                    .collect();

                if inter.is_empty() {
                    return Err(ClusterError::PolicyConflict {
                        message: "disjoint allowed_key_zones across input artifact policies".into(),
                    });
                }

                inter
            }
        };

        if let Some(req_zone) = compute_selector.required.get("zone")
            && !allowed_key_zones.is_empty()
            && !allowed_key_zones.contains(req_zone)
        {
            return Err(ClusterError::PolicyConflict {
                message: format!("compute zone `{req_zone}` is not permitted by allowed_key_zones"),
            });
        }

        Ok(Self {
            compute_selector,
            storage_selector,
            retention,
            require_envelope_encryption,
            allowed_key_zones,
        })
    }

    /// Compute the strict intersection across all input policies (`PDK ∩ netlist ∩ project`),
    /// defaulting to [`Self::default_personal`] when `policies` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`] if any pair of input policies conflicts.
    pub fn intersect_all(policies: &[Self]) -> Result<Self, ClusterError> {
        let Some((first, rest)) = policies.split_first() else {
            return Ok(Self::default_personal());
        };

        let mut acc = first.clone();
        for p in rest {
            acc = acc.intersect(p)?;
        }

        Ok(acc)
    }
}

/// Pluggable policy-evaluation seam for enforcing trust-zone constraints (and plugging in
/// organization-wide enterprise policy servers in commercial tiers).
pub trait PolicyEngine: Send + Sync {
    /// Compute the effective job policy from all input artifact policies.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`] if input policies are mutually incompatible.
    fn effective_policy(&self, inputs: &[ArtifactPolicy]) -> Result<ArtifactPolicy, ClusterError>;

    /// Return `true` if a worker with attested `claims` is permitted to execute under `policy`.
    fn authorize_worker(&self, policy: &ArtifactPolicy, claims: &AttestedClaims) -> bool;

    /// Return `true` if a storage peer with attested `claims` is permitted to store blobs under `policy`.
    fn authorize_storage(&self, policy: &ArtifactPolicy, claims: &AttestedClaims) -> bool;
}

/// Standard strict-intersection [`PolicyEngine`] implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultPolicyEngine;

impl PolicyEngine for DefaultPolicyEngine {
    fn effective_policy(&self, inputs: &[ArtifactPolicy]) -> Result<ArtifactPolicy, ClusterError> {
        ArtifactPolicy::intersect_all(inputs)
    }

    fn authorize_worker(&self, policy: &ArtifactPolicy, claims: &AttestedClaims) -> bool {
        if !policy.compute_selector.matches(claims) {
            return false;
        }

        if policy.require_envelope_encryption && !policy.allowed_key_zones.is_empty() {
            let Some(zone) = claims.zone() else {
                return false;
            };
            if !policy.allowed_key_zones.contains(zone) {
                return false;
            }
        }

        true
    }

    fn authorize_storage(&self, policy: &ArtifactPolicy, claims: &AttestedClaims) -> bool {
        policy.storage_selector.matches(claims)
    }
}

/// Elastic node-provisioning request passed to a [`NodeProvisioner`] backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionRequest {
    /// Minimum worker nodes desired.
    pub min_workers: usize,
    /// Maximum worker nodes permitted.
    pub max_workers: usize,
    /// Intersected trust-zone policy that newly provisioned nodes must attest to.
    pub policy: ArtifactPolicy,
    /// Minimum CPU cores per provisioned node.
    pub min_cpu_cores: u32,
    /// Whether a compute GPU (Metal/HIP) is required.
    pub require_gpu: bool,
}

/// Handle describing one provisioned worker node returned by [`NodeProvisioner::scale_up`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionedNode {
    /// Unique provisioned node identifier.
    pub node_id: String,
    /// Backing provisioner name (e.g. `"static-peers"`, `"kubernetes"`, `"slurm"`, `"lsf"`).
    pub provider: String,
    /// Attested trust-zone claims assigned to the provisioned node.
    pub claims: AttestedClaims,
}

/// Clean extension trait seam for delayed commercial cluster autoscalers (Kubernetes, Slurm, LSF)
/// without changing the core worker binary or wire protocol.
pub trait NodeProvisioner: Send + Sync {
    /// Human-readable provisioner backend identifier.
    fn provider_name(&self) -> &str;

    /// Request elastic capacity satisfying `request`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::NoEligibleWorkers`] or [`ClusterError::Protocol`] if capacity
    /// cannot be provisioned under `request.policy`.
    fn scale_up(&self, request: &ProvisionRequest) -> Result<Vec<ProvisionedNode>, ClusterError>;

    /// Gracefully drain and release a previously provisioned node.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the node cannot be drained.
    fn drain_node(&self, node_id: &str) -> Result<(), ClusterError>;
}

/// Default owned-hardware [`NodeProvisioner`] representing a static user-owned peer fleet
/// (performs no cloud/K8s provisioning).
#[derive(Clone, Copy, Debug, Default)]
pub struct StaticPeerProvisioner;

impl NodeProvisioner for StaticPeerProvisioner {
    #[inline]
    fn provider_name(&self) -> &str {
        "static-peers"
    }

    fn scale_up(&self, _request: &ProvisionRequest) -> Result<Vec<ProvisionedNode>, ClusterError> {
        Ok(Vec::new())
    }

    fn drain_node(&self, _node_id: &str) -> Result<(), ClusterError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tls::extract_claims_from_cert_der;

    #[test]
    fn trust_root_attests_issues_x509_and_rejects_tampered_or_expired_claims() {
        let root = TrustRoot::derive(b"org-seed-42");
        let claims = AttestedClaims::personal("mac-studio")
            .with_label("gpu", "metal")
            .with_validity(100, 500);

        let id = root.attest(claims.clone());
        assert!(root.verify(&id, 250).is_ok());

        assert!(matches!(
            root.verify(&id, 501),
            Err(ClusterError::InvalidAttestation { .. })
        ));

        let mut forged = id.clone();
        forged
            .claims
            .labels
            .insert("zone".into(), "foundry-nda".into());
        assert!(matches!(
            root.verify(&forged, 250),
            Err(ClusterError::InvalidAttestation { .. })
        ));

        let other = TrustRoot::derive(b"different-root");
        assert!(matches!(
            other.verify(&id, 250),
            Err(ClusterError::InvalidAttestation { .. })
        ));

        let cert_id = root
            .issue_worker_cert(AttestedClaims::personal("mac-studio").with_label("gpu", "metal"))
            .expect("issue worker X.509 cert");
        let (serial, extracted) =
            extract_claims_from_cert_der(&cert_id.cert_der).expect("extract claims extension");

        assert_eq!(serial, cert_id.serial);
        assert_eq!(extracted.node_id, "mac-studio");
        assert_eq!(
            extracted.labels.get("gpu").map(String::as_str),
            Some("metal")
        );
    }

    #[test]
    fn artifact_policy_intersection_enforces_strictest_rules_and_rejects_conflicts() {
        let pdk = ArtifactPolicy::strict_foundry("vpc-kms");
        let netlist = ArtifactPolicy {
            compute_selector: LabelSelector::zone("vpc-kms").with("sandbox", "microvm"),
            storage_selector: LabelSelector::any(),
            retention: RetentionPolicy::DiskCache {
                max_ttl: Some(Duration::from_secs(3600)),
            },
            require_envelope_encryption: false,
            allowed_key_zones: BTreeSet::new(),
        };

        let eff = ArtifactPolicy::intersect_all(&[pdk.clone(), netlist]).expect("compatible");
        assert_eq!(
            eff.compute_selector
                .required
                .get("zone")
                .map(String::as_str),
            Some("vpc-kms")
        );
        assert_eq!(
            eff.compute_selector
                .required
                .get("sandbox")
                .map(String::as_str),
            Some("microvm")
        );
        assert_eq!(
            eff.retention,
            RetentionPolicy::RamOnly { ttl_job_end: true }
        );
        assert!(eff.require_envelope_encryption);

        let engine = DefaultPolicyEngine;
        let ok_worker =
            AttestedClaims::in_zone("vpc-worker-1", "vpc-kms").with_label("sandbox", "microvm");
        let laptop = AttestedClaims::personal("laptop");

        assert!(engine.authorize_worker(&eff, &ok_worker));
        assert!(!engine.authorize_worker(&eff, &laptop));

        let conflict = ArtifactPolicy::intersect_all(&[pdk, ArtifactPolicy::default_personal()]);
        assert!(matches!(conflict, Err(ClusterError::PolicyConflict { .. })));
    }
}
