//! Fine-grained cryptographically attested Trust-Zone policies ([`AttestedClaims`],
//! [`AttestedIdentity`], [`TrustRoot`], [`ArtifactPolicy`]), strict policy intersection
//! (`PDK ∩ netlist ∩ project`), and clean [`PolicyEngine`] / [`NodeProvisioner`] trait seams
//! for delayed commercial Kubernetes / Slurm / LSF cluster tiers.
#![forbid(unsafe_code)]

use crate::ClusterError;
use crate::crypto::{constant_time_eq, hmac_sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// Cryptographic trust root minting and verifying attested worker and storage identities.
#[derive(Clone)]
pub struct TrustRoot {
    secret: [u8; 32],
}

impl TrustRoot {
    /// Construct a [`TrustRoot`] from a 32-byte root key.
    #[inline]
    pub const fn from_bytes(secret: [u8; 32]) -> Self {
        Self { secret }
    }

    /// Derive a [`TrustRoot`] deterministically from a passphrase or organization seed.
    pub fn derive(seed: &[u8]) -> Self {
        let key = crate::crypto::EnvelopeKey::derive_from_secret(seed, b"cauldrun-trust-root-v1");
        Self {
            secret: *key.as_bytes(),
        }
    }

    /// Stable public fingerprint (hex prefix of SHA-256 over the root public commitment) advertised
    /// in mDNS discovery records and pairing QR URIs.
    pub fn fingerprint(&self) -> String {
        let commit = hmac_sha256(&self.secret, b"cauldrun-trust-root-fingerprint-v1");
        commit[..8].iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Cryptographically attest `claims` into an [`AttestedIdentity`].
    pub fn attest(&self, claims: AttestedClaims) -> AttestedIdentity {
        let canonical = claims.canonical_bytes();
        let signature = hmac_sha256(&self.secret, &canonical);
        AttestedIdentity { claims, signature }
    }

    /// Verify an [`AttestedIdentity`]'s signature in constant time and check expiration against
    /// `now_epoch_s` (`expires_at_s == 0` means non-expiring).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::InvalidAttestation`] if the signature fails verification or the
    /// identity is expired.
    pub fn verify(
        &self,
        identity: &AttestedIdentity,
        now_epoch_s: u64,
    ) -> Result<(), ClusterError> {
        let canonical = identity.claims.canonical_bytes();
        let expected = hmac_sha256(&self.secret, &canonical);

        if !constant_time_eq(&expected, &identity.signature) {
            return Err(ClusterError::InvalidAttestation {
                message: format!(
                    "cryptographic attestation signature invalid for node `{}`",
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

impl std::fmt::Debug for TrustRoot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustRoot")
            .field("fingerprint", &self.fingerprint())
            .finish()
    }
}

/// Cryptographically bound identity claims embedded in a worker or storage peer's certificate.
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

    /// Create empty claims with a custom `node_id` and `zone`.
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

    pub(crate) fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.node_id.len());
        out.extend_from_slice(b"cauldrun-claims-v1:");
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
}

/// Signed peer identity carrying [`AttestedClaims`] authenticated by a [`TrustRoot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttestedIdentity {
    /// Attested peer claims.
    pub claims: AttestedClaims,
    /// 32-byte cryptographic MAC/signature binding `claims` to the issuing [`TrustRoot`].
    pub signature: [u8; 32],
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

    #[test]
    fn trust_root_attests_verifies_and_rejects_tampered_or_expired_claims() {
        let root = TrustRoot::derive(b"org-seed-42");
        let claims = AttestedClaims::personal("mac-studio")
            .with_label("gpu", "metal")
            .with_validity(100, 500);

        let id = root.attest(claims);
        assert!(root.verify(&id, 250).is_ok());

        // Expired identity fails.
        assert!(matches!(
            root.verify(&id, 501),
            Err(ClusterError::InvalidAttestation { .. })
        ));

        // Tampering with zone label breaks signature verification.
        let mut forged = id.clone();
        forged
            .claims
            .labels
            .insert("zone".into(), "foundry-nda".into());
        assert!(matches!(
            root.verify(&forged, 250),
            Err(ClusterError::InvalidAttestation { .. })
        ));

        // Wrong TrustRoot rejects valid identity.
        let other = TrustRoot::derive(b"different-root");
        assert!(matches!(
            other.verify(&id, 250),
            Err(ClusterError::InvalidAttestation { .. })
        ));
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

        // Conflicting zones (`vpc-kms` vs `personal`) fail loudly!
        let conflict = ArtifactPolicy::intersect_all(&[pdk, ArtifactPolicy::default_personal()]);
        assert!(matches!(conflict, Err(ClusterError::PolicyConflict { .. })));
    }
}
