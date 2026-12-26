//! Content-addressed memoized DAG scheduler ([`DagExecutor`], [`DagSpec`], [`DagNode`],
//! [`TaskReceiptCache`], and [`DagNodeReceipt`]) backed by any [`BlobStoreBackend`] (local SSD
//! `LocalCas`, in-memory `BlobStore`, or presigned HTTP/TLS `HttpPresignedCas`).
//!
//! Each DAG node's canonical action key is `sha256(tool_digest, resolved_input_digests,
//! target_triple, policy_digest, params)`:
//! - Unchanged subgraphs hit `100%` zero-compute cache skips across local SSD, LAN peers, and
//!   remote object storage (verifying all output blobs still exist in CAS before returning a hit);
//! - Single-input mutations strictly invalidate only transitive downstream dependents;
//! - Upstream outputs stream to downstream inputs purely by SHA-256 [`BlobDigest`] reference in
//!   CAS (zero re-serialization of large waveforms or mask tiles);
//! - Canonical [`DagNodeReceipt`] bytes directly back deterministic Git `.wrec` replay tracking.
#![forbid(unsafe_code)]

use crate::cas::{BlobStoreBackend, host_target_triple};
use crate::policy::{ArtifactPolicy, RetentionPolicy};
use crate::pull::{ClusterRoutingOptions, PullCoordinator};
use crate::{BlobDigest, ChunkSpec, ClusterCancelToken, ClusterError, ClusterJob};
use cauldrun_core::hash::Sha256;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Instant;

const RECEIPT_MAGIC: &[u8; 4] = b"CWRC";
const RECEIPT_VERSION: u8 = 1;

/// Declarative definition of one deterministic, content-addressed compute node in a [`DagSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagNode {
    /// Unique stable identifier within the DAG (e.g. `"tran_tt"`, `"calc_gain"`, `"drc_tile_0"`).
    pub id: String,
    /// SHA-256 digest of the tool binary, kernel source, or evaluation script executing this node.
    pub tool_digest: BlobDigest,
    /// Target host triple (`"<arch>-<os>"`) separating architecture-dependent outputs.
    pub target_triple: String,
    /// Direct read-only input blobs already stored in CAS.
    pub input_blobs: Vec<BlobDigest>,
    /// Upstream [`DagNode::id`]s whose output blobs flow into this node's resolved inputs.
    pub dependencies: Vec<String>,
    /// Opaque node parameters (corner parameters, `calcVal` expression, tile bounds, etc.).
    pub params: Vec<u8>,
    /// Trust-zone policies intersected for this node (and hashed into its canonical action key).
    pub policies: Vec<ArtifactPolicy>,
}

impl DagNode {
    /// Create a new [`DagNode`] targeting the local host triple with default personal policy.
    pub fn new(id: impl Into<String>, tool_digest: BlobDigest) -> Self {
        Self {
            id: id.into(),
            tool_digest,
            target_triple: host_target_triple(),
            input_blobs: Vec::new(),
            dependencies: Vec::new(),
            params: Vec::new(),
            policies: Vec::new(),
        }
    }

    /// Override the target triple (`"<arch>-<os>"`).
    #[must_use]
    pub fn with_target_triple(mut self, triple: impl Into<String>) -> Self {
        self.target_triple = triple.into();
        self
    }

    /// Attach direct read-only input blob digests.
    #[must_use]
    pub fn with_inputs(mut self, inputs: Vec<BlobDigest>) -> Self {
        self.input_blobs = inputs;
        self
    }

    /// Declare upstream dependency node IDs whose output blobs feed this node.
    #[must_use]
    pub fn with_dependencies(mut self, deps: Vec<String>) -> Self {
        self.dependencies = deps;
        self
    }

    /// Attach opaque serialized node parameters.
    #[must_use]
    pub fn with_params(mut self, params: Vec<u8>) -> Self {
        self.params = params;
        self
    }

    /// Attach trust-zone [`ArtifactPolicy`] constraints.
    #[must_use]
    pub fn with_policies(mut self, policies: Vec<ArtifactPolicy>) -> Self {
        self.policies = policies;
        self
    }
}

/// Complete dependency graph submitted to [`DagExecutor`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagSpec {
    /// Nodes composing this DAG (order-independent; topologically sorted deterministically).
    pub nodes: Vec<DagNode>,
}

impl DagSpec {
    /// Create a [`DagSpec`] from a list of [`DagNode`]s.
    pub fn new(nodes: Vec<DagNode>) -> Self {
        Self { nodes }
    }

    /// Validate uniqueness, dependency existence, and acyclicity, partitioning node indices into
    /// parallel topological waves (wave `k` depends only on waves `< k`).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] on duplicate IDs or missing dependencies, or
    /// [`ClusterError::CyclicDag`] if a dependency cycle exists.
    pub fn topological_waves(&self) -> Result<Vec<Vec<usize>>, ClusterError> {
        let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(self.nodes.len());

        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id.is_empty() {
                return Err(ClusterError::Protocol {
                    message: "DAG node id must not be empty".into(),
                });
            }
            if id_to_idx.insert(node.id.as_str(), idx).is_some() {
                return Err(ClusterError::Protocol {
                    message: format!("duplicate DAG node id `{}`", node.id),
                });
            }
        }

        let n = self.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (idx, node) in self.nodes.iter().enumerate() {
            let mut seen_deps = HashSet::new();

            for dep_id in &node.dependencies {
                let Some(&dep_idx) = id_to_idx.get(dep_id.as_str()) else {
                    return Err(ClusterError::Protocol {
                        message: format!(
                            "DAG node `{}` depends on unknown node `{dep_id}`",
                            node.id
                        ),
                    });
                };
                if dep_idx == idx {
                    return Err(ClusterError::CyclicDag {
                        message: format!("DAG node `{}` depends on itself", node.id),
                    });
                }
                if seen_deps.insert(dep_idx) {
                    indegree[idx] += 1;
                    dependents[dep_idx].push(idx);
                }
            }
        }

        let mut ready: BTreeSet<(String, usize)> = BTreeSet::new();
        for (idx, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                ready.insert((self.nodes[idx].id.clone(), idx));
            }
        }

        let mut waves = Vec::new();
        let mut visited = 0usize;

        while !ready.is_empty() {
            let current: Vec<usize> = std::mem::take(&mut ready)
                .into_iter()
                .map(|(_, idx)| idx)
                .collect();

            for &idx in &current {
                visited += 1;
                for &child in &dependents[idx] {
                    indegree[child] -= 1;
                    if indegree[child] == 0 {
                        ready.insert((self.nodes[child].id.clone(), child));
                    }
                }
            }

            waves.push(current);
        }

        if visited != n {
            return Err(ClusterError::CyclicDag {
                message: "DAG contains a dependency cycle".into(),
            });
        }

        Ok(waves)
    }
}

/// Output produced by executing one [`DagNode`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagNodeOutput {
    /// Content-addressed SHA-256 digests of output blobs written into CAS (streamed directly into
    /// downstream dependent nodes' `resolved_inputs`).
    pub output_blobs: Vec<BlobDigest>,
    /// Optional compact inline metadata / scalar summary (e.g. `calcVal` scalar bytes).
    pub metadata: Vec<u8>,
}

/// Deterministic, content-addressed execution receipt for one [`DagNode`] (suitable for `.wrec`
/// Git tracking and reproducible replay verification).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagNodeReceipt {
    /// Stable node identifier matching [`DagNode::id`].
    pub node_id: String,
    /// Canonical SHA-256 action key `sha256(tool, resolved_inputs, target_triple, policy, params)`.
    pub action_key: BlobDigest,
    /// Tool binary / script SHA-256 digest.
    pub tool_digest: BlobDigest,
    /// Full resolved input blob digests (direct inputs + upstream dependency outputs in order).
    pub resolved_inputs: Vec<BlobDigest>,
    /// Output blob digests stored in CAS.
    pub output_blobs: Vec<BlobDigest>,
    /// Optional compact inline metadata.
    pub metadata: Vec<u8>,
    /// Target platform triple (`"<arch>-<os>"`).
    pub target_triple: String,
    /// Canonical SHA-256 digest of the intersected [`ArtifactPolicy`].
    pub policy_digest: BlobDigest,
    /// `true` if served directly from [`TaskReceiptCache`] with zero compute.
    pub cache_hit: bool,
    /// Execution time in microseconds (`0` on cache hit).
    pub elapsed_us: u64,
}

impl DagNodeReceipt {
    /// Compute the deterministic SHA-256 digest of this receipt's canonical reproducible fields
    /// (excluding ephemeral `cache_hit` / `elapsed_us` telemetry).
    pub fn receipt_digest(&self) -> BlobDigest {
        BlobDigest::compute(&self.to_canonical_bytes())
    }

    /// Encode this receipt into canonical deterministic binary bytes suitable for `.wrec` files
    /// or content-addressed receipt caches.
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            128 + self.node_id.len()
                + self.target_triple.len()
                + self.metadata.len()
                + (self.resolved_inputs.len() + self.output_blobs.len()) * 32,
        );

        out.extend_from_slice(RECEIPT_MAGIC);
        out.push(RECEIPT_VERSION);
        push_len_bytes(&mut out, self.node_id.as_bytes());
        out.extend_from_slice(self.action_key.as_bytes());
        out.extend_from_slice(self.tool_digest.as_bytes());
        push_len_bytes(&mut out, self.target_triple.as_bytes());
        out.extend_from_slice(self.policy_digest.as_bytes());
        push_digests(&mut out, &self.resolved_inputs);
        push_digests(&mut out, &self.output_blobs);
        push_len_bytes(&mut out, &self.metadata);

        out
    }

    /// Decode a [`DagNodeReceipt`] from canonical bytes produced by [`Self::to_canonical_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the header is invalid, truncated, or has trailing
    /// bytes.
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, ClusterError> {
        let mut pos = 0usize;

        if take_slice(bytes, &mut pos, 4)? != RECEIPT_MAGIC {
            return Err(ClusterError::Protocol {
                message: "invalid DagNodeReceipt magic".into(),
            });
        }
        if take_slice(bytes, &mut pos, 1)?[0] != RECEIPT_VERSION {
            return Err(ClusterError::Protocol {
                message: "unsupported DagNodeReceipt version".into(),
            });
        }

        let node_id = take_string(bytes, &mut pos)?;
        let action_key = take_digest(bytes, &mut pos)?;
        let tool_digest = take_digest(bytes, &mut pos)?;
        let target_triple = take_string(bytes, &mut pos)?;
        let policy_digest = take_digest(bytes, &mut pos)?;
        let resolved_inputs = take_digests(bytes, &mut pos)?;
        let output_blobs = take_digests(bytes, &mut pos)?;
        let metadata = take_len_bytes(bytes, &mut pos)?;

        if pos != bytes.len() {
            return Err(ClusterError::Protocol {
                message: "trailing bytes in DagNodeReceipt".into(),
            });
        }

        Ok(Self {
            node_id,
            action_key,
            tool_digest,
            resolved_inputs,
            output_blobs,
            metadata,
            target_triple,
            policy_digest,
            cache_hit: true,
            elapsed_us: 0,
        })
    }
}

/// Summary report returned by [`DagExecutor::execute_local`] and
/// [`DagExecutor::execute_on_cluster`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagExecutionReport {
    /// Deterministic per-node receipts keyed by [`DagNode::id`].
    pub receipts: BTreeMap<String, DagNodeReceipt>,
    /// Number of nodes satisfied with zero compute via [`TaskReceiptCache`].
    pub cache_hits: usize,
    /// Number of nodes freshly executed.
    pub executed_nodes: usize,
}

/// Thread-safe content-addressed action-key receipt cache mapping `action_key -> DagNodeReceipt`,
/// optionally backed by any [`BlobStoreBackend`] (local SSD `LocalCas` or remote HTTP CAS).
#[derive(Default)]
pub struct TaskReceiptCache {
    index: RwLock<HashMap<BlobDigest, DagNodeReceipt>>,
}

impl std::fmt::Debug for TaskReceiptCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = self.index.read().unwrap_or_else(|e| e.into_inner()).len();
        f.debug_struct("TaskReceiptCache")
            .field("entries", &len)
            .finish()
    }
}

impl TaskReceiptCache {
    /// Create an empty [`TaskReceiptCache`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up a cached [`DagNodeReceipt`] for `action_key`, verifying that every referenced
    /// output blob still exists in `cas` before reporting a cache hit.
    pub fn get_verified(
        &self,
        action_key: &BlobDigest,
        cas: &dyn BlobStoreBackend,
    ) -> Option<DagNodeReceipt> {
        let candidate = {
            let guard = self.index.read().unwrap_or_else(|e| e.into_inner());
            guard.get(action_key)?.clone()
        };

        // Ensure GC has not evicted any output blob referenced by this receipt.
        if !candidate.output_blobs.iter().all(|d| cas.contains(d)) {
            let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(action_key);
            return None;
        }

        let mut hit = candidate;
        hit.cache_hit = true;
        hit.elapsed_us = 0;
        Some(hit)
    }

    /// Insert a completed [`DagNodeReceipt`] into the cache and persist its canonical bytes into
    /// `cas`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError`] if persisting receipt bytes into `cas` fails.
    pub fn put(
        &self,
        receipt: DagNodeReceipt,
        cas: &dyn BlobStoreBackend,
    ) -> Result<BlobDigest, ClusterError> {
        let bytes = receipt.to_canonical_bytes();
        let receipt_digest = BlobDigest::compute(&bytes);
        cas.put_verified(receipt_digest, bytes)?;

        let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(receipt.action_key, receipt);
        Ok(receipt_digest)
    }

    /// Load a previously stored receipt directly from `cas` by its `receipt_digest` and index it
    /// under its `action_key`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if the receipt blob is missing or malformed.
    pub fn hydrate_from_cas(
        &self,
        receipt_digest: &BlobDigest,
        cas: &dyn BlobStoreBackend,
    ) -> Result<DagNodeReceipt, ClusterError> {
        let raw = cas
            .get(receipt_digest)?
            .ok_or_else(|| ClusterError::Protocol {
                message: format!("receipt blob {receipt_digest} not found in CAS"),
            })?;
        let receipt = DagNodeReceipt::from_canonical_bytes(&raw)?;

        let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(receipt.action_key, receipt.clone());
        Ok(receipt)
    }

    /// Number of cached action receipts currently indexed.
    pub fn len(&self) -> usize {
        self.index.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Return `true` when no receipts are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Compute the deterministic canonical SHA-256 digest of an [`ArtifactPolicy`].
pub fn canonical_policy_digest(policy: &ArtifactPolicy) -> BlobDigest {
    let mut h = Sha256::new();
    h.update(b"cauldrun-policy-v1:");

    h.update(&(policy.compute_selector.required.len() as u64).to_le_bytes());
    for (k, v) in &policy.compute_selector.required {
        h.update_len_prefixed(k.as_bytes());
        h.update_len_prefixed(v.as_bytes());
    }

    h.update(&(policy.storage_selector.required.len() as u64).to_le_bytes());
    for (k, v) in &policy.storage_selector.required {
        h.update_len_prefixed(k.as_bytes());
        h.update_len_prefixed(v.as_bytes());
    }

    match policy.retention {
        RetentionPolicy::DiskCache { max_ttl } => {
            h.update(&[0u8]);
            h.update(&max_ttl.map_or(u64::MAX, |d| d.as_secs()).to_le_bytes());
        }
        RetentionPolicy::RamOnly { ttl_job_end } => {
            h.update(&[1u8, u8::from(ttl_job_end)]);
        }
    }

    h.update(&[u8::from(policy.require_envelope_encryption)]);
    h.update(&(policy.allowed_key_zones.len() as u64).to_le_bytes());
    for zone in &policy.allowed_key_zones {
        h.update_len_prefixed(zone.as_bytes());
    }

    BlobDigest::from_bytes(h.finalize())
}

/// Compute the canonical content-addressed memoization key for a [`DagNode`] given its
/// `resolved_inputs` (direct inputs + upstream dependency output digests) and `policy_digest`.
pub fn compute_dag_action_key(
    tool_digest: BlobDigest,
    resolved_inputs: &[BlobDigest],
    target_triple: &str,
    policy_digest: BlobDigest,
    params: &[u8],
) -> BlobDigest {
    let mut h = Sha256::new();
    h.update(b"cauldrun-dag-action-v1:");
    h.update(tool_digest.as_bytes());
    h.update(&(resolved_inputs.len() as u64).to_le_bytes());
    for d in resolved_inputs {
        h.update(d.as_bytes());
    }
    h.update_len_prefixed(target_triple.as_bytes());
    h.update(policy_digest.as_bytes());
    h.update_len_prefixed(params);

    BlobDigest::from_bytes(h.finalize())
}

/// Dependency-aware, content-addressed memoizing DAG executor running either locally (parallel
/// waves over threads) or distributed across TLS 1.3 mTLS [`PullCoordinator`] workers.
pub struct DagExecutor {
    cas: Arc<dyn BlobStoreBackend>,
    cache: Arc<TaskReceiptCache>,
}

impl DagExecutor {
    /// Create a [`DagExecutor`] backed by `cas` and `cache`.
    pub fn new(cas: Arc<dyn BlobStoreBackend>, cache: Arc<TaskReceiptCache>) -> Self {
        Self { cas, cache }
    }

    /// Borrow the backing [`BlobStoreBackend`].
    #[inline]
    pub fn cas(&self) -> &Arc<dyn BlobStoreBackend> {
        &self.cas
    }

    /// Borrow the [`TaskReceiptCache`].
    #[inline]
    pub fn cache(&self) -> &Arc<TaskReceiptCache> {
        &self.cache
    }

    /// Execute `dag` locally with parallel wave execution, instant zero-compute CAS memoization,
    /// and strict downstream-only invalidation.
    ///
    /// `runner` receives `(&DagNode, resolved_inputs: &[BlobDigest], cas: &dyn BlobStoreBackend)`
    /// and returns a [`DagNodeOutput`] whose `output_blobs` are already stored in `cas`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::CyclicDag`], [`ClusterError::PolicyConflict`],
    /// [`ClusterError::Cancelled`], or any error returned by `runner`.
    pub fn execute_local<F>(
        &self,
        dag: &DagSpec,
        cancel: &ClusterCancelToken,
        runner: F,
    ) -> Result<DagExecutionReport, ClusterError>
    where
        F: Fn(
                &DagNode,
                &[BlobDigest],
                &dyn BlobStoreBackend,
            ) -> Result<DagNodeOutput, ClusterError>
            + Sync,
    {
        let waves = dag.topological_waves()?;
        let mut receipts: BTreeMap<String, DagNodeReceipt> = BTreeMap::new();
        let mut cache_hits = 0usize;
        let mut executed_nodes = 0usize;

        for wave in waves {
            if cancel.is_cancelled() {
                return Err(ClusterError::Cancelled);
            }

            // Prepare resolved inputs & canonical action keys for every node in this wave.
            let mut prepared = Vec::with_capacity(wave.len());
            for node_idx in wave {
                let node = &dag.nodes[node_idx];
                let effective_policy = ArtifactPolicy::intersect_all(&node.policies)?;
                let policy_digest = canonical_policy_digest(&effective_policy);
                let resolved_inputs = resolve_node_inputs(node, &receipts);
                let action_key = compute_dag_action_key(
                    node.tool_digest,
                    &resolved_inputs,
                    &node.target_triple,
                    policy_digest,
                    &node.params,
                );

                prepared.push((node, resolved_inputs, policy_digest, action_key));
            }

            let cas_ref = self.cas.as_ref();
            let cache_ref = self.cache.as_ref();
            let runner_ref = &runner;

            let wave_results: Vec<Result<DagNodeReceipt, ClusterError>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(prepared.len());

                for (node, resolved_inputs, policy_digest, action_key) in prepared {
                    handles.push(scope.spawn(move || {
                        if cancel.is_cancelled() {
                            return Err(ClusterError::Cancelled);
                        }

                        if let Some(mut hit) = cache_ref.get_verified(&action_key, cas_ref) {
                            hit.node_id = node.id.clone();
                            return Ok(hit);
                        }

                        let t0 = Instant::now();
                        let out = runner_ref(node, &resolved_inputs, cas_ref)?;
                        let elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

                        let receipt = DagNodeReceipt {
                            node_id: node.id.clone(),
                            action_key,
                            tool_digest: node.tool_digest,
                            resolved_inputs,
                            output_blobs: out.output_blobs,
                            metadata: out.metadata,
                            target_triple: node.target_triple.clone(),
                            policy_digest,
                            cache_hit: false,
                            elapsed_us,
                        };
                        cache_ref.put(receipt.clone(), cas_ref)?;
                        Ok(receipt)
                    }));
                }

                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(ClusterError::Protocol {
                                message: "DAG local wave worker thread panicked".into(),
                            })
                        })
                    })
                    .collect()
            });

            for res in wave_results {
                let receipt = res?;
                if receipt.cache_hit {
                    cache_hits += 1;
                } else {
                    executed_nodes += 1;
                }
                receipts.insert(receipt.node_id.clone(), receipt);
            }
        }

        Ok(DagExecutionReport {
            receipts,
            cache_hits,
            executed_nodes,
        })
    }

    /// Execute `dag` across TLS 1.3 mTLS [`PullCoordinator`] workers, skipping cached subgraphs
    /// with zero network traffic and storing worker chunk outputs straight into CAS as downstream
    /// inputs.
    ///
    /// Each executed node submits a single chunk whose `blob_digests` are `resolved_inputs` and
    /// whose `payload` is `node.params`; the worker's returned byte payload is stored into `cas`
    /// as the node's single output blob (directly feeding downstream dependent nodes!).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::CyclicDag`], [`ClusterError::PolicyConflict`],
    /// [`ClusterError::NoEligibleWorkers`], [`ClusterError::Cancelled`], or transport errors.
    pub fn execute_on_cluster(
        &self,
        dag: &DagSpec,
        coordinator: &PullCoordinator,
        routing: &ClusterRoutingOptions,
        cancel: &ClusterCancelToken,
    ) -> Result<DagExecutionReport, ClusterError> {
        let waves = dag.topological_waves()?;
        let mut receipts: BTreeMap<String, DagNodeReceipt> = BTreeMap::new();
        let mut cache_hits = 0usize;
        let mut executed_nodes = 0usize;

        for wave in waves {
            if cancel.is_cancelled() {
                return Err(ClusterError::Cancelled);
            }

            // Group uncached nodes by intersected policy digest so each wave executes in parallel
            // across policy-eligible workers.
            struct PendingClusterNode<'a> {
                node: &'a DagNode,
                resolved_inputs: Vec<BlobDigest>,
                policy_digest: BlobDigest,
                action_key: BlobDigest,
            }

            type PolicyWaveGroup<'a> = (Vec<ArtifactPolicy>, Vec<PendingClusterNode<'a>>);

            let mut uncached_by_policy: BTreeMap<BlobDigest, PolicyWaveGroup<'_>> = BTreeMap::new();

            for node_idx in wave {
                let node = &dag.nodes[node_idx];
                let effective_policy = ArtifactPolicy::intersect_all(&node.policies)?;
                let policy_digest = canonical_policy_digest(&effective_policy);
                let resolved_inputs = resolve_node_inputs(node, &receipts);
                let action_key = compute_dag_action_key(
                    node.tool_digest,
                    &resolved_inputs,
                    &node.target_triple,
                    policy_digest,
                    &node.params,
                );

                if let Some(mut hit) = self.cache.get_verified(&action_key, self.cas.as_ref()) {
                    hit.node_id = node.id.clone();
                    cache_hits += 1;
                    receipts.insert(hit.node_id.clone(), hit);
                    continue;
                }

                uncached_by_policy
                    .entry(policy_digest)
                    .or_insert_with(|| (node.policies.clone(), Vec::new()))
                    .1
                    .push(PendingClusterNode {
                        node,
                        resolved_inputs,
                        policy_digest,
                        action_key,
                    });
            }

            for (_policy_key, (policies, group)) in uncached_by_policy {
                let mut chunks = Vec::with_capacity(group.len());
                let mut blobs: HashMap<BlobDigest, Arc<[u8]>> = HashMap::new();

                for (slot, pending) in group.iter().enumerate() {
                    for &digest in &pending.resolved_inputs {
                        if let std::collections::hash_map::Entry::Vacant(slot_entry) =
                            blobs.entry(digest)
                        {
                            let bytes =
                                self.cas
                                    .get(&digest)?
                                    .ok_or_else(|| ClusterError::Protocol {
                                        message: format!(
                                            "DAG node `{}` references missing CAS blob {digest}",
                                            pending.node.id
                                        ),
                                    })?;
                            slot_entry.insert(bytes);
                        }
                    }

                    chunks.push(ChunkSpec::with_blobs(
                        slot as u64,
                        pending.resolved_inputs.clone(),
                        pending.node.params.clone(),
                    ));
                }

                let mut job = ClusterJob::new(0xDA6_2026, chunks);
                job.blobs = blobs;

                let t0 = Instant::now();
                let report = coordinator.submit_job_with_routing(
                    &job,
                    &policies,
                    routing,
                    cancel,
                    |_| {},
                )?;
                let wave_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

                for (pending, chunk_res) in group.into_iter().zip(report.results) {
                    let out_digest = BlobDigest::compute(&chunk_res.payload);
                    self.cas.put_verified(out_digest, chunk_res.payload)?;

                    let receipt = DagNodeReceipt {
                        node_id: pending.node.id.clone(),
                        action_key: pending.action_key,
                        tool_digest: pending.node.tool_digest,
                        resolved_inputs: pending.resolved_inputs,
                        output_blobs: vec![out_digest],
                        metadata: Vec::new(),
                        target_triple: pending.node.target_triple.clone(),
                        policy_digest: pending.policy_digest,
                        cache_hit: false,
                        elapsed_us: wave_elapsed_us,
                    };
                    self.cache.put(receipt.clone(), self.cas.as_ref())?;
                    executed_nodes += 1;
                    receipts.insert(receipt.node_id.clone(), receipt);
                }
            }
        }

        Ok(DagExecutionReport {
            receipts,
            cache_hits,
            executed_nodes,
        })
    }
}

fn resolve_node_inputs(
    node: &DagNode,
    receipts: &BTreeMap<String, DagNodeReceipt>,
) -> Vec<BlobDigest> {
    let mut resolved = node.input_blobs.clone();

    for dep_id in &node.dependencies {
        if let Some(upstream) = receipts.get(dep_id) {
            resolved.extend_from_slice(&upstream.output_blobs);
        }
    }

    resolved
}

fn push_len_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn push_digests(out: &mut Vec<u8>, digests: &[BlobDigest]) {
    out.extend_from_slice(&(digests.len() as u32).to_le_bytes());
    for d in digests {
        out.extend_from_slice(d.as_bytes());
    }
}

fn take_slice<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], ClusterError> {
    let end = pos.checked_add(n).ok_or_else(|| ClusterError::Protocol {
        message: "DAG receipt cursor overflow".into(),
    })?;
    if end > bytes.len() {
        return Err(ClusterError::Protocol {
            message: "truncated DagNodeReceipt".into(),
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

fn take_string(bytes: &[u8], pos: &mut usize) -> Result<String, ClusterError> {
    let raw = take_len_bytes(bytes, pos)?;
    String::from_utf8(raw).map_err(|_| ClusterError::Protocol {
        message: "invalid UTF-8 in DagNodeReceipt".into(),
    })
}

fn take_digest(bytes: &[u8], pos: &mut usize) -> Result<BlobDigest, ClusterError> {
    let mut out = [0u8; 32];
    out.copy_from_slice(take_slice(bytes, pos, 32)?);
    Ok(BlobDigest::from_bytes(out))
}

fn take_digests(bytes: &[u8], pos: &mut usize) -> Result<Vec<BlobDigest>, ClusterError> {
    let count = u32::from_le_bytes(take_slice(bytes, pos, 4)?.try_into().unwrap()) as usize;
    if count.saturating_mul(32) > bytes.len().saturating_sub(*pos) {
        return Err(ClusterError::Protocol {
            message: "DAG receipt digest count exceeds payload".into(),
        });
    }

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(take_digest(bytes, pos)?);
    }
    Ok(out)
}
