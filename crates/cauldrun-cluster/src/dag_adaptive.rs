//! Conditional early-exit branching and dynamic `Ask/Tell` adaptive execution extensions for
//! [`DagExecutor`].
//!
//! Enables Maestro-style worst-corner screening (`SYS05b` early-exit / selective node pruning)
//! and `minimancer` Bayesian-optimization / `6σ` adaptive sampling loops where an adaptive
//! controller inspects completed wave outputs and dynamically appends new [`DagNode`]s across
//! bounded rounds while preserving incremental acyclicity validation and 100% content-addressed
//! [`TaskReceiptCache`] memoization.
#![forbid(unsafe_code)]

use crate::cas::BlobStoreBackend;
use crate::dag::{
    DagExecutionReport, DagExecutor, DagNode, DagNodeOutput, DagNodeReceipt, DagSpec,
    canonical_policy_digest, compute_dag_action_key, resolve_node_inputs,
};
use crate::policy::ArtifactPolicy;
use crate::pull::{ClusterRoutingOptions, PullCoordinator};
use crate::{BlobDigest, ChunkSpec, ClusterCancelToken, ClusterError, ClusterJob};
use cauldrun_scheduler::WorkScheduler;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Instant;

/// Branching decision returned by a conditional DAG evaluator after each completed wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DagBranchDecision {
    /// Proceed normally to the remaining downstream waves.
    Continue,
    /// Skip the listed unexecuted node IDs (and all of their transitive unexecuted dependents)
    /// while continuing execution of any remaining independent branches.
    SkipNodes(Vec<String>),
    /// Immediately terminate execution without running any remaining downstream waves, marking
    /// all unexecuted pending nodes as skipped and recording `reason` in [`AdaptiveDagReport`].
    EarlyExit {
        /// Human-readable diagnostic explaining why screening or branching halted early.
        reason: String,
    },
}

/// Control action returned by an adaptive `Ask/Tell` controller after each executed wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdaptiveDagAction {
    /// Make no graph modifications and continue executing any remaining pending waves (finishing
    /// cleanly if no pending nodes remain).
    Continue,
    /// Incrementally validate (uniqueness, dependency existence, acyclicity) and append new
    /// [`DagNode`]s to the live execution graph.
    AppendNodes(Vec<DagNode>),
    /// Skip the listed unexecuted node IDs (and their transitive unexecuted dependents) and
    /// continue executing remaining ready waves.
    SkipNodes(Vec<String>),
    /// Immediately abort remaining unexecuted nodes, mark them skipped, and record `reason`.
    EarlyExit {
        /// Human-readable diagnostic explaining the early termination.
        reason: String,
    },
    /// Signal normal adaptive convergence and finish cleanly (marking any remaining unexecuted
    /// nodes as skipped without setting `early_exit_reason`).
    Complete,
}

/// Read-only snapshot of completed DAG state presented to conditional evaluators and adaptive
/// `Ask/Tell` controllers after each executed wave.
pub struct AdaptiveWaveSnapshot<'a> {
    /// Zero-based wave / round index that just completed.
    pub round: usize,
    /// Node IDs completed during this wave (in deterministic canonical order).
    pub completed_wave_nodes: Vec<String>,
    /// All completed node receipts accumulated so far across all rounds (cached and fresh).
    pub receipts: &'a BTreeMap<String, DagNodeReceipt>,
    /// Node IDs skipped so far across the DAG.
    pub skipped_nodes: &'a BTreeSet<String>,
    /// Remaining unexecuted node IDs currently pending in the DAG (in canonical order).
    pub pending_nodes: Vec<String>,
    /// Backing content-addressed blob store for inspecting completed node outputs.
    pub cas: &'a dyn BlobStoreBackend,
}

impl std::fmt::Debug for AdaptiveWaveSnapshot<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdaptiveWaveSnapshot")
            .field("round", &self.round)
            .field("completed_wave_nodes", &self.completed_wave_nodes)
            .field("receipt_count", &self.receipts.len())
            .field("skipped_nodes", &self.skipped_nodes)
            .field("pending_nodes", &self.pending_nodes)
            .finish()
    }
}

impl<'a> AdaptiveWaveSnapshot<'a> {
    /// Look up the [`DagNodeReceipt`] for a completed `node_id`.
    #[inline]
    pub fn receipt(&self, node_id: &str) -> Option<&'a DagNodeReceipt> {
        self.receipts.get(node_id)
    }

    /// Fetch the `blob_idx`-th output blob produced by completed node `node_id` from CAS.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError`] if reading from the backing CAS store fails.
    pub fn read_node_output(
        &self,
        node_id: &str,
        blob_idx: usize,
    ) -> Result<Option<Arc<[u8]>>, ClusterError> {
        let Some(receipt) = self.receipts.get(node_id) else {
            return Ok(None);
        };
        let Some(digest) = receipt.output_blobs.get(blob_idx) else {
            return Ok(None);
        };

        self.cas.get(digest)
    }
}

/// Summary report returned by conditional and adaptive [`DagExecutor`] executions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptiveDagReport {
    /// Deterministic per-node receipts keyed by [`DagNode::id`] for every executed or cached node.
    pub receipts: BTreeMap<String, DagNodeReceipt>,
    /// Number of nodes satisfied with zero compute via [`crate::TaskReceiptCache`].
    pub cache_hits: usize,
    /// Number of nodes freshly executed.
    pub executed_nodes: usize,
    /// Sorted node IDs skipped via `SkipNodes`, transitive dependency pruning, or `EarlyExit`.
    pub skipped_nodes: Vec<String>,
    /// Diagnostic reason string populated when terminated via `EarlyExit`.
    pub early_exit_reason: Option<String>,
    /// Total topological waves / adaptive rounds executed.
    pub rounds_executed: usize,
    /// Total new [`DagNode`]s dynamically appended via [`AdaptiveDagAction::AppendNodes`].
    pub appended_nodes: usize,
}

impl AdaptiveDagReport {
    /// Convert this adaptive report's completed receipts and counters into a standard
    /// [`DagExecutionReport`].
    pub fn to_dag_execution_report(&self) -> DagExecutionReport {
        DagExecutionReport {
            receipts: self.receipts.clone(),
            cache_hits: self.cache_hits,
            executed_nodes: self.executed_nodes,
        }
    }
}

/// Incremental validated DAG state machine shared by local, cluster-pull, and simulated adaptive
/// DAG executors.
pub(crate) struct AdaptiveDagState {
    all_nodes: BTreeMap<String, DagNode>,
    pending: BTreeMap<String, DagNode>,
    completed: BTreeSet<String>,
    skipped: BTreeSet<String>,
    appended_nodes: usize,
}

impl AdaptiveDagState {
    pub(crate) fn new(initial_dag: &DagSpec) -> Result<Self, ClusterError> {
        let _ = initial_dag.topological_waves()?;

        let mut all_nodes = BTreeMap::new();
        let mut pending = BTreeMap::new();

        for node in &initial_dag.nodes {
            all_nodes.insert(node.id.clone(), node.clone());
            pending.insert(node.id.clone(), node.clone());
        }

        Ok(Self {
            all_nodes,
            pending,
            completed: BTreeSet::new(),
            skipped: BTreeSet::new(),
            appended_nodes: 0,
        })
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    #[inline]
    pub(crate) fn skipped_set(&self) -> &BTreeSet<String> {
        &self.skipped
    }

    #[inline]
    pub(crate) fn skipped_vec(&self) -> Vec<String> {
        self.skipped.iter().cloned().collect()
    }

    #[inline]
    pub(crate) fn pending_ids(&self) -> Vec<String> {
        self.pending.keys().cloned().collect()
    }

    #[inline]
    pub(crate) fn appended_nodes(&self) -> usize {
        self.appended_nodes
    }

    #[inline]
    pub(crate) fn all_nodes(&self) -> &BTreeMap<String, DagNode> {
        &self.all_nodes
    }

    /// Extract the next canonical ready wave: all pending nodes whose declared dependencies are
    /// already present in `completed`.
    pub(crate) fn take_ready_wave(&mut self) -> Result<Vec<DagNode>, ClusterError> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }

        let ready_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, node)| {
                node.dependencies
                    .iter()
                    .all(|dep| self.completed.contains(dep))
            })
            .map(|(id, _)| id.clone())
            .collect();

        if ready_ids.is_empty() {
            return Err(ClusterError::CyclicDag {
                message: "pending adaptive DAG nodes have unsatisfied or cyclic dependencies"
                    .into(),
            });
        }

        let mut wave = Vec::with_capacity(ready_ids.len());
        for id in ready_ids {
            if let Some(node) = self.pending.remove(&id) {
                wave.push(node);
            }
        }

        Ok(wave)
    }

    /// Record every node ID in `completed_wave` as finished.
    pub(crate) fn mark_wave_completed(&mut self, completed_wave: &[String]) {
        for id in completed_wave {
            self.completed.insert(id.clone());
        }
    }

    /// Skip `node_ids` and all transitive unexecuted dependents currently in `pending`.
    pub(crate) fn skip_nodes(&mut self, node_ids: &[String]) -> Result<(), ClusterError> {
        let mut queue: Vec<String> = Vec::with_capacity(node_ids.len());

        for id in node_ids {
            if !self.all_nodes.contains_key(id) {
                return Err(ClusterError::Protocol {
                    message: format!("cannot skip unknown DAG node `{id}`"),
                });
            }

            if self.completed.contains(id) || self.skipped.contains(id) {
                continue;
            }

            if self.pending.remove(id).is_some() {
                self.skipped.insert(id.clone());
                queue.push(id.clone());
            }
        }

        // Propagate skips transitively to any pending node depending on a skipped node.
        while !queue.is_empty() {
            let mut next_queue = Vec::new();
            let newly_skipped: Vec<String> = self
                .pending
                .iter()
                .filter(|(_, node)| {
                    node.dependencies
                        .iter()
                        .any(|dep| self.skipped.contains(dep))
                })
                .map(|(id, _)| id.clone())
                .collect();

            for id in newly_skipped {
                self.pending.remove(&id);
                if self.skipped.insert(id.clone()) {
                    next_queue.push(id);
                }
            }

            queue = next_queue;
        }

        Ok(())
    }

    /// Mark all remaining unexecuted pending nodes as skipped.
    pub(crate) fn skip_all_pending(&mut self) {
        let remaining = std::mem::take(&mut self.pending);
        for (id, _) in remaining {
            self.skipped.insert(id);
        }
    }

    /// Incrementally validate and append `new_nodes` to the live DAG.
    pub(crate) fn append_nodes(&mut self, new_nodes: Vec<DagNode>) -> Result<(), ClusterError> {
        if new_nodes.is_empty() {
            return Ok(());
        }

        let mut batch_ids: HashSet<&str> = HashSet::with_capacity(new_nodes.len());

        for node in &new_nodes {
            if node.id.is_empty() {
                return Err(ClusterError::Protocol {
                    message: "appended DAG node id must not be empty".into(),
                });
            }

            if self.all_nodes.contains_key(&node.id) || !batch_ids.insert(node.id.as_str()) {
                return Err(ClusterError::Protocol {
                    message: format!("duplicate appended DAG node id `{}`", node.id),
                });
            }
        }

        for node in &new_nodes {
            for dep in &node.dependencies {
                if dep == &node.id {
                    return Err(ClusterError::CyclicDag {
                        message: format!("appended DAG node `{}` depends on itself", node.id),
                    });
                }

                if self.skipped.contains(dep) {
                    return Err(ClusterError::Protocol {
                        message: format!(
                            "appended DAG node `{}` depends on skipped node `{dep}`",
                            node.id
                        ),
                    });
                }

                let exists = self.completed.contains(dep)
                    || self.pending.contains_key(dep)
                    || batch_ids.contains(dep.as_str());

                if !exists {
                    return Err(ClusterError::Protocol {
                        message: format!(
                            "appended DAG node `{}` depends on unknown node `{dep}`",
                            node.id
                        ),
                    });
                }
            }
        }

        // Verify acyclicity over `(pending U new_nodes)` via Kahn's algorithm before mutating state.
        validate_pending_acyclicity(&self.pending, &new_nodes, &self.completed)?;

        let added = new_nodes.len();
        for node in new_nodes {
            self.all_nodes.insert(node.id.clone(), node.clone());
            self.pending.insert(node.id.clone(), node);
        }
        self.appended_nodes += added;

        Ok(())
    }
}

fn validate_pending_acyclicity(
    existing_pending: &BTreeMap<String, DagNode>,
    new_nodes: &[DagNode],
    completed: &BTreeSet<String>,
) -> Result<(), ClusterError> {
    let total = existing_pending.len() + new_nodes.len();
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(total);
    let mut nodes: Vec<&DagNode> = Vec::with_capacity(total);

    for node in existing_pending.values() {
        id_to_idx.insert(node.id.as_str(), nodes.len());
        nodes.push(node);
    }

    for node in new_nodes {
        id_to_idx.insert(node.id.as_str(), nodes.len());
        nodes.push(node);
    }

    let mut indegree = vec![0usize; total];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); total];

    for (idx, node) in nodes.iter().enumerate() {
        let mut seen = HashSet::new();

        for dep in &node.dependencies {
            if completed.contains(dep) {
                continue;
            }

            let Some(&dep_idx) = id_to_idx.get(dep.as_str()) else {
                return Err(ClusterError::Protocol {
                    message: format!("DAG node `{}` depends on missing node `{dep}`", node.id),
                });
            };

            if dep_idx == idx {
                return Err(ClusterError::CyclicDag {
                    message: format!("DAG node `{}` depends on itself", node.id),
                });
            }

            if seen.insert(dep_idx) {
                indegree[idx] += 1;
                dependents[dep_idx].push(idx);
            }
        }
    }

    let mut ready: Vec<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(i, &deg)| (deg == 0).then_some(i))
        .collect();
    let mut visited = 0usize;

    while let Some(idx) = ready.pop() {
        visited += 1;
        for &child in &dependents[idx] {
            indegree[child] -= 1;
            if indegree[child] == 0 {
                ready.push(child);
            }
        }
    }

    if visited != total {
        return Err(ClusterError::CyclicDag {
            message: "appended DAG nodes introduce a dependency cycle".into(),
        });
    }

    Ok(())
}

impl DagExecutor {
    /// Execute `dag` locally wave-by-wave while evaluating a conditional branch decision after
    /// each completed wave when downstream pending nodes remain.
    ///
    /// Designed for worst-corner screening workflows (e.g. `SYS05b`) where failing a cheap
    /// screening wave skips downstream signoff branches or early-exits the entire DAG cleanly
    /// while preserving full [`crate::TaskReceiptCache`] memoization across replays.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::CyclicDag`], [`ClusterError::PolicyConflict`],
    /// [`ClusterError::Cancelled`], [`ClusterError::Protocol`], or any error returned by
    /// `runner` or `decide`.
    pub fn execute_local_conditional<F, D>(
        &self,
        dag: &DagSpec,
        cancel: &ClusterCancelToken,
        runner: F,
        mut decide: D,
    ) -> Result<AdaptiveDagReport, ClusterError>
    where
        F: Fn(
                &DagNode,
                &[BlobDigest],
                &dyn BlobStoreBackend,
            ) -> Result<DagNodeOutput, ClusterError>
            + Sync,
        D: FnMut(&AdaptiveWaveSnapshot<'_>) -> Result<DagBranchDecision, ClusterError>,
    {
        let max_rounds = dag.nodes.len().max(1);

        self.execute_adaptive_local(dag, max_rounds, cancel, runner, |snap| {
            if snap.pending_nodes.is_empty() {
                return Ok(AdaptiveDagAction::Complete);
            }

            match decide(snap)? {
                DagBranchDecision::Continue => Ok(AdaptiveDagAction::Continue),
                DagBranchDecision::SkipNodes(ids) => Ok(AdaptiveDagAction::SkipNodes(ids)),
                DagBranchDecision::EarlyExit { reason } => {
                    Ok(AdaptiveDagAction::EarlyExit { reason })
                }
            }
        })
    }

    /// Execute an adaptive `Ask/Tell` DAG locally with dynamic wave-by-wave node appending,
    /// selective skipping, and early-exit branching.
    ///
    /// Convenience alias for [`Self::execute_adaptive_local`].
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::execute_adaptive_local`].
    pub fn execute_adaptive<F, C>(
        &self,
        initial_dag: &DagSpec,
        max_rounds: usize,
        cancel: &ClusterCancelToken,
        runner: F,
        controller: C,
    ) -> Result<AdaptiveDagReport, ClusterError>
    where
        F: Fn(
                &DagNode,
                &[BlobDigest],
                &dyn BlobStoreBackend,
            ) -> Result<DagNodeOutput, ClusterError>
            + Sync,
        C: FnMut(&AdaptiveWaveSnapshot<'_>) -> Result<AdaptiveDagAction, ClusterError>,
    {
        self.execute_adaptive_local(initial_dag, max_rounds, cancel, runner, controller)
    }

    /// Execute an adaptive `Ask/Tell` DAG locally over bounded [`WorkScheduler`] threads,
    /// invoking `controller` after every completed wave to inspect outputs and optionally append
    /// new candidate [`DagNode`]s, skip unexecuted nodes, or early-exit within `max_rounds`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] if `max_rounds == 0`, `max_rounds` is exceeded while
    /// work remains, or an appended/skipped node ID is invalid; [`ClusterError::CyclicDag`] if
    /// initial or appended nodes contain a cycle; [`ClusterError::PolicyConflict`];
    /// [`ClusterError::Cancelled`]; or any error returned by `runner` or `controller`.
    pub fn execute_adaptive_local<F, C>(
        &self,
        initial_dag: &DagSpec,
        max_rounds: usize,
        cancel: &ClusterCancelToken,
        runner: F,
        mut controller: C,
    ) -> Result<AdaptiveDagReport, ClusterError>
    where
        F: Fn(
                &DagNode,
                &[BlobDigest],
                &dyn BlobStoreBackend,
            ) -> Result<DagNodeOutput, ClusterError>
            + Sync,
        C: FnMut(&AdaptiveWaveSnapshot<'_>) -> Result<AdaptiveDagAction, ClusterError>,
    {
        if max_rounds == 0 {
            return Err(ClusterError::Protocol {
                message: "adaptive DAG max_rounds must be >= 1".into(),
            });
        }

        let mut state = AdaptiveDagState::new(initial_dag)?;
        let mut receipts: BTreeMap<String, DagNodeReceipt> = BTreeMap::new();
        let mut cache_hits = 0usize;
        let mut executed_nodes = 0usize;
        let mut rounds_executed = 0usize;
        let mut early_exit_reason = None;

        while state.has_pending() {
            if cancel.is_cancelled() {
                return Err(ClusterError::Cancelled);
            }

            if rounds_executed >= max_rounds {
                return Err(ClusterError::Protocol {
                    message: format!("adaptive DAG exceeded max_rounds limit ({max_rounds})"),
                });
            }

            let wave = state.take_ready_wave()?;
            let mut prepared = Vec::with_capacity(wave.len());

            for node in &wave {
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

            let cas_ref = self.cas().as_ref();
            let cache_ref = self.cache().as_ref();
            let runner_ref = &runner;
            let prepared_ref = &prepared;

            let wave_receipts = WorkScheduler::global()
                .ambient_fast()
                .grain(1)
                .try_map_index(prepared_ref.len(), |idx, _| {
                    let (node, ref resolved_inputs, policy_digest, action_key) = prepared_ref[idx];

                    if cancel.is_cancelled() {
                        return Err(ClusterError::Cancelled);
                    }

                    if let Some(mut hit) = cache_ref.get_verified(&action_key, cas_ref) {
                        hit.node_id = node.id.clone();
                        return Ok(hit);
                    }

                    let t0 = Instant::now();
                    let out = catch_unwind(AssertUnwindSafe(|| {
                        runner_ref(node, resolved_inputs, cas_ref)
                    }))
                    .map_err(|_| ClusterError::Protocol {
                        message: "adaptive DAG local wave worker panicked".into(),
                    })??;
                    let elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

                    let receipt = DagNodeReceipt {
                        node_id: node.id.clone(),
                        action_key,
                        tool_digest: node.tool_digest,
                        resolved_inputs: resolved_inputs.clone(),
                        output_blobs: out.output_blobs,
                        metadata: out.metadata,
                        target_triple: node.target_triple.clone(),
                        policy_digest,
                        cache_hit: false,
                        elapsed_us,
                    };
                    cache_ref.put(receipt.clone(), cas_ref)?;
                    Ok(receipt)
                })?;

            let mut completed_wave_nodes = Vec::with_capacity(wave_receipts.len());

            for receipt in wave_receipts {
                if receipt.cache_hit {
                    cache_hits += 1;
                } else {
                    executed_nodes += 1;
                }

                completed_wave_nodes.push(receipt.node_id.clone());
                receipts.insert(receipt.node_id.clone(), receipt);
            }

            completed_wave_nodes.sort();
            state.mark_wave_completed(&completed_wave_nodes);

            let round_idx = rounds_executed;
            rounds_executed += 1;

            let snapshot = AdaptiveWaveSnapshot {
                round: round_idx,
                completed_wave_nodes,
                receipts: &receipts,
                skipped_nodes: state.skipped_set(),
                pending_nodes: state.pending_ids(),
                cas: self.cas().as_ref(),
            };

            match controller(&snapshot)? {
                AdaptiveDagAction::Continue => {}
                AdaptiveDagAction::AppendNodes(new_nodes) => {
                    state.append_nodes(new_nodes)?;
                }
                AdaptiveDagAction::SkipNodes(ids) => {
                    state.skip_nodes(&ids)?;
                }
                AdaptiveDagAction::EarlyExit { reason } => {
                    state.skip_all_pending();
                    early_exit_reason = Some(reason);
                    break;
                }
                AdaptiveDagAction::Complete => {
                    state.skip_all_pending();
                    break;
                }
            }
        }

        Ok(AdaptiveDagReport {
            receipts,
            cache_hits,
            executed_nodes,
            skipped_nodes: state.skipped_vec(),
            early_exit_reason,
            rounds_executed,
            appended_nodes: state.appended_nodes(),
        })
    }

    /// Execute an adaptive `Ask/Tell` DAG distributed across TLS 1.3 mTLS [`PullCoordinator`]
    /// workers, skipping cached nodes with zero network traffic and invoking `controller` after
    /// each completed wave to inspect CAS outputs and dynamically append, skip, or early-exit
    /// within `max_rounds`.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`], [`ClusterError::CyclicDag`],
    /// [`ClusterError::PolicyConflict`], [`ClusterError::NoEligibleWorkers`],
    /// [`ClusterError::Cancelled`], or transport/controller errors.
    pub fn execute_adaptive_pull<C>(
        &self,
        initial_dag: &DagSpec,
        coordinator: &PullCoordinator,
        routing: &ClusterRoutingOptions,
        max_rounds: usize,
        cancel: &ClusterCancelToken,
        controller: C,
    ) -> Result<AdaptiveDagReport, ClusterError>
    where
        C: FnMut(&AdaptiveWaveSnapshot<'_>) -> Result<AdaptiveDagAction, ClusterError>,
    {
        self.execute_adaptive_pull_with_options(
            initial_dag,
            coordinator,
            routing,
            cauldrun_core::JobPriority::Batch,
            crate::JobLimits::default(),
            max_rounds,
            cancel,
            |_| {},
            controller,
        )
    }

    /// Execute an adaptive `Ask/Tell` DAG distributed across TLS 1.3 mTLS [`PullCoordinator`]
    /// workers with explicit [`cauldrun_core::JobPriority`], [`crate::JobLimits`], and live
    /// streaming [`crate::ChunkProgress`] callback forwarding.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`], [`ClusterError::CyclicDag`],
    /// [`ClusterError::PolicyConflict`], [`ClusterError::NoEligibleWorkers`],
    /// [`ClusterError::Cancelled`], or transport/controller errors.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_adaptive_pull_with_options<P, C>(
        &self,
        initial_dag: &DagSpec,
        coordinator: &PullCoordinator,
        routing: &ClusterRoutingOptions,
        priority: cauldrun_core::JobPriority,
        limits: crate::JobLimits,
        max_rounds: usize,
        cancel: &ClusterCancelToken,
        on_progress: P,
        mut controller: C,
    ) -> Result<AdaptiveDagReport, ClusterError>
    where
        P: Fn(crate::ChunkProgress) + Sync,
        C: FnMut(&AdaptiveWaveSnapshot<'_>) -> Result<AdaptiveDagAction, ClusterError>,
    {
        if max_rounds == 0 {
            return Err(ClusterError::Protocol {
                message: "adaptive DAG max_rounds must be >= 1".into(),
            });
        }

        let mut state = AdaptiveDagState::new(initial_dag)?;
        let mut receipts: BTreeMap<String, DagNodeReceipt> = BTreeMap::new();
        let mut cache_hits = 0usize;
        let mut executed_nodes = 0usize;
        let mut rounds_executed = 0usize;
        let mut early_exit_reason = None;

        while state.has_pending() {
            if cancel.is_cancelled() {
                return Err(ClusterError::Cancelled);
            }

            if rounds_executed >= max_rounds {
                return Err(ClusterError::Protocol {
                    message: format!("adaptive DAG exceeded max_rounds limit ({max_rounds})"),
                });
            }

            let wave = state.take_ready_wave()?;

            struct PendingClusterNode {
                node: DagNode,
                resolved_inputs: Vec<BlobDigest>,
                policy_digest: BlobDigest,
                action_key: BlobDigest,
            }

            type PolicyWaveGroup = (Vec<ArtifactPolicy>, Vec<PendingClusterNode>);

            let mut uncached_by_policy: BTreeMap<BlobDigest, PolicyWaveGroup> = BTreeMap::new();
            let mut completed_wave_nodes = Vec::with_capacity(wave.len());

            for node in wave {
                let effective_policy = ArtifactPolicy::intersect_all(&node.policies)?;
                let policy_digest = canonical_policy_digest(&effective_policy);
                let resolved_inputs = resolve_node_inputs(&node, &receipts);
                let action_key = compute_dag_action_key(
                    node.tool_digest,
                    &resolved_inputs,
                    &node.target_triple,
                    policy_digest,
                    &node.params,
                );

                if let Some(mut hit) = self.cache().get_verified(&action_key, self.cas().as_ref()) {
                    hit.node_id = node.id.clone();
                    cache_hits += 1;
                    completed_wave_nodes.push(hit.node_id.clone());
                    receipts.insert(hit.node_id.clone(), hit);
                    continue;
                }

                let policies = node.policies.clone();
                uncached_by_policy
                    .entry(policy_digest)
                    .or_insert_with(|| (policies, Vec::new()))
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
                                self.cas()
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

                let mut job = ClusterJob::new(0xDA6_2034, chunks)
                    .with_priority(priority)
                    .with_limits(limits);
                job.blobs = blobs;

                let t0 = Instant::now();
                let report = coordinator.submit_job_with_routing(
                    &job,
                    &policies,
                    routing,
                    cancel,
                    &on_progress,
                )?;
                let wave_elapsed_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;

                for (pending, chunk_res) in group.into_iter().zip(report.results) {
                    let out_digest = BlobDigest::compute(&chunk_res.payload);
                    self.cas().put_verified(out_digest, chunk_res.payload)?;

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

                    self.cache().put(receipt.clone(), self.cas().as_ref())?;
                    executed_nodes += 1;
                    completed_wave_nodes.push(receipt.node_id.clone());
                    receipts.insert(receipt.node_id.clone(), receipt);
                }
            }

            completed_wave_nodes.sort();
            state.mark_wave_completed(&completed_wave_nodes);

            let round_idx = rounds_executed;
            rounds_executed += 1;

            let snapshot = AdaptiveWaveSnapshot {
                round: round_idx,
                completed_wave_nodes,
                receipts: &receipts,
                skipped_nodes: state.skipped_set(),
                pending_nodes: state.pending_ids(),
                cas: self.cas().as_ref(),
            };

            match controller(&snapshot)? {
                AdaptiveDagAction::Continue => {}
                AdaptiveDagAction::AppendNodes(new_nodes) => {
                    state.append_nodes(new_nodes)?;
                }
                AdaptiveDagAction::SkipNodes(ids) => {
                    state.skip_nodes(&ids)?;
                }
                AdaptiveDagAction::EarlyExit { reason } => {
                    state.skip_all_pending();
                    early_exit_reason = Some(reason);
                    break;
                }
                AdaptiveDagAction::Complete => {
                    state.skip_all_pending();
                    break;
                }
            }
        }

        Ok(AdaptiveDagReport {
            receipts,
            cache_hits,
            executed_nodes,
            skipped_nodes: state.skipped_vec(),
            early_exit_reason,
            rounds_executed,
            appended_nodes: state.appended_nodes(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LocalCas, TaskReceiptCache};

    #[test]
    fn adaptive_dag_validates_incremental_cycles_duplicates_and_max_rounds() {
        let cas = Arc::new(LocalCas::in_memory());
        let cache = Arc::new(TaskReceiptCache::new());
        let exec = DagExecutor::new(cas, cache);
        let tool = BlobDigest::compute(b"adaptive-unit-tool");

        let runner = |node: &DagNode, _inputs: &[BlobDigest], store: &dyn BlobStoreBackend| {
            let bytes = node.id.as_bytes().to_vec();
            let digest = BlobDigest::compute(&bytes);
            store.put_verified(digest, bytes)?;
            Ok(DagNodeOutput {
                output_blobs: vec![digest],
                metadata: node.params.clone(),
            })
        };

        // 1. Cycle in appended nodes is rejected with CyclicDag.
        let initial = DagSpec::new(vec![DagNode::new("seed", tool)]);
        let err =
            exec.execute_adaptive_local(&initial, 4, &ClusterCancelToken::none(), runner, |_| {
                Ok(AdaptiveDagAction::AppendNodes(vec![
                    DagNode::new("c1", tool).with_dependencies(vec!["c2".into()]),
                    DagNode::new("c2", tool).with_dependencies(vec!["c1".into()]),
                ]))
            });
        assert!(matches!(err, Err(ClusterError::CyclicDag { .. })));

        // 2. Duplicate ID against an already-completed node is rejected.
        let err_dup =
            exec.execute_adaptive_local(&initial, 4, &ClusterCancelToken::none(), runner, |_| {
                Ok(AdaptiveDagAction::AppendNodes(vec![DagNode::new(
                    "seed", tool,
                )]))
            });
        assert!(matches!(err_dup, Err(ClusterError::Protocol { .. })));

        // 3. Exceeding max_rounds fails cleanly with Protocol error.
        let err_rounds =
            exec.execute_adaptive_local(&initial, 2, &ClusterCancelToken::none(), runner, |snap| {
                let next_id = format!("round_{}", snap.round + 1);
                Ok(AdaptiveDagAction::AppendNodes(vec![
                    DagNode::new(next_id, tool)
                        .with_dependencies(snap.completed_wave_nodes.clone()),
                ]))
            });
        assert!(matches!(err_rounds, Err(ClusterError::Protocol { .. })));
    }
}
