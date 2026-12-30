use super::config::{ClusterRoutingOptions, CostTierPolicy, WorkloadAffinity};
use super::coordinator::PullCoordinator;
use super::peer::RegisteredPullPeer;
use crate::policy::{ArtifactPolicy, FleetPacingMode};
use crate::protocol::{WireMessage, deterministic_chunk_seed};
use crate::{
    BlobDigest, ChunkProgress, ChunkResult, ClusterCancelToken, ClusterError, ClusterJob,
    ClusterJobReport,
};
use cauldrun_core::JobPriority;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

static NEXT_PULL_JOB_ID: AtomicU64 = AtomicU64::new(10_000);

impl PullCoordinator {
    /// Submit `job` subject to the strict intersection of `input_policies` (`PDK ∩ netlist ∩ project`),
    /// routing work strictly to attested TLS 1.3 mTLS pull workers matching the intersected policy.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`] if `input_policies` conflict,
    /// [`ClusterError::NoEligibleWorkers`] if no live attested worker satisfies the effective
    /// policy, [`ClusterError::Cancelled`] on remote cancellation, or
    /// [`ClusterError::RetriesExhausted`] if retries fail.
    pub fn submit_job_with_policy(
        &self,
        job: &ClusterJob,
        input_policies: &[ArtifactPolicy],
        cancel: &ClusterCancelToken,
    ) -> Result<ClusterJobReport, ClusterError> {
        self.submit_job_with_policy_and_progress(job, input_policies, cancel, |_| {})
    }

    /// Submit `job` with strict trust-zone policy enforcement and streaming chunk progress.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::submit_job_with_policy`].
    pub fn submit_job_with_policy_and_progress<P>(
        &self,
        job: &ClusterJob,
        input_policies: &[ArtifactPolicy],
        cancel: &ClusterCancelToken,
        on_progress: P,
    ) -> Result<ClusterJobReport, ClusterError>
    where
        P: Fn(ChunkProgress) + Sync,
    {
        self.submit_job_with_routing(
            job,
            input_policies,
            &ClusterRoutingOptions::default(),
            cancel,
            on_progress,
        )
    }

    /// Submit `job` with strict trust-zone policy enforcement, heterogeneous cost-tier & GPU
    /// capability routing, adaptive straggler speculation with checkpoint migration, and
    /// streaming chunk progress.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::PolicyConflict`], [`ClusterError::NoEligibleWorkers`],
    /// [`ClusterError::Cancelled`], or [`ClusterError::RetriesExhausted`].
    pub fn submit_job_with_routing<P>(
        &self,
        job: &ClusterJob,
        input_policies: &[ArtifactPolicy],
        routing: &ClusterRoutingOptions,
        cancel: &ClusterCancelToken,
        on_progress: P,
    ) -> Result<ClusterJobReport, ClusterError>
    where
        P: Fn(ChunkProgress) + Sync,
    {
        let job_id = NEXT_PULL_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let effective = self.policy_engine.effective_policy(input_policies)?;

        if cancel.is_cancelled() {
            return Err(ClusterError::Cancelled);
        }

        if job.chunks.is_empty() {
            return Ok(ClusterJobReport {
                job_id,
                results: Vec::new(),
                retries: 0,
                speculations: 0,
                blobs_uploaded: 0,
            });
        }

        let mut eligible: Vec<Arc<RegisteredPullPeer>> = {
            let guard = self.peers.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .filter(|p| {
                    if !p.alive.load(Ordering::Acquire) {
                        return false;
                    }
                    if !self.policy_engine.authorize_worker(&effective, &p.claims) {
                        return false;
                    }
                    if let Some(max_tier) = routing.max_cost_tier
                        && p.capabilities.cost_tier > max_tier
                    {
                        return false;
                    }
                    if routing.require_gpu && !(p.capabilities.has_metal || p.capabilities.has_hip)
                    {
                        return false;
                    }
                    if p.capabilities.vram_bytes < routing.min_vram_bytes {
                        return false;
                    }
                    true
                })
                .cloned()
                .collect()
        };

        if eligible.is_empty() {
            return Err(ClusterError::NoEligibleWorkers {
                message: format!(
                    "no connected attested worker matches policy {:?} and routing {:?}",
                    effective.compute_selector.required, routing
                ),
            });
        }

        let (local_power_snap, pacing_mode) =
            if routing.cost_tier_policy == CostTierPolicy::PowerThermalAware {
                self.sample_power_thermal()
            } else {
                (Default::default(), FleetPacingMode::Normal)
            };
        let local_node_id = self.local_node_id();

        let effective_peer_power = |peer: &RegisteredPullPeer| {
            if local_node_id.as_deref() == Some(peer.claims.node_id.as_str()) {
                local_power_snap
            } else {
                peer.capabilities.power_thermal_snapshot()
            }
        };

        // Order by power/thermal/cost rank first, then HardwareWisdom workload affinity score,
        // then highest GPU VRAM and CPU core capacity.
        let affinity = routing.workload_affinity;
        eligible.sort_by(|a, b| {
            let rank_a = routing.cost_tier_policy.peer_routing_rank(
                a.capabilities.cost_tier,
                effective_peer_power(a),
                job.priority,
            );
            let rank_b = routing.cost_tier_policy.peer_routing_rank(
                b.capabilities.cost_tier,
                effective_peer_power(b),
                job.priority,
            );
            let aff_a = affinity.score_peer(&a.capabilities);
            let aff_b = affinity.score_peer(&b.capabilities);

            rank_a
                .cmp(&rank_b)
                .then_with(|| aff_b.cmp(&aff_a))
                .then_with(|| b.capabilities.vram_bytes.cmp(&a.capabilities.vram_bytes))
                .then_with(|| b.capabilities.cpu_cores.cmp(&a.capabilities.cpu_cores))
        });

        if routing.cost_tier_policy == CostTierPolicy::LowestCostOnly {
            let min_tier = eligible[0].capabilities.cost_tier;
            eligible.retain(|p| p.capabilities.cost_tier == min_tier);
        }

        let affinity_scores: Vec<(u8, u64)> = eligible
            .iter()
            .map(|p| affinity.score_peer(&p.capabilities))
            .collect();
        let peer_paused: Box<[AtomicBool]> = (0..eligible.len())
            .map(|_| AtomicBool::new(false))
            .collect();

        // Under `PowerThermalAware` + `Batch`, battery-powered or thermally throttled peers
        // defer claiming chunks while at least one healthy plugged-in AC peer remains alive,
        // automatically taking over with zero dropped tasks if all AC peers go offline.
        let (peer_is_healthy_ac, peer_should_shed): (Vec<bool>, Vec<bool>) =
            if routing.cost_tier_policy == CostTierPolicy::PowerThermalAware
                && job.priority == JobPriority::Batch
            {
                let mut ac_flags = Vec::with_capacity(eligible.len());
                let mut shed_flags = Vec::with_capacity(eligible.len());

                for peer in &eligible {
                    let snap = effective_peer_power(peer);
                    let is_local = local_node_id.as_deref() == Some(peer.claims.node_id.as_str());
                    let is_ac_healthy = snap.is_healthy_ac_peer()
                        && !(is_local && pacing_mode == FleetPacingMode::ShedBatchToAcPeers);
                    let shed = snap.is_battery_or_throttled()
                        || (is_local && pacing_mode == FleetPacingMode::ShedBatchToAcPeers);

                    ac_flags.push(is_ac_healthy);
                    shed_flags.push(shed);
                }

                (ac_flags, shed_flags)
            } else {
                (vec![false; eligible.len()], vec![false; eligible.len()])
            };

        struct PendingItem {
            slot_idx: usize,
            attempts: u32,
            is_speculative: bool,
        }

        #[derive(Clone, Copy)]
        struct InFlightAttempt {
            peer_idx: usize,
            started_at: Instant,
            paused: bool,
        }

        struct SharedState {
            queue: VecDeque<PendingItem>,
            results: Vec<Option<ChunkResult>>,
            checkpoints: Vec<Option<(BlobDigest, Arc<[u8]>)>>,
            active_attempts: Vec<Vec<InFlightAttempt>>,
            speculated_slots: Vec<bool>,
            completed_durations: RunningMedian,
            completed: usize,
            in_flight: usize,
            active_workers: usize,
            retries: u32,
            speculations: u32,
            blobs_uploaded: u64,
            error: Option<ClusterError>,
            aborted: bool,
        }

        let total_chunks = job.chunks.len();
        let slot_done: Box<[AtomicBool]> =
            (0..total_chunks).map(|_| AtomicBool::new(false)).collect();
        let mut queue = VecDeque::with_capacity(total_chunks);
        for slot_idx in 0..total_chunks {
            queue.push_back(PendingItem {
                slot_idx,
                attempts: 0,
                is_speculative: false,
            });
        }

        let shared = Arc::new((
            Mutex::new(SharedState {
                queue,
                results: vec![None; total_chunks],
                checkpoints: vec![None; total_chunks],
                active_attempts: vec![Vec::new(); total_chunks],
                speculated_slots: vec![false; total_chunks],
                completed_durations: RunningMedian::with_capacity(total_chunks),
                completed: 0,
                in_flight: 0,
                active_workers: eligible.len(),
                retries: 0,
                speculations: 0,
                blobs_uploaded: 0,
                error: None,
                aborted: false,
            }),
            Condvar::new(),
        ));

        let stop_watcher = Arc::new(AtomicBool::new(false));
        let watcher = cancel.is_cancellable().then(|| {
            let c_clone = cancel.clone();
            let w_peers = eligible.clone();
            let w_shared = Arc::clone(&shared);
            let w_stop = Arc::clone(&stop_watcher);

            thread::Builder::new()
                .name("cauldrun-pull-cancel".into())
                .spawn(move || {
                    c_clone.wait_cancelled_or_stop(&w_stop);
                    if c_clone.is_cancelled() {
                        {
                            let mut st = w_shared.0.lock().unwrap_or_else(|e| e.into_inner());
                            st.aborted = true;
                            if st.error.is_none() {
                                st.error = Some(ClusterError::Cancelled);
                            }
                            w_shared.1.notify_all();
                        }

                        for peer in &w_peers {
                            peer.request_cancel(job_id);
                        }
                    }
                })
                .ok()
        });

        let progress_ref = &on_progress;
        let straggler_policy = routing.straggler_policy;
        let eligible_ref = &eligible;
        let peer_is_healthy_ac_ref = &peer_is_healthy_ac[..];
        let peer_should_shed_ref = &peer_should_shed[..];
        let affinity_scores_ref = &affinity_scores[..];
        let peer_paused_ref = &peer_paused[..];
        let slot_done_ref = &slot_done[..];

        thread::scope(|scope| {
            for (peer_idx, peer) in eligible.iter().enumerate() {
                let peer = Arc::clone(peer);
                let shared = Arc::clone(&shared);
                let cancel = cancel.clone();

                scope.spawn(move || {
                    loop {
                        let (item, checkpoint_blob) = {
                            let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());

                            loop {
                                if st.aborted || cancel.is_cancelled() {
                                    st.active_workers = st.active_workers.saturating_sub(1);
                                    shared.1.notify_all();
                                    return;
                                }

                                if st.completed == total_chunks
                                    || (st.queue.is_empty() && st.in_flight == 0)
                                {
                                    st.active_workers = st.active_workers.saturating_sub(1);
                                    shared.1.notify_all();
                                    return;
                                }

                                // Shed heavy batch work off battery/throttled peers whenever at
                                // least one healthy plugged-in AC peer is alive; wake immediately
                                // for zero-drop failover if all AC peers disconnect.
                                if peer_should_shed_ref[peer_idx]
                                    && eligible_ref.iter().enumerate().any(|(j, p)| {
                                        j != peer_idx
                                            && peer_is_healthy_ac_ref[j]
                                            && p.alive.load(Ordering::Acquire)
                                    })
                                {
                                    let (next_st, _) = shared
                                        .1
                                        .wait_timeout(st, Duration::from_millis(10))
                                        .unwrap_or_else(|e| e.into_inner());
                                    st = next_st;
                                    continue;
                                }

                                // Under explicit HardwareWisdom workload affinity, lower-affinity
                                // peers defer claiming fresh queue items while a strictly better
                                // live non-shed, non-paused peer is available, failing over
                                // seamlessly if that peer disconnects, pauses, or throttles.
                                let any_non_shed_alive =
                                    eligible_ref.iter().enumerate().any(|(k, p)| {
                                        p.alive.load(Ordering::Acquire) && !peer_should_shed_ref[k]
                                    });
                                let defer_for_affinity = affinity != WorkloadAffinity::Balanced
                                    && eligible_ref.iter().enumerate().any(|(j, p)| {
                                        j != peer_idx
                                            && p.alive.load(Ordering::Acquire)
                                            && (!any_non_shed_alive || !peer_should_shed_ref[j])
                                            && !peer_paused_ref[j].load(Ordering::Acquire)
                                            && affinity.strictly_prefers(
                                                affinity_scores_ref[j],
                                                affinity_scores_ref[peer_idx],
                                            )
                                    });

                                if !defer_for_affinity && let Some(next) = st.queue.pop_front() {
                                    if slot_done_ref[next.slot_idx].load(Ordering::Relaxed) {
                                        continue;
                                    }

                                    let ckpt = st.checkpoints[next.slot_idx].clone();
                                    st.in_flight += 1;
                                    st.active_attempts[next.slot_idx].push(InFlightAttempt {
                                        peer_idx,
                                        started_at: Instant::now(),
                                        paused: false,
                                    });
                                    break (next, ckpt);
                                }

                                // Check if an incomplete in-flight chunk is paused or lagging
                                // behind the incrementally cached fleet median so this idle peer
                                // can speculate with zero per-poll allocations.
                                if straggler_policy.enabled || straggler_policy.speculate_on_pause {
                                    let threshold_us = if straggler_policy.enabled
                                        && st.completed_durations.len()
                                            >= straggler_policy.min_completed_samples
                                    {
                                        let med = st.completed_durations.median();
                                        let scaled = med.saturating_mul(u64::from(
                                            straggler_policy.slowdown_factor_x100.max(100),
                                        )) / 100;
                                        let floor = straggler_policy
                                            .min_straggler_age
                                            .as_micros()
                                            .min(u64::MAX as u128)
                                            as u64;
                                        Some(scaled.max(floor))
                                    } else {
                                        None
                                    };

                                    let mut candidate: Option<usize> = None;
                                    for slot_idx in 0..total_chunks {
                                        if slot_done_ref[slot_idx].load(Ordering::Relaxed)
                                            || st.speculated_slots[slot_idx]
                                        {
                                            continue;
                                        }

                                        let attempts = &st.active_attempts[slot_idx];
                                        if attempts.is_empty()
                                            || attempts.iter().any(|a| a.peer_idx == peer_idx)
                                        {
                                            continue;
                                        }

                                        let pause_trigger = straggler_policy.speculate_on_pause
                                            && attempts.iter().any(|a| a.paused);
                                        let latency_trigger = threshold_us.is_some_and(|thr| {
                                            attempts.iter().any(|a| {
                                                (a.started_at.elapsed().as_micros() as u64) >= thr
                                            })
                                        });

                                        if pause_trigger || latency_trigger {
                                            candidate = Some(slot_idx);
                                            break;
                                        }
                                    }

                                    if let Some(slot_idx) = candidate {
                                        st.speculated_slots[slot_idx] = true;
                                        st.speculations = st.speculations.saturating_add(1);
                                        st.in_flight += 1;
                                        st.active_attempts[slot_idx].push(InFlightAttempt {
                                            peer_idx,
                                            started_at: Instant::now(),
                                            paused: false,
                                        });
                                        let ckpt = st.checkpoints[slot_idx].clone();
                                        break (
                                            PendingItem {
                                                slot_idx,
                                                attempts: 0,
                                                is_speculative: true,
                                            },
                                            ckpt,
                                        );
                                    }
                                }

                                let wait_dur = if defer_for_affinity
                                    || straggler_policy.enabled
                                    || straggler_policy.speculate_on_pause
                                {
                                    Duration::from_millis(5)
                                } else {
                                    Duration::from_millis(50)
                                };
                                let (next_st, _) = shared
                                    .1
                                    .wait_timeout(st, wait_dur)
                                    .unwrap_or_else(|e| e.into_inner());
                                st = next_st;
                            }
                        };

                        let spec = &job.chunks[item.slot_idx];
                        let seed = deterministic_chunk_seed(job.job_seed, spec.chunk_id);
                        let timeout_ms =
                            job.limits.chunk_timeout.as_millis().min(u64::MAX as u128) as u64;
                        let attempt_start = Instant::now();

                        enum AttemptOutcome {
                            Completed(Vec<u8>, u64, u64),
                            Superseded,
                        }

                        let exec_res = (|| -> Result<AttemptOutcome, ClusterError> {
                            let mut io = peer.io.lock().unwrap_or_else(|e| e.into_inner());
                            let extra = checkpoint_blob.as_ref().map(|(d, b)| (*d, b));
                            let uploaded = peer.ensure_blobs_synced_locked(
                                &mut io,
                                &spec.blob_digests,
                                &job.blobs,
                                extra,
                            )?;

                            if cancel.is_cancelled() {
                                return Err(ClusterError::Cancelled);
                            }

                            io.write_msg(&WireMessage::RunChunk {
                                job_id,
                                generation: job.generation,
                                priority: job.priority,
                                chunk_id: spec.chunk_id,
                                seed,
                                max_memory_bytes: job.limits.max_memory_bytes,
                                timeout_ms,
                                blob_digests: spec.blob_digests.clone(),
                                checkpoint_digest: checkpoint_blob.as_ref().map(|(d, _)| *d),
                                payload: spec.payload.clone(),
                            })?;

                            let deadline = Instant::now() + job.limits.chunk_timeout;
                            let mut next_completion_seq = 0u64;

                            loop {
                                peer.flush_pending_cancels_locked(&mut io);

                                if cancel.is_cancelled() {
                                    let _ = io.write_msg(&WireMessage::CancelJob { job_id });
                                    return Err(ClusterError::Cancelled);
                                }

                                // Lock-free fast exit if another peer already won this chunk via speculation!
                                if slot_done_ref[item.slot_idx].load(Ordering::Acquire) {
                                    let _ = io.write_msg(&WireMessage::CancelChunk {
                                        job_id,
                                        chunk_id: spec.chunk_id,
                                    });
                                    return Ok(AttemptOutcome::Superseded);
                                }

                                if Instant::now() >= deadline {
                                    let _ = io.write_msg(&WireMessage::CancelChunk {
                                        job_id,
                                        chunk_id: spec.chunk_id,
                                    });
                                    return Err(ClusterError::Timeout {
                                        chunk_id: spec.chunk_id,
                                    });
                                }

                                match io.poll_msg()? {
                                    Some(WireMessage::ChunkCheckpoint {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        checkpoint_digest,
                                        data,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        if BlobDigest::compute(&data) == checkpoint_digest {
                                            let mut st =
                                                shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                            st.checkpoints[item.slot_idx] =
                                                Some((checkpoint_digest, Arc::from(data)));
                                            shared.1.notify_all();
                                        }
                                    }
                                    Some(WireMessage::ChunkPaused {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        ..
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        peer_paused_ref[peer_idx].store(true, Ordering::Release);
                                        let mut st =
                                            shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                        for a in &mut st.active_attempts[item.slot_idx] {
                                            if a.peer_idx == peer_idx {
                                                a.paused = true;
                                            }
                                        }
                                        shared.1.notify_all();
                                    }
                                    Some(WireMessage::ChunkProgress {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        fraction_bits,
                                        sequence,
                                        is_final,
                                        payload,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        next_completion_seq =
                                            next_completion_seq.max(sequence.saturating_add(1));

                                        if !slot_done_ref[item.slot_idx].load(Ordering::Acquire) {
                                            let completed_now = {
                                                let st = shared
                                                    .0
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner());
                                                st.completed
                                            };

                                            progress_ref(ChunkProgress::stream_frame(
                                                job_id,
                                                spec.chunk_id,
                                                completed_now,
                                                total_chunks,
                                                f32::from_bits(fraction_bits),
                                                sequence,
                                                payload,
                                                is_final,
                                            ));
                                        }
                                    }
                                    Some(WireMessage::ChunkCompleted {
                                        job_id: r_job,
                                        chunk_id: r_chunk,
                                        payload,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        return Ok(AttemptOutcome::Completed(
                                            payload,
                                            uploaded,
                                            next_completion_seq,
                                        ));
                                    }
                                    Some(WireMessage::ChunkFailed {
                                        job_id: r_job,
                                        cancelled,
                                        message,
                                        chunk_id: r_chunk,
                                    }) if r_job == job_id && r_chunk == spec.chunk_id => {
                                        // If already completed by a speculative winner, treat cancel
                                        // as a benign superseded attempt rather than a job error!
                                        if slot_done_ref[item.slot_idx].load(Ordering::Acquire) {
                                            return Ok(AttemptOutcome::Superseded);
                                        }

                                        if cancelled || cancel.is_cancelled() {
                                            return Err(ClusterError::Cancelled);
                                        }
                                        return Err(ClusterError::ChunkFailed {
                                            chunk_id: r_chunk,
                                            message,
                                        });
                                    }
                                    Some(_) | None => continue,
                                }
                            }
                        })();

                        match exec_res {
                            Ok(AttemptOutcome::Completed(payload, uploaded, completion_seq)) => {
                                peer_paused_ref[peer_idx].store(false, Ordering::Release);
                                let elapsed_us =
                                    attempt_start.elapsed().as_micros().min(u64::MAX as u128)
                                        as u64;

                                let (won, completed_now, rival_peers) = {
                                    let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                    st.in_flight = st.in_flight.saturating_sub(1);
                                    st.blobs_uploaded = st.blobs_uploaded.saturating_add(uploaded);

                                    let rivals: Vec<usize> = st.active_attempts[item.slot_idx]
                                        .iter()
                                        .filter(|a| a.peer_idx != peer_idx)
                                        .map(|a| a.peer_idx)
                                        .collect();
                                    st.active_attempts[item.slot_idx]
                                        .retain(|a| a.peer_idx != peer_idx);

                                    let won = st.results[item.slot_idx].is_none();
                                    if won {
                                        st.results[item.slot_idx] = Some(ChunkResult {
                                            chunk_id: spec.chunk_id,
                                            payload,
                                        });
                                        slot_done_ref[item.slot_idx].store(true, Ordering::Release);
                                        st.completed += 1;
                                        st.completed_durations.push(elapsed_us);
                                    }

                                    let c = st.completed;
                                    shared.1.notify_all();
                                    (won, c, rivals)
                                };

                                if won {
                                    for rival_idx in rival_peers {
                                        eligible_ref[rival_idx]
                                            .request_cancel_chunk(job_id, spec.chunk_id);
                                    }

                                    progress_ref(ChunkProgress::completed(
                                        job_id,
                                        spec.chunk_id,
                                        completed_now,
                                        total_chunks,
                                        completion_seq,
                                    ));
                                }
                            }
                            Ok(AttemptOutcome::Superseded) => {
                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.active_attempts[item.slot_idx]
                                    .retain(|a| a.peer_idx != peer_idx);
                                shared.1.notify_all();
                            }
                            Err(ClusterError::Cancelled) => {
                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.active_attempts[item.slot_idx]
                                    .retain(|a| a.peer_idx != peer_idx);
                                st.aborted = true;
                                if st.error.is_none() {
                                    st.error = Some(ClusterError::Cancelled);
                                }
                                st.active_workers = st.active_workers.saturating_sub(1);
                                shared.1.notify_all();
                                return;
                            }
                            Err(ClusterError::ChunkFailed { chunk_id, message }) => {
                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.active_attempts[item.slot_idx]
                                    .retain(|a| a.peer_idx != peer_idx);
                                if st.results[item.slot_idx].is_some() {
                                    shared.1.notify_all();
                                    continue;
                                }
                                st.aborted = true;
                                if st.error.is_none() {
                                    st.error =
                                        Some(ClusterError::ChunkFailed { chunk_id, message });
                                }
                                st.active_workers = st.active_workers.saturating_sub(1);
                                shared.1.notify_all();
                                return;
                            }
                            Err(_) => {
                                if cancel.is_cancelled() {
                                    let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                    st.in_flight = st.in_flight.saturating_sub(1);
                                    st.active_attempts[item.slot_idx]
                                        .retain(|a| a.peer_idx != peer_idx);
                                    st.aborted = true;
                                    if st.error.is_none() {
                                        st.error = Some(ClusterError::Cancelled);
                                    }
                                    st.active_workers = st.active_workers.saturating_sub(1);
                                    shared.1.notify_all();
                                    return;
                                }

                                peer.alive.store(false, Ordering::Release);

                                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.active_attempts[item.slot_idx]
                                    .retain(|a| a.peer_idx != peer_idx);
                                st.active_workers = st.active_workers.saturating_sub(1);

                                // If this was a speculative attempt or another peer is still
                                // running / already finished the slot, don't duplicate retry.
                                if st.results[item.slot_idx].is_some()
                                    || !st.active_attempts[item.slot_idx].is_empty()
                                {
                                    shared.1.notify_all();
                                    return;
                                }

                                let next_attempt = if item.is_speculative {
                                    item.attempts
                                } else {
                                    item.attempts + 1
                                };

                                if next_attempt > job.limits.max_retries {
                                    st.aborted = true;
                                    if st.error.is_none() {
                                        st.error = Some(ClusterError::RetriesExhausted {
                                            chunk_id: spec.chunk_id,
                                            attempts: next_attempt,
                                        });
                                    }
                                } else if st.active_workers == 0 {
                                    st.aborted = true;
                                    if st.error.is_none() {
                                        st.error = Some(ClusterError::NoAvailableWorkers);
                                    }
                                } else {
                                    st.retries += 1;
                                    st.speculated_slots[item.slot_idx] = false;
                                    st.queue.push_front(PendingItem {
                                        slot_idx: item.slot_idx,
                                        attempts: next_attempt,
                                        is_speculative: false,
                                    });
                                }

                                shared.1.notify_all();
                                return;
                            }
                        }
                    }
                });
            }
        });

        stop_watcher.store(true, Ordering::Release);
        cancel.wake_watchers();
        if let Some(Some(handle)) = watcher {
            let _ = handle.join();
        }

        let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = st.error.take() {
            return Err(err);
        }
        if cancel.is_cancelled() {
            return Err(ClusterError::Cancelled);
        }

        let mut results = Vec::with_capacity(total_chunks);
        for slot in st.results.drain(..) {
            let Some(res) = slot else {
                return Err(ClusterError::NoAvailableWorkers);
            };
            results.push(res);
        }

        Ok(ClusterJobReport {
            job_id,
            results,
            retries: st.retries,
            speculations: st.speculations,
            blobs_uploaded: st.blobs_uploaded,
        })
    }
}

/// Exact running upper-median tracker (`sorted[len / 2]`) backed by balanced lower max-heap
/// and upper min-heap: `O(log N)` update on chunk completion, `O(1)` zero-allocation reads
/// during straggler polling.
#[derive(Default)]
pub(super) struct RunningMedian {
    lower: BinaryHeap<u64>,
    upper: BinaryHeap<Reverse<u64>>,
    cached_median: u64,
}

impl RunningMedian {
    pub(super) fn with_capacity(cap: usize) -> Self {
        let half = cap.div_ceil(2);
        Self {
            lower: BinaryHeap::with_capacity(half),
            upper: BinaryHeap::with_capacity(half),
            cached_median: 0,
        }
    }

    pub(super) fn push(&mut self, value: u64) {
        if let Some(&Reverse(upper_min)) = self.upper.peek() {
            if value >= upper_min {
                self.upper.push(Reverse(value));
            } else {
                self.lower.push(value);
            }
        } else {
            self.upper.push(Reverse(value));
        }

        if self.upper.len() > self.lower.len() + 1 {
            if let Some(Reverse(v)) = self.upper.pop() {
                self.lower.push(v);
            }
        } else if self.lower.len() > self.upper.len()
            && let Some(v) = self.lower.pop()
        {
            self.upper.push(Reverse(v));
        }

        self.cached_median = self.upper.peek().map_or(0, |r| r.0);
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.lower.len() + self.upper.len()
    }

    #[inline]
    pub(super) fn median(&self) -> u64 {
        self.cached_median
    }
}
