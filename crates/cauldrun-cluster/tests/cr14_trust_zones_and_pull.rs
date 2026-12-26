//! CR14 + CR17 end-to-end tests covering:
//! 1. Local-first `LocalCas` + audited `ChaCha20-Poly1305` envelope encryption + target triples
//! 2. Zero-config mDNS/SPAKE2 6-digit PIN pairing minting Ed25519 X.509 mTLS credentials +
//!    rejection of forged/untrusted peers at the TLS 1.3 handshake layer
//! 3. Outbound TLS 1.3 mTLS pull-based workers (`PullCoordinator` + `PullWorker`) with strict
//!    Trust-Zone policy intersection (`PDK ∩ netlist ∩ project`), conflict rejection, and
//!    `NoEligibleWorkers`
//! 4. Polite workstation mode yielding background batch chunks during desktop GPU yield & enforcing
//!    `MemoryBudget` ceilings, plus `< 50 ms` remote `ClusterCancelToken` preemption over TLS 1.3

use cauldrun_cluster::{
    ArtifactPolicy, AttestedClaims, BlobDigest, BlobStore, ChunkSpec, ClusterCancelToken,
    ClusterClient, ClusterError, ClusterJob, EnvelopeKey, JobLimits, LabelSelector, LocalCas,
    MdnsAnnouncement, NodeProvisioner, PairingClient, PairingSession, PoliteWorkstationConfig,
    ProvisionRequest, PullCoordinator, PullWorker, RetentionPolicy, StaticPeerProvisioner,
    TargetArtifactKey, TrustRoot, WorkerCapabilities,
};
use cauldrun_core::{DeterministicFold, JobPriority, MemoryBudget};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

#[test]
fn mdns_pin_pairing_and_pull_workers_enforce_attested_trust_zones_and_encrypted_cas() {
    let root = TrustRoot::derive(b"cr14-cluster-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind PullCoordinator");

    // 1. Coordinator advertises via mDNS TXT + 6-digit PIN SPAKE2 pairing URI.
    let ann = MdnsAnnouncement {
        service_name: "aurora-mac-m6".into(),
        host: coord.local_addr().ip().to_string(),
        port: coord.local_addr().port(),
        coordinator_fingerprint: coord.trust_root_fingerprint(),
        zone: "personal".into(),
    };
    let (pin, session) =
        PairingSession::generate_for_personal_zone(Duration::from_secs(120)).expect("gen pin");
    let pair_srv = coord
        .open_pairing_server(loopback(), Arc::new(session))
        .expect("open SPAKE2 pairing server");

    let uri = ann.to_pairing_uri(&pin);
    let (parsed_ann, parsed_pin) = MdnsAnnouncement::parse_pairing_uri(&uri).expect("parse URI");
    assert_eq!(
        parsed_ann.coordinator_fingerprint,
        coord.trust_root_fingerprint()
    );

    let personal_identity = PairingClient::pair(
        pair_srv.local_addr(),
        &parsed_pin,
        "zen5-home",
        BTreeMap::new(),
    )
    .expect("SPAKE2 pair personal worker");
    pair_srv.shutdown();

    // Attest a second worker strictly inside a foundry-NDA VPC KMS trust zone.
    let vpc_identity = root
        .issue_worker_cert(
            AttestedClaims::in_zone("vpc-kms-epyc", "vpc-kms")
                .with_label("sandbox", "microvm")
                .with_label("ephemeral", "true"),
        )
        .expect("issue vpc worker cert");

    // Untrusted/forged identity signed by a rogue TrustRoot MUST be rejected at TLS 1.3 mTLS!
    let rogue_root = TrustRoot::derive(b"rogue-attacker");
    let rogue_id = rogue_root
        .issue_worker_cert(AttestedClaims::personal("rogue-node"))
        .expect("issue rogue cert");
    let rogue_res = PullWorker::connect(
        coord.local_addr(),
        rogue_id,
        WorkerCapabilities::detect_local("rogue-node"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |_, _| Ok(Vec::new()),
    );
    assert!(matches!(rogue_res, Err(ClusterError::Tls { .. })));

    // 2. Connect both legitimate outbound TLS 1.3 mTLS pull workers (zero open worker ports!).
    let personal_hits = Arc::new(AtomicUsize::new(0));
    let vpc_hits = Arc::new(AtomicUsize::new(0));
    let kek_vpc = EnvelopeKey::derive_from_secret(b"vpc-kms-kek", b"zone:vpc-kms");

    let ph = Arc::clone(&personal_hits);
    let w_personal = PullWorker::connect(
        coord.local_addr(),
        personal_identity,
        WorkerCapabilities::detect_local("zen5-home").with_label("rx9070xt"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |ctx, payload| {
            ph.fetch_add(1, Ordering::Relaxed);
            let id = u64::from_le_bytes(payload.try_into().unwrap());
            let val = (id as f64) * 1.5 + ((ctx.seed() & 0xff) as f64) * 1e-3;
            Ok(val.to_le_bytes().to_vec())
        },
    )
    .expect("connect personal pull worker");

    let vh = Arc::clone(&vpc_hits);
    let kek_vpc_worker = kek_vpc.clone();
    let w_vpc = PullWorker::connect(
        coord.local_addr(),
        vpc_identity,
        WorkerCapabilities::detect_local("vpc-kms-epyc").with_label("microvm"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |ctx, payload| {
            vh.fetch_add(1, Ordering::Relaxed);
            let env_digest = ctx.blob_digests()[0];
            let raw_env = ctx.blob(&env_digest).ok_or("missing encrypted blob")?;
            let env = cauldrun_cluster::EncryptedEnvelope::from_bytes(&raw_env)
                .map_err(|e| e.to_string())?;
            let pdk_plain = env
                .open("vpc-kms", &kek_vpc_worker)
                .map_err(|e| e.to_string())?;
            let id = u64::from_le_bytes(payload.try_into().unwrap());
            let val = (pdk_plain.len() as f64) + (id as f64) * 0.25;
            Ok(val.to_le_bytes().to_vec())
        },
    )
    .expect("connect vpc pull worker");

    assert!(coord.wait_for_workers(2, Duration::from_secs(2)));
    assert_eq!(coord.connected_workers().len(), 2);

    // 3. Encrypt confidential PDK blob in standalone LocalCas (storage sees only AEAD ciphertext!).
    let cas = LocalCas::in_memory();
    let pdk_secret = b"CONFIDENTIAL-BSIMCMG-3NM-FOUNDRY-PDK-DECK";
    let dek = EnvelopeKey::derive_from_secret(b"job-dek", b"pdk-1");
    let (env_digest, _pt_digest) = cas.put_encrypted(
        pdk_secret,
        b"zone=vpc-kms",
        &dek,
        [3u8; 12],
        &[("vpc-kms", &kek_vpc)],
        RetentionPolicy::RamOnly { ttl_job_end: true },
    );

    let va_src_digest = BlobDigest::compute(b"analog begin I(d,s) <+ V(d,s); end");
    let mac_key = TargetArtifactKey::new(va_src_digest, "aarch64-macos");
    let win_key = TargetArtifactKey::new(va_src_digest, "x86_64-windows");
    cas.put_target_artifact(&mac_key, b"arm64-dylib".to_vec());
    cas.put_target_artifact(&win_key, b"x64-dll".to_vec());
    assert_ne!(
        cas.get_target_artifact(&mac_key).unwrap().as_ref(),
        cas.get_target_artifact(&win_key).unwrap().as_ref()
    );

    // 4. Submit confidential job with intersected policies (`PDK ∩ netlist`): MUST execute ONLY
    // on `vpc-kms-epyc`, NEVER touching `zen5-home`!
    let mut vpc_job = ClusterJob::new(
        99,
        (0..12u64)
            .map(|id| ChunkSpec::with_blobs(id, vec![env_digest], id.to_le_bytes().to_vec()))
            .collect(),
    );
    let raw_env = cas
        .get_plain(&env_digest)
        .expect("encrypted blob in LocalCas");
    vpc_job.blobs.insert(env_digest, raw_env);

    let pdk_policy = ArtifactPolicy::strict_foundry("vpc-kms");
    let netlist_policy = ArtifactPolicy {
        compute_selector: LabelSelector::zone("vpc-kms").with("sandbox", "microvm"),
        storage_selector: LabelSelector::any(),
        retention: RetentionPolicy::DiskCache { max_ttl: None },
        require_envelope_encryption: false,
        allowed_key_zones: Default::default(),
    };

    let rep = coord
        .submit_job_with_policy(
            &vpc_job,
            &[pdk_policy.clone(), netlist_policy],
            &ClusterCancelToken::none(),
        )
        .expect("vpc job routes strictly to vpc-kms worker");

    assert_eq!(rep.results.len(), 12);
    assert_eq!(rep.blobs_uploaded, 1);
    assert_eq!(vpc_hits.load(Ordering::Relaxed), 12);
    assert_eq!(
        personal_hits.load(Ordering::Relaxed),
        0,
        "personal home workstation must NEVER receive vpc-kms NDA chunks"
    );

    let sum = ClusterClient::reduce_deterministic(
        &rep.results,
        DeterministicFold::new(4),
        || 0.0_f64,
        |r| f64::from_le_bytes(r.payload.as_slice().try_into().unwrap()),
        |a, b| a + b,
    );
    let expected_sum: f64 = (0..12)
        .map(|i| pdk_secret.len() as f64 + (i as f64) * 0.25)
        .sum();
    assert!((sum - expected_sum).abs() < 1e-12);

    // 5. Conflicting input policies (`vpc-kms` ∩ `personal`) fail loudly with `PolicyConflict`.
    let conflict = coord.submit_job_with_policy(
        &vpc_job,
        &[pdk_policy, ArtifactPolicy::default_personal()],
        &ClusterCancelToken::none(),
    );
    assert!(matches!(conflict, Err(ClusterError::PolicyConflict { .. })));

    // 6. Unsatisfiable trust zone (`zone = "airgapped-fab"`) fails loudly with `NoEligibleWorkers`.
    let no_match = coord.submit_job_with_policy(
        &vpc_job,
        &[ArtifactPolicy::strict_foundry("airgapped-fab")],
        &ClusterCancelToken::none(),
    );
    assert!(matches!(
        no_match,
        Err(ClusterError::NoEligibleWorkers { .. })
    ));

    let provisioner = StaticPeerProvisioner;
    assert_eq!(provisioner.provider_name(), "static-peers");
    assert!(
        provisioner
            .scale_up(&ProvisionRequest {
                min_workers: 1,
                max_workers: 4,
                policy: ArtifactPolicy::default_personal(),
                min_cpu_cores: 4,
                require_gpu: false,
            })
            .unwrap()
            .is_empty()
    );

    cas.purge_ephemeral();
    assert!(cas.get_plain(&env_digest).is_none());

    w_personal.shutdown();
    w_vpc.shutdown();
    coord.shutdown();
}

#[test]
fn polite_pull_worker_yields_to_desktop_gpu_enforces_memory_budget_and_preempts_under_50ms() {
    let root = TrustRoot::derive(b"cr14-polite-root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind coordinator");

    let desktop_gpu_busy = Arc::new(AtomicBool::new(true));
    let mem_budget = Arc::new(MemoryBudget::new(1024));

    let gpu_probe_flag = Arc::clone(&desktop_gpu_busy);
    let polite = PoliteWorkstationConfig {
        memory_budget: Some(Arc::clone(&mem_budget)),
        default_chunk_memory_bytes: 256,
        gpu_yield_probe: Some(Arc::new(move || gpu_probe_flag.load(Ordering::Acquire))),
        pause_probe: None,
        yield_poll_interval: Duration::from_millis(2),
    };

    let worker_cert = root
        .issue_worker_cert(AttestedClaims::personal("desktop-workstation"))
        .expect("issue worker cert");

    let worker = PullWorker::connect(
        coord.local_addr(),
        worker_cert,
        WorkerCapabilities::detect_local("desktop-workstation"),
        Arc::new(BlobStore::in_memory()),
        polite,
        |ctx, payload| {
            if payload == b"sleep" {
                let end = Instant::now() + Duration::from_secs(5);
                while Instant::now() < end {
                    if ctx.is_cancelled() {
                        return Err("cancelled".into());
                    }
                    thread::sleep(Duration::from_millis(1));
                }
            }
            Ok(b"ok".to_vec())
        },
    )
    .expect("connect polite worker");

    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));

    // 1. Desktop GPU busy initially -> polite worker yields until desktop releases GPU.
    let release_flag = Arc::clone(&desktop_gpu_busy);
    let releaser = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        release_flag.store(false, Ordering::Release);
    });

    let batch_job = ClusterJob::new(1, vec![ChunkSpec::new(0, b"fast".to_vec())])
        .with_priority(JobPriority::Batch);
    let rep = coord
        .submit_job_with_policy(&batch_job, &[], &ClusterCancelToken::none())
        .expect("batch job completes once desktop GPU releases");
    releaser.join().unwrap();

    assert_eq!(rep.results.len(), 1);
    assert!(
        worker.polite_yield_count() >= 1,
        "polite worker must record yields while desktop GPU was busy"
    );
    assert_eq!(mem_budget.used_bytes(), 0);

    // 2. Oversized chunk memory requirement (`2048 > 1024`) rejected cleanly by MemoryBudget!
    let oom_job =
        ClusterJob::new(2, vec![ChunkSpec::new(0, b"fast".to_vec())]).with_limits(JobLimits {
            max_memory_bytes: 2048,
            chunk_timeout: Duration::from_secs(5),
            max_retries: 0,
        });
    let oom_err = coord
        .submit_job_with_policy(&oom_job, &[], &ClusterCancelToken::none())
        .expect_err("oversized memory chunk must fail cleanly");
    assert!(matches!(oom_err, ClusterError::ChunkFailed { .. }));

    // 3. Remote `< 50 ms` cancellation preemption over TLS 1.3 mTLS outbound pull worker.
    let cancel = ClusterCancelToken::new();
    let cancel_trigger = cancel.clone();
    let t_cancel = Arc::new(std::sync::Mutex::new(None));
    let t_cancel_w = Arc::clone(&t_cancel);

    let killer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        *t_cancel_w.lock().unwrap() = Some(Instant::now());
        cancel_trigger.cancel();
    });

    let sleep_job = ClusterJob::new(3, vec![ChunkSpec::new(0, b"sleep".to_vec())])
        .with_priority(JobPriority::Interactive);
    let cancel_err = coord
        .submit_job_with_policy(&sleep_job, &[], &cancel)
        .expect_err("cancelled pull job must return Cancelled");
    let done_at = Instant::now();
    killer.join().unwrap();

    assert!(matches!(cancel_err, ClusterError::Cancelled));
    let latency = done_at.saturating_duration_since(t_cancel.lock().unwrap().unwrap());
    assert!(
        latency < Duration::from_millis(50),
        "TLS 1.3 pull worker cancel preemption took {latency:?}, expected < 50 ms"
    );

    worker.shutdown();
    coord.shutdown();
}
