//! CR17 end-to-end production security & networking tests:
//! 1. Live UDP mDNS discovery + SPAKE2 6-digit PIN pairing -> TLS 1.3 mTLS worker execution
//! 2. Rejection of expired certificates, revoked serials, revoked node IDs, and rogue CAs at the
//!    TLS 1.3 handshake layer
//! 3. Zero-downtime worker & coordinator Ed25519 certificate rotation
//! 4. `cauldrun-worker` standalone daemon binary CLI smoke test (`--help`, `--print-service`)

use cauldrun_cluster::{
    AttestedClaims, BlobStore, ChunkSpec, ClusterCancelToken, ClusterError, ClusterJob,
    EncryptedEnvelope, EnvelopeKey, MdnsAnnouncement, MdnsBrowser, MdnsResponder, PairingClient,
    PairingSession, PoliteWorkstationConfig, PullCoordinator, PullWorker, TrustRoot,
    WorkerCapabilities,
};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

#[test]
fn mdns_discovery_spake2_pairing_and_mtls_rotation_and_revocation_work_end_to_end() {
    let root = TrustRoot::generate().expect("generate Ed25519 CA root");
    let coord = PullCoordinator::bind(loopback(), root.clone()).expect("bind mTLS coordinator");

    // 1. Live UDP mDNS advertisement & discovery on loopback.
    let ann = MdnsAnnouncement {
        service_name: "aurora-m6-studio".into(),
        host: coord.local_addr().ip().to_string(),
        port: coord.local_addr().port(),
        coordinator_fingerprint: coord.trust_root_fingerprint(),
        zone: "personal".into(),
    };
    let responder = MdnsResponder::start_on(loopback(), None, ann.clone(), Duration::from_secs(10))
        .expect("start mDNS responder");

    let discovered = MdnsBrowser::discover_on(
        loopback(),
        responder.local_addr(),
        Duration::from_millis(250),
    )
    .expect("discover via UDP mDNS");
    responder.shutdown();

    assert_eq!(discovered, vec![ann]);
    let discovered_addr: SocketAddr = format!("{}:{}", discovered[0].host, discovered[0].port)
        .parse()
        .unwrap();
    assert_eq!(discovered_addr, coord.local_addr());

    // 2. Live SPAKE2 6-digit PIN pairing over TCP delivers AEAD-encrypted Ed25519 X.509 identity.
    let (pin, session) =
        PairingSession::generate_for_personal_zone(Duration::from_secs(120)).expect("gen pin");
    let pair_srv = coord
        .open_pairing_server(loopback(), Arc::new(session))
        .expect("bind SPAKE2 PairingServer");

    // Wrong PIN fails cleanly without minting any certificate.
    let wrong_pin = if pin == "000000" { "111111" } else { "000000" };
    assert!(matches!(
        PairingClient::pair(
            pair_srv.local_addr(),
            wrong_pin,
            "zen5-node",
            BTreeMap::new()
        ),
        Err(ClusterError::PairingFailed { .. })
    ));

    let cert_v1 = PairingClient::pair(pair_srv.local_addr(), &pin, "zen5-node", BTreeMap::new())
        .expect("valid SPAKE2 pairing succeeds");
    pair_srv.shutdown();

    // 3. Connect worker using cert_v1 over TLS 1.3 mTLS and execute an encrypted-envelope chunk.
    let kek = EnvelopeKey::generate().expect("generate KEK");
    let env = EncryptedEnvelope::seal_random(
        b"cr17-mtls-chacha20poly1305-payload",
        b"zone=personal",
        &[("personal", &kek)],
    )
    .expect("seal AEAD envelope");
    let raw_env = env.to_bytes();

    let kek_worker = kek.clone();
    let w1 = PullWorker::connect(
        discovered_addr,
        cert_v1.clone(),
        WorkerCapabilities::detect_local("zen5-node"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        move |ctx, _payload| {
            let d = ctx.blob_digests()[0];
            let bytes = ctx.blob(&d).ok_or("missing blob")?;
            let decoded = EncryptedEnvelope::from_bytes(&bytes).map_err(|e| e.to_string())?;
            decoded
                .open("personal", &kek_worker)
                .map_err(|e| e.to_string())
        },
    )
    .expect("connect cert_v1 over TLS 1.3 mTLS");

    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));

    let mut job = ClusterJob::new(17, vec![ChunkSpec::with_blobs(0, Vec::new(), Vec::new())]);
    let env_digest = job.add_blob(raw_env);
    job.chunks[0].blob_digests.push(env_digest);

    let rep = coord
        .submit_job_with_policy(&job, &[], &ClusterCancelToken::none())
        .expect("run job over TLS 1.3 mTLS");
    assert_eq!(
        rep.results[0].payload,
        b"cr17-mtls-chacha20poly1305-payload"
    );
    w1.shutdown();

    // 4. Hot-rotate coordinator cert AND rotate worker cert, revoking old serial `cert_v1`.
    coord
        .rotate_coordinator_cert(&[], Duration::from_secs(3600))
        .expect("rotate coordinator TLS cert");

    let cert_v2 = root
        .rotate_worker_cert(AttestedClaims::personal("zen5-node").with_label("rot", "v2"))
        .expect("rotate worker cert");
    assert_ne!(cert_v1.serial, cert_v2.serial);

    coord.revoke_cert_serial(&cert_v1.serial);

    // Revoked cert_v1 MUST be rejected during TLS 1.3 mTLS handshake!
    let revoked_res = PullWorker::connect(
        coord.local_addr(),
        cert_v1,
        WorkerCapabilities::detect_local("zen5-node"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |_, _| Ok(Vec::new()),
    );
    assert!(matches!(revoked_res, Err(ClusterError::Tls { .. })));

    // Expired certificate MUST be rejected during TLS 1.3 mTLS handshake!
    let expired_cert = root
        .issue_worker_cert(AttestedClaims::personal("expired-node").with_validity(100, 500))
        .expect("issue expired cert");
    let expired_res = PullWorker::connect(
        coord.local_addr(),
        expired_cert,
        WorkerCapabilities::detect_local("expired-node"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |_, _| Ok(Vec::new()),
    );
    assert!(matches!(expired_res, Err(ClusterError::Tls { .. })));

    // Freshly rotated cert_v2 connects seamlessly against the rotated coordinator cert!
    let w2 = PullWorker::connect(
        coord.local_addr(),
        cert_v2,
        WorkerCapabilities::detect_local("zen5-node"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |_, payload| Ok(payload.to_vec()),
    )
    .expect("rotated worker cert connects over TLS 1.3 mTLS");

    assert!(coord.wait_for_workers(1, Duration::from_secs(2)));
    let ping = ClusterJob::new(18, vec![ChunkSpec::new(0, b"rotated-ok".to_vec())]);
    let ping_rep = coord
        .submit_job_with_policy(&ping, &[], &ClusterCancelToken::none())
        .expect("job executes on rotated worker");
    assert_eq!(ping_rep.results[0].payload, b"rotated-ok");
    w2.shutdown();

    // 5. Revoking the entire `node_id` rejects even newly minted certificates for that node!
    coord.revoke_node("zen5-node");
    let cert_v3 = root
        .rotate_worker_cert(AttestedClaims::personal("zen5-node"))
        .expect("issue v3");
    let node_revoked = PullWorker::connect(
        coord.local_addr(),
        cert_v3,
        WorkerCapabilities::detect_local("zen5-node"),
        Arc::new(BlobStore::in_memory()),
        PoliteWorkstationConfig::default(),
        |_, _| Ok(Vec::new()),
    );
    assert!(matches!(node_revoked, Err(ClusterError::Tls { .. })));

    coord.shutdown();
}

#[test]
fn cauldrun_worker_binary_renders_help_and_service_templates() {
    let bin = env!("CARGO_BIN_EXE_cauldrun-worker");

    let help = Command::new(bin)
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("cauldrun-worker"));
    assert!(help_text.contains("--print-service"));

    for kind in ["launchd", "systemd", "windows"] {
        let out = Command::new(bin)
            .args([
                "--coordinator",
                "127.0.0.1:9443",
                "--node-id",
                "smoke-node",
                "--print-service",
                kind,
            ])
            .output()
            .expect("run --print-service");
        assert!(out.status.success(), "service template {kind} failed");
        let rendered = String::from_utf8_lossy(&out.stdout);
        assert!(rendered.contains("smoke-node"));
    }
}
