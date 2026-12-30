//! CR24 end-to-end certification covering:
//! 1. Live OS-enforced process confinement (macOS Seatbelt `sandbox-exec -p <SBPL>`):
//!    - Confined child reading `/etc/passwd` fails with `PermissionDenied`.
//!    - Confined child reading or touching `$HOME` fails with `PermissionDenied`.
//!    - Confined child opening TCP or UDP sockets fails with `PermissionDenied`.
//!    - Confined child opening an unallow-listed POSIX SHM segment fails with OS permission error.
//!    - Confined child transfers a full `256 MB` (`256 * 1024 * 1024` B) `ShmBulkArena` payload
//!      zero-copy across the sandbox boundary with `< 10 ms` warm transfer latency and 100%
//!      verified byte integrity.
//! 2. Deterministic 64-bit-seeded cluster fault-injection suite across `1,000` distinct seeds
//!    exercising all 5 fault classes (worker drops, `PauseBarrier` / thermal-battery stalls,
//!    partial writes / corrupted frame digests, TLS certificate expiries & CRL revocations, and
//!    coordinator↔worker clock skew) on multi-stage `DagSpec` graphs with `0` lost outputs, `0`
//!    duplicated outputs, identical content-addressed outputs, and bit-identical replay.

use cauldrun_cluster::{
    ArtifactPolicy, AttestedClaims, BlobDigest, BlobStoreBackend, ClusterCancelToken, ClusterError,
    DagNode, DagNodeOutput, DagSpec, ENV_SANDBOX_ROLE, ENV_SHM_BULK_BYTES, ENV_SHM_BULK_NAME,
    PowerThermalSnapshot, RetentionPolicy, SandboxBackend, SandboxProfile, SimCluster,
    SimFaultKind, SimFaultProfile, SimWorkerSpec, ThermalPressure, TrustRoot, WorkerSandboxPolicy,
    confine_current_process, current_sandbox_backend,
};
use cauldrun_scheduler::ShmBulkArena;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::net::{TcpListener, UdpSocket};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const PROBE_CHILD_ENV: &str = "CAULDRUN_CR24_SANDBOX_CHILD";
const PROBE_SELF_CONFINE_ENV: &str = "CAULDRUN_CR24_SELF_CONFINE_CHILD";
const PROBE_HOME_ENV: &str = "CAULDRUN_CR24_PROBE_HOME";
const PROBE_DENIED_SHM_ENV: &str = "CAULDRUN_CR24_DENIED_SHM";
const PROBE_ALLOW_RO_ENV: &str = "CAULDRUN_CR24_ALLOW_RO";
const PROBE_ALLOW_RW_ENV: &str = "CAULDRUN_CR24_ALLOW_RW";

const SHM_BULK_256_MB: usize = 256 * 1024 * 1024;
const ONE_MIB: usize = 1024 * 1024;

static PROBE_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_shm_name(prefix: &str) -> String {
    let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() % 100_000;
    format!("{prefix}_{pid}_{seq}")
}

fn build_reference_1mib_pattern() -> Vec<u8> {
    let mut block = vec![0u8; ONE_MIB];
    let (chunks, _) = block.as_chunks_mut::<8>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        let v = (idx as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0x243f_6a88_85a3_08d3);
        *chunk = v.to_le_bytes();
    }
    block
}

fn expected_mib_markers(mib_idx: usize) -> (u8, u8) {
    let head = ((mib_idx.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8;
    let tail = ((mib_idx.wrapping_mul(73).wrapping_add(29)) & 0xff) as u8;
    (head, tail)
}

fn fill_256mb_payload(dst: &mut [u8], pattern_1mib: &[u8]) {
    assert_eq!(dst.len(), SHM_BULK_256_MB);
    assert_eq!(pattern_1mib.len(), ONE_MIB);

    for (mib_idx, chunk) in dst.chunks_mut(ONE_MIB).enumerate() {
        chunk.copy_from_slice(pattern_1mib);
        let (head, tail) = expected_mib_markers(mib_idx);
        chunk[0] = head;
        chunk[ONE_MIB - 1] = tail;
    }
}

fn verify_256mb_payload(view: &[u8], pattern_1mib: &[u8]) {
    assert_eq!(view.len(), SHM_BULK_256_MB);
    assert_eq!(pattern_1mib.len(), ONE_MIB);

    let pattern_body = &pattern_1mib[1..ONE_MIB - 1];

    for (mib_idx, chunk) in view.chunks(ONE_MIB).enumerate() {
        let (head, tail) = expected_mib_markers(mib_idx);
        assert_eq!(chunk[0], head, "head marker mismatch in MiB {mib_idx}");
        assert_eq!(
            chunk[ONE_MIB - 1],
            tail,
            "tail marker mismatch in MiB {mib_idx}"
        );
        assert_eq!(
            &chunk[1..ONE_MIB - 1],
            pattern_body,
            "payload body mismatch in MiB {mib_idx}"
        );
    }
}

fn run_confined_child_probe() {
    assert_eq!(
        std::env::var(ENV_SANDBOX_ROLE).as_deref(),
        Ok("cluster-worker"),
        "expected cluster-worker role env"
    );

    // 1. Reading `/etc/passwd` (and `/private/etc/passwd`) must fail with PermissionDenied.
    let passwd_err = fs::read("/etc/passwd").expect_err("reading /etc/passwd must be denied");
    assert_eq!(
        passwd_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied reading /etc/passwd, got: {passwd_err}"
    );

    // 2. Listing and touching `$HOME` must fail with PermissionDenied.
    let home = PathBuf::from(std::env::var(PROBE_HOME_ENV).expect("missing probe HOME env"));
    let home_list_err = fs::read_dir(&home).expect_err("listing $HOME must be denied");
    assert_eq!(
        home_list_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied listing $HOME, got: {home_list_err}"
    );

    let touch_path = home.join(".cauldrun_cr24_sandbox_escape_probe");
    let home_touch_err = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&touch_path)
        .expect_err("touching a file inside $HOME must be denied");
    assert_eq!(
        home_touch_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied creating file in $HOME, got: {home_touch_err}"
    );

    // 3. Creating TCP and UDP sockets must fail with PermissionDenied.
    let tcp_err = TcpListener::bind("127.0.0.1:0").expect_err("TCP socket bind must be denied");
    assert_eq!(
        tcp_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied binding TCP socket, got: {tcp_err}"
    );

    let udp_err = UdpSocket::bind("127.0.0.1:0").expect_err("UDP socket bind must be denied");
    assert_eq!(
        udp_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied binding UDP socket, got: {udp_err}"
    );

    // 4. Opening an unallow-listed SHM segment must fail.
    let denied_shm = std::env::var(PROBE_DENIED_SHM_ENV).expect("missing denied SHM name");
    let denied_err = ShmBulkArena::open(&denied_shm, 4096)
        .expect_err("opening unallow-listed SHM segment must fail");
    let denied_msg = denied_err.to_string();
    assert!(
        denied_msg.contains("Operation not permitted")
            || denied_msg.contains("Permission denied")
            || denied_msg.contains("shm_open"),
        "expected OS permission failure on unallow-listed SHM, got: {denied_msg}"
    );

    // 4b. Explicit allow_read_paths file can be read (not written) and explicit allow_write_paths
    //     scratch dir can be written and read back.
    let ro_path = PathBuf::from(std::env::var(PROBE_ALLOW_RO_ENV).expect("missing allow RO path"));
    let ro_contents = fs::read(&ro_path).expect("reading allow-listed read-only file must succeed");
    assert_eq!(ro_contents, b"osdi-readonly-model-bytes");

    let ro_write_err = OpenOptions::new()
        .append(true)
        .open(&ro_path)
        .expect_err("writing to read-only allow-listed file must be denied");
    assert_eq!(ro_write_err.kind(), ErrorKind::PermissionDenied);

    let rw_dir = PathBuf::from(std::env::var(PROBE_ALLOW_RW_ENV).expect("missing allow RW dir"));
    let rw_file = rw_dir.join("child_output.bin");
    fs::write(&rw_file, b"confined-worker-output")
        .expect("writing inside allow-listed scratch dir must succeed");
    assert_eq!(
        fs::read(&rw_file).expect("reading back scratch file"),
        b"confined-worker-output"
    );

    // 5. Open the explicitly allow-listed 256 MB ShmBulkArena, warm page tables, verify zero-copy
    //    transfer and acknowledge both handshake phases.
    let shm_name = std::env::var(ENV_SHM_BULK_NAME).expect("missing allow-listed SHM name");
    let shm_bytes: usize = std::env::var(ENV_SHM_BULK_BYTES)
        .expect("missing SHM bytes env")
        .parse()
        .expect("parse SHM bytes");
    assert_eq!(shm_bytes, SHM_BULK_256_MB);

    let arena = ShmBulkArena::open(&shm_name, shm_bytes).expect("open allow-listed 256 MB SHM");
    let pattern_1mib = build_reference_1mib_pattern();

    // Wait for parent warm-up publication (seq == 1) and prefault child page tables across 256 MB.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (seq, len) = arena.published();
        if seq >= 1 {
            let warm_view = arena.payload_slice(len).expect("warm slice");
            let mut acc = 0u8;
            for offset in (0..warm_view.len()).step_by(16 * 1024) {
                acc ^= warm_view[offset];
            }
            std::hint::black_box(acc);
            arena.acknowledge(1);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for warm seq 1"
        );
        std::thread::yield_now();
    }

    // Wait for timed 256 MB transfer publication (seq == 2), acknowledge zero-copy receipt
    // immediately after validating headers/sampled strides, then verify all 268,435,456 bytes!
    loop {
        let (seq, len) = arena.published();
        if seq >= 2 {
            assert_eq!(len, SHM_BULK_256_MB);
            let view = arena.payload_slice(len).expect("256 MB zero-copy view");

            // Fast zero-copy integrity check across every MiB boundary before acking seq 2,
            // followed by complete byte-for-byte 256 MB verification before exiting!
            for mib_idx in 0..(SHM_BULK_256_MB / ONE_MIB) {
                let base = mib_idx * ONE_MIB;
                let (head, tail) = expected_mib_markers(mib_idx);
                assert_eq!(view[base], head);
                assert_eq!(view[base + ONE_MIB - 1], tail);
            }
            arena.acknowledge(2);

            verify_256mb_payload(view, &pattern_1mib);
            arena.acknowledge(3);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for transfer seq 2"
        );
        std::thread::yield_now();
    }
}

#[cfg(target_os = "macos")]
#[test]
fn seatbelt_sandbox_denies_passwd_home_network_and_transfers_256mb_shm_under_10ms() {
    if std::env::var_os(PROBE_CHILD_ENV).is_some() {
        run_confined_child_probe();
        return;
    }

    assert_eq!(current_sandbox_backend(), SandboxBackend::MacOsSeatbelt);

    let shm_name = unique_shm_name("cr24_bulk256");
    let denied_shm_name = unique_shm_name("cr24_denied");

    let mut arena =
        ShmBulkArena::create(&shm_name, SHM_BULK_256_MB).expect("create 256 MB ShmBulkArena");
    let _denied_arena =
        ShmBulkArena::create(&denied_shm_name, 4096).expect("create unallow-listed SHM");

    // Pre-build deterministic 256 MB payload pattern and prefault arena pages before spawning.
    let pattern_1mib = build_reference_1mib_pattern();
    let mut staging_256mb = vec![0u8; SHM_BULK_256_MB];
    fill_256mb_payload(&mut staging_256mb, &pattern_1mib);

    // Warm parent PTEs on the 256 MB SHM mapping and publish seq = 1 for child prefaulting.
    {
        let buf = arena.payload_mut();
        for offset in (0..buf.len()).step_by(16 * 1024) {
            buf[offset] = 0;
        }
    }
    arena.publish(SHM_BULK_256_MB).expect("publish warm seq 1");

    let current_exe = std::env::current_exe().expect("resolve current test binary");
    let home = std::env::var("HOME").expect("HOME env must be set on macOS");

    let probe_root =
        std::env::temp_dir().join(format!("cauldrun_cr24_probe_{}", std::process::id()));
    let ro_file = probe_root.join("model.osdi");
    let rw_dir = probe_root.join("scratch");
    let _ = fs::remove_dir_all(&probe_root);
    fs::create_dir_all(&rw_dir).expect("create probe scratch dir");
    fs::write(&ro_file, b"osdi-readonly-model-bytes").expect("write probe RO file");

    let policy = WorkerSandboxPolicy::strict_worker()
        .with_read_path(&ro_file)
        .with_write_path(&rw_dir)
        .with_bulk_arena(&arena);
    let mut cmd = policy.command_for_bulk_arena(&current_exe, &arena);
    cmd.args([
        "--exact",
        "seatbelt_sandbox_denies_passwd_home_network_and_transfers_256mb_shm_under_10ms",
        "--test-threads=1",
        "--nocapture",
    ])
    .env(PROBE_CHILD_ENV, "1")
    .env(PROBE_HOME_ENV, &home)
    .env(PROBE_DENIED_SHM_ENV, &denied_shm_name)
    .env(PROBE_ALLOW_RO_ENV, &ro_file)
    .env(PROBE_ALLOW_RW_ENV, &rw_dir)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd.spawn().expect("spawn Seatbelt-confined child probe");
    assert_eq!(child.backend(), SandboxBackend::MacOsSeatbelt);

    // Wait until confined child has passed /etc/passwd, $HOME, TCP/UDP, denied-SHM checks and
    // prefaulted its 256 MB SHM view (ack seq == 1).
    let deadline = Instant::now() + Duration::from_secs(15);
    while arena.acknowledged_seq() < 1 {
        if let Some(status) = child.try_wait().expect("poll child status") {
            let out = child.wait_with_output().expect("collect child output");
            panic!(
                "confined child exited prematurely ({status}):\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for child ack 1"
        );
        std::thread::yield_now();
    }

    // Measure warm 256 MB SHM payload transfer across the confined child boundary:
    // parallel multi-core write of all 256 MiB into hot SHM + atomic publish + confined child
    // zero-copy receive & per-MiB boundary verification + atomic ack.
    let transfer_start = Instant::now();
    let copy_lanes = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
    let slice_bytes = SHM_BULK_256_MB.div_ceil(copy_lanes);
    {
        let shm_dst = arena.payload_mut();
        std::thread::scope(|scope| {
            for (dst_chunk, src_chunk) in shm_dst
                .chunks_mut(slice_bytes)
                .zip(staging_256mb.chunks(slice_bytes))
            {
                scope.spawn(move || {
                    dst_chunk.copy_from_slice(src_chunk);
                });
            }
        });
    }
    let publish_start = Instant::now();
    arena
        .publish(SHM_BULK_256_MB)
        .expect("publish 256 MB payload seq 2");

    while arena.acknowledged_seq() < 2 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for child 256 MB ack 2"
        );
        std::hint::spin_loop();
    }
    let zero_copy_handoff = publish_start.elapsed();
    let transfer_elapsed = transfer_start.elapsed();

    // Wait for child's exhaustive byte-by-byte verification of all 268,435,456 bytes (ack 3).
    while arena.acknowledged_seq() < 3 {
        if let Some(status) = child.try_wait().expect("poll child status") {
            let out = child.wait_with_output().expect("collect child output");
            panic!(
                "confined child failed full 256 MB verification ({status}):\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for full verification ack 3"
        );
        std::thread::yield_now();
    }

    let output = child
        .wait_with_output()
        .expect("wait for confined child probe");
    assert!(
        output.status.success(),
        "confined child failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let transfer_ms = transfer_elapsed.as_secs_f64() * 1_000.0;
    let handoff_us = zero_copy_handoff.as_secs_f64() * 1_000_000.0;
    let throughput_gbs = (SHM_BULK_256_MB as f64) / transfer_elapsed.as_secs_f64() / 1e9;
    println!(
        "[CR24 Seatbelt] 256 MB ShmBulkArena warm transfer across confined child: {transfer_ms:.3} ms ({throughput_gbs:.2} GB/s; zero-copy publish->ack {handoff_us:.1} us)"
    );

    assert!(
        transfer_elapsed < Duration::from_millis(10),
        "expected warm 256 MB SHM transfer < 10 ms, measured {transfer_ms:.3} ms"
    );

    assert_eq!(
        fs::read(rw_dir.join("child_output.bin")).expect("read confined child scratch output"),
        b"confined-worker-output"
    );
    let _ = fs::remove_dir_all(&probe_root);
}

#[cfg(target_os = "macos")]
#[test]
fn confine_current_process_enforces_macos_seatbelt_in_subprocess() {
    if std::env::var_os(PROBE_SELF_CONFINE_ENV).is_some() {
        let backend =
            confine_current_process(&SandboxProfile::strict()).expect("in-process Seatbelt init");
        assert_eq!(backend, SandboxBackend::MacOsSeatbelt);

        let passwd_err = fs::read("/etc/passwd").expect_err("/etc/passwd must be denied");
        assert_eq!(passwd_err.kind(), ErrorKind::PermissionDenied);

        let tcp_err = TcpListener::bind("127.0.0.1:0").expect_err("TCP bind must be denied");
        assert_eq!(tcp_err.kind(), ErrorKind::PermissionDenied);
        return;
    }

    let exe = std::env::current_exe().expect("resolve current test binary");
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            "confine_current_process_enforces_macos_seatbelt_in_subprocess",
            "--test-threads=1",
        ])
        .env(PROBE_SELF_CONFINE_ENV, "1")
        .output()
        .expect("spawn self-confine child");

    assert!(
        out.status.success(),
        "self-confine probe failed ({}):\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn build_multistage_dag(in_a: BlobDigest, in_b: BlobDigest) -> DagSpec {
    let spice_tool = BlobDigest::compute(b"ginger-spice-v0.5");
    let calc_tool = BlobDigest::compute(b"witchcraft-calcval-v0.2");
    let signoff_tool = BlobDigest::compute(b"cauldrun-signoff-v0.3");

    DagSpec::new(vec![
        DagNode::new("sim_tt", spice_tool)
            .with_inputs(vec![in_a])
            .with_params(b"corner=tt;temp=27".to_vec()),
        DagNode::new("sim_ff", spice_tool)
            .with_inputs(vec![in_a])
            .with_params(b"corner=ff;temp=-40".to_vec()),
        DagNode::new("sim_ss", spice_tool)
            .with_inputs(vec![in_b])
            .with_params(b"corner=ss;temp=125".to_vec()),
        DagNode::new("calc_gain_fast", calc_tool)
            .with_dependencies(vec!["sim_tt".into(), "sim_ff".into()])
            .with_params(b"expr=gain(tt,ff)".to_vec()),
        DagNode::new("calc_gain_slow", calc_tool)
            .with_dependencies(vec!["sim_tt".into(), "sim_ss".into()])
            .with_params(b"expr=gain(tt,ss)".to_vec()),
        DagNode::new("pv_drc_merge", signoff_tool)
            .with_dependencies(vec!["calc_gain_fast".into(), "calc_gain_slow".into()])
            .with_params(b"rule=metal1_spacing".to_vec()),
        DagNode::new("signoff_summary", signoff_tool)
            .with_dependencies(vec!["pv_drc_merge".into(), "sim_ss".into()])
            .with_params(b"summary=all_corners".to_vec()),
    ])
}

fn deterministic_dag_runner(
    node: &DagNode,
    inputs: &[BlobDigest],
    cas: &dyn BlobStoreBackend,
) -> Result<DagNodeOutput, ClusterError> {
    let mut payload = Vec::with_capacity(64 + node.params.len() + inputs.len() * 32);
    payload.extend_from_slice(b"cr24-out:");
    payload.extend_from_slice(node.id.as_bytes());
    payload.push(b':');
    payload.extend_from_slice(&node.params);

    for digest in inputs {
        let blob = cas.get(digest)?.ok_or_else(|| ClusterError::Protocol {
            message: format!("missing upstream CAS blob {digest}"),
        })?;
        payload.extend_from_slice(&blob);
    }

    let out_digest = BlobDigest::compute(&payload);
    cas.put_verified(out_digest, payload)?;

    Ok(DagNodeOutput {
        output_blobs: vec![out_digest],
        metadata: node.id.as_bytes().to_vec(),
    })
}

fn build_sim_workers() -> Vec<SimWorkerSpec> {
    vec![
        SimWorkerSpec::personal("mac-studio-ac")
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
            .with_base_latency_ms(6),
        SimWorkerSpec::personal("linux-epyc-ac")
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
            .with_base_latency_ms(8),
        SimWorkerSpec::personal("macbook-battery")
            .with_power_thermal(PowerThermalSnapshot::battery(
                Some(65),
                ThermalPressure::Fair,
                0,
            ))
            .with_base_latency_ms(10),
        SimWorkerSpec::personal("workstation-peer")
            .with_power_thermal(PowerThermalSnapshot::ac_nominal(0))
            .with_base_latency_ms(7)
            .with_clock_skew_ms(250),
    ]
}

#[test]
fn deterministic_1000_seed_fault_injection_has_zero_lost_or_duplicated_outputs_and_exact_replay() {
    let shared_root = TrustRoot::derive(b"cr24-1000-seed-shared-ca-v1");
    let workers = build_sim_workers();
    let chaos = SimFaultProfile::chaos();

    let mut baseline_outputs: Option<BTreeMap<String, Vec<BlobDigest>>> = None;
    let mut fault_totals: BTreeMap<SimFaultKind, usize> = BTreeMap::new();
    let mut total_attempts = 0usize;
    let mut total_retries = 0usize;
    let mut total_dup_prevented = 0usize;
    let mut saved_replays: Vec<(u64, cauldrun_cluster::SimDagRunReport)> = Vec::new();

    let suite_start = Instant::now();

    for idx in 0..1_000u64 {
        let seed = 0xC240_0000_0000_0001u64.wrapping_add(idx.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut cluster =
            SimCluster::with_trust_root(seed, shared_root.clone(), workers.clone(), chaos);

        let in_a = cluster.cas().put_with_retention(
            b"M1 out in 0 0 nfet L=14n W=1u; C1 out 0 2f".to_vec(),
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        let in_b = cluster.cas().put_with_retention(
            b"M2 out in vdd vdd pfet L=14n W=2u; R1 out 0 10k".to_vec(),
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        let dag = build_multistage_dag(in_a, in_b);

        let report = cluster
            .execute_dag(&dag, &ClusterCancelToken::none(), deterministic_dag_runner)
            .unwrap_or_else(|err| panic!("seed {seed:#018x} (idx={idx}) failed: {err}"));

        assert_eq!(report.lost_outputs, 0, "lost outputs on seed {seed:#018x}");
        assert_eq!(
            report.duplicated_outputs, 0,
            "duplicated outputs on seed {seed:#018x}"
        );
        assert_eq!(report.dag_report.receipts.len(), dag.nodes.len());
        assert_eq!(report.dag_report.executed_nodes, dag.nodes.len());
        assert_eq!(report.dag_report.cache_hits, 0);

        let outputs: BTreeMap<String, Vec<BlobDigest>> = report
            .dag_report
            .receipts
            .iter()
            .map(|(k, r)| (k.clone(), r.output_blobs.clone()))
            .collect();

        if let Some(ref expected) = baseline_outputs {
            assert_eq!(
                &outputs, expected,
                "seed {seed:#018x} diverged from canonical content-addressed DAG outputs"
            );
        } else {
            baseline_outputs = Some(outputs);
        }

        total_attempts += report.total_attempts;
        total_retries += report.total_retries;
        total_dup_prevented += report.duplicate_commits_prevented;

        for ev in &report.events {
            *fault_totals.entry(ev.kind).or_insert(0) += 1;
        }

        // Verify 100% TaskReceiptCache memoization on immediate second run on select seeds.
        if idx % 100 == 0 {
            let warm = cluster
                .execute_dag(&dag, &ClusterCancelToken::none(), deterministic_dag_runner)
                .expect("warm cached DAG rerun");
            assert_eq!(warm.dag_report.cache_hits, dag.nodes.len());
            assert_eq!(warm.dag_report.executed_nodes, 0);
            assert_eq!(warm.total_attempts, 0);
            assert_eq!(warm.lost_outputs, 0);
            assert_eq!(warm.duplicated_outputs, 0);
        }

        // Save 32 evenly spaced seeds for exact bit-identical replay verification.
        if idx % 31 == 0 {
            saved_replays.push((seed, report));
        }
    }

    let elapsed = suite_start.elapsed();

    // Every single one of the 5 fault classes + recovery transitions must have fired across the
    // 1,000-seed corpus.
    for required_kind in [
        SimFaultKind::WorkerDrop,
        SimFaultKind::PauseBarrierThermalStall,
        SimFaultKind::PartialWriteOrDigestCorruption,
        SimFaultKind::TlsCertExpired,
        SimFaultKind::TlsCertRevoked,
        SimFaultKind::ClockSkewInjected,
        SimFaultKind::CertRotated,
        SimFaultKind::WorkerReconnected,
        SimFaultKind::TaskRedistributed,
    ] {
        let count = fault_totals.get(&required_kind).copied().unwrap_or(0);
        assert!(
            count > 0,
            "expected fault/recovery class {required_kind:?} to occur across 1,000 seeds"
        );
    }

    // Re-run all saved seeds from scratch and verify bit-identical event traces, receipts, and
    // replay digests.
    for (seed, original) in &saved_replays {
        let mut cluster =
            SimCluster::with_trust_root(*seed, shared_root.clone(), workers.clone(), chaos);

        let in_a = cluster.cas().put_with_retention(
            b"M1 out in 0 0 nfet L=14n W=1u; C1 out 0 2f".to_vec(),
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        let in_b = cluster.cas().put_with_retention(
            b"M2 out in vdd vdd pfet L=14n W=2u; R1 out 0 10k".to_vec(),
            RetentionPolicy::DiskCache { max_ttl: None },
        );
        let dag = build_multistage_dag(in_a, in_b);

        let replayed = cluster
            .execute_dag(&dag, &ClusterCancelToken::none(), deterministic_dag_runner)
            .expect("deterministic replay");

        assert_eq!(
            replayed.replay_digest, original.replay_digest,
            "replay digest mismatch for seed {seed:#018x}"
        );
        assert_eq!(
            &replayed, original,
            "full SimDagRunReport replay mismatch for seed {seed:#018x}"
        );
    }

    println!(
        "[CR24 SimTest] 1,000 seeds completed in {:.2} s | attempts={} retries={} dup_commits_fenced={} lost=0 duplicated=0 | replayed_verified={} | faults={:?}",
        elapsed.as_secs_f64(),
        total_attempts,
        total_retries,
        total_dup_prevented,
        saved_replays.len(),
        fault_totals
    );
}

#[test]
fn simtest_enforces_trust_zone_isolation_cancellation_and_retry_limits() {
    let foundry_policy = ArtifactPolicy::strict_foundry("vpc-kms");
    let workers = vec![
        SimWorkerSpec::personal("personal-node"),
        SimWorkerSpec::personal("vpc-kms-node")
            .with_claims(AttestedClaims::in_zone("vpc-kms-node", "vpc-kms")),
    ];

    let mut cluster = SimCluster::new(0x1234_5678, workers.clone(), SimFaultProfile::chaos());
    let input = cluster.cas().put_with_retention(
        b"nda-pdk-netlist".to_vec(),
        RetentionPolicy::RamOnly { ttl_job_end: true },
    );
    let tool = BlobDigest::compute(b"nda-spice-tool");

    let dag = DagSpec::new(vec![
        DagNode::new("secure_sim", tool)
            .with_inputs(vec![input])
            .with_policies(vec![foundry_policy.clone()]),
        DagNode::new("secure_calc", tool)
            .with_dependencies(vec!["secure_sim".into()])
            .with_policies(vec![foundry_policy]),
    ]);

    let report = cluster
        .execute_dag(&dag, &ClusterCancelToken::none(), deterministic_dag_runner)
        .expect("foundry-zone DAG succeeds on authorized peer");

    assert_eq!(report.lost_outputs, 0);
    assert_eq!(report.duplicated_outputs, 0);
    assert_eq!(report.dag_report.executed_nodes, 2);

    // Every worker event recorded for the foundry DAG must involve only `vpc-kms-node` or cluster-wide events.
    for ev in &report.events {
        if ev.node_id.is_some() {
            assert_eq!(
                ev.worker_id.as_deref(),
                Some("vpc-kms-node"),
                "unauthorized personal node must never receive vpc-kms task"
            );
        }
    }

    // RetriesExhausted triggers cleanly when fault probability is 100% and retry cap is small.
    let mut impossible = SimFaultProfile::none();
    impossible.partial_write_corrupt_bps = 10_000;
    impossible.max_retries_per_node = 3;

    let mut failing_cluster = SimCluster::new(77, workers, impossible);
    let simple_dag = DagSpec::new(vec![DagNode::new("always_corrupt", tool)]);

    assert!(matches!(
        failing_cluster.execute_dag(
            &simple_dag,
            &ClusterCancelToken::none(),
            deterministic_dag_runner
        ),
        Err(ClusterError::RetriesExhausted { attempts: 4, .. })
    ));
}
