//! Standalone headless `cauldrun-worker` TLS 1.3 mTLS pull worker daemon.
#![forbid(unsafe_code)]

use cauldrun_cluster::{
    BlobStore, MdnsBrowser, NodeTlsIdentity, PairingClient, PoliteWorkstationConfig, PullWorker,
    WorkerCapabilities, WorkerCliAction, parse_worker_cli_args, render_service_template,
    worker_cli_help,
};
use cauldrun_core::MemoryBudget;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let action = match parse_worker_cli_args(&args) {
        Ok(action) => action,
        Err(err) => {
            eprintln!("error: {err}\n\n{}", worker_cli_help());
            return ExitCode::from(2);
        }
    };

    match action {
        WorkerCliAction::Help => {
            print!("{}", worker_cli_help());
            ExitCode::SUCCESS
        }
        WorkerCliAction::Version => {
            println!("cauldrun-worker {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        WorkerCliAction::PrintService { kind, config } => {
            print!("{}", render_service_template(kind, &config));
            ExitCode::SUCCESS
        }
        WorkerCliAction::Run(config) => match run_daemon(config) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("cauldrun-worker error: {err}");
                ExitCode::FAILURE
            }
        },
        _ => ExitCode::FAILURE,
    }
}

fn run_daemon(config: cauldrun_cluster::WorkerDaemonConfig) -> Result<(), String> {
    let coordinator_addr = resolve_coordinator_addr(&config)?;
    let identity = resolve_worker_identity(&config)?;

    let drain_requested = Arc::new(AtomicBool::new(false));
    let signal_flag = Arc::clone(&drain_requested);

    ctrlc::set_handler(move || {
        signal_flag.store(true, Ordering::Release);
    })
    .map_err(|err| format!("failed to install SIGINT/SIGTERM handler: {err}"))?;

    let blobs = match config.cas_dir {
        Some(dir) => Arc::new(BlobStore::with_disk_dir(dir)),
        None => Arc::new(BlobStore::in_memory()),
    };

    let pause_flag = Arc::clone(&drain_requested);
    let polite = PoliteWorkstationConfig {
        memory_budget: config
            .max_memory_mb
            .map(|mb| Arc::new(MemoryBudget::new(mb.saturating_mul(1024 * 1024)))),
        default_chunk_memory_bytes: 0,
        gpu_yield_probe: None,
        pause_probe: Some(Arc::new(move || pause_flag.load(Ordering::Acquire))),
        yield_poll_interval: Duration::from_millis(25),
    };

    let caps = WorkerCapabilities::detect_local(&config.node_id)
        .with_cost_tier(config.cost_tier)
        .with_label(format!("zone:{}", config.zone));

    let worker = PullWorker::connect(
        coordinator_addr,
        identity,
        caps,
        blobs,
        polite,
        |_ctx, payload| Ok(payload.to_vec()),
    )
    .map_err(|err| format!("failed to connect to coordinator {coordinator_addr}: {err}"))?;

    eprintln!(
        "cauldrun-worker `{}` connected over TLS 1.3 mTLS to {} (zone={})",
        config.node_id, coordinator_addr, config.zone
    );

    while !drain_requested.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(50));
    }

    eprintln!("cauldrun-worker draining and shutting down cleanly...");
    worker.shutdown();
    Ok(())
}

fn resolve_coordinator_addr(
    config: &cauldrun_cluster::WorkerDaemonConfig,
) -> Result<SocketAddr, String> {
    if let Some(addr) = config.coordinator_addr {
        return Ok(addr);
    }

    if config.discover_mdns {
        let found = MdnsBrowser::discover_multicast(Duration::from_secs(3))
            .map_err(|err| format!("mDNS discovery failed: {err}"))?;

        let first = found
            .into_iter()
            .find(|ann| ann.zone == config.zone)
            .ok_or_else(|| {
                format!(
                    "no Cauldrun coordinator discovered via mDNS for zone `{}`",
                    config.zone
                )
            })?;

        return format!("{}:{}", first.host, first.port)
            .parse::<SocketAddr>()
            .map_err(|err| format!("discovered mDNS endpoint invalid: {err}"));
    }

    Err("specify `--coordinator <HOST:PORT>` or `--discover`".into())
}

fn resolve_worker_identity(
    config: &cauldrun_cluster::WorkerDaemonConfig,
) -> Result<NodeTlsIdentity, String> {
    if let (Some(pair_addr), Some(pin)) = (config.pair_addr, config.pair_pin.as_deref()) {
        let mut labels = BTreeMap::new();
        labels.insert("arch".into(), std::env::consts::ARCH.into());
        labels.insert("os".into(), std::env::consts::OS.into());

        let identity = PairingClient::pair(pair_addr, pin, &config.node_id, labels)
            .map_err(|err| format!("SPAKE2 pairing failed: {err}"))?;

        if let Some(ref path) = config.identity_path {
            let bytes = identity.to_bytes();
            std::fs::write(path, bytes.as_slice())
                .map_err(|err| format!("failed to persist identity {}: {err}", path.display()))?;
        }

        return Ok(identity);
    }

    if let Some(ref path) = config.identity_path {
        let raw = std::fs::read(path)
            .map_err(|err| format!("failed to read identity {}: {err}", path.display()))?;
        return NodeTlsIdentity::from_bytes(&raw)
            .map_err(|err| format!("invalid identity file {}: {err}", path.display()));
    }

    Err("provide `--pair <HOST:PORT> --pin <6-DIGITS>` or `--identity <PATH>`".into())
}
