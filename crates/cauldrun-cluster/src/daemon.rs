//! Headless `cauldrun-worker` daemon CLI configuration, argument parser, and OS service
//! template generators (`launchd` for macOS, `systemd` for Linux, and Windows Service
//! PowerShell registration script).
#![forbid(unsafe_code)]

use crate::ClusterError;
use crate::pairing::validate_six_digit_pin;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Target operating-system service manager template rendered by [`render_service_template`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceTemplateKind {
    /// macOS `launchd` user/system agent property list (`.plist`).
    Launchd,
    /// Linux `systemd` service unit file (`.service`).
    Systemd,
    /// Windows Service PowerShell registration script (`.ps1`).
    Windows,
}

impl ServiceTemplateKind {
    /// Parse a CLI flag value (`"launchd"`, `"systemd"`, or `"windows"`).
    ///
    /// # Errors
    ///
    /// Returns [`ClusterError::Protocol`] for unknown template identifiers.
    pub fn parse(raw: &str) -> Result<Self, ClusterError> {
        match raw.to_ascii_lowercase().as_str() {
            "launchd" | "macos" => Ok(Self::Launchd),
            "systemd" | "linux" => Ok(Self::Systemd),
            "windows" | "win" => Ok(Self::Windows),
            other => Err(ClusterError::Protocol {
                message: format!(
                    "unknown service template `{other}`; expected `launchd`, `systemd`, or `windows`"
                ),
            }),
        }
    }
}

/// Configuration parsed for the standalone `cauldrun-worker` daemon process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerDaemonConfig {
    /// Worker node identifier embedded in SPAKE2 pairing / capability advertisements.
    pub node_id: String,
    /// Optional coordinator TLS 1.3 mTLS socket address.
    pub coordinator_addr: Option<SocketAddr>,
    /// Optional SPAKE2 pairing server socket address.
    pub pair_addr: Option<SocketAddr>,
    /// Optional 1-time 6-digit SPAKE2 pairing PIN.
    pub pair_pin: Option<String>,
    /// Whether to discover local coordinators via UDP mDNS (`_cauldrun._tcp.local.`).
    pub discover_mdns: bool,
    /// Expected trust-zone label (default `"personal"`).
    pub zone: String,
    /// Optional persistent disk directory for SHA-256 content-addressed blobs.
    pub cas_dir: Option<PathBuf>,
    /// Optional persisted [`crate::NodeTlsIdentity`] credential file path.
    pub identity_path: Option<PathBuf>,
    /// Optional cooperative [`cauldrun_core::MemoryBudget`] cap in MiB.
    pub max_memory_mb: Option<u64>,
    /// Scheduling cost tier (`0` = owned LAN hardware, higher = burst/cloud).
    pub cost_tier: u8,
}

impl Default for WorkerDaemonConfig {
    fn default() -> Self {
        Self {
            node_id: default_hostname(),
            coordinator_addr: None,
            pair_addr: None,
            pair_pin: None,
            discover_mdns: false,
            zone: "personal".into(),
            cas_dir: None,
            identity_path: None,
            max_memory_mb: None,
            cost_tier: 0,
        }
    }
}

/// Action selected by parsing `cauldrun-worker` CLI arguments.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerCliAction {
    /// Print CLI help usage and exit `0`.
    Help,
    /// Print version string and exit `0`.
    Version,
    /// Print an OS service template and exit `0`.
    PrintService {
        /// Target service manager template kind.
        kind: ServiceTemplateKind,
        /// Configuration embedded into the generated service definition.
        config: WorkerDaemonConfig,
    },
    /// Run the live headless `cauldrun-worker` daemon loop.
    Run(WorkerDaemonConfig),
}

/// Parse CLI arguments (excluding `argv[0]`) for the `cauldrun-worker` daemon.
///
/// # Errors
///
/// Returns [`ClusterError::Protocol`] or [`ClusterError::PairingFailed`] on unknown flags or
/// invalid values.
pub fn parse_worker_cli_args(args: &[String]) -> Result<WorkerCliAction, ClusterError> {
    let mut cfg = WorkerDaemonConfig::default();
    let mut print_service: Option<ServiceTemplateKind> = None;
    let mut i = 0usize;

    while i < args.len() {
        let arg = args[i].as_str();

        match arg {
            "-h" | "--help" => return Ok(WorkerCliAction::Help),
            "-V" | "--version" => return Ok(WorkerCliAction::Version),
            "--discover" => {
                cfg.discover_mdns = true;
                i += 1;
            }
            "--coordinator" => {
                let val = next_arg(args, &mut i, "--coordinator")?;
                cfg.coordinator_addr =
                    Some(
                        val.parse::<SocketAddr>()
                            .map_err(|err| ClusterError::Protocol {
                                message: format!("invalid --coordinator address `{val}`: {err}"),
                            })?,
                    );
            }
            "--pair" => {
                let val = next_arg(args, &mut i, "--pair")?;
                cfg.pair_addr =
                    Some(
                        val.parse::<SocketAddr>()
                            .map_err(|err| ClusterError::Protocol {
                                message: format!("invalid --pair address `{val}`: {err}"),
                            })?,
                    );
            }
            "--pin" | "--pair-pin" => {
                let val = next_arg(args, &mut i, arg)?;
                validate_six_digit_pin(val)?;
                cfg.pair_pin = Some(val.to_owned());
            }
            "--node-id" => {
                cfg.node_id = next_arg(args, &mut i, "--node-id")?.to_owned();
            }
            "--zone" => {
                cfg.zone = next_arg(args, &mut i, "--zone")?.to_owned();
            }
            "--cas-dir" => {
                cfg.cas_dir = Some(PathBuf::from(next_arg(args, &mut i, "--cas-dir")?));
            }
            "--identity" => {
                cfg.identity_path = Some(PathBuf::from(next_arg(args, &mut i, "--identity")?));
            }
            "--max-memory-mb" => {
                let val = next_arg(args, &mut i, "--max-memory-mb")?;
                let mb = val.parse::<u64>().map_err(|err| ClusterError::Protocol {
                    message: format!("invalid --max-memory-mb value `{val}`: {err}"),
                })?;
                cfg.max_memory_mb = Some(mb);
            }
            "--cost-tier" => {
                let val = next_arg(args, &mut i, "--cost-tier")?;
                let tier = val.parse::<u8>().map_err(|err| ClusterError::Protocol {
                    message: format!("invalid --cost-tier value `{val}`: {err}"),
                })?;
                cfg.cost_tier = tier;
            }
            "--print-service" => {
                let val = next_arg(args, &mut i, "--print-service")?;
                print_service = Some(ServiceTemplateKind::parse(val)?);
            }
            other => {
                return Err(ClusterError::Protocol {
                    message: format!("unknown cauldrun-worker option `{other}`"),
                });
            }
        }
    }

    if let Some(kind) = print_service {
        return Ok(WorkerCliAction::PrintService { kind, config: cfg });
    }

    Ok(WorkerCliAction::Run(cfg))
}

/// Format concise CLI help text for `cauldrun-worker`.
pub fn worker_cli_help() -> &'static str {
    concat!(
        "cauldrun-worker ",
        env!("CARGO_PKG_VERSION"),
        " — TLS 1.3 mTLS outbound pull worker daemon for Cauldrun\n\n",
        "USAGE:\n",
        "  cauldrun-worker [OPTIONS]\n\n",
        "OPTIONS:\n",
        "  --coordinator <HOST:PORT>      Coordinator TLS 1.3 mTLS endpoint\n",
        "  --discover                     Discover local coordinator via UDP mDNS (_cauldrun._tcp.local.)\n",
        "  --pair <HOST:PORT>             Perform 1-time SPAKE2 6-digit PIN pairing before connecting\n",
        "  --pin <6-DIGITS>               6-digit SPAKE2 pairing PIN\n",
        "  --identity <PATH>              Path to save/load Ed25519 X.509 NodeTlsIdentity bundle\n",
        "  --node-id <NAME>               Worker node identifier (default: host name)\n",
        "  --zone <ZONE>                  Expected trust zone (default: personal)\n",
        "  --cas-dir <DIR>                Persistent SHA-256 content-addressed blob cache directory\n",
        "  --max-memory-mb <MIB>          Cooperative MemoryBudget ceiling in MiB\n",
        "  --cost-tier <0-255>            Scheduling cost tier (0 = owned LAN hardware)\n",
        "  --print-service <KIND>         Print OS service template (launchd | systemd | windows)\n",
        "  -h, --help                     Print help information\n",
        "  -V, --version                  Print version information\n"
    )
}

/// Render a ready-to-install OS service unit / plist / PowerShell installer for `kind` embedding
/// the flags configured in `config`.
pub fn render_service_template(kind: ServiceTemplateKind, config: &WorkerDaemonConfig) -> String {
    let mut cli_args = Vec::new();
    if let Some(addr) = config.coordinator_addr {
        cli_args.push("--coordinator".to_owned());
        cli_args.push(addr.to_string());
    } else if config.discover_mdns {
        cli_args.push("--discover".to_owned());
    }

    cli_args.push("--node-id".to_owned());
    cli_args.push(config.node_id.clone());
    cli_args.push("--zone".to_owned());
    cli_args.push(config.zone.clone());

    if let Some(ref cas_dir) = config.cas_dir {
        cli_args.push("--cas-dir".to_owned());
        cli_args.push(cas_dir.display().to_string());
    }
    if let Some(ref id_path) = config.identity_path {
        cli_args.push("--identity".to_owned());
        cli_args.push(id_path.display().to_string());
    }
    if let Some(mb) = config.max_memory_mb {
        cli_args.push("--max-memory-mb".to_owned());
        cli_args.push(mb.to_string());
    }

    match kind {
        ServiceTemplateKind::Launchd => {
            let mut arg_xml =
                String::from("        <string>/usr/local/bin/cauldrun-worker</string>\n");
            for arg in &cli_args {
                arg_xml.push_str(&format!("        <string>{arg}</string>\n"));
            }

            format!(
                concat!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
                    "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" ",
                    "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n",
                    "<plist version=\"1.0\">\n",
                    "<dict>\n",
                    "    <key>Label</key>\n",
                    "    <string>dev.witchcraft.cauldrun-worker</string>\n",
                    "    <key>ProgramArguments</key>\n",
                    "    <array>\n",
                    "{arg_xml}",
                    "    </array>\n",
                    "    <key>RunAtLoad</key>\n",
                    "    <true/>\n",
                    "    <key>KeepAlive</key>\n",
                    "    <true/>\n",
                    "    <key>ProcessType</key>\n",
                    "    <string>Background</string>\n",
                    "</dict>\n",
                    "</plist>\n"
                ),
                arg_xml = arg_xml
            )
        }
        ServiceTemplateKind::Systemd => {
            let exec_args = cli_args.join(" ");
            format!(
                concat!(
                    "[Unit]\n",
                    "Description=Cauldrun TLS 1.3 mTLS Pull Worker\n",
                    "After=network-online.target\n",
                    "Wants=network-online.target\n\n",
                    "[Service]\n",
                    "Type=simple\n",
                    "ExecStart=/usr/local/bin/cauldrun-worker {exec_args}\n",
                    "Restart=on-failure\n",
                    "RestartSec=5\n",
                    "KillSignal=SIGTERM\n",
                    "TimeoutStopSec=30\n",
                    "Nice=10\n\n",
                    "[Install]\n",
                    "WantedBy=multi-user.target\n"
                ),
                exec_args = exec_args
            )
        }
        ServiceTemplateKind::Windows => {
            let exec_args = cli_args.join(" ");
            format!(
                concat!(
                    "# Register Cauldrun TLS 1.3 mTLS Pull Worker as a Windows Service\n",
                    "$BinaryPath = \"C:\\Program Files\\Cauldrun\\cauldrun-worker.exe {exec_args}\"\n",
                    "New-Service -Name \"CauldrunWorker\" `\n",
                    "    -DisplayName \"Cauldrun Compute Worker\" `\n",
                    "    -Description \"Polite TLS 1.3 mTLS pull compute worker for Cauldrun\" `\n",
                    "    -BinaryPathName $BinaryPath `\n",
                    "    -StartupType Automatic\n",
                    "Start-Service -Name \"CauldrunWorker\"\n"
                ),
                exec_args = exec_args
            )
        }
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, ClusterError> {
    if *i + 1 >= args.len() {
        return Err(ClusterError::Protocol {
            message: format!("missing value for `{flag}`"),
        });
    }
    let val = args[*i + 1].as_str();
    *i += 2;
    Ok(val)
}

fn default_hostname() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| format!("cauldrun-{}", std::env::consts::ARCH))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parser_and_os_service_templates_render_cleanly() {
        let args: Vec<String> = [
            "--coordinator",
            "192.168.1.42:9443",
            "--node-id",
            "zen5-rx9070xt",
            "--zone",
            "personal",
            "--cas-dir",
            "/var/cache/cauldrun",
            "--max-memory-mb",
            "16384",
            "--print-service",
            "systemd",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

        let action = parse_worker_cli_args(&args).expect("parse args");
        let WorkerCliAction::PrintService { kind, config } = action else {
            panic!("expected PrintService action");
        };

        assert_eq!(kind, ServiceTemplateKind::Systemd);
        assert_eq!(config.node_id, "zen5-rx9070xt");
        assert_eq!(config.max_memory_mb, Some(16384));

        let systemd = render_service_template(ServiceTemplateKind::Systemd, &config);
        assert!(systemd.contains("KillSignal=SIGTERM"));
        assert!(systemd.contains("--coordinator 192.168.1.42:9443"));

        let launchd = render_service_template(ServiceTemplateKind::Launchd, &config);
        assert!(launchd.contains("dev.witchcraft.cauldrun-worker"));
        assert!(launchd.contains("<string>zen5-rx9070xt</string>"));

        let windows = render_service_template(ServiceTemplateKind::Windows, &config);
        assert!(windows.contains("New-Service -Name \"CauldrunWorker\""));
    }

    #[test]
    fn cli_parser_rejects_invalid_pin_and_unknown_flags() {
        let bad_pin = vec!["--pin".into(), "123".into()];
        assert!(matches!(
            parse_worker_cli_args(&bad_pin),
            Err(ClusterError::PairingFailed { .. })
        ));

        let unknown = vec!["--not-a-flag".into()];
        assert!(matches!(
            parse_worker_cli_args(&unknown),
            Err(ClusterError::Protocol { .. })
        ));
    }
}
