//! Battery- and thermal-aware fleet pacing primitives ([`PowerSource`], [`ThermalPressure`],
//! [`PowerThermalSnapshot`], [`PowerThermalProbe`], [`OsPowerThermalProbe`],
//! [`SimulatedPowerThermalProbe`], and [`PowerThermalHysteresis`]).
//!
//! Strictly `#![forbid(unsafe_code)]`: real macOS (`IOKit` + `NSProcessInfo`) and Linux
//! (`/sys/class/power_supply` + `/sys/class/thermal`) probes delegate to `cauldrun-scheduler`'s
//! audited native telemetry without spawning `pmset` or external processes.
#![forbid(unsafe_code)]

use cauldrun_scheduler::{
    HostPowerSource, ThermalState, detect_power_source, detect_thermal_state,
};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const POWER_LABEL_PREFIX: &str = "cauldrun.power=";
const THERMAL_LABEL_PREFIX: &str = "cauldrun.thermal=";

static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn monotonic_now_ms() -> u64 {
    MONO_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

/// Host or peer electrical power source.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PowerSource {
    /// Connected to AC mains / wall adapter.
    AcLine,
    /// Running on internal battery power with optional state-of-charge percentage (`0..=100`).
    Battery {
        /// Remaining charge percentage (`0..=100`), when reported by the platform.
        percent: Option<u8>,
    },
    /// Power source is unknown or not exposed by the platform.
    #[default]
    Unknown,
}

impl PowerSource {
    /// Return `true` when powered by external AC mains.
    #[inline]
    pub const fn is_ac_line(self) -> bool {
        matches!(self, Self::AcLine)
    }

    /// Return `true` when running on battery power.
    #[inline]
    pub const fn is_battery(self) -> bool {
        matches!(self, Self::Battery { .. })
    }

    /// Return reported battery charge percentage (`0..=100`) if running on battery.
    #[inline]
    pub const fn battery_percent(self) -> Option<u8> {
        match self {
            Self::Battery { percent } => percent,
            Self::AcLine | Self::Unknown => None,
        }
    }
}

impl From<HostPowerSource> for PowerSource {
    #[inline]
    fn from(src: HostPowerSource) -> Self {
        match src {
            HostPowerSource::AcLine => Self::AcLine,
            HostPowerSource::Battery { percent } => Self::Battery { percent },
            _ => Self::Unknown,
        }
    }
}

/// Host or peer thermal pressure classification ordered from coolest to hottest.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThermalPressure {
    /// Normal operating temperature; full throughput permitted.
    #[default]
    Nominal,
    /// Slightly elevated temperature; normal throughput safe.
    Fair,
    /// High sustained temperature; shed heavy background `Batch` sweeps to AC peers.
    Serious,
    /// Severe thermal throttling; aggressively shed background `Batch` sweeps immediately.
    Critical,
}

impl ThermalPressure {
    /// Stable lowercase identifier for wire capability labels and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }

    /// Parse a lowercase thermal pressure label (`"nominal"`, `"fair"`, `"serious"`, `"critical"`).
    #[inline]
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim() {
            "nominal" => Some(Self::Nominal),
            "fair" => Some(Self::Fair),
            "serious" => Some(Self::Serious),
            "critical" => Some(Self::Critical),
            _ => None,
        }
    }
}

impl From<ThermalState> for ThermalPressure {
    #[inline]
    fn from(state: ThermalState) -> Self {
        match state {
            ThermalState::Nominal => Self::Nominal,
            ThermalState::Fair => Self::Fair,
            ThermalState::Serious => Self::Serious,
            ThermalState::Critical => Self::Critical,
            _ => Self::Nominal,
        }
    }
}

/// Point-in-time power source and thermal pressure snapshot sampled by a [`PowerThermalProbe`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PowerThermalSnapshot {
    /// Current electrical power source (`AcLine`, `Battery`, or `Unknown`).
    pub power_source: PowerSource,
    /// Current host thermal pressure level.
    pub thermal_pressure: ThermalPressure,
    /// Monotonic sample timestamp in milliseconds (drives hysteresis hold windows).
    pub sampled_at_ms: u64,
}

impl PowerThermalSnapshot {
    /// Construct a snapshot representing a plugged-in AC host at [`ThermalPressure::Nominal`].
    #[inline]
    pub const fn ac_nominal(sampled_at_ms: u64) -> Self {
        Self {
            power_source: PowerSource::AcLine,
            thermal_pressure: ThermalPressure::Nominal,
            sampled_at_ms,
        }
    }

    /// Construct a snapshot representing a battery-powered host.
    #[inline]
    pub const fn battery(
        percent: Option<u8>,
        thermal_pressure: ThermalPressure,
        sampled_at_ms: u64,
    ) -> Self {
        Self {
            power_source: PowerSource::Battery { percent },
            thermal_pressure,
            sampled_at_ms,
        }
    }

    /// Return `true` when this node is plugged into AC mains and thermally healthy
    /// (`Nominal` or `Fair`), making it an ideal target for shed background `Batch` sweeps.
    #[inline]
    pub const fn is_healthy_ac_peer(self) -> bool {
        matches!(self.power_source, PowerSource::AcLine)
            && matches!(
                self.thermal_pressure,
                ThermalPressure::Nominal | ThermalPressure::Fair
            )
    }

    /// Return `true` when this node is unplugged on battery or thermally constrained
    /// (`Serious` / `Critical`).
    #[inline]
    pub const fn is_battery_or_throttled(self) -> bool {
        self.power_source.is_battery()
            || matches!(
                self.thermal_pressure,
                ThermalPressure::Serious | ThermalPressure::Critical
            )
    }
}

/// Pluggable telemetry probe reporting live or simulated [`PowerThermalSnapshot`] readings.
pub trait PowerThermalProbe: Send + Sync {
    /// Sample the current [`PowerThermalSnapshot`].
    fn sample(&self) -> PowerThermalSnapshot;
}

/// Real OS power & thermal telemetry probe across macOS (`IOKit` + `NSProcessInfo`) and Linux
/// (`/sys/class/power_supply/*` + `/sys/class/thermal/thermal_zone*/temp`) with zero `pmset`
/// subprocess spawning.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsPowerThermalProbe;

impl OsPowerThermalProbe {
    /// Create a live [`OsPowerThermalProbe`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl PowerThermalProbe for OsPowerThermalProbe {
    fn sample(&self) -> PowerThermalSnapshot {
        PowerThermalSnapshot {
            power_source: PowerSource::from(detect_power_source()),
            thermal_pressure: ThermalPressure::from(detect_thermal_state()),
            sampled_at_ms: monotonic_now_ms(),
        }
    }
}

/// Deterministic, thread-safe mock [`PowerThermalProbe`] for CI and unit tests verifying
/// battery shedding, thermal throttling, hysteresis hold windows, and failover without hardware
/// state dependencies.
#[derive(Debug)]
pub struct SimulatedPowerThermalProbe {
    state: Mutex<PowerThermalSnapshot>,
}

impl SimulatedPowerThermalProbe {
    /// Create a [`SimulatedPowerThermalProbe`] initialized to `initial`.
    pub fn new(initial: PowerThermalSnapshot) -> Self {
        Self {
            state: Mutex::new(initial),
        }
    }

    /// Replace the full simulated [`PowerThermalSnapshot`].
    pub fn set_snapshot(&self, snapshot: PowerThermalSnapshot) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *guard = snapshot;
    }

    /// Update only [`PowerThermalSnapshot::power_source`] while advancing `sampled_at_ms` by
    /// `delta_ms`.
    pub fn set_power_source(&self, power_source: PowerSource, delta_ms: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.power_source = power_source;
        guard.sampled_at_ms = guard.sampled_at_ms.saturating_add(delta_ms);
    }

    /// Update only [`PowerThermalSnapshot::thermal_pressure`] while advancing `sampled_at_ms` by
    /// `delta_ms`.
    pub fn set_thermal_pressure(&self, thermal_pressure: ThermalPressure, delta_ms: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.thermal_pressure = thermal_pressure;
        guard.sampled_at_ms = guard.sampled_at_ms.saturating_add(delta_ms);
    }

    /// Advance the simulated monotonic clock by `delta_ms` without changing power/thermal state.
    pub fn advance_ms(&self, delta_ms: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.sampled_at_ms = guard.sampled_at_ms.saturating_add(delta_ms);
    }
}

impl PowerThermalProbe for SimulatedPowerThermalProbe {
    fn sample(&self) -> PowerThermalSnapshot {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Fleet batch-pacing state computed by [`PowerThermalHysteresis`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FleetPacingMode {
    /// Normal operation: local and lowest-cost LAN peers share work according to cost tier.
    #[default]
    Normal,
    /// Host is unplugged or thermally throttled: shed heavy `Batch` sweeps onto plugged-in AC
    /// thermally healthy LAN peers whenever available (falling back seamlessly if none exist).
    ShedBatchToAcPeers,
}

/// Configuration for [`PowerThermalHysteresis`] Schmitt-trigger + hold-duration smoothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerThermalHysteresisConfig {
    /// Shed `Batch` sweeps when running on battery power (default `true`).
    pub shed_on_battery: bool,
    /// Battery charge percentage at or below which shedding triggers (default `100` = any battery).
    pub battery_enter_percent: u8,
    /// Battery charge percentage strictly above which shedding may exit while still on battery
    /// (default `100` = requires AC plug-in to exit battery shed).
    pub battery_exit_percent: u8,
    /// Battery percentage at or below which shedding activates immediately without waiting
    /// `enter_hold_ms` (default `20`).
    pub critical_battery_percent: u8,
    /// Minimum [`ThermalPressure`] that triggers shedding after `enter_hold_ms` (default `Serious`).
    pub thermal_enter: ThermalPressure,
    /// Maximum [`ThermalPressure`] required for `exit_hold_ms` before exiting shed (default `Fair`).
    pub thermal_exit: ThermalPressure,
    /// Sustained constrained duration in milliseconds before entering `ShedBatchToAcPeers`
    /// (default `5_000 ms`).
    pub enter_hold_ms: u64,
    /// Sustained recovered duration in milliseconds before returning to `Normal`
    /// (default `15_000 ms`).
    pub exit_hold_ms: u64,
}

impl Default for PowerThermalHysteresisConfig {
    #[inline]
    fn default() -> Self {
        Self {
            shed_on_battery: true,
            battery_enter_percent: 100,
            battery_exit_percent: 100,
            critical_battery_percent: 20,
            thermal_enter: ThermalPressure::Serious,
            thermal_exit: ThermalPressure::Fair,
            enter_hold_ms: 5_000,
            exit_hold_ms: 15_000,
        }
    }
}

/// Stateful hysteresis controller smoothing transient power and thermal fluctuations into stable
/// [`FleetPacingMode`] decisions without rapid flapping.
#[derive(Clone, Copy, Debug)]
pub struct PowerThermalHysteresis {
    config: PowerThermalHysteresisConfig,
    mode: FleetPacingMode,
    enter_since_ms: Option<u64>,
    exit_since_ms: Option<u64>,
}

impl Default for PowerThermalHysteresis {
    fn default() -> Self {
        Self::new(PowerThermalHysteresisConfig::default())
    }
}

impl PowerThermalHysteresis {
    /// Construct a [`PowerThermalHysteresis`] controller starting in [`FleetPacingMode::Normal`].
    #[inline]
    pub const fn new(config: PowerThermalHysteresisConfig) -> Self {
        Self {
            config,
            mode: FleetPacingMode::Normal,
            enter_since_ms: None,
            exit_since_ms: None,
        }
    }

    /// Return the current active [`FleetPacingMode`].
    #[inline]
    pub const fn mode(&self) -> FleetPacingMode {
        self.mode
    }

    /// Return the active [`PowerThermalHysteresisConfig`].
    #[inline]
    pub const fn config(&self) -> PowerThermalHysteresisConfig {
        self.config
    }

    /// Ingest a fresh [`PowerThermalSnapshot`] and return the updated [`FleetPacingMode`].
    pub fn evaluate(&mut self, snap: PowerThermalSnapshot) -> FleetPacingMode {
        let immediate_critical_thermal = snap.thermal_pressure == ThermalPressure::Critical;
        let immediate_critical_battery = self.config.shed_on_battery
            && matches!(
                snap.power_source,
                PowerSource::Battery { percent: Some(p) } if p <= self.config.critical_battery_percent
            );

        if immediate_critical_thermal || immediate_critical_battery {
            self.mode = FleetPacingMode::ShedBatchToAcPeers;
            self.enter_since_ms = None;
            self.exit_since_ms = None;
            return self.mode;
        }

        match self.mode {
            FleetPacingMode::Normal => {
                let thermal_trigger = snap.thermal_pressure >= self.config.thermal_enter;
                let battery_trigger = self.config.shed_on_battery
                    && matches!(
                        snap.power_source,
                        PowerSource::Battery { percent }
                            if percent.is_none_or(|p| p <= self.config.battery_enter_percent)
                    );

                if thermal_trigger || battery_trigger {
                    let since = *self.enter_since_ms.get_or_insert(snap.sampled_at_ms);
                    if snap.sampled_at_ms.saturating_sub(since) >= self.config.enter_hold_ms {
                        self.mode = FleetPacingMode::ShedBatchToAcPeers;
                        self.enter_since_ms = None;
                        self.exit_since_ms = None;
                    }
                } else {
                    self.enter_since_ms = None;
                }
            }
            FleetPacingMode::ShedBatchToAcPeers => {
                let thermal_ok = snap.thermal_pressure <= self.config.thermal_exit;
                let power_ok = !self.config.shed_on_battery
                    || matches!(
                        snap.power_source,
                        PowerSource::AcLine | PowerSource::Unknown
                    )
                    || matches!(
                        snap.power_source,
                        PowerSource::Battery { percent: Some(p) }
                            if p > self.config.battery_exit_percent
                    );

                if thermal_ok && power_ok {
                    let since = *self.exit_since_ms.get_or_insert(snap.sampled_at_ms);
                    if snap.sampled_at_ms.saturating_sub(since) >= self.config.exit_hold_ms {
                        self.mode = FleetPacingMode::Normal;
                        self.enter_since_ms = None;
                        self.exit_since_ms = None;
                    }
                } else {
                    self.exit_since_ms = None;
                }
            }
        }

        self.mode
    }
}

/// Encode `snapshot` into non-breaking `WorkerCapabilities::labels` entries.
pub fn encode_power_thermal_labels(snapshot: PowerThermalSnapshot) -> [String; 2] {
    let power_label = match snapshot.power_source {
        PowerSource::AcLine => format!("{POWER_LABEL_PREFIX}ac"),
        PowerSource::Battery { percent: Some(p) } => {
            format!("{POWER_LABEL_PREFIX}battery:{}", p.min(100))
        }
        PowerSource::Battery { percent: None } => format!("{POWER_LABEL_PREFIX}battery"),
        PowerSource::Unknown => format!("{POWER_LABEL_PREFIX}unknown"),
    };

    let thermal_label = format!(
        "{THERMAL_LABEL_PREFIX}{}",
        snapshot.thermal_pressure.as_str()
    );

    [power_label, thermal_label]
}

/// Decode [`PowerThermalSnapshot`] from `WorkerCapabilities::labels` (defaulting cleanly to
/// `PowerSource::Unknown` + `ThermalPressure::Nominal` when tags are absent).
pub fn decode_power_thermal_labels(labels: &[String]) -> PowerThermalSnapshot {
    let mut snap = PowerThermalSnapshot::default();

    for label in labels {
        if let Some(raw_power) = label.strip_prefix(POWER_LABEL_PREFIX) {
            if raw_power == "ac" {
                snap.power_source = PowerSource::AcLine;
            } else if raw_power == "battery" {
                snap.power_source = PowerSource::Battery { percent: None };
            } else if let Some(pct_str) = raw_power.strip_prefix("battery:") {
                let percent = pct_str.parse::<u8>().ok().map(|p| p.min(100));
                snap.power_source = PowerSource::Battery { percent };
            } else {
                snap.power_source = PowerSource::Unknown;
            }
        } else if let Some(raw_thermal) = label.strip_prefix(THERMAL_LABEL_PREFIX)
            && let Some(parsed) = ThermalPressure::parse_str(raw_thermal)
        {
            snap.thermal_pressure = parsed;
        }
    }

    snap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hysteresis_prevents_flapping_and_immediately_sheds_on_critical_conditions() {
        let cfg = PowerThermalHysteresisConfig {
            enter_hold_ms: 5_000,
            exit_hold_ms: 15_000,
            ..Default::default()
        };
        let mut hyst = PowerThermalHysteresis::new(cfg);

        // Baseline AC + Nominal -> Normal.
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::ac_nominal(0)),
            FleetPacingMode::Normal
        );

        // Brief 2 s battery blip (< 5 s hold) -> does NOT flap into shedding.
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::battery(
                Some(80),
                ThermalPressure::Nominal,
                1_000
            )),
            FleetPacingMode::Normal
        );
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::battery(
                Some(80),
                ThermalPressure::Nominal,
                3_000
            )),
            FleetPacingMode::Normal
        );
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::ac_nominal(4_000)),
            FleetPacingMode::Normal
        );

        // Sustained unplugged battery >= 5 s -> enters ShedBatchToAcPeers.
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::battery(
                Some(65),
                ThermalPressure::Nominal,
                10_000
            )),
            FleetPacingMode::Normal
        );
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::battery(
                Some(64),
                ThermalPressure::Nominal,
                15_000
            )),
            FleetPacingMode::ShedBatchToAcPeers
        );

        // Plugging in briefly (< 15 s) stays in ShedBatchToAcPeers.
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::ac_nominal(20_000)),
            FleetPacingMode::ShedBatchToAcPeers
        );
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::ac_nominal(34_999)),
            FleetPacingMode::ShedBatchToAcPeers
        );

        // Sustained AC + Nominal >= 15 s -> recovers smoothly to Normal.
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot::ac_nominal(35_000)),
            FleetPacingMode::Normal
        );

        // Sudden Critical thermal -> sheds IMMEDIATELY without waiting enter_hold_ms.
        assert_eq!(
            hyst.evaluate(PowerThermalSnapshot {
                power_source: PowerSource::AcLine,
                thermal_pressure: ThermalPressure::Critical,
                sampled_at_ms: 36_000,
            }),
            FleetPacingMode::ShedBatchToAcPeers
        );
    }

    #[test]
    fn capability_label_encoding_roundtrips_power_and_thermal_snapshots() {
        let cases = [
            PowerThermalSnapshot::ac_nominal(0),
            PowerThermalSnapshot::battery(Some(47), ThermalPressure::Serious, 0),
            PowerThermalSnapshot::battery(None, ThermalPressure::Critical, 0),
            PowerThermalSnapshot {
                power_source: PowerSource::Unknown,
                thermal_pressure: ThermalPressure::Fair,
                sampled_at_ms: 0,
            },
        ];

        for expected in cases {
            let labels = encode_power_thermal_labels(expected);
            let decoded = decode_power_thermal_labels(&labels);
            assert_eq!(decoded, expected);
        }
    }
}
