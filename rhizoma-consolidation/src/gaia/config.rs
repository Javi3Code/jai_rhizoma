//! The explicit-default caretaker configuration (G1, S1/S5).
//!
//! Every cap is enforced by code; every threshold is a stated prior, not a
//! fitted parameter. The opt-in gate is `gaia_enabled` and its default is
//! **off**: nothing runs on a default path.

use serde::{Deserialize, Serialize};

use crate::gaia::error::{GaiaError, GaiaResult};

/// The documented default state directory.
pub const DEFAULT_STATE_DIR: &str = "~/.local/share/rhizoma/gaia";
/// The documented default store location (naming only; the engine receives the
/// repository, never a path).
pub const DEFAULT_STORE_PATH: &str = "~/.local/share/rhizoma/store.sqlite3";
/// Default bounded window size (`batch_size`).
pub const DEFAULT_BATCH_SIZE: usize = 50;
/// Default mutating-action cap per run (`max_actions_per_run`).
pub const DEFAULT_MAX_ACTIONS_PER_RUN: usize = 200;
/// Default total state-directory budget: 64 MiB.
pub const DEFAULT_MAX_STATE_BYTES: u64 = 64 * 1024 * 1024;
/// Default trace budget: 512 KiB.
pub const DEFAULT_MAX_TRACE_BYTES: u64 = 512 * 1024;
/// Default rotated trace segments.
pub const DEFAULT_TRACE_SEGMENTS: usize = 4;
/// Default quarantine budget: 8 MiB.
pub const DEFAULT_MAX_QUARANTINE_BYTES: u64 = 8 * 1024 * 1024;
/// Default quarantine lifetime in days.
pub const DEFAULT_QUARANTINE_TTL_DAYS: u64 = 90;
/// Default retained pre-purge backups.
pub const DEFAULT_MAX_BACKUPS: usize = 5;
/// Default undo-journal budget: 256 KiB.
pub const DEFAULT_MAX_UNDO_BYTES: u64 = 256 * 1024;
/// Default ephemeral scratch TTL in seconds.
pub const DEFAULT_EPHEMERAL_TTL_SECONDS: u64 = 3_600;
/// Default single-flight lock TTL in seconds.
pub const DEFAULT_LOCK_TTL_SECONDS: u64 = 300;
/// Default retention threshold (an item below it is an archive candidate).
pub const DEFAULT_RETENTION_THRESHOLD: f64 = 0.5;
/// Default duplicate similarity threshold (the audited dedup cut).
pub const DEFAULT_DEDUP_THRESHOLD: f64 = 0.8;
/// Default minimum support of a derived schema gist.
pub const DEFAULT_PLACEMENT_MIN_SUPPORT: usize = 2;

/// The half-life of the retention curve in days (the audited stated prior).
pub const RETENTION_HALF_LIFE_DAYS: f64 = 30.0;

/// The canonical cycle order; `GaiaConfig::ops` selects the subset.
pub const RUN_OPS: [GaiaOp; 4] = [
    GaiaOp::Review,
    GaiaOp::Cure,
    GaiaOp::Reorder,
    GaiaOp::Purge,
];

/// One caretaker operation of the bounded cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GaiaOp {
    /// Read-only findings pass.
    Review,
    /// Deterministic cleanup: duplicate supersession + invalidation sidecar.
    Cure,
    /// Retention recompute and placement plan, reversible.
    Reorder,
    /// Candidates to the quarantine, never irreversible by default.
    Purge,
}

impl GaiaOp {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Review => "review",
            Self::Cure => "cure",
            Self::Reorder => "reorder",
            Self::Purge => "purge",
        }
    }

    /// Parses the closed name; an unknown operation is a loud error naming
    /// every accepted spelling.
    pub fn parse(raw: &str) -> GaiaResult<Self> {
        match raw {
            "review" => Ok(Self::Review),
            "cure" => Ok(Self::Cure),
            "reorder" => Ok(Self::Reorder),
            "purge" => Ok(Self::Purge),
            other => Err(GaiaError::InvalidConfig(format!(
                "gaia config ops carries unknown operation {other:?}; expected one of \
                 review, cure, reorder, purge"
            ))),
        }
    }
}

/// The caretaker configuration (S1/S5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaiaConfig {
    /// Opt-in approval gate: the caretaker is off until this is `true`.
    pub gaia_enabled: bool,
    /// State directory (`~/.local/share/rhizoma/gaia` by default).
    pub state_dir: String,
    /// Conventional store location, used by the printed scheduler line only.
    pub store_path: String,
    /// Bounded window size per operation (default `50`).
    pub batch_size: usize,
    /// Mutating-action cap per cycle (default `200`).
    pub max_actions_per_run: usize,
    /// Total state-directory budget in bytes (default 64 MiB).
    pub max_state_bytes: u64,
    /// Trace budget in bytes (default 512 KiB).
    pub max_trace_bytes: u64,
    /// Rotated trace segments (default `4`).
    pub trace_segments: usize,
    /// Quarantine budget in bytes (default 8 MiB).
    pub max_quarantine_bytes: u64,
    /// Quarantine lifetime in days (default `90`).
    pub quarantine_ttl_days: u64,
    /// Retained pre-purge backups (default `5`).
    pub max_backups: usize,
    /// Undo-journal budget in bytes (default 256 KiB).
    pub max_undo_bytes: u64,
    /// Ephemeral scratch TTL in seconds (default `3600`).
    pub ephemeral_ttl_seconds: u64,
    /// Single-flight lock TTL in seconds (default `300`).
    pub lock_ttl_seconds: u64,
    /// Retention threshold within `[0, 1]` (default `0.5`).
    pub retention_threshold: f64,
    /// Duplicate similarity threshold within `(0, 1]` (default `0.8`).
    pub dedup_threshold: f64,
    /// Minimum support of a derived gist (default `2`).
    pub placement_min_support: usize,
    /// The configured operation subset of the `run()` cycle.
    pub ops: Vec<GaiaOp>,
    /// Whether a non-loopback model hook is refused (the shipped guard).
    pub local_only: bool,
    /// Declared model name of the optional hook (metadata only; no client is
    /// constructed inside the caretaker).
    pub model: Option<String>,
}

impl Default for GaiaConfig {
    fn default() -> Self {
        Self {
            gaia_enabled: false,
            state_dir: DEFAULT_STATE_DIR.to_string(),
            store_path: DEFAULT_STORE_PATH.to_string(),
            batch_size: DEFAULT_BATCH_SIZE,
            max_actions_per_run: DEFAULT_MAX_ACTIONS_PER_RUN,
            max_state_bytes: DEFAULT_MAX_STATE_BYTES,
            max_trace_bytes: DEFAULT_MAX_TRACE_BYTES,
            trace_segments: DEFAULT_TRACE_SEGMENTS,
            max_quarantine_bytes: DEFAULT_MAX_QUARANTINE_BYTES,
            quarantine_ttl_days: DEFAULT_QUARANTINE_TTL_DAYS,
            max_backups: DEFAULT_MAX_BACKUPS,
            max_undo_bytes: DEFAULT_MAX_UNDO_BYTES,
            ephemeral_ttl_seconds: DEFAULT_EPHEMERAL_TTL_SECONDS,
            lock_ttl_seconds: DEFAULT_LOCK_TTL_SECONDS,
            retention_threshold: DEFAULT_RETENTION_THRESHOLD,
            dedup_threshold: DEFAULT_DEDUP_THRESHOLD,
            placement_min_support: DEFAULT_PLACEMENT_MIN_SUPPORT,
            ops: RUN_OPS.to_vec(),
            local_only: false,
            model: None,
        }
    }
}

impl GaiaConfig {
    /// The shipped default: the caretaker is off (`gaia_enabled = false`).
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// The documented defaults with the opt-in approved.
    #[must_use]
    pub fn enabled_default() -> Self {
        Self {
            gaia_enabled: true,
            ..Self::default()
        }
    }

    /// Sets the state directory.
    #[must_use]
    pub fn with_state_dir(mut self, state_dir: impl Into<String>) -> Self {
        self.state_dir = state_dir.into();
        self
    }

    /// Approves (or withdraws) the opt-in.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.gaia_enabled = enabled;
        self
    }

    /// Sets the bounded window size.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Sets the mutating-action cap per cycle.
    #[must_use]
    pub fn with_max_actions_per_run(mut self, max_actions_per_run: usize) -> Self {
        self.max_actions_per_run = max_actions_per_run;
        self
    }

    /// Sets the operation subset of the bounded cycle.
    #[must_use]
    pub fn with_ops(mut self, ops: Vec<GaiaOp>) -> Self {
        self.ops = ops;
        self
    }

    /// Rejects every knob outside its documented range, naming the field.
    pub fn validate(&self) -> GaiaResult<()> {
        for (field, value) in [
            ("state_dir", self.state_dir.as_str()),
            ("store_path", self.store_path.as_str()),
        ] {
            if value.trim().is_empty() {
                return Err(GaiaError::InvalidConfig(format!(
                    "gaia config {field} must be a non-empty string, got {value:?}"
                )));
            }
        }
        for (field, value) in [
            ("batch_size", self.batch_size),
            ("max_actions_per_run", self.max_actions_per_run),
            ("trace_segments", self.trace_segments),
        ] {
            if value < 1 {
                return Err(GaiaError::InvalidConfig(format!(
                    "gaia config {field} must be a positive integer, got {value}"
                )));
            }
        }
        for (field, value) in [
            ("max_state_bytes", self.max_state_bytes),
            ("max_trace_bytes", self.max_trace_bytes),
            ("max_quarantine_bytes", self.max_quarantine_bytes),
            ("max_undo_bytes", self.max_undo_bytes),
            ("lock_ttl_seconds", self.lock_ttl_seconds),
        ] {
            if value < 1 {
                return Err(GaiaError::InvalidConfig(format!(
                    "gaia config {field} must be a positive integer, got {value}"
                )));
            }
        }
        if !self.retention_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.retention_threshold)
        {
            return Err(GaiaError::InvalidConfig(format!(
                "gaia config retention_threshold must be a finite number within [0.0, 1.0], \
                 got {}",
                self.retention_threshold
            )));
        }
        if !self.dedup_threshold.is_finite()
            || self.dedup_threshold <= 0.0
            || self.dedup_threshold > 1.0
        {
            return Err(GaiaError::InvalidConfig(format!(
                "gaia config dedup_threshold must be a finite number within (0.0, 1.0], got {}",
                self.dedup_threshold
            )));
        }
        if self.ops.is_empty() {
            return Err(GaiaError::InvalidConfig(
                "gaia config ops must carry at least one operation".to_string(),
            ));
        }
        let mut seen: Vec<GaiaOp> = Vec::new();
        for op in &self.ops {
            if seen.contains(op) {
                return Err(GaiaError::InvalidConfig(format!(
                    "gaia config ops repeats operation {:?}",
                    op.as_str()
                )));
            }
            seen.push(*op);
        }
        Ok(())
    }

    /// The opt-in gate: refuses loudly when the caretaker was never approved.
    pub fn require_enabled(&self) -> GaiaResult<()> {
        if self.gaia_enabled {
            Ok(())
        } else {
            Err(GaiaError::Disabled)
        }
    }
}
