//! The versioned caretaker checkpoint (`state.json`).
//!
//! The checkpoint carries the durable cursor (`last_key`), the last run
//! summary, the counters and the ledger/undo line counts. A corrupt document or
//! an unknown `schema_version` refuses loudly instead of being silently
//! replaced.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::layout::{GaiaLayout, STATE_SCHEMA_VERSION};

/// The resumable cursor: the last key a bounded window covered.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GaiaCursor {
    /// Last record id covered, or `None` when the cycle wrapped.
    #[serde(default)]
    pub last_key: Option<String>,
}

/// The caretaker counters persisted across runs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GaiaCounters {
    /// Completed `run()` cycles.
    pub runs: u64,
    /// Individual operations (`review`, `cure`, `reorder`, `purge`, `restore`,
    /// `expire`, `undo`).
    pub ops: u64,
    /// Mutating cure actions applied.
    pub cure_actions: u64,
    /// Placement entries applied by `reorder`.
    pub reorder_entries: u64,
    /// Records moved to the quarantine.
    pub purged: u64,
    /// Quarantine records restored back into the store.
    pub restored: u64,
    /// Quarantine records expired and deleted.
    pub expired: u64,
    /// Records that entered the quarantine.
    pub quarantined: u64,
    /// Pre-purge backups created.
    pub backups: u64,
    /// Backups pruned by the retention cap.
    pub backups_pruned: u64,
    /// Undo journal entries dropped by the size cap.
    pub undo_dropped: u64,
}

/// The six running audit metrics of the caretaker.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GaiaAuditCounters {
    /// Records logically superseded by a duplicate fusion.
    pub duplicates_removed: u64,
    /// Contradiction and succession verdicts recorded in the sidecar.
    pub contradictions_detected: u64,
    /// Records moved to the quarantine (obsolete retired).
    pub obsolete_retired: u64,
    /// Purged retention candidates later restored (the engine's own
    /// corrected-decision count).
    pub false_positives: u64,
    /// Quarantine records restored back into the store.
    pub restores_needed: u64,
    /// Sources whose content a fusion failed to preserve (must stay `0`).
    pub important_info_lost: u64,
}

/// The last run summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LastRun {
    /// Run identifier (`run-000001`).
    pub run_id: String,
    /// ISO-8601 start instant.
    pub started_at: String,
    /// ISO-8601 finish instant.
    pub finished_at: String,
    /// Cursor before the run.
    pub cursor_before: Option<String>,
    /// Cursor after the run.
    pub cursor_after: Option<String>,
    /// Records in the window.
    pub window_count: usize,
    /// Mutating actions performed.
    pub actions: usize,
    /// Whether the action cap stopped the cycle.
    pub capped: bool,
    /// Per-operation counts.
    pub ops: BTreeMap<String, Value>,
    /// Observed footprint bytes at the end of the run.
    pub footprint_bytes: u64,
}

/// The last reorder ledger window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastReorder {
    /// Run identifier.
    pub run_id: String,
    /// Ledger line the reorder started at.
    pub ledger_start: u64,
    /// Ledger line the reorder ended at.
    pub ledger_end: u64,
}

/// The versioned caretaker checkpoint document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaiaState {
    /// Schema version of this document ([`STATE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Resumable cursor.
    pub cursor: GaiaCursor,
    /// Last run summary, when a cycle ran.
    #[serde(default)]
    pub last_run: Option<LastRun>,
    /// Counters.
    #[serde(default)]
    pub counters: GaiaCounters,
    /// Placement ledger lines written.
    #[serde(default)]
    pub placement_ledger_lines: u64,
    /// Undo journal lines kept.
    #[serde(default)]
    pub undo_lines: u64,
    /// Last reorder ledger window.
    #[serde(default)]
    pub last_reorder: Option<LastReorder>,
    /// The six running audit metrics.
    #[serde(default)]
    pub audit: GaiaAuditCounters,
}

impl Default for GaiaState {
    fn default() -> Self {
        Self {
            schema_version: STATE_SCHEMA_VERSION,
            cursor: GaiaCursor::default(),
            last_run: None,
            counters: GaiaCounters::default(),
            placement_ledger_lines: 0,
            undo_lines: 0,
            last_reorder: None,
            audit: GaiaAuditCounters::default(),
        }
    }
}

impl GaiaState {
    /// The default checkpoint of a fresh state directory.
    #[must_use]
    pub fn fresh() -> Self {
        Self::default()
    }

    /// Loads the checkpoint; a missing `state.json` is the fresh default, a
    /// corrupt document or an unknown version is a loud refusal.
    pub fn load(layout: &GaiaLayout) -> GaiaResult<Self> {
        let path = layout.state_file();
        let Some(text) = GaiaLayout::read_text_if_present(&path)? else {
            return Ok(Self::default());
        };
        let payload: Value = serde_json::from_str(&text).map_err(|error| {
            GaiaError::corrupt(format!(
                "gaia state file '{}' is corrupt: {error}",
                path.display()
            ))
        })?;
        let Value::Object(object) = payload else {
            return Err(GaiaError::corrupt(format!(
                "gaia state file '{}' is corrupt: the document is not an object",
                path.display()
            )));
        };
        let version = object.get("schema_version").and_then(Value::as_u64);
        if version != Some(u64::from(STATE_SCHEMA_VERSION)) {
            return Err(GaiaError::corrupt(format!(
                "gaia state file has unsupported version {version:?}; this build reads version \
                 {STATE_SCHEMA_VERSION}"
            )));
        }
        let state: Self = serde_json::from_value(Value::Object(object)).map_err(|error| {
            GaiaError::corrupt(format!(
                "gaia state file '{}' is corrupt: {error}",
                path.display()
            ))
        })?;
        if state.schema_version != STATE_SCHEMA_VERSION {
            return Err(GaiaError::corrupt(format!(
                "gaia state file has unsupported version {}; this build reads version \
                 {STATE_SCHEMA_VERSION}",
                state.schema_version
            )));
        }
        Ok(state)
    }

    /// Saves the checkpoint atomically under the total disk budget.
    pub fn save(
        &self,
        layout: &GaiaLayout,
        config: &crate::gaia::config::GaiaConfig,
    ) -> GaiaResult<()> {
        let mut data = serde_json::to_vec_pretty(self)
            .map_err(|error| GaiaError::corrupt(format!("state serialization: {error}")))?;
        data.push(b'\n');
        let previous = std::fs::metadata(layout.state_file())
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        let delta = (data.len() as u64).saturating_sub(previous);
        if delta > 0 {
            layout.reserve(config, delta, "state checkpoint")?;
        }
        layout.atomic_write(&layout.state_file(), &data)
    }

    /// Advances the cursor after a window; an exhausted or empty window wraps
    /// it to `None` so the next cycle starts from the first key again.
    pub fn advance_cursor(&mut self, window: &[String], exhausted: bool) {
        self.cursor.last_key = if exhausted || window.is_empty() {
            None
        } else {
            window.last().cloned()
        };
    }
}
