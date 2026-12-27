//! G8: the optional Gaia block of the export document.
//!
//! Gaia is the store's consolidation loop (cure / purge / reorder /
//! review). The server exposes it through a read-only seam; when it is
//! present the export carries a top-level `gaia` object, and the viewer
//! renders a Gaia panel. The block is **optional and defensive**: every
//! field is `Option` with `#[serde(default)]`, unknown keys are ignored,
//! and a document without the block parses exactly as before. Pure — no
//! window needed.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One entry of the bounded action timeline: what Gaia did, when, in
/// which run, with what outcome.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaiaAction {
    /// Epoch milliseconds (the viewer's instant convention).
    #[serde(default)]
    pub ts: i64,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub op: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub outcome: Option<String>,
    #[serde(default)]
    pub detail: Option<BTreeMap<String, serde_json::Value>>,
}

/// The most recent Gaia run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaiaLastRun {
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub finished_at: Option<String>,
    #[serde(default)]
    pub window_count: Option<usize>,
    #[serde(default)]
    pub actions: Option<usize>,
    /// Per-op tallies for the run (`review`, `cure`, …).
    #[serde(default)]
    pub ops: Option<BTreeMap<String, serde_json::Value>>,
}

/// Cumulative Gaia counters (since the store began consolidating).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaiaCounters {
    #[serde(default)]
    pub runs: Option<u64>,
    #[serde(default)]
    pub ops: Option<u64>,
    #[serde(default)]
    pub cure_actions: Option<u64>,
    #[serde(default)]
    pub reorder_entries: Option<u64>,
    #[serde(default)]
    pub purged: Option<u64>,
    #[serde(default)]
    pub restored: Option<u64>,
    #[serde(default)]
    pub expired: Option<u64>,
    #[serde(default)]
    pub quarantined: Option<u64>,
    #[serde(default)]
    pub backups: Option<u64>,
    #[serde(default)]
    pub backups_pruned: Option<u64>,
    #[serde(default)]
    pub undo_dropped: Option<u64>,
}

/// Gaia's audit counters (quality signals).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaiaAudit {
    #[serde(default)]
    pub duplicates_removed: Option<u64>,
    #[serde(default)]
    pub contradictions_detected: Option<u64>,
    #[serde(default)]
    pub obsolete_retired: Option<u64>,
    #[serde(default)]
    pub false_positives: Option<u64>,
    #[serde(default)]
    pub restores_needed: Option<u64>,
    #[serde(default)]
    pub important_info_lost: Option<u64>,
}

/// The quarantine status (records held, expired, bytes).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaiaQuarantine {
    #[serde(default)]
    pub records: Option<u64>,
    #[serde(default)]
    pub expired: Option<u64>,
    #[serde(default)]
    pub bytes: Option<u64>,
}

/// The optional top-level `gaia` block. Every field is optional; an
/// absent block, an empty block and `available: false` all parse.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaiaValue {
    #[serde(default)]
    pub available: Option<bool>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub last_run: Option<GaiaLastRun>,
    #[serde(default)]
    pub counters: Option<GaiaCounters>,
    #[serde(default)]
    pub audit: Option<GaiaAudit>,
    #[serde(default)]
    pub quarantine: Option<GaiaQuarantine>,
    /// The bounded action timeline. Accepted under `timeline`, `actions`
    /// or `trace` so the reader is robust to the seam's final key name.
    #[serde(default, alias = "actions", alias = "trace")]
    pub timeline: Option<Vec<GaiaAction>>,
}

/// One run's worth of timeline actions, in first-appearance order.
#[derive(Clone, Debug)]
pub struct GaiaRunGroup<'a> {
    pub run_id: String,
    pub actions: Vec<&'a GaiaAction>,
}

impl GaiaValue {
    /// Whether Gaia reports itself available (the panel's happy path).
    pub fn is_available(&self) -> bool {
        self.available == Some(true)
    }

    /// The action timeline grouped by `run_id`, in first-appearance
    /// order; each group keeps its action order. Actions without a
    /// run_id group under the empty string.
    pub fn runs_grouped(&self) -> Vec<GaiaRunGroup<'_>> {
        let mut groups: Vec<GaiaRunGroup<'_>> = Vec::new();
        let timeline = match &self.timeline {
            Some(t) => t,
            None => return groups,
        };
        for action in timeline {
            let run_id = action.run_id.clone().unwrap_or_default();
            match groups.iter_mut().find(|g| g.run_id == run_id) {
                Some(group) => group.actions.push(action),
                None => groups.push(GaiaRunGroup {
                    run_id,
                    actions: vec![action],
                }),
            }
        }
        groups
    }
}

/// Render an action timestamp (epoch milliseconds) as a readable UTC
/// instant: "YYYY-MM-DD HH:MM". Never epoch 0, never "as if seconds".
pub fn format_action_ts(ms: i64) -> String {
    let iso = crate::time::format_instant_ms(ms);
    iso.get(..16)
        .map(|s| s.replace('T', " "))
        .unwrap_or_else(|| iso.clone())
}
