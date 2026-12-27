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
    /// A plain count, or (defensively) a per-op map — the seam may emit
    /// either; see [`deserialize_actions`].
    #[serde(default, deserialize_with = "deserialize_actions")]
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
    /// The bounded action timeline. Accepted as a bare sequence of
    /// actions **or** as the G7 map `{count, entries, total_recorded}`
    /// (the entries are what the panel renders); also under the `actions`
    /// or `trace` keys so the reader is robust to the seam's final name.
    #[serde(
        default,
        deserialize_with = "deserialize_timeline",
        alias = "actions",
        alias = "trace"
    )]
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

/// The action timeline arrives either as a bare sequence of actions or as
/// the G7 map `{count, entries, total_recorded}`; the `entries` are what
/// the panel renders. Both forms are accepted so the reader never breaks
/// on the seam's shape.
fn deserialize_timeline<'de, D>(deserializer: D) -> Result<Option<Vec<GaiaAction>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value {
        serde_json::Value::Null => None,
        serde_json::Value::Array(arr) => Some(actions_from_values(arr).map_err(Error::custom)?),
        serde_json::Value::Object(map) => match map.get("entries") {
            Some(serde_json::Value::Array(arr)) => {
                Some(actions_from_values(arr.clone()).map_err(Error::custom)?)
            }
            _ => None,
        },
        _ => None,
    })
}

/// Deserialize a sequence of JSON values into actions.
fn actions_from_values(arr: Vec<serde_json::Value>) -> Result<Vec<GaiaAction>, serde_json::Error> {
    arr.into_iter().map(serde_json::from_value).collect()
}

/// `last_run.actions` arrives either as a plain count or (defensively) as
/// a per-op map; a map's top-level integer tallies sum to the total. Both
/// forms are accepted so the reader never breaks on the seam's shape.
fn deserialize_actions<'de, D>(deserializer: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value {
        serde_json::Value::Null => None,
        serde_json::Value::Number(n) => n.as_u64().map(|u| u as usize),
        serde_json::Value::Object(map) => {
            let mut total = 0usize;
            for v in map.values() {
                if let Some(n) = v.as_u64() {
                    total = total.saturating_add(n as usize);
                }
            }
            Some(total)
        }
        _ => None,
    })
}
