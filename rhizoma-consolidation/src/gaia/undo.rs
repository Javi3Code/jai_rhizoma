//! The bounded undo journal (`undo.jsonl`).
//!
//! Every mutating caretaker action appends one entry carrying the exact
//! inverse: the previous version of the record it touched, or the previous
//! invalidation sidecar entries, or the plan id of an applied consolidation
//! plan. The journal is bounded by `max_undo_bytes`: the oldest entries are
//! dropped first (counted in `counters.undo_dropped`), and a single entry over
//! the cap refuses loudly.

use rhizoma_domain::{MemoryId, MemoryRecord};
use serde::{Deserialize, Serialize};

use crate::gaia::checkpoint::GaiaState;
use crate::gaia::config::GaiaConfig;
use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::layout::GaiaLayout;
use crate::gaia::sidecar::InvalidationEntry;
use crate::journal::JournalAction;

/// What one journal entry reverses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoKind {
    /// A consolidation plan applied by `cure` (merges and supersessions).
    CurePlan,
    /// The invalidation sidecar entries a cure recorded.
    CureInvalidation,
    /// A placement/reorder plan.
    Reorder,
    /// A purge: the record moved to the quarantine.
    Purge,
    /// A plan applied through `apply_plan`.
    Plan,
    /// A plan reverted through `revert_plan`.
    Revert,
}

impl UndoKind {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CurePlan => "cure_plan",
            Self::CureInvalidation => "cure_invalidation",
            Self::Reorder => "reorder",
            Self::Purge => "purge",
            Self::Plan => "plan",
            Self::Revert => "revert",
        }
    }
}

/// The exact previous version of one record a plan modified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordSnapshot {
    /// Record id.
    pub id: MemoryId,
    /// The exact version before the plan was applied.
    pub previous: MemoryRecord,
    /// What the plan did to it.
    pub action: JournalAction,
}

/// One undo journal entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoEntry {
    /// Monotonic sequence of the entry.
    pub seq: u64,
    /// Run that produced the entry.
    pub run_id: String,
    /// Instant of the action (POSIX milliseconds).
    pub ts: i64,
    /// What the entry reverses.
    pub kind: UndoKind,
    /// Key of the touched record, when the entry names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Exact pre-state of the touched record, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<MemoryRecord>,
    /// Pre-state of the invalidation sidecar, when the entry reverses one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_entries: Option<Vec<InvalidationEntry>>,
    /// Plan id of the applied consolidation plan, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<String>,
    /// Exact previous versions of every record a plan modified.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub snapshots: Vec<RecordSnapshot>,
    /// Records a plan created (closed on undo, never deleted).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub created: Vec<MemoryId>,
    /// Ledger range of a reorder, when the entry names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger_start: Option<u64>,
    /// End of the ledger range of a reorder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger_end: Option<u64>,
}

impl UndoEntry {
    /// Builds an entry with empty payload; `append` stamps the sequence.
    #[must_use]
    pub fn new(seq: u64, run_id: &str, ts: i64, kind: UndoKind) -> Self {
        Self {
            seq,
            run_id: run_id.to_string(),
            ts,
            kind,
            key: None,
            before: None,
            before_entries: None,
            plan_id: None,
            snapshots: Vec::new(),
            created: Vec::new(),
            ledger_start: None,
            ledger_end: None,
        }
    }
}

/// Appends one entry to the bounded undo journal, dropping the oldest entries
/// first when the size cap would be exceeded.
pub fn append(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    state: &mut GaiaState,
    mut entry: UndoEntry,
) -> GaiaResult<u64> {
    entry.seq = state.undo_lines + 1;
    let mut line = serde_json::to_string(&entry)
        .map_err(|error| GaiaError::invalid(format!("undo journal entry: {error}")))?;
    let size = line.len() as u64;
    if size > config.max_undo_bytes {
        return Err(GaiaError::budget(format!(
            "gaia undo journal entry of {size} bytes exceeds max_undo_bytes {}; refusing to grow",
            config.max_undo_bytes
        )));
    }
    let mut candidate: Vec<String> =
        match GaiaLayout::read_text_if_present(&layout.undo_file())? {
            Some(text) => text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(str::to_string)
                .collect(),
            None => Vec::new(),
        };
    candidate.push(line.clone());
    let mut dropped = 0u64;
    while candidate.len() > 1
        && candidate
            .iter()
            .map(|item| item.len() as u64 + 1)
            .sum::<u64>()
            > config.max_undo_bytes
    {
        candidate.remove(0);
        dropped += 1;
    }
    layout.reserve(config, size, "undo journal entry")?;
    line.push('\n');
    let mut data = String::new();
    for item in &candidate {
        data.push_str(item);
        data.push('\n');
    }
    layout.atomic_write(&layout.undo_file(), data.as_bytes())?;
    state.undo_lines = candidate.len() as u64;
    if dropped > 0 {
        state.counters.undo_dropped += dropped;
    }
    Ok(entry.seq)
}

/// Parses every readable entry of the undo journal in order.
#[must_use]
pub fn entries(layout: &GaiaLayout) -> Vec<UndoEntry> {
    let Ok(Some(text)) = GaiaLayout::read_text_if_present(&layout.undo_file()) else {
        return Vec::new();
    };
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str::<UndoEntry>(line).ok())
        .collect()
}
