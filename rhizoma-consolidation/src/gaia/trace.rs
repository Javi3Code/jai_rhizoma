//! The bounded caretaker trace (`trace.jsonl` + rotated segments + the
//! compaction summary `trace-summary.json`).
//!
//! A trace record is the caretaker's audit action ([`GaiaAction`]). It carries
//! the operation, the target key, the outcome and a small detail map; it never
//! carries record content. The active file and every rotated segment stay
//! within `max_trace_bytes` / `trace_segments`; the oldest segment is compacted
//! into `trace-summary.json` (counts and a bounded tail of last ops only).

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gaia::config::GaiaConfig;
use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::instant::iso_utc;
use crate::gaia::layout::{GaiaLayout, STATE_SCHEMA_VERSION};

/// The bounded shape of the trace summary's tail.
pub const TRACE_SUMMARY_MAX_OPS: usize = 20;

/// One audit action of the caretaker (also one `trace.jsonl` record).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaiaAction {
    /// Instant of the action (POSIX milliseconds).
    pub ts: i64,
    /// Run or operation identifier.
    pub run_id: String,
    /// Operation name (`review`, `cure`, `reorder`, `purge`, `restore`,
    /// `expire`, `undo`, `run`, `provision`).
    pub op: String,
    /// Target key, when the action names one.
    #[serde(default)]
    pub target: Option<String>,
    /// Closed outcome (`applied`, `reviewed`, `completed`, `refused`,
    /// `skipped`).
    pub outcome: String,
    /// Small detail map (counts, reasons, kinds — never record content).
    #[serde(default)]
    pub detail: BTreeMap<String, Value>,
    /// Undo journal sequence when the action is reversible.
    #[serde(default)]
    pub undo_seq: Option<u64>,
    /// Pre-purge backup path when the action names one.
    #[serde(default)]
    pub backup: Option<String>,
}

impl GaiaAction {
    /// Builds an action with empty detail.
    #[must_use]
    pub fn new(ts: i64, run_id: &str, op: &str, outcome: &str) -> Self {
        Self {
            ts,
            run_id: run_id.to_string(),
            op: op.to_string(),
            target: None,
            outcome: outcome.to_string(),
            detail: BTreeMap::new(),
            undo_seq: None,
            backup: None,
        }
    }

    /// Sets the target key.
    #[must_use]
    pub fn with_target(mut self, target: impl Into<String>) -> Self {
        self.target = Some(target.into());
        self
    }

    /// Adds one detail entry.
    #[must_use]
    pub fn with_detail(mut self, key: &str, value: Value) -> Self {
        self.detail.insert(key.to_string(), value);
        self
    }

    /// Sets the undo sequence of the action.
    #[must_use]
    pub fn with_undo(mut self, seq: u64) -> Self {
        self.undo_seq = Some(seq);
        self
    }

    /// Sets the backup path of the action.
    #[must_use]
    pub fn with_backup(mut self, backup: impl Into<String>) -> Self {
        self.backup = Some(backup.into());
        self
    }

    /// One detail entry as text.
    #[must_use]
    pub fn detail_str(&self, key: &str) -> Option<&str> {
        self.detail.get(key).and_then(Value::as_str)
    }

    /// One detail entry as an unsigned integer.
    #[must_use]
    pub fn detail_u64(&self, key: &str) -> Option<u64> {
        self.detail.get(key).and_then(Value::as_u64)
    }

    /// One detail entry as a boolean.
    #[must_use]
    pub fn detail_bool(&self, key: &str) -> Option<bool> {
        self.detail.get(key).and_then(Value::as_bool)
    }
}

/// One bounded tail entry of the trace summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSummaryOp {
    /// Instant of the record (POSIX milliseconds).
    pub ts: Option<i64>,
    /// Run identifier.
    pub run_id: Option<String>,
    /// Operation name.
    pub op: String,
    /// Target key, when named.
    pub target: Option<String>,
    /// Outcome.
    pub outcome: String,
}

/// The bounded compaction summary of the rotated trace segments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSummary {
    /// Schema version of this document.
    pub schema_version: u32,
    /// ISO-8601 instant the summary was produced.
    pub generated_at: Option<String>,
    /// Total compacted records.
    pub records: u64,
    /// Counts per operation.
    pub ops: BTreeMap<String, u64>,
    /// Counts per outcome.
    pub outcomes: BTreeMap<String, u64>,
    /// Bounded tail of the most recent compacted actions.
    pub last_ops: Vec<TraceSummaryOp>,
    /// Number of compactions performed.
    pub rotations: u64,
}

impl Default for TraceSummary {
    fn default() -> Self {
        Self {
            schema_version: STATE_SCHEMA_VERSION,
            generated_at: None,
            records: 0,
            ops: BTreeMap::new(),
            outcomes: BTreeMap::new(),
            last_ops: Vec::new(),
            rotations: 0,
        }
    }
}

/// The per-file byte budget of the active trace and each segment.
#[must_use]
pub fn trace_budget(config: &GaiaConfig) -> u64 {
    (config.max_trace_bytes / (config.trace_segments as u64 + 1)).max(1)
}

/// Appends one action to the active trace, rotating first when the budget of
/// the active file would be exceeded.
pub fn append_action(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    now_ms: i64,
    action: &GaiaAction,
) -> GaiaResult<()> {
    let mut line = serde_json::to_string(action)
        .map_err(|error| GaiaError::invalid(format!("gaia trace record: {error}")))?;
    line.push('\n');
    let size = line.len() as u64;
    if size > config.max_trace_bytes {
        return Err(GaiaError::budget(format!(
            "gaia trace record of {size} bytes exceeds max_trace_bytes {}; refusing to grow",
            config.max_trace_bytes
        )));
    }
    layout.reserve(config, size, "trace record")?;
    let active = layout.trace_file();
    let active_size = std::fs::metadata(&active)
        .map(|meta| meta.len())
        .unwrap_or(0);
    if active_size > 0 && active_size + size > trace_budget(config) {
        rotate(layout, config, now_ms)?;
    }
    if let Some(parent) = active.parent() {
        std::fs::create_dir_all(parent).map_err(|error| GaiaError::io(parent, &error))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&active)
        .map_err(|error| GaiaError::io(&active, &error))?;
    file.write_all(line.as_bytes())
        .map_err(|error| GaiaError::io(&active, &error))?;
    Ok(())
}

/// Rotates the trace: compacts the oldest segment into the summary, shifts the
/// segments and moves the active file into segment `0`.
pub fn rotate(layout: &GaiaLayout, config: &GaiaConfig, now_ms: i64) -> GaiaResult<()> {
    let last_index = config.trace_segments.saturating_sub(1);
    let last = layout.trace_segment(last_index);
    if last.is_file() {
        compact_segment(layout, config, &last, now_ms)?;
        GaiaLayout::remove_file_if_present(&last)?;
    }
    for index in (1..=last_index).rev() {
        let previous = layout.trace_segment(index - 1);
        if previous.is_file() {
            let target = layout.trace_segment(index);
            std::fs::rename(&previous, &target).map_err(|error| GaiaError::io(&target, &error))?;
        }
    }
    let active = layout.trace_file();
    if active.is_file() {
        let target = layout.trace_segment(0);
        std::fs::rename(&active, &target).map_err(|error| GaiaError::io(&target, &error))?;
    }
    Ok(())
}

/// Reads the trace records of one file, skipping blank and unparseable lines.
#[must_use]
pub fn read_actions(path: &std::path::Path) -> Vec<GaiaAction> {
    let Ok(Some(text)) = GaiaLayout::read_text_if_present(path) else {
        return Vec::new();
    };
    let mut actions = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(action) = serde_json::from_str::<GaiaAction>(line) {
            actions.push(action);
        }
    }
    actions
}

/// All trace actions across the active file and the rotated segments, in
/// oldest-to-newest order.
#[must_use]
pub fn all_actions(layout: &GaiaLayout, config: &GaiaConfig) -> Vec<GaiaAction> {
    let mut actions = Vec::new();
    for index in (0..config.trace_segments).rev() {
        actions.extend(read_actions(&layout.trace_segment(index)));
    }
    actions.extend(read_actions(&layout.trace_file()));
    actions
}

fn compact_segment(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    segment: &std::path::Path,
    now_ms: i64,
) -> GaiaResult<()> {
    let records = read_actions(segment);
    if records.is_empty() && !segment.is_file() {
        return Ok(());
    }
    let mut summary = load_summary(layout);
    summary.records += records.len() as u64;
    for record in &records {
        *summary.ops.entry(record.op.clone()).or_insert(0) += 1;
        *summary.outcomes.entry(record.outcome.clone()).or_insert(0) += 1;
        summary.last_ops.push(TraceSummaryOp {
            ts: Some(record.ts),
            run_id: Some(record.run_id.clone()),
            op: record.op.clone(),
            target: record.target.clone(),
            outcome: record.outcome.clone(),
        });
    }
    if summary.last_ops.len() > TRACE_SUMMARY_MAX_OPS {
        let excess = summary.last_ops.len() - TRACE_SUMMARY_MAX_OPS;
        summary.last_ops.drain(0..excess);
    }
    summary.generated_at = Some(iso_utc(now_ms));
    summary.rotations += 1;
    let allowed = (config.max_trace_bytes / 8).max(256);
    while summary.last_ops.len() > 1 {
        let encoded = serde_json::to_vec(&summary)
            .map_err(|error| GaiaError::invalid(format!("gaia trace summary: {error}")))?;
        if encoded.len() as u64 <= allowed {
            break;
        }
        summary.last_ops.remove(0);
    }
    let mut data = serde_json::to_vec_pretty(&summary)
        .map_err(|error| GaiaError::invalid(format!("gaia trace summary: {error}")))?;
    data.push(b'\n');
    layout.atomic_write(&layout.trace_summary_file(), &data)
}

/// Loads the compaction summary; a missing or unreadable one is the default.
#[must_use]
pub fn load_summary(layout: &GaiaLayout) -> TraceSummary {
    let Ok(Some(text)) = GaiaLayout::read_text_if_present(&layout.trace_summary_file()) else {
        return TraceSummary::default();
    };
    serde_json::from_str::<TraceSummary>(&text).unwrap_or_default()
}

/// Observed bytes of the trace artifacts: `(active, segments, summary)`.
#[must_use]
pub fn trace_bytes(layout: &GaiaLayout, config: &GaiaConfig) -> (u64, u64, u64) {
    let active = std::fs::metadata(layout.trace_file())
        .map(|meta| meta.len())
        .unwrap_or(0);
    let mut segments = 0u64;
    for index in 0..config.trace_segments {
        segments += std::fs::metadata(layout.trace_segment(index))
            .map(|meta| meta.len())
            .unwrap_or(0);
    }
    let summary = std::fs::metadata(layout.trace_summary_file())
        .map(|meta| meta.len())
        .unwrap_or(0);
    (active, segments, summary)
}
