//! The typed caretaker reports.
//!
//! Every operation returns one typed report; [`GaiaReport`] is the closed
//! envelope the server, CLI and Studio surfaces serialize as their one JSON
//! document. Reports carry keys, counts and reasons — never the content of a
//! memory record.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::ConsolidationReport;
use crate::gaia::checkpoint::{GaiaAuditCounters, GaiaCounters, GaiaCursor, LastRun};
use crate::gaia::error::GaiaError;
use crate::gaia::layout::Footprint;
use crate::gaia::lock::LockStatus;
use crate::gaia::trace::{GaiaAction, TraceSummary};

/// What `provision` did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProvisionReport {
    /// State directory root.
    pub state_dir: String,
    /// Checkpoint path.
    pub state_file: String,
    /// Checkpoint schema version.
    pub schema_version: u32,
    /// Whether this call created the checkpoint.
    pub created: bool,
    /// Subdirectories ensured.
    pub directories: Vec<String>,
    /// The suggested scheduler line (printed, never installed).
    pub cron_line: String,
}

/// The printed scheduler line (`cron --print`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronReport {
    /// Schedule expression.
    pub schedule: String,
    /// One crontab/kron-compatible invocation line.
    pub line: String,
    /// Absolute store path named by the line.
    pub store: String,
    /// Absolute state directory named by the line.
    pub state_dir: String,
    /// Always `false`: the user's crontab is never touched.
    pub installed: bool,
}

/// The bounded window a pass covered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowReport {
    /// First key of the window, when it carried one.
    pub from: Option<String>,
    /// Last key of the window, when it carried one.
    pub to: Option<String>,
    /// Records in the window.
    pub count: usize,
    /// Whether the window exhausted the store (the cursor wraps).
    pub exhausted: bool,
}

/// One duplicate group of a review pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplicateRow {
    /// Record that survives the fusion.
    pub winner: String,
    /// Records absorbed into the winner.
    pub suppressed: Vec<String>,
    /// Highest similarity the group was formed at.
    pub similarity: f64,
}

/// One contradiction or succession candidate of a review pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContradictionRow {
    /// Earlier claim record id.
    pub earlier: String,
    /// Later claim record id.
    pub later: String,
    /// Closed verdict name.
    pub verdict: String,
    /// Lexical rule that fired.
    pub rule_id: String,
    /// Deterministic confidence of the case.
    pub confidence: f64,
}

/// One low-retention candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LowRetentionRow {
    /// Record id.
    pub id: String,
    /// Retention score within `[0, 1]`.
    pub score: f64,
}

/// One metadata gap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataGapRow {
    /// Record id.
    pub id: String,
    /// Missing fields of the record.
    pub missing: Vec<String>,
}

/// Counts of one review pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReviewCounts {
    /// Duplicate groups found.
    pub duplicates: usize,
    /// Binding contradiction or succession candidates found.
    pub contradictions: usize,
    /// Low-retention candidates found.
    pub low_retention: usize,
    /// Records carrying metadata gaps.
    pub metadata_gaps: usize,
}

/// The read-only findings pass report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewReport {
    /// Run identifier.
    pub run_id: String,
    /// The bounded window covered.
    pub window: WindowReport,
    /// Always `false`: `review` never mutates the store.
    pub store_mutated: bool,
    /// Duplicate groups.
    pub duplicates: Vec<DuplicateRow>,
    /// Contradiction and succession candidates.
    pub contradictions: Vec<ContradictionRow>,
    /// Low-retention candidates.
    pub low_retention: Vec<LowRetentionRow>,
    /// Records carrying metadata gaps.
    pub metadata_gaps: Vec<MetadataGapRow>,
    /// Counts of the pass.
    pub counts: ReviewCounts,
}

/// One action row of a cure pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CureActionRow {
    /// Closed action kind (`supersede-duplicate`, `supersede-contradiction`,
    /// `invalidation`).
    pub kind: String,
    /// Touch or winning record key.
    pub key: Option<String>,
    /// Winner of a duplicate supersession.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub winner: Option<String>,
    /// Record the earlier record was superseded by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// Closed verdict kind of an invalidation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    /// Closed outcome (`applied`, `skipped`).
    pub outcome: String,
    /// Why the action was skipped, when it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Counts of one cure pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CureCounts {
    /// Duplicate members logically superseded.
    pub superseded: usize,
    /// Contradiction successions logically superseded.
    pub supersessions: usize,
    /// Invalidation sidecar entries recorded.
    pub invalidations_recorded: usize,
    /// Invalidation entries already recorded (never duplicated).
    pub invalidations_already_recorded: usize,
    /// Duplicate members already carrying the superseded mark.
    pub skipped_already_superseded: usize,
    /// Proposals refused by the consolidator.
    pub refused: usize,
}

/// The cure pass report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CureReport {
    /// Run identifier.
    pub run_id: String,
    /// Records in the window.
    pub window_count: usize,
    /// Action rows.
    pub actions: Vec<CureActionRow>,
    /// Mutating actions performed.
    pub actions_performed: usize,
    /// Counts of the pass.
    pub counts: CureCounts,
    /// Plan id of the applied cure plan, when one applied.
    pub plan_id: Option<String>,
    /// Undo journal sequence of the applied plan.
    pub undo_seq: Option<u64>,
}

/// One placement entry of a reorder report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReorderEntry {
    /// Record id.
    pub id: String,
    /// Closed placement action name.
    pub action: String,
    /// Closed status (`applied`, `not-attempted`, `refused`, `no-op`).
    pub status: String,
    /// Reason stated by the plan entry or the refusal.
    pub reason: Option<String>,
}

/// One ranking row of a reorder report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankingRow {
    /// Record id.
    pub id: String,
    /// Retention score within `[0, 1]`.
    pub score: f64,
}

/// The honest summary of the optional model hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSummary {
    /// Whether a hook was configured at all.
    pub configured: bool,
    /// Whether the hook decided the plan of this run.
    pub used: bool,
    /// The `localOnly` refusal, when the hook was refused.
    pub refusal: Option<String>,
    /// Declared model name, when configured.
    pub model: Option<String>,
}

/// The reorder pass report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReorderReport {
    /// Run identifier.
    pub run_id: String,
    /// Records in the window.
    pub window_count: usize,
    /// `deterministic` or `model`.
    pub planner: String,
    /// Closed fallback token when the deterministic planner decided instead.
    pub fallback_reason: Option<String>,
    /// Model calls made (at most one).
    pub model_calls: usize,
    /// Placement entries with their outcome.
    pub entries: Vec<ReorderEntry>,
    /// Mutating actions applied.
    pub applied: usize,
    /// Entries that changed nothing.
    pub no_op: usize,
    /// Ledger lines the pass wrote.
    pub ledger_lines: usize,
    /// Undo journal sequence of the pass, when it mutated anything.
    pub undo_seq: Option<u64>,
    /// Retention ranking of the window.
    pub ranking: Vec<RankingRow>,
    /// Gists the consolidation plan promoted.
    pub promoted: Vec<String>,
    /// Summary of the optional model hook, when one was configured.
    pub agent: Option<AgentSummary>,
}

/// One candidate row of a purge pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PurgeRow {
    /// Record key.
    pub key: String,
    /// Closed reason or refusal reason.
    pub reason: String,
}

/// One quarantined row of a purge pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantinedRow {
    /// Record key.
    pub key: String,
    /// Closed reason (`retention-low`, `superseded`).
    pub reason: String,
    /// Always `false`: the quarantine is a logical move, never a delete.
    pub deleted: bool,
    /// Closed outcome (`applied`).
    pub outcome: String,
}

/// The pre-purge backup report.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BackupReport {
    /// Whether a backup landed.
    pub created: bool,
    /// Relative path of the backup inside the state dir.
    pub path: Option<String>,
    /// File name of the backup.
    pub name: Option<String>,
    /// Why no backup was created, when none was.
    pub reason: Option<String>,
    /// Backups pruned by the retention cap.
    pub pruned: Vec<String>,
}

/// Counts of one purge pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PurgeCounts {
    /// Records moved to the quarantine.
    pub quarantined: usize,
    /// Candidates skipped.
    pub skipped: usize,
    /// Candidates refused.
    pub refused: usize,
}

/// The purge pass report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PurgeReport {
    /// Run identifier.
    pub run_id: String,
    /// Records in the window.
    pub window_count: usize,
    /// Records moved to the quarantine.
    pub quarantined: Vec<QuarantinedRow>,
    /// Candidates skipped.
    pub skipped: Vec<PurgeRow>,
    /// Candidates refused loudly.
    pub refused: Vec<PurgeRow>,
    /// The pre-purge backup.
    pub backup: BackupReport,
    /// Counts of the pass.
    pub counts: PurgeCounts,
    /// Undo journal sequence of the first quarantined row, when one exists.
    pub undo_seq: Option<u64>,
}

/// The backup-restore part of a restore report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupRestoreReport {
    /// Restore method (`bundle`).
    pub method: String,
    /// Backup file path.
    pub path: String,
    /// Records written back.
    pub restored: usize,
}

/// The restore report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreReport {
    /// Run identifier.
    pub run_id: String,
    /// Keys restored back into the store.
    pub restored: Vec<String>,
    /// Keys already restored before this call.
    pub already_restored: Vec<String>,
    /// Keys whose purge was undone (the row is already back; never re-applied).
    pub undone: Vec<String>,
    /// Keys unknown to the quarantine.
    pub unknown: Vec<String>,
    /// The backup restore, when a backup path was given.
    pub backup_restore: Option<BackupRestoreReport>,
}

/// Counts of one expire pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExpireCounts {
    /// Expired records permanently deleted.
    pub deleted: usize,
    /// Records kept.
    pub kept: usize,
}

/// The expire report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpireReport {
    /// Run identifier.
    pub run_id: String,
    /// Keys deleted by this call.
    pub expired: Vec<String>,
    /// Records remaining in the quarantine.
    pub remaining: usize,
    /// Counts of the pass.
    pub counts: ExpireCounts,
}

/// One reverted row of an undo report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoRevertedRow {
    /// Journal sequence of the entry.
    pub seq: u64,
    /// Closed kind of the entry.
    pub kind: String,
    /// Key the entry named, when it named one.
    pub key: Option<String>,
    /// Closed outcome (`reverted`, `skipped`).
    pub outcome: String,
}

/// The undo report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoReport {
    /// Run identifier.
    pub run_id: String,
    /// Steps requested.
    pub steps: usize,
    /// Entries replayed, most recent first.
    pub reverted: Vec<UndoRevertedRow>,
    /// Number of entries replayed.
    pub count: usize,
}

/// Per-operation reports of one bounded cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RunOps {
    /// Review report, when the operation is configured.
    pub review: Option<ReviewReport>,
    /// Cure report, when the operation is configured.
    pub cure: Option<CureReport>,
    /// Reorder report, when the operation is configured.
    pub reorder: Option<ReorderReport>,
    /// Purge report, when the operation is configured.
    pub purge: Option<PurgeReport>,
}

/// The bounded incremental cycle report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunReport {
    /// Run identifier.
    pub run_id: String,
    /// ISO-8601 start instant.
    pub started_at: String,
    /// ISO-8601 finish instant.
    pub finished_at: String,
    /// Cursor before the cycle.
    pub cursor_before: Option<String>,
    /// Cursor after the cycle.
    pub cursor_after: Option<String>,
    /// The bounded window covered.
    pub window: WindowReport,
    /// Records in the window.
    pub window_count: usize,
    /// Per-operation reports.
    pub ops: RunOps,
    /// Mutating actions performed.
    pub actions: usize,
    /// Whether the action cap stopped the cycle.
    pub capped: bool,
    /// Active records in the scope after the cycle.
    pub store_rows: usize,
    /// Observed footprint bytes at the end of the cycle.
    pub footprint_bytes: u64,
    /// Summary of the optional model hook, when one was configured.
    pub agent: Option<AgentSummary>,
}

/// The caps the caretaker runs under.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapsReport {
    /// Total state-directory budget.
    pub max_state_bytes: u64,
    /// Trace budget.
    pub max_trace_bytes: u64,
    /// Rotated trace segments.
    pub trace_segments: usize,
    /// Quarantine budget.
    pub max_quarantine_bytes: u64,
    /// Retained backups.
    pub max_backups: usize,
    /// Undo journal budget.
    pub max_undo_bytes: u64,
    /// Quarantine lifetime in days.
    pub quarantine_ttl_days: u64,
    /// Ephemeral scratch TTL in seconds.
    pub ephemeral_ttl_seconds: u64,
}

/// The quarantine readout of `status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuarantineStatus {
    /// Records in the quarantine.
    pub records: usize,
    /// Records whose expiry reached the injected clock.
    pub expired: usize,
    /// Observed quarantine bytes.
    pub bytes: u64,
}

/// The caretaker status readout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatusReport {
    /// State directory root.
    pub state_dir: String,
    /// Whether the state directory exists.
    pub exists: bool,
    /// Whether the caretaker opt-in is approved.
    pub gaia_enabled: bool,
    /// Checkpoint schema version.
    pub schema_version: u32,
    /// Resumable cursor.
    pub cursor: GaiaCursor,
    /// Last run summary.
    pub last_run: Option<LastRun>,
    /// Counters.
    pub counters: GaiaCounters,
    /// The six running audit metrics.
    pub audit: GaiaAuditCounters,
    /// Observed lock state.
    pub lock: LockStatus,
    /// Observed footprint.
    pub footprint: Footprint,
    /// Configured caps.
    pub caps: CapsReport,
    /// Quarantine readout.
    pub quarantine: QuarantineStatus,
    /// Active records in the scope.
    pub store_rows: usize,
}

/// Observed bytes of the trace artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TraceBytes {
    /// Active file bytes.
    pub active: u64,
    /// Rotated segments bytes.
    pub segments: u64,
    /// Summary bytes.
    pub summary: u64,
    /// Total trace bytes.
    pub total: u64,
}

/// The bounded trace readout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceReport {
    /// Recent trace entries (bounded by the requested limit).
    pub entries: Vec<GaiaAction>,
    /// Number of entries returned.
    pub entry_count: usize,
    /// The compaction summary, when one exists.
    pub summary: Option<TraceSummary>,
    /// Observed trace bytes.
    pub bytes: TraceBytes,
    /// Observed footprint bytes of the whole state dir.
    pub footprint_bytes: u64,
}

/// The audit action timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineReport {
    /// Recent actions, oldest to newest.
    pub entries: Vec<GaiaAction>,
    /// Number of entries returned.
    pub count: usize,
    /// Total actions observed across the active file and the segments.
    pub total_recorded: usize,
}

/// The 30-day validation metrics instrument.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GaiaValidationMetrics {
    /// Horizon of the instrument in days (`30`).
    pub window_days: u32,
    /// Inclusive start of the horizon (POSIX milliseconds).
    pub window_start_ms: i64,
    /// Inclusive end of the horizon (POSIX milliseconds).
    pub window_end_ms: i64,
    /// Actions inside the horizon.
    pub horizon_entries: usize,
    /// Bounded cycles (`run`) inside the horizon.
    pub runs: u64,
    /// Mutating actions applied inside the horizon.
    pub actions: u64,
    /// Records moved to the quarantine inside the horizon.
    pub quarantined: u64,
    /// Quarantine records restored inside the horizon.
    pub restored: u64,
    /// Quarantine records expired inside the horizon.
    pub expired: u64,
    /// Refusals inside the horizon.
    pub refused: u64,
    /// Model-hook fallbacks inside the horizon.
    pub fallbacks: u64,
    /// Actions per operation.
    pub ops: BTreeMap<String, u64>,
    /// Actions per outcome.
    pub outcomes: BTreeMap<String, u64>,
}

/// The six audit metrics plus the 30-day validation instrument.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GaiaMetricsReport {
    /// The six audit metrics.
    pub audit: GaiaAuditCounters,
    /// The 30-day validation metrics.
    pub validation: GaiaValidationMetrics,
}

/// The closed envelope of every caretaker report.
///
/// The variants carry the full typed report of one operation; the envelope is
/// a serialization convenience and never stored, so the size difference between
/// the variants is deliberate.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum GaiaReport {
    /// `provision`
    Provision(ProvisionReport),
    /// `cron --print`
    Cron(CronReport),
    /// `review`
    Review(ReviewReport),
    /// `cure`
    Cure(CureReport),
    /// `reorder`
    Reorder(ReorderReport),
    /// `purge`
    Purge(PurgeReport),
    /// `restore`
    Restore(RestoreReport),
    /// `expire`
    Expire(ExpireReport),
    /// `undo`
    Undo(UndoReport),
    /// `run`
    Run(RunReport),
    /// `status`
    Status(StatusReport),
    /// `trace`
    Trace(TraceReport),
    /// `apply_plan`
    Plan(ConsolidationReport),
    /// `revert_plan`
    Revert(ConsolidationReport),
}

impl GaiaReport {
    /// The closed operation name of this report.
    #[must_use]
    pub const fn op(&self) -> &'static str {
        match self {
            Self::Provision(_) => "provision",
            Self::Cron(_) => "cron",
            Self::Review(_) => "review",
            Self::Cure(_) => "cure",
            Self::Reorder(_) => "reorder",
            Self::Purge(_) => "purge",
            Self::Restore(_) => "restore",
            Self::Expire(_) => "expire",
            Self::Undo(_) => "undo",
            Self::Run(_) => "run",
            Self::Status(_) => "status",
            Self::Trace(_) => "trace",
            Self::Plan(_) => "plan",
            Self::Revert(_) => "revert",
        }
    }

    /// Serializes the report as one JSON document.
    pub fn to_json(&self) -> Result<Value, GaiaError> {
        serde_json::to_value(self)
            .map_err(|error| GaiaError::invalid(format!("gaia report serialization: {error}")))
    }
}
