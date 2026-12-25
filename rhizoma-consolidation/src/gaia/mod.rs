//! Gaia — the opt-in symbolic memory caretaker (Mother Earth, G1).
//!
//! Spec: `odd/tasks/gaia.md` G1 — S1 (a provisionable, opt-in caretaker:
//! nothing runs on a default path, the deterministic path works with no API
//! key and no network, and the model path is an injected hook only), S3 (the
//! caretaker operations — review, cure, reorder, purge, restore — composed
//! from the shipped deterministic building blocks, reversible wherever the
//! block allows), S4 (bounded incremental processing: a durable cursor so
//! successive runs cover everything `poco a poco`, ephemeral per-run scratch,
//! and a bounded long-term trace of its own actions that never copies memory
//! content) and S5 (hard disk caps on every caretaker artifact, enforced by
//! code: compact, rotate, prune or refuse, never silently grow).
//!
//! **What this module is.** The caretaker the consolidation primitives were
//! waiting for. It composes the shipped [`Consolidator`] (duplicate fusion,
//! episode→gist promotion, contradiction verdicts, supersession plans, its
//! `apply` and `revert(plan_id)`), the crate's deterministic contradiction
//! rules and the retention score into one incremental maintenance cycle and
//! never re-implements any of them.
//!
//! **Opt-in.** [`GaiaConfig::default`] carries `gaia_enabled = false`: every
//! writing operation refuses loudly with [`GaiaError::Disabled`] until the
//! caller approves the opt-in ([`GaiaConfig::enabled_default`] /
//! [`GaiaService::provision`]).
//!
//! **Determinism.** No randomness, no wall-clock reads: instants come from the
//! injected [`Clock`], every algorithm sorts its input, and two services over
//! equal input and an equal clock produce byte-identical state.
//!
//! **State directory.** `state.json` (versioned checkpoint), `run.lock`
//! (atomic exclusive mode-0600 single-flight lock with staged publish and
//! PID/TTL stale reclaim), `ephemeral/<run_id>/` (per-run scratch, cleaned at
//! run end and TTL-pruned after a crash), `trace.jsonl` plus rotated segments bounded by
//! `trace_segments` / `max_trace_bytes` with the oldest segment compacted into
//! the bounded `trace-summary.json`, `quarantine/` records
//! `{key, content, reason, created_at, expires_at, ...}` bounded by
//! `max_quarantine_bytes`, `backups/` with a retention cap, `undo.jsonl`
//! (bounded undo journal), `placement_ledger.jsonl` and `invalidations.json`.
//! Every artifact has a hard cap; a run refuses to grow past the total
//! `max_state_bytes` budget and reports the observed footprint instead of
//! silently consuming disk. Every write is atomic (temp sibling plus rename).
//!
//! **Supersede, never delete.** Duplicate collapse is a logical supersession
//! through the [`Consolidator`] (both versions kept, provenance recorded);
//! purge is a logical quarantine (`MemoryStatus::Quarantined` plus the
//! quarantine record with the full pre-state); the only physical deletion is
//! `expire()`, explicitly invoked, and only for quarantine entries whose
//! `expires_at` reached the injected clock.

#![allow(clippy::module_name_repetitions)]

mod checkpoint;
mod config;
mod error;
mod instant;
mod layout;
mod lock;
mod placement;
mod quarantine;
mod report;
mod retention;
mod sidecar;
mod trace;
mod undo;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use rhizoma_ai::{Completer, CompletionRequest, ProviderKind};
use rhizoma_domain::{
    AgentId, Clock, KindBody, MemoryId, MemoryRecord, MemoryRepository, MemoryStatus, RecordQuery,
    Scope, SemanticBody, SourceRef, Timestamp,
};
use rhizoma_observability::Observer;
use serde_json::json;

use crate::contradiction::{Verdict, detect_claims};
use crate::engine::{AgentPrincipal, ConsolidationReport, Consolidator, Principal};
use crate::error::ConsolidationError;
use crate::journal::JournalAction;
use crate::merge::propose_merges;
use crate::plan::{ConsolidationPlan, PlanId, Proposal, SupersedeProposal};
use crate::policy::ConsolidationPolicy;

pub use checkpoint::{
    GaiaAuditCounters, GaiaCounters, GaiaCursor, GaiaState, LastReorder, LastRun,
};
pub use config::{
    DEFAULT_BATCH_SIZE, DEFAULT_DEDUP_THRESHOLD, DEFAULT_EPHEMERAL_TTL_SECONDS,
    DEFAULT_LOCK_TTL_SECONDS, DEFAULT_MAX_ACTIONS_PER_RUN, DEFAULT_MAX_BACKUPS,
    DEFAULT_MAX_QUARANTINE_BYTES, DEFAULT_MAX_STATE_BYTES, DEFAULT_MAX_TRACE_BYTES,
    DEFAULT_MAX_UNDO_BYTES, DEFAULT_PLACEMENT_MIN_SUPPORT, DEFAULT_QUARANTINE_TTL_DAYS,
    DEFAULT_RETENTION_THRESHOLD, DEFAULT_STATE_DIR, DEFAULT_STORE_PATH, DEFAULT_TRACE_SEGMENTS,
    GaiaConfig, GaiaOp, RETENTION_HALF_LIFE_DAYS, RUN_OPS,
};
pub use error::{
    FALLBACK_INVALID_PLAN, FALLBACK_LOCAL_ONLY, FALLBACK_PROVIDER_ERROR,
    FALLBACK_UNPARSEABLE_OUTPUT, GaiaError, GaiaResult, MERGED_INTO_TAG_PREFIX,
    QUARANTINE_REASON_METADATA, QUARANTINE_RUN_METADATA, SUPERSEDED_BY_TAG_PREFIX, SUPERSEDED_TAG,
    ARCHIVED_TAG, PROMOTED_TAG,
};
pub use instant::{iso_utc, parse_instant, parse_iso};
pub use layout::{Footprint, GaiaLayout, STATE_SCHEMA_VERSION, absolute_path, expand_home, fnv1a64};
pub use lock::{
    LockPayload, LockStatus, LockToken, acquire_lock, lock_status, pid_alive, release_lock,
    write_lock_payload,
};
pub use placement::{
    PLACEMENT_PLAN_VERSION, PlacementAction, PlacementEntry, PlacementPlan, PlanRejection,
    deterministic_plan, parse_plan, plan_prompt, validate_plan,
};
pub use quarantine::{QuarantineEntry, StoredQuarantine, records as quarantine_entries};
pub use report::{
    AgentSummary, BackupReport, BackupRestoreReport, CapsReport, ContradictionRow, CronReport,
    CureActionRow, CureCounts, CureReport, DuplicateRow, ExpireCounts, ExpireReport, GaiaMetricsReport,
    GaiaReport, GaiaValidationMetrics, LowRetentionRow, MetadataGapRow, ProvisionReport,
    PurgeCounts, PurgeReport, PurgeRow, QuarantineStatus, QuarantinedRow, RankingRow, ReorderEntry,
    ReorderReport, RestoreReport, ReviewCounts, ReviewReport, RunOps, RunReport, StatusReport,
    TimelineReport, TraceBytes, TraceReport, UndoRevertedRow, UndoReport, WindowReport,
};
pub use retention::{SALIENCE_BOOST, ScoreRow, archive_candidates, is_archived, ranking, retention_score};
pub use sidecar::{INVALIDATIONS_VERSION, InvalidationEntry};
pub use trace::{GaiaAction, TRACE_SUMMARY_MAX_OPS, TraceSummary, TraceSummaryOp};
pub use undo::{RecordSnapshot, UndoEntry, UndoKind};

/// The suggested half-hour scheduler expression of `cron --print`.
pub const GAIA_DEFAULT_SCHEDULE: &str = "*/30 * * * *";

/// The validation horizon of the metrics instrument, in days.
pub const VALIDATION_WINDOW_DAYS: u32 = 30;

/// The six audit metrics plus the audited 30-day validation instrument.
impl GaiaValidationMetrics {
    /// Builds the instrument over a horizon anchored at `now_ms`.
    #[must_use]
    pub fn over_horizon(now_ms: i64) -> Self {
        Self {
            window_days: VALIDATION_WINDOW_DAYS,
            window_start_ms: now_ms.saturating_sub(
                i64::from(VALIDATION_WINDOW_DAYS) * 86_400_000,
            ),
            window_end_ms: now_ms,
            ..Self::default()
        }
    }
}

fn policy_for(config: &GaiaConfig) -> ConsolidationPolicy {
    ConsolidationPolicy {
        enabled: true,
        min_cluster: config.placement_min_support.max(2),
        similarity_threshold: config.dedup_threshold,
        max_writes_per_run: config.max_actions_per_run.max(1),
        min_pattern_support: config.placement_min_support.max(1),
        ..ConsolidationPolicy::default()
    }
}

/// The kind of session: a `run` cycle or a single operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionKind {
    Run,
    Op,
}

struct ScratchGuard {
    path: PathBuf,
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct Session {
    layout: GaiaLayout,
    state: GaiaState,
    run_id: String,
    now: Timestamp,
    _lock: LockToken,
    _scratch: ScratchGuard,
}

/// The outcome of applying one consolidation plan through the consolidator.
enum PlanOutcome {
    Applied {
        report: Box<ConsolidationReport>,
        snapshots: Vec<RecordSnapshot>,
        created: Vec<MemoryId>,
    },
    AlreadyApplied,
}

struct PlacementDecision {
    entries: Vec<PlacementEntry>,
    planner: String,
    fallback_reason: Option<String>,
    model_calls: usize,
    agent: Option<AgentSummary>,
}

enum PlacementOutcome {
    Applied(Box<RecordSnapshot>),
    NoOp(&'static str),
    Refused(&'static str),
}

/// The caretaker over one repository, scope and clock.
pub struct GaiaService<'a> {
    repository: &'a dyn MemoryRepository,
    clock: &'a dyn Clock,
    scope: Scope,
    agent: AgentId,
    principal: AgentPrincipal,
    config: GaiaConfig,
    completer: Option<&'a dyn Completer>,
    observer: Option<&'a dyn Observer>,
    engine: Mutex<Option<Consolidator<'a>>>,
}

impl std::fmt::Debug for GaiaService<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaiaService")
            .field("config", &self.config)
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

impl<'a> GaiaService<'a> {
    /// Composes the caretaker over the injected repository, clock, scope and
    /// agent. Construction writes nothing and validates the configuration
    /// loudly.
    pub fn new(
        repository: &'a dyn MemoryRepository,
        clock: &'a dyn Clock,
        scope: Scope,
        agent: AgentId,
        config: GaiaConfig,
    ) -> GaiaResult<Self> {
        config.validate()?;
        policy_for(&config).validate()?;
        Ok(Self {
            repository,
            clock,
            scope,
            principal: AgentPrincipal::new(agent.clone()),
            agent,
            config,
            completer: None,
            observer: None,
            engine: Mutex::new(None),
        })
    }

    /// Installs the optional injected model hook. The caretaker never builds a
    /// provider client of its own.
    #[must_use]
    pub fn with_completer(mut self, completer: &'a dyn Completer) -> Self {
        self.completer = Some(completer);
        self
    }

    /// Installs the optional injected observer (counts and ids only).
    #[must_use]
    pub fn with_observer(mut self, observer: &'a dyn Observer) -> Self {
        self.observer = Some(observer);
        self
    }

    /// The configuration this caretaker runs under.
    #[must_use]
    pub fn config(&self) -> &GaiaConfig {
        &self.config
    }

    /// Replaces the configuration after validating it; the cached consolidator
    /// (and its plan journal) is dropped so the new policy applies.
    pub fn set_config(&mut self, config: GaiaConfig) -> GaiaResult<()> {
        config.validate()?;
        policy_for(&config).validate()?;
        self.config = config;
        *self
            .engine
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = None;
        Ok(())
    }

    /// The state directory layout.
    #[must_use]
    pub fn layout(&self) -> GaiaLayout {
        GaiaLayout::new(&self.config.state_dir)
    }

    /// The acting agent of the caretaker.
    #[must_use]
    pub fn agent(&self) -> &AgentId {
        &self.agent
    }

    /// The scope the caretaker maintains.
    #[must_use]
    pub fn scope(&self) -> &Scope {
        &self.scope
    }

    /// The current checkpoint (a fresh default when the state dir does not
    /// exist yet).
    pub fn state(&self) -> GaiaResult<GaiaState> {
        GaiaState::load(&self.layout())
    }

    /// The quarantine records, sorted by key.
    pub fn quarantine_records(&self) -> GaiaResult<Vec<QuarantineEntry>> {
        Ok(quarantine::records(&self.layout())
            .into_iter()
            .map(|stored| stored.entry)
            .collect())
    }

    // --- internals -------------------------------------------------------------

    fn with_engine<T>(&self, apply: impl FnOnce(&Consolidator<'a>) -> GaiaResult<T>) -> GaiaResult<T> {
        let mut guard = self
            .engine
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if guard.is_none() {
            let mut engine = Consolidator::new(self.repository, self.clock, policy_for(&self.config))?;
            if let Some(completer) = self.completer {
                engine = engine.with_completer(completer);
            }
            if let Some(observer) = self.observer {
                engine = engine.with_observer(observer);
            }
            *guard = Some(engine);
        }
        let engine = guard.as_ref().expect("engine was just built");
        apply(engine)
    }

    fn begin(&self, kind: SessionKind) -> GaiaResult<Session> {
        self.config.require_enabled()?;
        let layout = self.layout();
        let mut state = GaiaState::load(&layout)?;
        let now = self.clock.now();
        let token = lock::acquire_lock(&layout, &self.config, now.millis())?;
        prune_ephemeral(&layout, &self.config, now.millis())?;
        let run_id = match kind {
            SessionKind::Run => format!("run-{:06}", state.counters.runs + 1),
            SessionKind::Op => {
                state.counters.ops += 1;
                format!("op-{:06}", state.counters.ops)
            }
        };
        let scratch = layout.scratch_dir(&run_id);
        std::fs::create_dir_all(&scratch).map_err(|error| GaiaError::io(&scratch, &error))?;
        Ok(Session {
            layout,
            state,
            run_id,
            now,
            _lock: token,
            _scratch: ScratchGuard { path: scratch },
        })
    }

    fn active_records(&self) -> GaiaResult<Vec<MemoryRecord>> {
        let listed = self
            .repository
            .list(&RecordQuery {
                agent: Some(self.agent.clone()),
                ..RecordQuery::default()
            })
            .map_err(|error| GaiaError::invalid(format!("repository list: {error}")))?;
        let mut records: Vec<MemoryRecord> = listed
            .into_iter()
            .filter(|record| record.status == MemoryStatus::Active && record.scope == self.scope)
            .collect();
        records.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));
        Ok(records)
    }

    fn window(&self, state: &GaiaState) -> GaiaResult<(Vec<MemoryRecord>, bool)> {
        let mut items = self.active_records()?;
        if let Some(last_key) = state.cursor.last_key.as_deref() {
            if !last_key.is_empty() {
                items.retain(|record| record.id.as_str() > last_key);
            }
        }
        let remaining = items.len();
        items.truncate(self.config.batch_size);
        let exhausted = remaining < self.config.batch_size;
        Ok((items, exhausted))
    }

    fn load_record(&self, id: &MemoryId) -> GaiaResult<Option<MemoryRecord>> {
        self.repository
            .get(id)
            .map_err(|error| GaiaError::invalid(format!("repository get {id}: {error}")))
    }

    fn find_record(&self, key: &str) -> GaiaResult<Option<MemoryRecord>> {
        let Ok(id) = MemoryId::new(key.to_string()) else {
            return Ok(None);
        };
        self.load_record(&id)
    }

    fn put_record(&self, record: &MemoryRecord) -> GaiaResult<()> {
        self.repository
            .put(record)
            .map_err(|error| GaiaError::invalid(format!("repository put {}: {error}", record.id)))
    }

    fn restore_version(&self, previous: &MemoryRecord, now: Timestamp) -> GaiaResult<MemoryRecord> {
        let current = self.load_record(&previous.id)?;
        let base = current
            .as_ref()
            .map_or(previous.bi_temporal.record_time, |record| record.bi_temporal.record_time);
        let at = next_time(base, now)?;
        let mut restored = previous.clone();
        restored.bi_temporal.record_time = at;
        if at > restored.updated_at {
            restored.updated_at = at;
        }
        restored.validate()?;
        Ok(restored)
    }

    fn close_record(&self, record: &MemoryRecord, now: Timestamp) -> GaiaResult<MemoryRecord> {
        let at = next_time(record.bi_temporal.record_time, now)?;
        let mut closing = record.with_invalidation(at)?;
        closing.bi_temporal.record_time = at;
        if at > closing.updated_at {
            closing.updated_at = at;
        }
        closing.validate()?;
        Ok(closing)
    }

    fn write_version(&self, record: &MemoryRecord, now: Timestamp) -> GaiaResult<MemoryRecord> {
        let at = next_time(record.bi_temporal.record_time, now)?;
        let mut next = record.clone();
        next.bi_temporal.record_time = at;
        if at > next.updated_at {
            next.updated_at = at;
        }
        next.validate()?;
        self.put_record(&next)?;
        Ok(next)
    }

    fn trace(&self, session: &Session, action: &GaiaAction) -> GaiaResult<()> {
        trace::append_action(&session.layout, &self.config, session.now.millis(), action)
    }

    fn append_ledger_line(&self, session: &Session, line: &str) -> GaiaResult<()> {
        session
            .layout
            .reserve(&self.config, line.len() as u64, "placement ledger")?;
        let path = session.layout.ledger_file();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| GaiaError::io(parent, &error))?;
        }
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|error| GaiaError::io(&path, &error))?;
        file.write_all(line.as_bytes())
            .map_err(|error| GaiaError::io(&path, &error))?;
        Ok(())
    }

    fn write_ledger(
        &self,
        session: &mut Session,
        plan: &ConsolidationPlan,
        report: &ConsolidationReport,
    ) -> GaiaResult<usize> {
        let at = iso_utc(session.now.millis());
        let mut lines = 0usize;
        for (action, ids) in [
            ("created", &report.created),
            ("updated", &report.updated),
            ("superseded", &report.superseded),
        ] {
            for id in ids {
                let row = json!({
                    "plan_id": plan.plan_id.to_string(),
                    "id": id.to_string(),
                    "action": action,
                    "at": at,
                });
                let mut line = serde_json::to_string(&row)
                    .map_err(|error| GaiaError::invalid(format!("placement ledger: {error}")))?;
                line.push('\n');
                self.append_ledger_line(session, &line)?;
                lines += 1;
            }
        }
        session.state.placement_ledger_lines += lines as u64;
        Ok(lines)
    }

    fn finish(&self, session: &Session) -> GaiaResult<()> {
        session.state.save(&session.layout, &self.config)
    }

    // --- provision and the printed scheduler line --------------------------------

    /// Approves the opt-in and ensures the state directory layout; an existing
    /// checkpoint is kept as is, never overwritten.
    pub fn provision(&self) -> GaiaResult<GaiaReport> {
        self.config.require_enabled()?;
        let layout = self.layout();
        std::fs::create_dir_all(layout.root()).map_err(|error| GaiaError::io(layout.root(), &error))?;
        let mut directories = Vec::new();
        for dir in [
            layout.ephemeral_dir(),
            layout.quarantine_dir(),
            layout.backups_dir(),
        ] {
            std::fs::create_dir_all(&dir).map_err(|error| GaiaError::io(&dir, &error))?;
            if let Some(name) = dir.file_name().and_then(|name| name.to_str()) {
                directories.push(name.to_string());
            }
        }
        let created = !layout.state_file().is_file();
        if created {
            let state = GaiaState::fresh();
            state.save(&layout, &self.config)?;
            let action = GaiaAction::new(
                self.clock.now().millis(),
                "provision",
                "provision",
                "approved",
            )
            .with_detail("created", json!(true));
            trace::append_action(&layout, &self.config, self.clock.now().millis(), &action)?;
        }
        let cron = self.cron(None);
        Ok(GaiaReport::Provision(ProvisionReport {
            state_dir: layout.root().display().to_string(),
            state_file: layout.state_file().display().to_string(),
            schema_version: STATE_SCHEMA_VERSION,
            created,
            directories,
            cron_line: cron.line,
        }))
    }

    /// The scheduler-friendly line (`cron --print`): absolute paths and the
    /// caretaker's bounded incremental `run`. The user's crontab is never
    /// touched and nothing is written.
    #[must_use]
    pub fn cron(&self, schedule: Option<&str>) -> CronReport {
        let schedule = schedule
            .map(str::trim)
            .filter(|schedule| !schedule.is_empty())
            .unwrap_or(GAIA_DEFAULT_SCHEDULE)
            .to_string();
        let store = absolute_path(&self.config.store_path);
        let state_dir = absolute_path(&self.config.state_dir);
        let line = format!(
            "{schedule} rhiz gaia run --store {} --state-dir {} --json",
            shell_quote(&store),
            shell_quote(&state_dir)
        );
        CronReport {
            schedule,
            line,
            store,
            state_dir,
            installed: false,
        }
    }

    // --- review ----------------------------------------------------------------

    /// One read-only findings pass over the bounded window; it never mutates
    /// the store and advances the resumable cursor.
    pub fn review(&self) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let (window, exhausted) = self.window(&session.state)?;
        let report = self.review_window(&session, &window, exhausted)?;
        advance_cursor(&mut session.state, &window, exhausted);
        self.finish(&session)?;
        Ok(GaiaReport::Review(report))
    }

    fn review_window(
        &self,
        session: &Session,
        window: &[MemoryRecord],
        exhausted: bool,
    ) -> GaiaResult<ReviewReport> {
        let policy = policy_for(&self.config);
        let now_ms = session.now.millis();
        let duplicates: Vec<DuplicateRow> = propose_merges(window, &policy)?
            .into_iter()
            .map(|merge| DuplicateRow {
                winner: merge.keep.to_string(),
                suppressed: merge.absorbed.iter().map(ToString::to_string).collect(),
                similarity: merge.evidence.similarity,
            })
            .collect();
        let contradictions: Vec<ContradictionRow> = detect_claims(window, &policy, session.now)?
            .into_iter()
            .filter(|case| case.binding && case.record.verdict.is_binding())
            .map(|case| ContradictionRow {
                earlier: case.record.earlier.id.to_string(),
                later: case.record.later.id.to_string(),
                verdict: case.record.verdict.as_str().to_string(),
                rule_id: case.record.rule_id.as_str().to_string(),
                confidence: case.record.confidence,
            })
            .collect();
        let low_retention: Vec<LowRetentionRow> =
            retention::archive_candidates(window, self.config.retention_threshold, now_ms)
                .into_iter()
                .map(|row| LowRetentionRow {
                    id: row.id,
                    score: row.score,
                })
                .collect();
        let metadata_gaps = metadata_gaps(window);
        let counts = ReviewCounts {
            duplicates: duplicates.len(),
            contradictions: contradictions.len(),
            low_retention: low_retention.len(),
            metadata_gaps: metadata_gaps.len(),
        };
        let action = GaiaAction::new(now_ms, &session.run_id, "review", "reviewed")
            .with_detail("count", json!(window.len()))
            .with_detail("duplicates", json!(counts.duplicates))
            .with_detail("contradictions", json!(counts.contradictions))
            .with_detail("low_retention", json!(counts.low_retention))
            .with_detail("metadata_gaps", json!(counts.metadata_gaps));
        self.trace(session, &action)?;
        Ok(ReviewReport {
            run_id: session.run_id.clone(),
            window: window_report(window, exhausted),
            store_mutated: false,
            duplicates,
            contradictions,
            low_retention,
            metadata_gaps,
            counts,
        })
    }

    // --- cure ------------------------------------------------------------------

    /// One bounded cleanup pass: duplicate collapse by logical supersession
    /// (never a delete) plus the contradiction invalidation sidecar.
    pub fn cure(&self) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let (window, exhausted) = self.window(&session.state)?;
        let report = self.cure_window(
            &mut session,
            &window,
            self.config.max_actions_per_run,
        )?;
        advance_cursor(&mut session.state, &window, exhausted);
        self.finish(&session)?;
        Ok(GaiaReport::Cure(report))
    }

    fn cure_window(
        &self,
        session: &mut Session,
        window: &[MemoryRecord],
        actions_left: usize,
    ) -> GaiaResult<CureReport> {
        let policy = policy_for(&self.config);
        let now = session.now;
        let now_ms = now.millis();
        let mut actions_left = actions_left;
        let mut actions: Vec<CureActionRow> = Vec::new();
        let mut counts = CureCounts::default();
        let by_id: BTreeMap<String, &MemoryRecord> = window
            .iter()
            .map(|record| (record.id.to_string(), record))
            .collect();

        // 1. Binding contradiction verdicts record in the invalidation sidecar.
        let cases = detect_claims(window, &policy, now)?;
        let mut fresh_entries: Vec<InvalidationEntry> = Vec::new();
        let mut proposals: Vec<Proposal> = Vec::new();
        for case in &cases {
            if !case.binding || !case.record.verdict.is_binding() {
                continue;
            }
            let record = &case.record;
            let kind = match record.verdict {
                Verdict::Succession => "temporal_change".to_string(),
                Verdict::Contradiction => "contradiction".to_string(),
                Verdict::Consistent | Verdict::Unknown => continue,
            };
            fresh_entries.push(InvalidationEntry {
                id: record.earlier.id.to_string(),
                superseded_by: record.later.id.to_string(),
                kind,
                rule_id: Some(record.rule_id.as_str().to_string()),
                confidence: Some(record.confidence),
                recorded_at: Some(iso_utc(now_ms)),
            });
            if record.verdict == Verdict::Succession {
                proposals.push(Proposal::Supersede(SupersedeProposal {
                    earlier: record.earlier.id.clone(),
                    later: record.later.id.clone(),
                    confidence: record.confidence,
                    rule_id: record.rule_id,
                    temporal_class: record.temporal_class,
                    justification: record.justification.clone(),
                }));
            }
        }
        let existing = sidecar::load(&session.layout);
        let known: BTreeSet<(String, String, String)> = existing
            .iter()
            .map(|entry| {
                (
                    entry.id.clone(),
                    entry.superseded_by.clone(),
                    entry.kind.clone(),
                )
            })
            .collect();
        let total_candidates = fresh_entries.len();
        let fresh: Vec<InvalidationEntry> = fresh_entries
            .into_iter()
            .filter(|entry| {
                !known.contains(&(
                    entry.id.clone(),
                    entry.superseded_by.clone(),
                    entry.kind.clone(),
                ))
            })
            .collect();
        counts.invalidations_already_recorded = total_candidates - fresh.len();
        let take = fresh.len().min(actions_left);
        let chosen: Vec<InvalidationEntry> = fresh[..take].to_vec();
        if !chosen.is_empty() {
            sidecar::reserve_bytes(&session.layout, &self.config, &existing)?;
            let mut undo_entry = UndoEntry::new(0, &session.run_id, now_ms, UndoKind::CureInvalidation);
            undo_entry.before_entries = Some(existing.clone());
            let seq = undo::append(
                &session.layout,
                &self.config,
                &mut session.state,
                undo_entry,
            )?;
            let mut merged = existing.clone();
            merged.extend(chosen.iter().cloned());
            sidecar::save(&session.layout, &self.config, &merged)?;
            for entry in &chosen {
                let action = GaiaAction::new(now_ms, &session.run_id, "cure", "applied")
                    .with_target(entry.id.clone())
                    .with_detail("kind", json!("invalidation"))
                    .with_detail("verdict", json!(entry.kind))
                    .with_detail("superseded_by", json!(entry.superseded_by))
                    .with_undo(seq);
                self.trace(session, &action)?;
                actions.push(CureActionRow {
                    kind: "invalidation".to_string(),
                    key: Some(entry.id.clone()),
                    winner: None,
                    superseded_by: Some(entry.superseded_by.clone()),
                    verdict: Some(entry.kind.clone()),
                    outcome: "applied".to_string(),
                    reason: None,
                });
                counts.invalidations_recorded += 1;
                session.state.counters.cure_actions += 1;
                session.state.audit.contradictions_detected += 1;
                actions_left = actions_left.saturating_sub(1);
            }
        }

        // 2. Duplicate groups collapse by superseding the suppressed members.
        let groups = propose_merges(window, &policy)?;
        for merge in &groups {
            for absorbed in &merge.absorbed {
                let key = absorbed.to_string();
                if by_id
                    .get(&key)
                    .is_some_and(|record| record.tags.contains(SUPERSEDED_TAG))
                {
                    counts.skipped_already_superseded += 1;
                    actions.push(CureActionRow {
                        kind: "supersede-duplicate".to_string(),
                        key: Some(key),
                        winner: Some(merge.keep.to_string()),
                        superseded_by: None,
                        verdict: None,
                        outcome: "skipped".to_string(),
                        reason: Some("already-superseded".to_string()),
                    });
                    continue;
                }
            }
            if actions_left == 0 {
                continue;
            }
            proposals.push(Proposal::Merge(merge.clone()));
        }

        // 3. Apply the bounded cure plan through the consolidator.
        proposals.sort_by(|left, right| {
            left.rank()
                .cmp(&right.rank())
                .then_with(|| left.key().cmp(&right.key()))
        });
        let mut omitted = 0usize;
        let mut kept: Vec<Proposal> = Vec::new();
        let mut writes = 0usize;
        for proposal in proposals {
            if proposal.is_write() {
                if writes >= actions_left {
                    omitted += 1;
                    continue;
                }
                writes += 1;
            }
            kept.push(proposal);
        }
        let mut plan_id: Option<String> = None;
        let mut undo_seq: Option<u64> = None;
        if !kept.is_empty() {
            let kept_for_map: Vec<Proposal> = kept.clone();
            let plan = ConsolidationPlan::new(
                self.scope.clone(),
                now,
                policy.clone(),
                kept,
                omitted,
            )?;
            let outcome = self.apply_plan_inner(session, &plan, "cure")?;
            let PlanOutcome::Applied {
                report,
                snapshots,
                created,
            } = outcome
            else {
                counts.refused += kept_for_map.len();
                return Ok(CureReport {
                    run_id: session.run_id.clone(),
                    window_count: window.len(),
                    actions,
                    actions_performed: counts.superseded
                        + counts.supersessions
                        + counts.invalidations_recorded,
                    counts,
                    plan_id: None,
                    undo_seq: None,
                });
            };
            let mut undo_entry = UndoEntry::new(0, &session.run_id, now_ms, UndoKind::CurePlan);
            undo_entry.plan_id = Some(plan.plan_id.to_string());
            undo_entry.snapshots = snapshots;
            undo_entry.created = created;
            let seq = undo::append(
                &session.layout,
                &self.config,
                &mut session.state,
                undo_entry,
            )?;
            for proposal in &kept_for_map {
                let rows: Vec<(CureActionRow, bool)> = match proposal {
                    Proposal::Merge(merge) => merge
                        .absorbed
                        .iter()
                        .map(ToString::to_string)
                        .filter(|id| report.superseded.iter().any(|s| s.to_string() == *id))
                        .map(|key| {
                            (
                                CureActionRow {
                                    kind: "supersede-duplicate".to_string(),
                                    key: Some(key),
                                    winner: Some(merge.keep.to_string()),
                                    superseded_by: None,
                                    verdict: None,
                                    outcome: "applied".to_string(),
                                    reason: None,
                                },
                                true,
                            )
                        })
                        .collect(),
                    Proposal::Supersede(supersede) => {
                        let merged = report
                            .superseded
                            .iter()
                            .any(|id| id == &supersede.earlier);
                        merged
                            .then(|| {
                                (
                                    CureActionRow {
                                        kind: "supersede-contradiction".to_string(),
                                        key: Some(supersede.earlier.to_string()),
                                        winner: None,
                                        superseded_by: Some(supersede.later.to_string()),
                                        verdict: Some("temporal_change".to_string()),
                                        outcome: "applied".to_string(),
                                        reason: None,
                                    },
                                    false,
                                )
                            })
                            .into_iter()
                            .collect()
                    }
                    _ => Vec::new(),
                };
                for (row, duplicate) in rows {
                    if duplicate {
                        counts.superseded += 1;
                        session.state.audit.duplicates_removed += 1;
                    } else {
                        counts.supersessions += 1;
                    }
                    session.state.counters.cure_actions += 1;
                    actions.push(row);
                }
            }
            counts.refused += report.refused.len();
            session.state.audit.important_info_lost += report.important_info_lost as u64;
            plan_id = Some(plan.plan_id.to_string());
            undo_seq = Some(seq);
        }
        let actions_performed = counts.superseded + counts.supersessions + counts.invalidations_recorded;
        Ok(CureReport {
            run_id: session.run_id.clone(),
            window_count: window.len(),
            actions,
            actions_performed,
            counts,
            plan_id,
            undo_seq,
        })
    }

    // --- reorder ----------------------------------------------------------------

    /// One bounded reorder: the retention ranking, the placement plan applied
    /// reversibly, and the consolidation promotions, all journaled.
    pub fn reorder(&self) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let (window, exhausted) = self.window(&session.state)?;
        let report = self.reorder_window(&mut session, &window, self.config.max_actions_per_run)?;
        advance_cursor(&mut session.state, &window, exhausted);
        self.finish(&session)?;
        Ok(GaiaReport::Reorder(report))
    }

    fn reorder_window(
        &self,
        session: &mut Session,
        window: &[MemoryRecord],
        actions_left: usize,
    ) -> GaiaResult<ReorderReport> {
        let now = session.now;
        let now_ms = now.millis();
        let PlacementDecision {
            entries,
            planner,
            fallback_reason,
            model_calls,
            agent,
        } = self.placement_plan(window, now_ms)?;
        let mut actions_left = actions_left;
        let mut snapshots: Vec<RecordSnapshot> = Vec::new();
        let mut report_entries: Vec<ReorderEntry> = Vec::new();
        let mut applied = 0usize;
        let mut undo_seq: Option<u64> = None;
        let ledger_start = session.state.placement_ledger_lines;

        for entry in &entries {
            if entry.action == placement::PlacementAction::Keep {
                report_entries.push(ReorderEntry {
                    id: entry.id.clone(),
                    action: entry.action.as_str().to_string(),
                    status: "no-op".to_string(),
                    reason: entry.reason.clone(),
                });
                continue;
            }
            if actions_left == 0 {
                report_entries.push(ReorderEntry {
                    id: entry.id.clone(),
                    action: entry.action.as_str().to_string(),
                    status: "not-attempted".to_string(),
                    reason: Some("max actions reached".to_string()),
                });
                continue;
            }
            match self.apply_placement(entry, now)? {
                PlacementOutcome::Applied(snapshot) => {
                    snapshots.push(*snapshot);
                    applied += 1;
                    actions_left = actions_left.saturating_sub(1);
                    session.state.counters.reorder_entries += 1;
                    let row = json!({
                        "plan_id": serde_json::Value::Null,
                        "id": entry.id.clone(),
                        "action": entry.action.as_str(),
                        "at": iso_utc(now_ms),
                    });
                    let mut line = serde_json::to_string(&row).map_err(|error| {
                        GaiaError::invalid(format!("placement ledger: {error}"))
                    })?;
                    line.push('\n');
                    self.append_ledger_line(session, &line)?;
                    session.state.placement_ledger_lines += 1;
                    let action = GaiaAction::new(now_ms, &session.run_id, "reorder", "applied")
                        .with_target(entry.id.clone())
                        .with_detail("action", json!(entry.action.as_str()));
                    self.trace(session, &action)?;
                    report_entries.push(ReorderEntry {
                        id: entry.id.clone(),
                        action: entry.action.as_str().to_string(),
                        status: "applied".to_string(),
                        reason: entry.reason.clone(),
                    });
                }
                PlacementOutcome::NoOp(reason) => report_entries.push(ReorderEntry {
                    id: entry.id.clone(),
                    action: entry.action.as_str().to_string(),
                    status: "no-op".to_string(),
                    reason: Some(reason.to_string()),
                }),
                PlacementOutcome::Refused(reason) => report_entries.push(ReorderEntry {
                    id: entry.id.clone(),
                    action: entry.action.as_str().to_string(),
                    status: "refused".to_string(),
                    reason: Some(reason.to_string()),
                }),
            }
        }

        // Consolidation promotions (episode→gist) through the consolidator.
        let policy = policy_for(&self.config);
        let mut promoted: Vec<String> = Vec::new();
        let mut created_ids: Vec<MemoryId> = Vec::new();
        let mut plan_id: Option<String> = None;
        if actions_left > 0 && self.config.placement_min_support >= 1 {
            let proposed = self.with_engine(|engine| {
                Ok::<_, GaiaError>(engine.propose(&self.scope, &self.principal as &dyn Principal)?)
            })?;
            let mut selected: Vec<Proposal> = proposed
                .proposals
                .into_iter()
                .filter(|proposal| matches!(proposal, Proposal::Promote(_) | Proposal::Summary(_)))
                .collect();
            selected.sort_by(|left, right| {
                left.rank()
                    .cmp(&right.rank())
                    .then_with(|| left.key().cmp(&right.key()))
            });
            let mut omitted = 0usize;
            let mut kept: Vec<Proposal> = Vec::new();
            let mut writes = 0usize;
            for proposal in selected {
                if proposal.is_write() {
                    if writes >= actions_left {
                        omitted += 1;
                        continue;
                    }
                    writes += 1;
                }
                kept.push(proposal);
            }
            if !kept.is_empty() {
                let plan = ConsolidationPlan::new(
                    self.scope.clone(),
                    now,
                    policy.clone(),
                    kept,
                    omitted,
                )?;
                if let PlanOutcome::Applied {
                    report,
                    snapshots: plan_snapshots,
                    created: plan_created,
                } = self.apply_plan_inner(session, &plan, "reorder")?
                {
                    snapshots.extend(plan_snapshots);
                    for id in &report.created {
                        promoted.push(id.to_string());
                        created_ids.push(id.clone());
                        actions_left = actions_left.saturating_sub(1);
                    }
                    applied += report.created.len();
                    if !report.created.is_empty() {
                        plan_id = Some(plan.plan_id.to_string());
                    }
                    created_ids.extend(plan_created);
                    created_ids.sort_by(|left, right| left.as_str().cmp(right.as_str()));
                    created_ids.dedup();
                }
            }
        }

        let ledger_end = session.state.placement_ledger_lines;
        let ledger_lines = (ledger_end - ledger_start) as usize;
        if applied > 0 || !snapshots.is_empty() {
            let mut undo_entry = UndoEntry::new(0, &session.run_id, now_ms, UndoKind::Reorder);
            undo_entry.plan_id = plan_id;
            undo_entry.snapshots = snapshots;
            undo_entry.created = created_ids;
            undo_entry.ledger_start = Some(ledger_start);
            undo_entry.ledger_end = Some(ledger_end);
            undo_seq = Some(undo::append(
                &session.layout,
                &self.config,
                &mut session.state,
                undo_entry,
            )?);
            session.state.last_reorder = Some(LastReorder {
                run_id: session.run_id.clone(),
                ledger_start,
                ledger_end,
            });
        }
        let outcome = if fallback_reason.is_some() {
            "fallback"
        } else {
            "planned"
        };
        let mut action = GaiaAction::new(now_ms, &session.run_id, "reorder", outcome)
            .with_detail("planner", json!(planner))
            .with_detail("applied", json!(applied))
            .with_detail("ledger_lines", json!(ledger_lines));
        if let Some(reason) = &fallback_reason {
            action = action.with_detail("fallback_reason", json!(reason));
        }
        self.trace(session, &action)?;
        let ranking: Vec<RankingRow> = retention::ranking(window, now_ms)
            .into_iter()
            .map(|row| RankingRow {
                id: row.id,
                score: row.score,
            })
            .collect();
        let no_op = report_entries
            .iter()
            .filter(|entry| entry.status != "applied")
            .count();
        Ok(ReorderReport {
            run_id: session.run_id.clone(),
            window_count: window.len(),
            planner,
            fallback_reason,
            model_calls,
            entries: report_entries,
            applied,
            no_op,
            ledger_lines,
            undo_seq,
            ranking,
            promoted,
            agent,
        })
    }

    fn placement_plan(
        &self,
        window: &[MemoryRecord],
        now_ms: i64,
    ) -> GaiaResult<PlacementDecision> {
        let deterministic = |planner: &str, fallback_reason: Option<String>, model_calls: usize, agent: Option<AgentSummary>| {
            PlacementDecision {
                entries: placement::deterministic_plan(
                    window,
                    self.config.retention_threshold,
                    now_ms,
                )
                .entries,
                planner: planner.to_string(),
                fallback_reason,
                model_calls,
                agent,
            }
        };
        let Some(completer) = self.completer else {
            return Ok(deterministic("deterministic", None, 0, None));
        };
        let mut agent = AgentSummary {
            configured: true,
            used: false,
            refusal: None,
            model: self.config.model.clone(),
        };
        let model_calls = 1usize;
        if self.config.local_only && !is_local_tier(completer.kind()) {
            agent.refusal = Some(format!(
                "localOnly is on and the gaia agent tier '{}' is not loopback; the deterministic \
                 planner runs instead",
                completer.kind().as_str()
            ));
            return Ok(deterministic(
                "deterministic",
                Some(FALLBACK_LOCAL_ONLY.to_string()),
                model_calls,
                Some(agent),
            ));
        }
        if !completer.is_available() {
            return Ok(deterministic(
                "deterministic",
                Some(FALLBACK_PROVIDER_ERROR.to_string()),
                model_calls,
                Some(agent),
            ));
        }
        let prompt = plan_prompt(window)?;
        let completion = match completer.complete(&CompletionRequest::new(prompt)) {
            Ok(completion) => completion,
            Err(_) => {
                return Ok(deterministic(
                    "deterministic",
                    Some(FALLBACK_PROVIDER_ERROR.to_string()),
                    model_calls,
                    Some(agent),
                ));
            }
        };
        match parse_plan(&completion.text, window) {
            Ok(plan) => {
                agent.used = true;
                Ok(PlacementDecision {
                    entries: plan.entries,
                    planner: "model".to_string(),
                    fallback_reason: None,
                    model_calls,
                    agent: Some(agent),
                })
            }
            Err(rejection) => {
                let reason = match rejection {
                    PlanRejection::Unparseable => FALLBACK_UNPARSEABLE_OUTPUT,
                    PlanRejection::Invalid => FALLBACK_INVALID_PLAN,
                };
                Ok(deterministic(
                    "deterministic",
                    Some(reason.to_string()),
                    model_calls,
                    Some(agent),
                ))
            }
        }
    }

    fn apply_placement(
        &self,
        entry: &PlacementEntry,
        now: Timestamp,
    ) -> GaiaResult<PlacementOutcome> {
        let Some(current) = self.find_record(&entry.id)? else {
            return Ok(PlacementOutcome::Refused("absent-from-store"));
        };
        if current.status != MemoryStatus::Active {
            return Ok(PlacementOutcome::Refused("record-closed"));
        }
        match entry.action {
            placement::PlacementAction::Keep => Ok(PlacementOutcome::NoOp("keep")),
            placement::PlacementAction::Archive | placement::PlacementAction::Evict => {
                if current.tags.contains(ARCHIVED_TAG) {
                    return Ok(PlacementOutcome::NoOp("already-archived"));
                }
                let mut updated = current.clone();
                updated.tags.insert(ARCHIVED_TAG.to_string());
                self.write_version(&updated, now)?;
                Ok(PlacementOutcome::Applied(Box::new(RecordSnapshot {
                    id: current.id.clone(),
                    previous: current,
                    action: JournalAction::Superseded,
                })))
            }
            placement::PlacementAction::Promote => {
                if current.tags.contains(PROMOTED_TAG) {
                    return Ok(PlacementOutcome::NoOp("already-promoted"));
                }
                let mut updated = current.clone();
                updated.tags.insert(PROMOTED_TAG.to_string());
                self.write_version(&updated, now)?;
                Ok(PlacementOutcome::Applied(Box::new(RecordSnapshot {
                    id: current.id.clone(),
                    previous: current,
                    action: JournalAction::Superseded,
                })))
            }
            placement::PlacementAction::Merge | placement::PlacementAction::Supersede => {
                let Some(target) = entry.target.clone() else {
                    return Ok(PlacementOutcome::Refused("missing-target"));
                };
                if target == entry.id {
                    return Ok(PlacementOutcome::Refused("self-target"));
                }
                let Some(target_record) = self.find_record(&target)? else {
                    return Ok(PlacementOutcome::Refused("missing-target-record"));
                };
                let mut updated = current.clone();
                if entry.action == placement::PlacementAction::Merge {
                    if !updated.references.contains(&target_record.id) {
                        updated.references.push(target_record.id.clone());
                    }
                    updated
                        .tags
                        .insert(format!("{MERGED_INTO_TAG_PREFIX}{target}"));
                } else {
                    updated.tags.insert(SUPERSEDED_TAG.to_string());
                    updated
                        .tags
                        .insert(format!("{SUPERSEDED_BY_TAG_PREFIX}{target}"));
                }
                let closing = self.close_record(&updated, now)?;
                self.put_record(&closing)?;
                Ok(PlacementOutcome::Applied(Box::new(RecordSnapshot {
                    id: current.id.clone(),
                    previous: current,
                    action: JournalAction::Superseded,
                })))
            }
        }
    }

    // --- apply_plan and revert_plan ----------------------------------------------

    fn apply_plan_inner(
        &self,
        session: &mut Session,
        plan: &ConsolidationPlan,
        op_label: &str,
    ) -> GaiaResult<PlanOutcome> {
        // Re-applying a plan that is already in the journal is a no-op: the
        // content-addressed id proves it is the same plan, so it is never
        // applied twice (and never reported as a second set of writes).
        let already_applied = self.with_engine(|engine| {
            Ok::<_, GaiaError>(engine.journal().get(&plan.plan_id).is_some())
        })?;
        if already_applied {
            return Ok(PlanOutcome::AlreadyApplied);
        }
        let report = self.with_engine(|engine| {
            Ok(engine.apply(plan, &self.principal as &dyn Principal)?)
        })?;
        let journaled = self.with_engine(|engine| {
            engine
                .journal()
                .get(&plan.plan_id)
                .cloned()
                .ok_or_else(|| GaiaError::invalid("applied plan missing from the journal"))
        })?;
        self.write_ledger(session, plan, &report)?;
        let now_ms = session.now.millis();
        for id in &report.created {
            let action = GaiaAction::new(now_ms, &session.run_id, op_label, "applied")
                .with_target(id.to_string())
                .with_detail("kind", json!("create"))
                .with_detail("plan_id", json!(plan.plan_id.to_string()));
            self.trace(session, &action)?;
        }
        for id in &report.updated {
            let action = GaiaAction::new(now_ms, &session.run_id, op_label, "applied")
                .with_target(id.to_string())
                .with_detail("kind", json!("update"))
                .with_detail("plan_id", json!(plan.plan_id.to_string()));
            self.trace(session, &action)?;
        }
        for id in &report.superseded {
            let action = GaiaAction::new(now_ms, &session.run_id, op_label, "applied")
                .with_target(id.to_string())
                .with_detail("kind", json!("supersede"))
                .with_detail("plan_id", json!(plan.plan_id.to_string()));
            self.trace(session, &action)?;
        }
        for refusal in &report.refused {
            let action = GaiaAction::new(now_ms, &session.run_id, op_label, "refused")
                .with_target(refusal.subject.clone())
                .with_detail("reason", json!(refusal.reason));
            self.trace(session, &action)?;
        }
        let snapshots = journaled
            .snapshots
            .iter()
            .map(|snapshot| RecordSnapshot {
                id: snapshot.id.clone(),
                previous: snapshot.previous.clone(),
                action: snapshot.action,
            })
            .collect();
        Ok(PlanOutcome::Applied {
            report: Box::new(report),
            snapshots,
            created: journaled.created,
        })
    }

    /// Applies a consolidation plan under the caretaker's single-flight lock and
    /// journals its exact inverse into the bounded undo journal.
    pub fn apply_plan(&self, plan: &ConsolidationPlan) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let PlanOutcome::Applied {
            report,
            snapshots,
            created,
        } = self.apply_plan_inner(&mut session, plan, "plan")?
        else {
            return Err(GaiaError::invalid(format!(
                "plan {} was already applied",
                plan.plan_id
            )));
        };
        let mut undo_entry = UndoEntry::new(0, &session.run_id, session.now.millis(), UndoKind::Plan);
        undo_entry.plan_id = Some(plan.plan_id.to_string());
        undo_entry.snapshots = snapshots;
        undo_entry.created = created;
        undo::append(
            &session.layout,
            &self.config,
            &mut session.state,
            undo_entry,
        )?;
        session.state.audit.important_info_lost += report.important_info_lost as u64;
        session.state.audit.duplicates_removed += report.superseded.len() as u64;
        self.finish(&session)?;
        Ok(GaiaReport::Plan(*report))
    }

    /// Reverts a journaled plan through the consolidator: every modified record
    /// is restored to its exact previous version and every created record is
    /// closed, never deleted.
    pub fn revert_plan(&self, plan_id: &PlanId) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let report = match self.with_engine(|engine| {
            Ok(engine.revert(plan_id, &self.principal as &dyn Principal)?)
        }) {
            Ok(report) => report,
            Err(GaiaError::Consolidation(ConsolidationError::Repository(detail))) => {
                // The consolidator replays the snapshot at the injected instant;
                // a store enforcing strictly increasing record time refuses it
                // when the injected clock did not advance. The caretaker
                // restores the same exact previous versions itself, bumping the
                // record time, so a revert is never lost to a pinned clock.
                if self
                    .undo_entries(&session)
                    .iter()
                    .any(|entry| entry.kind == UndoKind::Revert && entry.plan_id.as_deref() == Some(plan_id.as_str()))
                {
                    return Err(GaiaError::Consolidation(
                        ConsolidationError::PlanAlreadyReverted(plan_id.to_string()),
                    ));
                }
                self.durable_revert(&session, plan_id, detail)?
            }
            Err(other) => return Err(other),
        };
        let mut undo_entry = UndoEntry::new(0, &session.run_id, session.now.millis(), UndoKind::Revert);
        undo_entry.plan_id = Some(plan_id.to_string());
        undo::append(
            &session.layout,
            &self.config,
            &mut session.state,
            undo_entry,
        )?;
        let action = GaiaAction::new(session.now.millis(), &session.run_id, "revert", "applied")
            .with_detail("plan_id", json!(plan_id.to_string()))
            .with_detail("restored", json!(report.updated.len()))
            .with_detail("withdrawn", json!(report.superseded.len()));
        self.trace(&session, &action)?;
        self.finish(&session)?;
        Ok(GaiaReport::Revert(report))
    }

    fn undo_entries(&self, session: &Session) -> Vec<UndoEntry> {
        undo::entries(&session.layout)
    }

    /// Restores the exact previous versions a plan journaled, bumping the record
    /// time so the store accepts the restored versions even when the injected
    /// clock did not advance since the plan was applied.
    fn durable_revert(
        &self,
        session: &Session,
        plan_id: &PlanId,
        detail: String,
    ) -> GaiaResult<ConsolidationReport> {
        let entry = self
            .undo_entries(session)
            .into_iter()
            .rev()
            .find(|entry| {
                entry.plan_id.as_deref() == Some(plan_id.as_str())
                    && matches!(
                        entry.kind,
                        UndoKind::Plan | UndoKind::CurePlan | UndoKind::Reorder
                    )
            })
            .ok_or(GaiaError::Consolidation(ConsolidationError::Repository(
                detail,
            )))?;
        let now = session.now;
        let mut report = ConsolidationReport {
            plan_id: plan_id.clone(),
            scope: self.scope.clone(),
            applied_at: now,
            created: Vec::new(),
            updated: Vec::new(),
            superseded: Vec::new(),
            contradictions: Vec::new(),
            patterns: Vec::new(),
            summaries: Vec::new(),
            refused: Vec::new(),
            important_info_lost: 0,
            partial: false,
            failure: None,
            reverted: true,
        };
        for created_id in &entry.created {
            if let Some(current) = self.load_record(created_id)? {
                if current.status == MemoryStatus::Active {
                    let closing = self.close_record(&current, now)?;
                    self.put_record(&closing)?;
                    report.superseded.push(created_id.clone());
                }
            }
        }
        for snapshot in entry.snapshots.iter().rev() {
            let restored = self.restore_version(&snapshot.previous, now)?;
            self.put_record(&restored)?;
            report.updated.push(snapshot.id.clone());
        }
        Ok(report)
    }

    // --- purge ------------------------------------------------------------------

    /// One bounded purge: candidates move to the quarantine with an optional
    /// pre-purge backup; never irreversible by default.
    pub fn purge(&self) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let (window, exhausted) = self.window(&session.state)?;
        let report = self.purge_window(&mut session, &window, self.config.max_actions_per_run)?;
        advance_cursor(&mut session.state, &window, exhausted);
        self.finish(&session)?;
        Ok(GaiaReport::Purge(report))
    }

    fn purge_candidates(&self, window: &[MemoryRecord]) -> Vec<(String, &'static str)> {
        let now_ms = self.clock.now().millis();
        let mut candidates: BTreeMap<String, &'static str> = BTreeMap::new();
        for row in retention::archive_candidates(window, self.config.retention_threshold, now_ms) {
            candidates.insert(row.id, "retention-low");
        }
        for record in window {
            if record.tags.contains(SUPERSEDED_TAG) || record.tags.contains(ARCHIVED_TAG) {
                candidates
                    .entry(record.id.to_string())
                    .or_insert("superseded");
            }
        }
        candidates.into_iter().collect()
    }

    fn purge_window(
        &self,
        session: &mut Session,
        window: &[MemoryRecord],
        actions_left: usize,
    ) -> GaiaResult<PurgeReport> {
        let now = session.now;
        let now_ms = now.millis();
        let mut report = PurgeReport {
            run_id: session.run_id.clone(),
            window_count: window.len(),
            quarantined: Vec::new(),
            skipped: Vec::new(),
            refused: Vec::new(),
            backup: BackupReport::default(),
            counts: PurgeCounts::default(),
            undo_seq: None,
        };
        let pending = self.purge_candidates(window);
        let existing: BTreeMap<String, QuarantineEntry> = quarantine::records(&session.layout)
            .into_iter()
            .map(|stored| (stored.entry.key.clone(), stored.entry))
            .collect();
        let mut todo: Vec<(String, &'static str)> = Vec::new();
        for (key, reason) in pending {
            if existing
                .get(&key)
                .is_some_and(|entry| !entry.is_restored())
            {
                report.skipped.push(PurgeRow {
                    key,
                    reason: "already-quarantined".to_string(),
                });
                report.counts.skipped += 1;
                continue;
            }
            todo.push((key, reason));
        }
        let mut present: Vec<(String, &'static str)> = Vec::new();
        for (key, reason) in todo {
            if self.find_record(&key)?.is_some() {
                present.push((key, reason));
            } else {
                report.skipped.push(PurgeRow {
                    key,
                    reason: "absent-from-store".to_string(),
                });
                report.counts.skipped += 1;
            }
        }
        if present.is_empty() || actions_left == 0 {
            return Ok(report);
        }
        let backup = self.create_backup(session, window)?;
        report.backup = backup.clone();
        let mut actions_left = actions_left;
        for (key, reason) in present {
            if actions_left == 0 {
                report.refused.push(PurgeRow {
                    key,
                    reason: "max actions reached".to_string(),
                });
                report.counts.refused += 1;
                continue;
            }
            let Some(current) = self.find_record(&key)? else {
                report.skipped.push(PurgeRow {
                    key,
                    reason: "absent-from-store".to_string(),
                });
                report.counts.skipped += 1;
                continue;
            };
            if current.status != MemoryStatus::Active {
                report.skipped.push(PurgeRow {
                    key,
                    reason: "record-closed".to_string(),
                });
                report.counts.skipped += 1;
                continue;
            }
            let entry = QuarantineEntry {
                key: key.clone(),
                content: current.content.clone(),
                reason: reason.to_string(),
                created_at: iso_utc(now_ms),
                expires_at: iso_utc(
                    now_ms.saturating_add(
                        (self.config.quarantine_ttl_days as i64) * 86_400_000,
                    ),
                ),
                observation: Some(current.clone()),
                restored_at: None,
                undone_at: None,
                backup: backup.path.clone(),
                run_id: Some(session.run_id.clone()),
            };
            let encoded = quarantine::encoded(&entry)?;
            let mut quarantine_bytes = quarantine::bytes(&session.layout);
            let cap = self.config.max_quarantine_bytes;
            if quarantine_bytes + encoded.len() as u64 > cap {
                quarantine::prune_expired(&session.layout, now_ms)?;
                quarantine_bytes = quarantine::bytes(&session.layout);
                if quarantine_bytes + encoded.len() as u64 > cap {
                    report.refused.push(PurgeRow {
                        key,
                        reason: "quarantine cap reached".to_string(),
                    });
                    report.counts.refused += 1;
                    continue;
                }
            }
            session
                .layout
                .reserve(&self.config, encoded.len() as u64, "quarantine record")?;
            quarantine::write_entry(&session.layout, &entry)?;
            let mut quarantined = current.clone();
            let at = next_time(current.bi_temporal.record_time, now)?;
            quarantined.status = MemoryStatus::Quarantined;
            if quarantined.bi_temporal.invalidated_at.is_some() {
                quarantined.bi_temporal.record_time = at;
            } else {
                quarantined.bi_temporal = quarantined.bi_temporal.invalidate(at)?;
                quarantined.bi_temporal.record_time = at;
            }
            if at > quarantined.updated_at {
                quarantined.updated_at = at;
            }
            quarantined
                .metadata
                .insert(QUARANTINE_REASON_METADATA.to_string(), json!(reason));
            quarantined.metadata.insert(
                QUARANTINE_RUN_METADATA.to_string(),
                json!(session.run_id.clone()),
            );
            quarantined.validate()?;
            self.put_record(&quarantined)?;
            let mut undo_entry = UndoEntry::new(0, &session.run_id, now_ms, UndoKind::Purge);
            undo_entry.key = Some(key.clone());
            undo_entry.before = Some(current.clone());
            let seq = undo::append(
                &session.layout,
                &self.config,
                &mut session.state,
                undo_entry,
            )?;
            if report.undo_seq.is_none() {
                report.undo_seq = Some(seq);
            }
            let mut action = GaiaAction::new(now_ms, &session.run_id, "purge", "applied")
                .with_target(key.clone())
                .with_detail("reason", json!(reason))
                .with_detail("deleted", json!(false))
                .with_undo(seq);
            if let Some(path) = &backup.path {
                action = action.with_backup(path.clone());
            }
            self.trace(session, &action)?;
            report.quarantined.push(QuarantinedRow {
                key,
                reason: reason.to_string(),
                deleted: false,
                outcome: "applied".to_string(),
            });
            report.counts.quarantined += 1;
            session.state.counters.purged += 1;
            session.state.counters.quarantined += 1;
            session.state.audit.obsolete_retired += 1;
            actions_left = actions_left.saturating_sub(1);
        }
        Ok(report)
    }

    fn create_backup(
        &self,
        session: &mut Session,
        window: &[MemoryRecord],
    ) -> GaiaResult<BackupReport> {
        let mut info = BackupReport::default();
        session.layout.reserve(&self.config, 64 * 1024, "backup")?;
        let directory = session.layout.backups_dir();
        std::fs::create_dir_all(&directory).map_err(|error| GaiaError::io(&directory, &error))?;
        let highest_existing = std::fs::read_dir(&directory)
            .map_err(|error| GaiaError::io(&directory, &error))?
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                let digits = name.strip_prefix("store-")?.strip_suffix(".json")?;
                digits.parse::<u64>().ok()
            })
            .max()
            .unwrap_or(0);
        let seq = session.state.counters.backups.max(highest_existing) + 1;
        let name = format!("store-{seq:06}.json");
        let document = json!({
            "name": name,
            "created_at": iso_utc(session.now.millis()),
            "records": window,
        });
        let mut data = serde_json::to_vec(&document)
            .map_err(|error| GaiaError::invalid(format!("gaia backup: {error}")))?;
        data.push(b'\n');
        let path = directory.join(&name);
        session.layout.atomic_write(&path, &data)?;
        let total = session.layout.footprint().total_bytes;
        if total > self.config.max_state_bytes {
            let _ = std::fs::remove_file(&path);
            return Err(GaiaError::budget(format!(
                "gaia backup would grow the state footprint to {total} bytes past max_state_bytes \
                 {}; refusing to grow",
                self.config.max_state_bytes
            )));
        }
        session.state.counters.backups = seq;
        info.created = true;
        info.name = Some(name.clone());
        info.path = Some(format!("backups/{name}"));
        let mut backups: Vec<PathBuf> = std::fs::read_dir(&directory)
            .map_err(|error| GaiaError::io(&directory, &error))?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|candidate| {
                candidate
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("store-"))
            })
            .collect();
        backups.sort();
        let keep = self.config.max_backups;
        if backups.len() > keep {
            let prune_count = backups.len() - keep;
            for candidate in backups.drain(0..prune_count) {
                if std::fs::remove_file(&candidate).is_ok() {
                    if let Some(name) = candidate.file_name().and_then(|name| name.to_str()) {
                        info.pruned.push(name.to_string());
                    }
                }
            }
        }
        session.state.counters.backups_pruned += info.pruned.len() as u64;
        Ok(info)
    }

    // --- restore ----------------------------------------------------------------

    /// Quarantined entries (and an optional backup file) back into the store,
    /// atomically and idempotently; undo-restored records are skipped, never
    /// re-applied over the undo-restored row.
    pub fn restore(
        &self,
        keys: Option<&[String]>,
        backup_path: Option<&str>,
    ) -> GaiaResult<GaiaReport> {
        if let Some(keys) = keys {
            for key in keys {
                if key.trim().is_empty() {
                    return Err(GaiaError::invalid(format!(
                        "gaia restore needs non-empty string keys, got {key:?}"
                    )));
                }
            }
        }
        let mut session = self.begin(SessionKind::Op)?;
        let now = session.now;
        let now_ms = now.millis();
        let mut report = RestoreReport {
            run_id: session.run_id.clone(),
            restored: Vec::new(),
            already_restored: Vec::new(),
            undone: Vec::new(),
            unknown: Vec::new(),
            backup_restore: None,
        };
        let records = quarantine::records(&session.layout);
        let by_key: BTreeMap<String, StoredQuarantine> = records
            .into_iter()
            .map(|stored| (stored.entry.key.clone(), stored))
            .collect();
        let selected: Vec<(String, Option<&StoredQuarantine>)> = match keys {
            None => by_key
                .iter()
                .map(|(key, stored)| (key.clone(), Some(stored)))
                .collect(),
            Some(keys) => keys
                .iter()
                .map(|key| (key.clone(), by_key.get(key)))
                .collect(),
        };
        for (key, stored) in selected {
            let Some(stored) = stored else {
                report.unknown.push(key);
                continue;
            };
            if stored.entry.is_undone() {
                report.undone.push(key);
                continue;
            }
            if stored.entry.is_restored() {
                report.already_restored.push(key);
                continue;
            }
            let previous = match &stored.entry.observation {
                Some(observation) => observation.clone(),
                None => synthetic_record(&stored.entry, &self.scope, &self.agent)?,
            };
            let mut restored = self.restore_version(&previous, now)?;
            restored.status = MemoryStatus::Active;
            restored.validate()?;
            self.put_record(&restored)?;
            let mut entry = stored.entry.clone();
            entry.restored_at = Some(iso_utc(now_ms));
            quarantine::write_entry(&session.layout, &entry)?;
            let action = GaiaAction::new(now_ms, &session.run_id, "restore", "applied")
                .with_target(key.clone())
                .with_detail("from", json!("quarantine"));
            self.trace(&session, &action)?;
            report.restored.push(key);
            session.state.counters.restored += 1;
            session.state.audit.restores_needed += 1;
            if entry.reason == "retention-low" {
                session.state.audit.false_positives += 1;
            }
        }
        if let Some(path) = backup_path {
            let expanded = layout::expand_home(path);
            if !expanded.is_file() {
                return Err(GaiaError::invalid(format!(
                    "gaia restore needs an existing backup file at '{}'",
                    expanded.display()
                )));
            }
            let text = std::fs::read_to_string(&expanded)
                .map_err(|error| GaiaError::io(&expanded, &error))?;
            let document: serde_json::Value = serde_json::from_str(&text)
                .map_err(|error| GaiaError::invalid(format!("gaia backup file: {error}")))?;
            let records: Vec<MemoryRecord> = serde_json::from_value(
                document.get("records").cloned().unwrap_or(serde_json::Value::Null),
            )
            .map_err(|error| GaiaError::invalid(format!("gaia backup records: {error}")))?;
            let mut restored_count = 0usize;
            for previous in &records {
                let mut restored = self.restore_version(previous, now)?;
                restored.status = MemoryStatus::Active;
                restored.validate()?;
                self.put_record(&restored)?;
                restored_count += 1;
            }
            let action = GaiaAction::new(now_ms, &session.run_id, "restore", "applied")
                .with_detail("from", json!("backup"))
                .with_detail("method", json!("bundle"))
                .with_detail("restored", json!(restored_count))
                .with_backup(expanded.display().to_string());
            self.trace(&session, &action)?;
            report.backup_restore = Some(BackupRestoreReport {
                method: "bundle".to_string(),
                path: expanded.display().to_string(),
                restored: restored_count,
            });
        }
        self.finish(&session)?;
        Ok(GaiaReport::Restore(report))
    }

    // --- expire ----------------------------------------------------------------

    /// Permanently deletes ONLY expired quarantine entries, explicitly invoked.
    pub fn expire(&self) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Op)?;
        let now_ms = session.now.millis();
        let expired = quarantine::prune_expired(&session.layout, now_ms)?;
        let remaining = quarantine::records(&session.layout).len();
        session.state.counters.expired += expired.len() as u64;
        let action = GaiaAction::new(now_ms, &session.run_id, "expire", "applied")
            .with_detail("deleted", json!(expired.len()))
            .with_detail("remaining", json!(remaining));
        self.trace(&session, &action)?;
        self.finish(&session)?;
        Ok(GaiaReport::Expire(ExpireReport {
            run_id: session.run_id.clone(),
            counts: ExpireCounts {
                deleted: expired.len(),
                kept: remaining,
            },
            expired,
            remaining,
        }))
    }

    // --- undo ------------------------------------------------------------------

    /// Replays the inverse of the most recent `steps` journal entries.
    pub fn undo(&self, steps: usize) -> GaiaResult<GaiaReport> {
        let session = self.begin(SessionKind::Op)?;
        let now = session.now;
        let now_ms = now.millis();
        let mut reverted: Vec<UndoRevertedRow> = Vec::new();
        if steps > 0 {
            let entries = undo::entries(&session.layout);
            let selected: Vec<UndoEntry> = entries
                .iter()
                .rev()
                .take(steps)
                .cloned()
                .collect();
            for entry in selected {
                let mut outcome = "reverted".to_string();
                match entry.kind {
                    UndoKind::CurePlan | UndoKind::Reorder | UndoKind::Plan => {
                        for snapshot in entry.snapshots.iter().rev() {
                            let restored = self.restore_version(&snapshot.previous, now)?;
                            self.put_record(&restored)?;
                        }
                        for created_id in &entry.created {
                            if let Some(current) = self.load_record(created_id)? {
                                if current.status == MemoryStatus::Active {
                                    let closing = self.close_record(&current, now)?;
                                    self.put_record(&closing)?;
                                }
                            }
                        }
                    }
                    UndoKind::CureInvalidation => {
                        let before = entry.before_entries.clone().unwrap_or_default();
                        sidecar::save(&session.layout, &self.config, &before)?;
                    }
                    UndoKind::Purge => {
                        if let Some(before) = &entry.before {
                            let restored = self.restore_version(before, now)?;
                            self.put_record(&restored)?;
                        }
                        if let Some(key) = &entry.key {
                            for stored in quarantine::records(&session.layout) {
                                if stored.entry.key == *key {
                                    let mut updated = stored.entry.clone();
                                    updated.undone_at = Some(iso_utc(now_ms));
                                    quarantine::write_entry(&session.layout, &updated)?;
                                    break;
                                }
                            }
                        }
                    }
                    UndoKind::Revert => outcome = "skipped".to_string(),
                }
                reverted.push(UndoRevertedRow {
                    seq: entry.seq,
                    kind: entry.kind.as_str().to_string(),
                    key: entry.key.clone(),
                    outcome,
                });
            }
        }
        let action = GaiaAction::new(now_ms, &session.run_id, "undo", "applied")
            .with_detail("steps", json!(steps))
            .with_detail("reverted", json!(reverted.len()));
        self.trace(&session, &action)?;
        self.finish(&session)?;
        Ok(GaiaReport::Undo(UndoReport {
            run_id: session.run_id.clone(),
            steps,
            count: reverted.len(),
            reverted,
        }))
    }

    // --- run -------------------------------------------------------------------

    /// One bounded incremental cycle (`review` → `cure` → `reorder` → `purge`
    /// as configured) over at most `batch_size` records and
    /// `max_actions_per_run` mutating actions, advancing the durable cursor.
    pub fn run(&self) -> GaiaResult<GaiaReport> {
        let mut session = self.begin(SessionKind::Run)?;
        let now = session.now;
        let now_ms = now.millis();
        let started_at = iso_utc(now_ms);
        let (window, exhausted) = self.window(&session.state)?;
        let cursor_before = session.state.cursor.last_key.clone();
        {
            let scratch_file = session.layout.scratch_dir(&session.run_id).join("window.jsonl");
            let mut text = String::new();
            for record in &window {
                let line = serde_json::to_string(record)
                    .map_err(|error| GaiaError::invalid(format!("window scratch: {error}")))?;
                text.push_str(&line);
                text.push('\n');
            }
            session
                .layout
                .atomic_write(&scratch_file, text.as_bytes())?;
        }
        let mut actions = 0usize;
        let mut capped = false;
        let mut ops = RunOps::default();
        let mut last_run_ops: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        let configured = self.config.ops.clone();
        for op in RUN_OPS {
            if !configured.contains(&op) {
                continue;
            }
            if op != GaiaOp::Review && actions >= self.config.max_actions_per_run {
                capped = true;
                break;
            }
            let left = self.config.max_actions_per_run.saturating_sub(actions);
            match op {
                GaiaOp::Review => {
                    let report = self.review_window(&session, &window, exhausted)?;
                    last_run_ops.insert(
                        "review".to_string(),
                        json!({
                            "duplicates": report.counts.duplicates,
                            "contradictions": report.counts.contradictions,
                            "low_retention": report.counts.low_retention,
                            "metadata_gaps": report.counts.metadata_gaps,
                        }),
                    );
                    ops.review = Some(report);
                }
                GaiaOp::Cure => {
                    let report = self.cure_window(&mut session, &window, left)?;
                    actions += report.actions_performed;
                    last_run_ops.insert(
                        "cure".to_string(),
                        json!({ "actions": report.actions_performed }),
                    );
                    ops.cure = Some(report);
                }
                GaiaOp::Reorder => {
                    let report = self.reorder_window(&mut session, &window, left)?;
                    actions += report.applied;
                    last_run_ops.insert(
                        "reorder".to_string(),
                        json!({ "applied": report.applied, "planner": report.planner }),
                    );
                    ops.reorder = Some(report);
                }
                GaiaOp::Purge => {
                    let report = self.purge_window(&mut session, &window, left)?;
                    actions += report.counts.quarantined;
                    last_run_ops.insert(
                        "purge".to_string(),
                        json!({
                            "quarantined": report.counts.quarantined,
                            "refused": report.counts.refused,
                        }),
                    );
                    ops.purge = Some(report);
                }
            }
        }
        advance_cursor(&mut session.state, &window, exhausted);
        session.state.counters.runs += 1;
        let finished_at = iso_utc(now_ms);
        let footprint_bytes = session.layout.footprint().total_bytes;
        session.state.last_run = Some(LastRun {
            run_id: session.run_id.clone(),
            started_at: started_at.clone(),
            finished_at: finished_at.clone(),
            cursor_before: cursor_before.clone(),
            cursor_after: session.state.cursor.last_key.clone(),
            window_count: window.len(),
            actions,
            capped,
            ops: last_run_ops,
            footprint_bytes,
        });
        session.state.save(&session.layout, &self.config)?;
        let action = GaiaAction::new(now_ms, &session.run_id, "run", "completed")
            .with_detail("window_count", json!(window.len()))
            .with_detail("actions", json!(actions))
            .with_detail("capped", json!(capped));
        self.trace(&session, &action)?;
        let store_rows = self.active_records()?.len();
        let report = RunReport {
            run_id: session.run_id.clone(),
            started_at,
            finished_at,
            cursor_before,
            cursor_after: session.state.cursor.last_key.clone(),
            window: window_report(&window, exhausted),
            window_count: window.len(),
            ops,
            actions,
            capped,
            store_rows,
            footprint_bytes,
            agent: None,
        };
        Ok(GaiaReport::Run(report))
    }

    // --- readouts --------------------------------------------------------------

    /// The caretaker state, the lock, the caps and the observed footprint.
    pub fn status(&self) -> GaiaResult<GaiaReport> {
        let layout = self.layout();
        let state = GaiaState::load(&layout)?;
        let now_ms = self.clock.now().millis();
        let footprint = layout.footprint();
        let lock = lock::lock_status(&layout, &self.config, now_ms);
        let records = quarantine::records(&layout);
        let quarantine = QuarantineStatus {
            records: records.len(),
            expired: quarantine::expired_count(&layout, now_ms),
            bytes: quarantine::bytes(&layout),
        };
        let caps = CapsReport {
            max_state_bytes: self.config.max_state_bytes,
            max_trace_bytes: self.config.max_trace_bytes,
            trace_segments: self.config.trace_segments,
            max_quarantine_bytes: self.config.max_quarantine_bytes,
            max_backups: self.config.max_backups,
            max_undo_bytes: self.config.max_undo_bytes,
            quarantine_ttl_days: self.config.quarantine_ttl_days,
            ephemeral_ttl_seconds: self.config.ephemeral_ttl_seconds,
        };
        Ok(GaiaReport::Status(StatusReport {
            state_dir: layout.root().display().to_string(),
            exists: layout.exists(),
            gaia_enabled: self.config.gaia_enabled,
            schema_version: state.schema_version,
            cursor: state.cursor,
            last_run: state.last_run,
            counters: state.counters,
            audit: state.audit,
            lock,
            footprint,
            caps,
            quarantine,
            store_rows: self.active_records()?.len(),
        }))
    }

    /// The bounded recent trace entries, the compaction summary and the bytes.
    pub fn trace_readout(&self, limit: usize) -> GaiaResult<GaiaReport> {
        if limit == 0 {
            return Err(GaiaError::invalid(format!(
                "gaia trace limit must be a positive integer, got {limit}"
            )));
        }
        let layout = self.layout();
        let actions = trace::read_actions(&layout.trace_file());
        let entries = actions
            .into_iter()
            .rev()
            .take(limit)
            .collect::<Vec<GaiaAction>>()
            .into_iter()
            .rev()
            .collect::<Vec<GaiaAction>>();
        let (active, segments, summary_bytes) = trace::trace_bytes(&layout, &self.config);
        let summary = if layout.trace_summary_file().is_file() {
            Some(trace::load_summary(&layout))
        } else {
            None
        };
        let report = TraceReport {
            entry_count: entries.len(),
            entries,
            summary,
            bytes: TraceBytes {
                active,
                segments,
                summary: summary_bytes,
                total: active + segments + summary_bytes,
            },
            footprint_bytes: layout.footprint().total_bytes,
        };
        Ok(GaiaReport::Trace(report))
    }

    /// The bounded audit action timeline over the active file and its segments.
    pub fn timeline(&self, limit: usize) -> GaiaResult<TimelineReport> {
        if limit == 0 {
            return Err(GaiaError::invalid(format!(
                "gaia timeline limit must be a positive integer, got {limit}"
            )));
        }
        let layout = self.layout();
        let all = trace::all_actions(&layout, &self.config);
        let total_recorded = all.len();
        let entries: Vec<GaiaAction> = all
            .into_iter()
            .rev()
            .take(limit)
            .collect::<Vec<GaiaAction>>()
            .into_iter()
            .rev()
            .collect();
        Ok(TimelineReport {
            count: entries.len(),
            entries,
            total_recorded,
        })
    }

    /// The six audit metrics plus the 30-day validation metrics instrument.
    pub fn metrics(&self) -> GaiaResult<GaiaMetricsReport> {
        let layout = self.layout();
        let state = GaiaState::load(&layout)?;
        let now_ms = self.clock.now().millis();
        let mut validation = GaiaValidationMetrics::over_horizon(now_ms);
        for action in trace::all_actions(&layout, &self.config) {
            if action.ts < validation.window_start_ms || action.ts > validation.window_end_ms {
                continue;
            }
            validation.horizon_entries += 1;
            *validation.ops.entry(action.op.clone()).or_insert(0) += 1;
            *validation.outcomes.entry(action.outcome.clone()).or_insert(0) += 1;
            match (action.op.as_str(), action.outcome.as_str()) {
                ("run", "completed") => validation.runs += 1,
                ("purge", "applied") => validation.quarantined += 1,
                ("restore", "applied") if action.target.is_some() => validation.restored += 1,
                ("expire", "applied") => {
                    validation.expired += action.detail_u64("deleted").unwrap_or(0);
                }
                _ => {}
            }
            if action.outcome == "applied" {
                validation.actions += 1;
            }
            if action.outcome == "refused" {
                validation.refused += 1;
            }
            if action.outcome == "fallback" {
                validation.fallbacks += 1;
            }
        }
        Ok(GaiaMetricsReport {
            audit: state.audit,
            validation,
        })
    }
}

/// Whether a provider tier stays on the machine (the `localOnly` guard).
fn is_local_tier(kind: ProviderKind) -> bool {
    matches!(
        kind,
        ProviderKind::Deterministic | ProviderKind::LoopbackHttp | ProviderKind::LocalInProcess
    )
}

fn next_time(base: Timestamp, now: Timestamp) -> GaiaResult<Timestamp> {
    if now.millis() > base.millis() {
        Ok(now)
    } else {
        Timestamp::from_millis(base.millis() + 1).map_err(GaiaError::Domain)
    }
}

fn advance_cursor(state: &mut GaiaState, window: &[MemoryRecord], exhausted: bool) {
    let keys: Vec<String> = window.iter().map(|record| record.id.to_string()).collect();
    state.advance_cursor(&keys, exhausted);
}

fn window_report(window: &[MemoryRecord], exhausted: bool) -> WindowReport {
    WindowReport {
        from: window.first().map(|record| record.id.to_string()),
        to: window.last().map(|record| record.id.to_string()),
        count: window.len(),
        exhausted,
    }
}

fn metadata_gaps(window: &[MemoryRecord]) -> Vec<MetadataGapRow> {
    let mut gaps = Vec::new();
    for record in window {
        let mut missing = Vec::new();
        if record.tags.is_empty() {
            missing.push("tags".to_string());
        }
        if record.entities.is_empty() {
            missing.push("entities".to_string());
        }
        if record.bi_temporal.event_time.is_none() {
            missing.push("valid_from".to_string());
        }
        if record.metadata.is_empty() {
            missing.push("metadata".to_string());
        }
        if !missing.is_empty() {
            gaps.push(MetadataGapRow {
                id: record.id.to_string(),
                missing,
            });
        }
    }
    gaps
}

fn synthetic_record(
    entry: &QuarantineEntry,
    scope: &Scope,
    agent: &AgentId,
) -> GaiaResult<MemoryRecord> {
    let id = MemoryId::new(entry.key.clone())
        .map_err(|error| GaiaError::invalid(format!("quarantine key: {error}")))?;
    let created_at = Timestamp::from_millis(parse_iso(&entry.created_at).unwrap_or(0))?;
    let owner = scope.owner().cloned().unwrap_or_else(|| agent.clone());
    let body = KindBody::Semantic(
        SemanticBody::new(entry.key.clone(), entry.content.clone(), Some("quarantine".to_string()))
            .map_err(|error| GaiaError::invalid(format!("quarantine body: {error}")))?,
    );
    let source = SourceRef::new("gaia-quarantine", None, None)
        .map_err(|error| GaiaError::invalid(format!("quarantine source: {error}")))?;
    MemoryRecord::new(
        id,
        entry.content.clone(),
        rhizoma_domain::MemoryKind::Semantic,
        body,
        scope.clone(),
        owner,
        source,
        created_at,
    )
    .map_err(|error| GaiaError::invalid(format!("quarantine record: {error}")))
}

fn shell_quote(value: &str) -> String {
    if value
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || "/._-:+=".contains(character))
    {
        value.to_string()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

/// Removes the scratch directories of crashed runs whose age reached the TTL
/// (the inclusive `mtime <= cutoff` boundary the quarantine expiry uses too).
fn prune_ephemeral(layout: &GaiaLayout, config: &GaiaConfig, now_ms: i64) -> GaiaResult<()> {
    let directory = layout.ephemeral_dir();
    if !directory.is_dir() {
        return Ok(());
    }
    let cutoff = now_ms.saturating_sub((config.ephemeral_ttl_seconds as i64) * 1_000);
    let entries = std::fs::read_dir(&directory).map_err(|error| GaiaError::io(&directory, &error))?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .collect();
    paths.sort();
    for path in paths {
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let Ok(modified) = metadata.modified() else {
            continue;
        };
        let mtime_ms = modified
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
            .unwrap_or(0);
        if mtime_ms <= cutoff {
            if metadata.is_dir() {
                let _ = std::fs::remove_dir_all(&path);
            } else {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    Ok(())
}
