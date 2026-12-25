//! Focused contract tests for the Gaia caretaker (FASE 5 T3a).
//!
//! Every pin is behavioural and goes through the public interface only: the
//! operation reports, the cursor/resume contract, idempotent re-runs, the
//! single-flight lock with stale reclaim, ephemeral cleanup and TTL, trace
//! rotation/compaction, quarantine cap/TTL/restore/expire, backup retention,
//! the total-footprint budget refusal, atomic writes, the injected model hook
//! with deterministic fallback and `localOnly`, the audit timeline and the
//! six audit metrics plus the 30-day validation instrument.
//!
//! No test touches `~/.local/share/rhizoma`: every state dir lives under a
//! fresh system temp directory (`tempfile::TempDir`). The clock is injected and
//! pinned, so run ids, timestamps and retention scores are deterministic.

#![allow(clippy::too_many_lines)]

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use common::{
    FakeCompleter, StepClock, episodic_record, principal, private_scope, semantic_record, ts,
    with_importance, with_tags,
};
use rhizoma_ai::{
    CapabilityKind, Completer, Completion, CompletionRequest, ProviderError, ProviderKind,
    ProviderResult,
};
use rhizoma_consolidation::gaia::{
    ARCHIVED_TAG, FALLBACK_INVALID_PLAN, FALLBACK_LOCAL_ONLY, FALLBACK_PROVIDER_ERROR,
    FALLBACK_UNPARSEABLE_OUTPUT, GAIA_DEFAULT_SCHEDULE, GaiaAction, GaiaConfig, GaiaError,
    GaiaLayout, GaiaOp, GaiaReport, GaiaService, GaiaValidationMetrics, LockPayload,
    PlacementAction, acquire_lock, iso_utc, parse_iso, quarantine_entries, write_lock_payload,
};
use rhizoma_consolidation::{
    AgentPrincipal, ConsolidationPolicy, Consolidator, Principal, SUPERSEDED_TAG,
};
use rhizoma_domain::{
    AgentId, DomainError, DomainResult, MemoryId, MemoryRecord, MemoryRepository, MemoryStatus,
    RecordQuery, Scope, Timestamp,
};

const NOW_MS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z
const DAY_MS: i64 = 86_400_000;
const OWNER: &str = "agent:ada";

const DUP_CONTENT: &str =
    "El usuario configura el proyecto rhizoma en el servidor local de la empresa cada lunes";
const CONTRADICTION_EARLIER: &str = "el servicio usa python";
const CONTRADICTION_LATER: &str = "el servicio solo usa rust";
const SUCCESSION_EARLIER: &str = "el usuario usa python";
const SUCCESSION_LATER: &str = "el usuario ha migrado a rust";

fn days_ago(days: i64) -> i64 {
    NOW_MS - days * DAY_MS
}

fn scope() -> Scope {
    private_scope(OWNER)
}

fn agent() -> AgentId {
    common::agent(OWNER)
}

fn clock() -> StepClock {
    StepClock::new(NOW_MS)
}

fn enabled_config(state_dir: &Path) -> GaiaConfig {
    GaiaConfig::enabled_default().with_state_dir(state_dir.display().to_string())
}

fn seed() -> Vec<MemoryRecord> {
    vec![
        semantic_record("contra-a", CONTRADICTION_EARLIER, OWNER, days_ago(5)),
        semantic_record("contra-b", CONTRADICTION_LATER, OWNER, days_ago(4)),
        semantic_record("dup-a", DUP_CONTENT, OWNER, days_ago(10)),
        semantic_record("dup-b", DUP_CONTENT, OWNER, days_ago(10)),
        with_importance(
            semantic_record(
                "fresh-fact",
                "El usuario accede al repositorio principal cada manana",
                OWNER,
                days_ago(1),
            ),
            0.9,
        ),
        with_importance(
            semantic_record("gap-item", "Sin procedencia ni fecha", OWNER, days_ago(400)),
            0.0,
        ),
        semantic_record("mem-migrado", SUCCESSION_LATER, OWNER, days_ago(2)),
        semantic_record("mem-trabaja", SUCCESSION_EARLIER, OWNER, days_ago(60)),
        semantic_record(
            "old-fact",
            "El proyecto alpha se migro a la version dos del contrato",
            OWNER,
            days_ago(400),
        ),
    ]
}

// --- the structural repository used by the caretaker tests ---------------------

#[derive(Default)]
struct Store {
    records: Mutex<BTreeMap<MemoryId, MemoryRecord>>,
    ghosts: Vec<String>,
}

impl Store {
    fn new(records: &[MemoryRecord]) -> Self {
        let store = Self::default();
        for record in records {
            store.put(record).expect("seed records are valid");
        }
        store
    }

    fn with_ghosts(records: &[MemoryRecord], ghosts: &[&str]) -> Self {
        let store = Self::new(records);
        Self {
            records: store.records,
            ghosts: ghosts.iter().map(|ghost| (*ghost).to_string()).collect(),
        }
    }

    fn snapshot(&self) -> BTreeMap<MemoryId, MemoryRecord> {
        self.records.lock().expect("lock").clone()
    }

    fn record(&self, raw: &str) -> Option<MemoryRecord> {
        self.records
            .lock()
            .expect("lock")
            .get(&common::id(raw))
            .cloned()
    }

    fn active_count(&self) -> usize {
        self.records
            .lock()
            .expect("lock")
            .values()
            .filter(|record| record.status == MemoryStatus::Active)
            .count()
    }
}

impl MemoryRepository for Store {
    fn get(&self, id: &MemoryId) -> DomainResult<Option<MemoryRecord>> {
        if self.ghosts.iter().any(|ghost| ghost == id.as_str()) {
            return Ok(None);
        }
        Ok(self.records.lock().expect("lock").get(id).cloned())
    }

    fn put(&self, record: &MemoryRecord) -> DomainResult<()> {
        record.validate()?;
        let mut records = self.records.lock().expect("lock");
        if let Some(existing) = records.get(&record.id) {
            if record.bi_temporal.record_time <= existing.bi_temporal.record_time {
                return Err(DomainError::InvalidInvalidation(format!(
                    "record time {} does not advance past {} for {}",
                    record.bi_temporal.record_time.millis(),
                    existing.bi_temporal.record_time.millis(),
                    record.id
                )));
            }
        }
        records.insert(record.id.clone(), record.clone());
        Ok(())
    }

    fn delete(&self, id: &MemoryId) -> DomainResult<bool> {
        Ok(self.records.lock().expect("lock").remove(id).is_some())
    }

    fn list(&self, query: &RecordQuery) -> DomainResult<Vec<MemoryRecord>> {
        let mut records: Vec<MemoryRecord> = self
            .records
            .lock()
            .expect("lock")
            .values()
            .filter(|record| {
                (query.kinds.is_empty() || query.kinds.contains(&record.kind))
                    && query.status.is_none_or(|status| status == record.status)
                    && query
                        .agent
                        .as_ref()
                        .is_none_or(|agent| record.scope.can_read(agent))
            })
            .cloned()
            .collect();
        records.sort_by(|left, right| {
            (left.created_at.millis(), left.id.as_str())
                .cmp(&(right.created_at.millis(), right.id.as_str()))
        });
        Ok(records)
    }
}

/// A completer that claims the remote tier, for the `localOnly` pin.
struct RemoteCompleter;

impl Completer for RemoteCompleter {
    fn kind(&self) -> ProviderKind {
        ProviderKind::RemoteHttp
    }

    fn name(&self) -> String {
        "remote-test-completer".to_string()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn complete(&self, _request: &CompletionRequest) -> ProviderResult<Completion> {
        Ok(Completion {
            text: "{}".to_string(),
            finish_reason: "stop".to_string(),
        })
    }
}

/// A completer whose call fails with a transport error.
struct FailingCompleter;

impl Completer for FailingCompleter {
    fn kind(&self) -> ProviderKind {
        ProviderKind::LoopbackHttp
    }

    fn name(&self) -> String {
        "failing-test-completer".to_string()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn complete(&self, _request: &CompletionRequest) -> ProviderResult<Completion> {
        Err(ProviderError::Transport {
            capability: CapabilityKind::Complete,
            detail: "injected failure".to_string(),
        })
    }
}

// --- helpers ------------------------------------------------------------------

fn service<'a>(store: &'a Store, clock: &'a StepClock, state_dir: &Path) -> GaiaService<'a> {
    GaiaService::new(store, clock, scope(), agent(), enabled_config(state_dir))
        .expect("valid caretaker")
}

fn review_of(report: GaiaReport) -> rhizoma_consolidation::gaia::ReviewReport {
    match report {
        GaiaReport::Review(report) => report,
        other => panic!("expected a review report, got {:?}", other.op()),
    }
}

fn cure_of(report: GaiaReport) -> rhizoma_consolidation::gaia::CureReport {
    match report {
        GaiaReport::Cure(report) => report,
        other => panic!("expected a cure report, got {:?}", other.op()),
    }
}

fn reorder_of(report: GaiaReport) -> rhizoma_consolidation::gaia::ReorderReport {
    match report {
        GaiaReport::Reorder(report) => report,
        other => panic!("expected a reorder report, got {:?}", other.op()),
    }
}

fn purge_of(report: GaiaReport) -> rhizoma_consolidation::gaia::PurgeReport {
    match report {
        GaiaReport::Purge(report) => report,
        other => panic!("expected a purge report, got {:?}", other.op()),
    }
}

fn restore_of(report: GaiaReport) -> rhizoma_consolidation::gaia::RestoreReport {
    match report {
        GaiaReport::Restore(report) => report,
        other => panic!("expected a restore report, got {:?}", other.op()),
    }
}

fn expire_of(report: GaiaReport) -> rhizoma_consolidation::gaia::ExpireReport {
    match report {
        GaiaReport::Expire(report) => report,
        other => panic!("expected an expire report, got {:?}", other.op()),
    }
}

fn undo_of(report: GaiaReport) -> rhizoma_consolidation::gaia::UndoReport {
    match report {
        GaiaReport::Undo(report) => report,
        other => panic!("expected an undo report, got {:?}", other.op()),
    }
}

fn run_of(report: GaiaReport) -> rhizoma_consolidation::gaia::RunReport {
    match report {
        GaiaReport::Run(report) => report,
        other => panic!("expected a run report, got {:?}", other.op()),
    }
}

fn status_of(report: GaiaReport) -> rhizoma_consolidation::gaia::StatusReport {
    match report {
        GaiaReport::Status(report) => report,
        other => panic!("expected a status report, got {:?}", other.op()),
    }
}

fn trace_of(report: GaiaReport) -> rhizoma_consolidation::gaia::TraceReport {
    match report {
        GaiaReport::Trace(report) => report,
        other => panic!("expected a trace report, got {:?}", other.op()),
    }
}

fn state_json(state_dir: &Path) -> serde_json::Value {
    let text = std::fs::read_to_string(state_dir.join("state.json")).expect("state.json");
    serde_json::from_str(&text).expect("state.json is JSON")
}

fn trace_lines(state_dir: &Path) -> Vec<serde_json::Value> {
    let mut lines = Vec::new();
    let mut paths: Vec<_> = std::fs::read_dir(state_dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("trace") && name.ends_with(".jsonl"))
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    paths.sort();
    for path in paths {
        let text = std::fs::read_to_string(&path).expect("trace file");
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            lines.push(serde_json::from_str(line).expect("trace line is JSON"));
        }
    }
    lines
}

fn quarantine_records(state_dir: &Path) -> Vec<serde_json::Value> {
    let mut records: Vec<serde_json::Value> =
        quarantine_entries(&GaiaLayout::new(&state_dir.display().to_string()))
            .into_iter()
            .map(|stored| serde_json::to_value(stored.entry).expect("quarantine entry"))
            .collect();
    records.sort_by(|left, right| {
        left["key"]
            .as_str()
            .unwrap_or_default()
            .cmp(right["key"].as_str().unwrap_or_default())
    });
    records
}

fn assert_restored(store: &Store, expected: &[MemoryRecord]) {
    for record in expected {
        let current = store
            .record(record.id.as_str())
            .unwrap_or_else(|| panic!("record {} is missing", record.id));
        assert!(
            common::restored_matches(&current, record),
            "record {} was not restored to its previous version: {:?} != {:?}",
            record.id,
            current,
            record
        );
    }
}

fn set_mtime(path: &Path, millis: i64) -> std::io::Result<()> {
    let time = std::time::UNIX_EPOCH + Duration::from_millis(u64::try_from(millis).unwrap_or(0));
    let file = std::fs::File::open(path)?;
    file.set_modified(time)
}

fn policy() -> ConsolidationPolicy {
    ConsolidationPolicy::enabled_default()
}

fn entity_principal() -> AgentPrincipal {
    principal(OWNER)
}

fn plan_prompt_scope() -> (Scope, AgentId) {
    (scope(), agent())
}

// --- config and construction ---------------------------------------------------

#[test]
fn config_carries_the_documented_defaults() {
    let config = GaiaConfig::default();
    assert!(!config.gaia_enabled, "the caretaker is opt-in");
    assert_eq!(config.state_dir, "~/.local/share/rhizoma/gaia");
    assert!(config.store_path.ends_with("store.sqlite3"));
    assert_eq!(config.batch_size, 50);
    assert_eq!(config.max_actions_per_run, 200);
    assert!(config.max_state_bytes > 0);
    assert!(config.max_trace_bytes > 0);
    assert!(config.trace_segments > 0);
    assert!(config.max_quarantine_bytes > 0);
    assert!(config.max_backups >= 1);
    assert_eq!(
        config.ops,
        vec![GaiaOp::Review, GaiaOp::Cure, GaiaOp::Reorder, GaiaOp::Purge]
    );
    assert!(!config.local_only);
    assert!(config.model.is_none());
}

#[test]
fn config_refuses_invalid_values_loudly() {
    let cases: Vec<(&str, GaiaConfig)> = vec![
        (
            "batch_size",
            GaiaConfig {
                batch_size: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "max_actions_per_run",
            GaiaConfig {
                max_actions_per_run: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "max_state_bytes",
            GaiaConfig {
                max_state_bytes: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "max_trace_bytes",
            GaiaConfig {
                max_trace_bytes: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "trace_segments",
            GaiaConfig {
                trace_segments: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "max_quarantine_bytes",
            GaiaConfig {
                max_quarantine_bytes: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "max_undo_bytes",
            GaiaConfig {
                max_undo_bytes: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "lock_ttl_seconds",
            GaiaConfig {
                lock_ttl_seconds: 0,
                ..GaiaConfig::default()
            },
        ),
        (
            "retention_threshold",
            GaiaConfig {
                retention_threshold: 1.5,
                ..GaiaConfig::default()
            },
        ),
        (
            "retention_threshold",
            GaiaConfig {
                retention_threshold: -0.1,
                ..GaiaConfig::default()
            },
        ),
        (
            "dedup_threshold",
            GaiaConfig {
                dedup_threshold: 0.0,
                ..GaiaConfig::default()
            },
        ),
        (
            "dedup_threshold",
            GaiaConfig {
                dedup_threshold: 1.5,
                ..GaiaConfig::default()
            },
        ),
        (
            "ops",
            GaiaConfig {
                ops: vec![],
                ..GaiaConfig::default()
            },
        ),
        (
            "state_dir",
            GaiaConfig {
                state_dir: "  ".to_string(),
                ..GaiaConfig::default()
            },
        ),
        (
            "store_path",
            GaiaConfig {
                store_path: String::new(),
                ..GaiaConfig::default()
            },
        ),
    ];
    for (field, config) in cases {
        let error = config.validate().expect_err("invalid config must refuse");
        let message = error.to_string();
        assert!(
            message.contains(field),
            "refusal for {field} must name the field, got {message:?}"
        );
    }
    let error = GaiaOp::parse("bogus").expect_err("unknown op must refuse");
    let message = error.to_string();
    for known in ["review", "cure", "reorder", "purge"] {
        assert!(
            message.contains(known),
            "refusal must name {known}: {message:?}"
        );
    }
}

#[test]
fn construction_writes_nothing_until_an_operation_runs() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let _service = service(&store, &clock, &state_dir.path().join("gaia-state"));
    assert!(
        !state_dir.path().join("gaia-state").exists(),
        "constructing the caretaker must write nothing"
    );
}

#[test]
fn the_caretaker_is_opt_in_and_every_writing_operation_refuses_until_approved() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = GaiaService::new(
        &store,
        &clock,
        scope(),
        agent(),
        GaiaConfig::default().with_state_dir(path.display().to_string()),
    )
    .expect("valid caretaker");
    let before = store.snapshot();

    for outcome in [
        service.provision().map(|_| ()),
        service.review().map(|_| ()),
        service.cure().map(|_| ()),
        service.reorder().map(|_| ()),
        service.purge().map(|_| ()),
        service.restore(None, None).map(|_| ()),
        service.expire().map(|_| ()),
        service.undo(1).map(|_| ()),
        service.run().map(|_| ()),
    ] {
        let error = outcome.expect_err("the opt-in gate must refuse");
        assert!(matches!(error, GaiaError::Disabled), "got {error:?}");
        assert!(
            error.to_string().contains("gaia is not enabled"),
            "the refusal names the remedy: {error}"
        );
    }
    assert!(!path.exists(), "a refused operation writes nothing");
    assert_eq!(store.snapshot(), before, "the store is untouched");
}

// --- review --------------------------------------------------------------------

#[test]
fn review_reports_every_finding_category_and_never_mutates() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let before = store.snapshot();

    let report = review_of(service.review().expect("review"));
    assert!(!report.store_mutated);
    assert_eq!(report.window.count, 9);
    assert!(report.window.exhausted);

    let duplicates: Vec<(String, Vec<String>)> = report
        .duplicates
        .iter()
        .map(|row| (row.winner.clone(), row.suppressed.clone()))
        .collect();
    assert!(
        duplicates.contains(&("dup-a".to_string(), vec!["dup-b".to_string()])),
        "expected the duplicate group, got {duplicates:?}"
    );

    let contradictions: Vec<(String, String, String)> = report
        .contradictions
        .iter()
        .map(|row| (row.earlier.clone(), row.later.clone(), row.verdict.clone()))
        .collect();
    assert!(
        contradictions.contains(&(
            "mem-trabaja".to_string(),
            "mem-migrado".to_string(),
            "succession".to_string(),
        )),
        "expected the succession pair, got {contradictions:?}"
    );
    assert!(
        contradictions.contains(&(
            "contra-a".to_string(),
            "contra-b".to_string(),
            "contradiction".to_string(),
        )),
        "expected the contradiction pair, got {contradictions:?}"
    );

    let low: Vec<&str> = report
        .low_retention
        .iter()
        .map(|row| row.id.as_str())
        .collect();
    for expected in ["old-fact", "gap-item", "mem-trabaja"] {
        assert!(low.contains(&expected), "expected {expected} low: {low:?}");
    }

    let gaps: BTreeMap<&str, Vec<&str>> = report
        .metadata_gaps
        .iter()
        .map(|row| {
            (
                row.id.as_str(),
                row.missing.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    let gap = gaps.get("gap-item").expect("gap-item has a gap");
    for field in ["tags", "entities", "valid_from", "metadata"] {
        assert!(gap.contains(&field), "gap-item is missing {field}: {gap:?}");
    }

    assert_eq!(store.snapshot(), before, "review never mutates the store");
    assert!(!path.join("invalidations.json").exists());
    assert!(quarantine_records(&path).is_empty());
    assert!(!path.join("backups").exists());
    let state = state_json(&path);
    assert!(state["cursor"]["last_key"].is_null());
}

#[test]
fn review_is_bounded_and_resumable_across_calls() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = GaiaService::new(
        &store,
        &clock,
        scope(),
        agent(),
        enabled_config(&path).with_batch_size(5),
    )
    .expect("valid caretaker");
    let counts: Vec<usize> = (0..4)
        .map(|_| review_of(service.review().expect("review")).window.count)
        .collect();
    // 9 records in windows of 5: 5, 4 (the short window wraps the cursor), then
    // the cycle starts over: 5, 4.
    assert_eq!(counts, vec![5, 4, 5, 4]);
    let state = state_json(&path);
    assert!(
        state["cursor"]["last_key"].is_null(),
        "the short window wraps the cursor"
    );
    let again = review_of(service.review().expect("review"));
    assert_eq!(again.window.from.as_deref(), Some("contra-a"));
}

#[test]
fn review_window_starts_from_the_persisted_cursor() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = GaiaService::new(
        &store,
        &clock,
        scope(),
        agent(),
        enabled_config(&path).with_batch_size(2),
    )
    .expect("valid caretaker");
    let _ = service.review().expect("review");
    assert_eq!(
        state_json(&path)["cursor"]["last_key"].as_str(),
        Some("contra-b")
    );
    let second = review_of(service.review().expect("review"));
    assert_eq!(second.window.from.as_deref(), Some("dup-a"));
    assert_eq!(second.window.count, 2);
}

// --- cure ----------------------------------------------------------------------

#[test]
fn cure_supersedes_duplicates_and_records_invalidation() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = cure_of(service.cure().expect("cure"));

    let superseded: Vec<&str> = report
        .actions
        .iter()
        .filter(|row| row.kind == "supersede-duplicate" && row.outcome == "applied")
        .filter_map(|row| row.key.as_deref())
        .collect();
    assert_eq!(superseded, vec!["dup-b"]);
    let winner = report
        .actions
        .iter()
        .find(|row| row.kind == "supersede-duplicate" && row.outcome == "applied")
        .and_then(|row| row.winner.as_deref());
    assert_eq!(winner, Some("dup-a"));

    let dup_b = store.record("dup-b").expect("dup-b is kept");
    assert_eq!(
        dup_b.status,
        MemoryStatus::Superseded,
        "logically superseded"
    );
    assert_eq!(dup_b.content, DUP_CONTENT, "content is never rewritten");
    assert!(
        dup_b.bi_temporal.invalidated_at.is_some(),
        "the version is closed, never deleted"
    );
    let dup_a = store.record("dup-a").expect("dup-a survives");
    assert_eq!(dup_a.status, MemoryStatus::Active);

    let invalidations = std::fs::read_to_string(path.join("invalidations.json"))
        .expect("invalidation sidecar exists");
    let document: serde_json::Value = serde_json::from_str(&invalidations).expect("sidecar JSON");
    assert_eq!(document["version"], 1);
    let entries = document["invalidations"].as_array().expect("entries array");
    let by_id: BTreeMap<&str, &serde_json::Value> = entries
        .iter()
        .map(|entry| (entry["id"].as_str().unwrap_or_default(), entry))
        .collect();
    let succession = by_id.get("mem-trabaja").expect("mem-trabaja recorded");
    assert_eq!(succession["kind"], "temporal_change");
    assert_eq!(succession["superseded_by"], "mem-migrado");
    let contradiction = by_id.get("contra-a").expect("contra-a recorded");
    assert_eq!(contradiction["kind"], "contradiction");
    assert_eq!(contradiction["superseded_by"], "contra-b");

    let mem_trabaja = store.record("mem-trabaja").expect("earlier record kept");
    assert_eq!(mem_trabaja.status, MemoryStatus::Superseded);
    assert_eq!(mem_trabaja.content, SUCCESSION_EARLIER);
    assert_eq!(report.counts.superseded, 1);
    assert_eq!(report.counts.supersessions, 1);
    assert_eq!(report.counts.invalidations_recorded, 2);
    assert!(report.plan_id.is_some());
}

#[test]
fn cure_is_idempotent() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.cure().expect("cure");
    let after_first = store.snapshot();
    let undo_bytes = std::fs::read(path.join("undo.jsonl")).expect("undo journal");

    let second = cure_of(service.cure().expect("cure"));
    assert_eq!(second.actions_performed, 0);
    assert_eq!(store.snapshot(), after_first);
    assert_eq!(
        std::fs::read(path.join("undo.jsonl")).expect("undo journal"),
        undo_bytes
    );
}

#[test]
fn cure_undo_restores_the_store() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let seed_records = seed();
    let store = Store::new(&seed_records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.cure().expect("cure");
    assert_ne!(
        store.snapshot(),
        seed_records
            .iter()
            .cloned()
            .map(|r| (r.id.clone(), r))
            .collect::<BTreeMap<_, _>>()
    );

    let report = undo_of(service.undo(10).expect("undo"));
    assert!(report.count > 0);
    assert_restored(&store, &seed_records);

    let document: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path.join("invalidations.json")).expect("sidecar"),
    )
    .expect("sidecar JSON");
    assert_eq!(
        document["invalidations"].as_array().map(Vec::len),
        Some(0),
        "the sidecar pre-state is restored too"
    );
}

// --- reorder -------------------------------------------------------------------

#[test]
fn reorder_applies_the_placement_plan_and_undoes_it() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let seed_records = seed();
    let store = Store::new(&seed_records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);

    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(report.fallback_reason, None);
    assert_eq!(report.model_calls, 0);
    let actions: BTreeMap<&str, &str> = report
        .entries
        .iter()
        .map(|row| (row.id.as_str(), row.action.as_str()))
        .collect();
    assert_eq!(actions.get("old-fact"), Some(&"archive"));
    assert_eq!(actions.get("gap-item"), Some(&"archive"));
    assert_eq!(actions.get("fresh-fact"), Some(&"keep"));
    assert_eq!(report.applied, 3);
    assert!(report.ledger_lines >= 3);

    let old = store.record("old-fact").expect("record");
    assert!(old.tags.contains(ARCHIVED_TAG), "archive tag applied");
    let ledger = std::fs::read_to_string(path.join("placement_ledger.jsonl")).expect("ledger");
    assert_eq!(ledger.lines().count(), report.ledger_lines);
    let state = state_json(&path);
    assert_eq!(
        state["last_reorder"]["ledger_end"]
            .as_u64()
            .map(|value| value as usize),
        Some(report.ledger_lines)
    );

    let _ = service.undo(1).expect("undo");
    assert_restored(&store, &seed_records);
}

#[test]
fn reorder_is_idempotent() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let seed_records = seed();
    let store = Store::new(&seed_records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.reorder().expect("reorder");
    let ledger_bytes = std::fs::read(path.join("placement_ledger.jsonl")).expect("ledger");
    let after_first = store.snapshot();

    let second = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(second.applied, 0);
    assert_eq!(second.ledger_lines, 0);
    assert_eq!(
        std::fs::read(path.join("placement_ledger.jsonl")).expect("ledger"),
        ledger_bytes
    );
    assert_eq!(store.snapshot(), after_first);
}

#[test]
fn reorder_reports_the_retention_ranking() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = reorder_of(service.reorder().expect("reorder"));
    let ranking: BTreeMap<&str, f64> = report
        .ranking
        .iter()
        .map(|row| (row.id.as_str(), row.score))
        .collect();
    assert!(
        ranking["fresh-fact"] > ranking["old-fact"],
        "fresh records outrank old ones"
    );
    assert!(ranking["gap-item"] <= ranking["fresh-fact"]);
}

#[test]
fn reorder_uses_a_valid_model_plan() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let plan = serde_json::json!({
        "version": 1,
        "entries": [
            {"id": "old-fact", "action": "archive", "reason": "model-archived"},
            {"id": "gap-item", "action": "keep", "reason": "model-kept"},
        ],
    });
    let completer = FakeCompleter::Reply(plan.to_string());
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "model");
    assert_eq!(report.fallback_reason, None);
    assert_eq!(report.model_calls, 1);
    assert!(report.applied >= 1);
    let agent = report.agent.expect("agent summary");
    assert!(agent.configured);
    assert!(agent.used);
    let old = store.record("old-fact").expect("record");
    assert!(old.tags.contains(ARCHIVED_TAG));
    let gap = store.record("gap-item").expect("record");
    assert!(!gap.tags.contains(ARCHIVED_TAG), "the model kept gap-item");
}

#[test]
fn reorder_model_hook_error_falls_back_deterministically() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer = FailingCompleter;
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(
        report.fallback_reason.as_deref(),
        Some(FALLBACK_PROVIDER_ERROR)
    );
    assert_eq!(report.model_calls, 1);
}

#[test]
fn reorder_model_hook_garbage_falls_back_deterministically() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer = FakeCompleter::Reply("I am sorry, I cannot help with that.".to_string());
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(
        report.fallback_reason.as_deref(),
        Some(FALLBACK_UNPARSEABLE_OUTPUT)
    );
}

#[test]
fn reorder_model_hook_invalid_plan_falls_back() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer =
        FakeCompleter::Reply(serde_json::json!({"version": 99, "entries": []}).to_string());
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(
        report.fallback_reason.as_deref(),
        Some(FALLBACK_INVALID_PLAN)
    );
}

#[test]
fn reorder_model_hook_rejects_an_entry_outside_the_window() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer = FakeCompleter::Reply(
        serde_json::json!({
            "version": 1,
            "entries": [{"id": "not-in-window", "action": "archive"}],
        })
        .to_string(),
    );
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(
        report.fallback_reason.as_deref(),
        Some(FALLBACK_INVALID_PLAN)
    );
}

#[test]
fn local_only_refuses_a_non_loopback_hook_and_runs_deterministically() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let config = GaiaConfig {
        local_only: true,
        model: Some("declared-model".to_string()),
        ..enabled_config(&path)
    };
    let completer = RemoteCompleter;
    let service = GaiaService::new(&store, &clock, scope(), agent(), config)
        .expect("valid caretaker")
        .with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(report.fallback_reason.as_deref(), Some(FALLBACK_LOCAL_ONLY));
    let agent_summary = report.agent.expect("agent summary");
    assert!(agent_summary.configured);
    assert!(!agent_summary.used, "the refused hook never decides");
    assert_eq!(agent_summary.model.as_deref(), Some("declared-model"));
    assert!(
        agent_summary
            .refusal
            .as_deref()
            .is_some_and(|refusal| refusal.contains("localOnly")),
        "the refusal names the guard: {:?}",
        agent_summary.refusal
    );
    assert!(
        store
            .record("old-fact")
            .expect("record")
            .tags
            .contains(ARCHIVED_TAG)
    );
}

#[test]
fn reorder_placement_merge_and_supersede_close_records_never_delete() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let records = vec![
        semantic_record("alpha", "el servicio usa python", OWNER, days_ago(1)),
        semantic_record("beta", "el servicio solo usa rust", OWNER, days_ago(1)),
    ];
    let store = Store::new(&records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer = FakeCompleter::Reply(
        serde_json::json!({
            "version": 1,
            "entries": [
                {"id": "alpha", "action": "supersede", "target": "beta", "reason": "corrected"},
                {"id": "beta", "action": "merge", "target": "alpha", "reason": "fused"},
            ],
        })
        .to_string(),
    );
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "model");
    assert_eq!(
        report
            .entries
            .iter()
            .map(|entry| (entry.id.as_str(), entry.status.as_str()))
            .collect::<Vec<_>>(),
        vec![("alpha", "applied"), ("beta", "applied")]
    );
    let alpha = store.record("alpha").expect("alpha kept");
    assert_eq!(alpha.status, MemoryStatus::Superseded);
    assert!(alpha.tags.contains(SUPERSEDED_TAG));
    assert!(alpha.tags.contains("superseded-by:beta"));
    let beta = store.record("beta").expect("beta kept");
    assert_eq!(beta.status, MemoryStatus::Superseded);
    assert!(beta.references.contains(&common::id("alpha")));
    assert_eq!(store.snapshot().len(), 2, "nothing was deleted");
    let _ = service.undo(1).expect("undo");
    assert_restored(&store, &records);
}

#[test]
fn reorder_refuses_merge_without_a_target_and_keeps_the_record() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let records = vec![semantic_record(
        "alpha",
        "el servicio usa python",
        OWNER,
        days_ago(1),
    )];
    let store = Store::new(&records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer = FakeCompleter::Reply(
        serde_json::json!({
            "version": 1,
            "entries": [{"id": "alpha", "action": "merge", "target": "alpha"}],
        })
        .to_string(),
    );
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(report.planner, "deterministic");
    assert_eq!(
        report.fallback_reason.as_deref(),
        Some(FALLBACK_INVALID_PLAN),
        "a self-target is refused by the placement contract"
    );
    assert_restored(&store, &records);
}

// --- purge ---------------------------------------------------------------------

#[test]
fn purge_quarantines_candidates_and_marks_without_delete() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = purge_of(service.purge().expect("purge"));

    let quarantined: Vec<&str> = report
        .quarantined
        .iter()
        .map(|row| row.key.as_str())
        .collect();
    assert_eq!(quarantined, vec!["gap-item", "mem-trabaja", "old-fact"]);
    assert!(report.quarantined.iter().all(|row| !row.deleted));
    assert!(report.backup.created);

    let records = quarantine_records(&path);
    assert_eq!(records.len(), 3);
    for record in &records {
        for field in ["key", "content", "reason", "created_at", "expires_at"] {
            assert!(
                record.get(field).is_some(),
                "quarantine record carries {field}: {record}"
            );
        }
        assert_eq!(record["created_at"], iso_utc(NOW_MS));
        assert_eq!(
            parse_iso(record["expires_at"].as_str().expect("expires_at")),
            Some(NOW_MS + 90 * DAY_MS)
        );
        assert!(!record["content"].as_str().unwrap_or_default().is_empty());
    }
    let old_fact = records
        .iter()
        .find(|record| record["key"] == "old-fact")
        .expect("old-fact quarantined");
    assert_eq!(
        old_fact["content"],
        store.record("old-fact").expect("record").content
    );

    let quarantined_row = store.record("old-fact").expect("row kept");
    assert_eq!(
        quarantined_row.status,
        MemoryStatus::Quarantined,
        "logical quarantine, never a delete"
    );
    let backup_path = path.join(report.backup.path.clone().expect("backup path"));
    assert!(backup_path.is_file(), "the pre-purge backup exists");
    let state = state_json(&path);
    assert_eq!(state["counters"]["quarantined"], 3);
    assert_eq!(state["counters"]["backups"], 1);
}

#[test]
fn purge_skips_the_backup_when_no_candidate_survives() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::with_ghosts(&seed(), &["gap-item", "mem-trabaja", "old-fact"]);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = purge_of(service.purge().expect("purge"));
    assert_eq!(report.counts.quarantined, 0);
    let skipped: Vec<&str> = report.skipped.iter().map(|row| row.key.as_str()).collect();
    assert_eq!(skipped, vec!["gap-item", "mem-trabaja", "old-fact"]);
    assert!(
        report
            .skipped
            .iter()
            .all(|row| row.reason == "absent-from-store")
    );
    assert!(!report.backup.created, "no wasted pre-purge backup");
    assert!(!path.join("backups").exists());
    assert!(quarantine_records(&path).is_empty());
}

#[test]
fn purge_still_backs_up_when_a_candidate_is_real() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::with_ghosts(&seed(), &["gap-item"]);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = purge_of(service.purge().expect("purge"));
    assert!(report.backup.created);
    let quarantined: Vec<&str> = report
        .quarantined
        .iter()
        .map(|row| row.key.as_str())
        .collect();
    assert_eq!(quarantined, vec!["mem-trabaja", "old-fact"]);
    let skipped: Vec<&str> = report.skipped.iter().map(|row| row.key.as_str()).collect();
    assert_eq!(skipped, vec!["gap-item"]);
}

#[test]
fn purge_refuses_to_grow_past_the_quarantine_cap() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let config = GaiaConfig {
        max_quarantine_bytes: 120,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    let report = purge_of(service.purge().expect("purge"));
    let total: u64 = quarantine_records(&path)
        .iter()
        .map(|record| {
            serde_json::to_vec(record)
                .map(|bytes| bytes.len() as u64)
                .unwrap_or(0)
        })
        .sum();
    assert!(total <= 120, "the quarantine never grows past its cap");
    assert!(!report.refused.is_empty(), "the refusal is loud");
    assert!(
        report
            .refused
            .iter()
            .all(|row| row.reason == "quarantine cap reached")
    );
    assert!(
        report
            .refused
            .iter()
            .all(|row| ["gap-item", "mem-trabaja", "old-fact"].contains(&row.key.as_str()))
    );
}

#[test]
fn expire_deletes_only_expired_quarantine_entries() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.purge().expect("purge");
    assert_eq!(quarantine_records(&path).len(), 3);

    // Hand-age exactly one record: the others stay fresh.
    let layout = GaiaLayout::new(&path.display().to_string());
    let record_path = layout.quarantine_path("old-fact");
    let mut record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&record_path).expect("record"))
            .expect("json");
    record["expires_at"] = serde_json::json!(iso_utc(NOW_MS - 30 * DAY_MS));
    std::fs::write(&record_path, serde_json::to_vec(&record).expect("json")).expect("write");

    let report = expire_of(service.expire().expect("expire"));
    assert_eq!(report.expired, vec!["old-fact"]);
    assert_eq!(report.remaining, 2);
    let remaining = quarantine_records(&path);
    assert_eq!(remaining.len(), 2);
    assert!(remaining.iter().all(|entry| entry["key"] != "old-fact"));
}

#[test]
fn expire_on_an_empty_quarantine_is_a_noop() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = expire_of(service.expire().expect("expire"));
    assert!(report.expired.is_empty());
    assert_eq!(report.remaining, 0);
    assert_eq!(report.counts.deleted, 0);
}

#[test]
fn backup_retention_keeps_only_the_newest() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let backups = path.join("backups");
    std::fs::create_dir_all(&backups).expect("backups dir");
    for index in 1..=5 {
        std::fs::write(backups.join(format!("store-{index:06}.json")), "stale")
            .expect("stale backup");
    }
    let config = GaiaConfig {
        max_backups: 2,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    let report = purge_of(service.purge().expect("purge"));
    let mut kept: Vec<String> = std::fs::read_dir(&backups)
        .expect("backups dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    kept.sort();
    assert_eq!(kept.len(), 2, "the retention cap keeps only the newest");
    assert_eq!(
        kept,
        vec![
            "store-000005.json".to_string(),
            "store-000006.json".to_string()
        ]
    );
    assert_eq!(
        report.backup.path,
        Some("backups/store-000006.json".to_string())
    );
    assert_eq!(report.backup.pruned.len(), 4);
}

// --- restore -------------------------------------------------------------------

#[test]
fn restore_is_atomic_idempotent_and_reports_unknown_keys() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.purge().expect("purge");
    assert_eq!(
        store.record("old-fact").expect("row").status,
        MemoryStatus::Quarantined
    );

    let restore = restore_of(
        service
            .restore(Some(&["old-fact".to_string()]), None)
            .expect("restore"),
    );
    assert_eq!(restore.restored, vec!["old-fact"]);
    let restored = store.record("old-fact").expect("row is back");
    assert_eq!(restored.status, MemoryStatus::Active);
    assert_eq!(
        restored.content,
        seed()
            .iter()
            .find(|record| record.id.as_str() == "old-fact")
            .expect("seed record")
            .content
    );
    let records = quarantine_records(&path);
    assert!(
        records
            .iter()
            .find(|entry| entry["key"] == "old-fact")
            .expect("entry")["restored_at"]
            .is_string()
    );

    let again = restore_of(
        service
            .restore(Some(&["old-fact".to_string()]), None)
            .expect("restore"),
    );
    assert!(again.restored.is_empty());
    assert_eq!(again.already_restored, vec!["old-fact"]);

    let unknown = restore_of(
        service
            .restore(Some(&["not-here".to_string()]), None)
            .expect("restore"),
    );
    assert_eq!(unknown.unknown, vec!["not-here"]);
    assert!(unknown.restored.is_empty());

    let everything = restore_of(service.restore(None, None).expect("restore"));
    assert_eq!(everything.restored, vec!["gap-item", "mem-trabaja"]);
    assert_eq!(everything.already_restored, vec!["old-fact"]);
}

#[test]
fn restore_refuses_empty_keys_and_a_missing_backup_file() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let error = service
        .restore(Some(&["  ".to_string()]), None)
        .expect_err("empty keys refuse");
    assert!(
        error.to_string().contains("non-empty string keys"),
        "{error}"
    );
    let error = service
        .restore(None, Some("/definitely/not/here/backup.json"))
        .expect_err("missing backup refuses");
    assert!(
        error.to_string().contains("existing backup file"),
        "{error}"
    );
}

#[test]
fn restore_from_a_backup_path_writes_the_snapshot_back() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = purge_of(service.purge().expect("purge"));
    let backup = path.join(report.backup.path.expect("backup path"));
    // Move every quarantined row far enough that a restore has to bump record time.
    let payload = std::fs::read_to_string(&backup).expect("backup file");
    let scratch = tempfile::tempdir().expect("temp dir");
    let manual = scratch.path().join("manual-backup.json");
    std::fs::write(&manual, payload).expect("copy backup");

    let restore = restore_of(
        service
            .restore(None, Some(&manual.display().to_string()))
            .expect("restore"),
    );
    let backup_restore = restore.backup_restore.expect("backup restore report");
    assert_eq!(backup_restore.method, "bundle");
    assert_eq!(backup_restore.restored, 9);
    assert_eq!(store.active_count(), 9, "every row is active again");
}

#[test]
fn restore_is_byte_identical_for_every_field() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let rich = with_tags(
        with_importance(
            semantic_record(
                "rich-old",
                "Memoria antigua con metadatos completos y fuente propia",
                OWNER,
                days_ago(400),
            ),
            0.73,
        ),
        &["cluster-x", "archivo"],
    );
    let store = Store::new(std::slice::from_ref(&rich));
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = purge_of(service.purge().expect("purge"));
    assert_eq!(
        report
            .quarantined
            .iter()
            .map(|row| row.key.as_str())
            .collect::<Vec<_>>(),
        vec!["rich-old"]
    );

    let restore = restore_of(
        service
            .restore(Some(&["rich-old".to_string()]), None)
            .expect("restore"),
    );
    assert_eq!(restore.restored, vec!["rich-old"]);
    let restored = store.record("rich-old").expect("row is back");
    assert!(common::restored_matches(&restored, &rich));
    assert_eq!(restored.tags, rich.tags);
    assert!((restored.importance - 0.73).abs() < 1e-9);
}

// --- run cycle -----------------------------------------------------------------

#[test]
fn run_advances_the_cursor_and_covers_everything_poco_a_poco() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = GaiaService::new(
        &store,
        &clock,
        scope(),
        agent(),
        enabled_config(&path).with_batch_size(5),
    )
    .expect("caretaker");
    let first = run_of(service.run().expect("run"));
    let second = run_of(service.run().expect("run"));
    assert_eq!((first.window.count, second.window.count), (5, 4));
    assert!(second.window.exhausted);
    let state = state_json(&path);
    assert!(state["cursor"]["last_key"].is_null());
    assert_eq!(state["counters"]["runs"], 2);

    let third = run_of(service.run().expect("run"));
    assert_eq!(third.window.from.as_deref(), Some("contra-a"));

    let lines = trace_lines(&path);
    assert!(!lines.is_empty());
    for line in &lines {
        assert!(
            line.get("content").is_none(),
            "trace records never carry content: {line}"
        );
        for field in ["ts", "run_id", "op", "target", "outcome"] {
            assert!(
                line.get(field).is_some(),
                "trace record carries {field}: {line}"
            );
        }
        let encoded = serde_json::to_string(line).expect("encode");
        for content in [DUP_CONTENT, CONTRADICTION_EARLIER, SUCCESSION_LATER] {
            assert!(
                !encoded.contains(content),
                "trace records never copy memory content"
            );
        }
    }
}

#[test]
fn run_honours_max_actions_per_run_and_continues() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = GaiaService::new(
        &store,
        &clock,
        scope(),
        agent(),
        enabled_config(&path)
            .with_batch_size(5)
            .with_max_actions_per_run(1),
    )
    .expect("caretaker");
    let first = run_of(service.run().expect("run"));
    assert!(first.actions <= 1);
    assert!(first.capped, "the action cap stops the cycle loudly");
    let second = run_of(service.run().expect("run"));
    assert!(second.window_count > 0 || second.actions == 0);
    let state = state_json(&path);
    assert_eq!(state["counters"]["runs"], 2);
    assert!(first.ops.review.is_some(), "review always runs");
}

#[test]
fn run_respects_the_configured_op_subset() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let config = enabled_config(&path).with_ops(vec![GaiaOp::Review]);
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    let report = run_of(service.run().expect("run"));
    assert!(report.ops.review.is_some());
    assert!(report.ops.cure.is_none());
    assert!(report.ops.reorder.is_none());
    assert!(report.ops.purge.is_none());
    assert!(quarantine_records(&path).is_empty());
    assert!(!path.join("invalidations.json").exists());
    assert_eq!(store.active_count(), 9, "the store was only read");
}

#[test]
fn run_releases_the_lock_and_cleans_the_scratch() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.run().expect("run");
    assert!(!path.join("run.lock").exists(), "the lock is released");
    let ephemeral = path.join("ephemeral");
    let leftovers = std::fs::read_dir(&ephemeral)
        .map(|entries| entries.filter_map(|entry| entry.ok()).count())
        .unwrap_or(0);
    assert_eq!(leftovers, 0, "the per-run scratch is cleaned");
}

// --- the single-flight lock -----------------------------------------------------

fn write_lock(state_dir: &Path, payload: &LockPayload) {
    write_lock_payload(&state_dir.join("run.lock"), payload).expect("write lock payload");
}

#[test]
fn run_refuses_while_a_live_lock_is_held() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    write_lock(
        &path,
        &LockPayload {
            pid: std::process::id(),
            started_at: NOW_MS,
            ttl: 300,
        },
    );
    let service = service(&store, &clock, &path);
    let error = service.run().expect_err("a live lock refuses");
    assert!(matches!(error, GaiaError::Lock(_)), "got {error:?}");
    assert!(error.to_string().contains("lock"), "{error}");
}

#[test]
fn run_reclaims_a_ttl_expired_lock() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    write_lock(
        &path,
        &LockPayload {
            pid: std::process::id(),
            started_at: NOW_MS - 10_000_000,
            ttl: 60,
        },
    );
    let service = service(&store, &clock, &path);
    let report = run_of(service.run().expect("run reclaims the stale lock"));
    assert_eq!(report.window.count, 9);
    assert!(!path.join("run.lock").exists());
}

#[test]
fn run_reclaims_a_dead_pid_lock() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let mut child = std::process::Command::new("true")
        .spawn()
        .expect("spawn a short-lived process");
    let dead_pid = child.id();
    let _ = child.wait();
    write_lock(
        &path,
        &LockPayload {
            pid: dead_pid,
            started_at: NOW_MS,
            ttl: 300,
        },
    );
    let service = service(&store, &clock, &path);
    let report = run_of(service.run().expect("run reclaims the dead pid lock"));
    assert_eq!(report.window.count, 9);
}

#[test]
fn run_reclaims_a_corrupt_lock() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    std::fs::create_dir_all(&path).expect("state dir");
    std::fs::write(path.join("run.lock"), "not json at all").expect("corrupt lock");
    let service = service(&store, &clock, &path);
    let report = run_of(service.run().expect("run reclaims the corrupt lock"));
    assert_eq!(report.window.count, 9);
}

#[test]
fn a_foreign_live_lock_is_never_replaced_or_released() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn a sleeping process");
    write_lock(
        &path,
        &LockPayload {
            pid: child.id(),
            started_at: NOW_MS,
            ttl: 300,
        },
    );
    let held = std::fs::read(path.join("run.lock")).expect("lock bytes");
    let service = service(&store, &clock, &path);
    let error = service.run().expect_err("a foreign live lock refuses");
    assert!(matches!(error, GaiaError::Lock(_)), "got {error:?}");
    assert_eq!(
        std::fs::read(path.join("run.lock")).expect("lock bytes"),
        held,
        "the foreign lock survives untouched"
    );
    let status = status_of(service.status().expect("status"));
    assert!(status.lock.held);
    assert!(!status.lock.stale);
    assert_eq!(status.lock.pid, Some(child.id()));
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(path.join("run.lock"));
}

#[test]
fn releasing_a_lock_never_removes_one_it_does_not_own() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let path = state_dir.path().join("gaia-state");
    let layout = GaiaLayout::new(&path.display().to_string());
    let config = enabled_config(&path);
    let token = acquire_lock(&layout, &config, NOW_MS).expect("acquire");
    write_lock(
        &path,
        &LockPayload {
            pid: 999_999,
            started_at: NOW_MS,
            ttl: 300,
        },
    );
    drop(token);
    let payload: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path.join("run.lock")).expect("lock survives"),
    )
    .expect("lock JSON");
    assert_eq!(payload["pid"], 999_999);
}

#[test]
fn the_lock_is_created_exclusively_with_mode_0600() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let path = state_dir.path().join("gaia-state");
    let layout = GaiaLayout::new(&path.display().to_string());
    let config = enabled_config(&path);
    let token = acquire_lock(&layout, &config, NOW_MS).expect("acquire");
    let payload: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path.join("run.lock")).expect("lock payload"),
    )
    .expect("lock JSON");
    assert_eq!(payload["pid"], std::process::id());
    assert_eq!(payload["ttl"], 300);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(path.join("run.lock"))
            .expect("lock metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "the lock file is owner-only");
    }
    // A second acquire while the first holds wins nothing.
    let rival = acquire_lock(&layout, &config, NOW_MS).expect_err("second acquire refuses");
    assert!(matches!(rival, GaiaError::Lock(_)), "got {rival:?}");
    drop(token);
    assert!(!path.join("run.lock").exists());
}

#[test]
fn concurrent_acquires_cannot_both_win_the_lock() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let path = state_dir.path().join("gaia-state");
    let layout = GaiaLayout::new(&path.display().to_string());
    let config = enabled_config(&path);
    let winners = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let layout = layout.clone();
        let config = config.clone();
        let barrier = Arc::clone(&barrier);
        let winners = Arc::clone(&winners);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            if let Ok(token) = acquire_lock(&layout, &config, NOW_MS) {
                winners.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(50));
                drop(token);
            }
        }));
    }
    for handle in handles {
        handle.join().expect("threads join");
    }
    assert_eq!(winners.load(Ordering::SeqCst), 1, "exactly one run wins");
}

#[test]
fn concurrent_reclaims_of_a_stale_lock_cannot_both_win() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let path = state_dir.path().join("gaia-state");
    let layout = GaiaLayout::new(&path.display().to_string());
    let config = enabled_config(&path);
    for round in 0..128 {
        write_lock(
            &path,
            &LockPayload {
                pid: 999_999,
                started_at: NOW_MS,
                ttl: 300,
            },
        );
        let winners = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(8));
        let attempted = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let layout = layout.clone();
            let config = config.clone();
            let start = Arc::clone(&start);
            let attempted = Arc::clone(&attempted);
            let winners = Arc::clone(&winners);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let token = acquire_lock(&layout, &config, NOW_MS).ok();
                // The winner keeps the lock until every contender has tried,
                // so a later acquire can never be a legitimate sequential win.
                attempted.wait();
                if token.is_some() {
                    winners.fetch_add(1, Ordering::SeqCst);
                }
                drop(token);
            }));
        }
        for handle in handles {
            handle.join().expect("threads join");
        }
        assert_eq!(
            winners.load(Ordering::SeqCst),
            1,
            "round {round}: exactly one run wins the stale lock reclaim"
        );
    }
}

// --- ephemeral scratch ------------------------------------------------------------

#[test]
fn ephemeral_scratch_of_a_crashed_run_is_ttl_pruned() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let scratch = path.join("ephemeral").join("run-000099");
    std::fs::create_dir_all(&scratch).expect("scratch dir");
    let file = scratch.join("window.jsonl");
    std::fs::write(&file, "stale scratch\n").expect("scratch file");
    let old = NOW_MS - 3_600_000;
    set_mtime(&file, old).expect("file mtime");
    set_mtime(&scratch, old).expect("dir mtime");

    let config = GaiaConfig {
        ephemeral_ttl_seconds: 60,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    let _ = service.run().expect("run");
    assert!(!scratch.exists(), "the crashed run's scratch is pruned");
}

#[test]
fn the_ephemeral_ttl_boundary_is_pinned_at_the_cutoff() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let root = path.join("ephemeral");
    let at_cutoff = root.join("run-at-cutoff");
    let younger = root.join("run-younger");
    for scratch in [&at_cutoff, &younger] {
        std::fs::create_dir_all(scratch).expect("scratch dir");
        std::fs::write(scratch.join("window.jsonl"), "stale scratch\n").expect("scratch file");
    }
    let cutoff = NOW_MS - 60_000;
    set_mtime(&at_cutoff, cutoff).expect("cutoff mtime");
    set_mtime(&younger, cutoff + 1).expect("younger mtime");

    let config = GaiaConfig {
        ephemeral_ttl_seconds: 60,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    let _ = service.run().expect("run");
    assert!(!at_cutoff.exists(), "age exactly at the TTL is expired");
    assert!(younger.exists(), "younger than the cutoff survives");
}

// --- trace rotation, compaction and caps -----------------------------------------

#[test]
fn trace_rotates_and_compacts_within_its_caps() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let config = GaiaConfig {
        max_trace_bytes: 1536,
        trace_segments: 2,
        batch_size: 3,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    for _ in 0..6 {
        let _ = service.run().expect("run");
        let total: u64 = std::fs::read_dir(&path)
            .expect("state dir")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|candidate| {
                candidate
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("trace") && name.ends_with(".jsonl"))
            })
            .filter_map(|candidate| std::fs::metadata(candidate).ok())
            .map(|metadata| metadata.len())
            .sum();
        assert!(
            total <= 1536,
            "the trace never grows past max_trace_bytes: {total}"
        );
    }
    let segments: Vec<_> = std::fs::read_dir(&path)
        .expect("state dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            name != "trace.jsonl" && name.starts_with("trace.") && name.ends_with(".jsonl")
        })
        .collect();
    assert!(
        !segments.is_empty(),
        "rotation produced at least one segment"
    );
    assert!(segments.len() <= 2, "never more segments than configured");
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path.join("trace-summary.json")).expect("summary exists"),
    )
    .expect("summary JSON");
    assert!(summary["records"].as_u64().unwrap_or(0) > 0);
    assert!(
        summary["ops"]
            .as_object()
            .is_some_and(|ops| !ops.is_empty())
    );
    let encoded = serde_json::to_string(&summary).expect("encode");
    for content in [DUP_CONTENT, CONTRADICTION_LATER, SUCCESSION_LATER] {
        assert!(
            !encoded.contains(content),
            "the summary never copies memory content"
        );
    }
    for line in trace_lines(&path) {
        assert!(line.get("content").is_none());
    }
}

#[test]
fn trace_readout_is_bounded_and_reports_bytes() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.run().expect("run");
    let report = trace_of(service.trace_readout(2).expect("trace"));
    assert!(report.entries.len() <= 2);
    assert_eq!(report.entry_count, report.entries.len());
    assert!(report.bytes.total > 0);
    assert!(report.bytes.active > 0);
    assert!(report.footprint_bytes > 0);
    let error = service.trace_readout(0).expect_err("zero limit refuses");
    assert!(error.to_string().contains("positive integer"), "{error}");
}

// --- footprint caps ---------------------------------------------------------------

#[test]
fn the_state_footprint_stays_within_caps_across_many_runs() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let config = GaiaConfig {
        batch_size: 3,
        max_state_bytes: 512 * 1024,
        max_trace_bytes: 32 * 1024,
        max_quarantine_bytes: 32 * 1024,
        max_undo_bytes: 16 * 1024,
        max_backups: 3,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    for _ in 0..10 {
        let _ = service.run().expect("run");
        let status = status_of(service.status().expect("status"));
        assert!(status.footprint.total_bytes <= 512 * 1024);
        assert!(
            status.footprint.area("trace") <= 32 * 1024 + 32 * 1024 / 8,
            "the bounded trace stays within its cap plus the bounded summary"
        );
        assert!(status.quarantine.bytes <= 32 * 1024);
        let backups = std::fs::read_dir(path.join("backups"))
            .map(|entries| entries.filter_map(|entry| entry.ok()).count())
            .unwrap_or(0);
        assert!(backups <= 3, "the backup retention cap holds");
        let undo = path.join("undo.jsonl");
        if undo.is_file() {
            assert!(
                std::fs::metadata(&undo).expect("undo metadata").len() <= 16 * 1024,
                "the undo journal stays bounded"
            );
        }
    }
}

#[test]
fn budget_refusal_reports_the_observed_footprint() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let config = GaiaConfig {
        max_state_bytes: 1200,
        ..enabled_config(&path)
    };
    let mut service =
        GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    let error = service.run().expect_err("the disk budget refuses loudly");
    let message = error.to_string();
    assert!(message.contains("max_state_bytes"), "{message}");
    assert!(
        message.contains("bytes"),
        "the refusal reports the observed footprint: {message}"
    );
    let status = status_of(service.status().expect("status"));
    assert!(status.footprint.total_bytes <= 1200);
    assert!(
        !path.join("run.lock").exists(),
        "the refused run released its lock"
    );

    service
        .set_config(GaiaConfig {
            max_state_bytes: 512 * 1024,
            ..enabled_config(&path)
        })
        .expect("room again");
    let report = run_of(service.run().expect("the same run succeeds with room"));
    assert_eq!(report.window.count, 9);
}

#[test]
fn the_undo_journal_stays_bounded() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let mut records = Vec::new();
    for index in 0..6 {
        let content = format!("Memoria duplicada numero {index} del contrato interno");
        records.push(semantic_record(
            &format!("pair-{index}-a"),
            &content,
            OWNER,
            days_ago(5),
        ));
        records.push(semantic_record(
            &format!("pair-{index}-b"),
            &content,
            OWNER,
            days_ago(5),
        ));
    }
    let store = Store::new(&records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    // Six windows of two records: each duplicate pair is cured in its own window,
    // so six undo entries accumulate and the oldest must be dropped.
    let config = GaiaConfig {
        batch_size: 2,
        max_undo_bytes: 4 * 1024,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    for _ in 0..7 {
        let _ = service.cure().expect("cure");
    }
    let undo = path.join("undo.jsonl");
    let size = std::fs::metadata(&undo).expect("undo journal").len();
    assert!(size <= 4 * 1024, "the undo journal stays bounded: {size}");
    let state = state_json(&path);
    assert!(
        state["counters"]["undo_dropped"].as_u64().unwrap_or(0) >= 1,
        "the oldest entries were dropped: {state}"
    );
    // The most recent action is still reversible.
    let _ = service.undo(1).expect("undo");
    let latest = store.record("pair-5-b").expect("record");
    assert!(
        !latest.tags.contains(SUPERSEDED_TAG),
        "the latest supersession was reverted"
    );
}

#[test]
fn atomic_writes_leave_no_temp_debris() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.cure().expect("cure");
    let _ = service.reorder().expect("reorder");
    let _ = service.purge().expect("purge");
    let _ = service.run().expect("run");
    let mut stack = vec![path.clone()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(&directory)
            .expect("dir")
            .filter_map(|e| e.ok())
        {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(!name.ends_with(".tmp"), "temp debris left behind: {name}");
            assert!(!name.starts_with('.'), "hidden temp file left: {name}");
            if entry.path().is_dir() {
                stack.push(entry.path());
            }
        }
    }
}

// --- determinism ------------------------------------------------------------------

#[test]
fn two_fresh_services_on_equal_input_produce_equal_state() {
    let workspace = tempfile::tempdir().expect("temp dir");
    let mut states = Vec::new();
    for name in ["one", "two"] {
        let state_dir = workspace.path().join(name);
        let store = Store::new(&seed());
        let clock = StepClock::new(NOW_MS);
        let service = service(&store, &clock, &state_dir);
        let _ = service.run().expect("run");
        states.push(state_dir);
    }
    for artifact in [
        "state.json",
        "trace.jsonl",
        "invalidations.json",
        "undo.jsonl",
    ] {
        let first = states[0].join(artifact);
        let second = states[1].join(artifact);
        assert_eq!(first.is_file(), second.is_file(), "{artifact} existence");
        if first.is_file() {
            assert_eq!(
                std::fs::read(&first).expect("first artifact"),
                std::fs::read(&second).expect("second artifact"),
                "{artifact} must be byte-identical for equal input"
            );
        }
    }
}

// --- status, provision and the printed scheduler line ------------------------------

#[test]
fn status_reports_cursor_counters_lock_and_footprint() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.run().expect("run");
    let status = status_of(service.status().expect("status"));
    assert_eq!(status.schema_version, 1);
    assert!(status.exists);
    assert!(status.gaia_enabled);
    assert!(status.cursor.last_key.is_none());
    assert_eq!(status.counters.runs, 1);
    assert!(!status.lock.held);
    assert!(status.footprint.total_bytes > 0);
    assert!(status.footprint.area("trace") > 0);
    assert_eq!(
        status.caps.max_state_bytes,
        rhizoma_consolidation::gaia::DEFAULT_MAX_STATE_BYTES
    );
    assert!(status.store_rows > 0);
    assert!(status.quarantine.records > 0 || status.quarantine.bytes == 0);
    assert!(status.last_run.is_some());
}

#[test]
fn status_of_a_fresh_state_dir_reports_zero() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("never-used");
    let service = service(&store, &clock, &path);
    let status = status_of(service.status().expect("status"));
    assert!(!status.exists);
    assert_eq!(status.footprint.total_bytes, 0);
    assert_eq!(status.quarantine.records, 0);
    assert!(!path.exists(), "status never creates state");
}

#[test]
fn provision_writes_the_checkpoint_and_reports_the_scheduler_line() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = match service.provision().expect("provision") {
        GaiaReport::Provision(report) => report,
        other => panic!("expected a provision report, got {:?}", other.op()),
    };
    assert!(report.created);
    assert_eq!(report.schema_version, 1);
    assert_eq!(state_json(&path)["schema_version"], 1);
    assert!(report.directories.contains(&"quarantine".to_string()));
    assert!(report.directories.contains(&"backups".to_string()));
    assert!(report.directories.contains(&"ephemeral".to_string()));
    assert!(
        report.cron_line.contains("gaia run") && report.cron_line.contains("--json"),
        "the scheduler line names the bounded incremental run: {}",
        report.cron_line
    );
    let again = match service.provision().expect("provision") {
        GaiaReport::Provision(report) => report,
        other => panic!("expected a provision report, got {:?}", other.op()),
    };
    assert!(
        !again.created,
        "an existing checkpoint is never overwritten"
    );
}

#[test]
fn cron_print_emits_a_scheduler_line_and_never_touches_the_crontab() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let default_cron = service.cron(None);
    assert_eq!(default_cron.schedule, GAIA_DEFAULT_SCHEDULE);
    assert!(!default_cron.installed);
    assert!(default_cron.line.starts_with(GAIA_DEFAULT_SCHEDULE));
    assert!(default_cron.line.contains("--state-dir"));
    assert!(default_cron.line.contains("--store"));
    let custom = service.cron(Some("*/15 * * * *"));
    assert_eq!(custom.schedule, "*/15 * * * *");
    assert!(custom.line.starts_with("*/15 * * * *"));
    assert!(!path.exists(), "cron --print writes nothing");
}

#[test]
fn nothing_is_created_outside_the_state_dir() {
    let workspace = tempfile::tempdir().expect("temp dir");
    let path = workspace.path().join("gaia-state");
    let store = Store::new(&seed());
    let clock = clock();
    let service = service(&store, &clock, &path);
    let _ = service.provision().expect("provision");
    let _ = service.review().expect("review");
    let _ = service.cure().expect("cure");
    let _ = service.reorder().expect("reorder");
    let _ = service.purge().expect("purge");
    let _ = service
        .restore(Some(&["old-fact".to_string()]), None)
        .expect("restore");
    let _ = service.expire().expect("expire");
    let _ = service.undo(10).expect("undo");
    let _ = service.run().expect("run");
    let _ = service.status().expect("status");
    let _ = service.trace_readout(5).expect("trace");
    let mut stack = vec![workspace.path().to_path_buf()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(&directory)
            .expect("dir")
            .filter_map(|e| e.ok())
        {
            let candidate = entry.path();
            if candidate.is_dir() {
                stack.push(candidate.clone());
            }
            assert!(
                candidate.starts_with(&path),
                "created outside the gaia footprint: {}",
                candidate.display()
            );
        }
    }
}

#[test]
fn a_corrupt_checkpoint_and_an_unknown_version_refuse_loudly() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    std::fs::create_dir_all(&path).expect("state dir");
    std::fs::write(path.join("state.json"), "not json at all").expect("corrupt state");
    let service = service(&store, &clock, &path);
    let error = service.status().expect_err("corrupt state refuses");
    assert!(matches!(error, GaiaError::StateCorrupt(_)), "got {error:?}");
    assert!(error.to_string().contains("corrupt"), "{error}");

    std::fs::write(path.join("state.json"), r#"{"schema_version": 99}"#).expect("bad version");
    let error = service.status().expect_err("unknown version refuses");
    assert!(error.to_string().contains("unsupported version"), "{error}");
}

// --- undo ------------------------------------------------------------------------

#[test]
fn undo_on_an_empty_journal_is_a_noop() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = undo_of(service.undo(1).expect("undo"));
    assert_eq!(report.count, 0);
    assert!(report.reverted.is_empty());
}

#[test]
fn purge_undo_puts_a_quarantined_memory_back() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let seed_records = seed();
    let store = Store::new(&seed_records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.purge().expect("purge");
    assert_eq!(
        store.record("old-fact").expect("row").status,
        MemoryStatus::Quarantined
    );
    let report = undo_of(service.undo(10).expect("undo"));
    assert!(report.count >= 1);
    assert_restored(&store, &seed_records);
}

#[test]
fn undo_stamps_a_purge_and_restore_skips_it() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.purge().expect("purge");
    let _ = service.undo(10).expect("undo");

    let records = quarantine_records(&path);
    assert_eq!(records.len(), 3);
    assert!(records.iter().all(|entry| entry["undone_at"].is_string()));
    let after_undo = store.snapshot();

    let restore = restore_of(
        service
            .restore(Some(&["old-fact".to_string()]), None)
            .expect("restore"),
    );
    assert!(restore.restored.is_empty());
    assert_eq!(restore.undone, vec!["old-fact"]);
    assert_eq!(
        store.snapshot(),
        after_undo,
        "never re-applied over the undo-restored row"
    );
    let records = quarantine_records(&path);
    let old_fact = records
        .iter()
        .find(|entry| entry["key"] == "old-fact")
        .expect("entry");
    assert!(old_fact["restored_at"].is_null());
    assert!(old_fact["undone_at"].is_string());
}

#[test]
fn the_cursor_is_durable_across_separate_service_instances() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let mut windows = Vec::new();
    let mut froms = Vec::new();
    for _ in 0..5 {
        let service = GaiaService::new(
            &store,
            &clock,
            scope(),
            agent(),
            enabled_config(&path).with_batch_size(5),
        )
        .expect("caretaker");
        let report = run_of(service.run().expect("run"));
        windows.push(report.window.count);
        froms.push(report.window.from.clone());
    }
    // Five cycles: 5, 4 (wrapped), 5 (exhausted exactly at the batch), 0 (the
    // cursor sits at the last covered key), then the cycle restarts from scratch.
    assert_eq!(windows, vec![5, 4, 5, 0, 5]);
    assert_eq!(
        froms,
        vec![
            Some("contra-a".to_string()),
            Some("gap-item".to_string()),
            Some("contra-a".to_string()),
            None,
            Some("contra-a".to_string()),
        ]
    );
    let state = state_json(&path);
    assert_eq!(state["counters"]["runs"], 5);
    assert_eq!(state["cursor"]["last_key"].as_str(), Some("mem-migrado"));
}

// --- apply_plan / revert_plan over the consolidator --------------------------------

#[test]
fn apply_plan_and_revert_plan_integrate_the_consolidator() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let seed_records = seed();
    let store = Store::new(&seed_records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.provision().expect("provision");

    let consolidator = Consolidator::new(&store, &clock, policy()).expect("consolidator");
    let (plan_scope, plan_agent) = plan_prompt_scope();
    let principal = principal(plan_agent.as_str());
    let plan = consolidator
        .propose(&plan_scope, &principal)
        .expect("plan proposed");
    assert!(!plan.proposals.is_empty());

    let applied = match service.apply_plan(&plan).expect("plan applied") {
        GaiaReport::Plan(report) => report,
        other => panic!("expected a plan report, got {:?}", other.op()),
    };
    assert!(!applied.partial);
    assert_eq!(applied.important_info_lost, 0);
    assert!(!applied.created.is_empty() || !applied.updated.is_empty());
    let ledger = std::fs::read_to_string(path.join("placement_ledger.jsonl")).expect("ledger");
    assert!(ledger.lines().count() >= 1, "the apply wrote ledger lines");

    let reverted = match service.revert_plan(&plan.plan_id).expect("plan reverted") {
        GaiaReport::Revert(report) => report,
        other => panic!("expected a revert report, got {:?}", other.op()),
    };
    assert!(reverted.reverted);
    assert_restored(&store, &seed_records);
    for created_id in &applied.created {
        let record = store
            .record(created_id.as_str())
            .expect("created record is kept, never deleted");
        assert_eq!(
            record.status,
            MemoryStatus::Superseded,
            "a reverted created record is closed, never deleted"
        );
    }

    // A second revert of the same plan refuses (the journal already reverted it).
    let error = service
        .revert_plan(&plan.plan_id)
        .expect_err("second revert refuses");
    assert!(error.to_string().contains("reverted"), "{error}");
}

// --- timeline, metrics and the 30-day validation instrument ------------------------

#[test]
fn revert_plan_delegates_to_the_consolidator_when_the_clock_advances() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let seed_records = seed();
    let store = Store::new(&seed_records);
    let clock = StepClock::new(NOW_MS);
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.provision().expect("provision");
    let consolidator = Consolidator::new(&store, &clock, policy()).expect("consolidator");
    let (plan_scope, plan_agent) = plan_prompt_scope();
    let principal = principal(plan_agent.as_str());
    let plan = consolidator
        .propose(&plan_scope, &principal)
        .expect("plan proposed");
    let applied = match service.apply_plan(&plan).expect("plan applied") {
        GaiaReport::Plan(report) => report,
        other => panic!("expected a plan report, got {:?}", other.op()),
    };
    assert!(!applied.updated.is_empty() || !applied.created.is_empty());

    // The clock advances: the consolidator replays the snapshots itself.
    clock.advance(1_000);
    let reverted = match service.revert_plan(&plan.plan_id).expect("plan reverted") {
        GaiaReport::Revert(report) => report,
        other => panic!("expected a revert report, got {:?}", other.op()),
    };
    assert!(reverted.reverted);
    assert_restored(&store, &seed_records);
    let error = service
        .revert_plan(&plan.plan_id)
        .expect_err("a second revert refuses");
    assert!(error.to_string().contains("reverted"), "{error}");
}

#[test]
fn the_audit_timeline_and_metrics_instrument_report_the_horizon() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = StepClock::new(NOW_MS);
    let path = state_dir.path().join("gaia-state");
    let config = GaiaConfig {
        max_state_bytes: 4 * 1024 * 1024,
        ..enabled_config(&path)
    };
    let service = GaiaService::new(&store, &clock, scope(), agent(), config).expect("caretaker");
    for _ in 0..30 {
        clock.advance(DAY_MS);
        let _ = service.run().expect("daily run");
    }
    let timeline = service.timeline(500).expect("timeline");
    assert!(!timeline.entries.is_empty());
    assert_eq!(timeline.count, timeline.entries.len());
    assert!(timeline.total_recorded >= timeline.count);
    let actions: Vec<&GaiaAction> = timeline.entries.iter().collect();
    assert!(actions.iter().any(|action| action.op == "run"));
    for action in actions {
        assert!(
            serde_json::to_string(action)
                .expect("encode")
                .find("content")
                .is_none(),
            "timeline actions never carry content"
        );
    }

    let metrics = service.metrics().expect("metrics");
    assert!(metrics.audit.duplicates_removed >= 1);
    assert!(metrics.audit.contradictions_detected >= 1);
    assert!(metrics.audit.obsolete_retired >= 1);
    assert_eq!(
        metrics.audit.important_info_lost, 0,
        "a fusion never loses important information"
    );
    let validation = &metrics.validation;
    assert_eq!(validation.window_days, 30);
    assert_eq!(
        validation.window_end_ms - validation.window_start_ms,
        30 * DAY_MS
    );
    assert!(validation.horizon_entries > 0);
    assert!(validation.runs >= 1);
    assert!(validation.quarantined >= 1);
    assert!(validation.ops.get("run").copied().unwrap_or(0) >= 1);
    assert!(validation.outcomes.get("completed").copied().unwrap_or(0) >= 1);

    // The instrument anchors on the injected clock, not the wall clock.
    let horizon = GaiaValidationMetrics::over_horizon(NOW_MS);
    assert_eq!(horizon.window_end_ms, NOW_MS);
    assert_eq!(horizon.window_start_ms, NOW_MS - 30 * DAY_MS);
}

#[test]
fn a_fallback_is_counted_in_the_validation_metrics() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let completer = FakeCompleter::Reply("not a plan".to_string());
    let service = service(&store, &clock, &path).with_completer(&completer);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert_eq!(
        report.fallback_reason.as_deref(),
        Some(FALLBACK_UNPARSEABLE_OUTPUT)
    );
    let metrics = service.metrics().expect("metrics");
    assert!(
        metrics.validation.fallbacks >= 1,
        "the deterministic fallback is measured: {:?}",
        metrics.validation
    );
}

#[test]
fn an_episode_gist_promotes_during_a_cycle_and_is_reversible() {
    let state_dir = tempfile::tempdir().expect("temp dir");
    let records = vec![
        episodic_record(
            "ep-1",
            "el equipo publica el informe mensual de metricas",
            OWNER,
            days_ago(1),
            &["cluster-x"],
        ),
        episodic_record(
            "ep-2",
            "el equipo revisa el informe mensual de metricas",
            OWNER,
            days_ago(1),
            &["cluster-x"],
        ),
    ];
    let store = Store::new(&records);
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let report = reorder_of(service.reorder().expect("reorder"));
    assert!(
        report.promoted.iter().any(|id| id.starts_with("schema:")),
        "the tag cluster promoted a gist: {:?}",
        report.promoted
    );
    let gist = store
        .record(report.promoted.first().expect("promoted id"))
        .expect("the derived gist exists");
    assert_eq!(gist.kind, rhizoma_domain::MemoryKind::Semantic);
    assert_eq!(report.ledger_lines, 1, "the promoted gist is the one write");

    let _ = service.undo(1).expect("undo");
    let gist = store
        .record(report.promoted.first().expect("promoted id"))
        .expect("the derived gist is kept, never deleted");
    assert_eq!(
        gist.status,
        MemoryStatus::Superseded,
        "undo closes the derived gist, never deletes it"
    );
    assert_restored(&store, &records);
}

#[test]
fn the_retention_score_follows_the_audited_curve() {
    let recent = with_importance(
        semantic_record(
            "recent",
            "el usuario accede al repositorio",
            OWNER,
            NOW_MS - DAY_MS,
        ),
        0.5,
    );
    let old = with_importance(
        semantic_record(
            "old",
            "el usuario accede al repositorio",
            OWNER,
            NOW_MS - 400 * DAY_MS,
        ),
        0.5,
    );
    let recent_score = rhizoma_consolidation::gaia::retention_score(&recent, NOW_MS);
    let old_score = rhizoma_consolidation::gaia::retention_score(&old, NOW_MS);
    assert!(recent_score > old_score);
    assert!((0.0..=1.0).contains(&recent_score));
    assert!(old_score < 0.5, "400 days of decay is below the threshold");
    let mut closed = recent.clone();
    closed.status = MemoryStatus::Superseded;
    closed.bi_temporal.invalidated_at = Some(ts(NOW_MS));
    assert_eq!(
        rhizoma_consolidation::gaia::retention_score(&closed, NOW_MS),
        0.0,
        "an invalidated record scores exactly zero, never deleted"
    );
    // The placement vocabulary is closed and parses its own names.
    for name in ["keep", "archive", "promote", "merge", "supersede", "evict"] {
        let action = PlacementAction::parse(name).expect("known action");
        assert_eq!(action.as_str(), name);
        assert_eq!(
            matches!(action, PlacementAction::Merge | PlacementAction::Supersede),
            action.needs_target()
        );
    }
    assert!(PlacementAction::parse("bogus").is_none());
    // Instants round-trip through the ISO spelling.
    assert_eq!(parse_iso(&iso_utc(NOW_MS)), Some(NOW_MS));
    assert_eq!(iso_utc(NOW_MS), "2025-01-01T00:00:00.000Z");
    // The principal wrapper is the shipped one.
    let _: &dyn Principal = &entity_principal();
    let _: Timestamp = ts(NOW_MS);
}

#[test]
fn the_guard_layer_helpers_are_public_for_the_surface_wiring() {
    // The FASE 5 T3b server/CLI/Studio wiring consumes these typed helpers.
    let state_dir = tempfile::tempdir().expect("temp dir");
    let store = Store::new(&seed());
    let clock = clock();
    let path = state_dir.path().join("gaia-state");
    let service = service(&store, &clock, &path);
    let _ = service.purge().expect("purge");
    let entries = service.quarantine_records().expect("quarantine records");
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].key, "gap-item");
    assert_eq!(entries[0].reason, "retention-low");
    assert!(entries[0].observation.is_some());
    assert!(entries[0].expires_at > entries[0].created_at);
    let state = service.state().expect("state");
    assert_eq!(state.schema_version, 1);
    assert_eq!(state.audit.obsolete_retired, 3);
    // The report envelope serializes as one JSON document with an `op` tag.
    let report = service.status().expect("status");
    let json = report.to_json().expect("json");
    assert_eq!(json["op"], "status");
    assert_eq!(report.op(), "status");
    // Cloning the config never mutates the service.
    let _clone = service.config().clone();
    assert_eq!(service.layout().root(), path.as_path());
    assert_eq!(service.agent(), &agent());
    assert_eq!(service.scope(), &scope());
}
