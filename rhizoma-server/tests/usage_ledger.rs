//! Host wiring of the durable usage ledger (usage-telemetry T3b, spec S3):
//! the host setting off keeps the request paths untouched and writes nothing;
//! with the host setting on, one record lands per search/context with the
//! right kind and no raw query text, and a ledger failure never fails a
//! request.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use common::{AGENT, CREATED_MS, episodic};
use rhizoma_domain::{Clock, Scope, Timestamp};
use rhizoma_observability::{
    EventSink, InMemorySink, ObservabilityConfig, ObserverHandle, RecordKind, read_ledger,
};
use rhizoma_server::config::UsageLedgerSettings;
use rhizoma_server::{AppState, ServerConfig};

/// A deterministic stepping clock: every read moves the instant one second
/// forward (the same shape as the shared harness clock).
struct SteppingClock {
    next: AtomicI64,
}

impl SteppingClock {
    fn new(start: i64) -> Self {
        Self {
            next: AtomicI64::new(start),
        }
    }
}

impl Clock for SteppingClock {
    fn now(&self) -> Timestamp {
        let millis = self.next.fetch_add(1_000, Ordering::SeqCst);
        Timestamp::from_millis(millis).expect("valid timestamp")
    }
}

/// The enabled host ledger settings over `dir/usage-ledger.jsonl`, plus the
/// path itself.
fn enabled_ledger(dir: &Path) -> (UsageLedgerSettings, PathBuf) {
    let path = dir.join("usage-ledger.jsonl");
    let settings = UsageLedgerSettings::default()
        .with_enabled(true)
        .with_path(path.clone());
    (settings, path)
}

/// One session over a fresh temp store, with or without the host ledger.
fn open_state(dir: &Path, ledger: Option<UsageLedgerSettings>) -> Arc<AppState> {
    let store_path = dir.join("store.sqlite3");
    let sink = Arc::new(InMemorySink::new(64));
    let observer_sink: Arc<dyn EventSink> = sink.clone();
    let observer = ObserverHandle::new(ObservabilityConfig::default(), observer_sink)
        .expect("valid observer config");
    let clock: Arc<dyn Clock> = Arc::new(SteppingClock::new(CREATED_MS));
    let mut config = ServerConfig::new(store_path).with_port(0);
    if let Some(ledger) = ledger {
        config = config.with_usage_ledger(ledger);
    }
    AppState::open_with(&config, observer, Some(clock)).expect("state opens")
}

fn seed(state: &AppState, id: &str, content: &str) {
    state
        .write_record(episodic(id, content, AGENT, Scope::Global, CREATED_MS))
        .expect("seed write succeeds");
}

#[test]
fn ledger_off_writes_nothing_and_the_request_behaves_as_before() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_, ledger_path) = enabled_ledger(dir.path());
    let state = open_state(dir.path(), None);
    seed(
        &state,
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let result = state.search("zero dependency wheel", 5).expect("search ok");
    assert!(
        !result.results.is_empty(),
        "the matching record is returned"
    );
    assert!(!result.plan_trace.plan_id.to_string().is_empty());
    let context = state
        .build_context("zero dependency wheel", 2000, 5)
        .expect("context ok");
    assert!(
        !context["items"].as_array().is_some_and(Vec::is_empty),
        "the context packet carries the packed items: {context}"
    );
    assert!(
        !ledger_path.exists(),
        "the ledger file is never created while the host setting is off"
    );
}

#[test]
fn ledger_on_records_one_query_record_per_search_without_query_text() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (ledger, ledger_path) = enabled_ledger(dir.path());
    let state = open_state(dir.path(), Some(ledger));
    seed(
        &state,
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let query = "zero dependency wheel";
    state.search(query, 5).expect("first search ok");
    state
        .search("zzqqxx no overlap", 5)
        .expect("second search ok");
    let snapshot = read_ledger(&ledger_path).expect("the ledger reads back");
    assert_eq!(snapshot.epochs().len(), 1, "one epoch opened for the run");
    let epoch = &snapshot.epochs()[0];
    assert!(
        epoch.run_id().contains(epoch.version()),
        "the run_id derives from the active version: {}",
        epoch.run_id()
    );
    assert_eq!(snapshot.records().len(), 2, "one record per search");
    for record in snapshot.records() {
        assert_eq!(record.kind(), RecordKind::Query);
        assert_ne!(
            record.content_digest(),
            query,
            "the query is kept only as its digest"
        );
        let payload = record.raw_payload().unwrap_or_default();
        assert!(
            !payload.contains(query),
            "no raw query text in the raw payload"
        );
        assert!(
            payload.contains("\"agent_scope\":\"local\""),
            "the local agent scope is stamped: {payload}"
        );
    }
    let text = fs::read_to_string(&ledger_path).expect("ledger text");
    assert!(
        !text.contains(query),
        "no raw query text anywhere in the ledger file"
    );
}

#[test]
fn context_paths_record_one_context_record_each() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (ledger, ledger_path) = enabled_ledger(dir.path());
    let state = open_state(dir.path(), Some(ledger));
    seed(
        &state,
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let query = "zero dependency wheel";
    state.build_context(query, 2000, 5).expect("context ok");
    let snapshot = read_ledger(&ledger_path).expect("the ledger reads back");
    assert_eq!(
        snapshot.records().len(),
        1,
        "a context request lands exactly one record"
    );
    assert_eq!(snapshot.records()[0].kind(), RecordKind::Context);
    state.context_preview(query, 2000).expect("preview ok");
    let snapshot = read_ledger(&ledger_path).expect("the ledger reads back");
    assert_eq!(snapshot.records().len(), 2, "the preview lands one more");
    assert!(
        snapshot
            .records()
            .iter()
            .all(|record| record.kind() == RecordKind::Context)
    );
    let text = fs::read_to_string(&ledger_path).expect("ledger text");
    assert!(
        !text.contains(query),
        "no raw query text in the ledger file"
    );
}

#[test]
fn a_ledger_failure_never_fails_the_request() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (ledger, ledger_path) = enabled_ledger(dir.path());
    let state = open_state(dir.path(), Some(ledger));
    seed(
        &state,
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    // Sabotage the ledger path after composition: every append now fails.
    fs::remove_file(&ledger_path).expect("the composed ledger file");
    fs::create_dir(&ledger_path).expect("a directory at the ledger path");
    let result = state
        .search("zero dependency wheel", 5)
        .expect("the search still succeeds");
    assert!(
        !result.results.is_empty(),
        "the request is served unchanged"
    );
    let context = state
        .build_context("zero dependency wheel", 2000, 5)
        .expect("the context assembly still succeeds");
    assert!(
        context["items"].is_array(),
        "the packet is served unchanged"
    );
}
