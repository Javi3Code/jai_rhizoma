//! Host wiring of the durable usage ledger (usage-telemetry T3b, spec S3;
//! query mining per S5, commit 6228660): the host setting off keeps the
//! request paths untouched and writes nothing; with the host setting on, one
//! record lands per search/context with the right kind, the mined (secret-
//! redacted) query text and the agent scope ride the payload, record content
//! stays digest-only, and a ledger failure never fails a request.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use common::{AGENT, CREATED_MS, episodic};
use rhizoma_context::{ContextItem, PackConfig, UsageEmission};
use rhizoma_domain::{Clock, MemoryId, Scope, Timestamp};
use rhizoma_observability::{
    EventSink, InMemorySink, LedgerConfig, ObservabilityConfig, ObserverHandle, RecordKind,
    RecordOutcome, UsageLedger, read_ledger,
};
use rhizoma_server::config::{UsageLedgerSettings, expand_tilde};
use rhizoma_server::{AppState, ContextAssembler, ServerConfig};
use rhizoma_server::{LEDGER_ENABLED_ENV, LEDGER_PATH_ENV};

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

/// One ranked hit standing for a search row: the fields the packing reads
/// (id, title, content, hybrid score, provider).
fn hit(id: &str, content: &str) -> rhizoma_retrieval::SearchHit {
    rhizoma_retrieval::SearchHit {
        id: MemoryId::new(id).expect("valid id"),
        title: String::new(),
        content: content.to_string(),
        keyword_score: 0.5,
        semantic_score: 0.5,
        rerank_score: 0.0,
        fusion_score: 0.5,
        hybrid_score: 0.5,
        provider: "keyword".to_string(),
        tier: rhizoma_retrieval::Tier::Weak,
        degraded_reason: None,
    }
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
fn ledger_on_records_one_query_record_per_search_with_mined_query_and_scope() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (ledger, ledger_path) = enabled_ledger(dir.path());
    let state = open_state(dir.path(), Some(ledger));
    seed(
        &state,
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let queries = ["zero dependency wheel", "zzqqxx no overlap"];
    for query in queries {
        state.search(query, 5).expect("search ok");
    }
    let snapshot = read_ledger(&ledger_path).expect("the ledger reads back");
    assert_eq!(snapshot.epochs().len(), 1, "one epoch opened for the run");
    let epoch = &snapshot.epochs()[0];
    assert!(
        epoch.run_id().contains(epoch.version()),
        "the run_id derives from the active version: {}",
        epoch.run_id()
    );
    assert_eq!(snapshot.records().len(), 2, "one record per search");
    for (record, query) in snapshot.records().iter().zip(queries) {
        assert_eq!(record.kind(), RecordKind::Query);
        assert_ne!(
            record.content_digest(),
            query,
            "the record content stays digest-only, never the query text"
        );
        let payload = record.raw_payload().unwrap_or_default();
        // S5 query mining (commit 6228660): the secret-redacted query text
        // rides the payload additively; this query carries no secret-shaped
        // token, so it stays verbatim (redaction itself is pinned in
        // rhizoma-retrieval's telemetry tests).
        assert!(
            payload.contains(&format!("\"query\":\"{query}\"")),
            "the mined query text rides the payload: {payload}"
        );
        assert!(
            payload.contains("\"agent_scope\":\"local\""),
            "the local agent scope is stamped: {payload}"
        );
    }
    let text = fs::read_to_string(&ledger_path).expect("ledger text");
    assert!(
        text.contains(queries[0]),
        "the mined query text persists in the ledger file (query mining depends on it)"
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
fn a_configured_assembler_keeps_its_packing_config_through_the_usage_paths() {
    let dir = tempfile::tempdir().expect("temp dir");
    let ledger_path = dir.path().join("usage-ledger.jsonl");
    let ledger = Arc::new(
        UsageLedger::new(LedgerConfig::new(&ledger_path).with_enabled(true))
            .expect("an enabled ledger with a path must compose"),
    );
    ledger
        .open_epoch("run-config", "0.0.0", 1_000)
        .expect("the existing ledger must open its epoch");
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // A non-default packing config: the section ID line is dropped.
    let assembler = ContextAssembler::new(PackConfig { include_ids: false });
    let items = vec![
        ContextItem::new("the deployment ships as a zero-dependency wheel")
            .with_id(MemoryId::new("rec-wheel").expect("valid id")),
    ];

    let plain = assembler.from_items(&items, 2000);
    assert!(
        !plain.text.contains("ID:"),
        "the non-default config drops the ID line: {}",
        plain.text
    );

    // usage = None: the usage path must produce the plain path's bundle.
    let inert = assembler.from_items_with_usage(&items, 2000, None);
    assert_eq!(
        inert, plain,
        "usage = None keeps the assembler's own packing config"
    );

    // usage = Some: the same bundle under the same config, plus one record.
    let recorded = assembler.from_items_with_usage(&items, 2000, Some(&emission));
    assert_eq!(
        recorded, plain,
        "usage = Some keeps the assembler's own packing config"
    );
    assert_eq!(ledger.records().len(), 1, "one record lands for the call");
    assert_eq!(ledger.records()[0].kind(), RecordKind::Context);

    // The hits counterpart delegates to the same seam — with real hits, so a
    // PackConfig regression on that path cannot pass unnoticed (T3c R2-001).
    let hits = vec![hit(
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    )];
    let from_hits = assembler.from_hits_with_usage(&hits, 2000, Some(&emission));
    assert!(
        !from_hits.text.is_empty(),
        "the hits path packs the rows, not an empty packet"
    );
    assert!(
        !from_hits.text.contains("ID:"),
        "the non-default config drops the ID line on the hits path too: {}",
        from_hits.text
    );
    assert_eq!(
        from_hits,
        assembler.from_hits(&hits, 2000),
        "the hits usage path keeps the plain hits path's bundle"
    );
    assert_eq!(ledger.records().len(), 2, "the hits path lands one more");
}

/// One settings document from key/value pairs.
fn document(pairs: &[(&str, serde_json::Value)]) -> serde_json::Map<String, serde_json::Value> {
    pairs
        .iter()
        .map(|(key, value)| (key.to_string(), value.clone()))
        .collect()
}

#[test]
fn tilde_expansion_covers_the_home_heads_and_leaves_everything_else_untouched() {
    let home = Path::new("/sandbox/home");
    // The issue's document value resolves against the home.
    assert_eq!(
        expand_tilde("~/.local/share/rhizoma2/usage-ledger.jsonl", Some(home)),
        home.join(".local/share/rhizoma2/usage-ledger.jsonl")
    );
    // A bare `~` is the home itself.
    assert_eq!(expand_tilde("~", Some(home)), home.to_path_buf());
    // Without a known home the `~` stays verbatim (the CLI precedent).
    assert_eq!(
        expand_tilde("~/ledger.jsonl", None),
        PathBuf::from("~/ledger.jsonl")
    );
    assert_eq!(expand_tilde("~", None), PathBuf::from("~"));
    // An absolute path is untouched.
    assert_eq!(
        expand_tilde("/absolute/ledger.jsonl", Some(home)),
        PathBuf::from("/absolute/ledger.jsonl")
    );
    // A `~` that is not the leading home marker is untouched.
    assert_eq!(
        expand_tilde("~otheruser/ledger.jsonl", Some(home)),
        PathBuf::from("~otheruser/ledger.jsonl")
    );
    assert_eq!(
        expand_tilde("relative/ledger.jsonl", Some(home)),
        PathBuf::from("relative/ledger.jsonl")
    );
    assert_eq!(expand_tilde("a/~/b", Some(home)), PathBuf::from("a/~/b"));
    // The expanded path always stays under the home (usage-telemetry F1
    // R3-001): a double slash must not join an absolute remainder over the
    // home and lose it.
    assert_eq!(expand_tilde("~//tmp/x", Some(home)), home.join("tmp/x"));
    assert_eq!(expand_tilde("~///tmp/x", Some(home)), home.join("tmp/x"));
    assert_eq!(expand_tilde("~//", Some(home)), home.to_path_buf());
    assert_eq!(expand_tilde("~/", Some(home)), home.to_path_buf());
}

#[test]
fn the_document_keys_resolve_the_ledger_without_any_environment() {
    let document = document(&[
        ("ledgerEnabled", serde_json::json!(true)),
        ("ledgerPath", serde_json::json!("/tmp/usage-ledger.jsonl")),
    ]);
    let settings =
        UsageLedgerSettings::resolve(&document, |_| None).expect("the document resolves");
    assert!(settings.enabled, "the document key turns the ledger on");
    assert_eq!(
        settings.path.as_deref(),
        Some(Path::new("/tmp/usage-ledger.jsonl")),
        "the document key names the path"
    );
    let config = settings
        .ledger_config()
        .expect("an enabled ledger with a path composes");
    assert!(config.is_some(), "the resolved config reaches the ledger");
}

#[test]
fn the_environment_heads_win_over_the_document() {
    let document = document(&[
        ("ledgerEnabled", serde_json::json!(false)),
        ("ledgerPath", serde_json::json!("/document/ledger.jsonl")),
    ]);
    let settings = UsageLedgerSettings::resolve(&document, |key| match key {
        LEDGER_ENABLED_ENV => Some("yes".to_string()),
        LEDGER_PATH_ENV => Some("/environment/ledger.jsonl".to_string()),
        _ => None,
    })
    .expect("the document plus environment resolves");
    assert!(
        settings.enabled,
        "the environment turns a document opt-in on"
    );
    assert_eq!(
        settings.path.as_deref(),
        Some(Path::new("/environment/ledger.jsonl")),
        "the environment path wins over the document path"
    );
}

#[test]
fn a_non_truthy_environment_value_disables_a_document_opt_in() {
    let document = document(&[
        ("ledgerEnabled", serde_json::json!(true)),
        ("ledgerPath", serde_json::json!("/tmp/usage-ledger.jsonl")),
    ]);
    let settings = UsageLedgerSettings::resolve(&document, |key| {
        if key == LEDGER_ENABLED_ENV {
            Some("0".to_string())
        } else {
            None
        }
    })
    .expect("the document plus environment resolves");
    assert!(
        !settings.enabled,
        "a non-truthy environment value is an explicit off"
    );
    let config = settings
        .ledger_config()
        .expect("an off ledger composes to None");
    assert!(
        config.is_none(),
        "an off ledger keeps the request paths untouched"
    );
}

#[test]
fn enabled_without_a_path_is_a_loud_refusal() {
    let document = document(&[("ledgerEnabled", serde_json::json!(true))]);
    let settings =
        UsageLedgerSettings::resolve(&document, |_| None).expect("the document resolves");
    let error = settings
        .ledger_config()
        .expect_err("an enabled ledger without a path must refuse");
    let message = error.to_string();
    assert!(
        message.contains("ledgerPath") && message.contains("RHIZOMA_LEDGER_PATH"),
        "the refusal names both configured heads: {message}"
    );
}

#[test]
fn a_malformed_key_shape_is_a_loud_refusal_naming_the_key() {
    let bad_bool = document(&[("ledgerEnabled", serde_json::json!("yes"))]);
    let error = UsageLedgerSettings::resolve(&bad_bool, |_| None)
        .expect_err("a string where a bool belongs must refuse");
    let message = error.to_string();
    assert!(
        message.contains("ledgerEnabled") && message.contains("str"),
        "the refusal names the key and the rejected shape: {message}"
    );

    let bad_path = document(&[("ledgerPath", serde_json::json!(5))]);
    let error = UsageLedgerSettings::resolve(&bad_path, |_| None)
        .expect_err("a number where a string belongs must refuse");
    let message = error.to_string();
    assert!(
        message.contains("ledgerPath") && message.contains("int"),
        "the refusal names the key and the rejected shape: {message}"
    );
}

#[test]
fn an_existing_ledger_file_is_reused_and_appended_not_replaced() {
    let dir = tempfile::tempdir().expect("temp dir");
    let ledger_path = dir.path().join("usage-ledger.jsonl");
    {
        // A previous run left an open epoch and a record behind.
        let existing = UsageLedger::new(LedgerConfig::new(&ledger_path).with_enabled(true))
            .expect("an enabled ledger with a path must compose");
        existing
            .open_epoch("run-existing", rhizoma_server::state::BUILD_ID, 500)
            .expect("the previous run opens its epoch");
        existing
            .record(
                RecordKind::Query,
                RecordOutcome::Ok,
                "previous run query",
                None,
            )
            .expect("the previous run records its query");
    }

    let (ledger, _) = enabled_ledger(dir.path());
    let state = open_state(dir.path(), Some(ledger));
    seed(
        &state,
        "rec-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    state
        .search("zero dependency wheel", 5)
        .expect("the search succeeds");

    let snapshot = read_ledger(&ledger_path).expect("the ledger reads back");
    assert_eq!(
        snapshot.epochs().len(),
        1,
        "the existing epoch stays the only epoch"
    );
    assert_eq!(
        snapshot.epochs()[0].run_id(),
        "run-existing",
        "the epoch metadata survives"
    );
    assert_eq!(
        snapshot.records().len(),
        2,
        "the new query record appends to the existing one"
    );
    assert_eq!(
        snapshot.records()[0].epoch(),
        snapshot.epochs()[0].epoch(),
        "the pre-existing record stays in the existing epoch"
    );
    assert_eq!(
        snapshot.records().last().expect("a record landed").kind(),
        RecordKind::Query,
        "the new search record appends"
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
