//! Usage emission seam (usage-telemetry T3, specs S3 and S6): when the caller
//! hands a search a [`UsageEmission`] handle, each search appends one
//! best-effort usage record (kind `query`, derived outcome, query digest, the
//! additive S5 query-mining fields, per-stage latencies, caller-supplied
//! instant and scopes). An absent handle keeps emission inert; every ledger
//! refusal is swallowed and never fails the search.

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use rhizoma_domain::{FixedClock, MemoryKind};
use rhizoma_observability::{LedgerConfig, RecordKind, RecordOutcome, UsageLedger, digest_hex};
use rhizoma_retrieval::telemetry::{
    QueryDetails, event_sampling_key, is_test_mode, redact_query_secrets, sample_decision,
    sha256_digest_hex,
};
use rhizoma_retrieval::{
    Capabilities, RecordSet, Retriever, RulePlanSelector, SearchRequest, Strategy, UsageEmission,
};

use common::{FailingRecords, candidate, ts};

/// Serialises every test that emits or touches the telemetry environment
/// variables: `NAN_TELEMETRY_MODE` and `NAN_TELEMETRY_SAMPLE` are read at
/// emission time, so a concurrent emit in another test would observe them.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn env_guard() -> MutexGuard<'static, ()> {
    ENV_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Env mutation under the lock: every telemetry env change happens while
/// `ENV_LOCK` is held, so no concurrent emit can observe a half-set state.
fn set_env(key: &str, value: &str) {
    // SAFETY: callers hold ENV_LOCK; no other thread reads these variables
    // outside the lock (every emitting test takes the guard).
    unsafe { std::env::set_var(key, value) };
}

fn remove_env(key: &str) {
    // SAFETY: as above.
    unsafe { std::env::remove_var(key) };
}

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-retrieval-usage-{}-{}-{}",
            label,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).expect("scratch directory must be creatable");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pool() -> RecordSet {
    // A single candidate with a clear lexical winner: the gate stays closed
    // and the search answers with the `ok` outcome.
    RecordSet::new(vec![candidate(
        "r1",
        "el servidor reinicia la cache",
        MemoryKind::Semantic,
    )])
}

fn enabled_ledger(path: &std::path::Path) -> Arc<UsageLedger> {
    let ledger = Arc::new(
        UsageLedger::new(LedgerConfig::new(path).with_enabled(true))
            .expect("an enabled ledger with a path must construct"),
    );
    ledger
        .open_epoch("run-t3", "0.0.0", 1_000)
        .expect("an enabled ledger must open its epoch");
    ledger
}

fn keyword_retriever<'a>(
    selector: &'a RulePlanSelector,
    records: &'a dyn rhizoma_retrieval::RecordProvider,
    clock: &'a FixedClock,
    capabilities: Capabilities,
) -> Retriever<'a> {
    Retriever {
        selector,
        records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities,
        clock,
    }
}

#[test]
fn an_enabled_ledger_receives_one_query_record_per_search_with_digest_and_the_additive_query_field()
{
    let _guard = env_guard();
    let scratch = Scratch::new("enabled");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let query = "el servidor reinicia la cache";
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000)
        .with_agent_scope("agent-1")
        .with_workspace_scope("ws-1");

    let records = pool();
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    // Full capabilities plus the lexical-only plan: no capability pruning and
    // no degraded stage, so the outcome is the clean `ok`.
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::full());
    let request = SearchRequest::new(query)
        .with_strategy(Strategy::LexicalOnly)
        .with_usage(emission);
    let result = retriever.search(&request);
    assert!(!result.results.is_empty(), "the keyword path must answer");

    // Exactly one record per call, with the query kind and the derived outcome.
    let entries = ledger.records();
    assert_eq!(entries.len(), 1, "one usage event per search call");
    let entry = &entries[0];
    assert_eq!(entry.kind(), RecordKind::Query);
    assert_eq!(entry.outcome(), RecordOutcome::Ok);
    assert_eq!(entry.content_digest(), digest_hex(query));

    // The raw payload carries the caller-supplied instant, the per-stage
    // latencies and the scopes; per S5 the query text rides additively in the
    // payload (truncated to 200 chars) while the digest still pins the content.
    let payload: serde_json::Value =
        serde_json::from_str(entry.raw_payload().expect("the payload must be present"))
            .expect("the raw payload must be JSON");
    assert_eq!(payload["now_ms"], serde_json::json!(2_000));
    assert_eq!(payload["agent_scope"], serde_json::json!("agent-1"));
    assert_eq!(payload["workspace_scope"], serde_json::json!("ws-1"));
    assert_eq!(payload["query"], serde_json::json!(query));
    let latencies = payload["stage_latency_ms"]
        .as_object()
        .expect("stage latencies must be an object");
    assert!(latencies.contains_key("plan"));
    assert!(latencies.contains_key("candidates"));
    assert!(latencies.contains_key("select"));

    // The ledger file: the epoch line plus the record line; the additive S5
    // query field carries the query text and the digest is stored.
    let text = fs::read_to_string(&path).expect("the ledger file must exist");
    assert!(
        text.contains(query),
        "the additive query field carries the query text: {text}"
    );
    assert!(
        text.contains(&digest_hex(query)),
        "the digest must be stored"
    );
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    assert_eq!(lines.len(), 2, "one epoch line and one record line");
}

#[test]
fn the_outcome_is_derived_from_the_retrieval_path() {
    let _guard = env_guard();
    // Empty pool: the lexical gate abstains by design.
    let scratch = Scratch::new("abstain");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let records = RecordSet::new(vec![]);
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let request = SearchRequest::new("consulta sin candidatos").with_usage(emission);
    let result = retriever.search(&request);
    assert!(result.abstained);
    let entries = ledger.records();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].outcome(), RecordOutcome::Abstain);

    // A failing record provider degrades: the outcome must say so.
    let scratch = Scratch::new("degraded");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(
        &selector,
        &FailingRecords,
        &clock,
        Capabilities::keyword_only(),
    );
    let request = SearchRequest::new("consulta degradada").with_usage(emission);
    let result = retriever.search(&request);
    assert!(!result.abstained);
    assert!(!result.degraded_reasons.is_empty());
    let entries = ledger.records();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].outcome(), RecordOutcome::Degraded);
}

#[test]
fn an_absent_handle_is_inert_and_the_call_still_succeeds() {
    let scratch = Scratch::new("inert");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    let records = pool();
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let request = SearchRequest::new("el servidor reinicia la cache");
    assert!(
        request.usage.is_none(),
        "the default request carries no handle"
    );
    let result = retriever.search(&request);
    assert!(!result.results.is_empty());
    assert!(
        ledger.records().is_empty(),
        "no handle means no usage event"
    );
    let text = fs::read_to_string(&path).expect("the epoch line must exist");
    assert!(
        !text.contains("\"type\":\"record\""),
        "no handle means no record line"
    );
}

#[test]
fn a_disabled_ledger_refusal_is_swallowed_and_the_call_still_succeeds() {
    let _guard = env_guard();
    let scratch = Scratch::new("disabled");
    let path = scratch.path("ledger.jsonl");
    let ledger = Arc::new(
        UsageLedger::new(LedgerConfig::new(&path)).expect("a disabled ledger must construct"),
    );
    assert!(!ledger.is_enabled());
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // The seam itself swallows the typed refusal.
    assert!(!emission.emit(RecordKind::Query, RecordOutcome::Ok, "consulta", &[], 0.0,));

    let records = pool();
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let request = SearchRequest::new("el servidor reinicia la cache").with_usage(emission);
    let result = retriever.search(&request);
    assert!(!result.results.is_empty(), "the search must not fail");
    assert!(
        ledger.records().is_empty(),
        "a disabled ledger records nothing"
    );
    assert!(!path.exists(), "a disabled ledger writes nothing");
}

#[test]
fn a_storage_failure_is_swallowed_and_the_call_still_succeeds() {
    let _guard = env_guard();
    let scratch = Scratch::new("storage");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // Remove the backing directory so every append fails with a storage error.
    fs::remove_dir_all(&scratch.0).expect("the scratch directory must be removable");
    assert!(
        !emission.emit(RecordKind::Query, RecordOutcome::Ok, "consulta", &[], 0.0),
        "a storage failure must be reported as not landed, never as success"
    );

    let records = pool();
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let request = SearchRequest::new("el servidor reinicia la cache").with_usage(emission);
    let result = retriever.search(&request);
    assert!(
        !result.results.is_empty(),
        "the search must not fail on a ledger error"
    );
    assert!(
        ledger.records().is_empty(),
        "a failed append must not advance the counters"
    );
}

#[test]
fn the_handle_exposes_its_supplied_instant_and_scopes() {
    let scratch = Scratch::new("handle");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 4_096)
        .with_agent_scope("agent-9")
        .with_workspace_scope("workspace-9");
    assert_eq!(emission.now_ms(), 4_096);
    assert_eq!(emission.agent_scope(), Some("agent-9"));
    assert_eq!(emission.workspace_scope(), Some("workspace-9"));

    let bare = UsageEmission::new(Arc::clone(&ledger), 0);
    assert_eq!(bare.agent_scope(), None);
    assert_eq!(bare.workspace_scope(), None);
}

#[test]
fn the_record_payload_escapes_scope_text_without_breaking_json() {
    let _guard = env_guard();
    let scratch = Scratch::new("escape");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission =
        UsageEmission::new(Arc::clone(&ledger), 1).with_agent_scope("agent\"with\\quotes");

    let records = pool();
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let request = SearchRequest::new("consulta con scopes").with_usage(emission);
    let _ = retriever.search(&request);

    let entries = ledger.records();
    assert_eq!(entries.len(), 1);
    let payload: serde_json::Value =
        serde_json::from_str(entries[0].raw_payload().expect("payload"))
            .expect("the escaped payload must still parse as JSON");
    assert_eq!(
        payload["agent_scope"],
        serde_json::json!("agent\"with\\quotes")
    );
}

// ---------------------------------------------------------------------------
// Test-mode tagging and deterministic sampling (T1, S8): the Python telemetry
// contract — NAN_TELEMETRY_MODE=test tags records, NAN_TELEMETRY_SAMPLE keeps
// events by a stable SHA-256 bucket, and both are read at emission time.
// ---------------------------------------------------------------------------

#[test]
fn test_mode_env_tags_emitted_records_and_absence_keeps_them_real() {
    let _guard = env_guard();
    let scratch = Scratch::new("test-mode");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // Unset: real records, and the line keeps the old shape (no test key).
    remove_env("NAN_TELEMETRY_MODE");
    assert!(!is_test_mode());
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q1", &[], 1.0));
    assert!(!ledger.records()[0].is_test());

    // `test` tags the record (case-insensitive, trimmed).
    set_env("NAN_TELEMETRY_MODE", "test");
    assert!(is_test_mode());
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q2", &[], 1.0));
    assert!(ledger.records()[1].is_test());
    set_env("NAN_TELEMETRY_MODE", " TEST ");
    assert!(
        is_test_mode(),
        "the mode match must be trimmed and case-insensitive"
    );
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q3", &[], 1.0));
    assert!(ledger.records()[2].is_test());

    // Anything else is a real call.
    set_env("NAN_TELEMETRY_MODE", "production");
    assert!(!is_test_mode());
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q4", &[], 1.0));
    assert!(!ledger.records()[3].is_test());
    remove_env("NAN_TELEMETRY_MODE");

    // The tagged state is visible in the persisted file for read_ledger
    // consumers; the untagged lines keep the exact old shape.
    let snapshot = rhizoma_observability::read_ledger(&path).expect("the ledger must parse");
    assert!(!snapshot.records()[0].is_test());
    assert!(snapshot.records()[1].is_test());
    assert!(snapshot.records()[2].is_test());
    assert!(!snapshot.records()[3].is_test());
    let lines: Vec<serde_json::Value> = fs::read_to_string(&path)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(
        lines[1].get("test").is_none(),
        "untagged lines keep the old shape"
    );
    assert_eq!(lines[2]["test"], serde_json::json!(true));
}

#[test]
fn sampling_env_zero_drops_every_event_and_one_keeps_every_event() {
    let _guard = env_guard();
    let scratch = Scratch::new("sample-env");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // 0 keeps nothing: the event is dropped, nothing lands, emit reports it.
    set_env("NAN_TELEMETRY_SAMPLE", "0");
    assert!(
        !emission.emit(RecordKind::Query, RecordOutcome::Ok, "q1", &[], 1.0),
        "a zero sample rate must drop the event"
    );
    assert!(
        ledger.records().is_empty(),
        "a dropped event records nothing"
    );

    // 1 keeps everything.
    set_env("NAN_TELEMETRY_SAMPLE", "1");
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q2", &[], 1.0));
    assert_eq!(ledger.records().len(), 1);

    // Invalid or blank values mean keep-all (the Python `_sample_rate` rule).
    set_env("NAN_TELEMETRY_SAMPLE", "nonsense");
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q3", &[], 1.0));
    set_env("NAN_TELEMETRY_SAMPLE", "");
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q4", &[], 1.0));
    remove_env("NAN_TELEMETRY_SAMPLE");
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q5", &[], 1.0));
    assert_eq!(ledger.records().len(), 4);
}

#[test]
fn sample_decision_is_deterministic_and_monotonic_in_the_rate() {
    // Explicit rates: 1.0 keeps, 0.0 drops, invalid rates fall back to keep.
    assert!(sample_decision("key", Some(1.0)));
    assert!(!sample_decision("key", Some(0.0)));
    assert!(sample_decision("key", Some(f64::NAN)));
    assert!(sample_decision("key", Some(1.5)));
    assert!(sample_decision("key", Some(-0.5)));

    // Determinism: the same key always gives the same answer.
    for index in 0..100 {
        let key = format!("key-{index}");
        assert_eq!(
            sample_decision(&key, Some(0.5)),
            sample_decision(&key, Some(0.5)),
            "the bucket must be a stable digest, never a random draw"
        );
    }

    // Monotonicity: keys kept at 0.1 are kept at 0.5 and at 1.0, and a lower
    // rate keeps strictly fewer of a large key space.
    let keys: Vec<String> = (0..2_000).map(|index| format!("key-{index}")).collect();
    let kept10: Vec<&String> = keys
        .iter()
        .filter(|k| sample_decision(k, Some(1.0)))
        .collect();
    let kept05: Vec<&String> = keys
        .iter()
        .filter(|k| sample_decision(k, Some(0.5)))
        .collect();
    let kept01: Vec<&String> = keys
        .iter()
        .filter(|k| sample_decision(k, Some(0.1)))
        .collect();
    assert_eq!(kept10.len(), keys.len());
    for key in &kept01 {
        assert!(kept05.contains(key), "0.1-kept keys must survive 0.5");
    }
    assert!(
        kept01.len() < kept05.len() && kept05.len() < kept10.len(),
        "the kept count must grow with the rate, got {} / {} / {}",
        kept01.len(),
        kept05.len(),
        kept10.len()
    );

    // The env path matches the explicit rate at call time.
    let _guard = env_guard();
    set_env("NAN_TELEMETRY_SAMPLE", "0.5");
    for key in &keys[..100] {
        assert_eq!(sample_decision(key, None), sample_decision(key, Some(0.5)));
    }
    remove_env("NAN_TELEMETRY_SAMPLE");
}

#[test]
fn an_active_sample_rate_is_visible_in_the_record_payload() {
    let _guard = env_guard();
    let scratch = Scratch::new("sample-visible");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path); // epoch run_id "run-t3"
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // Unset: no sample rate is recorded.
    remove_env("NAN_TELEMETRY_SAMPLE");
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q1", &[], 1.0));
    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload")).unwrap();
    assert!(
        payload.get("sample_rate").is_none(),
        "an unset sample rate must not appear in the payload"
    );

    // Pin a rate the per-event key survives, then require it in the payload.
    // The first emit ran with the rate unset (keep-all), so it consumed no
    // sampling index: the second emit is event 0 of this handle, stamped
    // with the open epoch's run id and the caller-supplied instant.
    let key = event_sampling_key("run-t3", 0, 2_000);
    let rate = [0.5f64, 0.6, 0.7, 0.8, 0.9, 0.95]
        .into_iter()
        .find(|rate| sample_decision(&key, Some(*rate)))
        .expect("some rate must keep the per-event key");
    set_env("NAN_TELEMETRY_SAMPLE", &rate.to_string());
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q2", &[], 1.0));
    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[1].raw_payload().expect("payload")).unwrap();
    assert_eq!(payload["sample_rate"], serde_json::json!(rate));
    remove_env("NAN_TELEMETRY_SAMPLE");
}

#[test]
fn the_sha256_digest_matches_the_canonical_vectors() {
    // The sampling bucket is a SHA-256 digest; pin the implementation against
    // the canonical test vectors so a drift cannot pass silently.
    assert_eq!(
        sha256_digest_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_digest_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn per_event_sampling_keeps_the_configured_rate_across_many_events() {
    let _guard = env_guard();
    let scratch = Scratch::new("sample-per-event");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // The sampling key is per event, not per run: a rate of 0.1 keeps ~10%
    // of the events, not ~all or ~none of one constant run key. A per-run
    // key would keep or drop all 2000 events together.
    set_env("NAN_TELEMETRY_SAMPLE", "0.1");
    let total = 2_000usize;
    let mut kept = 0usize;
    for index in 0..total {
        if emission.emit(
            RecordKind::Query,
            RecordOutcome::Ok,
            &format!("q{index}"),
            &[],
            1.0,
        ) {
            kept += 1;
        }
    }
    remove_env("NAN_TELEMETRY_SAMPLE");
    assert_eq!(
        ledger.records().len(),
        kept,
        "every kept event must land exactly one record"
    );
    // Expected 200 kept, std-dev ~13: the band (40, 400) is ~12 sigma wide
    // and still excludes the per-run key's all-or-nothing outcomes (0/2000).
    assert!(
        kept > total / 50 && kept < total / 5,
        "rate 0.1 must keep ~10% of events, kept {kept} of {total}"
    );

    // Determinism: the same event inputs on a fresh handle give the same
    // decision sequence (the key is a stable digest, never a random draw).
    let scratch = Scratch::new("sample-per-event-repeat");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    set_env("NAN_TELEMETRY_SAMPLE", "0.1");
    let mut kept_repeat = 0usize;
    for index in 0..total {
        if emission.emit(
            RecordKind::Query,
            RecordOutcome::Ok,
            &format!("q{index}"),
            &[],
            1.0,
        ) {
            kept_repeat += 1;
        }
    }
    remove_env("NAN_TELEMETRY_SAMPLE");
    assert_eq!(
        kept, kept_repeat,
        "the same event inputs must give the same sampling decisions"
    );
}

// ---------------------------------------------------------------------------
// Query-text threading and miss classification (T2, S5): the search query
// text rides additively in the raw payload (truncated to 200 chars) together
// with the result count, the abstain/empty reason and the candidate count, so
// a miss classifies into corpus gap / candidate generation / ranking.
// ---------------------------------------------------------------------------

#[test]
fn a_search_threads_the_query_text_and_miss_classification_into_the_payload() {
    let _guard = env_guard();
    let scratch = Scratch::new("threading-ok");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let records = pool();
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::full());
    let query = "el servidor reinicia la cache";
    let request = SearchRequest::new(query)
        .with_strategy(Strategy::LexicalOnly)
        .with_usage(emission);
    let result = retriever.search(&request);
    assert!(!result.results.is_empty());

    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    assert_eq!(payload["query"], serde_json::json!(query));
    assert_eq!(
        payload["n_results"],
        serde_json::json!(result.results.len())
    );
    assert_eq!(payload["n_candidates"], serde_json::json!(1));
    assert!(
        payload.get("empty_reason").is_none(),
        "an ok search carries no empty reason"
    );
}

#[test]
fn an_abstaining_search_carries_the_empty_reason_and_zero_counts() {
    let _guard = env_guard();
    let scratch = Scratch::new("threading-abstain");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let records = RecordSet::new(vec![]);
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let request = SearchRequest::new("consulta sin candidatos").with_usage(emission);
    let result = retriever.search(&request);
    assert!(result.abstained);

    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    assert_eq!(
        payload["query"],
        serde_json::json!("consulta sin candidatos")
    );
    assert_eq!(payload["n_results"], serde_json::json!(0));
    assert_eq!(payload["n_candidates"], serde_json::json!(0));
    assert_eq!(
        payload["empty_reason"],
        serde_json::json!("low_lexical_signal")
    );
}

#[test]
fn the_query_text_is_truncated_to_two_hundred_chars() {
    let _guard = env_guard();
    let scratch = Scratch::new("threading-truncate");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let records = RecordSet::new(vec![]);
    let selector = RulePlanSelector::new();
    let clock = FixedClock::new(ts(1_000));
    let retriever = keyword_retriever(&selector, &records, &clock, Capabilities::keyword_only());
    let query = "x".repeat(250);
    let request = SearchRequest::new(&query).with_usage(emission);
    let _ = retriever.search(&request);

    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    let stored = payload["query"].as_str().expect("the query field");
    assert_eq!(
        stored.chars().count(),
        200,
        "the query text truncates at 200 chars (the Python contract)"
    );
    assert_eq!(stored, "x".repeat(200));
}

#[test]
fn an_emit_without_query_details_keeps_the_exact_old_payload_shape() {
    let _guard = env_guard();
    let scratch = Scratch::new("threading-old-shape");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    assert!(emission.emit(RecordKind::Query, RecordOutcome::Ok, "q1", &[], 1.0));
    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    for key in ["query", "n_results", "empty_reason", "n_candidates"] {
        assert!(
            payload.get(key).is_none(),
            "an emission without query details must not carry {key}"
        );
    }
}

// ---------------------------------------------------------------------------
// Conservative secret redaction of the persisted query text (T8 item 1):
// high-confidence secret-shaped tokens are replaced with `[REDACTED]` before
// the query rides in the payload; everything else stays verbatim (query
// mining depends on the text) and the 200-char truncation applies after
// redaction.
// ---------------------------------------------------------------------------

#[test]
fn secret_shaped_tokens_are_redacted_from_the_persisted_query_text() {
    let _guard = env_guard();
    let scratch = Scratch::new("redact-emission");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let query = "how to auth with sk-abc123456789xyz and ghp_aaaabbbbccccddddeeee \
                 plus xoxb-123456789012-345678901234-abcd and AKIAIOSFODNN7EXAMPLE \
                 and Bearer eyJhbGciOiJIUzI1NiJ9-secret and api_key=supersecretvalue99";
    assert!(emission.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Ok,
        "q-secret",
        &[],
        1.0,
        Some(&QueryDetails {
            query: Some(query.to_string()),
            ..QueryDetails::default()
        }),
    ));
    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    let stored = payload["query"].as_str().expect("the query field");
    for secret in [
        "sk-abc123456789xyz",
        "ghp_aaaabbbbccccddddeeee",
        "xoxb-123456789012-345678901234-abcd",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiJ9-secret",
        "supersecretvalue99",
    ] {
        assert!(
            !stored.contains(secret),
            "the persisted query must not carry the secret {secret:?}: {stored}"
        );
    }
    assert!(
        stored.contains("[REDACTED]"),
        "every matched span becomes [REDACTED]: {stored}"
    );
    // The benign framing around each secret stays verbatim: mining depends
    // on the query text.
    assert!(
        stored.starts_with("how to auth with "),
        "the benign text around the secrets stays verbatim: {stored}"
    );
    assert!(
        stored.contains(" and ") && stored.contains(" plus "),
        "the benign connective text stays verbatim: {stored}"
    );
}

#[test]
fn redact_query_secrets_covers_every_pattern_and_leaves_benign_text_verbatim() {
    // Provider-prefixed keys: sk-, ghp_, gho_, xox[baprs]-, AKIA.
    assert_eq!(
        redact_query_secrets("use sk-abc123456789xyz for auth"),
        "use [REDACTED] for auth"
    );
    assert_eq!(
        redact_query_secrets("token ghp_aaaabbbbccccddddeeee here"),
        "token [REDACTED] here"
    );
    assert_eq!(
        redact_query_secrets("token gho_aaaabbbbccccddddeeee here"),
        "token [REDACTED] here"
    );
    for prefix in ["xoxb", "xoxp", "xoxa", "xoxr", "xoxs"] {
        assert_eq!(
            redact_query_secrets(&format!("slack {prefix}-123456789012-abcdef done")),
            "slack [REDACTED] done",
            "the {prefix} token family must redact"
        );
    }
    assert_eq!(
        redact_query_secrets("aws AKIAIOSFODNN7EXAMPLE key"),
        "aws [REDACTED] key"
    );
    // Bearer tokens: the word and the separator stay, the token goes.
    assert_eq!(
        redact_query_secrets("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.sig done"),
        "Authorization: Bearer [REDACTED] done"
    );
    // key=value pairs whose key carries a secret token (case-insensitive).
    assert_eq!(
        redact_query_secrets("api_key=supersecretvalue99 end"),
        "api_key=[REDACTED] end"
    );
    assert_eq!(
        redact_query_secrets("password=hunter2two end"),
        "password=[REDACTED] end"
    );
    assert_eq!(
        redact_query_secrets("token=abc123456 end"),
        "token=[REDACTED] end"
    );
    assert_eq!(
        redact_query_secrets("client_secret=xyz987 end"),
        "client_secret=[REDACTED] end"
    );
    assert_eq!(
        redact_query_secrets("APIKEY=abc123456 end"),
        "APIKEY=[REDACTED] end"
    );
    // Benign queries stay byte-identical: mining depends on the text.
    for benign in [
        "how do I configure the widget?",
        "el servidor reinicia la cache",
        "sk-",
        "sk-abc",
        "The AKIA of the matter",
        "monkey=banana",
        "Bearer of the rings",
        "the bearer of bad news",
        "token=",
        "what is a gho_ thing",
        "a token of appreciation",
    ] {
        assert_eq!(
            redact_query_secrets(benign),
            benign,
            "the benign query {benign:?} must stay verbatim"
        );
    }
}

#[test]
fn redaction_applies_before_the_two_hundred_char_truncation() {
    let _guard = env_guard();
    let scratch = Scratch::new("redact-truncate");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    // A secret early in a long query: redaction replaces it, then the
    // 200-char truncation applies to the redacted text. The filler uses
    // non-hex chars so the ledger's own pre-existing blob redaction layer
    // (a separate concern) never fires on it.
    let query = format!("sk-abc123456789xyz {}", "x".repeat(250));
    assert!(emission.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Ok,
        "q-long",
        &[],
        1.0,
        Some(&QueryDetails {
            query: Some(query),
            ..QueryDetails::default()
        }),
    ));
    let payload: serde_json::Value =
        serde_json::from_str(ledger.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    let stored = payload["query"].as_str().expect("the query field");
    assert_eq!(
        stored.chars().count(),
        200,
        "the truncation still applies after redaction"
    );
    assert_eq!(
        stored,
        format!("[REDACTED] {}", "x".repeat(189)),
        "the redacted text truncates at 200 chars"
    );
    // A secret mid-query whose tail is truncated: the secret is still fully
    // redacted (redaction runs on the full text, before truncation).
    let scratch2 = Scratch::new("redact-truncate-mid");
    let path2 = scratch2.path("ledger.jsonl");
    let ledger2 = enabled_ledger(&path2);
    let emission2 = UsageEmission::new(Arc::clone(&ledger2), 2_000);
    // The secret is space-separated: a prefix glued inside a word
    // (`task-skill-...`) is deliberately not treated as a secret
    // (conservative posture, T8 item 1).
    let query2 = format!("{} sk-abc123456789xyz {}", "x".repeat(150), "z".repeat(100));
    assert!(emission2.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Ok,
        "q-mid",
        &[],
        1.0,
        Some(&QueryDetails {
            query: Some(query2),
            ..QueryDetails::default()
        }),
    ));
    let payload2: serde_json::Value =
        serde_json::from_str(ledger2.records()[0].raw_payload().expect("payload"))
            .expect("the payload must be JSON");
    let stored2 = payload2["query"].as_str().expect("the query field");
    assert_eq!(
        stored2,
        format!("{} [REDACTED] {}", "x".repeat(150), "z".repeat(38)),
        "a mid-query secret is fully redacted before truncation"
    );
    assert!(
        !stored2.contains("sk-"),
        "no raw secret survives truncation: {stored2}"
    );
}

// ---------------------------------------------------------------------------
// T9 redactor hardening (reviews R1-003 and R3-REDACT-PAIR-DELIM): an
// unterminated quoted value must not let the pair escape redaction, and an
// unquoted pair value stops at the first delimiter. T15 supersedes the `=`
// clause of R3-REDACT-PAIR-DELIM (R1-PAIR-DELIM-EQ / R3-REDACT-EQ-PARTIAL-
// LEAK): `=` no longer ends an unquoted value, so an '='-bearing secret
// value is fully redacted instead of leaking its tail.
// ---------------------------------------------------------------------------

#[test]
fn an_unterminated_quoted_secret_value_is_redacted_to_the_end_of_the_input() {
    // R1-003: a missing closing quote must not let the pair escape
    // redaction — the remainder of the input is the value and goes.
    assert_eq!(redact_query_secrets("token=\"abc"), "token=\"[REDACTED]");
    assert_eq!(redact_query_secrets("api_key='abc"), "api_key='[REDACTED]");
    // The remainder runs to the end of the input, not to a delimiter.
    assert_eq!(
        redact_query_secrets("token=\"abc and more text"),
        "token=\"[REDACTED]"
    );
    // Benign unterminated text stays untouched: the key gate blocks the
    // pair before the quote branch ever runs.
    assert_eq!(redact_query_secrets("note=\"abc"), "note=\"abc");
    assert_eq!(redact_query_secrets("she said \"hello"), "she said \"hello");
    // A terminated empty quoted value still carries nothing to redact.
    assert_eq!(redact_query_secrets("token=\"\""), "token=\"\"");
}

#[test]
fn an_unquoted_pair_value_stops_at_the_first_delimiter() {
    // T15 (closes R1-PAIR-DELIM-EQ / R3-REDACT-EQ-PARTIAL-LEAK, superseding
    // the `=` clause of T9's R3-REDACT-PAIR-DELIM): `=` no longer ends an
    // unquoted value, so the whole '='-bearing run is redacted and the
    // `=def` tail cannot leak.
    assert_eq!(redact_query_secrets("token=abc=def"), "token=[REDACTED]");
    // The quoted form is unaffected: the quoted branch owns the value.
    assert_eq!(
        redact_query_secrets("token=\"abc=def\""),
        "token=\"[REDACTED]\""
    );
    // The pre-existing delimiters keep working.
    assert_eq!(
        redact_query_secrets("token=abc;def"),
        "token=[REDACTED];def"
    );
}

#[test]
fn an_equals_bearing_pair_value_is_fully_redacted() {
    // T15 (R1-PAIR-DELIM-EQ / R3-REDACT-EQ-PARTIAL-LEAK): every shape of an
    // '='-bearing unquoted value under a secret key is fully redacted — the
    // emission side never emits a partial redaction whose tail survives.
    // Multiple '=' in the value.
    assert_eq!(redact_query_secrets("token=a=b=c"), "token=[REDACTED]");
    // A value that starts with '=' (the key gate sees `token==abc`).
    assert_eq!(redact_query_secrets("token==abc"), "token=[REDACTED]");
    // Base64-style '=' padding is part of the value and goes with it.
    assert_eq!(redact_query_secrets("token=YWJjZA=="), "token=[REDACTED]");
    // Whitespace still ends the value: the text after it stays verbatim.
    assert_eq!(
        redact_query_secrets("token=abc=def ghi"),
        "token=[REDACTED] ghi"
    );
    // The other delimiters still end the value.
    assert_eq!(
        redact_query_secrets("token=abc=def;ghi"),
        "token=[REDACTED];ghi"
    );
    // The quoted branch is unchanged: the quoted value keeps its quotes.
    assert_eq!(
        redact_query_secrets("password=\"a=b\" end"),
        "password=\"[REDACTED]\" end"
    );
    // A non-secret key is untouched: the key gate blocks the pair.
    assert_eq!(redact_query_secrets("note=abc=def"), "note=abc=def");
    // Two secret pairs in one query: each value is fully redacted.
    assert_eq!(
        redact_query_secrets("token=a=b password=c=d"),
        "token=[REDACTED] password=[REDACTED]"
    );
    // The trailing `key=` shape (empty value) is untouched: there is no
    // value to redact.
    assert_eq!(redact_query_secrets("token="), "token=");
    // A `bearer` scheme word glued to the value by '=' must not orphan its
    // token into a verbatim span: the value run truncates before the glued
    // scheme word, so the bearer span is processed on its own and the token
    // stays redacted (the differential check's shape).
    assert_eq!(
        redact_query_secrets("token=abc=bearer xyz12345678"),
        "token=[REDACTED]bearer [REDACTED]"
    );
    // The truncation only fires for a word-boundary scheme word: a value
    // merely containing `bearer` inside a longer word keeps the full run
    // (the trailing token is verbatim here exactly as it was before T15 —
    // no '=' is involved, so the old and new value runs agree).
    assert_eq!(
        redact_query_secrets("token=xbearer xyz12345678"),
        "token=[REDACTED] xyz12345678"
    );
    // A short token after the glued scheme word is prose, not a credential:
    // the run still truncates, the short token stays verbatim.
    assert_eq!(
        redact_query_secrets("token=abc=bearer short"),
        "token=[REDACTED]bearer short"
    );
}
