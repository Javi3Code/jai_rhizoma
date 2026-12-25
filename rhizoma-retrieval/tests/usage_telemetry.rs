//! Usage emission seam (usage-telemetry T3, specs S3 and S6): when the caller
//! hands a search a [`UsageEmission`] handle, each search appends one
//! best-effort usage record (kind `query`, derived outcome, query digest only,
//! per-stage latencies, caller-supplied instant and scopes). An absent handle
//! keeps emission inert; every ledger refusal is swallowed and never fails the
//! search.

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_domain::{FixedClock, MemoryKind};
use rhizoma_observability::{LedgerConfig, RecordKind, RecordOutcome, UsageLedger, digest_hex};
use rhizoma_retrieval::{
    Capabilities, RecordSet, Retriever, RulePlanSelector, SearchRequest, Strategy, UsageEmission,
};

use common::{FailingRecords, candidate, ts};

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
fn an_enabled_ledger_receives_one_query_record_per_search_with_digest_and_no_raw_text() {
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
    // latencies and the scopes — never the query text.
    let payload: serde_json::Value =
        serde_json::from_str(entry.raw_payload().expect("the payload must be present"))
            .expect("the raw payload must be JSON");
    assert_eq!(payload["now_ms"], serde_json::json!(2_000));
    assert_eq!(payload["agent_scope"], serde_json::json!("agent-1"));
    assert_eq!(payload["workspace_scope"], serde_json::json!("ws-1"));
    let latencies = payload["stage_latency_ms"]
        .as_object()
        .expect("stage latencies must be an object");
    assert!(latencies.contains_key("plan"));
    assert!(latencies.contains_key("candidates"));
    assert!(latencies.contains_key("select"));

    // The ledger file: the epoch line plus the record line; the query text is
    // nowhere in the file and the digest is.
    let text = fs::read_to_string(&path).expect("the ledger file must exist");
    assert!(
        !text.contains(query),
        "raw query text must never reach the file"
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
