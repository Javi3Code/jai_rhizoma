//! Usage emission seam (usage-telemetry T3, specs S3 and S6): when the caller
//! hands a context assembly a [`UsageEmission`] handle, the call appends one
//! best-effort usage record (kind `context`, packet-derived outcome, packet
//! digest only, caller-supplied instant and scopes). An absent handle keeps
//! emission inert; every ledger refusal is swallowed and never fails the
//! assembly.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_context::{
    ContextItem, HeuristicTokenCounter, PackConfig, TokenBudget, UsageEmission, build_context,
    build_context_with, build_context_with_usage, build_context_with_usage_and_config,
};
use rhizoma_domain::MemoryId;
use rhizoma_observability::{LedgerConfig, RecordKind, RecordOutcome, UsageLedger, digest_hex};

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-context-usage-{}-{}-{}",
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

fn items() -> Vec<ContextItem> {
    vec![
        ContextItem::new("el servidor reinicia la cache")
            .with_id(MemoryId::new("r1").expect("valid id"))
            .with_score(0.9),
        ContextItem::new("el servidor reinicia la cache lentamente")
            .with_id(MemoryId::new("r2").expect("valid id"))
            .with_score(0.4),
    ]
}

#[test]
fn an_enabled_ledger_receives_one_context_record_per_call_with_digest_and_no_raw_text() {
    let scratch = Scratch::new("enabled");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000)
        .with_agent_scope("agent-1")
        .with_workspace_scope("ws-1");

    let bundle = build_context_with_usage(&items(), TokenBudget::new(100), Some(&emission));
    assert!(!bundle.is_empty(), "the packet must carry items");

    // Exactly one record per call, with the context kind and the derived outcome.
    let entries = ledger.records();
    assert_eq!(entries.len(), 1, "one usage event per context call");
    let entry = &entries[0];
    assert_eq!(entry.kind(), RecordKind::Context);
    assert_eq!(entry.outcome(), RecordOutcome::Ok);
    assert_eq!(entry.content_digest(), digest_hex(&bundle.text));

    // The raw payload carries the caller-supplied instant and scopes.
    let payload: serde_json::Value =
        serde_json::from_str(entry.raw_payload().expect("the payload must be present"))
            .expect("the raw payload must be JSON");
    assert_eq!(payload["now_ms"], serde_json::json!(2_000));
    assert_eq!(payload["agent_scope"], serde_json::json!("agent-1"));
    assert_eq!(payload["workspace_scope"], serde_json::json!("ws-1"));

    // The ledger file: the epoch line plus the record line; the packed content
    // is nowhere in the file and the digest is.
    let text = fs::read_to_string(&path).expect("the ledger file must exist");
    assert!(
        !text.contains("el servidor reinicia la cache"),
        "raw content text must never reach the file"
    );
    assert!(
        text.contains(&digest_hex(&bundle.text)),
        "the digest must be stored"
    );
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    assert_eq!(lines.len(), 2, "one epoch line and one record line");
}

#[test]
fn the_outcome_is_derived_from_the_packet() {
    // Empty candidate set: nothing to assemble, the call abstains by design.
    let scratch = Scratch::new("abstain");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let bundle = build_context_with_usage(&[], TokenBudget::new(100), Some(&emission));
    assert!(bundle.is_empty());
    let entries = ledger.records();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].outcome(), RecordOutcome::Abstain);

    // A pinned floor that overruns the budget completes in a degraded mode.
    let scratch = Scratch::new("degraded");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let pinned = vec![ContextItem::new("uno dos tres cuatro cinco seis").with_pinned(true)];
    let bundle = build_context_with_usage(&pinned, TokenBudget::new(1), Some(&emission));
    assert!(bundle.over_budget());
    let entries = ledger.records();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].outcome(), RecordOutcome::Degraded);
}

#[test]
fn an_absent_handle_is_inert_and_the_call_still_succeeds() {
    let scratch = Scratch::new("inert");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    // The plain entry point never writes.
    let plain = build_context(&items(), TokenBudget::new(100));
    assert!(!plain.is_empty());

    // An explicit `None` handle behaves identically to the plain entry point.
    let bundle = build_context_with_usage(&items(), TokenBudget::new(100), None);
    assert_eq!(bundle, plain);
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
    assert!(!emission.emit(
        RecordKind::Context,
        RecordOutcome::Ok,
        "contenido",
        &[],
        0.0,
    ));

    let bundle = build_context_with_usage(&items(), TokenBudget::new(100), Some(&emission));
    assert!(!bundle.is_empty(), "the assembly must not fail");
    assert!(
        ledger.records().is_empty(),
        "a disabled ledger records nothing"
    );
    assert!(!path.exists(), "a disabled ledger writes nothing");
}

#[test]
fn the_config_aware_seam_keeps_the_callers_packing_config() {
    let scratch = Scratch::new("config-aware");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);

    // A non-default packing config: the section ID line is dropped.
    let config = PackConfig { include_ids: false };
    let plain = build_context_with(
        &items(),
        TokenBudget::new(100),
        &HeuristicTokenCounter,
        &config,
    );
    assert!(
        !plain.text.contains("ID:"),
        "the non-default config drops the ID line: {}",
        plain.text
    );

    // usage = None: identical to the plain path with the same config.
    let inert = build_context_with_usage_and_config(
        &items(),
        TokenBudget::new(100),
        &HeuristicTokenCounter,
        &config,
        None,
    );
    assert_eq!(
        inert, plain,
        "usage = None keeps the caller's packing config"
    );

    // usage = Some: the same bundle, plus exactly one record.
    let recorded = build_context_with_usage_and_config(
        &items(),
        TokenBudget::new(100),
        &HeuristicTokenCounter,
        &config,
        Some(&emission),
    );
    assert_eq!(
        recorded, plain,
        "usage = Some keeps the caller's packing config"
    );
    assert_eq!(ledger.records().len(), 1, "one usage event per call");

    // The shipped-default entry point stays byte-identical to the default config.
    let default_config = PackConfig::default();
    assert!(default_config.include_ids);
    let with_defaults = build_context_with_usage(&items(), TokenBudget::new(100), Some(&emission));
    let plain_defaults = build_context_with(
        &items(),
        TokenBudget::new(100),
        &HeuristicTokenCounter,
        &default_config,
    );
    assert_eq!(with_defaults, plain_defaults);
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
        !emission.emit(
            RecordKind::Context,
            RecordOutcome::Ok,
            "contenido",
            &[],
            0.0
        ),
        "a storage failure must be reported as not landed, never as success"
    );

    let bundle = build_context_with_usage(&items(), TokenBudget::new(100), Some(&emission));
    assert!(
        !bundle.is_empty(),
        "the assembly must not fail on a ledger error"
    );
    assert!(
        ledger.records().is_empty(),
        "a failed append must not advance the counters"
    );
}
