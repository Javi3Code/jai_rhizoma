//! Independent verifier probes for T2/S5 (not part of the repo).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::{LedgerConfig, RecordKind, RecordOutcome, UsageLedger};
use rhizoma_retrieval::telemetry::{QueryDetails, UsageEmission};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn scratch_ledger(label: &str) -> (PathBuf, Arc<UsageLedger>) {
    let dir = std::env::temp_dir().join(format!(
        "probe-s5-{}-{}-{}",
        label,
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("ledger.jsonl");
    let ledger =
        Arc::new(UsageLedger::new(LedgerConfig::new(&path).with_enabled(true)).expect("ledger"));
    ledger
        .open_epoch("run-probe", "0.0.0", 1_000)
        .expect("epoch");
    (path, ledger)
}

fn payload_of(ledger: &UsageLedger) -> serde_json::Value {
    serde_json::from_str(ledger.records()[0].raw_payload().expect("payload")).expect("json")
}

/// S5: truncation is char-safe, never byte-cut: a multibyte query longer than
/// 200 chars stores exactly the first 200 chars.
#[test]
fn probe_query_truncation_is_char_safe_not_byte_cut() {
    let (_path, ledger) = scratch_ledger("truncate");
    // 250 chars: 150 two-byte 'ñ' followed by 100 four-byte '🦉'.
    let query: String = "ñ".repeat(150) + &"🦉".repeat(100);
    assert_eq!(query.chars().count(), 250);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let details = QueryDetails {
        query: Some(query.clone()),
        n_results: Some(0),
        empty_reason: Some("no_candidates".to_string()),
        n_candidates: Some(0),
    };
    assert!(emission.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Abstain,
        "content",
        &[],
        1.0,
        Some(&details)
    ));
    let stored = payload_of(&ledger)["query"]
        .as_str()
        .expect("query field")
        .to_string();
    let expected: String = query.chars().take(200).collect();
    assert_eq!(stored, expected, "stored query must be the first 200 chars");
    assert_eq!(stored.chars().count(), 200);
    // 150 'ñ' + 50 '🦉' = 200 chars: a byte-cut at 200 bytes would land
    // mid-'ñ' (300 bytes of 'ñ' alone), which this char-safe bound avoids.
    assert!(
        stored.ends_with('🦉'),
        "truncation lands on a char boundary"
    );
}

/// S5: an emission without details keeps the byte-identical old payload shape.
#[test]
fn probe_emit_without_details_is_byte_identical_old_shape() {
    let (_p1, l1) = scratch_ledger("oldshape-a");
    let (_p2, l2) = scratch_ledger("oldshape-b");
    let latencies: Vec<(String, f64)> = vec![("retrieve".to_string(), 1.5)];
    let e1 = UsageEmission::new(Arc::clone(&l1), 2_000).with_agent_scope("a1");
    let e2 = UsageEmission::new(Arc::clone(&l2), 2_000).with_agent_scope("a1");
    assert!(e1.emit(RecordKind::Query, RecordOutcome::Ok, "q", &latencies, 2.0));
    assert!(e2.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Ok,
        "q",
        &latencies,
        2.0,
        None
    ));
    let raw1 = l1.records()[0].raw_payload().expect("payload").to_string();
    let raw2 = l2.records()[0].raw_payload().expect("payload").to_string();
    assert_eq!(
        raw1, raw2,
        "emit() and emit_with_query_details(None) must be byte-identical"
    );
    // The old shape, pinned literally (no mining keys at all).
    assert_eq!(
        raw1,
        "{\"now_ms\":2000,\"total_ms\":2,\"stage_latency_ms\":{\"retrieve\":1.5},\"agent_scope\":\"a1\"}"
    );
}

/// S5: additive fields ride in the payload only when supplied.
#[test]
fn probe_additive_fields_present_only_with_details() {
    let (_path, ledger) = scratch_ledger("additive");
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    let details = QueryDetails {
        query: Some("hello \"world\"\n".to_string()),
        n_results: Some(7),
        empty_reason: None,
        n_candidates: Some(42),
    };
    assert!(emission.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Ok,
        "q",
        &[],
        1.0,
        Some(&details)
    ));
    let payload = payload_of(&ledger);
    assert_eq!(payload["query"], serde_json::json!("hello \"world\"\n"));
    assert_eq!(payload["n_results"], serde_json::json!(7));
    assert_eq!(payload["n_candidates"], serde_json::json!(42));
    assert!(
        payload.get("empty_reason").is_none(),
        "None field is not written"
    );
}
