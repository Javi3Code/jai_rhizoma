//! Independent verifier probes for T2/S5+S7 parsing (not part of the repo).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::ledger::{QueryMineOptions, TombstoneFilter, mine_queries, read_ledger};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn fixture(lines: &[String]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "probe-s5-obs-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("ledger.jsonl");
    std::fs::write(&path, lines.join("\n") + "\n").expect("write");
    path
}

fn rec(seq: u64, kind: &str, outcome: &str, raw: Option<serde_json::Value>, test: bool) -> String {
    let mut value = serde_json::json!({
        "type": "record", "seq": seq, "epoch": 0, "run_id": "r", "version": "1.0.0",
        "started_at_ms": 1_698_796_800_000i64, "kind": kind, "outcome": outcome,
        "content_digest": "00", "raw_payload": raw.map(|v| v.to_string()), "pruned": false,
    });
    if test {
        value["test"] = serde_json::json!(true);
    }
    value.to_string()
}

/// S5: old records (no test field, payload without mining fields, null or
/// non-JSON payload) parse with all-None defaults.
#[test]
fn probe_old_records_parse_with_none_defaults() {
    let path = fixture(&[
        "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"r\",\"version\":\"1.0.0\",\"started_at_ms\":1698796800000}".to_string(),
        rec(0, "query", "ok", Some(serde_json::json!({"now_ms":1,"total_ms":2,"stage_latency_ms":{}})), false),
        rec(1, "query", "abstain", None, false),
        rec(2, "query", "ok", Some(serde_json::json!("not an object")), false),
    ]);
    let snapshot = read_ledger(&path).expect("read");
    let records = snapshot.records();
    let p0 = records[0].query_payload();
    assert!(
        p0.query.is_none()
            && p0.n_results.is_none()
            && p0.empty_reason.is_none()
            && p0.n_candidates.is_none()
    );
    let p1 = records[1].query_payload();
    assert!(p1.query.is_none() && p1.n_results.is_none());
    let p2 = records[2].query_payload();
    assert!(p2.query.is_none() && p2.n_results.is_none());
    assert!(
        !records.iter().any(|r| r.is_test()),
        "no test field reads as untagged"
    );
}

/// S5: mining excludes pruned records, honours empty-first sort, top and the
/// test filters.
#[test]
fn probe_mine_queries_sort_top_filters_and_pruned() {
    let path = fixture(&[
        "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"r\",\"version\":\"1.0.0\",\"started_at_ms\":1698796800000}".to_string(),
        rec(0, "query", "ok", Some(serde_json::json!({"query":"alpha","n_results":3})), false),
        rec(1, "query", "abstain", Some(serde_json::json!({"query":"beta","n_results":0,"empty_reason":"gap"})), false),
        rec(2, "query", "ok", Some(serde_json::json!({"query":"gamma","n_results":1})), true),
        rec(3, "query", "abstain", None, false),
        rec(4, "ingest", "ok", None, false),
    ]);
    let mut lines: Vec<String> = Vec::new();
    // rebuild with one pruned record
    let pruned = {
        let mut value: serde_json::Value = serde_json::from_str(&rec(
            5,
            "query",
            "ok",
            Some(serde_json::json!({"query":"delta","n_results":9})),
            false,
        ))
        .expect("json");
        value["pruned"] = serde_json::json!(true);
        value.to_string()
    };
    let _ = &mut lines;
    let text = std::fs::read_to_string(&path).expect("read");
    let text = text + &pruned + "\n";
    let path2 = {
        let dir = std::env::temp_dir().join(format!(
            "probe-s5-obs2-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let p = dir.join("ledger.jsonl");
        std::fs::write(&p, &text).expect("write");
        p
    };
    let snapshot = read_ledger(&path2).expect("read");
    let records = snapshot.records();

    // Default: append order, test excluded, pruned excluded.
    let rows = mine_queries(&records, &QueryMineOptions::default());
    let seqs: Vec<u64> = rows.iter().map(|r| r.seq()).collect();
    assert_eq!(seqs, vec![0, 1, 3], "pruned seq 5 and test seq 2 excluded");

    // Empty-first: seq 1 and 3 are empty (abstain), then seq 0 by append order.
    let rows = mine_queries(
        &records,
        &QueryMineOptions {
            sort_empty_first: true,
            ..Default::default()
        },
    );
    let seqs: Vec<u64> = rows.iter().map(|r| r.seq()).collect();
    assert_eq!(seqs, vec![1, 3, 0]);

    // top truncates after the sort.
    let rows = mine_queries(
        &records,
        &QueryMineOptions {
            sort_empty_first: true,
            top: Some(2),
            ..Default::default()
        },
    );
    let seqs: Vec<u64> = rows.iter().map(|r| r.seq()).collect();
    assert_eq!(seqs, vec![1, 3]);

    // --test keeps only test-tagged.
    let rows = mine_queries(
        &records,
        &QueryMineOptions {
            test_only: true,
            ..Default::default()
        },
    );
    let seqs: Vec<u64> = rows.iter().map(|r| r.seq()).collect();
    assert_eq!(seqs, vec![2]);

    // --include-test adds the test record.
    let rows = mine_queries(
        &records,
        &QueryMineOptions {
            include_test: true,
            ..Default::default()
        },
    );
    let seqs: Vec<u64> = rows.iter().map(|r| r.seq()).collect();
    assert_eq!(seqs, vec![0, 1, 2, 3]);

    // Carried fields.
    let rows = mine_queries(&records, &QueryMineOptions::default());
    let beta = rows.iter().find(|r| r.seq() == 1).expect("row 1");
    assert_eq!(beta.query(), Some("beta"));
    assert_eq!(beta.n_results(), Some(0));
    assert_eq!(beta.empty_reason(), Some("gap"));
}

/// S7: OR filters match any supplied filter; empty filter matches nothing.
#[test]
fn probe_tombstone_filter_or_combination() {
    let path = fixture(&[
        "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"r\",\"version\":\"1.0.0\",\"started_at_ms\":1698796800000}".to_string(),
        rec(0, "query", "ok", Some(serde_json::json!({"query":"alpha search"})), false),
        rec(1, "query", "ok", Some(serde_json::json!({"query":"beta query"})), true),
        rec(2, "query", "ok", Some(serde_json::json!({"query":"gamma"})), false),
    ]);
    let snapshot = read_ledger(&path).expect("read");
    let records = snapshot.records();
    let filter = TombstoneFilter {
        test: true,
        query_substring: Some("gamma".to_string()),
        before_started_at_ms: None,
    };
    let matched: Vec<u64> = records
        .iter()
        .filter(|r| filter.matches(r))
        .map(|r| r.seq())
        .collect();
    assert_eq!(
        matched,
        vec![1, 2],
        "OR: test record and query-substring record"
    );
    assert!(
        !TombstoneFilter::default().matches(&records[0]),
        "empty filter matches nothing"
    );
    let before = TombstoneFilter {
        before_started_at_ms: Some(1_698_796_800_001i64),
        ..Default::default()
    };
    let matched: Vec<u64> = records
        .iter()
        .filter(|r| before.matches(r))
        .map(|r| r.seq())
        .collect();
    assert_eq!(matched, vec![0, 1, 2], "strictly-before boundary");
}
