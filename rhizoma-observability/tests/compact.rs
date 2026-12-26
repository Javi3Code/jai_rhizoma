//! Compact aggregation (T3, S6): per (UTC day × record kind) aggregates over
//! the unpruned ledger records — counts, per-outcome counts, empty/degraded
//! rates and nearest-rank p50/p95 of `total_ms` — plus the compact archive
//! naming and the `--keep-days` purge pattern.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::ledger::TombstoneFilter;
use rhizoma_observability::{
    LEDGER_DISCLOSURE, LedgerConfig, RecordKind, RecordOutcome, UsageLedger, read_ledger,
};

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-compact-{}-{}-{}",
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

/// 2023-11-14T22:13:20Z and 2023-11-15T22:13:20Z in epoch milliseconds.
const DAY_ONE_MS: i64 = 1_700_000_000_000;
const DAY_TWO_MS: i64 = 1_700_086_400_000;

/// A two-day fixture ledger built through the public ledger API: day one
/// carries four live records (one of each outcome shape) plus one tombstoned
/// system record, day two carries two live records.
fn fixture_snapshot(scratch: &Scratch) -> rhizoma_observability::LedgerSnapshot {
    let path = scratch.path("usage-ledger.jsonl");
    let ledger = UsageLedger::new(LedgerConfig::new(&path).with_enabled(true))
        .expect("an enabled ledger with a path must construct");
    ledger
        .open_epoch("run-1", "2.0.0", DAY_ONE_MS)
        .expect("epoch 0");
    ledger
        .record(
            RecordKind::Ingest,
            RecordOutcome::Ok,
            "content-a",
            Some(r#"{"total_ms":10.0}"#),
        )
        .expect("record a");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "content-b",
            Some(r#"{"total_ms":30.0}"#),
        )
        .expect("record b");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Abstain,
            "content-c",
            Some(r#"{"total_ms":50.0}"#),
        )
        .expect("record c");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Degraded,
            "content-d",
            Some(r#"{"total_ms":100.0}"#),
        )
        .expect("record d");
    ledger
        .record(
            RecordKind::System,
            RecordOutcome::Ok,
            "content-e",
            Some(r#"{"query":"tombstone-me","total_ms":70.0}"#),
        )
        .expect("record e");
    ledger
        .open_epoch("run-2", "2.1.0", DAY_TWO_MS)
        .expect("epoch 1");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "content-f",
            Some(r#"{"total_ms":20.0}"#),
        )
        .expect("record f");
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "content-g", None)
        .expect("record g");
    let tombstoned = ledger
        .tombstone(&TombstoneFilter {
            test: false,
            query_substring: Some("tombstone-me".to_owned()),
            before_started_at_ms: None,
        })
        .expect("tombstone pass");
    assert_eq!(
        tombstoned.tombstoned(),
        1,
        "exactly the system record is tombstoned"
    );
    read_ledger(&path).expect("the fixture ledger reads back")
}

#[test]
fn compact_days_aggregates_per_utc_day_and_record_kind() {
    let scratch = Scratch::new("aggregate");
    let snapshot = fixture_snapshot(&scratch);
    let days = rhizoma_observability::compact::compact_days(&snapshot);

    assert_eq!(days.len(), 2, "one entry per UTC day");
    assert_eq!(days[0].day(), "2023-11-14");
    assert_eq!(days[1].day(), "2023-11-15");

    // Day one: four live records — ingest ok, query ok/abstain/degraded.
    let day_one = &days[0];
    assert_eq!(day_one.records(), 4);
    let mut expected_kinds = std::collections::BTreeMap::new();
    expected_kinds.insert(RecordKind::Ingest, 1);
    expected_kinds.insert(RecordKind::Query, 3);
    assert_eq!(day_one.counts_by_kind(), &expected_kinds);
    let mut expected_outcomes = std::collections::BTreeMap::new();
    expected_outcomes.insert(RecordOutcome::Ok, 2);
    expected_outcomes.insert(RecordOutcome::Abstain, 1);
    expected_outcomes.insert(RecordOutcome::Degraded, 1);
    assert_eq!(day_one.counts_by_outcome(), &expected_outcomes);
    assert!(
        (day_one.empty_rate() - 0.25).abs() < 1e-12,
        "1 abstain of 4"
    );
    assert!(
        (day_one.degraded_rate() - 0.25).abs() < 1e-12,
        "1 degraded of 4"
    );
    let total = day_one
        .total_ms()
        .expect("day one carries total_ms samples");
    assert_eq!(total.samples(), 4);
    // Nearest-rank over [10, 30, 50, 100]: p50 rank 2 -> 30, p95 rank 4 -> 100.
    assert!((total.p50() - 30.0).abs() < 1e-12);
    assert!((total.p95() - 100.0).abs() < 1e-12);

    // Day two: two live records, both ok, one sample.
    let day_two = &days[1];
    assert_eq!(day_two.records(), 2);
    assert_eq!(
        day_two.counts_by_outcome().get(&RecordOutcome::Ok),
        Some(&2)
    );
    assert_eq!(day_two.empty_rate(), 0.0);
    assert_eq!(day_two.degraded_rate(), 0.0);
    let total = day_two.total_ms().expect("day two carries one sample");
    assert_eq!(total.samples(), 1);
    assert!((total.p50() - 20.0).abs() < 1e-12);
    assert!((total.p95() - 20.0).abs() < 1e-12);
}

#[test]
fn compact_days_exclude_pruned_records() {
    let scratch = Scratch::new("pruned");
    let snapshot = fixture_snapshot(&scratch);
    let days = rhizoma_observability::compact::compact_days(&snapshot);
    let day_one = &days[0];
    // The tombstoned system record (total_ms 70.0) is excluded: no System
    // kind, and its sample never reaches the percentiles.
    assert_eq!(day_one.counts_by_kind().get(&RecordKind::System), None);
    let total = day_one.total_ms().expect("samples");
    assert_eq!(
        total.samples(),
        4,
        "the tombstoned record contributes no sample"
    );
    assert!((total.p95() - 100.0).abs() < 1e-12);
}

#[test]
fn default_archive_path_is_the_dated_sibling_of_the_ledger_stem() {
    let path = rhizoma_observability::compact::default_archive_path(
        Path::new("/tmp/x/usage-ledger.jsonl"),
        DAY_ONE_MS,
    );
    assert_eq!(
        path,
        PathBuf::from("/tmp/x/usage-ledger.compact-20231114T221320Z.json")
    );
}

#[test]
fn write_compact_archive_writes_the_json_document() {
    let scratch = Scratch::new("write");
    let ledger_path = scratch.path("usage-ledger.jsonl");
    let snapshot = fixture_snapshot(&scratch);
    let out = scratch.path("archive.json");
    rhizoma_observability::compact::write_compact_archive(&snapshot, &ledger_path, &out)
        .expect("the archive writes");
    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).expect("the archive exists")).unwrap();
    assert_eq!(
        document["schema"],
        rhizoma_observability::compact::COMPACT_SCHEMA_ID
    );
    assert_eq!(document["ledger"], ledger_path.display().to_string());
    assert_eq!(document["disclosure"], LEDGER_DISCLOSURE);
    let days = document["days"].as_array().expect("days array");
    assert_eq!(days.len(), 2);
    assert_eq!(days[0]["day"], "2023-11-14");
    assert_eq!(days[0]["records"], 4);
    assert_eq!(days[0]["counts_by_kind"]["query"], 3);
    assert_eq!(days[0]["counts_by_outcome"]["abstain"], 1);
    assert!((days[0]["empty_rate"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    assert_eq!(days[0]["total_ms"]["samples"], 4);
    assert!((days[0]["total_ms"]["p50"].as_f64().unwrap() - 30.0).abs() < 1e-12);
    assert!((days[0]["total_ms"]["p95"].as_f64().unwrap() - 100.0).abs() < 1e-12);
}

#[test]
fn purge_removes_only_compact_archives_older_than_the_keep_window() {
    let scratch = Scratch::new("purge");
    let ledger_name = "usage-ledger.jsonl";
    fs::write(scratch.path(ledger_name), "{}\n").expect("ledger file");
    // Compact archives: one old (2023-11-01), one recent (2023-11-13).
    let old_archive = "usage-ledger.compact-20231101T000000Z.json";
    let recent_archive = "usage-ledger.compact-20231113T000000Z.json";
    fs::write(scratch.path(old_archive), "{}").expect("old archive");
    fs::write(scratch.path(recent_archive), "{}").expect("recent archive");
    // Decoys that must never be purged: the rotation sibling, the ledger
    // itself, a non-stamp name, a different stem and a malformed stamp.
    let sibling = "usage-ledger.20231101T000000Z.jsonl";
    let non_stamp = "usage-ledger.compact-notastamp.json";
    let other_stem = "other.compact-20231101T000000Z.json";
    let bad_stamp = "usage-ledger.compact-20231101T000000.json";
    for name in [sibling, non_stamp, other_stem, bad_stamp] {
        fs::write(scratch.path(name), "{}").expect("decoy file");
    }

    let purged = rhizoma_observability::compact::purge_compact_archives(
        &scratch.path(ledger_name),
        5,
        DAY_ONE_MS,
    )
    .expect("the purge runs");
    assert_eq!(
        purged,
        vec![scratch.path(old_archive)],
        "only the old archive"
    );
    assert!(
        !scratch.path(old_archive).exists(),
        "the old archive is gone"
    );
    for name in [
        ledger_name,
        recent_archive,
        sibling,
        non_stamp,
        other_stem,
        bad_stamp,
    ] {
        assert!(scratch.path(name).exists(), "{name} must survive the purge");
    }

    // keep_days 0 purges every compact archive stamped before now.
    let purged = rhizoma_observability::compact::purge_compact_archives(
        &scratch.path(ledger_name),
        0,
        DAY_ONE_MS,
    )
    .expect("the purge runs");
    assert_eq!(purged, vec![scratch.path(recent_archive)]);
}
// ---------------------------------------------------------------------------
// Golden archive fixture (T8 item 8): the single-pass aggregation must keep
// the archive bytes identical for the same input. The golden pins the exact
// pretty-printed document the fixture snapshot produces; the ledger path is
// normalized to a placeholder because the scratch path carries the test pid.
// ---------------------------------------------------------------------------

#[test]
fn the_compact_archive_bytes_are_pinned_by_the_golden_fixture() {
    let scratch = Scratch::new("golden-archive");
    let snapshot = fixture_snapshot(&scratch);
    let ledger_path = scratch.path("usage-ledger.jsonl");
    let out = scratch.path("golden.json");
    rhizoma_observability::compact::write_compact_archive(&snapshot, &ledger_path, &out)
        .expect("the archive writes");
    let text = fs::read_to_string(&out).expect("the archive exists");
    let normalized = text.replace(
        &format!("\"ledger\": \"{}\"", ledger_path.display()),
        "\"ledger\": \"<ledger>\"",
    );
    let golden = golden_archive();
    assert_eq!(
        normalized, golden,
        "the compact archive bytes must stay identical for the same input \
         (single-pass aggregation, T8 item 8)"
    );
}

/// The golden archive document for [`fixture_snapshot`]: the exact
/// pretty-printed bytes the aggregation produces (keys in serde's canonical
/// order), with the ledger path normalized to `<ledger>` and the disclosure
/// interpolated from the constant. Any change to the aggregation output —
/// including a change in the single-pass rewrite (T8 item 8) — breaks this
/// pin.
fn golden_archive() -> String {
    format!(
        r#"{{
  "days": [
    {{
      "counts_by_kind": {{
        "ingest": 1,
        "query": 3
      }},
      "counts_by_outcome": {{
        "abstain": 1,
        "degraded": 1,
        "ok": 2
      }},
      "day": "2023-11-14",
      "degraded_rate": 0.25,
      "empty_rate": 0.25,
      "records": 4,
      "total_ms": {{
        "p50": 30.0,
        "p95": 100.0,
        "samples": 4
      }}
    }},
    {{
      "counts_by_kind": {{
        "ingest": 1,
        "query": 1
      }},
      "counts_by_outcome": {{
        "ok": 2
      }},
      "day": "2023-11-15",
      "degraded_rate": 0.0,
      "empty_rate": 0.0,
      "records": 2,
      "total_ms": {{
        "p50": 20.0,
        "p95": 20.0,
        "samples": 1
      }}
    }}
  ],
  "disclosure": "{LEDGER_DISCLOSURE}",
  "ledger": "<ledger>",
  "records": 6,
  "schema": "rhizoma-usage-compact/1"
}}
"#
    )
}
