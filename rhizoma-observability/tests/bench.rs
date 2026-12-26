//! Benchmark harness (T4, S1/S2): deterministic per-epoch and per-version
//! percentiles over the persisted usage ledger. No clock, no randomness: the
//! harness reads the file the ledger wrote and every instant is data.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::RecordKind::{Ingest, Query, System};
use rhizoma_observability::RecordOutcome::{Abstain, Degraded, Error, Ok};
use rhizoma_observability::bench::{BenchTarget, resolve_bench_target};
use rhizoma_observability::{
    LedgerConfig, LedgerError, LedgerSnapshot, RecordKind, RecordOutcome, UsageLedger, read_ledger,
};

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-bench-{}-{}-{}",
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

fn enabled_ledger(path: &Path) -> UsageLedger {
    UsageLedger::new(LedgerConfig::new(path).with_enabled(true))
        .expect("an enabled ledger with a path must construct")
}

/// One T3-shaped raw payload: the instant, the total and the per-stage
/// latencies — the shape `rhizoma-retrieval`'s usage emission stores.
fn payload(stages: &[(&str, f64)]) -> String {
    let mut stage_latency = serde_json::Map::new();
    let mut total = 0.0;
    for (stage, ms) in stages {
        stage_latency.insert((*stage).to_string(), serde_json::json!(ms));
        total += ms;
    }
    serde_json::json!({
        "now_ms": 1_700_000_000_000_i64,
        "total_ms": total,
        "stage_latency_ms": stage_latency,
    })
    .to_string()
}

/// The seeded fixture ledger:
///
/// * epoch 0 (`run-a`, `2.0.0`): one ingest + four ok queries carrying
///   `fetch` latencies 10/20/30/40/50 and one abstaining query with no
///   payload;
/// * epoch 1 (`run-b`, `2.1.0`): one ok query with `recall` 5 + `rerank` 15,
///   one degraded query with `recall` 25, one malformed payload and one
///   payload-less system record;
/// * epoch 2 (`run-c`, `2.2.0`): opened but never recorded into.
fn seeded_snapshot(scratch: &Scratch) -> LedgerSnapshot {
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let t0 = 1_700_000_000_000_i64;
    ledger.open_epoch("run-a", "2.0.0", t0).unwrap();
    ledger
        .record(Ingest, Ok, "ingest-a", Some(&payload(&[("fetch", 10.0)])))
        .unwrap();
    for (index, ms) in [20.0, 30.0, 40.0, 50.0].iter().enumerate() {
        ledger
            .record(
                Query,
                Ok,
                &format!("query-a-{index}"),
                Some(&payload(&[("fetch", *ms)])),
            )
            .unwrap();
    }
    ledger
        .record(Query, Abstain, "query-a-abstain", None)
        .unwrap();
    let t1 = 1_700_000_100_000_i64;
    ledger.open_epoch("run-b", "2.1.0", t1).unwrap();
    ledger
        .record(
            Query,
            Ok,
            "query-b",
            Some(&payload(&[("recall", 5.0), ("rerank", 15.0)])),
        )
        .unwrap();
    ledger
        .record(
            Query,
            Degraded,
            "query-b-degraded",
            Some(&payload(&[("recall", 25.0)])),
        )
        .unwrap();
    ledger
        .record(Query, Error, "query-b-broken", Some("not json"))
        .unwrap();
    ledger.record(System, Ok, "system-b", None).unwrap();
    ledger
        .open_epoch("run-c", "2.2.0", 1_700_000_200_000)
        .unwrap();
    read_ledger(&path).expect("the seeded ledger must read back")
}

#[test]
fn percentile_values_are_exact_on_the_seeded_ledger() {
    let scratch = Scratch::new("percentiles");
    let snapshot = seeded_snapshot(&scratch);
    let epochs = rhizoma_observability::bench::benchmark_epochs(&snapshot);

    // Epoch 0: five `fetch` samples 10..=50 (nearest-rank percentiles).
    let epoch0 = &epochs[0];
    assert_eq!(epoch0.epoch(), 0);
    assert_eq!(epoch0.run_id(), "run-a");
    assert_eq!(epoch0.version(), "2.0.0");
    assert_eq!(epoch0.started_at_ms(), 1_700_000_000_000);
    assert_eq!(epoch0.records(), 6);
    assert_eq!(epoch0.payload_records(), 5);
    assert_eq!(epoch0.unparsed_payloads(), 0);
    assert_eq!(epoch0.counts_by_kind()[&RecordKind::Ingest], 1);
    assert_eq!(epoch0.counts_by_kind()[&RecordKind::Query], 5);
    assert_eq!(epoch0.counts_by_outcome()[&RecordOutcome::Ok], 5);
    assert_eq!(epoch0.counts_by_outcome()[&RecordOutcome::Abstain], 1);
    let fetch = &epoch0.stage_latency()["fetch"];
    assert_eq!(fetch.samples(), 5);
    assert_eq!(fetch.p50(), 30.0);
    assert_eq!(fetch.p95(), 50.0);
    assert_eq!(fetch.max(), 50.0);

    // Epoch 1: `recall` [5, 25], `rerank` [15], one malformed payload, one
    // payload-less record.
    let epoch1 = &epochs[1];
    assert_eq!(epoch1.records(), 4);
    assert_eq!(epoch1.payload_records(), 3);
    assert_eq!(epoch1.unparsed_payloads(), 1);
    assert_eq!(epoch1.counts_by_outcome()[&RecordOutcome::Ok], 2);
    assert_eq!(epoch1.counts_by_outcome()[&RecordOutcome::Degraded], 1);
    assert_eq!(epoch1.counts_by_outcome()[&RecordOutcome::Error], 1);
    let recall = &epoch1.stage_latency()["recall"];
    assert_eq!(recall.samples(), 2);
    assert_eq!(recall.p50(), 5.0);
    assert_eq!(recall.p95(), 25.0);
    assert_eq!(recall.max(), 25.0);
    let rerank = &epoch1.stage_latency()["rerank"];
    assert_eq!(rerank.samples(), 1);
    assert_eq!(rerank.p50(), 15.0);
    assert_eq!(rerank.p95(), 15.0);
    assert_eq!(rerank.max(), 15.0);

    // Epoch 2: opened but empty — every count zero, no latency at all.
    let epoch2 = &epochs[2];
    assert_eq!(epoch2.version(), "2.2.0");
    assert_eq!(epoch2.records(), 0);
    assert_eq!(epoch2.payload_records(), 0);
    assert!(epoch2.stage_latency().is_empty());
}

#[test]
fn versions_group_every_epoch_that_shares_the_version() {
    let scratch = Scratch::new("versions");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    for (run, instant) in [("run-a", 1_000_i64), ("run-b", 2_000)] {
        ledger.open_epoch(run, "3.0.0", instant).unwrap();
        ledger
            .record(
                Query,
                Ok,
                &format!("q-{run}"),
                Some(&payload(&[("fetch", 7.0)])),
            )
            .unwrap();
    }
    let snapshot = read_ledger(&path).unwrap();
    let versions = rhizoma_observability::bench::benchmark_versions(&snapshot);
    assert_eq!(versions.len(), 1);
    let version = &versions[0];
    assert_eq!(version.version(), "3.0.0");
    assert_eq!(version.epochs(), 2);
    assert_eq!(version.records(), 2);
    assert_eq!(version.payload_records(), 2);
    let fetch = &version.stage_latency()["fetch"];
    assert_eq!(fetch.samples(), 2);
    assert_eq!(fetch.p50(), 7.0);
    assert_eq!(fetch.p95(), 7.0);
    assert_eq!(fetch.max(), 7.0);
}

#[test]
fn ordering_is_deterministic_and_repeatable() {
    let scratch = Scratch::new("ordering");
    let snapshot = seeded_snapshot(&scratch);
    let first = rhizoma_observability::bench::benchmark_epochs(&snapshot);
    let second = rhizoma_observability::bench::benchmark_epochs(&snapshot);
    assert_eq!(
        first, second,
        "the harness is pure: the same ledger reads identically"
    );
    let epoch_order: Vec<u64> = first.iter().map(|epoch| epoch.epoch()).collect();
    assert_eq!(
        epoch_order,
        vec![0, 1, 2],
        "epochs are ordered by epoch index"
    );
    let versions = rhizoma_observability::bench::benchmark_versions(&snapshot);
    let version_order: Vec<&str> = versions.iter().map(|version| version.version()).collect();
    assert_eq!(version_order, vec!["2.0.0", "2.1.0", "2.2.0"]);
}

#[test]
fn an_empty_ledger_benchmarks_to_nothing_without_panicking() {
    let scratch = Scratch::new("empty");
    let missing = scratch.path("absent.jsonl");
    let snapshot = read_ledger(&missing).expect("a missing ledger reads as empty");
    assert!(snapshot.records().is_empty());
    let epochs = rhizoma_observability::bench::benchmark_epochs(&snapshot);
    assert!(epochs.is_empty());
    let versions = rhizoma_observability::bench::benchmark_versions(&snapshot);
    assert!(versions.is_empty());
    assert_eq!(resolve_bench_target(&snapshot, "0"), None);
    assert_eq!(resolve_bench_target(&snapshot, "2.0.0"), None);

    // An existing but empty file behaves the same way.
    fs::write(scratch.path("empty.jsonl"), "").unwrap();
    let snapshot = read_ledger(&scratch.path("empty.jsonl")).unwrap();
    assert!(rhizoma_observability::bench::benchmark_epochs(&snapshot).is_empty());
}

#[test]
fn a_malformed_ledger_is_refused_by_the_reader_the_harness_inherits() {
    let scratch = Scratch::new("malformed");
    fs::write(scratch.path("broken.jsonl"), "this is not a ledger line\n").unwrap();
    let error = read_ledger(&scratch.path("broken.jsonl")).expect_err("malformed must refuse");
    assert!(matches!(error, LedgerError::Encoding(_)));
}

#[test]
fn comparison_deltas_read_a_usage_change_as_before_after() {
    let scratch = Scratch::new("comparison");
    let snapshot = seeded_snapshot(&scratch);

    // Two versions: 2.0.0 before, 2.1.0 after.
    let before_target = resolve_bench_target(&snapshot, "2.0.0").expect("version target");
    let after_target = resolve_bench_target(&snapshot, "2.1.0").expect("version target");
    assert_eq!(before_target, BenchTarget::Version("2.0.0".to_string()));
    let before = rhizoma_observability::bench::bench_target(&snapshot, &before_target).unwrap();
    let after = rhizoma_observability::bench::bench_target(&snapshot, &after_target).unwrap();
    let comparison = rhizoma_observability::bench::compare_bench_groups(&before, &after);
    assert_eq!(comparison.delta().records(), -2);
    assert_eq!(
        comparison.delta().counts_by_kind()[&RecordKind::Ingest].delta(),
        -1
    );
    assert_eq!(
        comparison.delta().counts_by_kind()[&RecordKind::Query].delta(),
        -2
    );
    assert_eq!(
        comparison.delta().counts_by_outcome()[&RecordOutcome::Ok].delta(),
        -3
    );
    // `fetch` only existed before; `recall` only after: no percentile delta
    // is invented across an absent side.
    let fetch_delta = &comparison.delta().stage_latency()["fetch"];
    assert!(fetch_delta.before().is_some());
    assert!(fetch_delta.after().is_none());
    assert!(fetch_delta.p50().is_none());
    let recall_delta = &comparison.delta().stage_latency()["recall"];
    assert!(recall_delta.before().is_none());
    assert!(recall_delta.after().is_some());
    assert!(recall_delta.p50().is_none());

    // Two epochs by index: epoch 0 before, epoch 1 after.
    let epoch0 = resolve_bench_target(&snapshot, "0").expect("epoch target");
    let epoch1 = resolve_bench_target(&snapshot, "1").expect("epoch target");
    assert_eq!(epoch0, BenchTarget::Epoch(0));
    assert_eq!(epoch1, BenchTarget::Epoch(1));
    let before = rhizoma_observability::bench::bench_target(&snapshot, &epoch0).unwrap();
    let after = rhizoma_observability::bench::bench_target(&snapshot, &epoch1).unwrap();
    let comparison = rhizoma_observability::bench::compare_bench_groups(&before, &after);
    assert_eq!(comparison.delta().records(), -2);
    // `rerank` [15] after, absent before; `fetch` present only before.
    let rerank_delta = &comparison.delta().stage_latency()["rerank"];
    assert!(rerank_delta.before().is_none());
    assert_eq!(rerank_delta.after().unwrap().p50(), 15.0);
    assert!(rerank_delta.p50().is_none());
}

#[test]
fn comparison_percentiles_delta_when_both_sides_carry_the_stage() {
    let scratch = Scratch::new("delta-both");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(Query, Ok, "q1", Some(&payload(&[("fetch", 10.0)])))
        .unwrap();
    ledger
        .record(Query, Ok, "q2", Some(&payload(&[("fetch", 30.0)])))
        .unwrap();
    ledger.open_epoch("run-b", "2.0.0", 2_000).unwrap();
    ledger
        .record(Query, Ok, "q3", Some(&payload(&[("fetch", 20.0)])))
        .unwrap();
    ledger
        .record(Query, Ok, "q4", Some(&payload(&[("fetch", 40.0)])))
        .unwrap();
    let snapshot = read_ledger(&path).unwrap();
    let before = rhizoma_observability::bench::bench_target(
        &snapshot,
        &resolve_bench_target(&snapshot, "1.0.0").unwrap(),
    )
    .unwrap();
    let after = rhizoma_observability::bench::bench_target(
        &snapshot,
        &resolve_bench_target(&snapshot, "2.0.0").unwrap(),
    )
    .unwrap();
    let comparison = rhizoma_observability::bench::compare_bench_groups(&before, &after);
    let fetch = &comparison.delta().stage_latency()["fetch"];
    // Nearest-rank p50 of [10, 30] is 10 and of [20, 40] is 20: the delta
    // reads 10 on both the median and the maximum.
    assert_eq!(fetch.before().unwrap().p50(), 10.0);
    assert_eq!(fetch.after().unwrap().p50(), 20.0);
    assert_eq!(fetch.p50(), Some(10.0));
    assert_eq!(fetch.before().unwrap().max(), 30.0);
    assert_eq!(fetch.after().unwrap().max(), 40.0);
    assert_eq!(fetch.max(), Some(10.0));
}

#[test]
fn target_resolution_is_epoch_index_first_then_version() {
    let scratch = Scratch::new("resolve");
    let snapshot = seeded_snapshot(&scratch);
    assert_eq!(
        resolve_bench_target(&snapshot, "0"),
        Some(BenchTarget::Epoch(0))
    );
    assert_eq!(
        resolve_bench_target(&snapshot, "2"),
        Some(BenchTarget::Epoch(2))
    );
    assert_eq!(
        resolve_bench_target(&snapshot, "2.1.0"),
        Some(BenchTarget::Version("2.1.0".to_string()))
    );
    assert_eq!(resolve_bench_target(&snapshot, "9"), None);
    assert_eq!(resolve_bench_target(&snapshot, "nope"), None);
    assert_eq!(resolve_bench_target(&snapshot, ""), None);
    assert_eq!(
        resolve_bench_target(&snapshot, " 1 "),
        Some(BenchTarget::Epoch(1)),
        "sides are trimmed like every other option value"
    );
}

#[test]
fn bench_summaries_skip_pruned_records() {
    let scratch = Scratch::new("pruned-skip");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let t0 = 1_700_000_000_000_i64;
    ledger.open_epoch("run-a", "2.0.0", t0).unwrap();
    let live = serde_json::json!({
        "now_ms": t0,
        "total_ms": 10.0,
        "stage_latency_ms": {"fetch": 10.0},
        "query": "live query",
    })
    .to_string();
    let doomed = serde_json::json!({
        "now_ms": t0,
        "total_ms": 90.0,
        "stage_latency_ms": {"fetch": 90.0},
        "query": "doomed query",
    })
    .to_string();
    ledger.record(Query, Ok, "q-live", Some(&live)).unwrap();
    ledger.record(Query, Ok, "q-doomed", Some(&doomed)).unwrap();
    // Tombstone the second record through the S7 filter pass.
    let report = ledger
        .tombstone(&rhizoma_observability::ledger::TombstoneFilter {
            query_substring: Some("doomed".to_string()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(report.tombstoned(), 1);

    let snapshot = read_ledger(&path).expect("the ledger must read back");
    let epochs = rhizoma_observability::bench::benchmark_epochs(&snapshot);
    assert_eq!(epochs.len(), 1);
    assert_eq!(
        epochs[0].records(),
        1,
        "the pruned record is skipped by the epoch summary"
    );
    assert_eq!(epochs[0].counts_by_outcome()[&RecordOutcome::Ok], 1);
    let fetch = &epochs[0].stage_latency()["fetch"];
    assert_eq!(fetch.samples(), 1);
    assert_eq!(fetch.max(), 10.0, "the pruned record's latency is skipped");

    let versions = rhizoma_observability::bench::benchmark_versions(&snapshot);
    assert_eq!(versions[0].records(), 1);

    let epoch_target =
        rhizoma_observability::bench::bench_target(&snapshot, &BenchTarget::Epoch(0)).unwrap();
    assert_eq!(epoch_target.records(), 1);
    let version_target = rhizoma_observability::bench::bench_target(
        &snapshot,
        &BenchTarget::Version("2.0.0".to_string()),
    )
    .unwrap();
    assert_eq!(version_target.records(), 1);
}
