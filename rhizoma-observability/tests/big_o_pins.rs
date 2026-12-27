//! Big-O pins (T4, S1/S2): the ledger's maintained aggregates stay
//! byte-identical to a fresh `build_aggregates` over the same record set.
//! The oracle is `aggregates_over` — the unchanged explicit-set variant the
//! CLI parity (S2/S3) relies on — compared against the O(1)
//! [`UsageLedger::aggregates`] after every path that can change the record
//! set: recording across epochs, an empty epoch, pruning, tombstoning, the
//! combined prune+tombstone pass, reopen and rotation.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::ledger::{TombstoneFilter, aggregates_over};
use rhizoma_observability::{
    LedgerConfig, MAX_BOUND_BYTES, RecordKind, RecordOutcome, UsageLedger,
};

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-big-o-pins-{}-{}-{}",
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

/// The pin itself: the maintained aggregates equal a fresh build over the
/// same epochs and records, at every point of the lifecycle.
fn assert_aggregates_match_fresh_build(ledger: &UsageLedger, context: &str) {
    let maintained = ledger.aggregates();
    let fresh = aggregates_over(&ledger.epochs(), &ledger.records());
    assert_eq!(
        maintained, fresh,
        "the maintained aggregates must stay byte-identical to a fresh build {context}"
    );
}

#[test]
fn an_empty_ledger_reads_empty_aggregates() {
    let scratch = Scratch::new("empty");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    assert!(ledger.aggregates().is_empty());
    assert_aggregates_match_fresh_build(&ledger, "on an empty ledger");
}

#[test]
fn maintained_aggregates_match_a_fresh_build_across_every_record_set_path() {
    let scratch = Scratch::new("parity");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    // Epoch 0: every kind and outcome; epoch 1 stays empty, so the zero
    // aggregate of a record-less epoch is pinned too.
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i1", Some("alpha"))
        .unwrap();
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Abstain,
            "q1",
            Some(&serde_json::json!({"query": "beta"}).to_string()),
        )
        .unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Error, "q2", None)
        .unwrap();
    ledger
        .record(RecordKind::Context, RecordOutcome::Degraded, "c1", None)
        .unwrap();
    ledger
        .record(RecordKind::System, RecordOutcome::Ok, "s1", None)
        .unwrap();
    ledger.open_epoch("run-b", "1.1.0", 2_000).unwrap();
    assert_aggregates_match_fresh_build(&ledger, "after recording across two epochs");

    // Tombstone: flips `pruned` on the matching live records (before any
    // strip, so the payload the filter matches is still present).
    let filter = TombstoneFilter {
        query_substring: Some("beta".to_string()),
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone(&filter).unwrap().tombstoned(), 1);
    assert_aggregates_match_fresh_build(&ledger, "after tombstone");

    // Prune: flips `pruned` and strips payloads; the aggregates must not
    // move — pruning never loses totals.
    ledger.prune_raw_payloads(3).unwrap();
    assert_aggregates_match_fresh_build(&ledger, "after prune_raw_payloads");

    // Combined pass: strip below the boundary AND tombstone in one rewrite.
    let filter = TombstoneFilter {
        before_started_at_ms: Some(1_500),
        ..TombstoneFilter::default()
    };
    ledger.prune_with_tombstones(2, &filter).unwrap();
    assert_aggregates_match_fresh_build(&ledger, "after prune_with_tombstones");

    // Reopen: the maintained counters rebuild from the persisted file and
    // still match a fresh build over the reloaded records.
    drop(ledger);
    let reopened = enabled_ledger(&path);
    assert_aggregates_match_fresh_build(&reopened, "after reopen");

    // Recording after a reopen keeps the counters aligned.
    reopened
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i2", None)
        .unwrap();
    assert_aggregates_match_fresh_build(&reopened, "after recording into a reopened ledger");
}

#[test]
fn maintained_aggregates_survive_rotation() {
    let scratch = Scratch::new("rotation");
    let path = scratch.path("ledger.jsonl");
    let config = LedgerConfig {
        ledger_enabled: true,
        ledger_path: Some(path.clone()),
        max_raw_payload_bytes: MAX_BOUND_BYTES,
    };
    let ledger = UsageLedger::new(config).expect("an enabled ledger with a path must construct");
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "q1",
            Some(&"x".repeat(MAX_BOUND_BYTES)),
        )
        .unwrap();
    // The next write rotates the oversized file into a dated sibling; the
    // in-memory record set (and with it the aggregates) is untouched.
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i1", None)
        .unwrap();
    assert_aggregates_match_fresh_build(&ledger, "after rotation");

    // The rotation actually happened: exactly one dated sibling exists.
    let siblings: Vec<PathBuf> = fs::read_dir(&scratch.0)
        .expect("the scratch directory must be listable")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|entry| {
            entry
                .file_name()
                .map(|name| name.to_string_lossy().starts_with("ledger.jsonl."))
                .unwrap_or(false)
        })
        .collect();
    assert_eq!(siblings.len(), 1, "the oversized file must have rotated");
}
