//! Durable usage ledger (T1): append-only epoch-stamped records, digest-only
//! content, retention that never loses totals, and an inert disabled default.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::RecordKind::{Ingest, Query};
use rhizoma_observability::RecordOutcome as RO;
use rhizoma_observability::{
    LEDGER_DISCLOSURE, LedgerConfig, LedgerError, LedgerRecord, RecordKind, RecordOutcome,
    UsageLedger, digest_hex, read_ledger,
};
use std::sync::{Arc, Barrier};

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-ledger-{}-{}-{}",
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

fn file_lines(path: &Path) -> Vec<serde_json::Value> {
    let text = fs::read_to_string(path).expect("ledger file must exist");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("every ledger line must be JSON"))
        .collect()
}

#[test]
fn disabled_ledger_is_the_default_and_refuses_every_writer_loudly() {
    let scratch = Scratch::new("disabled");
    let path = scratch.path("ledger.jsonl");

    // The shipped default is disabled with no path.
    let default = LedgerConfig::default();
    assert!(!default.ledger_enabled);
    assert!(default.ledger_path.is_none());
    let ledger = UsageLedger::new(default).expect("a disabled ledger must construct");
    assert!(!ledger.is_enabled());

    // Every writing entry point refuses with the exact typed error and writes
    // nothing: no file is created, and reads stay empty.
    for result in [
        ledger.open_epoch("run-a", "1.0.0", 1_000),
        ledger.record_ingest("run-a", "1.0.0", 1_000, RecordOutcome::Ok, "content", None),
        ledger.record(RecordKind::Query, RecordOutcome::Ok, "content", None),
    ] {
        let error = result.expect_err("a disabled ledger must refuse every writer");
        assert_eq!(error, LedgerError::Disabled);
        assert_eq!(
            error.to_string(),
            "usage ledger is not enabled: the ledger is opt-in and ships disabled; \
             approve the opt-in (ledger_enabled = true) in the host configuration \
             before any write"
        );
    }
    let error = ledger
        .prune_raw_payloads(1)
        .expect_err("a disabled ledger must refuse pruning");
    assert_eq!(error, LedgerError::Disabled);
    assert!(!path.exists(), "a disabled ledger must not create its file");
    assert!(ledger.records().is_empty());
    assert!(ledger.epochs().is_empty());
    assert!(ledger.aggregates().is_empty());

    // Enabling without a caller-provided path is a loud config refusal.
    let error = UsageLedger::new(LedgerConfig::default().with_enabled(true))
        .expect_err("enabling without a path must refuse");
    assert!(matches!(error, LedgerError::InvalidConfig(_)));
    assert!(error.to_string().contains("ledger_path"));
}

#[test]
fn append_order_is_preserved_in_memory_and_in_the_file() {
    let scratch = Scratch::new("order");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Ok, "q1", None)
        .unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Abstain, "q2", None)
        .unwrap();
    ledger.open_epoch("run-a", "1.1.0", 2_000).unwrap();
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i1", Some("payload"))
        .unwrap();

    // In-memory reader: append order and monotonic sequence numbers.
    let records = ledger.records();
    let seqs: Vec<u64> = records.iter().map(LedgerRecord::seq).collect();
    assert_eq!(seqs, vec![0, 1, 2]);
    assert_eq!(records[0].content_digest(), digest_hex("q1"));
    assert_eq!(records[2].kind(), RecordKind::Ingest);

    // Persisted file: one line per epoch and per record, in append order.
    let lines = file_lines(&path);
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0]["type"], "epoch");
    assert_eq!(lines[1]["type"], "record");
    assert_eq!(lines[1]["seq"], 0);
    assert_eq!(lines[2]["seq"], 1);
    assert_eq!(lines[3]["type"], "epoch");
    assert_eq!(lines[4]["seq"], 2);
}

#[test]
fn every_record_carries_its_epoch_and_a_version_change_opens_a_new_one() {
    let scratch = Scratch::new("epochs");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Ok, "q1", None)
        .unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Degraded, "q2", None)
        .unwrap();
    // A version change opens a new epoch.
    ledger.open_epoch("run-a", "1.1.0", 2_000).unwrap();
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i1", None)
        .unwrap();

    let records = ledger.records();
    assert_eq!(records.len(), 3);
    for record in &records[..2] {
        assert_eq!(record.epoch(), 0);
        assert_eq!(record.run_id(), "run-a");
        assert_eq!(record.version(), "1.0.0");
        assert_eq!(record.started_at_ms(), 1_000);
    }
    assert_eq!(records[2].epoch(), 1);
    assert_eq!(records[2].version(), "1.1.0");
    assert_eq!(records[2].started_at_ms(), 2_000);

    // Every persisted record line carries the same epoch stamps.
    for line in file_lines(&path) {
        if line["type"] != "record" {
            continue;
        }
        let expected_epoch = if line["seq"] == 2 { 1 } else { 0 };
        assert_eq!(line["epoch"], expected_epoch);
        assert_eq!(line["run_id"], "run-a");
        let expected_version = if line["seq"] == 2 { "1.1.0" } else { "1.0.0" };
        assert_eq!(line["version"], expected_version);
    }
}

#[test]
fn each_ingest_opens_its_own_epoch() {
    let scratch = Scratch::new("ingest-epochs");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    ledger
        .record_ingest("run-a", "1.0.0", 1_000, RecordOutcome::Ok, "c1", None)
        .unwrap();
    ledger
        .record_ingest("run-a", "1.0.0", 2_000, RecordOutcome::Ok, "c2", None)
        .unwrap();

    let epochs = ledger.epochs();
    assert_eq!(epochs.len(), 2);
    assert_eq!(epochs[0].epoch(), 0);
    assert_eq!(epochs[0].started_at_ms(), 1_000);
    assert_eq!(epochs[1].epoch(), 1);
    assert_eq!(epochs[1].started_at_ms(), 2_000);

    let aggregates = ledger.aggregates();
    assert_eq!(aggregates.len(), 2);
    for aggregate in &aggregates {
        assert_eq!(aggregate.total(), 1);
        assert_eq!(aggregate.counts_by_kind()[&RecordKind::Ingest], 1);
        assert_eq!(aggregate.counts_by_outcome()[&RecordOutcome::Ok], 1);
    }
}

#[test]
fn content_is_stored_as_digest_only_and_payloads_are_redacted() {
    let scratch = Scratch::new("digest");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    let content = "SELECT * FROM memories WHERE body = 'llama field notes'";
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            content,
            Some("api_key=sk-live-abcdef012345"),
        )
        .unwrap();

    let text = fs::read_to_string(&path).unwrap();
    assert!(
        !text.contains("llama field notes"),
        "raw query/record text must never reach the file"
    );
    assert!(
        !text.contains("sk-live-abcdef012345"),
        "secret-shaped payload content must never reach the file"
    );

    let records = ledger.records();
    assert_eq!(records[0].content_digest(), digest_hex(content));
    let payload = records[0].raw_payload().expect("payload slot must exist");
    assert!(
        payload.contains("[REDACTED]"),
        "redaction must apply: {payload}"
    );
}

#[test]
fn prune_removes_only_raw_payloads_and_never_loses_totals_or_epochs() {
    let scratch = Scratch::new("prune");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Ok, "q1", Some("alpha"))
        .unwrap();
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Abstain,
            "q2",
            Some("beta"),
        )
        .unwrap();
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i1", Some("gamma"))
        .unwrap();

    let before = ledger.aggregates();
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].total(), 3);

    // Prune at the boundary: records with seq < 2 lose their raw payload only.
    let report = ledger.prune_raw_payloads(2).unwrap();
    assert_eq!(report.pruned(), 2);
    assert_eq!(report.records(), 3);
    assert_eq!(report.epochs(), 1);

    let records = ledger.records();
    assert!(records[0].raw_payload().is_none());
    assert!(records[0].pruned());
    assert!(records[1].raw_payload().is_none());
    assert!(records[1].pruned());
    assert_eq!(records[2].raw_payload(), Some("gamma"));
    assert!(!records[2].pruned());

    // Epoch metadata survives pruning untouched.
    let epochs = ledger.epochs();
    assert_eq!(epochs.len(), 1);
    assert_eq!(epochs[0].run_id(), "run-a");
    assert_eq!(epochs[0].version(), "1.0.0");
    assert_eq!(epochs[0].started_at_ms(), 1_000);

    // Aggregates are untouched: pruning never loses totals.
    assert_eq!(ledger.aggregates(), before);

    // The superseded file: old raw payloads are gone, the retained payload
    // and every epoch line survive.
    let text = fs::read_to_string(&path).unwrap();
    assert!(!text.contains("alpha"));
    assert!(!text.contains("beta"));
    assert!(text.contains("gamma"));
    assert_eq!(
        file_lines(&path)
            .iter()
            .filter(|l| l["type"] == "epoch")
            .count(),
        1
    );

    // Boundaries: pruning at seq 0 removes nothing; re-pruning is idempotent.
    assert_eq!(ledger.prune_raw_payloads(0).unwrap().pruned(), 0);
    assert_eq!(ledger.prune_raw_payloads(2).unwrap().pruned(), 0);
    let text = fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("gamma"),
        "retained payload must survive re-prune"
    );
}

#[test]
fn recording_without_an_open_epoch_refuses_and_writes_nothing() {
    let scratch = Scratch::new("no-epoch");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    let error = ledger
        .record(RecordKind::Query, RecordOutcome::Ok, "q1", None)
        .expect_err("recording without an epoch must refuse");
    assert_eq!(error, LedgerError::NoOpenEpoch);
    assert!(!path.exists(), "a refused record must not create the file");
}

#[test]
fn read_ledger_reconstructs_epochs_records_and_aggregates() {
    let scratch = Scratch::new("reader");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(RecordKind::Query, RecordOutcome::Ok, "q1", Some("alpha"))
        .unwrap();
    ledger.open_epoch("run-a", "1.1.0", 2_000).unwrap();
    ledger
        .record(RecordKind::Ingest, RecordOutcome::Ok, "i1", None)
        .unwrap();
    ledger.prune_raw_payloads(1).unwrap();

    let snapshot = read_ledger(&path).expect("the persisted file must be readable");
    assert_eq!(snapshot.epochs(), ledger.epochs());
    assert_eq!(snapshot.records(), ledger.records());
    assert_eq!(snapshot.aggregates(), ledger.aggregates());
    assert_eq!(snapshot.schema(), rhizoma_observability::LEDGER_SCHEMA_ID);

    // A missing file reads as an empty ledger, not an error.
    let missing = scratch.path("missing.jsonl");
    let snapshot = read_ledger(&missing).expect("a missing file must read empty");
    assert!(snapshot.epochs().is_empty());
    assert!(snapshot.records().is_empty());
    assert!(snapshot.aggregates().is_empty());

    // A malformed line is a loud encoding error.
    let broken = scratch.path("broken.jsonl");
    fs::write(&broken, "{\"type\": \"record\"}\nnot json\n").unwrap();
    let error = read_ledger(&broken).expect_err("a malformed line must refuse");
    assert!(matches!(error, LedgerError::Encoding(_)));
}

#[test]
fn reopening_an_existing_ledger_restores_counters_and_prior_data() {
    let scratch = Scratch::new("reopen");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    ledger.record(Query, RO::Abstain, "q2", None).unwrap();
    let before = ledger.aggregates();
    drop(ledger);
    let reopened = enabled_ledger(&path);
    assert_eq!(reopened.epochs().len(), 1);
    assert_eq!(reopened.records().len(), 2);
    assert_eq!(reopened.aggregates(), before);
    assert_eq!(reopened.open_epoch("run-b", "1.1.0", 2_000).unwrap(), 1);
    assert_eq!(reopened.record(Ingest, RO::Ok, "i1", None).unwrap(), 2);
    assert_eq!(reopened.records().len(), 3);
    assert_eq!(file_lines(&path).len(), 5);
    assert_eq!(file_lines(&path)[4]["seq"], 2);
}

#[test]
fn pruning_after_a_reopen_loses_no_epoch_or_record() {
    let scratch = Scratch::new("reopen-prune");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    ledger.record(Ingest, RO::Ok, "i1", Some("gamma")).unwrap();
    drop(ledger);
    let reopened = enabled_ledger(&path);
    let report = reopened.prune_raw_payloads(1).unwrap();
    assert_eq!(report.pruned(), 1);
    assert_eq!(report.records(), 2);
    assert_eq!(report.epochs(), 1);
    assert!(!fs::read_to_string(&path).unwrap().contains("alpha"));
    assert!(fs::read_to_string(&path).unwrap().contains("gamma"));
    assert_eq!(reopened.aggregates()[0].total(), 2);
}

#[test]
fn record_ingest_stamps_the_epoch_it_opened_under_concurrency() {
    let scratch = Scratch::new("ingest-concurrency");
    let path = scratch.path("ledger.jsonl");
    let ledger = Arc::new(enabled_ledger(&path));
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        let interferer = (Arc::clone(&ledger), Arc::clone(&barrier));
        scope.spawn(move || {
            let (ledger, barrier) = interferer;
            barrier.wait();
            for index in 0..400 {
                ledger.open_epoch(&format!("i{index}"), "1.0.0", 0).unwrap();
            }
        });
        barrier.wait();
        for worker in 0..8 {
            let run = format!("run-{worker}");
            let res = ledger.record_ingest(&run, "1.0.0", worker as i64, RO::Ok, &run, None);
            res.unwrap();
        }
    });
    let mut epochs_with_records = std::collections::BTreeSet::new();
    for line in file_lines(&path) {
        if line["type"] != "record" {
            continue;
        }
        assert!(epochs_with_records.insert(line["epoch"].as_u64().expect("record epoch")));
        assert!(line["run_id"].as_str().expect("run_id").starts_with("run-"));
    }
    assert_eq!(epochs_with_records.len(), 8);
}

#[test]
fn the_ledger_and_its_reader_expose_the_plain_language_disclosure() {
    let scratch = Scratch::new("disclosure");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", None).unwrap();

    assert_eq!(ledger.disclosure(), LEDGER_DISCLOSURE);

    // The read path carries the disclosure too, on a populated snapshot…
    let snapshot = read_ledger(&path).expect("the persisted file must be readable");
    assert_eq!(snapshot.disclosure(), LEDGER_DISCLOSURE);

    // …and on the empty read of a missing file.
    let empty = read_ledger(&scratch.path("missing.jsonl")).expect("a missing file reads empty");
    assert_eq!(empty.disclosure(), LEDGER_DISCLOSURE);
}

#[test]
#[cfg(unix)]
fn rewrite_preserves_the_ledger_file_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("permissions");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    ledger.record(Ingest, RO::Ok, "i1", Some("gamma")).unwrap();

    // Restrict the ledger file: the pruning rewrite must not widen it.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let report = ledger.prune_raw_payloads(1).unwrap();
    assert_eq!(report.pruned(), 1);

    let mode = fs::metadata(&path)
        .expect("the ledger must exist")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        mode, 0o600,
        "the rewritten ledger must keep its restricted 0600 permissions, got {mode:o}"
    );
    // The rewrite committed: the retained payload survived and no scratch is left.
    assert!(fs::read_to_string(&path).unwrap().contains("gamma"));
    assert!(!scratch.path("ledger.jsonl.tmp").exists());
}

#[test]
#[cfg(unix)]
fn a_failed_append_advances_no_counters_and_leaves_no_identifier_gaps() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("counter-order");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", None).unwrap(); // epoch 0, seq 0 durable

    // Make the ledger file unwritable: every append must fail loudly.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
    let error = ledger
        .open_epoch("run-b", "1.1.0", 2_000)
        .expect_err("an unwritable ledger must refuse the epoch");
    assert!(matches!(error, LedgerError::Storage(_)), "got {error:?}");
    let error = ledger
        .record(Query, RO::Ok, "q2", None)
        .expect_err("an unwritable ledger must refuse the record");
    assert!(matches!(error, LedgerError::Storage(_)), "got {error:?}");

    // In-memory state and the file are unchanged: nothing was half-written.
    assert_eq!(ledger.epochs().len(), 1);
    assert_eq!(ledger.records().len(), 1);
    assert_eq!(file_lines(&path).len(), 2);

    // Restore writability: the next identifiers continue without gaps.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(ledger.open_epoch("run-b", "1.1.0", 2_000).unwrap(), 1);
    assert_eq!(ledger.record(Query, RO::Ok, "q2", None).unwrap(), 1);
    let lines = file_lines(&path);
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[2]["type"], "epoch");
    assert_eq!(lines[2]["epoch"], 1);
    assert_eq!(lines[3]["type"], "record");
    assert_eq!(lines[3]["seq"], 1);
}

#[test]
fn read_ledger_distinguishes_a_missing_file_from_a_metadata_error() {
    let scratch = Scratch::new("metadata-error");

    // A missing file reads as an empty ledger, not an error.
    let empty =
        read_ledger(&scratch.path("missing.jsonl")).expect("a missing file must read empty");
    assert!(empty.epochs().is_empty());
    assert!(empty.records().is_empty());
    assert!(empty.aggregates().is_empty());

    // A path under a regular file is a metadata failure, never a silent empty.
    fs::write(scratch.path("not-a-dir"), b"x").unwrap();
    let blocked = scratch.path("not-a-dir").join("ledger.jsonl");
    let error = read_ledger(&blocked).expect_err("a metadata error must not read empty");
    assert!(
        matches!(error, LedgerError::Storage(_)),
        "a metadata error must be the typed storage error, got {error:?}"
    );

    // Constructing an enabled ledger over the same blocked path is loud too.
    let error = UsageLedger::new(LedgerConfig::new(&blocked).with_enabled(true))
        .expect_err("a blocked ledger path must refuse construction");
    assert!(matches!(error, LedgerError::Storage(_)), "got {error:?}");
}

#[test]
fn a_failed_rewrite_leaves_the_in_memory_state_unchanged() {
    let scratch = Scratch::new("prune-failure");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    fs::create_dir(scratch.path("ledger.jsonl.tmp")).unwrap();
    let result = ledger.prune_raw_payloads(1);
    assert!(matches!(result, Err(LedgerError::Storage(_))));
    assert_eq!(ledger.records().len(), 1);
    assert_eq!(ledger.records()[0].raw_payload(), Some("alpha"));
    assert!(!ledger.records()[0].pruned());
    assert!(fs::read_to_string(&path).unwrap().contains("alpha"));
}
