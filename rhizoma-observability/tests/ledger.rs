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

// ---------------------------------------------------------------------------
// Size-based rotation (T1, S8): the Python telemetry contract — a ledger that
// passes DEFAULT_MAX_BYTES rotates on the next write into a dated sibling
// `<path>.<UTCstamp>.jsonl`, never losing a record.
// ---------------------------------------------------------------------------

/// An enabled ledger whose raw-payload bound allows a single record to push
/// the file past the rotation threshold, with one epoch already open.
fn oversized_ledger(path: &Path) -> UsageLedger {
    let config = LedgerConfig {
        ledger_enabled: true,
        ledger_path: Some(path.to_path_buf()),
        max_raw_payload_bytes: rhizoma_observability::MAX_BOUND_BYTES,
    };
    let ledger = UsageLedger::new(config).expect("an enabled ledger with a path must construct");
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
}

fn big_payload() -> String {
    // 'x' is not a hex digit and the run carries no uppercase/digit mix, so
    // redaction leaves it intact at the full bound.
    "x".repeat(rhizoma_observability::MAX_BOUND_BYTES)
}

/// Sibling files of `path` in the same directory (anything named `<name>.*`).
fn siblings(path: &Path) -> Vec<PathBuf> {
    let dir = path.parent().expect("the ledger path has a parent");
    let prefix = format!(
        "{}.",
        path.file_name()
            .expect("the ledger path has a file name")
            .to_string_lossy()
    );
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .expect("the scratch directory must be readable")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|candidate| {
            candidate
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(&prefix))
        })
        .collect();
    found.sort();
    found
}

/// Asserts a sibling name carries the UTC stamp shape `YYYYMMDDTHHMMSSZ`.
fn assert_dated_sibling_shape(path: &Path) {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .expect("the sibling name must be UTF-8");
    let prefix = "ledger.jsonl.";
    assert!(
        name.starts_with(prefix),
        "sibling name {name} must start with {prefix}"
    );
    assert!(
        name.ends_with(".jsonl"),
        "sibling name {name} must end with .jsonl"
    );
    let stamp = &name[prefix.len()..name.len() - ".jsonl".len()];
    assert_eq!(
        stamp.len(),
        16,
        "the UTC stamp must be YYYYMMDDTHHMMSSZ, got {stamp}"
    );
    assert_eq!(&stamp[8..9], "T", "the UTC stamp must carry T, got {stamp}");
    assert!(
        stamp.ends_with('Z'),
        "the UTC stamp must end with Z, got {stamp}"
    );
    assert!(
        stamp[..8]
            .chars()
            .all(|character| character.is_ascii_digit())
            && stamp[9..15]
                .chars()
                .all(|character| character.is_ascii_digit()),
        "the UTC stamp must be all digits around T and Z, got {stamp}"
    );
}

#[test]
fn rotation_moves_an_oversized_ledger_to_a_dated_sibling_and_starts_a_fresh_file() {
    let scratch = Scratch::new("rotate");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    assert!(
        fs::metadata(&path).unwrap().len() >= rhizoma_observability::ledger::DEFAULT_MAX_BYTES,
        "the fixture must exceed the rotation bound"
    );

    // The next write rotates: the old file becomes a dated sibling, the fresh
    // file carries only the post-rotation record.
    ledger.record(Query, RO::Ok, "q2", None).unwrap();

    let sibs = siblings(&path);
    assert_eq!(
        sibs.len(),
        1,
        "exactly one dated sibling must exist, got {sibs:?}"
    );
    assert_dated_sibling_shape(&sibs[0]);

    // The sibling holds the pre-rotation history: the epoch line and q1.
    let rotated = file_lines(&sibs[0]);
    assert_eq!(rotated.len(), 2, "the sibling must hold the epoch and q1");
    assert_eq!(rotated[0]["type"], "epoch");
    assert_eq!(rotated[1]["type"], "record");
    assert_eq!(rotated[1]["seq"], 0);

    // The fresh file holds only the post-rotation record, carrying the
    // re-emitted open epoch header (T7 hardening, R4): the live file is
    // self-describing, so a reopen continues the epoch counter.
    let fresh = file_lines(&path);
    assert_eq!(
        fresh.len(),
        2,
        "the fresh file must hold the epoch header and the post-rotation record"
    );
    assert_eq!(fresh[0]["type"], "epoch");
    assert_eq!(fresh[1]["type"], "record");
    assert_eq!(fresh[1]["seq"], 1);
}

#[test]
fn a_ledger_below_the_rotation_bound_never_rotates() {
    let scratch = Scratch::new("no-rotate");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    ledger.record(Query, RO::Ok, "q2", None).unwrap();
    assert!(
        fs::metadata(&path).unwrap().len() < rhizoma_observability::ledger::DEFAULT_MAX_BYTES,
        "the fixture must stay below the rotation bound"
    );
    assert!(
        siblings(&path).is_empty(),
        "a ledger below the bound must never rotate"
    );
    assert_eq!(
        file_lines(&path).len(),
        3,
        "every line stays in the active file"
    );
}

#[test]
#[cfg(unix)]
fn rotation_preserves_permissions_on_both_the_sibling_and_the_fresh_file() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("rotate-perms");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    // Restrict the ledger before the rotating write: neither the rotated
    // sibling nor the fresh file may become world-readable.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    ledger.record(Query, RO::Ok, "q2", None).unwrap();

    let sibs = siblings(&path);
    assert_eq!(sibs.len(), 1);
    let sibling_mode = fs::metadata(&sibs[0]).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        sibling_mode, 0o600,
        "the rotated sibling must keep 0600, got {sibling_mode:o}"
    );
    let fresh_mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        fresh_mode, 0o600,
        "the fresh ledger must keep 0600, got {fresh_mode:o}"
    );
}

#[test]
fn rotation_never_loses_a_record() {
    let scratch = Scratch::new("rotate-lossless");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    ledger.record(Query, RO::Ok, "q2", None).unwrap();
    ledger.record(Query, RO::Abstain, "q3", None).unwrap();

    // Every record survives across the sibling and the fresh file.
    let mut record_seqs: Vec<u64> = Vec::new();
    for file in std::iter::once(&path).chain(siblings(&path).iter()) {
        for line in file_lines(file) {
            if line["type"] == "record" {
                record_seqs.push(line["seq"].as_u64().expect("record seq"));
            }
        }
    }
    record_seqs.sort_unstable();
    assert_eq!(record_seqs, vec![0, 1, 2], "rotation must lose no record");
    // The in-memory view is untouched by the rotation.
    assert_eq!(ledger.records().len(), 3);
}

#[test]
#[cfg(unix)]
fn a_failed_rotation_leaves_the_active_file_intact_and_the_write_still_lands() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("rotate-fail");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();

    // Make the directory read-only: the rename cannot happen. Rotation is
    // best-effort — the active file must stay intact and the write must land.
    fs::set_permissions(&scratch.0, fs::Permissions::from_mode(0o500)).unwrap();
    ledger.record(Query, RO::Ok, "q2", None).unwrap();
    fs::set_permissions(&scratch.0, fs::Permissions::from_mode(0o755)).unwrap();

    assert!(
        siblings(&path).is_empty(),
        "a failed rotation must not produce a sibling"
    );
    let lines = file_lines(&path);
    assert_eq!(lines.len(), 3, "the active file must keep every line");
    assert_eq!(lines[2]["seq"], 1, "the post-failure write must still land");
}

// ---------------------------------------------------------------------------
// Test-mode tagging (T1, S8): additive `test` field on the record; old files
// without it keep parsing, and untagged lines keep their exact old shape.
// ---------------------------------------------------------------------------

#[test]
fn read_ledger_parses_old_record_lines_without_the_test_field() {
    let scratch = Scratch::new("old-parse");
    let path = scratch.path("ledger.jsonl");
    fs::write(
        &path,
        concat!(
            "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000}\n",
            "{\"type\":\"record\",\"seq\":0,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000,\"kind\":\"query\",\"outcome\":\"ok\",\"content_digest\":\"abc\",\"raw_payload\":null,\"pruned\":false}\n",
        ),
    )
    .unwrap();
    let snapshot = read_ledger(&path).expect("an old ledger file must still parse");
    assert_eq!(snapshot.records().len(), 1);
    assert!(
        !snapshot.records()[0].is_test(),
        "a record without the test field defaults to real"
    );
}

#[test]
fn test_tagged_records_round_trip_and_untagged_lines_keep_the_old_shape() {
    let scratch = Scratch::new("test-tag");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", None).unwrap();
    ledger
        .record_with_test(Query, RO::Ok, "q2", None, true)
        .unwrap();

    let lines = file_lines(&path);
    assert_eq!(lines.len(), 3);
    assert!(
        lines[1].get("test").is_none(),
        "an untagged record line must keep the exact old shape"
    );
    assert_eq!(lines[2]["test"], serde_json::json!(true));

    let snapshot = read_ledger(&path).expect("the tagged file must parse");
    assert!(!snapshot.records()[0].is_test());
    assert!(snapshot.records()[1].is_test());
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

// ---------------------------------------------------------------------------
// Query mining and tombstone pruning (T2, S5/S7): the additive query-mining
// payload fields read with None defaults, the pure query-mining pass over
// records, and the OR-combined tombstone filters that flip `pruned` without
// ever deleting a line.
// ---------------------------------------------------------------------------

use rhizoma_observability::ledger::{
    QueryMineOptions, QueryPayload, TombstoneFilter, mine_queries,
};

/// One raw payload carrying the additive S5 query-mining fields.
fn query_payload_json(
    query: &str,
    n_results: Option<u64>,
    empty_reason: Option<&str>,
    n_candidates: Option<u64>,
) -> String {
    let mut payload = serde_json::json!({
        "now_ms": 2_000_i64,
        "total_ms": 1.0,
        "stage_latency_ms": {},
    });
    payload["query"] = serde_json::json!(query);
    if let Some(count) = n_results {
        payload["n_results"] = serde_json::json!(count);
    }
    if let Some(reason) = empty_reason {
        payload["empty_reason"] = serde_json::json!(reason);
    }
    if let Some(count) = n_candidates {
        payload["n_candidates"] = serde_json::json!(count);
    }
    payload.to_string()
}

/// One hand-written record line with the additive mining payload, so a mined
/// fixture can carry pruned and test-tagged records without the writing API.
#[derive(Default)]
struct MinedRecordLine {
    seq: u64,
    epoch: u64,
    started_at_ms: i64,
    kind: &'static str,
    outcome: &'static str,
    payload: Option<String>,
    test: bool,
    pruned: bool,
}

impl MinedRecordLine {
    fn to_line(&self) -> String {
        let mut value = serde_json::json!({
            "type": "record",
            "seq": self.seq,
            "epoch": self.epoch,
            "run_id": "run-a",
            "version": "1.0.0",
            "started_at_ms": self.started_at_ms,
            "kind": self.kind,
            "outcome": self.outcome,
            "content_digest": "00",
            "raw_payload": self.payload,
            "pruned": self.pruned,
        });
        if self.test {
            value["test"] = serde_json::json!(true);
        }
        value.to_string()
    }
}

#[test]
fn query_payload_reads_the_additive_mining_fields_with_none_defaults() {
    let scratch = Scratch::new("query-payload");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q1",
            Some(&query_payload_json(
                "el servidor reinicia la cache",
                Some(3),
                Some("low_lexical_signal"),
                Some(12),
            )),
        )
        .unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q2",
            Some(&query_payload_json("solo query", None, None, None)),
        )
        .unwrap();
    // An old record without the fields, and a payload that is not JSON: both
    // read as the all-None default.
    ledger.record(Query, RO::Ok, "q3", None).unwrap();
    ledger
        .record(Query, RO::Ok, "q4", Some("not json at all"))
        .unwrap();

    let records = ledger.records();
    let full = records[0].query_payload();
    assert_eq!(full.query.as_deref(), Some("el servidor reinicia la cache"));
    assert_eq!(full.n_results, Some(3));
    assert_eq!(full.empty_reason.as_deref(), Some("low_lexical_signal"));
    assert_eq!(full.n_candidates, Some(12));

    let partial = records[1].query_payload();
    assert_eq!(partial.query.as_deref(), Some("solo query"));
    assert_eq!(partial.n_results, None);
    assert_eq!(partial.empty_reason, None);
    assert_eq!(partial.n_candidates, None);

    assert_eq!(records[2].query_payload(), QueryPayload::default());
    assert_eq!(records[3].query_payload(), QueryPayload::default());
}

#[test]
fn mine_queries_sorts_empties_first_limits_top_and_filters_test_and_pruned() {
    let scratch = Scratch::new("mine");
    let path = scratch.path("ledger.jsonl");
    let epoch =
        r#"{"type":"epoch","epoch":0,"run_id":"run-a","version":"1.0.0","started_at_ms":1000}"#;
    let lines = [
        epoch.to_string(),
        MinedRecordLine {
            seq: 0,
            started_at_ms: 1_000,
            kind: "query",
            outcome: "ok",
            payload: Some(query_payload_json("alpha", Some(2), None, Some(5))),
            ..Default::default()
        }
        .to_line(),
        MinedRecordLine {
            seq: 1,
            started_at_ms: 1_000,
            kind: "query",
            outcome: "abstain",
            payload: Some(query_payload_json(
                "beta",
                Some(0),
                Some("low_lexical_signal"),
                Some(3),
            )),
            ..Default::default()
        }
        .to_line(),
        MinedRecordLine {
            seq: 2,
            started_at_ms: 1_000,
            kind: "query",
            outcome: "ok",
            payload: Some(query_payload_json("gamma", Some(1), None, Some(4))),
            test: true,
            ..Default::default()
        }
        .to_line(),
        MinedRecordLine {
            seq: 3,
            started_at_ms: 1_000,
            kind: "query",
            outcome: "ok",
            payload: Some(query_payload_json("delta", Some(0), None, Some(6))),
            ..Default::default()
        }
        .to_line(),
        // Not a query: never mined.
        MinedRecordLine {
            seq: 4,
            started_at_ms: 1_000,
            kind: "ingest",
            outcome: "ok",
            ..Default::default()
        }
        .to_line(),
        // Pruned: excluded from every mining pass.
        MinedRecordLine {
            seq: 5,
            started_at_ms: 1_000,
            kind: "query",
            outcome: "ok",
            payload: Some(query_payload_json("epsilon", Some(9), None, Some(9))),
            pruned: true,
            ..Default::default()
        }
        .to_line(),
    ];
    fs::write(&path, lines.join("\n") + "\n").unwrap();
    let snapshot = read_ledger(&path).expect("the mined fixture must parse");

    // Default: live, untagged query records in append order; test records and
    // pruned records excluded, non-query kinds excluded.
    let rows = mine_queries(snapshot.records(), &QueryMineOptions::default());
    let seqs: Vec<u64> = rows.iter().map(|row| row.seq()).collect();
    assert_eq!(seqs, vec![0, 1, 3]);
    assert_eq!(rows[0].query(), Some("alpha"));
    assert_eq!(rows[0].outcome(), RO::Ok);
    assert_eq!(rows[0].n_results(), Some(2));
    assert_eq!(rows[0].n_candidates(), Some(5));
    assert_eq!(rows[0].empty_reason(), None);
    assert!(!rows[0].is_test());
    assert_eq!(rows[0].epoch(), 0);
    assert_eq!(rows[0].started_at_ms(), 1_000);
    assert_eq!(rows[1].query(), Some("beta"));
    assert_eq!(rows[1].outcome(), RO::Abstain);
    assert_eq!(rows[1].empty_reason(), Some("low_lexical_signal"));

    // `--sort empty`: empties (abstain or zero results) first, then the rest.
    let sorted = mine_queries(
        snapshot.records(),
        &QueryMineOptions {
            sort_empty_first: true,
            ..QueryMineOptions::default()
        },
    );
    let seqs: Vec<u64> = sorted.iter().map(|row| row.seq()).collect();
    assert_eq!(seqs, vec![1, 3, 0]);

    // `--top N` limits after the sort.
    let top = mine_queries(
        snapshot.records(),
        &QueryMineOptions {
            sort_empty_first: true,
            top: Some(2),
            ..QueryMineOptions::default()
        },
    );
    let seqs: Vec<u64> = top.iter().map(|row| row.seq()).collect();
    assert_eq!(seqs, vec![1, 3]);

    // `--include-test` adds the test-tagged record; `--test` keeps only it.
    let included = mine_queries(
        snapshot.records(),
        &QueryMineOptions {
            include_test: true,
            ..QueryMineOptions::default()
        },
    );
    let seqs: Vec<u64> = included.iter().map(|row| row.seq()).collect();
    assert_eq!(seqs, vec![0, 1, 2, 3]);
    assert!(included[2].is_test());
    let only = mine_queries(
        snapshot.records(),
        &QueryMineOptions {
            test_only: true,
            ..QueryMineOptions::default()
        },
    );
    let seqs: Vec<u64> = only.iter().map(|row| row.seq()).collect();
    assert_eq!(seqs, vec![2]);
}

#[test]
fn tombstone_filters_or_combine_flip_pruned_and_preserve_line_and_seq_integrity() {
    let scratch = Scratch::new("tombstone");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-alpha",
            Some(&query_payload_json("alpha", Some(2), None, Some(5))),
        )
        .unwrap();
    ledger
        .record_with_test(
            Query,
            RO::Ok,
            "q-beta",
            Some(&query_payload_json(
                "beta",
                Some(0),
                Some("low_lexical_signal"),
                Some(3),
            )),
            true,
        )
        .unwrap();
    ledger.open_epoch("run-b", "1.1.0", 5_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-gamma",
            Some(&query_payload_json("gamma", Some(1), None, Some(4))),
        )
        .unwrap();

    // The preview reports the matching seqs and writes nothing.
    let before = fs::read_to_string(&path).unwrap();
    let filter = TombstoneFilter {
        test: true,
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone_candidates(&filter), vec![1]);
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        before,
        "the preview never writes"
    );
    assert!(!ledger.records()[1].pruned());

    // OR-combination: the test tag OR the query substring "gamma".
    let filter = TombstoneFilter {
        test: true,
        query_substring: Some("gamma".to_string()),
        ..TombstoneFilter::default()
    };
    let report = ledger.tombstone(&filter).unwrap();
    assert_eq!(report.tombstoned(), 2);
    assert_eq!(report.records(), 3);
    assert_eq!(report.epochs(), 2);
    let records = ledger.records();
    assert!(!records[0].pruned(), "the unmatched record stays live");
    assert!(records[1].pruned());
    assert!(records[2].pruned());
    assert!(
        records[1].raw_payload().is_some(),
        "tombstoning flips the flag and never strips the payload"
    );

    // seq/epoch integrity: every record line survives, in order, with its
    // original seq, both epoch lines are untouched, and the pass appended
    // one tombstone audit line per flipped seq (T8 item 2).
    let lines = file_lines(&path);
    assert_eq!(
        lines.iter().filter(|line| line["type"] == "record").count(),
        3,
        "three record lines survive"
    );
    assert_eq!(
        lines.iter().filter(|line| line["type"] == "epoch").count(),
        2,
        "both epoch lines survive"
    );
    assert_eq!(
        lines
            .iter()
            .filter(|line| line["type"] == "tombstone_audit")
            .count(),
        2,
        "the first tombstone pass appended one audit per flipped seq"
    );
    let seqs: Vec<u64> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .map(|line| line["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, vec![0, 1, 2]);
    let epochs: Vec<u64> = lines
        .iter()
        .filter(|line| line["type"] == "epoch")
        .map(|line| line["epoch"].as_u64().unwrap())
        .collect();
    assert_eq!(epochs, vec![0, 1]);

    // The before filter tombstones by epoch start instant; already-pruned
    // records are not recounted (idempotent): only seq 0 (started 1000) is
    // newly flipped, seq 2 (started 5000) does not match.
    let filter = TombstoneFilter {
        before_started_at_ms: Some(3_000),
        ..TombstoneFilter::default()
    };
    let report = ledger.tombstone(&filter).unwrap();
    assert_eq!(report.tombstoned(), 1);
    assert!(ledger.records()[0].pruned());

    // An empty filter tombstones nothing, and a repeated filter is idempotent.
    assert_eq!(
        ledger
            .tombstone(&TombstoneFilter::default())
            .unwrap()
            .tombstoned(),
        0
    );
    let filter = TombstoneFilter {
        test: true,
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone(&filter).unwrap().tombstoned(), 0);
}

#[test]
fn tombstone_refuses_a_malformed_ledger_line_and_preserves_the_file() {
    let scratch = Scratch::new("tombstone-malformed");
    let path = scratch.path("ledger.jsonl");
    fs::write(&path, "not a ledger line at all\n").unwrap();
    let error = UsageLedger::new(LedgerConfig::new(&path).with_enabled(true))
        .expect_err("a malformed line must refuse the ledger open");
    assert!(matches!(error, LedgerError::Encoding(_)));
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "not a ledger line at all\n",
        "the malformed line is preserved untouched: the tombstone pass never \
         rewrites a file it cannot fully parse"
    );
}

// ---------------------------------------------------------------------------
// Tombstone audit trail (T8 item 2): tombstoning is irreversible by design,
// so every flip is recorded as an additive `tombstone_audit` line carrying
// the flipped seq and the instant it flipped. The schema stays
// `rhizoma-usage-ledger/1` and backward compatible: a ledger without audit
// lines parses exactly as before, and the reader accepts the new kind.
// ---------------------------------------------------------------------------

#[test]
fn tombstone_passes_append_an_audit_record_per_flipped_seq() {
    let scratch = Scratch::new("tombstone-audit");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-alpha",
            Some(&query_payload_json("alpha", Some(2), None, Some(5))),
        )
        .unwrap();
    ledger
        .record_with_test(
            Query,
            RO::Ok,
            "q-beta",
            Some(&query_payload_json("beta", Some(0), None, Some(3))),
            true,
        )
        .unwrap();
    ledger.open_epoch("run-b", "1.1.0", 5_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-gamma",
            Some(&query_payload_json("gamma", Some(1), None, Some(4))),
        )
        .unwrap();

    // No audit lines before any tombstone: the pre-audit shape is untouched.
    let audit_seqs = |path: &Path| -> Vec<u64> {
        file_lines(path)
            .iter()
            .filter(|line| line["type"] == "tombstone_audit")
            .map(|line| line["seq"].as_u64().expect("audit seq"))
            .collect()
    };
    assert!(
        audit_seqs(&path).is_empty(),
        "a fresh ledger carries no tombstone audits"
    );

    // The OR filter flips seq 1 (test tag) and seq 2 (query "gamma").
    let filter = TombstoneFilter {
        test: true,
        query_substring: Some("gamma".to_string()),
        ..TombstoneFilter::default()
    };
    let report = ledger.tombstone(&filter).unwrap();
    assert_eq!(report.tombstoned(), 2);

    // Exactly one audit record per flipped seq, each carrying the instant.
    assert_eq!(audit_seqs(&path), vec![1, 2]);
    for line in file_lines(&path) {
        if line["type"] == "tombstone_audit" {
            assert!(
                line["tombstoned_at_ms"].as_i64().is_some(),
                "every audit record carries its instant: {line}"
            );
        }
    }
    // The record and epoch lines are untouched by the audit.
    let lines = file_lines(&path);
    let record_seqs: Vec<u64> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .map(|line| line["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(record_seqs, vec![0, 1, 2]);
    assert!(
        lines
            .iter()
            .filter(|line| line["type"] == "epoch")
            .all(|line| line["run_id"].as_str().is_some()),
        "the epoch headers survive the audit rewrite"
    );

    // A reopen keeps the audits and appends new ones: the second pass flips
    // seq 0 (epoch start 1000 < 3000) and the audit history accumulates.
    drop(ledger);
    let reopened = enabled_ledger(&path);
    let filter = TombstoneFilter {
        before_started_at_ms: Some(3_000),
        ..TombstoneFilter::default()
    };
    assert_eq!(reopened.tombstone(&filter).unwrap().tombstoned(), 1);
    assert_eq!(audit_seqs(&path), vec![1, 2, 0]);

    // The in-memory reader parses the audit lines: the snapshot exposes them
    // and the records/aggregates stay intact (a reader that ignores unknown
    // kinds keeps working; this reader knows the additive kind).
    let snapshot = read_ledger(&path).expect("the audited ledger must parse");
    assert_eq!(snapshot.tombstone_audits().len(), 3);
    assert_eq!(snapshot.records().len(), 3);
    assert_eq!(snapshot.aggregates().len(), 2);
    assert_eq!(snapshot.schema(), rhizoma_observability::LEDGER_SCHEMA_ID);
}

// ---------------------------------------------------------------------------
// Rotation hardening (T7, S8): the review advisories on the T1 rotation —
// the exact 1 MiB boundary, same-second numeric suffixes, the rotation
// boundary that keeps a post-rotation rewrite from duplicating the rotated
// prefix, the re-emitted epoch header, and the rotation-failure counter.
// ---------------------------------------------------------------------------

/// The exact byte length of the record line the ledger writes for `seq` in
/// epoch 0 of `oversized_ledger`'s fixture (same encoding path, so the
/// length pins the real line).
fn record_line_len(seq: u64) -> u64 {
    let value = serde_json::json!({
        "type": "record",
        "seq": seq,
        "epoch": 0,
        "run_id": "run-a",
        "version": "1.0.0",
        "started_at_ms": 1_000,
        "kind": "query",
        "outcome": "ok",
        "content_digest": digest_hex("q1"),
        "raw_payload": null,
        "pruned": false,
    });
    serde_json::to_string(&value)
        .expect("the record line must encode")
        .len() as u64
        + 1
}

/// Pads `path` with `0` JSON-number lines (2 bytes each) plus a final bare
/// `0` when a single byte remains, so the file size is exactly `target`.
fn pad_exact(path: &Path, target: u64) {
    use std::io::Write;
    let current = fs::metadata(path).expect("the ledger must exist").len();
    assert!(
        target >= current,
        "the padding target must not shrink the file"
    );
    let mut remaining = target - current;
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(path)
        .expect("the ledger must be appendable");
    while remaining >= 2 {
        file.write_all(b"0\n").expect("the pad must write");
        remaining -= 2;
    }
    if remaining == 1 {
        file.write_all(b"0").expect("the pad must write");
    }
}

#[test]
fn the_rotation_boundary_is_exact_at_one_mebibyte() {
    let scratch = Scratch::new("rotate-exact");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);

    // Pad so the next record write lands the file at exactly 1 MiB - 1: a
    // file below the bound must not rotate on the next write.
    let next_record = record_line_len(1);
    pad_exact(
        &path,
        rhizoma_observability::ledger::DEFAULT_MAX_BYTES - 1 - next_record,
    );
    ledger.record(Query, RO::Ok, "q1", None).unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().len(),
        rhizoma_observability::ledger::DEFAULT_MAX_BYTES - 1
    );
    assert!(
        siblings(&path).is_empty(),
        "a 1 MiB-1 ledger must not rotate on the next write"
    );

    // Pad to exactly 1 MiB: the next write rotates before appending.
    pad_exact(&path, rhizoma_observability::ledger::DEFAULT_MAX_BYTES);
    ledger.record(Query, RO::Ok, "q2", None).unwrap();
    let sibs = siblings(&path);
    assert_eq!(
        sibs.len(),
        1,
        "a ledger at exactly 1 MiB must rotate on the next write, got {sibs:?}"
    );
    assert_dated_sibling_shape(&sibs[0]);
    let fresh = file_lines(&path);
    assert_eq!(
        fresh.len(),
        2,
        "the fresh file must hold the epoch header and the post-rotation record"
    );
    assert_eq!(fresh[0]["type"], "epoch");
    assert_eq!(fresh[1]["seq"], 1);
}

/// The UTC stamp `YYYYMMDDTHHMMSSZ` of now, computed test-side. The product
/// keeps its own std-only implementation; duplicating the calendar math here
/// keeps the probe independent of it (the product's stamp shape is pinned by
/// `assert_dated_sibling_shape`).
fn now_utc_stamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the system clock must be past the epoch")
        .as_secs();
    let (year, month, day) = test_civil_from_days((secs / 86_400) as i64);
    format!(
        "{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z",
        secs % 86_400 / 3_600,
        secs % 3_600 / 60,
        secs % 60
    )
}

/// Days since the Unix epoch to a proleptic Gregorian `(year, month, day)`
/// (Howard Hinnant's `civil_from_days`), the test-side copy of the product's
/// stamp math.
fn test_civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = (z - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * shifted_month + 2) / 5 + 1) as u32;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

/// The dated sibling name `<path>.<stamp>.jsonl`, the test-side copy of the
/// product's sibling naming.
fn rotated_sibling_path(path: &Path, stamp: &str) -> PathBuf {
    let name = path
        .file_name()
        .expect("the ledger path has a file name")
        .to_string_lossy()
        .into_owned();
    let sibling = format!("{name}.{stamp}.jsonl");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(sibling),
        _ => PathBuf::from(sibling),
    }
}

/// The outcome of one same-second probe attempt: the rotation collided with
/// the pre-created sibling (the assertion-bearing path) or the UTC second
/// rolled over between pre-creation and rotation (retry).
enum SameSecondProbe {
    Collision,
    Straddle,
}

/// One attempt of the same-second probe: pre-create an empty sibling at the
/// current UTC stamp so the rotation's `O_EXCL` reservation is guaranteed to
/// collide while the second holds, trigger the rotation, and assert the
/// numeric-suffix behavior and the no-loss invariant. Returns `Straddle`
/// when the rotation's stamp differs from the pre-computed one (the second
/// rolled over): the orphan pre-created file is removed and the caller
/// retries. The scratch directory drops with the helper either way.
fn run_same_second_probe() -> SameSecondProbe {
    let scratch = Scratch::new("rotate-same-second");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();

    // Pre-create an empty sibling at the current UTC stamp: the rotation's
    // reservation is guaranteed to collide with it while the second holds,
    // so the numeric suffix kicks in without wall-clock luck.
    let stamp = now_utc_stamp();
    let pre_created = rotated_sibling_path(&path, &stamp);
    fs::write(&pre_created, b"").expect("the pre-created sibling must be writable");

    // Trigger the rotation.
    ledger.record(Query, RO::Ok, "q2", None).unwrap();

    let sibs = siblings(&path);
    let suffixed: Vec<&PathBuf> = sibs
        .iter()
        .filter(|sib| {
            sib.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".2.jsonl"))
        })
        .collect();
    if suffixed.is_empty() {
        // Straddle: the rotation's stamp differs from the pre-computed one
        // (the second rolled over), so it took a plain name and the
        // pre-created file is an orphan. Remove the orphan explicitly so the
        // retry starts clean (the scratch drops with the helper regardless).
        let _ = fs::remove_file(&pre_created);
        return SameSecondProbe::Straddle;
    }

    // The rotation landed in the pre-computed second: the collision forced
    // the numeric suffix instead of overwriting the sibling.
    assert_eq!(
        sibs.len(),
        2,
        "the pre-created sibling and the rotated sibling must both exist, got {sibs:?}"
    );
    let rotated = suffixed[0];
    let rotated_name = rotated.file_name().unwrap().to_string_lossy().into_owned();
    // Distinct names: one plain (the pre-created one), one suffixed.
    let plain: Vec<&PathBuf> = sibs.iter().filter(|sib| *sib != rotated).collect();
    assert_eq!(
        plain.len(),
        1,
        "exactly one sibling must keep the plain dated name, got {sibs:?}"
    );
    let plain_name = plain[0].file_name().unwrap().to_string_lossy().into_owned();
    assert_ne!(
        rotated_name, plain_name,
        "the siblings must carry distinct names, got {rotated_name} / {plain_name}"
    );
    assert!(
        !plain_name.ends_with(".2.jsonl"),
        "the pre-created sibling keeps the plain dated name, got {plain_name}"
    );

    // The rotated sibling carries the pre-computed stamp: the collision
    // happened within the same second, so the suffix is what keeps the two
    // siblings distinct.
    let stamp_of = |name: &str| {
        let rest = name.strip_prefix("ledger.jsonl.").expect("sibling prefix");
        rest[..16].to_owned()
    };
    let rotated_stamp = stamp_of(&rotated_name);
    assert_eq!(
        rotated_stamp, stamp,
        "the rotation must land in the pre-computed second, got {rotated_name} vs {stamp}"
    );
    assert!(
        rotated_stamp[..8].chars().all(|c| c.is_ascii_digit())
            && &rotated_stamp[8..9] == "T"
            && rotated_stamp[9..15].chars().all(|c| c.is_ascii_digit())
            && rotated_stamp.ends_with('Z'),
        "the suffixed sibling stamp must be YYYYMMDDTHHMMSSZ, got {rotated_stamp}"
    );

    // No record is lost across the collision: q1 (seq 0) is in the rotated
    // sibling, q2 (seq 1) in the fresh file, and the pre-created empty
    // sibling holds no records.
    let rotated_seqs: Vec<u64> = file_lines(rotated)
        .iter()
        .filter(|line| line["type"] == "record")
        .map(|line| line["seq"].as_u64().expect("record seq"))
        .collect();
    assert_eq!(
        rotated_seqs,
        vec![0],
        "the rotated sibling must hold the pre-rotation record"
    );
    assert_eq!(
        file_lines(&pre_created).len(),
        0,
        "the pre-created sibling must stay empty"
    );
    let fresh = file_lines(&path);
    assert_eq!(
        fresh.len(),
        2,
        "the fresh file must hold the epoch header and the post-rotation record"
    );
    assert_eq!(fresh[0]["type"], "epoch");
    assert_eq!(fresh[1]["type"], "record");
    assert_eq!(fresh[1]["seq"], 1);

    // The in-memory view is untouched by the rotation.
    assert_eq!(ledger.records().len(), 2);

    SameSecondProbe::Collision
}

#[test]
fn same_second_rotations_take_numeric_suffixes_and_lose_nothing() {
    // The probe pre-creates a same-second sibling so the rotation's `O_EXCL`
    // reservation is guaranteed to collide; a UTC-second straddle between
    // pre-creation and rotation is retried (bounded), never asserted on.
    // The plain dated name a first rotation takes is pinned by
    // `rotation_moves_an_oversized_ledger_to_a_dated_sibling_and_starts_a_fresh_file`.
    for _attempt in 1..=20u32 {
        if matches!(run_same_second_probe(), SameSecondProbe::Collision) {
            return;
        }
    }
    panic!(
        "the same-second probe straddled a UTC second boundary on all 20 attempts; \
         this is a timing artifact of the probe, not a product failure"
    );
}

#[test]
fn a_post_rotation_rewrite_never_duplicates_the_rotated_prefix() {
    let scratch = Scratch::new("rotate-rewrite");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    ledger
        .record(Query, RO::Ok, "q2", Some(&big_payload()))
        .unwrap();
    // The next write rotates: the sibling keeps seqs 0 and 1. q3 carries the
    // additive JSON query payload so the tombstone filter below matches it.
    ledger
        .record(
            Query,
            RO::Ok,
            "q3",
            Some(&query_payload_json("gamma", Some(1), None, None)),
        )
        .unwrap();
    let sibs = siblings(&path);
    assert_eq!(sibs.len(), 1);
    let sibling_seqs = |file: &Path| -> Vec<u64> {
        file_lines(file)
            .iter()
            .filter(|line| line["type"] == "record")
            .map(|line| line["seq"].as_u64().expect("record seq"))
            .collect()
    };
    assert_eq!(sibling_seqs(&sibs[0]), vec![0, 1]);

    // The retention rewrite must supersede only the post-rotation records:
    // the rotated prefix stays in its sibling and is never re-materialized
    // into the active file.
    let report = ledger.prune_raw_payloads(2).unwrap();
    assert_eq!(report.pruned(), 2);
    assert_eq!(
        sibling_seqs(&path),
        vec![2],
        "the active file must keep only the post-rotation record"
    );
    assert_eq!(
        sibling_seqs(&sibs[0]),
        vec![0, 1],
        "the sibling keeps its own history untouched"
    );
    let text = fs::read_to_string(&path).unwrap();
    assert!(
        !text.contains("alpha"),
        "the pruned payload must be gone from the active file"
    );
    assert!(
        text.contains("gamma"),
        "the retained payload must survive the rewrite"
    );
    let sibling_text = fs::read_to_string(&sibs[0]).unwrap();
    assert!(
        sibling_text.contains("alpha"),
        "the sibling must keep its pre-rotation payloads"
    );

    // The tombstone rewrite path is rotation-aware too: a second rewrite
    // still keeps only the post-rotation record in the active file.
    let filter = TombstoneFilter {
        query_substring: Some("gamma".to_string()),
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone(&filter).unwrap().tombstoned(), 1);
    assert_eq!(sibling_seqs(&path), vec![2]);
    assert_eq!(sibling_seqs(&sibs[0]), vec![0, 1]);

    // The in-memory view is untouched by the rotation and the rewrites.
    assert_eq!(ledger.records().len(), 3);
}

#[test]
fn rotation_re_emits_the_open_epoch_header_and_reopening_continues_the_counter() {
    let scratch = Scratch::new("rotate-epoch");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger.open_epoch("run-b", "1.1.0", 2_000).unwrap(); // epoch 1
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    // The next write rotates; the open epoch is epoch 1.
    ledger.record(Query, RO::Ok, "q2", None).unwrap();

    // The live file is self-describing: it carries the open epoch header.
    let fresh = file_lines(&path);
    assert_eq!(
        fresh[0]["type"], "epoch",
        "the post-rotation live file must carry the epoch header"
    );
    assert_eq!(fresh[0]["epoch"], 1);
    assert_eq!(fresh[0]["run_id"], "run-b");
    assert_eq!(fresh[1]["type"], "record");
    assert_eq!(fresh[1]["seq"], 1);

    // Reopening continues the epoch counter instead of resetting to 0 and
    // colliding with the sibling's epoch 0.
    drop(ledger);
    let reopened = enabled_ledger(&path);
    assert_eq!(reopened.open_epoch("run-c", "1.2.0", 3_000).unwrap(), 2);
    assert_eq!(reopened.record(Query, RO::Ok, "q3", None).unwrap(), 2);
    let lines = file_lines(&path);
    let last = lines.last().expect("the ledger must have lines");
    assert_eq!(last["type"], "record");
    assert_eq!(last["seq"], 2);
    assert_eq!(last["epoch"], 2);
}

#[test]
#[cfg(unix)]
fn a_failed_rotation_increments_the_counter_and_the_write_still_lands() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("rotate-fail-counter");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    assert_eq!(
        ledger.rotation_failures(),
        0,
        "a fresh ledger has no rotation failures"
    );

    // A read-only directory: the rotation cannot happen, but the write still
    // lands in the active file and the failure is counted.
    fs::set_permissions(&scratch.0, fs::Permissions::from_mode(0o500)).unwrap();
    ledger.record(Query, RO::Ok, "q2", None).unwrap();
    ledger.record(Query, RO::Ok, "q3", None).unwrap();
    fs::set_permissions(&scratch.0, fs::Permissions::from_mode(0o755)).unwrap();

    assert_eq!(
        ledger.rotation_failures(),
        2,
        "each failed rotation must increment the counter"
    );
    let lines = file_lines(&path);
    assert_eq!(lines.len(), 4, "the active file must keep every line");
    assert!(
        siblings(&path).is_empty(),
        "a failed rotation must not produce a sibling"
    );

    // Once the directory is writable again, the rotation succeeds and the
    // counter stays put: it counts failures only. q4 is small so the fresh
    // file stays below the bound and q5 does not rotate a second time.
    ledger.record(Query, RO::Ok, "q4", None).unwrap();
    ledger.record(Query, RO::Ok, "q5", None).unwrap();
    assert_eq!(
        ledger.rotation_failures(),
        2,
        "a successful rotation must not increment the counter"
    );
    assert_eq!(siblings(&path).len(), 1);
    let fresh = file_lines(&path);
    assert_eq!(
        fresh.len(),
        3,
        "the fresh file must hold the epoch header and the post-rotation records"
    );
    assert_eq!(fresh[0]["type"], "epoch");
    assert_eq!(fresh[1]["seq"], 3);
    assert_eq!(fresh[2]["seq"], 4);
}

#[test]
fn a_post_rotation_rewrite_keeps_the_open_epoch_header_even_without_new_records() {
    let scratch = Scratch::new("rotate-rewrite-epoch");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    // The next write rotates; opening an epoch with no record after the
    // rotation leaves the active file without any post-rotation record.
    ledger.open_epoch("run-b", "1.1.0", 2_000).unwrap();

    // A rewrite after the rotation must keep the live file self-describing:
    // the open epoch header survives even though no post-rotation record
    // belongs to it.
    ledger.prune_raw_payloads(0).unwrap();
    let lines = file_lines(&path);
    let epoch_lines: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "epoch")
        .collect();
    assert_eq!(
        epoch_lines.len(),
        1,
        "the rewrite must keep exactly the open epoch header, got {lines:?}"
    );
    assert_eq!(epoch_lines[0]["epoch"], 1);
    assert_eq!(epoch_lines[0]["run_id"], "run-b");
    assert!(
        lines.iter().all(|line| line["type"] != "record"),
        "no post-rotation record exists, so none may be re-materialized: {lines:?}"
    );

    // Reopening continues the epoch counter from the header.
    drop(ledger);
    let reopened = enabled_ledger(&path);
    assert_eq!(reopened.open_epoch("run-c", "1.2.0", 3_000).unwrap(), 2);
}

// ---------------------------------------------------------------------------
// Combined prune pass (T8 item 6): one test combining the `--before-seq`
// strip boundary with the OR-combined S7 filters (`--test`, `--query`,
// `--before`) through `prune_with_tombstones`, proving the filter
// interaction (the filter matches against the payloads as they stand before
// the strip; the strip runs first and the tombstone loop never recounts a
// record the strip already flipped) and that a record no filter matches is
// left stored-data-unchanged.
// ---------------------------------------------------------------------------

#[test]
fn the_combined_prune_pass_interacts_the_strip_boundary_with_the_or_filters() {
    let scratch = Scratch::new("combined-prune");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    // Four epochs so each filter matches a distinct record and one record
    // matches nothing: seq 0 (epoch start 1000), seq 1 (test tag, start
    // 5000), seq 2 (query "gamma", start 9000), seq 3 (start 13000, no
    // match for any filter).
    ledger.open_epoch("run-0", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-alpha",
            Some(&query_payload_json("alpha", Some(1), None, None)),
        )
        .unwrap();
    ledger.open_epoch("run-1", "1.1.0", 5_000).unwrap();
    ledger
        .record_with_test(
            Query,
            RO::Ok,
            "q-beta",
            Some(&query_payload_json("beta", Some(0), None, None)),
            true,
        )
        .unwrap();
    ledger.open_epoch("run-2", "1.2.0", 9_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-gamma",
            Some(&query_payload_json("gamma", Some(2), None, None)),
        )
        .unwrap();
    ledger.open_epoch("run-3", "1.3.0", 13_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-delta",
            Some(&query_payload_json("delta", Some(3), None, None)),
        )
        .unwrap();

    // The combined pass: strip below seq 2 AND tombstone the OR filter
    // (test tag OR query "gamma" OR epoch start before 6000).
    let filter = TombstoneFilter {
        test: true,
        query_substring: Some("gamma".to_string()),
        before_started_at_ms: Some(6_000),
    };
    let report = ledger.prune_with_tombstones(2, &filter).unwrap();
    // The strip flips seq 0 and seq 1 (payloads below the boundary); the
    // tombstone loop then flips only seq 2 — seq 0 and seq 1 already carry
    // the pruned flag from the strip, so they are never recounted, and seq
    // 3 matches no filter.
    assert_eq!(
        report.pruned(),
        2,
        "seq 0 and seq 1 strip below the boundary"
    );
    assert_eq!(report.tombstoned(), 1, "only seq 2 is newly tombstoned");
    assert_eq!(report.records(), 4);
    assert_eq!(report.epochs(), 4);

    let records = ledger.records();
    assert!(records[0].pruned() && records[0].raw_payload().is_none());
    assert!(records[1].pruned() && records[1].raw_payload().is_none());
    assert!(
        records[2].pruned() && records[2].raw_payload().is_some(),
        "tombstoning flips the flag and never strips the payload"
    );
    // The record no filter matches is left stored-data-unchanged.
    assert!(
        !records[3].pruned() && records[3].raw_payload().is_some(),
        "the unmatched record keeps its payload and its live flag"
    );
    assert_eq!(
        records[3].query_payload().query.as_deref(),
        Some("delta"),
        "the unmatched record's payload is untouched"
    );

    // Exactly one audit record, for the one newly tombstoned seq (T8 item
    // 2): the strip flips are retention strips, not tombstone flips.
    let audit_seqs: Vec<u64> = file_lines(&path)
        .iter()
        .filter(|line| line["type"] == "tombstone_audit")
        .map(|line| line["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(audit_seqs, vec![2]);

    // Every line survives: four epochs, four records, one audit.
    let lines = file_lines(&path);
    assert_eq!(lines.iter().filter(|l| l["type"] == "epoch").count(), 4);
    assert_eq!(lines.iter().filter(|l| l["type"] == "record").count(), 4);
    assert_eq!(
        lines
            .iter()
            .filter(|l| l["type"] == "tombstone_audit")
            .count(),
        1
    );

    // A repeated pass is a no-op: nothing left to flip, nothing written.
    let before = fs::read_to_string(&path).unwrap();
    let repeat = ledger.prune_with_tombstones(2, &filter).unwrap();
    assert_eq!(repeat.pruned(), 0);
    assert_eq!(repeat.tombstoned(), 0);
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        before,
        "a pass that flips nothing writes nothing"
    );
}

// ---------------------------------------------------------------------------
// Strip/tombstone skip-test split (T8 item 7 fix): the strip pass skips only
// already-STRIPPED records (a tombstoned record below the boundary keeps
// being stripped — pre-T8 retention), while the tombstone flip pass skips
// already-FLIPPED records. Both skip tests live next to each other in
// `retention_strip_target` / `retention_flip_target`.
// ---------------------------------------------------------------------------

#[test]
fn a_tombstoned_record_below_the_prune_boundary_still_has_its_payload_stripped() {
    let scratch = Scratch::new("tombstone-then-prune");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-alpha",
            Some(&query_payload_json("alpha", Some(1), None, None)),
        )
        .unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q-beta",
            Some(&query_payload_json("beta", Some(2), None, None)),
        )
        .unwrap();

    // Tombstone seq 0: the flag flips and the payload stays on disk.
    let filter = TombstoneFilter {
        query_substring: Some("alpha".to_string()),
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone(&filter).unwrap().tombstoned(), 1);
    assert!(
        ledger.records()[0].raw_payload().is_some(),
        "tombstoning flips the flag and never strips the payload"
    );

    // Pruning below seq 2 strips BOTH payloads: the tombstoned record's
    // payload is stripped too (pre-T8 retention — the strip pass skips only
    // already-stripped records, never tombstoned ones).
    let report = ledger.prune_raw_payloads(2).unwrap();
    assert_eq!(
        report.pruned(),
        2,
        "the tombstoned record below the boundary is stripped as well"
    );
    assert!(ledger.records()[0].raw_payload().is_none());
    assert!(ledger.records()[1].raw_payload().is_none());
    let text = fs::read_to_string(&path).unwrap();
    assert!(
        !text.contains("alpha") && !text.contains("beta"),
        "the file shows both raw payloads gone: {text}"
    );

    // Prune twice: the second pass is a no-op (already-stripped records are
    // skipped, and a pass that flips nothing writes nothing).
    let before = fs::read_to_string(&path).unwrap();
    let repeat = ledger.prune_raw_payloads(2).unwrap();
    assert_eq!(repeat.pruned(), 0, "the second prune pass strips nothing");
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        before,
        "a pass that flips nothing writes nothing"
    );

    // Tombstone twice: the second pass is a no-op as well.
    let tombstone_repeat = ledger.tombstone(&filter).unwrap();
    assert_eq!(
        tombstone_repeat.tombstoned(),
        0,
        "the second tombstone pass flips nothing"
    );

    // A record stripped by prune is NOT re-tombstoned: the preview excludes
    // it (already handled), and the strip removed the query text the filter
    // would have matched anyway.
    assert!(
        ledger.tombstone_candidates(&filter).is_empty(),
        "a stripped record is never re-tombstoned"
    );
    let broad = TombstoneFilter::default();
    assert!(
        ledger
            .tombstone_candidates(&TombstoneFilter {
                before_started_at_ms: Some(2_000),
                ..broad
            })
            .is_empty(),
        "stripped records are excluded from every tombstone filter"
    );
}

// ---------------------------------------------------------------------------
// T9 hardening: the unknown-line-type message (R3-UNKNOWN-TYPE-MSG), the
// physical line-order invariant (R3-AUDIT-ORDER-UNPINNED) and the
// payload-redactor JSON handling (the T8 verifier's pre-existing finding).
// ---------------------------------------------------------------------------

#[test]
fn an_unknown_line_type_names_every_supported_kind_in_the_error() {
    let scratch = Scratch::new("unknown-type");
    let path = scratch.path("ledger.jsonl");
    fs::write(
        &path,
        "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000}\n{\"type\":\"bogus\"}\n",
    )
    .expect("the scratch ledger must be writable");
    let error = read_ledger(&path).expect_err("an unknown kind must refuse loudly");
    let message = error.to_string();
    assert!(
        message.contains("epoch, record or tombstone_audit"),
        "the error must list every supported kind: {message}"
    );
    assert!(
        message.contains("bogus"),
        "the error must name the unknown kind: {message}"
    );
}

/// The intended physical line-order invariant (T9, R3-AUDIT-ORDER-UNPINNED),
/// pinned: a rewrite (tombstone/prune) re-converges the physical order to
/// epochs, then records, then tombstone_audit lines; a record appended after
/// a rewrite lands AFTER the audit lines (the append path writes at
/// end-of-file), so the physical audit position is operation-dependent.
/// Readers collect by type, so parsing never depends on the physical order:
/// the snapshot carries every record in append order and every audit in
/// append order regardless of where the lines sit.
#[test]
fn the_physical_line_order_is_epochs_records_audits_and_appends_land_after_audits() {
    let scratch = Scratch::new("audit-order");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q1",
            Some(&query_payload_json("alpha", Some(1), None, None)),
        )
        .unwrap();
    ledger
        .record(
            Query,
            RO::Ok,
            "q2",
            Some(&query_payload_json("beta", Some(1), None, None)),
        )
        .unwrap();

    let types = |path: &Path| -> Vec<String> {
        file_lines(path)
            .iter()
            .map(|line| line["type"].as_str().expect("a known type").to_string())
            .collect()
    };

    // The tombstone rewrite re-converges the order: epoch, records, audit.
    let filter = TombstoneFilter {
        query_substring: Some("beta".to_string()),
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone(&filter).unwrap().tombstoned(), 1);
    assert_eq!(
        types(&path),
        vec!["epoch", "record", "record", "tombstone_audit"],
        "a rewrite emits epochs, then records, then audit lines"
    );

    // A record appended after the rewrite lands AFTER the audit lines: the
    // append path writes at end-of-file, so the physical order shifts.
    ledger.record(Query, RO::Ok, "q3", Some("gamma")).unwrap();
    assert_eq!(
        types(&path),
        vec!["epoch", "record", "record", "tombstone_audit", "record"],
        "an appended record lands after the audit lines"
    );

    // The next rewrite re-converges to epochs/records/audits.
    ledger.prune_raw_payloads(100).unwrap();
    assert_eq!(
        types(&path),
        vec!["epoch", "record", "record", "record", "tombstone_audit"],
        "the next rewrite re-converges the order"
    );

    // Readers collect by type: parsing is order-independent. The snapshot
    // carries every record in append order and every audit in append order,
    // regardless of the physical positions pinned above.
    let snapshot = read_ledger(&path).expect("the ledger must read back");
    let seqs: Vec<u64> = snapshot.records().iter().map(LedgerRecord::seq).collect();
    assert_eq!(seqs, vec![0, 1, 2], "records collect in append order");
    assert_eq!(snapshot.tombstone_audits().len(), 1);
    assert_eq!(snapshot.tombstone_audits()[0].seq(), 1);
}

#[test]
fn a_json_escaped_quoted_secret_is_redacted_and_the_payload_stays_valid_json() {
    let scratch = Scratch::new("payload-json-redaction");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();

    // A payload whose query field carries a JSON-escaped quoted secret — the
    // shape the emission seam persists (json_escape turns the query's quotes
    // into `\"`). The ledger-side payload redactor must understand the
    // escaping: the secret value goes and the document stays parseable.
    let payload = r#"{"now_ms":2000,"query":"call api_key=\"my secret value\" now"}"#;
    ledger.record(Query, RO::Ok, "q1", Some(payload)).unwrap();

    let snapshot = read_ledger(&path).expect("the ledger must read back");
    let stored = snapshot.records()[0]
        .raw_payload()
        .expect("the payload survives");
    let parsed: serde_json::Value =
        serde_json::from_str(stored).expect("the persisted payload must stay valid JSON");
    let query = parsed["query"].as_str().expect("the query field");
    assert!(
        !query.contains("my secret value"),
        "the secret must not survive: {stored}"
    );
    assert!(
        query.contains("[REDACTED]"),
        "the quoted value is redacted: {stored}"
    );
    assert!(
        query.starts_with("call ") && query.ends_with(" now"),
        "the benign framing around the secret stays verbatim: {stored}"
    );

    // Benign quoted text stays verbatim: a quoted value under a non-secret
    // key is not a secret pair.
    let benign = r#"{"query":"she said \"hello world\" loudly"}"#;
    ledger.record(Query, RO::Ok, "q2", Some(benign)).unwrap();
    let snapshot = read_ledger(&path).expect("the ledger must read back");
    let stored = snapshot.records()[1]
        .raw_payload()
        .expect("the payload survives");
    let parsed: serde_json::Value = serde_json::from_str(stored).expect("valid JSON");
    assert_eq!(
        parsed["query"].as_str(),
        Some("she said \"hello world\" loudly"),
        "benign quoted text stays verbatim: {stored}"
    );
}

#[test]
fn a_trailing_key_with_no_value_keeps_the_payload_valid_json() {
    let scratch = Scratch::new("payload-trailing-key");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();

    // A query ending in `token=`: in the persisted JSON the `=` is the last
    // content char and the `"` after it is the JSON string terminator, not a
    // value quote. The redactor must not consume it (the pre-T9 corruption:
    // the terminator was treated as a value quote and the document broke).
    let payload = r#"{"now_ms":2000,"query":"find token="}"#;
    ledger.record(Query, RO::Ok, "q1", Some(payload)).unwrap();

    let snapshot = read_ledger(&path).expect("the ledger must read back");
    let stored = snapshot.records()[0]
        .raw_payload()
        .expect("the payload survives");
    let parsed: serde_json::Value =
        serde_json::from_str(stored).expect("the persisted payload must stay valid JSON");
    assert_eq!(
        parsed["query"].as_str(),
        Some("find token="),
        "the trailing key= stays verbatim: {stored}"
    );
}

#[test]
fn a_payload_with_a_trailing_key_in_the_query_stays_valid_json_when_another_field_follows() {
    // T15 (R2-002) end-to-end: the emission seam persists the query field
    // additively, so a query ending with a sensitive `key=` lands in a
    // payload with further fields after it. T9 only covered the query-last
    // order; with another field after the query the pre-T15 payload redactor
    // consumed the JSON string terminator plus the next field's opening
    // quote and broke the persisted payload. It must stay parseable JSON in
    // every field order, with every field intact.
    let scratch = Scratch::new("payload-trailing-key-not-last");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();

    let payload = r#"{"now_ms":2000,"total_ms":2.5,"stage_latency_ms":{"stage":1.5},"query":"find token=","n_results":3,"n_candidates":7}"#;
    ledger.record(Query, RO::Ok, "q1", Some(payload)).unwrap();

    let snapshot = read_ledger(&path).expect("the ledger must read back");
    let stored = snapshot.records()[0]
        .raw_payload()
        .expect("the payload survives");
    let parsed: serde_json::Value = serde_json::from_str(stored).unwrap_or_else(|error| {
        panic!("the persisted payload must stay valid JSON ({error}): {stored}")
    });
    assert_eq!(parsed["query"].as_str(), Some("find token="));
    assert_eq!(parsed["n_results"], serde_json::json!(3));
    assert_eq!(parsed["n_candidates"], serde_json::json!(7));
    assert_eq!(parsed["now_ms"], serde_json::json!(2000));
    assert_eq!(parsed["total_ms"], serde_json::json!(2.5));
    assert_eq!(parsed["stage_latency_ms"]["stage"], serde_json::json!(1.5));
}

// ---------------------------------------------------------------------------
// Seq integrity: two independent writers appending to one ledger file never
// reuse a seq. The seq counter is per-handle in-memory state seeded once at
// construction, so a writer whose handle was opened before another appended
// must re-seed it from the persisted tail before it writes. The probes below
// interleave the writers deterministically or via a barrier, with no sleeps,
// so they cannot be flaky.
// ---------------------------------------------------------------------------

/// Record seqs of a ledger file, in physical line order.
fn record_seqs(path: &Path) -> Vec<u64> {
    file_lines(path)
        .iter()
        .filter(|line| line["type"] == "record")
        .map(|line| line["seq"].as_u64().expect("record seq"))
        .collect()
}

#[test]
fn two_handles_in_one_process_never_reuse_a_seq() {
    let scratch = Scratch::new("two-handles");
    let path = scratch.path("ledger.jsonl");

    // Writer A opens first and lands seq 0.
    let a = enabled_ledger(&path);
    a.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    assert_eq!(a.record(Query, RO::Ok, "q1", None).unwrap(), 0);

    // Writer B opens AFTER A's record: its construction-time counter seeds
    // at 1 and it appends seq 1.
    let b = enabled_ledger(&path);
    assert_eq!(b.record(Query, RO::Ok, "q2", None).unwrap(), 1);

    // Writer A's handle was opened before B appended, so A's counter is
    // stale at 1. A's next record must re-seed from the persisted tail and
    // land seq 2 — never reuse B's seq 1.
    assert_eq!(
        a.record(Query, RO::Ok, "q3", None).unwrap(),
        2,
        "a stale counter must re-seed from the file, never reuse a seq"
    );

    // No existing record was rewritten and the file stays additive: the
    // epoch header plus three records, seqs 0, 1, 2, all distinct, and the
    // existing reader reads the file back unchanged in shape.
    let lines = file_lines(&path);
    assert_eq!(lines.len(), 4, "epoch header plus three records");
    assert_eq!(record_seqs(&path), vec![0, 1, 2]);
    let snapshot = read_ledger(&path).expect("the ledger must read back");
    assert_eq!(snapshot.records().len(), 3);
    assert_eq!(
        snapshot
            .records()
            .iter()
            .map(LedgerRecord::seq)
            .collect::<Vec<u64>>(),
        vec![0, 1, 2],
        "the reader collects the records in append order"
    );
    // Each writer's in-memory view keeps the records it loaded at
    // construction plus its own appends: A holds seqs 0 and 2, B holds
    // seqs 0 and 1 — distinct, never reused.
    let seqs_of = |ledger: &UsageLedger| -> Vec<u64> {
        ledger.records().iter().map(LedgerRecord::seq).collect()
    };
    assert_eq!(seqs_of(&a), vec![0, 2]);
    assert_eq!(seqs_of(&b), vec![0, 1]);
}

/// Env carrying the ledger path into the child process of
/// `two_processes_never_reuse_a_seq`; its presence selects the child branch.
const CHILD_LEDGER_ENV: &str = "RHIZOMA_CHILD_LEDGER_PATH";

#[test]
fn two_processes_never_reuse_a_seq() {
    // Child branch: a separate process appends one record through a fresh
    // handle over the same file. It announces readiness (handle constructed,
    // counter seeded from the file), waits for the parent's go-ahead on
    // stdin, then appends and prints the seq it used. The harness's own
    // status lines are skipped by scanning for the markers, so the protocol
    // is deterministic regardless of them.
    if let Ok(path) = std::env::var(CHILD_LEDGER_ENV) {
        let ledger = enabled_ledger(Path::new(&path));
        ledger.open_epoch("run-child", "1.0.0", 2_000).unwrap();
        println!("ready");
        let mut go = String::new();
        std::io::stdin()
            .read_line(&mut go)
            .expect("the parent must signal the child");
        assert_eq!(go.trim(), "go", "the child receives the parent's go-ahead");
        let seq = ledger
            .record(Query, RO::Ok, "q-child", None)
            .expect("the child must append");
        println!("seq {seq}");
        return;
    }

    // Parent branch: the parent holds handle A, the child holds its own
    // handle B over the same file — two independent writers, two processes.
    let scratch = Scratch::new("two-processes");
    let path = scratch.path("ledger.jsonl");
    let a = enabled_ledger(&path);
    a.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    assert_eq!(a.record(Query, RO::Ok, "q1", None).unwrap(), 0);

    let exe = std::env::current_exe().expect("the test binary must locate itself");
    let mut child = std::process::Command::new(exe)
        .arg("--exact")
        .arg("two_processes_never_reuse_a_seq")
        .arg("--nocapture")
        .env(CHILD_LEDGER_ENV, &path)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("the child process must spawn");

    use std::io::{BufRead, BufReader, Write};
    let mut stdout = BufReader::new(child.stdout.take().expect("the child stdout must pipe"));

    // Wait for the child's readiness marker (skipping harness noise): the
    // child's handle is now constructed and its counter seeded at 1 — while
    // the parent's counter also stands at 1.
    let mut ready = false;
    loop {
        let mut line = String::new();
        if stdout.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if line.trim() == "ready" {
            ready = true;
            break;
        }
    }
    assert!(
        ready,
        "the child process must announce its constructed handle"
    );

    // The parent's record lands BEFORE the child's append: the child's
    // counter (seeded at construction, before this record) is now stale.
    assert_eq!(a.record(Query, RO::Ok, "q2", None).unwrap(), 1);

    // Go-ahead: the child appends. Its handle was opened before the parent
    // appended, so it must re-seed from the persisted tail and land seq 2 —
    // never reuse the parent's seq 1.
    child
        .stdin
        .take()
        .expect("the child stdin must pipe")
        .write_all(b"go\n")
        .expect("the parent must signal the child");
    let mut child_seq: Option<u64> = None;
    loop {
        let mut line = String::new();
        if stdout.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if let Some(rest) = line.trim().strip_prefix("seq ") {
            child_seq = Some(
                rest.trim()
                    .parse()
                    .expect("the child reports its seq as a number"),
            );
            break;
        }
    }
    let status = child.wait().expect("the child process must exit");
    assert!(
        status.success(),
        "the child process must succeed (seq line: {child_seq:?})"
    );
    assert_eq!(
        child_seq,
        Some(2),
        "a separate process with a stale counter must re-seed, never reuse a seq"
    );

    // The file holds every record with a distinct seq, nothing rewritten,
    // and the existing reader reads it back: epoch 0 (parent), record seq 0
    // (parent), epoch 1 (child), record seq 1 (parent), record seq 2 (child).
    assert_eq!(record_seqs(&path), vec![0, 1, 2]);
    let snapshot = read_ledger(&path).expect("the two-process ledger must read back");
    assert_eq!(snapshot.records().len(), 3);
    assert_eq!(snapshot.epochs().len(), 2);
}

/// PRESERVE pin: a single writer keeps its seq progression across rotation,
/// reopen and prune — the re-seed never regresses a counter into the rotated
/// prefix and never renumbers a record.
#[test]
fn a_single_writer_continues_its_seq_progression_across_rotation_and_prune() {
    let scratch = Scratch::new("single-writer-rotation");
    let path = scratch.path("ledger.jsonl");
    let ledger = oversized_ledger(&path);
    // seq 0 lands and pushes the file past the rotation bound.
    ledger
        .record(Query, RO::Ok, "q1", Some(&big_payload()))
        .unwrap();
    // The next write rotates; seq 1 lands in the fresh file.
    ledger.record(Query, RO::Ok, "q2", None).unwrap();
    assert_eq!(siblings(&path).len(), 1);

    // A second handle over the post-rotation file seeds from the fresh file
    // only (the sibling's seq 0 is its own history): the writer continues at
    // seq 2, never regressing into the rotated prefix.
    drop(ledger);
    let reopened = enabled_ledger(&path);
    assert_eq!(reopened.record(Query, RO::Ok, "q3", None).unwrap(), 2);

    // The prune pass supersedes the active file only; the rotated sibling
    // keeps seq 0 and the active file keeps seqs 1 and 2.
    let report = reopened.prune_raw_payloads(2).unwrap();
    assert_eq!(
        report.pruned(),
        0,
        "nothing below the boundary carries a payload here"
    );
    assert_eq!(report.records(), 2);
    assert_eq!(record_seqs(&path), vec![1, 2]);
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0]);

    // The next append continues at seq 3: the re-seed sees seqs 1 and 2 on
    // disk and never renumbers them.
    assert_eq!(reopened.record(Query, RO::Ok, "q4", None).unwrap(), 3);
    assert_eq!(record_seqs(&path), vec![1, 2, 3]);
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0]);

    // Every seq across the sibling and the active file is distinct, and the
    // existing reader reads the active file back.
    let snapshot = read_ledger(&path).expect("the ledger must read back");
    assert_eq!(snapshot.records().len(), 3);
    let mut all_seqs = record_seqs(&siblings(&path)[0]);
    all_seqs.extend(record_seqs(&path));
    all_seqs.sort_unstable();
    let distinct = all_seqs.windows(2).all(|pair| pair[0] != pair[1]);
    assert!(
        distinct,
        "no seq is reused across sibling and active file: {all_seqs:?}"
    );
}

/// The read→write race: the seq counter is per-handle in-memory state, so a
/// writer that re-seeds it from the persisted tail and then appends is two
/// steps, not one. Two writers that both re-seed before either appends draw
/// the SAME seq and reuse it. The probes above interleave deterministically;
/// this one makes them genuinely simultaneous — a barrier releases every
/// writer in the same instant, with no sleeps — so one writer's re-seed lands
/// inside another's re-seed→append window. The seed batch widens that window:
/// a longer tail keeps a writer inside the re-seed scan long enough for the
/// barrier-released peers to reach their own. Every writer holds its own
/// handle, so nothing but the shared file serializes them.
#[test]
fn simultaneous_writers_never_reuse_a_seq() {
    let scratch = Scratch::new("simultaneous-writers");
    let path = scratch.path("ledger.jsonl");

    // Seed batch: one epoch and a body of records, so the re-seed scan has a
    // real tail to walk on every append.
    let seed = enabled_ledger(&path);
    seed.open_epoch("run-seed", "1.0.0", 1_000).unwrap();
    for index in 0..150 {
        seed.record(Query, RO::Ok, &format!("seed-{index}"), None)
            .unwrap();
    }
    drop(seed);
    let seeded = record_seqs(&path);
    assert_eq!(seeded.len(), 150, "the seed batch lands 150 records");

    // Six independent writers, each with its own handle over the same file.
    // A barrier releases all six in the same instant of every round; there are
    // no sleeps, so the only thing that can keep a seq unique is the ledger
    // itself serializing the re-seed→append window across writers.
    const WRITERS: usize = 6;
    const ROUNDS: usize = 30;
    let barrier = Arc::new(Barrier::new(WRITERS));
    let mut threads = Vec::with_capacity(WRITERS);
    for writer in 0..WRITERS {
        let path = path.clone();
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            // The handle is constructed inside the thread, after the seed
            // batch, so every writer seeds its counter from the same tail.
            let ledger = enabled_ledger(&path);
            for round in 0..ROUNDS {
                // Synchronized start: every writer waits for the others, then
                // all six append in the same instant.
                barrier.wait();
                ledger
                    .record(Query, RO::Ok, &format!("w{writer}-r{round}"), None)
                    .expect("a writer append must succeed");
            }
        }));
    }
    for thread in threads {
        thread.join().expect("a writer thread must not panic");
    }

    // No seq is reused: every record seq in the file is distinct, the seed
    // batch is untouched (no existing record rewritten), and the file stays
    // additive — seed batch plus one record per writer per round.
    let seqs = record_seqs(&path);
    assert_eq!(
        seqs.len(),
        150 + WRITERS * ROUNDS,
        "the file stays additive: seed batch plus every writer round"
    );
    let mut sorted = seqs.clone();
    sorted.sort_unstable();
    let duplicates: Vec<u64> = sorted
        .windows(2)
        .filter(|pair| pair[0] == pair[1])
        .map(|pair| pair[0])
        .collect();
    assert!(
        duplicates.is_empty(),
        "simultaneous writers must never reuse a seq, found duplicates: {duplicates:?}"
    );
    // The seed batch is byte-for-byte the prefix it was: no existing record
    // was rewritten by a concurrent writer.
    assert_eq!(
        &seqs[..150],
        &seeded[..],
        "the seed batch is never rewritten"
    );
}

/// An `open_epoch` that triggers the rotation leaves the live file carrying
/// only epoch headers — the records moved to the dated sibling. A handle that
/// reopens such a header-only live file seeds its counter from nothing, so the
/// re-seed must recover the high-water from the retained rotated history or it
/// reuses a seq the sibling already carries.
#[test]
fn a_reopen_after_an_epoch_rotation_never_reuses_a_rotated_seq() {
    let scratch = Scratch::new("epoch-rotation-reopen");
    let path = scratch.path("ledger.jsonl");

    // Push the live file past the rotation bound with three records (seq 0-2),
    // each well under the bound so none of them rotates on its own.
    let writer = oversized_ledger(&path);
    let payload = "x".repeat(400_000);
    writer.record(Query, RO::Ok, "q0", Some(&payload)).unwrap();
    writer.record(Query, RO::Ok, "q1", Some(&payload)).unwrap();
    writer.record(Query, RO::Ok, "q2", Some(&payload)).unwrap();

    // open_epoch triggers the rotation: the records move to the dated sibling
    // and the live file is left header-only.
    writer.open_epoch("run-b", "1.1.0", 2_000).unwrap();
    assert_eq!(siblings(&path).len(), 1, "the rotation landed one sibling");
    assert!(
        record_seqs(&path).is_empty(),
        "the live file is header-only"
    );
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0, 1, 2]);

    // A fresh handle over the header-only live file seeds its counter at 0.
    // Its next record must continue past the rotated history, not reuse seq 0.
    let reopen = enabled_ledger(&path);
    assert_eq!(reopen.record(Query, RO::Ok, "q3", None).unwrap(), 3);
    assert_eq!(record_seqs(&path), vec![3]);

    // The rotated history is untouched and reads back intact.
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0, 1, 2]);
    let snapshot = read_ledger(&path).expect("the live ledger reads back");
    assert_eq!(snapshot.records().len(), 1);
}
