//! Concurrent cleanup integrity (T4, S2): the retention passes serialize with
//! concurrent appends and rotations under the sidecar write lock and refresh
//! the persisted active state under it before rewriting. A stale handle must
//! never lose a peer's append, re-flip or resurrect a peer's tombstone, drop a
//! peer's audit entry, re-materialize a rotated prefix, or collapse legacy
//! duplicate rows — the authoritative disk order (with multiplicity) is what
//! survives a rewrite. Single-handle retention and failure semantics are
//! pinned unchanged.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::ledger::TombstoneFilter;
use rhizoma_observability::{
    LedgerConfig, LedgerError, MAX_BOUND_BYTES, RecordKind, RecordOutcome, UsageLedger, read_ledger,
};

use RecordKind::Query;
use RecordOutcome as RO;

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-ledger-cleanup-{}-{}-{}",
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

/// A ledger whose raw-payload bound is the maximum, so rotation probes can
/// push the live file past the 1 MiB bound with a few records.
fn oversized_ledger(path: &Path) -> UsageLedger {
    let config = LedgerConfig {
        ledger_enabled: true,
        ledger_path: Some(path.to_path_buf()),
        max_raw_payload_bytes: MAX_BOUND_BYTES,
    };
    let ledger = UsageLedger::new(config).expect("an enabled ledger with a path must construct");
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
}

fn file_lines(path: &Path) -> Vec<serde_json::Value> {
    let text = fs::read_to_string(path).expect("ledger file must exist");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("every ledger line must be JSON"))
        .collect()
}

fn record_lines(path: &Path) -> Vec<serde_json::Value> {
    file_lines(path)
        .into_iter()
        .filter(|line| line["type"] == "record")
        .collect()
}

fn record_seqs(path: &Path) -> Vec<u64> {
    record_lines(path)
        .iter()
        .map(|line| line["seq"].as_u64().expect("record seq"))
        .collect()
}

fn audit_seqs(path: &Path) -> Vec<u64> {
    file_lines(path)
        .iter()
        .filter(|line| line["type"] == "tombstone_audit")
        .map(|line| line["seq"].as_u64().expect("audit seq"))
        .collect()
}

/// Sibling files of `path` (anything named `<name>.*`), sorted; the hidden
/// lock sidecar never matches the prefix.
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

fn query_payload(query: &str) -> String {
    serde_json::json!({ "query": query, "n_results": 1 }).to_string()
}

fn filter_matching(substring: &str) -> TombstoneFilter {
    TombstoneFilter {
        query_substring: Some(substring.to_string()),
        ..TombstoneFilter::default()
    }
}

/// One hand-written record line with the given seq and raw payload, so a
/// fixture can carry legacy shapes (duplicate seqs) the writing API never
/// produces.
fn legacy_record(seq: u64, payload: &str) -> String {
    format!(
        r#"{{"type":"record","seq":{seq},"epoch":0,"run_id":"run-a","version":"1.0.0","started_at_ms":1000,"kind":"query","outcome":"ok","content_digest":"00","raw_payload":"{payload}","pruned":false}}"#
    )
}

/// Writes a legacy ledger by hand: one epoch header plus the given record lines.
fn write_legacy_ledger(path: &Path, records: &[String]) {
    let epoch =
        r#"{"type":"epoch","epoch":0,"run_id":"run-a","version":"1.0.0","started_at_ms":1000}"#;
    let mut text = String::from(epoch);
    text.push('\n');
    for record in records {
        text.push_str(record);
        text.push('\n');
    }
    fs::write(path, text).expect("the legacy ledger must be writable");
}

/// Writes a legacy ledger by hand: the given epoch header lines (any order or
/// multiplicity) followed by the given record lines, so a fixture can carry
/// legacy epoch shapes (unused, duplicate, multi-epoch) the writing API never
/// produces.
fn write_legacy_ledger_with_epochs(path: &Path, epochs: &[String], records: &[String]) {
    let mut text = String::new();
    for epoch in epochs {
        text.push_str(epoch);
        text.push('\n');
    }
    for record in records {
        text.push_str(record);
        text.push('\n');
    }
    fs::write(path, text).expect("the legacy ledger must be writable");
}

/// Handle A opens an epoch and lands seq 0 with payload `alpha`; peer B is
/// constructed over the same file while A's state stays stale.
fn stale_pair(path: &Path) -> (UsageLedger, UsageLedger) {
    let a = enabled_ledger(path);
    a.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    a.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    let b = enabled_ledger(path);
    (a, b)
}

/// A stale handle's rewrite never loses a peer's append across all three
/// maintenance methods: each phase appends through a fresh peer while A stays
/// stale, then runs one pass.
#[test]
fn a_stale_handle_never_loses_a_peer_append_across_all_three_passes() {
    let scratch = Scratch::new("stale-all-passes");
    let path = scratch.path("ledger.jsonl");
    let (a, b) = stale_pair(&path);

    // Prune: B appends seq 1; A's stale prune must keep it.
    b.record(Query, RO::Ok, "q2", Some(&query_payload("beta")))
        .unwrap();
    assert_eq!(a.prune_raw_payloads(1).unwrap().pruned(), 1);
    assert_eq!(record_seqs(&path), vec![0, 1]);
    assert!(fs::read_to_string(&path).unwrap().contains("beta"));

    // Tombstone: C appends seq 2; A's stale tombstone must keep it.
    let c = enabled_ledger(&path);
    c.record(Query, RO::Ok, "q3", Some(&query_payload("gamma")))
        .unwrap();
    assert_eq!(
        a.tombstone(&filter_matching("beta")).unwrap().tombstoned(),
        1
    );
    assert_eq!(record_seqs(&path), vec![0, 1, 2]);
    assert!(fs::read_to_string(&path).unwrap().contains("gamma"));

    // Combined: D appends seq 3; A's stale combined pass must keep it.
    let d = enabled_ledger(&path);
    d.record(Query, RO::Ok, "q4", Some(&query_payload("delta")))
        .unwrap();
    let report = a
        .prune_with_tombstones(0, &filter_matching("gamma"))
        .unwrap();
    assert_eq!(report.tombstoned(), 1);
    assert_eq!(record_seqs(&path), vec![0, 1, 2, 3]);
    assert!(fs::read_to_string(&path).unwrap().contains("delta"));
}

/// A peer's tombstone survives a stale handle's later pass: the stale handle
/// adopts the peer's flip and audit under the lock, so the record is never
/// resurrected, the flip never recounted, the audit never lost.
#[test]
fn a_peer_tombstone_survives_without_resurrection_or_audit_loss() {
    let scratch = Scratch::new("peer-tombstone");
    let path = scratch.path("ledger.jsonl");
    let a = enabled_ledger(&path);
    a.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    a.record(Query, RO::Ok, "q1", Some(&query_payload("alpha")))
        .unwrap();
    a.record(Query, RO::Ok, "q2", Some(&query_payload("beta")))
        .unwrap();

    // The peer tombstones seq 1 and writes its audit before A's pass.
    let b = enabled_ledger(&path);
    assert_eq!(
        b.tombstone(&filter_matching("beta")).unwrap().tombstoned(),
        1
    );
    assert_eq!(audit_seqs(&path), vec![1]);

    // A is stale (holds seq 1 as unpruned): its pass adopts the peer's state.
    assert_eq!(
        a.tombstone(&filter_matching("alpha")).unwrap().tombstoned(),
        1
    );
    assert_eq!(
        audit_seqs(&path),
        vec![1, 0],
        "peer audit survives, new flip appends"
    );
    let snapshot = read_ledger(&path).unwrap();
    assert!(snapshot.records()[0].pruned(), "A's match is tombstoned");
    assert!(
        snapshot.records()[1].pruned(),
        "peer tombstone never resurrected"
    );
}

/// A stale handle's rewrite never re-materializes a rotated prefix: a peer
/// rotation moves the active records to a dated sibling, so the refresh moves
/// the rewrite boundary to the first persisted record and the sibling stays.
#[test]
fn a_stale_handle_never_resurrects_a_peer_rotation() {
    let scratch = Scratch::new("stale-rotation");
    let path = scratch.path("ledger.jsonl");
    let a = oversized_ledger(&path);
    let payload = "x".repeat(600_000);
    a.record(Query, RO::Ok, "q0", Some(&payload)).unwrap();
    a.record(Query, RO::Ok, "q1", Some(&payload)).unwrap();

    // The peer's append rotates the live file into a sibling and lands in the
    // fresh file: the rotated prefix (seqs 0, 1) leaves the active file.
    let b = enabled_ledger(&path);
    b.record(Query, RO::Ok, "q2", Some("beta")).unwrap();
    assert_eq!(siblings(&path).len(), 1);
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0, 1]);
    assert_eq!(record_seqs(&path), vec![2]);

    assert_eq!(a.prune_raw_payloads(2).unwrap().pruned(), 2);
    assert_eq!(
        record_seqs(&path),
        vec![2],
        "only the post-rotation record remains"
    );
    assert_eq!(
        record_seqs(&siblings(&path)[0]),
        vec![0, 1],
        "sibling untouched"
    );
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains("beta"));
    assert!(
        !text.contains(&"x".repeat(100)),
        "no rotated payload leaks back"
    );
}

/// The header-only rotation case: a peer rotation leaving the live file
/// without any record must not be re-materialized — the boundary is recovered
/// from the retained rotated history.
#[test]
fn a_stale_handle_never_resurrects_a_header_only_rotation() {
    let scratch = Scratch::new("stale-header-only");
    let path = scratch.path("ledger.jsonl");
    let a = oversized_ledger(&path);
    let payload = "x".repeat(600_000);
    a.record(Query, RO::Ok, "q0", Some(&payload)).unwrap();
    a.record(Query, RO::Ok, "q1", Some(&payload)).unwrap();

    // The peer opens an epoch: rotation moves both records to a sibling and
    // leaves the live file header-only.
    let b = enabled_ledger(&path);
    b.open_epoch("run-b", "1.1.0", 2_000).unwrap();
    assert_eq!(siblings(&path).len(), 1);
    assert!(
        record_seqs(&path).is_empty(),
        "the live file is header-only"
    );
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0, 1]);

    // A stale prune still supersedes the file: no rotated prefix leaks back.
    assert_eq!(a.prune_raw_payloads(0).unwrap().pruned(), 0);
    assert!(
        record_seqs(&path).is_empty(),
        "no rotated record leaks back"
    );
    assert_eq!(record_seqs(&siblings(&path)[0]), vec![0, 1]);
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains("run-b"), "live file stays self-describing");
    assert!(!text.contains(&"x".repeat(100)));
}

/// Legacy duplicate seq rows survive a stale pass with multiplicity and disk
/// order: two distinct records sharing one seq (the historical duplicate-seq
/// shape) are never collapsed into each other.
#[test]
fn legacy_duplicate_seq_rows_survive_with_multiplicity_and_disk_order() {
    let scratch = Scratch::new("legacy-dup-seq");
    let path = scratch.path("ledger.jsonl");
    write_legacy_ledger(
        &path,
        &[legacy_record(7, "first"), legacy_record(7, "second")],
    );

    let a = enabled_ledger(&path); // loads [7(first), 7(second)]
    let b = enabled_ledger(&path);
    b.record(Query, RO::Ok, "q8", Some("eight")).unwrap(); // seq 8

    // A is stale (missing seq 8). A pass that strips nothing still supersedes
    // the file: both seq-7 rows survive with distinct payloads, in disk order.
    a.prune_raw_payloads(0).unwrap();
    let records = record_lines(&path);
    let seqs: Vec<u64> = records
        .iter()
        .map(|line| line["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, vec![7, 7, 8], "disk order with multiplicity");
    assert_eq!(records[0]["raw_payload"], serde_json::json!("first"));
    assert_eq!(records[1]["raw_payload"], serde_json::json!("second"));
    assert_eq!(records[2]["raw_payload"], serde_json::json!("eight"));
}

/// Interleaved appends keep the authoritative disk order and never reuse a
/// seq: a handle whose view diverged from disk (B opened, A appended, B
/// appended) refreshes to [0, 1, 2], never the upsert order [0, 2, 1] whose
/// low tail would let a stale writer reuse a seq.
#[test]
fn interleaved_appends_keep_disk_order_and_never_reuse_a_seq() {
    let scratch = Scratch::new("interleave-order");
    let path = scratch.path("ledger.jsonl");

    let a = enabled_ledger(&path);
    a.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    a.record(Query, RO::Ok, "q0", None).unwrap(); // seq 0

    // E and B both seed from [0]; B's counter stands at 1.
    let e = enabled_ledger(&path);
    let b = enabled_ledger(&path);

    // A appends seq 1 (B and E now stale). B appends seq 2; B's view is [0, 2].
    a.record(Query, RO::Ok, "q1", None).unwrap();
    b.record(Query, RO::Ok, "q2", None).unwrap();

    // B's pass refreshes from disk: the authoritative order is [0, 1, 2].
    b.prune_raw_payloads(0).unwrap();
    assert_eq!(record_seqs(&path), vec![0, 1, 2], "disk order preserved");

    // E's counter is stale at 1; its re-seed reads the tail (seq 2) and
    // continues at 3 — never reusing seq 2.
    assert_eq!(e.record(Query, RO::Ok, "q3", None).unwrap(), 3);
    assert_eq!(record_seqs(&path), vec![0, 1, 2, 3]);
}

/// Duplicate epoch headers and audit rows survive a stale pass with
/// multiplicity: legacy shapes the writing API never produces are never
/// collapsed by the refresh.
#[test]
fn duplicate_epoch_and_audit_ids_survive_a_refresh() {
    let scratch = Scratch::new("legacy-dup-ids");
    let path = scratch.path("ledger.jsonl");
    let epoch =
        r#"{"type":"epoch","epoch":0,"run_id":"run-a","version":"1.0.0","started_at_ms":1000}"#;
    let record = legacy_record(0, "null");
    let audit = r#"{"type":"tombstone_audit","seq":0,"tombstoned_at_ms":5}"#;
    // A duplicate epoch-0 header and a duplicate seq-0 audit row.
    fs::write(
        &path,
        format!("{epoch}\n{epoch}\n{record}\n{audit}\n{audit}\n"),
    )
    .unwrap();

    let a = enabled_ledger(&path);
    let b = enabled_ledger(&path);
    b.record(Query, RO::Ok, "q1", None).unwrap(); // seq 1

    // A stale pass supersedes the file: both duplicate rows survive.
    a.prune_raw_payloads(0).unwrap();
    let lines = file_lines(&path);
    assert_eq!(
        lines.iter().filter(|l| l["type"] == "epoch").count(),
        2,
        "duplicate epoch header survives"
    );
    assert_eq!(
        lines
            .iter()
            .filter(|l| l["type"] == "tombstone_audit")
            .count(),
        2,
        "duplicate audit row survives"
    );
    assert_eq!(record_seqs(&path), vec![0, 1]);
}

/// A missing or externally emptied file never resurrects stale rows: the
/// refresh drops the handle's stale active rows instead of writing them back.
#[test]
fn a_missing_or_emptied_file_never_resurrects_stale_rows() {
    // Externally emptied.
    let scratch = Scratch::new("emptied");
    let path = scratch.path("ledger.jsonl");
    let a = enabled_ledger(&path);
    a.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    a.record(Query, RO::Ok, "q1", Some("alpha")).unwrap(); // seq 0
    fs::write(&path, "").unwrap();
    a.prune_raw_payloads(0).unwrap();
    assert!(
        file_lines(&path).iter().all(|l| l["type"] != "record"),
        "no stale record resurrected into the emptied file"
    );

    // Externally removed.
    let scratch = Scratch::new("missing");
    let path = scratch.path("ledger.jsonl");
    let b = enabled_ledger(&path);
    b.open_epoch("run-b", "1.0.0", 1_000).unwrap();
    b.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();
    fs::remove_file(&path).unwrap();
    b.prune_raw_payloads(0).unwrap();
    if path.exists() {
        assert!(
            file_lines(&path).iter().all(|l| l["type"] != "record"),
            "no stale record resurrected into the removed file"
        );
    }
}

/// PRESERVE: single-handle retention semantics are unchanged — strip below
/// the boundary, one audit per flip, an idempotent re-pass writes nothing, and
/// the combined pass strips first and never recounts an already-flipped record.
#[test]
fn a_single_handle_pass_keeps_the_existing_retention_semantics() {
    let scratch = Scratch::new("single-handle");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger
        .record(Query, RO::Ok, "q1", Some(&query_payload("alpha")))
        .unwrap();
    ledger
        .record_with_test(Query, RO::Ok, "q2", Some(&query_payload("beta")), true)
        .unwrap();
    ledger.open_epoch("run-b", "1.1.0", 5_000).unwrap();
    ledger
        .record(Query, RO::Abstain, "q3", Some(&query_payload("gamma")))
        .unwrap();

    let report = ledger.prune_raw_payloads(1).unwrap();
    assert_eq!(report.pruned(), 1);
    assert_eq!(report.records(), 3);
    assert_eq!(report.epochs(), 2);

    let test_filter = TombstoneFilter {
        test: true,
        ..TombstoneFilter::default()
    };
    assert_eq!(ledger.tombstone(&test_filter).unwrap().tombstoned(), 1);
    assert_eq!(audit_seqs(&path), vec![1]);

    // Idempotent: the second pass flips nothing and writes nothing.
    let before = fs::read_to_string(&path).unwrap();
    assert_eq!(ledger.tombstone(&test_filter).unwrap().tombstoned(), 0);
    assert_eq!(fs::read_to_string(&path).unwrap(), before);
    assert_eq!(audit_seqs(&path), vec![1]);

    // Combined: the strip runs first and the tombstone loop never recounts a
    // record the strip already flipped.
    let report = ledger
        .prune_with_tombstones(3, &filter_matching("gamma"))
        .unwrap();
    assert_eq!(report.pruned(), 2);
    assert_eq!(report.tombstoned(), 0);
    assert_eq!(audit_seqs(&path), vec![1], "no new flip, no new audit");
    let text = fs::read_to_string(&path).unwrap();
    assert!(!text.contains("beta") && !text.contains("gamma"));
    assert!(
        read_ledger(&path)
            .unwrap()
            .records()
            .iter()
            .all(|r| r.pruned())
    );
}

/// PRESERVE: a failed maintenance pass leaves the handle and the file exactly
/// as they were — no half-written state, no counter advance — and the handle
/// stays usable for the next append.
#[test]
fn a_failed_maintenance_pass_leaves_the_handle_and_the_file_unchanged() {
    let scratch = Scratch::new("failed-pass");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
    ledger.record(Query, RO::Ok, "q1", Some("alpha")).unwrap();

    // Block the rewrite scratch: the scratch file cannot be written.
    fs::create_dir(scratch.path("ledger.jsonl.tmp")).unwrap();
    let error = ledger
        .prune_raw_payloads(1)
        .expect_err("the blocked rewrite must fail");
    assert!(matches!(error, LedgerError::Storage(_)), "got {error:?}");

    assert_eq!(ledger.records().len(), 1);
    assert_eq!(ledger.records()[0].raw_payload(), Some("alpha"));
    assert!(!ledger.records()[0].pruned());
    assert!(fs::read_to_string(&path).unwrap().contains("alpha"));

    // The handle stays usable: the next append continues the progression.
    fs::remove_dir(scratch.path("ledger.jsonl.tmp")).unwrap();
    assert_eq!(ledger.record(Query, RO::Ok, "q2", None).unwrap(), 1);
    assert_eq!(record_seqs(&path), vec![0, 1]);
}

/// Blocker regression: an out-of-order legacy ledger with NO rotation never
/// loses a middle seq. A first-record seq is not a rotation boundary, so each
/// pass supersedes the file with the complete ordered snapshot — seq 6 survives
/// a prune, a tombstone and a combined pass alike.
#[test]
fn an_out_of_order_legacy_ledger_never_loses_a_middle_seq() {
    let scratch = Scratch::new("out-of-order-seq");
    let path = scratch.path("ledger.jsonl");
    let write = || {
        write_legacy_ledger(
            &path,
            &[
                legacy_record(7, "seven"),
                legacy_record(6, "six"),
                legacy_record(8, "eight"),
            ],
        );
    };
    // The legacy records all started at 1000, so this filter matches every one.
    let matches_all = || TombstoneFilter {
        before_started_at_ms: Some(2_000),
        ..TombstoneFilter::default()
    };

    write();
    enabled_ledger(&path).prune_raw_payloads(0).unwrap();
    assert_eq!(record_seqs(&path), vec![7, 6, 8], "prune keeps seq 6");

    write();
    enabled_ledger(&path).tombstone(&matches_all()).unwrap();
    assert_eq!(record_seqs(&path), vec![7, 6, 8], "tombstone keeps seq 6");

    write();
    enabled_ledger(&path)
        .prune_with_tombstones(0, &matches_all())
        .unwrap();
    assert_eq!(record_seqs(&path), vec![7, 6, 8], "combined keeps seq 6");
}

/// Blocker regression: audit multiplicity survives a stale pass. A peer extends
/// the audit history with a duplicate seq the stale handle already carries, and
/// the rewrite keeps every audit line: membership is by full row, never by seq
/// alone, so a duplicate is never collapsed.
#[test]
fn audit_multiplicity_survives_a_stale_pass() {
    let scratch = Scratch::new("audit-multiplicity");
    let path = scratch.path("ledger.jsonl");
    let epoch =
        r#"{"type":"epoch","epoch":0,"run_id":"run-a","version":"1.0.0","started_at_ms":1000}"#;
    let records = format!(
        "{}\n{}\n{}\n",
        legacy_record(0, "zero"),
        legacy_record(1, "one"),
        legacy_record(2, "two")
    );
    let audit = |seq: u64, ms: i64| {
        format!(r#"{{"type":"tombstone_audit","seq":{seq},"tombstoned_at_ms":{ms}}}"#)
    };
    // The stale handle loads three record rows and its two audit rows (seq 0, 1).
    fs::write(
        &path,
        format!("{epoch}\n{records}{}\n{}\n", audit(0, 5), audit(1, 6)),
    )
    .unwrap();
    let a = enabled_ledger(&path);

    // A peer extends the audit history to four rows on the three records: a
    // duplicate seq-1 row plus a new seq-2 row the stale handle does not carry.
    fs::write(
        &path,
        format!(
            "{epoch}\n{records}{}\n{}\n{}\n{}\n",
            audit(0, 5),
            audit(1, 6),
            audit(1, 6),
            audit(2, 7)
        ),
    )
    .unwrap();

    a.prune_raw_payloads(0).unwrap();
    assert_eq!(
        audit_seqs(&path),
        vec![0, 1, 1, 2],
        "every audit row survives, the duplicate included"
    );
    assert_eq!(record_seqs(&path), vec![0, 1, 2], "records untouched");
}

/// Blocker regression: unused and duplicate epoch headers survive a rewrite.
/// The headers `[0, 1, 2, 0]` are the disk truth — written verbatim in disk
/// order with multiplicity — never collapsed to the referenced subset by an
/// inferred rotation boundary.
#[test]
fn unused_and_duplicate_epoch_headers_survive_a_rewrite() {
    let scratch = Scratch::new("epoch-multiplicity");
    let path = scratch.path("ledger.jsonl");
    let header = |epoch: u64, run: &str| {
        format!(
            r#"{{"type":"epoch","epoch":{epoch},"run_id":"{run}","version":"1.0.0","started_at_ms":1000}}"#
        )
    };
    let record = |seq: u64, epoch: u64, payload: &str| {
        format!(
            r#"{{"type":"record","seq":{seq},"epoch":{epoch},"run_id":"run-a","version":"1.0.0","started_at_ms":1000,"kind":"query","outcome":"ok","content_digest":"00","raw_payload":"{payload}","pruned":false}}"#
        )
    };
    // Headers [0, 1, 2, 0]: epoch 1 is unused, epoch 0 is duplicated. The
    // records (seq 5 in epoch 0, seq 7 in epoch 2) make the first-record seq
    // look like a rotation boundary, so a referenced+last reconstruction would
    // drop the unused epoch 1 and the duplicate epoch 0.
    write_legacy_ledger_with_epochs(
        &path,
        &[
            header(0, "run-a"),
            header(1, "run-b"),
            header(2, "run-c"),
            header(0, "run-a"),
        ],
        &[record(5, 0, "zero"), record(7, 2, "two")],
    );

    let a = enabled_ledger(&path);
    a.prune_raw_payloads(0).unwrap();
    let epochs: Vec<u64> = file_lines(&path)
        .iter()
        .filter(|l| l["type"] == "epoch")
        .map(|l| l["epoch"].as_u64().unwrap())
        .collect();
    assert_eq!(
        epochs,
        vec![0, 1, 2, 0],
        "unused and duplicate epoch headers survive verbatim"
    );
    assert_eq!(record_seqs(&path), vec![5, 7], "records intact");
}

/// PRESERVE: the refresh's audit merge is membership by full row: the
/// snapshot rows survive verbatim — disk order, multiplicity, identical
/// duplicates included — and the handle's rows the snapshot no longer carries
/// (including identical duplicates among them) are appended after them in
/// handle order, never collapsed and never reordered. Pins the merge the
/// lookup-index membership answers identically to a full-row scan.
#[test]
fn audit_merge_keeps_snapshot_rows_and_appends_the_handle_only_suffix() {
    let scratch = Scratch::new("audit-merge-suffix");
    let path = scratch.path("ledger.jsonl");
    let epoch =
        r#"{"type":"epoch","epoch":0,"run_id":"run-a","version":"1.0.0","started_at_ms":1000}"#;
    let records = format!(
        "{}\n{}\n",
        legacy_record(0, "zero"),
        legacy_record(1, "one")
    );
    let audit = |seq: u64, ms: i64| {
        format!(r#"{{"type":"tombstone_audit","seq":{seq},"tombstoned_at_ms":{ms}}}"#)
    };
    // The handle loads records [0, 1] and audit rows [(0,5), (1,6), (1,6)]:
    // an identical duplicate among its own rows.
    fs::write(
        &path,
        format!(
            "{epoch}\n{records}{}\n{}\n{}\n",
            audit(0, 5),
            audit(1, 6),
            audit(1, 6)
        ),
    )
    .unwrap();
    let a = enabled_ledger(&path);

    // A peer rewrites the file: records [0, 1, 2] and audit rows
    // [(0,5), (0,5), (2,7)] — a duplicate of the handle's seq-0 row plus a
    // new row the handle does not carry.
    fs::write(
        &path,
        format!(
            "{epoch}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            legacy_record(0, "zero"),
            legacy_record(1, "one"),
            legacy_record(2, "two"),
            audit(0, 5),
            audit(0, 5),
            audit(2, 7)
        ),
    )
    .unwrap();

    a.prune_raw_payloads(0).unwrap();
    let audits: Vec<(u64, i64)> = file_lines(&path)
        .iter()
        .filter(|l| l["type"] == "tombstone_audit")
        .map(|l| {
            (
                l["seq"].as_u64().expect("audit seq"),
                l["tombstoned_at_ms"].as_i64().expect("audit instant"),
            )
        })
        .collect();
    assert_eq!(
        audits,
        vec![(0, 5), (0, 5), (2, 7), (1, 6), (1, 6)],
        "snapshot rows verbatim, then the handle-only suffix in handle order"
    );
    assert_eq!(record_seqs(&path), vec![0, 1, 2], "records untouched");
}

/// Blocker regression: a prune whose boundary is past every seq reports the
/// true count and persists every record. The legacy out-of-order ledger
/// `[7, 6, 8, 9, 10, 11]` with `--before-seq 12` strips all six and keeps all
/// six — never the inferred-boundary loss that reports one count and persists
/// fewer.
#[test]
fn a_prune_past_every_seq_reports_and_persists_every_record() {
    let scratch = Scratch::new("prune-past-every-seq");
    let path = scratch.path("ledger.jsonl");
    write_legacy_ledger(
        &path,
        &[
            legacy_record(7, "seven"),
            legacy_record(6, "six"),
            legacy_record(8, "eight"),
            legacy_record(9, "nine"),
            legacy_record(10, "ten"),
            legacy_record(11, "eleven"),
        ],
    );

    let a = enabled_ledger(&path);
    let report = a.prune_raw_payloads(12).unwrap();
    assert_eq!(report.pruned(), 6, "every record is stripped");
    assert_eq!(
        record_seqs(&path),
        vec![7, 6, 8, 9, 10, 11],
        "every record persists in disk order"
    );
    let text = fs::read_to_string(&path).unwrap();
    assert!(
        !text.contains("seven") && !text.contains("eleven"),
        "the payloads are stripped"
    );
}
