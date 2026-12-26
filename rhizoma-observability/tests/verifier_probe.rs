//! Independent verifier probes for T8 items 3, 4 and 5 (tombstone audit,
//! retention semantics, epoch re-emit counter). Read-only verification: this
//! file lives only in the verifier's scratch copy.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::ledger::TombstoneFilter;
use rhizoma_observability::{
    LEDGER_SCHEMA_ID, LedgerConfig, LedgerRecord, RecordKind, RecordOutcome, UsageLedger,
    read_ledger,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "verifier-observability-{}-{}-{}",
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
    let text = fs::read_to_string(path).expect("the ledger file must exist");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("every line is JSON"))
        .collect()
}

fn audit_lines(path: &Path) -> Vec<serde_json::Value> {
    file_lines(path)
        .into_iter()
        .filter(|line| line["type"] == "tombstone_audit")
        .collect()
}

fn add_records(ledger: &UsageLedger, names: &[&str]) {
    for name in names {
        ledger
            .record(
                RecordKind::Query,
                RecordOutcome::Ok,
                name,
                Some(&format!(r#"{{"query":"{name}"}}"#)),
            )
            .expect("the record lands");
    }
}

#[test]
fn verifier_tombstone_audit_one_line_per_flip_survives_rewrite_rotation_reopen() {
    let scratch = Scratch::new("audit");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).expect("epoch");
    add_records(&ledger, &["alpha", "beta", "gamma"]);

    // No audit lines before any tombstone.
    assert!(
        audit_lines(&path).is_empty(),
        "a fresh ledger has no audits"
    );

    // One tombstone pass flipping seq 1 -> exactly one audit line.
    let report = ledger
        .tombstone(&TombstoneFilter {
            query_substring: Some("beta".to_string()),
            ..TombstoneFilter::default()
        })
        .expect("tombstone");
    assert_eq!(report.tombstoned(), 1);
    let audits = audit_lines(&path);
    assert_eq!(audits.len(), 1, "exactly one audit line per flipped seq");
    assert_eq!(audits[0]["seq"], serde_json::json!(1));
    assert!(
        audits[0]["tombstoned_at_ms"].as_i64().is_some(),
        "the audit carries the instant: {}",
        audits[0]
    );
    assert_eq!(
        audits[0]["type"],
        serde_json::json!("tombstone_audit"),
        "the additive kind"
    );

    // The schema string is unchanged and the epoch line keeps its shape.
    assert_eq!(LEDGER_SCHEMA_ID, "rhizoma-usage-ledger/1");
    let snapshot = read_ledger(&path).expect("reads back");
    assert_eq!(snapshot.schema(), LEDGER_SCHEMA_ID);
    let epoch = file_lines(&path)
        .into_iter()
        .find(|line| line["type"] == "epoch")
        .expect("the epoch line survives");
    assert_eq!(epoch["run_id"], serde_json::json!("run-a"));

    // A reader that ignores unknown kinds still parses every line: the
    // audit line is additive and never corrupts the record/epoch lines.
    let lines = file_lines(&path);
    let parsed_records: Vec<LedgerRecord> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .map(|line| serde_json::from_value(line.clone()).expect("record parses"))
        .collect();
    assert_eq!(parsed_records.len(), 3, "all three records still parse");
    assert!(
        lines.iter().all(|line| matches!(
            line["type"].as_str(),
            Some("epoch") | Some("record") | Some("tombstone_audit")
        )),
        "only known kinds appear"
    );

    // Survives a rewrite: prune_raw_payloads rewrites the file and the
    // audit line is re-emitted.
    ledger.prune_raw_payloads(3).expect("prune");
    assert_eq!(audit_lines(&path).len(), 1, "the audit survives a rewrite");

    // Survives a reopen: a fresh ledger reads the audit back.
    let reopened = enabled_ledger(&path);
    assert_eq!(
        reopened.tombstone_audits().len(),
        1,
        "the audit survives a reopen"
    );
    assert_eq!(reopened.tombstone_audits()[0].seq(), 1);

    // Survives rotation: pad the file past the 1 MiB bound, append one
    // record (rotation fires), then tombstone a post-rotation record and
    // rewrite: the new audit line lands in the fresh active file and is
    // re-emitted by the rewrite; the pre-rotation audit lives in its
    // rotated sibling (never touched by prune/tombstone, by design).
    let mut padded_config = LedgerConfig::new(&path).with_enabled(true);
    padded_config.max_raw_payload_bytes = 1_048_576;
    let padded = UsageLedger::new(padded_config).expect("padded ledger");
    let huge = "x".repeat(1_100_000);
    padded
        .record(RecordKind::System, RecordOutcome::Ok, "pad", Some(&huge))
        .expect("the padding record lands");
    let size_before = fs::metadata(&path).expect("metadata").len();
    assert!(
        size_before >= 1_048_576,
        "the file is past the rotation bound: {size_before}"
    );
    padded
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "post-rotation",
            Some(r#"{"query":"post-rotation"}"#),
        )
        .expect("the triggering record lands");
    let dir = path.parent().expect("a parent");
    let siblings: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|entry| {
            entry != &path
                && entry.extension().is_some_and(|ext| ext == "jsonl")
                && entry
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().contains("T"))
        })
        .collect();
    assert!(
        !siblings.is_empty(),
        "the oversized file rotated into a dated sibling"
    );
    // The sibling carries the pre-rotation history INCLUDING the audit.
    let sibling_audits: usize = siblings
        .iter()
        .map(|sibling| audit_lines(sibling).len())
        .sum();
    assert_eq!(
        sibling_audits, 1,
        "the pre-rotation audit line lives in the rotated sibling"
    );
    // The fresh active file: tombstone the post-rotation record, rewrite,
    // and the audit line is there and re-emitted.
    let active = enabled_ledger(&path);
    active
        .tombstone(&TombstoneFilter {
            query_substring: Some("post-rotation".to_string()),
            ..TombstoneFilter::default()
        })
        .expect("post-rotation tombstone");
    active.prune_raw_payloads(100).expect("rewrite");
    let active_audits = audit_lines(&path);
    assert_eq!(
        active_audits.len(),
        1,
        "the post-rotation audit line survives the rewrite in the active file"
    );
    assert_eq!(active_audits[0]["seq"], serde_json::json!(4));

    // R3-AUDIT-ORDER-UNPINNED observation: after a tombstone rewrite the
    // audit lines sit at end-of-file; a record appended afterwards lands
    // AFTER the audit lines (append path), so the physical audit position
    // shifts across operations. The next rewrite re-converges to
    // epochs/records/audits. Readers collect by type, so order never
    // affects parsing.
    active
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "after-audit",
            Some(r#"{"query":"after-audit"}"#),
        )
        .expect("append after tombstone");
    let types: Vec<String> = file_lines(&path)
        .iter()
        .map(|line| line["type"].as_str().unwrap_or("?").to_string())
        .collect();
    let audit_pos = types
        .iter()
        .position(|t| t == "tombstone_audit")
        .expect("audit");
    let last_record_pos = types.iter().rposition(|t| t == "record").expect("record");
    assert!(
        audit_pos < last_record_pos,
        "the appended record lands after the audit lines: {types:?}"
    );
    active.prune_raw_payloads(100).expect("rewrite");
    let types: Vec<String> = file_lines(&path)
        .iter()
        .map(|line| line["type"].as_str().unwrap_or("?").to_string())
        .collect();
    let audit_pos = types
        .iter()
        .rposition(|t| t == "tombstone_audit")
        .expect("audit");
    let last_record_pos = types.iter().rposition(|t| t == "record").expect("record");
    assert!(
        audit_pos > last_record_pos,
        "the rewrite re-converges to epochs/records/audits: {types:?}"
    );
}

#[test]
fn verifier_retention_semantics_strip_tombstone_idempotence() {
    let scratch = Scratch::new("retention");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    ledger.open_epoch("run-a", "1.0.0", 1_000).expect("epoch");
    add_records(&ledger, &["alpha", "beta", "gamma"]);

    // Tombstone seq 1 (beta).
    let filter = TombstoneFilter {
        query_substring: Some("beta".to_string()),
        ..TombstoneFilter::default()
    };
    assert_eq!(
        ledger.tombstone(&filter).expect("tombstone").tombstoned(),
        1
    );

    // Prune below seq 2: the TOMBSTONED record's payload IS stripped
    // (the pre-T8 retention the tombstone must not weaken).
    let report = ledger.prune_raw_payloads(2).expect("prune");
    assert!(
        report.pruned() >= 1,
        "the strip pass ran: {}",
        report.pruned()
    );
    let records: Vec<LedgerRecord> = file_lines(&path)
        .into_iter()
        .filter(|line| line["type"] == "record")
        .map(|line| serde_json::from_value(line.clone()).expect("record"))
        .collect();
    let beta = records.iter().find(|r| r.seq() == 1).expect("seq 1");
    assert!(
        beta.raw_payload().is_none() && beta.pruned(),
        "the tombstoned record's payload is stripped below the boundary"
    );

    // Prune twice: the second pass is a no-op and writes nothing.
    let before = fs::read_to_string(&path).expect("read");
    let second = ledger.prune_raw_payloads(2).expect("prune again");
    assert_eq!(second.pruned(), 0, "the second prune strips nothing");
    assert_eq!(
        fs::read_to_string(&path).expect("read"),
        before,
        "no rewrite"
    );

    // Tombstone twice: the second pass is a no-op, no new audit line.
    let second_tomb = ledger.tombstone(&filter).expect("tombstone again");
    assert_eq!(
        second_tomb.tombstoned(),
        0,
        "the second tombstone flips nothing"
    );
    assert_eq!(audit_lines(&path).len(), 1, "no duplicate audit line");
    assert_eq!(
        fs::read_to_string(&path).expect("read"),
        before,
        "no rewrite"
    );

    // A prune-stripped record is NOT re-tombstoned: seq 0 (alpha) was
    // stripped by the prune but never tombstoned; a filter matching it
    // flips nothing and appends no audit line.
    let wide = TombstoneFilter {
        before_started_at_ms: Some(2_000), // every record started at 1_000
        ..TombstoneFilter::default()
    };
    // The wide filter matches all three records; seq 0 (stripped by the
    // prune, never tombstoned) and seq 1 (already tombstoned) are skipped,
    // only seq 2 (gamma, untouched) flips.
    let report = ledger.tombstone(&wide).expect("wide tombstone");
    assert_eq!(
        report.tombstoned(),
        1,
        "only the untouched record flips; pruned records are never re-flipped"
    );
    let audits = audit_lines(&path);
    assert_eq!(audits.len(), 2, "one new audit line for the single flip");
    assert!(
        audits
            .iter()
            .all(|line| line["seq"] != serde_json::json!(0)),
        "a prune-stripped record is never re-tombstoned (no audit for seq 0)"
    );
}

#[test]
fn verifier_epoch_reemit_counter_starts_at_zero_and_stays_zero_on_success() {
    let scratch = Scratch::new("reemit");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    assert_eq!(
        ledger.epoch_reemit_failures(),
        0,
        "a fresh ledger reports zero re-emit failures"
    );
    ledger.open_epoch("run-a", "1.0.0", 1_000).expect("epoch");
    add_records(&ledger, &["alpha"]);
    ledger
        .tombstone(&TombstoneFilter {
            query_substring: Some("alpha".to_string()),
            ..TombstoneFilter::default()
        })
        .expect("tombstone");
    ledger.prune_raw_payloads(2).expect("prune");
    let reopened = enabled_ledger(&path);
    assert_eq!(
        reopened.epoch_reemit_failures(),
        0,
        "successful paths never increment the counter"
    );
    // The forced-failure increment is pinned at the helper level by
    // ledger::tests::a_failed_epoch_header_reemit_counts_the_failure
    // (observed passing in the suite run); an end-to-end rotation whose
    // re-emit fails cannot be forced without OS-level fault injection.
}
