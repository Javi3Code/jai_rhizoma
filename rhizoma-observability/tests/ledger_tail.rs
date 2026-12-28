//! Public-interface pins for the bounded reverse tail scan that re-seeds the
//! ledger seq: CRLF and empty lines, trailing non-record metadata, a malformed
//! tail failing closed with the exact line number, and a long multi-byte line
//! settled across block boundaries. The bounded read cost itself is pinned by
//! the instrumented probes in `src/ledger.rs`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::RecordKind::Query;
use rhizoma_observability::RecordOutcome as RO;
use rhizoma_observability::{LedgerConfig, LedgerError, UsageLedger, read_ledger};

/// Per-test scratch directory outside the worktree; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rhizoma-ledger-tail-{label}-{}-{}",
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

fn epoch_line() -> String {
    "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000}".to_string()
}

/// A record line; `raw_payload` is a JSON value (`null` or a quoted string).
fn record_line(seq: u64, raw_payload: &str) -> String {
    format!(
        "{{\"type\":\"record\",\"seq\":{seq},\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000,\"kind\":\"query\",\"outcome\":\"ok\",\"content_digest\":\"{}\",\"raw_payload\":{raw_payload},\"pruned\":false}}",
        "0123456789abcdef".repeat(4)
    )
}

fn audit_line(seq: u64) -> String {
    format!("{{\"type\":\"tombstone_audit\",\"seq\":{seq},\"tombstoned_at_ms\":5}}")
}

fn record_seqs(path: &Path) -> Vec<u64> {
    read_ledger(path)
        .expect("the ledger must read back")
        .records()
        .iter()
        .map(|record| record.seq())
        .collect()
}

/// CRLF endings, an empty line, and a trailing non-record: the re-seed settles
/// past them to the last record. The handle is made stale by appending a higher
/// record after construction, so the tail scan decides the next seq.
#[test]
fn the_reseed_scan_settles_crlf_empty_lines_and_trailing_nonrecords() {
    let scratch = Scratch::new("crlf-trailing");
    let path = scratch.path("ledger.jsonl");
    let mut text = String::new();
    text.push_str(&epoch_line());
    text.push_str("\r\n");
    text.push_str(&record_line(0, "null"));
    text.push_str("\r\n\r\n");
    text.push_str(&record_line(1, "null"));
    text.push_str("\r\n");
    text.push_str(&audit_line(1));
    text.push_str("\r\n");
    fs::write(&path, &text).expect("the fixture must be writable");
    let ledger = enabled_ledger(&path);
    // Append a higher record after construction so the seed (2) is stale.
    let mut appended = text;
    appended.push_str(&record_line(5, "null"));
    appended.push_str("\r\n");
    appended.push_str(&audit_line(5));
    appended.push_str("\r\n");
    fs::write(&path, &appended).expect("the fixture must be writable");
    assert_eq!(
        ledger
            .record(Query, RO::Ok, "q6", None)
            .expect("the append must succeed"),
        6,
        "the tail scan must settle past trailing nonrecords to the last record"
    );
    assert_eq!(record_seqs(&path), vec![0, 1, 5, 6]);
}

/// A malformed tail line fails closed with the exact line number via the
/// whole-file slow path; the file is preserved and a fresh handle refuses too.
#[test]
fn a_malformed_tail_line_fails_closed_with_the_exact_line_number() {
    let scratch = Scratch::new("malformed-tail");
    let path = scratch.path("ledger.jsonl");
    let mut text = String::new();
    text.push_str(&epoch_line());
    text.push('\n');
    text.push_str(&record_line(0, "null"));
    text.push('\n');
    fs::write(&path, &text).expect("the fixture must be writable");
    let ledger = enabled_ledger(&path);
    // Append a malformed line after construction (line 3, no newline).
    let mut broken = text.clone();
    broken.push_str("{\"type\":\"record\",\"seq\":");
    fs::write(&path, &broken).expect("the fixture must be writable");
    let error = ledger
        .record(Query, RO::Ok, "q1", None)
        .expect_err("a malformed tail must refuse the append");
    match &error {
        LedgerError::Encoding(message) => assert!(
            message.contains("line 3"),
            "the error must name the exact malformed line, got: {message}"
        ),
        other => panic!("expected an Encoding error, got {other:?}"),
    }
    assert_eq!(
        fs::read_to_string(&path).expect("the file must read"),
        broken,
        "a refused append must leave the file untouched"
    );
    let error = UsageLedger::new(LedgerConfig::new(&path).with_enabled(true))
        .expect_err("a malformed ledger must refuse construction");
    match &error {
        LedgerError::Encoding(message) => assert!(message.contains("line 3")),
        other => panic!("expected an Encoding error, got {other:?}"),
    }
}

/// A long multi-byte record line is settled across block boundaries. The handle
/// is made stale by appending a higher long record after construction.
#[test]
fn the_reseed_scan_settles_a_long_multibyte_line_across_chunk_boundaries() {
    let scratch = Scratch::new("long-multibyte");
    let path = scratch.path("ledger.jsonl");
    // A 3-byte-character payload longer than any block, so a block boundary
    // inside the line splits the run.
    let multibyte = format!("\"{}\"", "日".repeat(10_000));
    let mut text = String::new();
    text.push_str(&epoch_line());
    text.push('\n');
    text.push_str(&record_line(1, &multibyte));
    text.push('\n');
    text.push_str(&audit_line(1));
    text.push('\n');
    fs::write(&path, &text).expect("the fixture must be writable");
    let ledger = enabled_ledger(&path);
    // Append a higher long multi-byte record after construction.
    let mut appended = text;
    appended.push_str(&record_line(7, &multibyte));
    appended.push('\n');
    appended.push_str(&audit_line(7));
    appended.push('\n');
    fs::write(&path, &appended).expect("the fixture must be writable");
    assert_eq!(
        ledger
            .record(Query, RO::Ok, "q8", None)
            .expect("the append must succeed"),
        8,
        "the tail scan must settle a long multi-byte line to the last record"
    );
    assert_eq!(record_seqs(&path), vec![1, 7, 8]);
}
