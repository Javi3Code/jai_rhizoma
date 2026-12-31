//! Contract tests of the `rhiz usage` verb: the read-only ledger readout over
//! the T1 durable usage ledger (`report`, `epochs`), the `--ledger PATH`
//! requirement, the explicit `--enabled` opt-in gate and the clean refusals
//! (missing path, malformed file, missing file, unapproved ledger).

mod common;

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

use common::{Sandbox, run as rhiz_run, run_env};
use rhizoma_observability::{
    LEDGER_DISCLOSURE, LedgerConfig, RecordKind, RecordOutcome, UsageLedger,
};

fn epoch_line(epoch: u64, run_id: &str, version: &str, started_at_ms: i64) -> String {
    serde_json::json!({
        "type": "epoch",
        "epoch": epoch,
        "run_id": run_id,
        "version": version,
        "started_at_ms": started_at_ms,
    })
    .to_string()
}

#[allow(clippy::too_many_arguments)]
fn record_line(
    seq: u64,
    epoch: u64,
    run_id: &str,
    version: &str,
    started_at_ms: i64,
    kind: &str,
    outcome: &str,
    raw_payload: Option<&str>,
) -> String {
    serde_json::json!({
        "type": "record",
        "seq": seq,
        "epoch": epoch,
        "run_id": run_id,
        "version": version,
        "started_at_ms": started_at_ms,
        "kind": kind,
        "outcome": outcome,
        "content_digest": "00",
        "raw_payload": raw_payload,
        "pruned": false,
    })
    .to_string()
}

/// A three-epoch fixture ledger: `run-1`/2.0.0 with two records, `run-2`/2.1.0
/// with one abstaining query and `run-3`/2.2.0 with no records at all.
fn fixture_ledger(sandbox: &Sandbox) -> String {
    let lines = [
        epoch_line(0, "run-1", "2.0.0", 1_700_000_000_000),
        record_line(
            0,
            0,
            "run-1",
            "2.0.0",
            1_700_000_000_000,
            "ingest",
            "ok",
            Some("secret-ish-payload"),
        ),
        record_line(
            1,
            0,
            "run-1",
            "2.0.0",
            1_700_000_000_000,
            "query",
            "ok",
            None,
        ),
        epoch_line(1, "run-2", "2.1.0", 1_700_000_100_000),
        record_line(
            2,
            1,
            "run-2",
            "2.1.0",
            1_700_000_100_000,
            "query",
            "abstain",
            Some("another-payload"),
        ),
        epoch_line(2, "run-3", "2.2.0", 1_700_000_200_000),
    ];
    sandbox
        .write("usage-ledger.jsonl", &(lines.join("\n") + "\n"))
        .display()
        .to_string()
}

#[test]
fn usage_report_reports_the_per_epoch_and_per_version_aggregates() {
    let sandbox = Sandbox::new("usage-report");
    let ledger = fixture_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &["usage", "report", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "report");
    assert_eq!(report["schema"], "rhizoma-usage-ledger/1");
    assert_eq!(report["path"], ledger);
    assert_eq!(report["ledger_present"], true);
    assert_eq!(
        report["disclosure"].as_str(),
        Some(LEDGER_DISCLOSURE),
        "the report carries the ledger's plain-language disclosure"
    );

    // Per-epoch aggregates, including the zero-record epoch boundary.
    let epochs = report["epochs"].as_array().expect("epochs array");
    assert_eq!(epochs.len(), 3);
    assert_eq!(epochs[0]["epoch"], 0);
    assert_eq!(epochs[0]["run_id"], "run-1");
    assert_eq!(epochs[0]["version"], "2.0.0");
    assert_eq!(
        epochs[0]["started_at_ms"],
        serde_json::json!(1_700_000_000_000i64)
    );
    assert_eq!(epochs[0]["total"], 2);
    assert_eq!(epochs[0]["counts_by_kind"]["ingest"], 1);
    assert_eq!(epochs[0]["counts_by_kind"]["query"], 1);
    assert_eq!(epochs[0]["counts_by_outcome"]["ok"], 2);
    assert_eq!(epochs[1]["epoch"], 1);
    assert_eq!(epochs[1]["total"], 1);
    assert_eq!(epochs[1]["counts_by_outcome"]["abstain"], 1);
    assert_eq!(epochs[2]["epoch"], 2);
    assert_eq!(epochs[2]["total"], 0);
    assert_eq!(
        epochs[2]["counts_by_kind"],
        serde_json::json!({}),
        "an epoch with no records aggregates to empty count maps"
    );

    // Per-version rollups across the epochs.
    let versions = report["versions"].as_array().expect("versions array");
    assert_eq!(versions.len(), 3);
    assert_eq!(versions[0]["version"], "2.0.0");
    assert_eq!(versions[0]["epochs"], 1);
    assert_eq!(versions[0]["records"], 2);
    assert_eq!(versions[1]["version"], "2.1.0");
    assert_eq!(versions[1]["records"], 1);
    assert_eq!(versions[2]["version"], "2.2.0");
    assert_eq!(versions[2]["records"], 0);

    // Redaction by construction: no stored raw payload leaks into the readout.
    let text = report.to_string();
    assert!(
        !text.contains("secret-ish-payload") && !text.contains("another-payload"),
        "raw payloads never enter the usage report: {text}"
    );
}

#[test]
fn usage_epochs_lists_the_recorded_epochs_with_their_counts() {
    let sandbox = Sandbox::new("usage-epochs");
    let ledger = fixture_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &["usage", "epochs", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "epochs");
    assert_eq!(report["schema"], "rhizoma-usage-ledger/1");
    assert_eq!(report["ledger_present"], true);

    let epochs = report["epochs"].as_array().expect("epochs array");
    assert_eq!(epochs.len(), 3);
    assert_eq!(epochs[0]["epoch"], 0);
    assert_eq!(epochs[0]["run_id"], "run-1");
    assert_eq!(epochs[0]["version"], "2.0.0");
    assert_eq!(
        epochs[0]["started_at_ms"],
        serde_json::json!(1_700_000_000_000i64)
    );
    assert_eq!(epochs[0]["records"], 2);
    assert_eq!(epochs[1]["run_id"], "run-2");
    assert_eq!(epochs[1]["version"], "2.1.0");
    assert_eq!(epochs[1]["records"], 1);
    assert_eq!(epochs[2]["run_id"], "run-3");
    assert_eq!(epochs[2]["version"], "2.2.0");
    assert_eq!(epochs[2]["records"], 0);
}

/// Writes one settings document at the sandbox home's documented settings
/// path (`~/.pi/agent/rhizoma.json` with the hermetic HOME) and returns it.
fn write_settings_document(sandbox: &Sandbox, document: &serde_json::Value) -> PathBuf {
    sandbox.write("home/.pi/agent/rhizoma.json", &document.to_string())
}

#[test]
fn usage_reads_honor_the_host_ledger_opt_in_without_the_flag() {
    let sandbox = Sandbox::new("usage-host-opt-in");
    let ledger = fixture_ledger(&sandbox);
    write_settings_document(&sandbox, &serde_json::json!({ "ledgerEnabled": true }));

    // The host configuration approves the opt-in: no --enabled needed.
    let run = rhiz_run(&sandbox, &["usage", "report", "--ledger", &ledger]);
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "report");
    assert_eq!(report["ledger_present"], true);

    // The environment head approves it too, with no settings document at all.
    let bare = Sandbox::new("usage-env-opt-in");
    let bare_ledger = fixture_ledger(&bare);
    let env_run = run_env(
        &bare,
        &["usage", "report", "--ledger", &bare_ledger],
        &[("RHIZOMA_LEDGER_ENABLED", "1")],
    );
    assert_eq!(env_run.expect_ok()["operation"], "report");
}

#[test]
fn usage_refuses_when_neither_the_host_nor_the_flag_approves() {
    let sandbox = Sandbox::new("usage-host-refusal");
    let ledger = fixture_ledger(&sandbox);
    write_settings_document(&sandbox, &serde_json::json!({ "ledgerEnabled": false }));

    let run = rhiz_run(&sandbox, &["usage", "report", "--ledger", &ledger]);
    let stderr = run.expect_error();
    assert!(
        stderr.contains("usage ledger is not enabled"),
        "the report refuses loudly with the T1 typed disabled error: {stderr}"
    );
}

#[test]
fn usage_refuses_a_missing_or_blank_ledger_path() {
    let sandbox = Sandbox::new("usage-missing-path");

    let missing = rhiz_run(&sandbox, &["usage", "report", "--enabled"]);
    let stderr = missing.expect_usage();
    assert!(
        stderr.contains("requires --ledger"),
        "the missing path is a usage refusal naming --ledger: {stderr}"
    );

    let blank = rhiz_run(
        &sandbox,
        &["usage", "epochs", "--ledger", "   ", "--enabled"],
    );
    let stderr = blank.expect_usage();
    assert!(
        stderr.contains("--ledger must be a non-empty path"),
        "a blank path is a usage refusal: {stderr}"
    );
}

#[test]
fn usage_refuses_an_unapproved_ledger_with_the_typed_disabled_error() {
    let sandbox = Sandbox::new("usage-disabled");
    let ledger = fixture_ledger(&sandbox);

    let report = rhiz_run(&sandbox, &["usage", "report", "--ledger", &ledger]);
    let stderr = report.expect_error();
    assert!(
        stderr.contains("usage ledger is not enabled"),
        "the report refuses loudly with the T1 typed disabled error: {stderr}"
    );

    let epochs = rhiz_run(&sandbox, &["usage", "epochs", "--ledger", &ledger]);
    let stderr = epochs.expect_error();
    assert!(
        stderr.contains("usage ledger is not enabled"),
        "epochs refuses the same way: {stderr}"
    );
}

#[test]
fn usage_refuses_a_missing_ledger_file() {
    let sandbox = Sandbox::new("usage-missing-file");
    let absent = sandbox.path("absent-ledger.jsonl");
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "report",
            "--ledger",
            absent.to_str().expect("utf-8 path"),
            "--enabled",
        ],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("usage ledger not found at"),
        "a missing ledger file is a clean runtime refusal, never a panic: {stderr}"
    );
}

#[test]
fn usage_refuses_a_malformed_ledger_line() {
    let sandbox = Sandbox::new("usage-malformed");
    let ledger = sandbox
        .write("broken-ledger.jsonl", "not a ledger line at all\n")
        .display()
        .to_string();
    let run = rhiz_run(
        &sandbox,
        &["usage", "report", "--ledger", &ledger, "--enabled"],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("encoding failure") && stderr.contains("line 1"),
        "a malformed line is a clean runtime refusal naming the line: {stderr}"
    );
}

#[test]
fn usage_requires_an_operation_and_the_help_text_describes_the_surface() {
    let sandbox = Sandbox::new("usage-surface");
    let ledger = fixture_ledger(&sandbox);

    let missing_operation = rhiz_run(&sandbox, &["usage"]);
    let stderr = missing_operation.expect_usage();
    assert!(
        stderr.contains("requires an operation: report | epochs | bench | prune"),
        "the verb names its operations: {stderr}"
    );

    let unknown_operation = rhiz_run(&sandbox, &["usage", "bogus"]);
    assert_eq!(unknown_operation.code, 2);
    assert!(
        unknown_operation.stderr.contains("unknown operation"),
        "an unknown operation is a usage refusal: {}",
        unknown_operation.stderr
    );

    let unknown_option = rhiz_run(
        &sandbox,
        &[
            "usage",
            "report",
            "--ledger",
            &ledger,
            "--enabled",
            "--nope",
        ],
    );
    assert_eq!(unknown_option.code, 2);
    assert!(
        unknown_option.stderr.contains("unknown option --nope"),
        "an unknown option is a usage refusal: {}",
        unknown_option.stderr
    );

    let verb_help = rhiz_run(&sandbox, &["usage", "--help"]);
    assert_eq!(verb_help.code, 0, "the verb help exits 0");
    for token in [
        "report",
        "epochs",
        "bench",
        "prune",
        "--ledger",
        "--enabled",
        "--before-seq",
        "--compare",
    ] {
        assert!(
            verb_help.stdout.contains(token),
            "the verb help describes {token}: {}",
            verb_help.stdout
        );
    }

    let global_help = rhiz_run(&sandbox, &["--help"]);
    assert_eq!(global_help.code, 0);
    assert!(
        global_help.stdout.contains("usage"),
        "the global help lists the verb: {}",
        global_help.stdout
    );
}

/// Seeds a three-record ledger through the real T1 writing API in this test
/// process, then drops it: the cold `rhiz usage prune` below reads the file a
/// previous process left behind.
fn seeded_ledger(sandbox: &Sandbox) -> String {
    let path = sandbox.path("seeded-ledger.jsonl");
    let config = LedgerConfig::new(path.clone()).with_enabled(true);
    let ledger = UsageLedger::new(config).expect("the seeded ledger opens");
    ledger
        .record_ingest(
            "run-1",
            "2.0.0",
            1_700_000_000_000,
            RecordOutcome::Ok,
            "ingest content",
            Some("alpha"),
        )
        .expect("the ingest records");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "query one",
            Some("beta"),
        )
        .expect("the query records");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Abstain,
            "query two",
            Some("gamma"),
        )
        .expect("the query records");
    drop(ledger);
    path.display().to_string()
}

#[test]
fn usage_prune_removes_only_the_old_raw_payloads_and_keeps_the_epochs_and_records() {
    let sandbox = Sandbox::new("usage-prune");
    let ledger = seeded_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before-seq",
            "2",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "prune");
    assert_eq!(report["path"], ledger);
    assert_eq!(report["before_seq"], 2);
    assert_eq!(report["pruned"], 2);
    assert_eq!(report["records"], 3);
    assert_eq!(report["epochs"], 1);
    assert_eq!(
        report["disclosure"].as_str(),
        Some(LEDGER_DISCLOSURE),
        "the prune report carries the ledger's plain-language disclosure"
    );

    // The cold-process invariant: every epoch and record a previous invocation
    // persisted survives the prune; only the raw payloads below the boundary go.
    let text = fs::read_to_string(&ledger).expect("the ledger file still exists");
    assert!(
        text.contains("\"type\":\"epoch\""),
        "the epoch line survives: {text}"
    );
    assert!(
        text.contains("run-1") && text.contains("2.0.0"),
        "the epoch metadata survives: {text}"
    );
    for seq in ["\"seq\":0", "\"seq\":1", "\"seq\":2"] {
        assert!(
            text.contains(seq),
            "record {seq} survives the prune: {text}"
        );
    }
    assert!(
        text.contains("gamma"),
        "the payload at/above the boundary survives: {text}"
    );
    assert!(
        !text.contains("alpha"),
        "the pruned payload is gone: {text}"
    );
    assert!(!text.contains("beta"), "the pruned payload is gone: {text}");
    assert!(
        text.contains("\"pruned\":true"),
        "the pruned flag is recorded: {text}"
    );
}

#[test]
fn usage_prune_without_an_explicit_boundary_prunes_nothing() {
    let sandbox = Sandbox::new("usage-prune-default");
    let ledger = seeded_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &["usage", "prune", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(report["before_seq"], 0, "the default boundary is 0");
    assert_eq!(
        report["pruned"], 0,
        "no record has seq < 0, so nothing is pruned"
    );
    assert_eq!(report["records"], 3);
    assert_eq!(report["epochs"], 1);
    let text = fs::read_to_string(&ledger).expect("the ledger file still exists");
    assert!(
        text.contains("alpha"),
        "the default boundary never removes a payload: {text}"
    );
}

#[test]
fn usage_prune_refuses_without_the_explicit_opt_in() {
    let sandbox = Sandbox::new("usage-prune-disabled");
    let ledger = seeded_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &["usage", "prune", "--ledger", &ledger, "--before-seq", "2"],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("usage ledger is not enabled"),
        "a cold process without --enabled refuses with the T1 typed error: {stderr}"
    );
    let text = fs::read_to_string(&ledger).expect("the ledger file still exists");
    assert!(
        text.contains("alpha"),
        "the refused prune leaves the file untouched: {text}"
    );
}

#[test]
fn usage_prune_refuses_a_missing_or_malformed_ledger_file() {
    let sandbox = Sandbox::new("usage-prune-missing");
    let absent = sandbox.path("absent-ledger.jsonl");
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            absent.to_str().expect("utf-8"),
            "--enabled",
            "--before-seq",
            "2",
        ],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("usage ledger not found at"),
        "a missing ledger file is a clean runtime refusal: {stderr}"
    );

    let broken = sandbox
        .write("broken-ledger.jsonl", "not a ledger line at all\n")
        .display()
        .to_string();
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &broken,
            "--enabled",
            "--before-seq",
            "2",
        ],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("encoding failure"),
        "a malformed ledger line is a clean runtime refusal, never a panic: {stderr}"
    );
}

#[test]
fn usage_prune_rejects_a_bad_boundary_as_a_usage_error() {
    let sandbox = Sandbox::new("usage-prune-boundary");
    let ledger = fixture_ledger(&sandbox);

    let negative = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before-seq",
            "-1",
        ],
    );
    let stderr = negative.expect_usage();
    assert!(
        stderr.contains("--before-seq must be within 0..="),
        "a negative boundary is a usage refusal: {stderr}"
    );

    let non_numeric = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before-seq",
            "abc",
        ],
    );
    let stderr = non_numeric.expect_usage();
    assert!(
        stderr.contains("--before-seq must be an integer"),
        "a non-integer boundary is a usage refusal: {stderr}"
    );
}

#[test]
fn usage_prune_refuses_a_storage_failure_cleanly() {
    let sandbox = Sandbox::new("usage-prune-storage");
    let locked = sandbox.path("locked");
    fs::create_dir_all(&locked).expect("the locked directory is created");
    let inner = locked.join("ledger.jsonl");
    let lines = [
        epoch_line(0, "run-1", "2.0.0", 1_700_000_000_000),
        record_line(
            0,
            0,
            "run-1",
            "2.0.0",
            1_700_000_000_000,
            "ingest",
            "ok",
            Some("alpha"),
        ),
    ];
    fs::write(&inner, lines.join("\n") + "\n").expect("the ledger file is written");
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o555))
        .expect("the directory becomes read-only");
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            inner.to_str().expect("utf-8"),
            "--enabled",
            "--before-seq",
            "1",
        ],
    );
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o755))
        .expect("the directory is writable again for teardown");
    let stderr = run.expect_error();
    assert!(
        stderr.contains("storage failure"),
        "a rewrite that cannot land is a clean runtime refusal, never a panic: {stderr}"
    );
    let text = fs::read_to_string(&inner).expect("the ledger file still exists");
    assert!(
        text.contains("run-1"),
        "the failed rewrite left the original ledger intact: {text}"
    );
}

#[test]
fn usage_report_skips_pruned_records() {
    let sandbox = Sandbox::new("usage-report-pruned");
    let t0 = 1_700_000_000_000_i64;
    let pruned = serde_json::json!({
        "type": "record",
        "seq": 1,
        "epoch": 0,
        "run_id": "run-1",
        "version": "2.0.0",
        "started_at_ms": t0,
        "kind": "query",
        "outcome": "abstain",
        "content_digest": "00",
        "raw_payload": null,
        "pruned": true,
    })
    .to_string();
    let lines = [
        epoch_line(0, "run-1", "2.0.0", t0),
        record_line(0, 0, "run-1", "2.0.0", t0, "query", "ok", Some("payload-a")),
        pruned,
    ];
    let ledger = sandbox
        .write("pruned-ledger.jsonl", &(lines.join("\n") + "\n"))
        .display()
        .to_string();
    let run = rhiz_run(
        &sandbox,
        &["usage", "report", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    let epochs = report["epochs"].as_array().expect("epochs array");
    assert_eq!(epochs.len(), 1);
    assert_eq!(
        epochs[0]["total"], 1,
        "the pruned record is skipped by the report aggregates"
    );
    assert_eq!(epochs[0]["counts_by_outcome"]["ok"], 1);
    assert!(
        epochs[0]["counts_by_outcome"].get("abstain").is_none(),
        "the pruned record's outcome is skipped"
    );
    let versions = report["versions"].as_array().expect("versions array");
    assert_eq!(versions[0]["records"], 1);
}

// ---------------------------------------------------------------------------
// Query mining (S5) and tombstone prune filters (S7): the `queries` readout
// over a fixture ledger and the `prune` tombstone pass with preview/--yes.
// ---------------------------------------------------------------------------

/// One record line carrying the additive S5 mining payload fields.
#[derive(Default)]
struct MiningRecordLine {
    seq: u64,
    epoch: u64,
    run_id: &'static str,
    version: &'static str,
    started_at_ms: i64,
    kind: &'static str,
    outcome: &'static str,
    payload: serde_json::Value,
    test: bool,
    pruned: bool,
}

impl MiningRecordLine {
    fn to_line(&self) -> String {
        let mut value = serde_json::json!({
            "type": "record",
            "seq": self.seq,
            "epoch": self.epoch,
            "run_id": self.run_id,
            "version": self.version,
            "started_at_ms": self.started_at_ms,
            "kind": self.kind,
            "outcome": self.outcome,
            "content_digest": "00",
            "raw_payload": self.payload.to_string(),
            "pruned": self.pruned,
        });
        if self.test {
            value["test"] = serde_json::json!(true);
        }
        value.to_string()
    }
}

fn mining_payload(query: &str, n_results: u64, n_candidates: u64) -> serde_json::Value {
    serde_json::json!({
        "now_ms": 1_700_000_000_000_i64,
        "total_ms": 1.0,
        "stage_latency_ms": {},
        "query": query,
        "n_results": n_results,
        "n_candidates": n_candidates,
    })
}

/// A six-record fixture: two live queries, one test-tagged query, one zero-
/// result query, one ingest (never mined) and one pruned query (never mined).
fn mining_fixture_ledger(sandbox: &Sandbox) -> String {
    let t0 = 1_700_000_000_000_i64;
    let lines = [
        epoch_line(0, "run-1", "2.0.0", t0),
        MiningRecordLine {
            seq: 0,
            run_id: "run-1",
            version: "2.0.0",
            started_at_ms: t0,
            kind: "query",
            outcome: "ok",
            payload: mining_payload("alpha", 2, 5),
            ..Default::default()
        }
        .to_line(),
        {
            let mut payload = mining_payload("beta", 0, 3);
            payload["empty_reason"] = serde_json::json!("low_lexical_signal");
            MiningRecordLine {
                seq: 1,
                run_id: "run-1",
                version: "2.0.0",
                started_at_ms: t0,
                kind: "query",
                outcome: "abstain",
                payload,
                ..Default::default()
            }
            .to_line()
        },
        MiningRecordLine {
            seq: 2,
            run_id: "run-1",
            version: "2.0.0",
            started_at_ms: t0,
            kind: "query",
            outcome: "ok",
            payload: mining_payload("gamma", 1, 4),
            test: true,
            ..Default::default()
        }
        .to_line(),
        MiningRecordLine {
            seq: 3,
            run_id: "run-1",
            version: "2.0.0",
            started_at_ms: t0,
            kind: "query",
            outcome: "ok",
            payload: mining_payload("delta", 0, 6),
            ..Default::default()
        }
        .to_line(),
        MiningRecordLine {
            seq: 4,
            run_id: "run-1",
            version: "2.0.0",
            started_at_ms: t0,
            kind: "ingest",
            outcome: "ok",
            payload: serde_json::Value::Null,
            ..Default::default()
        }
        .to_line(),
        MiningRecordLine {
            seq: 5,
            run_id: "run-1",
            version: "2.0.0",
            started_at_ms: t0,
            kind: "query",
            outcome: "ok",
            payload: mining_payload("epsilon", 9, 9),
            pruned: true,
            ..Default::default()
        }
        .to_line(),
    ];
    sandbox
        .write("mining-ledger.jsonl", &(lines.join("\n") + "\n"))
        .display()
        .to_string()
}

fn mined_seqs(report: &serde_json::Value) -> Vec<u64> {
    report["queries"]
        .as_array()
        .expect("queries array")
        .iter()
        .map(|row| row["seq"].as_u64().expect("seq"))
        .collect()
}

#[test]
fn usage_queries_mines_queries_with_sort_top_and_test_filters() {
    let sandbox = Sandbox::new("usage-queries");
    let ledger = mining_fixture_ledger(&sandbox);
    let base = ["usage", "queries", "--ledger", &ledger, "--enabled"];

    // Default: live, untagged query rows in append order; the test record,
    // the pruned record and the ingest record are excluded.
    let run = rhiz_run(&sandbox, &base);
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "queries");
    assert_eq!(report["schema"], "rhizoma-usage-ledger/1");
    assert_eq!(report["count"], 3);
    assert_eq!(mined_seqs(&report), vec![0, 1, 3]);
    let rows = report["queries"].as_array().unwrap();
    assert_eq!(rows[0]["query"], "alpha");
    assert_eq!(rows[0]["outcome"], "ok");
    assert_eq!(rows[0]["n_results"], 2);
    assert_eq!(rows[0]["n_candidates"], 5);
    assert_eq!(rows[0]["epoch"], 0);
    assert_eq!(rows[0]["started_at_ms"], 1_700_000_000_000_i64);
    assert_eq!(rows[0]["test"], false);
    assert!(
        rows[0]["empty_reason"].is_null(),
        "an ok query carries a null empty_reason"
    );
    assert_eq!(rows[1]["query"], "beta");
    assert_eq!(rows[1]["outcome"], "abstain");
    assert_eq!(rows[1]["empty_reason"], "low_lexical_signal");
    assert_eq!(rows[1]["n_results"], 0);

    // `--sort empty`: empties (abstain or zero results) first.
    let run = rhiz_run(
        &sandbox,
        &[
            base[0], base[1], base[2], base[3], base[4], "--sort", "empty",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(mined_seqs(&report), vec![1, 3, 0]);

    // `--top N` limits after the sort.
    let run = rhiz_run(
        &sandbox,
        &[
            base[0], base[1], base[2], base[3], base[4], "--sort", "empty", "--top", "2",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["count"], 2);
    assert_eq!(mined_seqs(&report), vec![1, 3]);

    // `--include-test` adds the test record; `--test` keeps only it.
    let run = rhiz_run(
        &sandbox,
        &[
            base[0],
            base[1],
            base[2],
            base[3],
            base[4],
            "--include-test",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(mined_seqs(&report), vec![0, 1, 2, 3]);
    let run = rhiz_run(
        &sandbox,
        &[base[0], base[1], base[2], base[3], base[4], "--test"],
    );
    let report = run.expect_ok();
    assert_eq!(mined_seqs(&report), vec![2]);

    // Refusals: a bad sort value, a zero top and the unapproved ledger.
    let run = rhiz_run(
        &sandbox,
        &[
            base[0], base[1], base[2], base[3], base[4], "--sort", "bogus",
        ],
    );
    let stderr = run.expect_usage();
    assert!(
        stderr.contains("--sort must be"),
        "a bad sort value is a usage refusal: {stderr}"
    );
    let run = rhiz_run(
        &sandbox,
        &[base[0], base[1], base[2], base[3], base[4], "--top", "0"],
    );
    let stderr = run.expect_usage();
    assert!(
        stderr.contains("--top must be within"),
        "a zero top is a usage refusal: {stderr}"
    );
    let run = rhiz_run(&sandbox, &["usage", "queries", "--ledger", &ledger]);
    let stderr = run.expect_error();
    assert!(
        stderr.contains("usage ledger is not enabled"),
        "queries refuses the unapproved ledger with the T1 typed error: {stderr}"
    );
}

/// Seeds a three-record ledger through the real T1 writing API: two live
/// queries with mining payloads and one test-tagged query, all in one epoch
/// starting 2023-11-15 (1_700_000_000_000 ms).
fn tombstone_seed_ledger(sandbox: &Sandbox) -> String {
    let path = sandbox.path("tombstone-ledger.jsonl");
    let config = LedgerConfig::new(path.clone()).with_enabled(true);
    let ledger = UsageLedger::new(config).expect("the seeded ledger opens");
    ledger
        .open_epoch("run-1", "2.0.0", 1_700_000_000_000)
        .expect("the epoch opens");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "q-alpha",
            Some(&mining_payload("alpha", 2, 5).to_string()),
        )
        .expect("the query records");
    ledger
        .record_with_test(
            RecordKind::Query,
            RecordOutcome::Abstain,
            "q-beta",
            Some(&mining_payload("beta", 0, 3).to_string()),
            true,
        )
        .expect("the test query records");
    ledger
        .record(
            RecordKind::Query,
            RecordOutcome::Ok,
            "q-gamma",
            Some(&mining_payload("gamma", 1, 4).to_string()),
        )
        .expect("the query records");
    drop(ledger);
    path.display().to_string()
}

#[test]
fn usage_prune_tombstones_with_or_filters_preview_by_default_and_yes_applies() {
    let sandbox = Sandbox::new("usage-prune-tombstone");
    let ledger = tombstone_seed_ledger(&sandbox);
    let before = fs::read_to_string(&ledger).expect("the seeded ledger exists");

    // Preview: the matching seq is reported with a count and nothing is written.
    let run = rhiz_run(
        &sandbox,
        &["usage", "prune", "--ledger", &ledger, "--enabled", "--test"],
    );
    let report = run.expect_ok();
    assert_eq!(report["operation"], "prune");
    assert_eq!(report["preview"], true);
    assert_eq!(report["tombstoned"], 1);
    assert_eq!(report["tombstone_seqs"], serde_json::json!([1]));
    assert_eq!(report["pruned"], 0, "the preview strips nothing");
    assert_eq!(
        fs::read_to_string(&ledger).expect("the ledger file"),
        before,
        "the preview writes nothing"
    );

    // `--yes` applies: the test record is tombstoned, every line survives and
    // the seq/epoch integrity holds.
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--test",
            "--yes",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["preview"], false);
    assert_eq!(report["tombstoned"], 1);
    assert_eq!(report["records"], 3);
    assert_eq!(report["epochs"], 1);
    let text = fs::read_to_string(&ledger).expect("the ledger file");
    let lines: Vec<serde_json::Value> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        lines.iter().filter(|line| line["type"] == "epoch").count(),
        1,
        "the epoch line survives"
    );
    assert_eq!(
        lines.iter().filter(|line| line["type"] == "record").count(),
        3,
        "the three record lines survive"
    );
    // The irreversible tombstone leaves an audit trail (T8 item 2): one
    // additive `tombstone_audit` line for the one flipped seq.
    let audits: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "tombstone_audit")
        .collect();
    assert_eq!(audits.len(), 1, "one audit record per tombstoned seq");
    assert_eq!(audits[0]["seq"], 1, "the audit names the flipped seq");
    assert!(
        audits[0]["tombstoned_at_ms"].as_i64().is_some(),
        "the audit carries the instant: {}",
        audits[0]
    );
    let seqs: Vec<u64> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .map(|line| line["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, vec![0, 1, 2], "no line is ever deleted");
    assert!(
        text.contains("\"type\":\"epoch\"") && text.contains("run-1"),
        "the epoch metadata survives: {text}"
    );
    let tombstoned: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record" && line["pruned"] == true)
        .collect();
    assert_eq!(tombstoned.len(), 1);
    assert_eq!(tombstoned[0]["seq"], 1);
    assert!(
        tombstoned[0]["raw_payload"].is_string(),
        "tombstoning flips the flag and never strips the payload"
    );

    // OR-combination: the query substring OR the test tag.
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--query",
            "gamma",
            "--yes",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["tombstoned"], 1, "the gamma record is tombstoned");
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--query",
            "alpha",
            "--test",
            "--yes",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(
        report["tombstoned"], 1,
        "alpha is the only live record left matching either filter"
    );

    // The before filter tombstones by epoch start instant; a date before the
    // epoch tombstones nothing.
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before",
            "2024-01-01",
            "--yes",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(
        report["tombstoned"], 0,
        "every record is already tombstoned"
    );
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before",
            "2023-01-01",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["preview"], true);
    assert_eq!(report["tombstoned"], 0);

    // A malformed date is a usage refusal, and a malformed ledger line refuses
    // loudly with the file preserved byte-identical.
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before",
            "2023-13-45",
        ],
    );
    let stderr = run.expect_usage();
    assert!(
        stderr.contains("--before must be a UTC date"),
        "a malformed date is a usage refusal: {stderr}"
    );

    let broken = sandbox
        .write("broken-ledger.jsonl", "not a ledger line at all\n")
        .display()
        .to_string();
    let run = rhiz_run(
        &sandbox,
        &["usage", "prune", "--ledger", &broken, "--enabled", "--test"],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("encoding failure"),
        "a malformed ledger line is a clean runtime refusal: {stderr}"
    );
    assert_eq!(
        fs::read_to_string(&broken).unwrap(),
        "not a ledger line at all\n",
        "the malformed line is preserved untouched"
    );

    // A blank --query is a usage refusal.
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--query",
            "   ",
        ],
    );
    let stderr = run.expect_usage();
    assert!(
        stderr.contains("--query must be a non-empty substring"),
        "a blank query substring is a usage refusal: {stderr}"
    );
}

#[test]
fn usage_prune_without_filters_keeps_the_before_seq_behavior_unchanged() {
    let sandbox = Sandbox::new("usage-prune-seq-unchanged");
    let ledger = tombstone_seed_ledger(&sandbox);
    // No tombstone filter: the pass applies immediately, exactly as before,
    // and tombstones nothing.
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "prune",
            "--ledger",
            &ledger,
            "--enabled",
            "--before-seq",
            "2",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["preview"], false);
    assert_eq!(report["pruned"], 2, "the payloads below the boundary strip");
    assert_eq!(report["tombstoned"], 0);
    let text = fs::read_to_string(&ledger).expect("the ledger file");
    assert!(
        text.contains("\"pruned\":true"),
        "the stripped records carry the pruned flag: {text}"
    );
    assert!(
        text.contains("gamma"),
        "the payload at/above the boundary survives: {text}"
    );
}

// ---------------------------------------------------------------------------
// Strict UTC instant acceptance for the prune `--before` filter (T8 item 5):
// the instant form requires the trailing `Z`; UTC offsets and a missing `Z`
// are refused. The date form (`YYYY-MM-DD`, UTC midnight) stays accepted.
// ---------------------------------------------------------------------------

#[test]
fn usage_prune_before_filter_requires_the_strict_utc_instant_form() {
    let sandbox = Sandbox::new("usage-prune-before-strict");
    let ledger = seeded_ledger(&sandbox);
    let ledger_before = fs::read(&ledger).expect("ledger bytes");

    // Accepted forms: the UTC date and the full instant with the trailing Z.
    for accepted in ["2023-11-14", "2023-11-14T22:13:20Z"] {
        let run = rhiz_run(
            &sandbox,
            &[
                "usage",
                "prune",
                "--ledger",
                &ledger,
                "--enabled",
                "--before",
                accepted,
            ],
        );
        let report = run.expect_ok();
        assert_eq!(
            report["preview"], true,
            "the accepted --before {accepted:?} previews (a filter is present)"
        );
    }

    // Rejected forms: a missing Z, UTC offsets and a lowercase z.
    for rejected in [
        "2023-11-14T22:13:20",
        "2023-11-14T22:13:20+01:00",
        "2023-11-14T22:13:20-05:00",
        "2023-11-14T22:13:20z",
    ] {
        let run = rhiz_run(
            &sandbox,
            &[
                "usage",
                "prune",
                "--ledger",
                &ledger,
                "--enabled",
                "--before",
                rejected,
            ],
        );
        let stderr = run.expect_usage();
        assert!(
            stderr.contains("--before must be a UTC date"),
            "the rejected --before {rejected:?} is a usage refusal: {stderr}"
        );
    }

    // The refusals never touch the ledger.
    assert_eq!(
        fs::read(&ledger).expect("ledger bytes"),
        ledger_before,
        "a refused --before leaves the ledger byte-identical"
    );
}

#[test]
fn query_text_coverage_precedes_top_and_respects_test_filters() {
    let sandbox = Sandbox::new("coverage");
    let path = mining_fixture_ledger(&sandbox);
    let data = std::fs::read_to_string(&path)
        .unwrap()
        .replace("alpha", " ");
    std::fs::write(&path, &data).unwrap();
    let result = rhiz_run(
        &sandbox,
        &[
            "usage",
            "queries",
            "--ledger",
            &path,
            "--enabled",
            "--sort",
            "empty",
            "--top",
            "1",
        ],
    )
    .expect_ok();
    assert_eq!(mined_seqs(&result), vec![1]);
    assert_eq!(result["count"], 1);
    assert_eq!(
        result["coverage"],
        serde_json::json!({"total":3,"with_text":2,"without_text":1,"by_epoch":[{"epoch":0,"total":3,"with_text":2,"without_text":1}]})
    );
    let test = rhiz_run(
        &sandbox,
        &["usage", "queries", "--ledger", &path, "--enabled", "--test"],
    )
    .expect_ok();
    assert_eq!(test["coverage"]["total"], 1);
    assert_eq!(test["coverage"]["with_text"], 1);
    assert_eq!(std::fs::read_to_string(path).unwrap(), data);
}
