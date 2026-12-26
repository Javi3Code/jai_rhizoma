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
