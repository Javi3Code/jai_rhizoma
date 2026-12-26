//! Contract tests of the T3 usage surface: `rhiz usage compact` (the
//! per-UTC-day × record-kind aggregation archive with the `--keep-days`
//! purge) and `rhiz usage paths` (the read-only ledger path / rotation /
//! telemetry-env readout), plus the parser acceptance of the new subcommands.

mod common;

use std::fs;
use std::path::PathBuf;

use common::{Sandbox, run as rhiz_run, run_env};
use rhizoma_observability::ledger::DEFAULT_MAX_BYTES;

/// 2023-11-14T22:13:20Z and 2023-11-15T22:13:20Z in epoch milliseconds.
const DAY_ONE_MS: i64 = 1_700_000_000_000;
const DAY_TWO_MS: i64 = 1_700_086_400_000;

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
    pruned: bool,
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
        "pruned": pruned,
    })
    .to_string()
}

/// A two-day fixture ledger: day one carries four live records (ingest ok,
/// query ok/abstain/degraded) plus one pruned system record; day two carries
/// two live records (query ok with a sample, ingest ok without a payload).
fn fixture_ledger(sandbox: &Sandbox) -> String {
    let lines = [
        epoch_line(0, "run-1", "2.0.0", DAY_ONE_MS),
        record_line(
            0,
            0,
            "run-1",
            "2.0.0",
            DAY_ONE_MS,
            "ingest",
            "ok",
            Some(r#"{"total_ms": 10.0}"#),
            false,
        ),
        record_line(
            1,
            0,
            "run-1",
            "2.0.0",
            DAY_ONE_MS,
            "query",
            "ok",
            Some(r#"{"total_ms": 30.0}"#),
            false,
        ),
        record_line(
            2,
            0,
            "run-1",
            "2.0.0",
            DAY_ONE_MS,
            "query",
            "abstain",
            Some(r#"{"total_ms": 50.0}"#),
            false,
        ),
        record_line(
            3,
            0,
            "run-1",
            "2.0.0",
            DAY_ONE_MS,
            "query",
            "degraded",
            Some(r#"{"total_ms": 100.0}"#),
            false,
        ),
        record_line(
            4,
            0,
            "run-1",
            "2.0.0",
            DAY_ONE_MS,
            "system",
            "ok",
            Some(r#"{"total_ms": 70.0}"#),
            true,
        ),
        epoch_line(1, "run-2", "2.1.0", DAY_TWO_MS),
        record_line(
            5,
            1,
            "run-2",
            "2.1.0",
            DAY_TWO_MS,
            "query",
            "ok",
            Some(r#"{"total_ms": 20.0}"#),
            false,
        ),
        record_line(
            6, 1, "run-2", "2.1.0", DAY_TWO_MS, "ingest", "ok", None, false,
        ),
    ];
    sandbox
        .write("usage-ledger.jsonl", &(lines.join("\n") + "\n"))
        .display()
        .to_string()
}

fn compact_run(sandbox: &Sandbox, ledger: &str, extra: &[&str]) -> common::Run {
    let mut args = vec!["usage", "compact", "--ledger", ledger, "--enabled"];
    args.extend_from_slice(extra);
    rhiz_run(sandbox, &args)
}

/// The current UTC stamp `YYYYMMDDTHHMMSSZ` (the CLI stamps archives with the
/// real clock, so the "recent" archive fixture must be stamped with now).
fn now_utc_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_secs() as i64;
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    format!(
        "{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z",
        secs.rem_euclid(86_400) / 3_600,
        secs.rem_euclid(3_600) / 60,
        secs.rem_euclid(60)
    )
}

#[test]
fn usage_compact_writes_the_per_day_archive() {
    let sandbox = Sandbox::new("usage-compact");
    let ledger = fixture_ledger(&sandbox);
    let out = sandbox.path("archive.json");

    let run = compact_run(&sandbox, &ledger, &["--out", &out.display().to_string()]);
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "compact");
    assert_eq!(report["path"], ledger);
    assert_eq!(report["archive"], out.display().to_string());
    assert_eq!(report["days"], 2);
    assert_eq!(report["records"], 6, "the pruned record is excluded");

    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).expect("the archive was written")).unwrap();
    assert_eq!(document["schema"], "rhizoma-usage-compact/1");
    let days = document["days"].as_array().expect("days array");
    assert_eq!(days.len(), 2);
    assert_eq!(days[0]["day"], "2023-11-14");
    assert_eq!(days[0]["records"], 4);
    assert_eq!(days[0]["counts_by_kind"]["ingest"], 1);
    assert_eq!(days[0]["counts_by_kind"]["query"], 3);
    assert_eq!(
        days[0]["counts_by_kind"].get("system"),
        None,
        "pruned excluded"
    );
    assert_eq!(days[0]["counts_by_outcome"]["ok"], 2);
    assert_eq!(days[0]["counts_by_outcome"]["abstain"], 1);
    assert_eq!(days[0]["counts_by_outcome"]["degraded"], 1);
    assert!((days[0]["empty_rate"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    assert!((days[0]["degraded_rate"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    assert_eq!(days[0]["total_ms"]["samples"], 4);
    assert!((days[0]["total_ms"]["p50"].as_f64().unwrap() - 30.0).abs() < 1e-12);
    assert!((days[0]["total_ms"]["p95"].as_f64().unwrap() - 100.0).abs() < 1e-12);
    assert_eq!(days[1]["day"], "2023-11-15");
    assert_eq!(days[1]["records"], 2);
    assert_eq!(days[1]["total_ms"]["samples"], 1);
}

#[test]
fn usage_compact_default_archive_is_the_dated_sibling() {
    let sandbox = Sandbox::new("usage-compact-default");
    let ledger = fixture_ledger(&sandbox);
    let run = compact_run(&sandbox, &ledger, &[]);
    let report = run.expect_ok();
    let archive = report["archive"]
        .as_str()
        .expect("archive path")
        .to_string();
    let name = PathBuf::from(&archive)
        .file_name()
        .expect("a file name")
        .to_string_lossy()
        .into_owned();
    let stamp = name
        .strip_prefix("usage-ledger.compact-")
        .and_then(|rest| rest.strip_suffix(".json"))
        .expect("the default archive naming pattern");
    assert_eq!(
        stamp.len(),
        16,
        "the stamp is YYYYMMDDTHHMMSSZ, got {stamp:?}"
    );
    assert!(
        stamp
            .chars()
            .all(|c| c.is_ascii_digit() || c == 'T' || c == 'Z'),
        "the stamp carries only digits and the T/Z separators, got {stamp:?}"
    );
    assert!(
        PathBuf::from(&archive).is_file(),
        "the archive exists on disk"
    );
    assert_eq!(
        PathBuf::from(&archive).parent().unwrap(),
        PathBuf::from(&ledger).parent().unwrap(),
        "the default archive lands in the ledger's directory"
    );
}

#[test]
fn usage_compact_keep_days_purges_only_compact_archives() {
    let sandbox = Sandbox::new("usage-compact-keep");
    let ledger = fixture_ledger(&sandbox);
    let dir = PathBuf::from(&ledger).parent().unwrap().to_path_buf();
    // An old compact archive (2023-11-01) and one stamped with now.
    let old_archive = dir.join("usage-ledger.compact-20231101T000000Z.json");
    let recent_archive = dir.join(format!("usage-ledger.compact-{}.json", now_utc_stamp()));
    fs::write(&old_archive, "{}").expect("old archive");
    fs::write(&recent_archive, "{}").expect("recent archive");
    // Decoys: the rotation sibling, the ledger itself, a non-stamp name, a
    // different stem and a malformed stamp — none may ever be purged.
    let sibling = dir.join("usage-ledger.20231101T000000Z.jsonl");
    let non_stamp = dir.join("usage-ledger.compact-notastamp.json");
    let other_stem = dir.join("other.compact-20231101T000000Z.json");
    let bad_stamp = dir.join("usage-ledger.compact-20231101T000000.json");
    for decoy in [&sibling, &non_stamp, &other_stem, &bad_stamp] {
        fs::write(decoy, "{}").expect("decoy file");
    }
    let ledger_before = fs::read(&ledger).expect("ledger bytes");

    let run = compact_run(&sandbox, &ledger, &["--keep-days", "5"]);
    let report = run.expect_ok();
    assert_eq!(report["purged"].as_array().expect("purged array").len(), 1);
    assert!(
        !old_archive.exists(),
        "the archive older than 5 days is purged"
    );
    assert!(recent_archive.exists(), "the recent archive survives");
    for decoy in [&sibling, &non_stamp, &other_stem, &bad_stamp] {
        assert!(decoy.exists(), "{decoy:?} must survive the purge");
    }
    assert_eq!(
        fs::read(&ledger).expect("ledger bytes"),
        ledger_before,
        "the ledger is never touched"
    );
}

#[test]
fn usage_compact_refuses_a_malformed_ledger_and_writes_nothing() {
    let sandbox = Sandbox::new("usage-compact-malformed");
    let ledger = sandbox
        .write("broken-ledger.jsonl", "not json at all\n")
        .display()
        .to_string();
    let out = sandbox.path("archive.json");
    let run = compact_run(&sandbox, &ledger, &["--out", &out.display().to_string()]);
    let stderr = run.expect_error();
    assert!(
        stderr.contains("encoding") || stderr.contains("line"),
        "the malformed refusal names the encoding failure: {stderr}"
    );
    assert!(!out.exists(), "a malformed ledger writes no archive");
}

#[test]
fn usage_paths_reports_resolution_rotation_and_env_read_only() {
    let sandbox = Sandbox::new("usage-paths");
    let ledger = fixture_ledger(&sandbox);
    let dir = PathBuf::from(&ledger).parent().unwrap().to_path_buf();
    // Two dated rotation siblings: the older and the newer; the report must
    // list them newest first with size and stamp.
    let older = dir.join("usage-ledger.20231112T000000Z.jsonl");
    let newer = dir.join("usage-ledger.20231113T000000Z.jsonl");
    fs::write(&older, "older-sibling\n").expect("older sibling");
    fs::write(&newer, "newer-sibling-content\n").expect("newer sibling");
    let ledger_before = fs::read(&ledger).expect("ledger bytes");

    let run = run_env(
        &sandbox,
        &["usage", "paths", "--ledger", &ledger, "--enabled"],
        &[
            ("NAN_TELEMETRY_MODE", "test"),
            ("NAN_TELEMETRY_SAMPLE", "0.5"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "paths");
    assert_eq!(report["path"], ledger);
    assert_eq!(report["exists"], true);
    assert_eq!(
        report["size_bytes"].as_u64().expect("size"),
        ledger_before.len() as u64
    );
    assert_eq!(
        report["max_bytes"].as_u64().expect("max"),
        DEFAULT_MAX_BYTES
    );
    let siblings = report["rotation"]["siblings"]
        .as_array()
        .expect("rotation siblings");
    assert_eq!(siblings.len(), 2, "the two dated siblings");
    assert_eq!(siblings[0]["stamp"], "20231113T000000Z", "newest first");
    assert_eq!(siblings[0]["file"], "usage-ledger.20231113T000000Z.jsonl");
    assert_eq!(siblings[0]["size_bytes"], 22);
    assert_eq!(siblings[1]["stamp"], "20231112T000000Z");
    assert_eq!(siblings[1]["size_bytes"], 14);
    assert_eq!(report["telemetry_env"]["mode"]["raw"], "test");
    assert_eq!(report["telemetry_env"]["mode"]["test_mode"], true);
    assert_eq!(report["telemetry_env"]["sample"]["raw"], "0.5");
    assert!((report["telemetry_env"]["sample"]["rate"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(report["records"], 6, "the unpruned record count");
    // Read-only: the ledger and its siblings are byte-identical afterwards.
    assert_eq!(fs::read(&ledger).expect("ledger bytes"), ledger_before);
    assert_eq!(
        fs::read(&newer).expect("sibling bytes"),
        b"newer-sibling-content\n".to_vec()
    );
}

#[test]
fn usage_paths_tolerates_a_missing_ledger() {
    let sandbox = Sandbox::new("usage-paths-missing");
    let absent = sandbox.path("absent-ledger.jsonl").display().to_string();
    let run = rhiz_run(
        &sandbox,
        &["usage", "paths", "--ledger", &absent, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(report["path"], absent);
    assert_eq!(report["exists"], false);
    assert_eq!(report["size_bytes"], 0);
    assert_eq!(report["records"], 0);
    assert_eq!(
        report["rotation"]["siblings"]
            .as_array()
            .expect("siblings")
            .len(),
        0
    );
}

#[test]
fn usage_paths_reports_the_default_telemetry_env() {
    let sandbox = Sandbox::new("usage-paths-env-default");
    let ledger = fixture_ledger(&sandbox);
    // The hermetic harness strips every NAN_* variable: unset means the
    // Python contract defaults — not test mode, keep every event.
    let run = rhiz_run(
        &sandbox,
        &["usage", "paths", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(
        report["telemetry_env"]["mode"]["raw"],
        serde_json::Value::Null
    );
    assert_eq!(report["telemetry_env"]["mode"]["test_mode"], false);
    assert_eq!(
        report["telemetry_env"]["sample"]["raw"],
        serde_json::Value::Null
    );
    assert!((report["telemetry_env"]["sample"]["rate"].as_f64().unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn usage_parser_accepts_the_new_subcommands_and_rejects_unknown_flags() {
    let sandbox = Sandbox::new("usage-parser");
    let ledger = fixture_ledger(&sandbox);

    // The verb help lists both new operations.
    let help = rhiz_run(&sandbox, &["usage", "--help"]);
    assert_eq!(help.code, 0);
    assert!(help.stdout.contains("compact"), "the help lists compact");
    assert!(help.stdout.contains("paths"), "the help lists paths");

    // Unknown flags on the new subcommands are usage refusals.
    let unknown = rhiz_run(
        &sandbox,
        &["usage", "compact", "--ledger", &ledger, "--nope"],
    );
    let stderr = unknown.expect_usage();
    assert!(stderr.contains("unknown option --nope"), "{stderr}");
    let wrong_verb = rhiz_run(
        &sandbox,
        &["usage", "paths", "--ledger", &ledger, "--out", "x"],
    );
    let stderr = wrong_verb.expect_usage();
    assert!(stderr.contains("unknown option --out"), "{stderr}");
    let bad_days = rhiz_run(
        &sandbox,
        &[
            "usage",
            "compact",
            "--ledger",
            &ledger,
            "--enabled",
            "--keep-days",
            "abc",
        ],
    );
    let stderr = bad_days.expect_usage();
    assert!(
        stderr.contains("--keep-days must be an integer"),
        "{stderr}"
    );
}
// ---------------------------------------------------------------------------
// Missing coverage (T8 item 12): `usage paths` on a malformed ledger is a
// strict refusal that never touches the file, and `usage compact --out`
// validation refuses an empty path and a path whose parent does not exist —
// both before any archive is written and with the ledger byte-identical.
// ---------------------------------------------------------------------------

#[test]
fn usage_paths_refuses_a_malformed_ledger_and_leaves_the_file_byte_identical() {
    let sandbox = Sandbox::new("usage-paths-malformed");
    let ledger = sandbox
        .write("broken-ledger.jsonl", "not json at all\n")
        .display()
        .to_string();
    let before = fs::read(&ledger).expect("the malformed ledger bytes");

    let run = run_env(
        &sandbox,
        &["usage", "paths", "--ledger", &ledger, "--enabled"],
        &[],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("encoding") || stderr.contains("line"),
        "the malformed refusal names the encoding failure: {stderr}"
    );
    assert_eq!(
        fs::read(&ledger).expect("the malformed ledger bytes"),
        before,
        "a malformed ledger is a strict refusal: the file is never touched"
    );
}

#[test]
fn usage_compact_out_validation_refuses_empty_and_missing_parent_paths() {
    let sandbox = Sandbox::new("usage-compact-out");
    let ledger = fixture_ledger(&sandbox);
    let ledger_before = fs::read(&ledger).expect("the ledger bytes");

    // An empty --out is a usage refusal before any write.
    let run = compact_run(&sandbox, &ledger, &["--out", ""]);
    let stderr = run.expect_usage();
    assert!(
        stderr.contains("--out must be a non-empty path"),
        "the empty --out is a usage refusal: {stderr}"
    );

    // A --out whose parent does not exist refuses before any archive lands:
    // the missing parent is never created and no archive appears.
    let missing_parent = sandbox.path("no-such-dir");
    let missing = missing_parent.join("archive.json");
    let run = compact_run(
        &sandbox,
        &ledger,
        &["--out", &missing.display().to_string()],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("storage") || stderr.contains("No such file"),
        "the missing-parent --out is a storage refusal: {stderr}"
    );
    assert!(
        !missing.exists(),
        "no archive is written into a missing parent"
    );
    assert!(
        !missing_parent.exists(),
        "the missing parent directory is never created"
    );

    // Both refusals leave the ledger byte-identical.
    assert_eq!(
        fs::read(&ledger).expect("the ledger bytes"),
        ledger_before,
        "the refusals never touch the ledger"
    );
}
