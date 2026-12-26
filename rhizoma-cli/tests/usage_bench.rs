//! Contract tests of `rhiz usage bench` (T4): the benchmark harness over the
//! durable usage ledger — per-epoch and per-version latency percentiles, the
//! before/after comparison with deltas, and the clean refusals (missing
//! path, unapproved ledger, missing or malformed file, bad `--compare`).

mod common;

use common::{Sandbox, run as rhiz_run};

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

fn payload_line(stages: &[(&str, f64)]) -> String {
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

#[allow(clippy::too_many_arguments)]
fn record_line(
    seq: u64,
    epoch: u64,
    run_id: &str,
    version: &str,
    started_at_ms: i64,
    kind: &str,
    outcome: &str,
    raw_payload: Option<String>,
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

/// The seeded fixture ledger, identical in shape to the library fixture:
/// epoch 0 (`run-a`, 2.0.0) carries five `fetch` samples 10..=50 plus one
/// payload-less abstaining query; epoch 1 (`run-b`, 2.1.0) carries `recall`
/// [5, 25], `rerank` [15], one malformed payload and one payload-less system
/// record; epoch 2 (`run-c`, 2.2.0) is empty.
fn fixture_ledger(sandbox: &Sandbox) -> String {
    let t0 = 1_700_000_000_000_i64;
    let t1 = 1_700_000_100_000_i64;
    let t2 = 1_700_000_200_000_i64;
    let mut lines = vec![epoch_line(0, "run-a", "2.0.0", t0)];
    lines.push(record_line(
        0,
        0,
        "run-a",
        "2.0.0",
        t0,
        "ingest",
        "ok",
        Some(payload_line(&[("fetch", 10.0)])),
    ));
    for (index, ms) in [20.0, 30.0, 40.0, 50.0].iter().enumerate() {
        lines.push(record_line(
            index as u64 + 1,
            0,
            "run-a",
            "2.0.0",
            t0,
            "query",
            "ok",
            Some(payload_line(&[("fetch", *ms)])),
        ));
    }
    lines.push(record_line(
        5, 0, "run-a", "2.0.0", t0, "query", "abstain", None,
    ));
    lines.push(epoch_line(1, "run-b", "2.1.0", t1));
    lines.push(record_line(
        6,
        1,
        "run-b",
        "2.1.0",
        t1,
        "query",
        "ok",
        Some(payload_line(&[("recall", 5.0), ("rerank", 15.0)])),
    ));
    lines.push(record_line(
        7,
        1,
        "run-b",
        "2.1.0",
        t1,
        "query",
        "degraded",
        Some(payload_line(&[("recall", 25.0)])),
    ));
    lines.push(record_line(
        8,
        1,
        "run-b",
        "2.1.0",
        t1,
        "query",
        "error",
        Some("not json".to_string()),
    ));
    lines.push(record_line(
        9, 1, "run-b", "2.1.0", t1, "system", "ok", None,
    ));
    lines.push(epoch_line(2, "run-c", "2.2.0", t2));
    sandbox
        .write("usage-bench-ledger.jsonl", &(lines.join("\n") + "\n"))
        .display()
        .to_string()
}

#[test]
fn bench_reports_per_epoch_and_per_version_percentiles() {
    let sandbox = Sandbox::new("usage-bench-report");
    let ledger = fixture_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &["usage", "bench", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "usage");
    assert_eq!(report["operation"], "bench");
    assert_eq!(report["schema"], "rhizoma-usage-ledger/1");
    assert_eq!(report["path"], ledger);
    assert_eq!(report["ledger_present"], true);
    assert!(report.get("comparison").is_none());

    let epochs = report["epochs"].as_array().expect("epochs array");
    assert_eq!(epochs.len(), 3);
    // Epoch 0: five `fetch` samples 10..=50 — nearest-rank percentiles.
    assert_eq!(epochs[0]["epoch"], 0);
    assert_eq!(epochs[0]["run_id"], "run-a");
    assert_eq!(epochs[0]["version"], "2.0.0");
    assert_eq!(
        epochs[0]["started_at_ms"],
        serde_json::json!(1_700_000_000_000_i64)
    );
    assert_eq!(epochs[0]["records"], 6);
    assert_eq!(epochs[0]["payload_records"], 5);
    assert_eq!(epochs[0]["unparsed_payloads"], 0);
    assert_eq!(epochs[0]["counts_by_kind"]["ingest"], 1);
    assert_eq!(epochs[0]["counts_by_kind"]["query"], 5);
    assert_eq!(epochs[0]["counts_by_outcome"]["ok"], 5);
    assert_eq!(epochs[0]["counts_by_outcome"]["abstain"], 1);
    let fetch = &epochs[0]["stage_latency_ms"]["fetch"];
    assert_eq!(fetch["samples"], 5);
    assert_eq!(fetch["p50"], serde_json::json!(30.0));
    assert_eq!(fetch["p95"], serde_json::json!(50.0));
    assert_eq!(fetch["max"], serde_json::json!(50.0));

    // Epoch 1: `recall` [5, 25], `rerank` [15], one malformed payload.
    assert_eq!(epochs[1]["records"], 4);
    assert_eq!(epochs[1]["payload_records"], 3);
    assert_eq!(epochs[1]["unparsed_payloads"], 1);
    let recall = &epochs[1]["stage_latency_ms"]["recall"];
    assert_eq!(recall["samples"], 2);
    assert_eq!(recall["p50"], serde_json::json!(5.0));
    assert_eq!(recall["p95"], serde_json::json!(25.0));
    assert_eq!(recall["max"], serde_json::json!(25.0));
    let rerank = &epochs[1]["stage_latency_ms"]["rerank"];
    assert_eq!(rerank["samples"], 1);
    assert_eq!(rerank["p50"], serde_json::json!(15.0));
    assert_eq!(rerank["max"], serde_json::json!(15.0));

    // Epoch 2: empty.
    assert_eq!(epochs[2]["records"], 0);
    assert_eq!(epochs[2]["stage_latency_ms"], serde_json::json!({}));

    // Per-version rollups across the epochs.
    let versions = report["versions"].as_array().expect("versions array");
    assert_eq!(versions.len(), 3);
    assert_eq!(versions[0]["version"], "2.0.0");
    assert_eq!(versions[0]["epochs"], 1);
    assert_eq!(versions[0]["records"], 6);
    assert_eq!(
        versions[0]["stage_latency_ms"]["fetch"]["p50"],
        serde_json::json!(30.0)
    );
    assert_eq!(versions[1]["version"], "2.1.0");
    assert_eq!(versions[1]["records"], 4);
    assert_eq!(versions[1]["unparsed_payloads"], 1);
    assert_eq!(versions[2]["version"], "2.2.0");
    assert_eq!(versions[2]["records"], 0);

    // Redaction by construction: no raw payload text leaks into the readout.
    let text = report.to_string();
    assert!(
        !text.contains("not json"),
        "raw payloads never enter the bench readout"
    );
    assert!(!text.contains("secret-ish-payload"));
}

#[test]
fn bench_compares_two_versions_side_by_side_with_deltas() {
    let sandbox = Sandbox::new("usage-bench-compare-versions");
    let ledger = fixture_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &ledger,
            "--enabled",
            "--compare",
            "2.0.0",
            "2.1.0",
        ],
    );
    let report = run.expect_ok();
    let comparison = &report["comparison"];
    assert_eq!(comparison["before"]["kind"], "version");
    assert_eq!(comparison["before"]["version"], "2.0.0");
    assert_eq!(comparison["before"]["records"], 6);
    assert_eq!(comparison["after"]["kind"], "version");
    assert_eq!(comparison["after"]["version"], "2.1.0");
    assert_eq!(comparison["after"]["records"], 4);
    // Counts and percentiles with the delta: 4 - 6 records.
    assert_eq!(comparison["delta"]["records"], -2);
    assert_eq!(comparison["delta"]["counts_by_kind"]["ingest"]["delta"], -1);
    assert_eq!(comparison["delta"]["counts_by_kind"]["query"]["delta"], -2);
    assert_eq!(comparison["delta"]["counts_by_outcome"]["ok"]["delta"], -3);
    // `fetch` existed only before; `recall` only after: no invented delta.
    assert!(comparison["delta"]["stage_latency_ms"]["fetch"]["before"].is_object());
    assert!(comparison["delta"]["stage_latency_ms"]["fetch"]["after"].is_null());
    assert!(comparison["delta"]["stage_latency_ms"]["fetch"]["delta"]["p50"].is_null());
    assert!(comparison["delta"]["stage_latency_ms"]["recall"]["before"].is_null());
    assert_eq!(
        comparison["delta"]["stage_latency_ms"]["recall"]["after"]["p95"],
        serde_json::json!(25.0)
    );
}

#[test]
fn bench_compares_two_epochs_by_index_with_percentile_deltas() {
    let sandbox = Sandbox::new("usage-bench-compare-epochs");
    let ledger = fixture_ledger(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &ledger,
            "--enabled",
            "--compare",
            "0",
            "1",
        ],
    );
    let report = run.expect_ok();
    let comparison = &report["comparison"];
    assert_eq!(comparison["before"]["kind"], "epoch");
    assert_eq!(comparison["before"]["epoch"], 0);
    assert_eq!(comparison["before"]["run_id"], "run-a");
    assert_eq!(comparison["after"]["kind"], "epoch");
    assert_eq!(comparison["after"]["epoch"], 1);
    assert_eq!(comparison["delta"]["records"], -2);
    // `rerank` exists only after: side present, no percentile delta.
    assert!(comparison["delta"]["stage_latency_ms"]["rerank"]["before"].is_null());
    assert_eq!(
        comparison["delta"]["stage_latency_ms"]["rerank"]["after"]["max"],
        serde_json::json!(15.0)
    );
    assert!(comparison["delta"]["stage_latency_ms"]["rerank"]["delta"]["max"].is_null());
}

#[test]
fn bench_of_an_empty_ledger_file_reports_empty_sections() {
    let sandbox = Sandbox::new("usage-bench-empty");
    let ledger = sandbox
        .write("empty-ledger.jsonl", "")
        .display()
        .to_string();
    let run = rhiz_run(
        &sandbox,
        &["usage", "bench", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    assert_eq!(report["ledger_present"], true);
    assert_eq!(report["epochs"], serde_json::json!([]));
    assert_eq!(report["versions"], serde_json::json!([]));
}

#[test]
fn bench_refuses_a_missing_unapproved_or_malformed_ledger() {
    let sandbox = Sandbox::new("usage-bench-refusals");

    // Missing --ledger: usage refusal, exit 2.
    let missing = rhiz_run(&sandbox, &["usage", "bench", "--enabled"]);
    let stderr = missing.expect_usage();
    assert!(
        stderr.contains("--ledger"),
        "names the missing option: {stderr}"
    );

    // Unapproved ledger: the typed disabled refusal, exit 1.
    let unapproved = rhiz_run(
        &sandbox,
        &["usage", "bench", "--ledger", "/tmp/absent.jsonl"],
    );
    let stderr = unapproved.expect_error();
    assert!(
        stderr.contains("not enabled"),
        "the opt-in refusal: {stderr}"
    );

    // Missing file: clean runtime refusal naming the path, exit 1.
    let absent = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &sandbox.path("absent.jsonl").display().to_string(),
            "--enabled",
        ],
    );
    let stderr = absent.expect_error();
    assert!(stderr.contains("usage ledger not found"), "{stderr}");

    // Malformed file: the ledger's own encoding refusal, exit 1.
    let broken = sandbox.write("broken-ledger.jsonl", "this is not a ledger line\n");
    let malformed = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &broken.display().to_string(),
            "--enabled",
        ],
    );
    let stderr = malformed.expect_error();
    assert!(stderr.contains("encoding failure"), "{stderr}");
}

#[test]
fn bench_refuses_a_bad_compare_surface() {
    let sandbox = Sandbox::new("usage-bench-compare-refusals");
    let ledger = fixture_ledger(&sandbox);

    // One side only: usage refusal, exit 2.
    let one = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &ledger,
            "--enabled",
            "--compare",
            "2.0.0",
        ],
    );
    let stderr = one.expect_usage();
    assert!(stderr.contains("--compare"), "{stderr}");

    // Three sides: the third token is a stray positional — usage refusal, exit 2.
    let three = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &ledger,
            "--enabled",
            "--compare",
            "2.0.0",
            "2.1.0",
            "2.2.0",
        ],
    );
    let stderr = three.expect_usage();
    assert!(
        stderr.contains("positional") || stderr.contains("--compare"),
        "{stderr}"
    );

    // Unknown target: usage refusal naming the side, exit 2.
    let unknown = rhiz_run(
        &sandbox,
        &[
            "usage",
            "bench",
            "--ledger",
            &ledger,
            "--enabled",
            "--compare",
            "2.0.0",
            "9.9.9",
        ],
    );
    let stderr = unknown.expect_usage();
    assert!(
        stderr.contains("9.9.9"),
        "names the unresolved side: {stderr}"
    );
}

#[test]
fn bench_is_documented_in_the_help_text() {
    let sandbox = Sandbox::new("usage-bench-help");
    let verb_help = rhiz_run(&sandbox, &["usage", "--help"]);
    let text = verb_help.stdout;
    assert!(
        text.contains("bench"),
        "the verb help documents bench: {text}"
    );
    let global_help = rhiz_run(&sandbox, &["--help"]);
    assert!(global_help.stdout.contains("bench"));
}

#[test]
fn usage_bench_skips_pruned_records() {
    let sandbox = Sandbox::new("usage-bench-pruned");
    let t0 = 1_700_000_000_000_i64;
    let pruned = serde_json::json!({
        "type": "record",
        "seq": 1,
        "epoch": 0,
        "run_id": "run-a",
        "version": "2.0.0",
        "started_at_ms": t0,
        "kind": "query",
        "outcome": "ok",
        "content_digest": "00",
        "raw_payload": payload_line(&[("fetch", 90.0)]),
        "pruned": true,
    })
    .to_string();
    let lines = [
        epoch_line(0, "run-a", "2.0.0", t0),
        record_line(
            0,
            0,
            "run-a",
            "2.0.0",
            t0,
            "query",
            "ok",
            Some(payload_line(&[("fetch", 10.0)])),
        ),
        pruned,
    ];
    let ledger = sandbox
        .write("pruned-ledger.jsonl", &(lines.join("\n") + "\n"))
        .display()
        .to_string();
    let run = rhiz_run(
        &sandbox,
        &["usage", "bench", "--ledger", &ledger, "--enabled"],
    );
    let report = run.expect_ok();
    let epochs = report["epochs"].as_array().expect("epochs array");
    assert_eq!(
        epochs[0]["records"], 1,
        "the pruned record is skipped by bench"
    );
    assert_eq!(epochs[0]["stage_latency_ms"]["fetch"]["samples"], 1);
    assert_eq!(epochs[0]["stage_latency_ms"]["fetch"]["max"], 10.0);
}
