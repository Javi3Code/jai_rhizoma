//! Behavior tests for the telemetry model (`rhizoma_view::telemetry`):
//! parsing the `rhizoma-usage-ledger/1` JSONL ledger, the aggregates the
//! telemetry-review skill needs (total calls, day span, per-kind/outcome
//! counts, empty/degraded rates, nearest-rank p95, per-day series), and
//! the malformed-line contract (skipped with a count, never fatal).
//! Pure model tests: no window, no GPUI types.

use rhizoma_view::telemetry::{RecordKind, RecordOutcome, TelemetryModel, TelemetryVerdict};
use rhizoma_view::validate_source_flags_with_ledger;

/// 2023-11-14T00:00:00Z.
const DAY1: i64 = 1_699_920_000_000;
/// 2023-11-15T00:00:00Z.
const DAY2: i64 = 1_700_006_400_000;
/// 2023-11-16T00:00:00Z.
const DAY3: i64 = 1_700_092_800_000;

fn record_line(
    seq: u64,
    kind: &str,
    outcome: &str,
    started_at_ms: i64,
    raw_payload: Option<&str>,
    pruned: bool,
) -> String {
    format!(
        "{{\"type\":\"record\",\"seq\":{seq},\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":{started_at_ms},\"kind\":\"{kind}\",\"outcome\":\"{outcome}\",\"content_digest\":\"deadbeef\",\"raw_payload\":{},\"pruned\":{pruned}}}",
        match raw_payload {
            // The payload is a JSON *string* inside the record line: its
            // quotes and backslashes are escaped exactly as the ledger
            // writer stores them.
            Some(p) => format!("\"{}\"", p.replace('\\', "\\\\").replace('"', "\\\"")),
            None => "null".to_string(),
        }
    )
}

fn payload(now_ms: i64, total_ms: f64, stages: &str) -> String {
    format!("{{\"now_ms\":{now_ms},\"total_ms\":{total_ms},\"stage_latency_ms\":{{{stages}}}}}")
}

/// A ledger spanning three UTC days: 6 records (5 query, 1 ingest),
/// outcomes ok×3 / abstain×1 / degraded×1 / error×1, one pruned record
/// without payload, and 4 malformed lines of three shapes.
const FIXTURE: &str = concat!(
    "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1699923600000}\n",
    // day 1: ok (100 ms) + abstain (200 ms)
    "{\"type\":\"record\",\"seq\":0,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1699923600000,\"kind\":\"query\",\"outcome\":\"ok\",\"content_digest\":\"aa\",\"raw_payload\":\"{\\\"now_ms\\\":1699999999999,\\\"total_ms\\\":100.0,\\\"stage_latency_ms\\\":{\\\"lexical\\\":10.0,\\\"rank\\\":90.0}}\",\"pruned\":false}\n",
    "{\"type\":\"record\",\"seq\":1,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1699923600000,\"kind\":\"query\",\"outcome\":\"abstain\",\"content_digest\":\"bb\",\"raw_payload\":\"{\\\"now_ms\\\":1699990000000,\\\"total_ms\\\":200.0,\\\"stage_latency_ms\\\":{}}\",\"pruned\":false}\n",
    // day 2: degraded (300 ms) + ok (4000 ms)
    "{\"type\":\"record\",\"seq\":2,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1699923600000,\"kind\":\"query\",\"outcome\":\"degraded\",\"content_digest\":\"cc\",\"raw_payload\":\"{\\\"now_ms\\\":1700006401000,\\\"total_ms\\\":300.0,\\\"stage_latency_ms\\\":{\\\"lexical\\\":300.0}}\",\"pruned\":false}\n",
    "{\"type\":\"record\",\"seq\":3,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1699923600000,\"kind\":\"query\",\"outcome\":\"ok\",\"content_digest\":\"dd\",\"raw_payload\":\"{\\\"now_ms\\\":1700050000000,\\\"total_ms\\\":4000.0,\\\"stage_latency_ms\\\":{}}\",\"pruned\":false}\n",
    // day 3: error (5000 ms) + pruned ingest without payload (day from started_at_ms)
    "{\"type\":\"record\",\"seq\":4,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1699923600000,\"kind\":\"query\",\"outcome\":\"error\",\"content_digest\":\"ee\",\"raw_payload\":\"{\\\"now_ms\\\":1700092800500,\\\"total_ms\\\":5000.0,\\\"stage_latency_ms\\\":{}}\",\"pruned\":false}\n",
    "{\"type\":\"record\",\"seq\":5,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"0.1.0\",\"started_at_ms\":1700100000000,\"kind\":\"ingest\",\"outcome\":\"ok\",\"content_digest\":\"ff\",\"raw_payload\":null,\"pruned\":true}\n",
    // malformed: truncated JSON, record missing required fields, unknown type, not JSON at all
    "{\"type\":\"record\",\"seq\":6,\n",
    "{\"type\":\"record\",\"seq\":7,\"epoch\":0}\n",
    "{\"type\":\"bogus\",\"x\":1}\n",
    "this is not json\n",
);

fn model() -> TelemetryModel {
    TelemetryModel::from_jsonl_str(FIXTURE).expect("the fixture ledger parses")
}

/// The fixture ledger parses: 6 records, 1 epoch, 4 malformed lines
/// skipped (never fatal), 11 non-blank lines total.
#[test]
fn fixture_parses_records_epochs_and_malformed_counts() {
    let m = model();
    assert_eq!(m.records().len(), 6, "six valid records");
    assert_eq!(m.epochs().len(), 1, "one epoch line");
    assert_eq!(m.epochs()[0].run_id, "run-a");
    assert_eq!(m.epochs()[0].version, "0.1.0");
    assert_eq!(m.malformed_lines(), 4, "four malformed lines skipped");
    assert_eq!(m.total_lines(), 11, "eleven non-blank lines");
    assert_eq!(m.unparsed_payloads(), 0, "every payload parses");

    // Record fields round-trip from the ledger line.
    let r = &m.records()[0];
    assert_eq!(r.seq, 0);
    assert_eq!(r.epoch, 0);
    assert_eq!(r.run_id, "run-a");
    assert_eq!(r.version, "0.1.0");
    assert_eq!(r.kind, RecordKind::Query);
    assert_eq!(r.outcome, RecordOutcome::Ok);
    assert_eq!(r.content_digest, "aa");
    assert!(!r.pruned);
    let p = r.payload.as_ref().expect("seq 0 carries a payload");
    assert_eq!(p.now_ms, 1_699_999_999_999);
    assert!((p.total_ms - 100.0).abs() < 1e-9);
    assert_eq!(
        p.stage_latency_ms.len(),
        2,
        "stage latencies vary per record"
    );
    assert!((p.stage_latency_ms["lexical"] - 10.0).abs() < 1e-9);
    assert!((p.stage_latency_ms["rank"] - 90.0).abs() < 1e-9);

    // The pruned record keeps its envelope, has no payload.
    let pruned = &m.records()[5];
    assert!(pruned.pruned);
    assert!(pruned.raw_payload.is_none());
    assert!(pruned.payload.is_none());
}

/// The aggregates the telemetry-review skill needs, over the fixture:
/// 6 calls over 3 days, kind/outcome counts, empty (abstain) and degraded
/// rates, nearest-rank p95 of total_ms, and the sorted per-day series.
#[test]
fn summary_computes_skill_aggregates() {
    let s = model().summary();
    assert_eq!(s.total_calls, 6);
    assert_eq!(s.days, 3);
    assert_eq!(
        s.day_range,
        Some(("2023-11-14".to_string(), "2023-11-16".to_string()))
    );

    assert_eq!(s.counts_by_kind[&RecordKind::Query], 5);
    assert_eq!(s.counts_by_kind[&RecordKind::Ingest], 1);
    assert_eq!(s.counts_by_outcome[&RecordOutcome::Ok], 3);
    assert_eq!(s.counts_by_outcome[&RecordOutcome::Abstain], 1);
    assert_eq!(s.counts_by_outcome[&RecordOutcome::Degraded], 1);
    assert_eq!(s.counts_by_outcome[&RecordOutcome::Error], 1);

    // empty = abstain (the closed-vocabulary equivalent of the Python
    // tool's empty result); degraded = degraded outcome.
    assert_eq!(s.empty_count, 1);
    assert_eq!(s.degraded_count, 1);
    assert!((s.empty_rate - 1.0 / 6.0).abs() < 1e-9);
    assert!((s.degraded_rate - 1.0 / 6.0).abs() < 1e-9);

    // Nearest-rank p95 over the 5 latency samples [100, 200, 300, 4000,
    // 5000]: rank = ceil(0.95 * 5) = 5 -> 5000.0. The pruned record
    // contributes no sample.
    assert_eq!(s.latency_samples, 5);
    assert_eq!(s.p95_total_ms, Some(5000.0));

    // Per-day series, sorted by day.
    assert_eq!(s.per_day.len(), 3);
    assert_eq!(s.per_day[0].day, "2023-11-14");
    assert_eq!(s.per_day[0].calls, 2);
    assert_eq!(s.per_day[0].empty, 1);
    assert_eq!(s.per_day[0].degraded, 0);
    assert_eq!(s.per_day[0].p95_total_ms, Some(200.0));
    assert_eq!(s.per_day[1].day, "2023-11-15");
    assert_eq!(s.per_day[1].calls, 2);
    assert_eq!(s.per_day[1].empty, 0);
    assert_eq!(s.per_day[1].degraded, 1);
    assert_eq!(s.per_day[1].p95_total_ms, Some(4000.0));
    assert_eq!(s.per_day[2].day, "2023-11-16");
    assert_eq!(s.per_day[2].calls, 2);
    assert_eq!(s.per_day[2].empty, 0);
    assert_eq!(s.per_day[2].degraded, 0);
    // Day 3 carries one sample (the error record's 5000 ms); the pruned
    // record contributes none.
    assert_eq!(s.per_day[2].p95_total_ms, Some(5000.0));
}

/// An empty (or blank) ledger is an empty model: zero calls, zero rates,
/// no p95, and the insufficient verdict — never a parse failure.
#[test]
fn empty_ledger_is_an_empty_model() {
    for source in ["", "\n\n", "   \n"] {
        let m = TelemetryModel::from_jsonl_str(source).expect("blank ledger parses");
        assert_eq!(m.records().len(), 0);
        assert_eq!(m.malformed_lines(), 0);
        assert_eq!(m.total_lines(), 0);
        let s = m.summary();
        assert_eq!(s.total_calls, 0);
        assert_eq!(s.days, 0);
        assert_eq!(s.day_range, None);
        assert_eq!(s.empty_rate, 0.0);
        assert_eq!(s.degraded_rate, 0.0);
        assert_eq!(s.p95_total_ms, None);
        assert_eq!(s.verdict(), TelemetryVerdict::Insufficient);
    }
}

/// The day key is the UTC calendar day of the record instant: the payload
/// `now_ms` when present, else the record's `started_at_ms` (the pruned
/// record of the fixture lands on day 3 via started_at_ms).
#[test]
fn day_uses_payload_now_ms_else_started_at_ms() {
    let m = model();
    let days: Vec<String> = m
        .records()
        .iter()
        .map(|r| rhizoma_view::telemetry::utc_day_of_ms(r.instant_ms()))
        .collect();
    assert_eq!(
        days,
        vec![
            "2023-11-14",
            "2023-11-14",
            "2023-11-15",
            "2023-11-15",
            "2023-11-16",
            "2023-11-16"
        ]
    );
    // UTC midnight boundaries.
    assert_eq!(
        rhizoma_view::telemetry::utc_day_of_ms(DAY2 - 1),
        "2023-11-14"
    );
    assert_eq!(rhizoma_view::telemetry::utc_day_of_ms(DAY2), "2023-11-15");
}

/// Nearest-rank p95: rank = ceil(quantile * n). Over 20 samples 1..=20 the
/// p95 is the 19th sample (19.0); over a single sample it is that sample.
#[test]
fn p95_is_nearest_rank() {
    let mut lines = String::new();
    for i in 0..20u64 {
        lines.push_str(&record_line(
            i,
            "query",
            "ok",
            DAY1,
            Some(&payload(DAY1 + 1000, i as f64 + 1.0, "")),
            false,
        ));
        lines.push('\n');
    }
    let m = TelemetryModel::from_jsonl_str(&lines).expect("parses");
    let s = m.summary();
    assert_eq!(s.latency_samples, 20);
    assert_eq!(
        s.p95_total_ms,
        Some(19.0),
        "ceil(0.95 * 20) = 19 -> sample 19.0"
    );

    let single = TelemetryModel::from_jsonl_str(&record_line(
        0,
        "query",
        "ok",
        DAY1,
        Some(&payload(DAY1, 42.5, "")),
        false,
    ))
    .expect("parses");
    assert_eq!(single.summary().p95_total_ms, Some(42.5));
}

/// A record whose `raw_payload` string is not valid JSON stays a valid
/// record (counts, outcome and day survive) and is counted in
/// `unparsed_payloads` — silent data loss is never the contract.
#[test]
fn corrupt_raw_payload_keeps_record_and_counts_skip() {
    let source = format!(
        "{}\n",
        record_line(0, "query", "ok", DAY1, Some("not json at all"), false)
    );
    let m = TelemetryModel::from_jsonl_str(&source).expect("record envelope parses");
    assert_eq!(m.records().len(), 1);
    assert_eq!(m.unparsed_payloads(), 1);
    assert!(m.records()[0].payload.is_none());
    assert_eq!(
        m.records()[0].raw_payload.as_deref(),
        Some("not json at all")
    );
    let s = m.summary();
    assert_eq!(s.total_calls, 1, "the record still counts");
    assert_eq!(
        s.p95_total_ms, None,
        "no latency sample from a corrupt payload"
    );
    assert_eq!(
        s.per_day[0].day, "2023-11-14",
        "day falls back to started_at_ms"
    );
}

/// The decision gates of the telemetry-review skill: insufficient below
/// 50 calls or 3 days; improve above the 20% empty / 5% degraded / 5000 ms
/// p95 gates; accept otherwise.
#[test]
fn verdict_follows_the_skill_decision_gates() {
    // The fixture: 6 calls -> insufficient.
    assert_eq!(model().summary().verdict(), TelemetryVerdict::Insufficient);

    // 50 calls over 3 days, all ok, fast -> accept.
    let mut accept = String::new();
    for i in 0..50u64 {
        let day = [DAY1, DAY2, DAY3][(i % 3) as usize];
        accept.push_str(&record_line(
            i,
            "query",
            "ok",
            day,
            Some(&payload(day + 1000, 10.0, "")),
            false,
        ));
        accept.push('\n');
    }
    let m = TelemetryModel::from_jsonl_str(&accept).expect("parses");
    let s = m.summary();
    assert_eq!(s.total_calls, 50);
    assert_eq!(s.days, 3);
    assert_eq!(s.verdict(), TelemetryVerdict::Accept);

    // Same volume but 11 abstains (22% > 20%) -> improve.
    let mut improve = String::new();
    for i in 0..50u64 {
        let day = [DAY1, DAY2, DAY3][(i % 3) as usize];
        let outcome = if i < 11 { "abstain" } else { "ok" };
        improve.push_str(&record_line(
            i,
            "query",
            outcome,
            day,
            Some(&payload(day + 1000, 10.0, "")),
            false,
        ));
        improve.push('\n');
    }
    let m = TelemetryModel::from_jsonl_str(&improve).expect("parses");
    assert_eq!(m.summary().verdict(), TelemetryVerdict::Improve);

    // 50 ok calls but a 6000 ms p95 -> improve.
    let mut slow = String::new();
    for i in 0..50u64 {
        let day = [DAY1, DAY2, DAY3][(i % 3) as usize];
        slow.push_str(&record_line(
            i,
            "query",
            "ok",
            day,
            Some(&payload(day + 1000, 6000.0, "")),
            false,
        ));
        slow.push('\n');
    }
    let m = TelemetryModel::from_jsonl_str(&slow).expect("parses");
    assert_eq!(m.summary().p95_total_ms, Some(6000.0));
    assert_eq!(m.summary().verdict(), TelemetryVerdict::Improve);
}

/// A missing ledger file is an honest read error, never an empty model.
#[test]
fn missing_ledger_file_is_an_error() {
    let dir = std::env::temp_dir().join(format!(
        "rhizoma-view-telemetry-test-{}",
        std::process::id()
    ));
    let path = dir.join("does-not-exist.jsonl");
    let err = TelemetryModel::from_jsonl_path(&path).expect_err("missing file errors");
    assert!(
        err.to_string().contains("usage ledger"),
        "error names the ledger: {err}"
    );
}

/// `--ledger` is mutually exclusive with `--fixture` and `--url` (the
/// demo's source flags); any single source, or none, is fine.
#[test]
fn ledger_flag_is_mutually_exclusive_with_fixture_and_url() {
    assert!(validate_source_flags_with_ledger(None, None, None).is_ok());
    assert!(validate_source_flags_with_ledger(None, Some("g.json"), None).is_ok());
    assert!(validate_source_flags_with_ledger(Some("http://127.0.0.1:1/x"), None, None).is_ok());
    assert!(validate_source_flags_with_ledger(None, None, Some("ledger.jsonl")).is_ok());

    let err = validate_source_flags_with_ledger(None, Some("g.json"), Some("ledger.jsonl"))
        .expect_err("ledger + fixture rejected");
    assert!(err.to_string().contains("--ledger"));
    let err =
        validate_source_flags_with_ledger(Some("http://127.0.0.1:1/x"), None, Some("ledger.jsonl"))
            .expect_err("ledger + url rejected");
    assert!(err.to_string().contains("--ledger"));
    let err = validate_source_flags_with_ledger(Some("http://127.0.0.1:1/x"), Some("g.json"), None)
        .expect_err("url + fixture still rejected");
    assert!(err.to_string().contains("--url"));
}
