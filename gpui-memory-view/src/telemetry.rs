//! Telemetry view model: the data contract of the durable usage ledger
//! (`rhizoma-usage-ledger/1`, written by `rhizoma-observability`'s
//! [`UsageLedger`] — this crate is excluded from the cargo workspace and
//! parses the JSONL directly, never depending on the writer).
//!
//! The model is pure data, like [`crate::model`]: read-only, no window, no
//! GPUI types, no clock reads. The view ([`crate::telemetry_view`])
//! consumes a [`TelemetryModel`] as a render input and never writes back.
//!
//! Ledger format (JSON Lines, one object per line):
//!
//! ```text
//! {"type":"epoch","epoch":N,"run_id":S,"version":S,"started_at_ms":N}
//! {"type":"record","seq":N,"epoch":N,"run_id":S,"version":S,
//!  "started_at_ms":N,"kind":"ingest|query|context|system",
//!  "outcome":"ok|abstain|degraded|error","content_digest":S,
//!  "raw_payload":S|null,"pruned":bool}
//! ```
//!
//! `raw_payload` is itself a JSON object — the retrieval telemetry of one
//! call: `{"now_ms":N,"total_ms":N,"stage_latency_ms":{stage:ms,…}}`
//! (stage latencies vary per record; scopes may ride along and are
//! ignored here). A record whose payload string is not valid JSON stays a
//! valid record (counts, outcome and day survive) and is counted in
//! [`TelemetryModel::unparsed_payloads`].
//!
//! Malformed lines — truncated JSON, records missing required fields,
//! unknown `type` values, non-JSON text — are skipped with a count
//! ([`TelemetryModel::malformed_lines`]), never fatal: a partially
//! corrupt ledger still renders its aggregates.
//!
//! Aggregates mirror the telemetry-review skill's decision gates: total
//! calls, day span (UTC calendar days), per-kind and per-outcome counts,
//! empty and degraded rates, nearest-rank p95 of `total_ms`, and a
//! per-day series. The ledger's closed outcome vocabulary carries the
//! Python tool's notions: `abstain` is the empty-result equivalent (the
//! search abstained because nothing met the gate), `degraded` the
//! degraded-mode flag.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde::Deserialize;

/// Canonical schema id of a usage ledger line (the writer's constant,
/// restated here so the view can label what it read without depending on
/// the writer crate).
pub const LEDGER_SCHEMA_ID: &str = "rhizoma-usage-ledger/1";

/// Closed vocabulary of usage record kinds (the writer's `RecordKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordKind {
    /// An ingest pass over stored data.
    Ingest,
    /// A query served to a caller.
    Query,
    /// A context assembly pass.
    Context,
    /// A system or maintenance event.
    System,
}

impl RecordKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RecordKind::Ingest => "ingest",
            RecordKind::Query => "query",
            RecordKind::Context => "context",
            RecordKind::System => "system",
        }
    }
}

impl fmt::Display for RecordKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed vocabulary of usage record outcomes (the writer's
/// `RecordOutcome`). `abstain` is the empty-result equivalent of the
/// retired Python tool; `degraded` the degraded-mode flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordOutcome {
    /// The operation completed successfully.
    Ok,
    /// The operation abstained by design (the empty-result equivalent).
    Abstain,
    /// The operation completed in a degraded mode.
    Degraded,
    /// The operation failed.
    Error,
}

impl RecordOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            RecordOutcome::Ok => "ok",
            RecordOutcome::Abstain => "abstain",
            RecordOutcome::Degraded => "degraded",
            RecordOutcome::Error => "error",
        }
    }
}

impl fmt::Display for RecordOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The parsed `raw_payload` of one record: the call instant, the total
/// latency and the per-stage latencies (which vary per record).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RawPayload {
    pub now_ms: i64,
    pub total_ms: f64,
    pub stage_latency_ms: BTreeMap<String, f64>,
}

/// One parsed ledger record: the full envelope plus the parsed payload
/// (when one was stored and parses).
#[derive(Clone, Debug, PartialEq)]
pub struct TelemetryRecord {
    /// Append-order sequence number within the ledger.
    pub seq: u64,
    /// Epoch index this record belongs to.
    pub epoch: u64,
    /// Run identifier stamped from the owning epoch.
    pub run_id: String,
    /// Product version stamped from the owning epoch.
    pub version: String,
    /// Start instant stamped from the owning epoch, in milliseconds.
    pub started_at_ms: i64,
    pub kind: RecordKind,
    pub outcome: RecordOutcome,
    /// Hex digest of the recorded content (the content itself is never
    /// kept by the ledger).
    pub content_digest: String,
    /// The bounded, redacted raw payload exactly as stored, when one was
    /// stored.
    pub raw_payload: Option<String>,
    /// Whether retention pruning removed the raw payload.
    pub pruned: bool,
    /// The parsed payload, when `raw_payload` was present and valid JSON.
    pub payload: Option<RawPayload>,
}

impl TelemetryRecord {
    /// The instant this record happened: the payload's `now_ms` when a
    /// payload parsed, else the epoch's `started_at_ms` (pruned records
    /// keep their day through the epoch stamp).
    pub fn instant_ms(&self) -> i64 {
        self.payload
            .as_ref()
            .map_or(self.started_at_ms, |payload| payload.now_ms)
    }
}

/// One epoch line of the ledger.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct EpochMeta {
    pub epoch: u64,
    pub run_id: String,
    pub version: String,
    pub started_at_ms: i64,
}

/// The telemetry-review skill's decision-gate verdict over a summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TelemetryVerdict {
    /// Below the evidence floor (fewer than 50 calls or fewer than 3
    /// days): keep collecting, no verdict.
    Insufficient,
    /// Within every gate: empty ≤ 20%, degraded ≤ 5%, p95 ≤ 5000 ms.
    Accept,
    /// At least one gate is breached: mine misses, investigate the
    /// provider path, or rerank.
    Improve,
}

impl TelemetryVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            TelemetryVerdict::Insufficient => "insufficient",
            TelemetryVerdict::Accept => "accept",
            TelemetryVerdict::Improve => "improve",
        }
    }
}

impl fmt::Display for TelemetryVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One UTC day of the per-day series.
#[derive(Clone, Debug, PartialEq)]
pub struct DayStat {
    /// UTC calendar day, `YYYY-MM-DD`.
    pub day: String,
    pub calls: usize,
    /// Records with the `abstain` outcome (the empty-result equivalent).
    pub empty: usize,
    /// Records with the `degraded` outcome.
    pub degraded: usize,
    /// Nearest-rank p95 of `total_ms` over the day's samples, when the
    /// day carries at least one parsed payload.
    pub p95_total_ms: Option<f64>,
}

/// The aggregates the telemetry-review skill needs, computed from the
/// records (pruning raw payloads never changes the counts).
#[derive(Clone, Debug, PartialEq)]
pub struct TelemetrySummary {
    /// Total valid records in the ledger.
    pub total_calls: usize,
    /// Distinct UTC days carrying at least one record.
    pub days: usize,
    /// First and last day of the span, `YYYY-MM-DD`.
    pub day_range: Option<(String, String)>,
    pub counts_by_kind: BTreeMap<RecordKind, usize>,
    pub counts_by_outcome: BTreeMap<RecordOutcome, usize>,
    /// Records with the `abstain` outcome.
    pub empty_count: usize,
    /// Records with the `degraded` outcome.
    pub degraded_count: usize,
    /// `empty_count / total_calls` (0.0 on an empty ledger).
    pub empty_rate: f64,
    /// `degraded_count / total_calls` (0.0 on an empty ledger).
    pub degraded_rate: f64,
    /// Records contributing a `total_ms` latency sample.
    pub latency_samples: usize,
    /// Nearest-rank p95 of `total_ms`: the sample at rank
    /// `ceil(0.95 * n)` of the sorted samples.
    pub p95_total_ms: Option<f64>,
    /// Per-day series, sorted by day.
    pub per_day: Vec<DayStat>,
}

impl TelemetrySummary {
    /// The skill's decision gates: insufficient below 50 calls or 3
    /// days; improve above the 20% empty / 5% degraded / 5000 ms p95
    /// gates; accept otherwise.
    pub fn verdict(&self) -> TelemetryVerdict {
        if self.total_calls < 50 || self.days < 3 {
            return TelemetryVerdict::Insufficient;
        }
        if self.empty_rate > 0.20
            || self.degraded_rate > 0.05
            || self.p95_total_ms.is_some_and(|p95| p95 > 5000.0)
        {
            return TelemetryVerdict::Improve;
        }
        TelemetryVerdict::Accept
    }
}

/// Read failure of a ledger file: a missing or unreadable path is an
/// honest error, never a silent empty ledger. Parse failures are not
/// errors — malformed lines are skipped with a count.
#[derive(Debug, Clone)]
pub struct TelemetryError {
    pub message: String,
}

impl TelemetryError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for TelemetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "usage ledger read failed: {}", self.message)
    }
}

impl std::error::Error for TelemetryError {}

impl From<std::io::Error> for TelemetryError {
    fn from(e: std::io::Error) -> Self {
        TelemetryError::new(e.to_string())
    }
}

/// The parsed usage ledger: records in append order, epoch metadata, and
/// the malformed-line counters. Two parses of the same file produce
/// identical state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TelemetryModel {
    records: Vec<TelemetryRecord>,
    epochs: Vec<EpochMeta>,
    malformed_lines: usize,
    unparsed_payloads: usize,
    total_lines: usize,
}

/// The record envelope as the writer stores it: every field required, so
/// a record missing one is malformed, never half-loaded.
#[derive(Deserialize)]
struct RecordLine {
    seq: u64,
    epoch: u64,
    run_id: String,
    version: String,
    started_at_ms: i64,
    kind: RecordKind,
    outcome: RecordOutcome,
    content_digest: String,
    raw_payload: Option<String>,
    pruned: bool,
}

impl TelemetryModel {
    /// Parse a ledger document (JSON Lines). Blank lines are ignored;
    /// every other line is an epoch line, a record line, or malformed —
    /// malformed lines are counted and skipped, never fatal.
    pub fn from_jsonl_str(source: &str) -> Result<Self, TelemetryError> {
        let mut records = Vec::new();
        let mut epochs = Vec::new();
        let mut malformed_lines = 0usize;
        let mut unparsed_payloads = 0usize;
        let mut total_lines = 0usize;

        for line in source.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            total_lines += 1;
            let value: serde_json::Value = match serde_json::from_str(line) {
                Ok(value) => value,
                Err(_) => {
                    malformed_lines += 1;
                    continue;
                }
            };
            match value.get("type").and_then(|field| field.as_str()) {
                Some("epoch") => match serde_json::from_value::<EpochMeta>(value) {
                    Ok(meta) => epochs.push(meta),
                    Err(_) => malformed_lines += 1,
                },
                Some("record") => match serde_json::from_value::<RecordLine>(value) {
                    Ok(line) => {
                        let (payload, unparsed) = match line.raw_payload.as_deref() {
                            Some(raw) => match serde_json::from_str::<RawPayload>(raw) {
                                Ok(payload) => (Some(payload), 0),
                                Err(_) => (None, 1),
                            },
                            None => (None, 0),
                        };
                        unparsed_payloads += unparsed;
                        records.push(TelemetryRecord {
                            seq: line.seq,
                            epoch: line.epoch,
                            run_id: line.run_id,
                            version: line.version,
                            started_at_ms: line.started_at_ms,
                            kind: line.kind,
                            outcome: line.outcome,
                            content_digest: line.content_digest,
                            raw_payload: line.raw_payload,
                            pruned: line.pruned,
                            payload,
                        });
                    }
                    Err(_) => malformed_lines += 1,
                },
                // Unknown or missing `type`: malformed, counted, skipped.
                _ => malformed_lines += 1,
            }
        }

        Ok(Self {
            records,
            epochs,
            malformed_lines,
            unparsed_payloads,
            total_lines,
        })
    }

    /// Parse the ledger file at `path`. A missing or unreadable file is
    /// an honest [`TelemetryError`], never a silent empty ledger.
    pub fn from_jsonl_path(path: impl AsRef<Path>) -> Result<Self, TelemetryError> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path)
            .map_err(|e| TelemetryError::new(format!("{}: {e}", path.display())))?;
        Self::from_jsonl_str(&source)
    }

    /// The valid records, in append order.
    pub fn records(&self) -> &[TelemetryRecord] {
        &self.records
    }

    /// The epoch lines, in open order.
    pub fn epochs(&self) -> &[EpochMeta] {
        &self.epochs
    }

    /// Lines skipped as malformed (truncated JSON, missing fields,
    /// unknown `type`, non-JSON text).
    pub fn malformed_lines(&self) -> usize {
        self.malformed_lines
    }

    /// Records whose `raw_payload` string was present but not valid JSON
    /// (the record itself still counts).
    pub fn unparsed_payloads(&self) -> usize {
        self.unparsed_payloads
    }

    /// Non-blank lines read from the document.
    pub fn total_lines(&self) -> usize {
        self.total_lines
    }

    /// The aggregates the telemetry-review skill needs.
    pub fn summary(&self) -> TelemetrySummary {
        let mut counts_by_kind: BTreeMap<RecordKind, usize> = BTreeMap::new();
        let mut counts_by_outcome: BTreeMap<RecordOutcome, usize> = BTreeMap::new();
        let mut empty_count = 0usize;
        let mut degraded_count = 0usize;
        let mut latencies: Vec<f64> = Vec::new();

        // Per-day accumulation, keyed by UTC day so the series comes out
        // sorted by construction.
        #[derive(Default)]
        struct DayAcc {
            calls: usize,
            empty: usize,
            degraded: usize,
            latencies: Vec<f64>,
        }
        let mut days: BTreeMap<String, DayAcc> = BTreeMap::new();

        for record in &self.records {
            *counts_by_kind.entry(record.kind).or_insert(0) += 1;
            *counts_by_outcome.entry(record.outcome).or_insert(0) += 1;
            let is_empty = record.outcome == RecordOutcome::Abstain;
            let is_degraded = record.outcome == RecordOutcome::Degraded;
            empty_count += usize::from(is_empty);
            degraded_count += usize::from(is_degraded);
            if let Some(payload) = &record.payload {
                latencies.push(payload.total_ms);
            }
            let acc = days
                .entry(utc_day_of_ms(record.instant_ms()))
                .or_default();
            acc.calls += 1;
            acc.empty += usize::from(is_empty);
            acc.degraded += usize::from(is_degraded);
            if let Some(payload) = &record.payload {
                acc.latencies.push(payload.total_ms);
            }
        }

        let total_calls = self.records.len();
        let per_day: Vec<DayStat> = days
            .into_iter()
            .map(|(day, mut acc)| DayStat {
                day,
                calls: acc.calls,
                empty: acc.empty,
                degraded: acc.degraded,
                p95_total_ms: percentile_nearest_rank(&mut acc.latencies, 0.95),
            })
            .collect();

        let day_range = {
            let first = per_day.first().map(|d| d.day.clone());
            let last = per_day.last().map(|d| d.day.clone());
            match (first, last) {
                (Some(first), Some(last)) => Some((first, last)),
                _ => None,
            }
        };

        TelemetrySummary {
            total_calls,
            days: per_day.len(),
            day_range,
            counts_by_kind,
            counts_by_outcome,
            empty_count,
            degraded_count,
            empty_rate: rate(empty_count, total_calls),
            degraded_rate: rate(degraded_count, total_calls),
            latency_samples: latencies.len(),
            p95_total_ms: percentile_nearest_rank(&mut latencies.clone(), 0.95),
            per_day,
        }
    }
}

/// `part / total` as a 0..1 rate; 0.0 on an empty denominator.
fn rate(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        part as f64 / total as f64
    }
}

/// Nearest-rank percentile of a sample set: the sample at rank
/// `ceil(quantile * n)` of the sorted samples (the writer crate's bench
/// definition, restated so the view never depends on it).
fn percentile_nearest_rank(samples: &mut Vec<f64>, quantile: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    let rank = (quantile * samples.len() as f64).ceil() as usize;
    Some(samples[rank.saturating_sub(1).min(samples.len() - 1)])
}

/// The UTC calendar day (`YYYY-MM-DD`) of an epoch-millisecond instant.
pub fn utc_day_of_ms(ms: i64) -> String {
    const DAY_MS: i64 = 86_400_000;
    let (year, month, day) = civil_from_days(ms.div_euclid(DAY_MS));
    format!("{year:04}-{month:02}-{day:02}")
}

/// Days-since-epoch (1970-01-01) → (year, month, day), the Hinnant
/// civil-calendar algorithm; pure integer arithmetic, no clock, no
/// timezone database.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}