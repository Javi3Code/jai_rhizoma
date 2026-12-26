//! Benchmark harness over the durable usage ledger (T4, specs S1/S2).
//!
//! The harness is pure: it reads the JSON Lines file the ledger wrote through
//! [`crate::ledger::read_ledger`] and computes deterministic summaries over
//! its records. No system clock is ever read and no randomness is used —
//! instants are data stamped by the ledger, and the ordering of every report
//! is fixed (epochs by epoch index then run_id then version, versions and
//! stage names lexicographically).
//!
//! Latencies come from the per-stage latencies the usage emission stores in
//! each record's raw payload (`stage_latency_ms`): the percentiles are
//! nearest-rank over the sorted samples (`p50`, `p95`, `max`). A record
//! without a payload contributes no samples; a payload that is not a JSON
//! object is counted as an unparsed payload rather than silently dropped.
//! Pruned (tombstoned) records are skipped entirely by every summary. The
//! before/after comparison is `after` minus `before` for every count, and
//! a percentile delta exists only when both sides carry the stage.

use std::collections::{BTreeMap, BTreeSet};

use crate::ledger::{EpochMeta, LedgerRecord, LedgerSnapshot, RecordKind, RecordOutcome};

/// One stage's latency summary over a group of records: the sample count and
/// the nearest-rank `p50`, `p95` and `max`.
#[derive(Debug, Clone, PartialEq)]
pub struct LatencySummary {
    samples: usize,
    p50: f64,
    p95: f64,
    max: f64,
}

impl LatencySummary {
    /// Number of latency samples behind this summary.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Nearest-rank 50th percentile, in milliseconds.
    pub fn p50(&self) -> f64 {
        self.p50
    }

    /// Nearest-rank 95th percentile, in milliseconds.
    pub fn p95(&self) -> f64 {
        self.p95
    }

    /// Maximum latency, in milliseconds.
    pub fn max(&self) -> f64 {
        self.max
    }

    /// Builds the summary from unsorted samples; an empty sample set has no
    /// summary. Public so every consumer (bench, compact) shares the one
    /// nearest-rank formula instead of duplicating it.
    pub fn from_values(values: &[f64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        Some(Self {
            samples: sorted.len(),
            p50: percentile(&sorted, 0.50),
            p95: percentile(&sorted, 0.95),
            max: sorted[sorted.len() - 1],
        })
    }
}

/// Nearest-rank percentile of a sorted sample set: the sample at rank
/// `ceil(quantile * n)`.
fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let rank = (quantile * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// The kind of one benchmark group: an epoch or a version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchGroupKind {
    /// One epoch of the ledger.
    Epoch,
    /// Every epoch sharing one product version.
    Version,
}

impl BenchGroupKind {
    /// The canonical serialized kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Epoch => "epoch",
            Self::Version => "version",
        }
    }
}

/// One side of a benchmark comparison: a version string or an epoch index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchTarget {
    /// The epoch at this index.
    Epoch(u64),
    /// Every epoch stamped with this version.
    Version(String),
}

/// Per-epoch benchmark: counts by kind and outcome plus the per-stage latency
/// summaries of the records this epoch stamped.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochBenchmark {
    epoch: u64,
    run_id: String,
    version: String,
    started_at_ms: i64,
    records: u64,
    payload_records: u64,
    unparsed_payloads: u64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    stage_latency: BTreeMap<String, LatencySummary>,
}

impl EpochBenchmark {
    /// Epoch index.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Run identifier of the epoch.
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Product version the epoch refers to.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Caller-provided start instant, in milliseconds.
    pub fn started_at_ms(&self) -> i64 {
        self.started_at_ms
    }

    /// Total record count of the epoch.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Records that carry a raw payload.
    pub fn payload_records(&self) -> u64 {
        self.payload_records
    }

    /// Records whose raw payload is present but not a readable latency
    /// document.
    pub fn unparsed_payloads(&self) -> u64 {
        self.unparsed_payloads
    }

    /// Record counts by kind, in canonical key order.
    pub fn counts_by_kind(&self) -> &BTreeMap<RecordKind, u64> {
        &self.counts_by_kind
    }

    /// Record counts by outcome, in canonical key order.
    pub fn counts_by_outcome(&self) -> &BTreeMap<RecordOutcome, u64> {
        &self.counts_by_outcome
    }

    /// Per-stage latency summaries, in stage-name order.
    pub fn stage_latency(&self) -> &BTreeMap<String, LatencySummary> {
        &self.stage_latency
    }
}

/// Per-version benchmark: every epoch sharing one product version, merged.
#[derive(Debug, Clone, PartialEq)]
pub struct VersionBenchmark {
    version: String,
    epochs: u64,
    records: u64,
    payload_records: u64,
    unparsed_payloads: u64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    stage_latency: BTreeMap<String, LatencySummary>,
}

impl VersionBenchmark {
    /// Product version every merged epoch carries.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Number of epochs merged into this version.
    pub fn epochs(&self) -> u64 {
        self.epochs
    }

    /// Total record count across the merged epochs.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Records that carry a raw payload.
    pub fn payload_records(&self) -> u64 {
        self.payload_records
    }

    /// Records whose raw payload is present but not a readable latency
    /// document.
    pub fn unparsed_payloads(&self) -> u64 {
        self.unparsed_payloads
    }

    /// Record counts by kind, in canonical key order.
    pub fn counts_by_kind(&self) -> &BTreeMap<RecordKind, u64> {
        &self.counts_by_kind
    }

    /// Record counts by outcome, in canonical key order.
    pub fn counts_by_outcome(&self) -> &BTreeMap<RecordOutcome, u64> {
        &self.counts_by_outcome
    }

    /// Per-stage latency summaries, in stage-name order.
    pub fn stage_latency(&self) -> &BTreeMap<String, LatencySummary> {
        &self.stage_latency
    }
}

/// One benchmark group (an epoch or a version) with its counts and per-stage
/// latency summaries: the shape one side of a comparison carries.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchGroup {
    kind: BenchGroupKind,
    label: String,
    records: u64,
    payload_records: u64,
    unparsed_payloads: u64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    stage_latency: BTreeMap<String, LatencySummary>,
}

impl BenchGroup {
    /// Epoch or version.
    pub fn kind(&self) -> BenchGroupKind {
        self.kind
    }

    /// Human-readable label of the group.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Total record count of the group.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Records that carry a raw payload.
    pub fn payload_records(&self) -> u64 {
        self.payload_records
    }

    /// Records whose raw payload is present but not a readable latency
    /// document.
    pub fn unparsed_payloads(&self) -> u64 {
        self.unparsed_payloads
    }

    /// Record counts by kind, in canonical key order.
    pub fn counts_by_kind(&self) -> &BTreeMap<RecordKind, u64> {
        &self.counts_by_kind
    }

    /// Record counts by outcome, in canonical key order.
    pub fn counts_by_outcome(&self) -> &BTreeMap<RecordOutcome, u64> {
        &self.counts_by_outcome
    }

    /// Per-stage latency summaries, in stage-name order.
    pub fn stage_latency(&self) -> &BTreeMap<String, LatencySummary> {
        &self.stage_latency
    }
}

/// One count with its before/after values and the delta (`after - before`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CountDelta {
    before: u64,
    after: u64,
    delta: i64,
}

impl CountDelta {
    /// The count before the change.
    pub fn before(&self) -> u64 {
        self.before
    }

    /// The count after the change.
    pub fn after(&self) -> u64 {
        self.after
    }

    /// `after - before`.
    pub fn delta(&self) -> i64 {
        self.delta
    }
}

/// One stage's percentile delta between two sides. A percentile delta exists
/// only when both sides carry the stage; an absent side is `None`, never an
/// invented zero.
#[derive(Debug, Clone, PartialEq)]
pub struct StageLatencyDelta {
    before: Option<LatencySummary>,
    after: Option<LatencySummary>,
    p50: Option<f64>,
    p95: Option<f64>,
    max: Option<f64>,
}

impl StageLatencyDelta {
    /// The before side's summary, when it carries the stage.
    pub fn before(&self) -> Option<&LatencySummary> {
        self.before.as_ref()
    }

    /// The after side's summary, when it carries the stage.
    pub fn after(&self) -> Option<&LatencySummary> {
        self.after.as_ref()
    }

    /// `after.p50 - before.p50`, when both sides carry the stage.
    pub fn p50(&self) -> Option<f64> {
        self.p50
    }

    /// `after.p95 - before.p95`, when both sides carry the stage.
    pub fn p95(&self) -> Option<f64> {
        self.p95
    }

    /// `after.max - before.max`, when both sides carry the stage.
    pub fn max(&self) -> Option<f64> {
        self.max
    }
}

/// The full delta of a comparison: counts by kind and outcome and per-stage
/// latency deltas, every one `after - before`.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchDelta {
    records: i64,
    payload_records: i64,
    counts_by_kind: BTreeMap<RecordKind, CountDelta>,
    counts_by_outcome: BTreeMap<RecordOutcome, CountDelta>,
    stage_latency: BTreeMap<String, StageLatencyDelta>,
}

impl BenchDelta {
    /// Record-count delta (`after - before`).
    pub fn records(&self) -> i64 {
        self.records
    }

    /// Payload-record delta (`after - before`).
    pub fn payload_records(&self) -> i64 {
        self.payload_records
    }

    /// Count deltas by kind, in canonical key order.
    pub fn counts_by_kind(&self) -> &BTreeMap<RecordKind, CountDelta> {
        &self.counts_by_kind
    }

    /// Count deltas by outcome, in canonical key order.
    pub fn counts_by_outcome(&self) -> &BTreeMap<RecordOutcome, CountDelta> {
        &self.counts_by_outcome
    }

    /// Per-stage latency deltas, in stage-name order.
    pub fn stage_latency(&self) -> &BTreeMap<String, StageLatencyDelta> {
        &self.stage_latency
    }
}

/// A before/after comparison of two benchmark groups with its delta.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchComparison {
    before: BenchGroup,
    after: BenchGroup,
    delta: BenchDelta,
}

impl BenchComparison {
    /// The before side.
    pub fn before(&self) -> &BenchGroup {
        &self.before
    }

    /// The after side.
    pub fn after(&self) -> &BenchGroup {
        &self.after
    }

    /// The `after - before` delta.
    pub fn delta(&self) -> &BenchDelta {
        &self.delta
    }
}

/// The per-stage latencies stored in one record's raw payload, in stage-name
/// order. `None` when the record carries no payload or the payload is not a
/// readable latency document; stages with a non-finite or negative latency
/// are skipped.
fn stage_latencies(payload: Option<&str>) -> Option<BTreeMap<String, f64>> {
    let raw = payload?;
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    let stages = value.get("stage_latency_ms")?.as_object()?;
    let mut out = BTreeMap::new();
    for (stage, latency) in stages {
        if let Some(milliseconds) = latency.as_f64() {
            if milliseconds.is_finite() && milliseconds >= 0.0 {
                out.insert(stage.clone(), milliseconds);
            }
        }
    }
    Some(out)
}

/// The accumulated shape of one group of records: counts plus every stage
/// sample, ready to summarize.
#[derive(Default)]
struct GroupTally {
    records: u64,
    payload_records: u64,
    unparsed_payloads: u64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    stage_samples: BTreeMap<String, Vec<f64>>,
}

impl GroupTally {
    fn absorb(&mut self, record: &LedgerRecord) {
        self.records += 1;
        *self.counts_by_kind.entry(record.kind()).or_insert(0) += 1;
        *self.counts_by_outcome.entry(record.outcome()).or_insert(0) += 1;
        match record.raw_payload() {
            None => {}
            Some(payload) => {
                self.payload_records += 1;
                match stage_latencies(Some(payload)) {
                    None => self.unparsed_payloads += 1,
                    Some(stages) => {
                        for (stage, latency) in stages {
                            self.stage_samples.entry(stage).or_default().push(latency);
                        }
                    }
                }
            }
        }
    }

    fn stage_latency(&self) -> BTreeMap<String, LatencySummary> {
        self.stage_samples
            .iter()
            .filter_map(|(stage, samples)| {
                LatencySummary::from_values(samples).map(|summary| (stage.clone(), summary))
            })
            .collect()
    }
}

fn tally<'a>(records: impl Iterator<Item = &'a LedgerRecord>) -> GroupTally {
    let mut tally = GroupTally::default();
    for record in records {
        tally.absorb(record);
    }
    tally
}

/// The deterministic epoch ordering: by epoch index, then run_id, then
/// version.
fn ordered_epochs(snapshot: &LedgerSnapshot) -> Vec<&EpochMeta> {
    let mut epochs: Vec<&EpochMeta> = snapshot.epochs().iter().collect();
    epochs.sort_by(|left, right| {
        left.epoch()
            .cmp(&right.epoch())
            .then(left.run_id().cmp(right.run_id()))
            .then(left.version().cmp(right.version()))
    });
    epochs
}

/// Per-epoch benchmarks in deterministic order: counts by kind and outcome
/// plus the per-stage latency percentiles of each epoch's records.
#[must_use]
pub fn benchmark_epochs(snapshot: &LedgerSnapshot) -> Vec<EpochBenchmark> {
    ordered_epochs(snapshot)
        .into_iter()
        .map(|meta| {
            let tally = tally(
                snapshot
                    .records()
                    .iter()
                    .filter(|record| record.epoch() == meta.epoch() && !record.pruned()),
            );
            let stage_latency = tally.stage_latency();
            EpochBenchmark {
                epoch: meta.epoch(),
                run_id: meta.run_id().to_owned(),
                version: meta.version().to_owned(),
                started_at_ms: meta.started_at_ms(),
                records: tally.records,
                payload_records: tally.payload_records,
                unparsed_payloads: tally.unparsed_payloads,
                counts_by_kind: tally.counts_by_kind,
                counts_by_outcome: tally.counts_by_outcome,
                stage_latency,
            }
        })
        .collect()
}

/// Per-version benchmarks in deterministic (lexicographic) order: every epoch
/// sharing one product version merged into one group.
#[must_use]
pub fn benchmark_versions(snapshot: &LedgerSnapshot) -> Vec<VersionBenchmark> {
    let mut versions: BTreeMap<&str, GroupTally> = BTreeMap::new();
    let mut epoch_counts: BTreeMap<&str, u64> = BTreeMap::new();
    for meta in snapshot.epochs() {
        *epoch_counts.entry(meta.version()).or_insert(0) += 1;
        versions.entry(meta.version()).or_default();
    }
    for record in snapshot.records() {
        if record.pruned() {
            continue;
        }
        versions.entry(record.version()).or_default().absorb(record);
    }
    versions
        .into_iter()
        .map(|(version, tally)| {
            let stage_latency = tally.stage_latency();
            VersionBenchmark {
                version: version.to_owned(),
                epochs: epoch_counts.get(version).copied().unwrap_or(0),
                records: tally.records,
                payload_records: tally.payload_records,
                unparsed_payloads: tally.unparsed_payloads,
                counts_by_kind: tally.counts_by_kind,
                counts_by_outcome: tally.counts_by_outcome,
                stage_latency,
            }
        })
        .collect()
}

/// Resolves one `--compare` side: the value is trimmed, a non-negative integer
/// naming a recorded epoch index resolves to that epoch first, and anything
/// else resolves to the version with that exact name. `None` when neither
/// exists.
#[must_use]
pub fn resolve_bench_target(snapshot: &LedgerSnapshot, raw: &str) -> Option<BenchTarget> {
    let trimmed = raw.trim();
    if let Ok(index) = trimmed.parse::<u64>() {
        if snapshot.epochs().iter().any(|meta| meta.epoch() == index) {
            return Some(BenchTarget::Epoch(index));
        }
    }
    if snapshot
        .epochs()
        .iter()
        .any(|meta| meta.version() == trimmed)
    {
        return Some(BenchTarget::Version(trimmed.to_owned()));
    }
    None
}

/// The benchmark group one resolved target names: `None` when the ledger no
/// longer carries it.
#[must_use]
pub fn bench_target(snapshot: &LedgerSnapshot, target: &BenchTarget) -> Option<BenchGroup> {
    match target {
        BenchTarget::Epoch(index) => {
            let meta = snapshot
                .epochs()
                .iter()
                .find(|meta| meta.epoch() == *index)?;
            let tally = tally(
                snapshot
                    .records()
                    .iter()
                    .filter(|record| record.epoch() == meta.epoch() && !record.pruned()),
            );
            let stage_latency = tally.stage_latency();
            Some(BenchGroup {
                kind: BenchGroupKind::Epoch,
                label: format!(
                    "epoch {} ({}, {})",
                    meta.epoch(),
                    meta.run_id(),
                    meta.version()
                ),
                records: tally.records,
                payload_records: tally.payload_records,
                unparsed_payloads: tally.unparsed_payloads,
                counts_by_kind: tally.counts_by_kind,
                counts_by_outcome: tally.counts_by_outcome,
                stage_latency,
            })
        }
        BenchTarget::Version(version) => {
            let tally = tally(
                snapshot
                    .records()
                    .iter()
                    .filter(|record| record.version() == version.as_str() && !record.pruned()),
            );
            if tally.records == 0
                && !snapshot
                    .epochs()
                    .iter()
                    .any(|meta| meta.version() == version.as_str())
            {
                return None;
            }
            let stage_latency = tally.stage_latency();
            Some(BenchGroup {
                kind: BenchGroupKind::Version,
                label: format!("version {version}"),
                records: tally.records,
                payload_records: tally.payload_records,
                unparsed_payloads: tally.unparsed_payloads,
                counts_by_kind: tally.counts_by_kind,
                counts_by_outcome: tally.counts_by_outcome,
                stage_latency,
            })
        }
    }
}

fn count_delta(before: u64, after: u64) -> CountDelta {
    CountDelta {
        before,
        after,
        delta: after as i64 - before as i64,
    }
}

fn count_deltas(
    before: &BTreeMap<RecordKind, u64>,
    after: &BTreeMap<RecordKind, u64>,
) -> BTreeMap<RecordKind, CountDelta> {
    let mut keys: BTreeSet<RecordKind> = BTreeSet::new();
    keys.extend(before.keys());
    keys.extend(after.keys());
    keys.into_iter()
        .map(|kind| {
            (
                kind,
                count_delta(
                    before.get(&kind).copied().unwrap_or(0),
                    after.get(&kind).copied().unwrap_or(0),
                ),
            )
        })
        .collect()
}

fn outcome_deltas(
    before: &BTreeMap<RecordOutcome, u64>,
    after: &BTreeMap<RecordOutcome, u64>,
) -> BTreeMap<RecordOutcome, CountDelta> {
    let mut keys: BTreeSet<RecordOutcome> = BTreeSet::new();
    keys.extend(before.keys());
    keys.extend(after.keys());
    keys.into_iter()
        .map(|outcome| {
            (
                outcome,
                count_delta(
                    before.get(&outcome).copied().unwrap_or(0),
                    after.get(&outcome).copied().unwrap_or(0),
                ),
            )
        })
        .collect()
}

fn stage_delta(
    before: Option<&LatencySummary>,
    after: Option<&LatencySummary>,
) -> StageLatencyDelta {
    let p50 = match (before, after) {
        (Some(before), Some(after)) => Some(after.p50() - before.p50()),
        _ => None,
    };
    let p95 = match (before, after) {
        (Some(before), Some(after)) => Some(after.p95() - before.p95()),
        _ => None,
    };
    let max = match (before, after) {
        (Some(before), Some(after)) => Some(after.max() - before.max()),
        _ => None,
    };
    StageLatencyDelta {
        before: before.cloned(),
        after: after.cloned(),
        p50,
        p95,
        max,
    }
}

fn stage_deltas(
    before: &BTreeMap<String, LatencySummary>,
    after: &BTreeMap<String, LatencySummary>,
) -> BTreeMap<String, StageLatencyDelta> {
    let mut keys: BTreeSet<String> = BTreeSet::new();
    keys.extend(before.keys().cloned());
    keys.extend(after.keys().cloned());
    keys.into_iter()
        .map(|stage| {
            (
                stage.clone(),
                stage_delta(before.get(&stage), after.get(&stage)),
            )
        })
        .collect()
}

/// The before/after comparison of two benchmark groups: every count with its
/// delta (`after - before`) and every stage's percentile delta, present only
/// when both sides carry the stage.
#[must_use]
pub fn compare_bench_groups(before: &BenchGroup, after: &BenchGroup) -> BenchComparison {
    BenchComparison {
        delta: BenchDelta {
            records: after.records() as i64 - before.records() as i64,
            payload_records: after.payload_records() as i64 - before.payload_records() as i64,
            counts_by_kind: count_deltas(before.counts_by_kind(), after.counts_by_kind()),
            counts_by_outcome: outcome_deltas(
                before.counts_by_outcome(),
                after.counts_by_outcome(),
            ),
            stage_latency: stage_deltas(before.stage_latency(), after.stage_latency()),
        },
        before: before.clone(),
        after: after.clone(),
    }
}
