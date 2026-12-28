//! Durable usage ledger (T1, S1/S2/S3): append-only, epoch-stamped records
//! persisted as JSON Lines to a caller-provided path.
//!
//! The ledger is opt-in and ships **disabled** (the `gaia_enabled` precedent):
//! while disabled every writing entry point refuses loudly with
//! [`LedgerError::Disabled`] and writes nothing. Record instants arrive as
//! data — the caller passes them; the single wall-clock exception is the
//! audit and rotation instants (the tombstone-audit stamp and the rotation
//! stamp), which record WHEN an operation ran. Content derived from
//! a query or a record is stored only as a fixed-width [`crate::metrics::digest_hex`]
//! digest; raw payloads are redacted through [`crate::redact`] before
//! storage, and the query text riding in a payload passes the emission-side
//! secret redaction of `rhizoma-retrieval`'s telemetry seam before it is
//! persisted. Retention pruning removes old *raw payload* fields and
//! tombstones records matching the filter flags: aggregates and epoch
//! metadata always survive. Rotated dated siblings are the exception: a
//! sibling keeps its pre-rotation payloads and is never reached by prune or
//! tombstone, so it survives until it is deleted manually (T7 review 7a).
//! Every tombstone flip appends an additive `tombstone_audit` line (the seq
//! and the instant it flipped) so the irreversible pass leaves an audit
//! trail of WHAT and WHEN (T8 item 2).
//!
//! Size-based rotation (S8) moves an oversized live file to a dated sibling
//! `<path>.<UTCstamp>.jsonl`, reserving the sibling name with `O_EXCL` before
//! renaming onto it and re-emitting the open epoch header into the fresh
//! file. A rewrite (prune/tombstone) supersedes only the records written
//! after the last rotation — the rotated sibling keeps its own history and
//! is never re-materialized into the active file. Failed rotations are
//! best-effort (the write still lands) and counted in memory by
//! [`UsageLedger::rotation_failures`].
//!
//! The retention passes (prune, tombstone and the combined pass) serialize
//! with concurrent writers under the same sidecar write lock the append path
//! takes, in the same order, and refresh the handle-local state from the
//! persisted file under that lock before rewriting: a peer's append,
//! tombstone flip or rotation since the handle's last read is adopted, so a
//! rewrite never loses a peer's record, never re-flips or resurrects a
//! peer's tombstone, never drops a peer's audit entry, and never
//! re-materializes a rotated prefix. A failed pass leaves the handle exactly
//! as it was (T4).

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{MAX_BOUND_BYTES, truncate_utf8};
use crate::metrics::digest_hex;
use crate::redact::RedactionPolicy;

/// Canonical schema id of a usage ledger line.
pub const LEDGER_SCHEMA_ID: &str = "rhizoma-usage-ledger/1";

/// Default bound on a stored raw payload, in bytes.
pub const DEFAULT_MAX_RAW_PAYLOAD_BYTES: usize = 4096;

/// Size bound (in bytes) of the live ledger file before it rotates: the
/// Python telemetry contract (`DEFAULT_MAX_BYTES = 1 MiB`). Once the file
/// reaches this size, the next write rotates it into a dated sibling
/// `<path>.<UTCstamp>.jsonl` and starts a fresh file.
pub const DEFAULT_MAX_BYTES: u64 = 1_048_576;

/// Bounded wait (milliseconds) for the cross-process write lock before a
/// writer fails loudly with a typed storage error rather than silently
/// appending unlocked and reusing a seq. The locked critical section (re-seed
/// scan, append, rotation) is short, so this only fires under heavy
/// contention.
const WRITE_LOCK_BUSY_TIMEOUT_MS: u64 = 5_000;

/// Plain-language disclosure repeated by the ledger and its reader.
pub const LEDGER_DISCLOSURE: &str = "durable usage ledger: append-only epoch-stamped records; \
query and record content is stored only as fixed-width digests, raw payloads are redacted and \
bounded (the persisted query text has secret-shaped tokens matching a conservative pattern set \
replaced at emission, while other content may persist verbatim), pruning \
strips raw payloads below the seq boundary and tombstones records matching the filter flags — \
tombstoned records are excluded from every aggregate and every flip is recorded as a tombstone \
audit line — rotated dated siblings keep their pre-rotation payloads and are not reached by \
prune or tombstone — and aggregates and epoch metadata always survive, and the ledger is \
local-only with no network path";

/// Closed vocabulary of usage record kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
    /// Closed serialized kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ingest => "ingest",
            Self::Query => "query",
            Self::Context => "context",
            Self::System => "system",
        }
    }
}

/// Closed vocabulary of usage record outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordOutcome {
    /// The operation completed successfully.
    Ok,
    /// The operation abstained by design.
    Abstain,
    /// The operation completed in a degraded mode.
    Degraded,
    /// The operation failed.
    Error,
}

impl RecordOutcome {
    /// Closed serialized outcome name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Abstain => "abstain",
            Self::Degraded => "degraded",
            Self::Error => "error",
        }
    }
}

/// Typed errors returned by ledger construction, writing and reading.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LedgerError {
    /// The ledger is opt-in: an explicit `ledger_enabled` approval is required.
    #[error(
        "usage ledger is not enabled: the ledger is opt-in and ships disabled; \
         approve the opt-in (ledger_enabled = true) in the host configuration before any write"
    )]
    Disabled,
    /// A record was attempted before any epoch was opened.
    #[error(
        "usage ledger has no open epoch: open an epoch (open_epoch or record_ingest) \
         before recording into it"
    )]
    NoOpenEpoch,
    /// A configuration knob was malformed or outside its documented range.
    #[error("invalid usage ledger config: {0}")]
    InvalidConfig(String),
    /// A storage failure at the caller-provided path.
    #[error("usage ledger storage failure: {0}")]
    Storage(String),
    /// A ledger line could not be encoded or decoded.
    #[error("usage ledger encoding failure: {0}")]
    Encoding(String),
}

/// Convenience result alias used across the ledger module.
pub type LedgerResult<T> = Result<T, LedgerError>;

/// Configuration of the durable usage ledger.
///
/// The shipped default is **disabled** with no path: nothing runs on a default
/// path (the `gaia_enabled` precedent). The caller provides the ledger path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LedgerConfig {
    /// Opt-in approval gate: the ledger is off until this is `true`.
    pub ledger_enabled: bool,
    /// Caller-provided JSON Lines ledger path (required when enabled).
    pub ledger_path: Option<PathBuf>,
    /// Maximum size in bytes of each stored raw payload.
    pub max_raw_payload_bytes: usize,
}

impl Default for LedgerConfig {
    fn default() -> Self {
        Self {
            ledger_enabled: false,
            ledger_path: None,
            max_raw_payload_bytes: DEFAULT_MAX_RAW_PAYLOAD_BYTES,
        }
    }
}

impl LedgerConfig {
    /// A disabled ledger bound to `path`; enable explicitly with
    /// [`with_enabled`](Self::with_enabled).
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            ledger_path: Some(path.into()),
            ..Self::default()
        }
    }

    /// Approves (or withdraws) the opt-in.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.ledger_enabled = enabled;
        self
    }

    /// Rejects every knob outside its documented range, naming the field.
    pub fn validate(&self) -> LedgerResult<()> {
        if self.ledger_enabled && self.ledger_path.is_none() {
            return Err(LedgerError::InvalidConfig(
                "ledger_path is required when the ledger is enabled".to_string(),
            ));
        }
        if self.max_raw_payload_bytes == 0 || self.max_raw_payload_bytes > MAX_BOUND_BYTES {
            return Err(LedgerError::InvalidConfig(format!(
                "max_raw_payload_bytes must be within 1..={MAX_BOUND_BYTES}, got {}",
                self.max_raw_payload_bytes
            )));
        }
        Ok(())
    }

    /// The opt-in gate: refuses loudly when the ledger was never approved.
    pub fn require_enabled(&self) -> LedgerResult<()> {
        if self.ledger_enabled {
            Ok(())
        } else {
            Err(LedgerError::Disabled)
        }
    }
}

/// Epoch metadata: one ingest or version change opens one epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochMeta {
    epoch: u64,
    run_id: String,
    version: String,
    started_at_ms: i64,
}

impl EpochMeta {
    /// Positional index of this epoch within the ledger.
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

    /// Caller-provided start instant of the epoch, in milliseconds (data,
    /// never a clock read).
    pub fn started_at_ms(&self) -> i64 {
        self.started_at_ms
    }
}

/// One append-only usage record: epoch stamps, digests, counts and an
/// optional bounded raw payload.
///
/// The record has no slot for query text or record content: content enters
/// only as a fixed-width hex digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerRecord {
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
    /// Test-mode tag: additive and backward compatible — a record written
    /// before this field existed parses as `false` (a real call).
    #[serde(default)]
    test: bool,
}

impl LedgerRecord {
    /// Append-order sequence number within the ledger.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Epoch index this record belongs to.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Run identifier stamped from the owning epoch.
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Product version stamped from the owning epoch.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Start instant stamped from the owning epoch, in milliseconds.
    pub fn started_at_ms(&self) -> i64 {
        self.started_at_ms
    }

    /// Closed record kind.
    pub fn kind(&self) -> RecordKind {
        self.kind
    }

    /// Closed record outcome.
    pub fn outcome(&self) -> RecordOutcome {
        self.outcome
    }

    /// Hex digest of the recorded content (the content itself is never kept).
    pub fn content_digest(&self) -> &str {
        &self.content_digest
    }

    /// The bounded, redacted raw payload, when one was stored and not pruned.
    pub fn raw_payload(&self) -> Option<&str> {
        self.raw_payload.as_deref()
    }

    /// Whether retention pruning removed this record's raw payload.
    pub fn pruned(&self) -> bool {
        self.pruned
    }

    /// Whether this record was tagged as a test-mode event. Records written
    /// before the tag existed read as `false`.
    pub fn is_test(&self) -> bool {
        self.test
    }

    /// The additive query-mining fields (S5) of this record's raw payload,
    /// with `None` defaults for anything absent or unparseable.
    pub fn query_payload(&self) -> QueryPayload {
        let mut out = QueryPayload::default();
        let Some(raw) = self.raw_payload.as_deref() else {
            return out;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
            return out;
        };
        let Some(object) = value.as_object() else {
            return out;
        };
        out.query = object
            .get("query")
            .and_then(|field| field.as_str())
            .map(str::to_owned);
        out.n_results = object.get("n_results").and_then(|field| field.as_u64());
        out.empty_reason = object
            .get("empty_reason")
            .and_then(|field| field.as_str())
            .map(str::to_owned);
        out.n_candidates = object.get("n_candidates").and_then(|field| field.as_u64());
        out
    }
}

/// Per-epoch aggregates: counts by kind and outcome. Computed from records,
/// so pruning raw payloads never changes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochAggregate {
    epoch: u64,
    run_id: String,
    version: String,
    started_at_ms: i64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    total: u64,
}

impl EpochAggregate {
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

    /// Start instant of the epoch, in milliseconds.
    pub fn started_at_ms(&self) -> i64 {
        self.started_at_ms
    }

    /// Record counts by kind, in canonical key order.
    pub fn counts_by_kind(&self) -> &BTreeMap<RecordKind, u64> {
        &self.counts_by_kind
    }

    /// Record counts by outcome, in canonical key order.
    pub fn counts_by_outcome(&self) -> &BTreeMap<RecordOutcome, u64> {
        &self.counts_by_outcome
    }

    /// Total record count of the epoch.
    pub fn total(&self) -> u64 {
        self.total
    }
}

/// Report of one retention pruning pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PruneReport {
    pruned: u64,
    records: u64,
    epochs: u64,
}

impl PruneReport {
    /// Number of raw payloads removed by this pass.
    pub fn pruned(&self) -> u64 {
        self.pruned
    }

    /// Number of records retained after the pass.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Number of epochs retained after the pass.
    pub fn epochs(&self) -> u64 {
        self.epochs
    }
}

/// Report of one tombstone pass (S7): how many records had their `pruned`
/// flag flipped, plus the retained totals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TombstoneReport {
    tombstoned: u64,
    records: u64,
    epochs: u64,
}

/// One tombstone audit entry (T8 item 2): the seq a tombstone pass flipped
/// and the instant (epoch milliseconds) it flipped it. Tombstoning is
/// irreversible by design, so the ledger records WHAT was tombstoned and
/// WHEN as an additive `tombstone_audit` line; the schema stays
/// `rhizoma-usage-ledger/1` and a reader that ignores unknown kinds keeps
/// working.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TombstoneAudit {
    seq: u64,
    tombstoned_at_ms: i64,
}

impl TombstoneAudit {
    /// The seq of the tombstoned record.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// The instant (epoch milliseconds) the record was tombstoned.
    pub fn tombstoned_at_ms(&self) -> i64 {
        self.tombstoned_at_ms
    }
}

impl TombstoneReport {
    /// Number of records this pass tombstoned.
    pub fn tombstoned(&self) -> u64 {
        self.tombstoned
    }

    /// Number of records retained after the pass.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Number of epochs retained after the pass.
    pub fn epochs(&self) -> u64 {
        self.epochs
    }
}

/// Report of one combined prune pass: raw payloads stripped below the seq
/// boundary (the unchanged T1 behavior) plus records tombstoned by the S7
/// filters, in one atomic rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PruneTombstoneReport {
    pruned: u64,
    tombstoned: u64,
    records: u64,
    epochs: u64,
}

impl PruneTombstoneReport {
    /// Number of raw payloads removed by this pass.
    pub fn pruned(&self) -> u64 {
        self.pruned
    }

    /// Number of records tombstoned by this pass.
    pub fn tombstoned(&self) -> u64 {
        self.tombstoned
    }

    /// Number of records retained after the pass.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Number of epochs retained after the pass.
    pub fn epochs(&self) -> u64 {
        self.epochs
    }
}

/// The additive query-mining fields (S5) a usage record's raw payload may
/// carry. Every field is optional: records written before the fields existed,
/// payloads without them and payloads that are not JSON all read as the
/// all-`None` default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryPayload {
    /// The query text (truncated to 200 chars at emission).
    pub query: Option<String>,
    /// The number of results the search returned.
    pub n_results: Option<u64>,
    /// The abstain/empty reason, when the search abstained or came back empty.
    pub empty_reason: Option<String>,
    /// The candidate count the search saw, when known.
    pub n_candidates: Option<u64>,
}

/// One mined query row (S5): the outcome, counts and reason a reviewer needs
/// to classify a miss into corpus gap / candidate generation / ranking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryEntry {
    seq: u64,
    epoch: u64,
    started_at_ms: i64,
    outcome: RecordOutcome,
    test: bool,
    query: Option<String>,
    n_results: Option<u64>,
    empty_reason: Option<String>,
    n_candidates: Option<u64>,
}

impl QueryEntry {
    /// Append-order sequence number of the source record.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Epoch index of the source record.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Start instant of the source record's epoch, in milliseconds.
    pub fn started_at_ms(&self) -> i64 {
        self.started_at_ms
    }

    /// Closed record outcome of the source record.
    pub fn outcome(&self) -> RecordOutcome {
        self.outcome
    }

    /// Whether the source record was tagged as a test-mode event.
    pub fn is_test(&self) -> bool {
        self.test
    }

    /// The query text, when the payload carries it.
    pub fn query(&self) -> Option<&str> {
        self.query.as_deref()
    }

    /// The result count, when the payload carries it.
    pub fn n_results(&self) -> Option<u64> {
        self.n_results
    }

    /// The abstain/empty reason, when the payload carries it.
    pub fn empty_reason(&self) -> Option<&str> {
        self.empty_reason.as_deref()
    }

    /// The candidate count, when the payload carries it.
    pub fn n_candidates(&self) -> Option<u64> {
        self.n_candidates
    }

    /// An empty query: it abstained or returned zero results.
    fn is_empty(&self) -> bool {
        self.outcome == RecordOutcome::Abstain || self.n_results == Some(0)
    }
}

/// How the query-mining pass orders and filters records (S5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryMineOptions {
    /// Put empty queries (abstain outcome or zero results) first.
    pub sort_empty_first: bool,
    /// Keep at most this many rows after the sort (`None` keeps all).
    pub top: Option<usize>,
    /// Include test-tagged records (the default excludes them).
    pub include_test: bool,
    /// Keep only test-tagged records.
    pub test_only: bool,
}

/// The OR-combined tombstone filters of `usage prune` (S7): a record matches
/// when ANY of the supplied filters matches it; a filter that was not supplied
/// never matches. Matching never deletes a line — a match flips the record's
/// `pruned` flag.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TombstoneFilter {
    /// Tombstone test-tagged records.
    pub test: bool,
    /// Tombstone records whose payload query text contains this substring.
    pub query_substring: Option<String>,
    /// Tombstone records whose epoch started before this instant (ms).
    pub before_started_at_ms: Option<i64>,
}

impl TombstoneFilter {
    /// Whether no filter was supplied (matches nothing).
    pub fn is_empty(&self) -> bool {
        !self.test && self.query_substring.is_none() && self.before_started_at_ms.is_none()
    }

    /// Whether this record matches any supplied filter.
    pub fn matches(&self, record: &LedgerRecord) -> bool {
        if self.test && record.is_test() {
            return true;
        }
        if let Some(substring) = &self.query_substring {
            if record
                .query_payload()
                .query
                .is_some_and(|query| query.contains(substring.as_str()))
            {
                return true;
            }
        }
        if let Some(before) = self.before_started_at_ms {
            if record.started_at_ms() < before {
                return true;
            }
        }
        false
    }
}

/// The two skip tests of the retention passes (T2 advisory, T8 item 7),
/// single-homed here. "Handled" means two different things to the two
/// passes, and each pass skips exactly the state it owns:
///
/// - The STRIP pass ([`UsageLedger::prune_raw_payloads`] and the strip part
///   of [`UsageLedger::prune_with_tombstones`]) removes raw payloads, so its
///   skip test is the payload itself: a record whose raw payload is already
///   gone has nothing left to strip. A tombstoned record below the boundary
///   keeps being stripped — tombstoning flips the flag and never strips, so
///   the strip pass is what removes a tombstoned record's payload (the
///   pre-T8 retention the privacy-motivated tombstone must not weaken).
/// - The TOMBSTONE FLIP pass ([`UsageLedger::tombstone`] and the tombstone
///   part of [`UsageLedger::prune_with_tombstones`]) flips the `pruned`
///   flag, so its skip test is the flag itself: a record an earlier pass
///   already pruned or tombstoned is never re-flipped or recounted.
///
/// Neither predicate is duplicated inline anywhere else.
fn retention_strip_target(record: &LedgerRecord, matched: bool) -> bool {
    matched && record.raw_payload.is_some()
}

fn retention_flip_target(record: &LedgerRecord, matched: bool) -> bool {
    matched && !record.pruned
}

/// Snapshot of a persisted ledger, read back from its JSON Lines file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerSnapshot {
    schema: &'static str,
    epochs: Vec<EpochMeta>,
    records: Vec<LedgerRecord>,
    aggregates: Vec<EpochAggregate>,
    tombstone_audits: Vec<TombstoneAudit>,
}

impl LedgerSnapshot {
    /// Canonical schema id of the read ledger.
    pub fn schema(&self) -> &'static str {
        self.schema
    }

    /// The plain-language disclosure carried by the ledger and its reader.
    pub fn disclosure(&self) -> &'static str {
        LEDGER_DISCLOSURE
    }

    /// Epoch metadata of the read ledger, in open order.
    pub fn epochs(&self) -> &[EpochMeta] {
        &self.epochs
    }

    /// Records of the read ledger, in append order.
    pub fn records(&self) -> &[LedgerRecord] {
        &self.records
    }

    /// Per-epoch aggregates of the read ledger, counts by kind and outcome.
    pub fn aggregates(&self) -> &[EpochAggregate] {
        &self.aggregates
    }

    /// The tombstone audit entries of the read ledger, in append order
    /// (T8 item 2): one entry per tombstoned seq, with the instant it was
    /// flipped. A ledger written before the audit kind existed reads as an
    /// empty list.
    pub fn tombstone_audits(&self) -> &[TombstoneAudit] {
        &self.tombstone_audits
    }

    /// The records that were not pruned or tombstoned, in append order: the
    /// record set every analysis consumer (report, bench, query mining) works
    /// over. Tombstones only remove records; an unpruned ledger reads back
    /// unchanged.
    pub fn unpruned_records(&self) -> Vec<LedgerRecord> {
        self.records
            .iter()
            .filter(|record| !record.pruned())
            .cloned()
            .collect()
    }
}

/// Per-epoch aggregates over an explicit record set (e.g. the unpruned
/// records only): the same computation [`read_ledger`] runs over the whole
/// ledger.
pub fn aggregates_over(epochs: &[EpochMeta], records: &[LedgerRecord]) -> Vec<EpochAggregate> {
    build_aggregates(epochs, records)
}

/// Mine query rows from ledger records (S5): query-kind records only, pruned
/// records excluded, the test tag filtered per the options, ordered by append
/// sequence (or empty-first when asked) and limited by `top`. Pure and
/// deterministic.
pub fn mine_queries(records: &[LedgerRecord], options: &QueryMineOptions) -> Vec<QueryEntry> {
    let mut rows: Vec<QueryEntry> = records
        .iter()
        .filter(|record| record.kind() == RecordKind::Query && !record.pruned())
        .filter(|record| {
            if options.test_only {
                record.is_test()
            } else {
                options.include_test || !record.is_test()
            }
        })
        .map(|record| {
            let payload = record.query_payload();
            QueryEntry {
                seq: record.seq(),
                epoch: record.epoch(),
                started_at_ms: record.started_at_ms(),
                outcome: record.outcome(),
                test: record.is_test(),
                query: payload.query,
                n_results: payload.n_results,
                empty_reason: payload.empty_reason,
                n_candidates: payload.n_candidates,
            }
        })
        .collect();
    if options.sort_empty_first {
        rows.sort_by(|left, right| {
            right
                .is_empty()
                .cmp(&left.is_empty())
                .then_with(|| left.seq.cmp(&right.seq))
        });
    } else {
        rows.sort_by_key(|row| row.seq);
    }
    if let Some(top) = options.top {
        rows.truncate(top);
    }
    rows
}

/// Reads the persisted ledger at `path`.
///
/// A missing file reads as an empty ledger; every other I/O failure —
/// including the metadata errors [`Path::exists`] would hide — is a typed
/// [`LedgerError::Storage`] error, never a silent empty ledger. A malformed
/// line is a loud [`LedgerError::Encoding`] error. This is the in-memory
/// reader used by tests and by reporting callers.
pub fn read_ledger(path: &Path) -> LedgerResult<LedgerSnapshot> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(LedgerSnapshot {
                schema: LEDGER_SCHEMA_ID,
                epochs: Vec::new(),
                records: Vec::new(),
                aggregates: Vec::new(),
                tombstone_audits: Vec::new(),
            });
        }
        Err(error) => {
            return Err(LedgerError::Storage(format!("{}: {error}", path.display())));
        }
    };
    let mut epochs: Vec<EpochMeta> = Vec::new();
    let mut records: Vec<LedgerRecord> = Vec::new();
    let mut tombstone_audits: Vec<TombstoneAudit> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line)
            .map_err(|error| LedgerError::Encoding(format!("line {}: {error}", index + 1)))?;
        match value.get("type").and_then(|field| field.as_str()) {
            Some("epoch") => {
                let meta: EpochMeta = serde_json::from_value(value).map_err(|error| {
                    LedgerError::Encoding(format!("line {}: {error}", index + 1))
                })?;
                epochs.push(meta);
            }
            Some("record") => {
                let record: LedgerRecord = serde_json::from_value(value).map_err(|error| {
                    LedgerError::Encoding(format!("line {}: {error}", index + 1))
                })?;
                records.push(record);
            }
            // The additive audit kind (T8 item 2): a reader that ignores
            // unknown kinds keeps working; this reader knows the kind and
            // exposes the entries.
            Some("tombstone_audit") => {
                let audit: TombstoneAudit = serde_json::from_value(value).map_err(|error| {
                    LedgerError::Encoding(format!("line {}: {error}", index + 1))
                })?;
                tombstone_audits.push(audit);
            }
            other => {
                return Err(LedgerError::Encoding(format!(
                    "line {} carries unknown ledger type {other:?}; expected epoch, record or tombstone_audit",
                    index + 1
                )));
            }
        }
    }
    let aggregates = build_aggregates(&epochs, &records);
    Ok(LedgerSnapshot {
        schema: LEDGER_SCHEMA_ID,
        epochs,
        records,
        aggregates,
        tombstone_audits,
    })
}

fn build_aggregates(epochs: &[EpochMeta], records: &[LedgerRecord]) -> Vec<EpochAggregate> {
    epochs
        .iter()
        .map(|meta| {
            let mut counts_by_kind: BTreeMap<RecordKind, u64> = BTreeMap::new();
            let mut counts_by_outcome: BTreeMap<RecordOutcome, u64> = BTreeMap::new();
            let mut total = 0u64;
            for record in records.iter().filter(|record| record.epoch == meta.epoch) {
                *counts_by_kind.entry(record.kind).or_insert(0) += 1;
                *counts_by_outcome.entry(record.outcome).or_insert(0) += 1;
                total += 1;
            }
            EpochAggregate {
                epoch: meta.epoch,
                run_id: meta.run_id.clone(),
                version: meta.version.clone(),
                started_at_ms: meta.started_at_ms,
                counts_by_kind,
                counts_by_outcome,
                total,
            }
        })
        .collect()
}

fn epoch_line_json(meta: &EpochMeta) -> serde_json::Value {
    serde_json::json!({
        "type": "epoch",
        "epoch": meta.epoch,
        "run_id": meta.run_id,
        "version": meta.version,
        "started_at_ms": meta.started_at_ms,
    })
}

fn record_line_json(record: &LedgerRecord) -> serde_json::Value {
    let mut value = serde_json::json!({
        "type": "record",
        "seq": record.seq,
        "epoch": record.epoch,
        "run_id": record.run_id,
        "version": record.version,
        "started_at_ms": record.started_at_ms,
        "kind": record.kind,
        "outcome": record.outcome,
        "content_digest": record.content_digest,
        "raw_payload": record.raw_payload,
        "pruned": record.pruned,
    });
    // Additive field: written only when tagged, so an untagged record line
    // keeps the exact shape it had before the tag existed.
    if record.test {
        value["test"] = serde_json::json!(true);
    }
    value
}

/// The additive `tombstone_audit` line (T8 item 2): one per tombstoned seq,
/// recording WHAT was tombstoned and WHEN.
fn tombstone_audit_line_json(audit: &TombstoneAudit) -> serde_json::Value {
    serde_json::json!({
        "type": "tombstone_audit",
        "seq": audit.seq,
        "tombstoned_at_ms": audit.tombstoned_at_ms,
    })
}

/// The current epoch milliseconds for an audit timestamp: one of the two
/// wall-clock reads in the module (the other is the rotation stamp), the
/// same precedent as it — the ledger's record instants always arrive as
/// caller-supplied data. The `unwrap_or(0)` fallback is deliberate and
/// documented: `duration_since` can only fail when the wall clock reads
/// before the Unix epoch, and then the audit carries `0` — 1970-01-01T00:00:00Z
/// — as its fallback instant.
fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as i64)
        .unwrap_or(0)
}

fn encode_line(value: &serde_json::Value) -> LedgerResult<String> {
    let mut line =
        serde_json::to_string(value).map_err(|error| LedgerError::Encoding(error.to_string()))?;
    line.push('\n');
    Ok(line)
}

/// A held cross-process write lock: a SQLite `BEGIN IMMEDIATE` on the hidden
/// sidecar `.<ledger-file-name>.lock` (never the ledger file, never a `.jsonl`
/// rotation sibling). The lock is OS-managed and crash-releasing — a dead
/// writer's lock is released by the OS, so no stale lockfile is left behind —
/// and a second writer blocks for [`WRITE_LOCK_BUSY_TIMEOUT_MS`] then fails
/// loudly instead of appending unlocked. The transaction is empty (it only
/// takes and releases the lock); dropping the guard commits it, and closing
/// the connection releases the lock regardless.
struct WriteLock {
    conn: Connection,
}

impl Drop for WriteLock {
    fn drop(&mut self) {
        // Best-effort: closing the connection releases the lock either way.
        let _ = self.conn.execute_batch("COMMIT");
    }
}

#[derive(Debug, Clone, Default)]
struct LedgerState {
    /// The full in-memory epoch set: the handle's genuine rotated history
    /// ahead of the persisted disk rows the refresh adopted from the snapshot.
    /// [`UsageLedger::epochs`] returns it; a rewrite supersedes the live file's
    /// epoch headers with [`Self::disk_epochs`] (or, past the handle's own
    /// rotation boundary, the headers the post-boundary records reference plus
    /// the open header). See [`Self::rotation_boundary`].
    epochs: Vec<EpochMeta>,
    /// The full in-memory record set: the handle's genuine rotated history
    /// ahead of the persisted disk rows the refresh adopted from the snapshot.
    /// [`UsageLedger::records`] returns it; a rewrite supersedes the live file
    /// with the disk rows — `records[rotated_count..]` — so the rotated history
    /// ahead of them is never re-materialized. See [`Self::rotated_count`].
    records: Vec<LedgerRecord>,
    /// Number of leading [`Self::records`] that are the handle's genuine
    /// rotated history (moved to a dated sibling by a rotation — this handle's
    /// own or a peer's) and therefore NOT part of the disk rewrite. A rewrite
    /// supersedes the live file with `records[rotated_count..]` — the persisted
    /// disk rows, in disk order with multiplicity — so rotated history is never
    /// re-materialized and legacy duplicate `seq` rows are never collapsed or
    /// reordered (T4 blocker fix). Set by [`UsageLedger::refresh_from_disk`];
    /// `0` until the first refresh, when the whole set is the disk rows.
    rotated_count: usize,
    /// The persisted disk epoch rows the refresh adopted verbatim from the
    /// snapshot — in disk order with multiplicity, unused and duplicate headers
    /// included. When the handle has no rotation boundary of its own, a rewrite
    /// supersedes the live file's epoch headers with these as-is, so headers are
    /// never collapsed, reordered or re-materialized from rotated history (T4
    /// blocker fix). Set by [`UsageLedger::refresh_from_disk`].
    disk_epochs: Vec<EpochMeta>,
    /// The maintained per-epoch aggregates (T4, S1/S2): counts by kind and
    /// outcome, kept byte-identical to [`build_aggregates`] over the same
    /// epochs and records. [`UsageLedger::aggregates`] returns this state
    /// instead of rebuilding from every record on each call.
    /// [`UsageLedger::open_epoch_locked`] and [`UsageLedger::record_locked`]
    /// change the aggregate inputs incrementally: prune and tombstone flip
    /// `pruned` and strip payloads but never change a record's kind, outcome
    /// or epoch, and rotation never touches the in-memory record set. The
    /// maintenance refresh ([`UsageLedger::refresh_from_disk`]) rebuilds the
    /// aggregates wholesale over the merged state — byte-identical by
    /// construction, since a merged peer record or epoch must keep the
    /// invariant the incremental maintenance upholds.
    aggregates: Vec<EpochAggregate>,
    next_epoch: u64,
    next_seq: u64,
    /// Seq of the first record the handle wrote after its OWN last successful
    /// rotation; `None` when this handle has never rotated. Set only by
    /// [`UsageLedger::maybe_rotate`] — never inferred from a first-record seq,
    /// which is not one. A rewrite supersedes only the records at or after it:
    /// the handle's own rotated prefix lives in its dated sibling and is never
    /// re-materialized (T7 hardening, R3/R4). Rows a PEER rotated are not
    /// tracked here — they are simply absent from the snapshot the rewrite
    /// adopts, so they are never re-materialized either (T4 blocker fix).
    rotation_boundary: Option<u64>,
    /// Failed rotation attempts since construction (T7 hardening, R4): the
    /// name reservation or the rename failed and the write still landed in
    /// the active file. In-memory state, never persisted.
    rotation_failures: u64,
    /// Failed post-rename epoch-header re-emissions since construction (T8
    /// item 3): the rotation itself succeeded but the fresh file could not
    /// carry the open epoch header. In-memory state, never persisted.
    epoch_reemit_failures: u64,
    /// The tombstone audit entries (T8 item 2), in append order: one per
    /// tombstoned seq. Persisted as additive `tombstone_audit` lines and
    /// re-emitted by every rewrite, so the audit history survives rotations
    /// and reopens.
    tombstone_audits: Vec<TombstoneAudit>,
}

/// Durable usage ledger: append-only, epoch-stamped, digest-only records.
///
/// Construction validates the configuration and loads any existing ledger file at the path.
/// Every record re-seeds its seq counter from the persisted tail (and, when
/// the live file is header-only, from the retained rotated siblings) before
/// drawing the seq, and the re-seed→append window is serialized across
/// writers by a dedicated sidecar write lock, so two independent writers
/// appending to one file never reuse a seq. The retention passes take the
/// same lock, in the same order, and refresh the persisted active state
/// under it before rewriting, so a concurrent append, tombstone or rotation
/// is never lost to a rewrite (T4).
#[derive(Debug)]
pub struct UsageLedger {
    config: LedgerConfig,
    state: Mutex<LedgerState>,
}

impl UsageLedger {
    /// Builds a ledger for `config`, rejecting any invalid knob. No file is
    /// created here.
    pub fn new(config: LedgerConfig) -> LedgerResult<Self> {
        config.validate()?;
        let mut state = LedgerState::default();
        if config.ledger_enabled {
            if let Some(path) = config.ledger_path.as_deref() {
                let snapshot = read_ledger(path)?;
                for meta in &snapshot.epochs {
                    let next = meta.epoch.checked_add(1).ok_or_else(|| {
                        LedgerError::Storage("epoch counter exhausted".to_string())
                    })?;
                    state.next_epoch = state.next_epoch.max(next);
                }
                for record in &snapshot.records {
                    let next = record
                        .seq
                        .checked_add(1)
                        .ok_or_else(|| LedgerError::Storage("seq counter exhausted".to_string()))?;
                    state.next_seq = state.next_seq.max(next);
                }
                state.epochs = snapshot.epochs;
                state.records = snapshot.records;
                state.tombstone_audits = snapshot.tombstone_audits;
                // The maintained aggregates (T4) start from the same one-time
                // build the reader already ran: construction is O(n) either
                // way, and every later record is O(1) maintenance.
                state.aggregates = build_aggregates(&state.epochs, &state.records);
            }
        }
        Ok(Self {
            config,
            state: Mutex::new(state),
        })
    }

    /// Active configuration of this ledger.
    pub fn config(&self) -> &LedgerConfig {
        &self.config
    }

    /// The plain-language disclosure carried by the ledger and its reader.
    pub fn disclosure(&self) -> &'static str {
        LEDGER_DISCLOSURE
    }

    /// Whether the opt-in is approved.
    pub fn is_enabled(&self) -> bool {
        self.config.ledger_enabled
    }

    /// Opens a new epoch with the caller-provided `run_id`, product `version`
    /// and start instant; every later record belongs to it until the next
    /// epoch opens. Refused while disabled.
    pub fn open_epoch(&self, run_id: &str, version: &str, started_at_ms: i64) -> LedgerResult<u64> {
        self.config.require_enabled()?;
        self.open_epoch_locked(&mut self.lock(), run_id, version, started_at_ms)
    }

    fn open_epoch_locked(
        &self,
        state: &mut LedgerState,
        run_id: &str,
        version: &str,
        started_at_ms: i64,
    ) -> LedgerResult<u64> {
        if run_id.trim().is_empty() {
            return Err(LedgerError::InvalidConfig(
                "epoch run_id must be a non-empty string".to_string(),
            ));
        }
        if version.trim().is_empty() {
            return Err(LedgerError::InvalidConfig(
                "epoch version must be a non-empty string".to_string(),
            ));
        }
        let epoch = state.next_epoch;
        let next_epoch = epoch
            .checked_add(1)
            .ok_or_else(|| LedgerError::Storage("epoch counter exhausted".to_string()))?;
        let meta = EpochMeta {
            epoch,
            run_id: run_id.to_owned(),
            version: version.to_owned(),
            started_at_ms,
        };
        // Hold the sidecar write lock across the epoch-line append (including
        // any rotation it triggers), so the line can never interleave with
        // another writer's rotation or land in a file being renamed away.
        let _lock = self.acquire_write_lock()?;
        // Advance the counter only once the epoch line is durably written:
        // a storage failure must not skip identifiers.
        self.append_line(state, &epoch_line_json(&meta))?;
        state.next_epoch = next_epoch;
        state.epochs.push(meta);
        // The maintained aggregates (T4) gain the new epoch as an empty
        // entry: an epoch with zero records still reads as a zero aggregate,
        // exactly as build_aggregates would produce it.
        state.aggregates.push(EpochAggregate {
            epoch,
            run_id: run_id.to_owned(),
            version: version.to_owned(),
            started_at_ms,
            counts_by_kind: BTreeMap::new(),
            counts_by_outcome: BTreeMap::new(),
            total: 0,
        });
        Ok(epoch)
    }

    /// Records one ingest: opens a new epoch for it (each ingest opens its
    /// own epoch) and appends the record stamped with that epoch. Refused
    /// while disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn record_ingest(
        &self,
        run_id: &str,
        version: &str,
        started_at_ms: i64,
        outcome: RecordOutcome,
        content: &str,
        raw_payload: Option<&str>,
    ) -> LedgerResult<u64> {
        self.config.require_enabled()?;
        let mut state = self.lock();
        self.open_epoch_locked(&mut state, run_id, version, started_at_ms)?;
        let kind = RecordKind::Ingest;
        self.record_locked(&mut state, kind, outcome, content, raw_payload, false)
    }

    /// Appends one record to the open epoch. `content` is kept only as its
    /// [`digest_hex`] digest; `raw_payload` is redacted and bounded before
    /// storage. Refused while disabled and while no epoch is open.
    pub fn record(
        &self,
        kind: RecordKind,
        outcome: RecordOutcome,
        content: &str,
        raw_payload: Option<&str>,
    ) -> LedgerResult<u64> {
        self.record_with_test(kind, outcome, content, raw_payload, false)
    }

    /// Appends one record tagged with the test-mode flag. The tag is additive:
    /// untagged records keep the exact old line shape, and records written
    /// before the tag existed parse as untagged.
    pub fn record_with_test(
        &self,
        kind: RecordKind,
        outcome: RecordOutcome,
        content: &str,
        raw_payload: Option<&str>,
        test: bool,
    ) -> LedgerResult<u64> {
        self.config.require_enabled()?;
        self.record_locked(&mut self.lock(), kind, outcome, content, raw_payload, test)
    }

    fn record_locked(
        &self,
        state: &mut LedgerState,
        kind: RecordKind,
        outcome: RecordOutcome,
        content: &str,
        raw_payload: Option<&str>,
        test: bool,
    ) -> LedgerResult<u64> {
        let epoch = state.epochs.last().ok_or(LedgerError::NoOpenEpoch)?.clone();
        // Hold the sidecar write lock across the whole re-seed→append window
        // (including any rotation): the seq counter is per-handle in-memory
        // state, so without the lock two writers that both re-seed before
        // either appends would draw the same seq and reuse it. The lock fails
        // loudly on a bounded wait, never falling back to an unlocked append.
        let _lock = self.acquire_write_lock()?;
        // Re-seed from the persisted tail before drawing a seq: a handle
        // opened before another writer appended would otherwise continue from
        // a stale counter and reuse a seq already on disk.
        self.resync_next_seq(state)?;
        let seq = state.next_seq;
        let next_seq = seq
            .checked_add(1)
            .ok_or_else(|| LedgerError::Storage("seq counter exhausted".to_string()))?;
        let record = LedgerRecord {
            seq,
            epoch: epoch.epoch,
            run_id: epoch.run_id.clone(),
            version: epoch.version.clone(),
            started_at_ms: epoch.started_at_ms,
            kind,
            outcome,
            content_digest: digest_hex(content),
            raw_payload: raw_payload.map(|payload| {
                let redacted = RedactionPolicy::new().redact(payload);
                truncate_utf8(&redacted, self.config.max_raw_payload_bytes)
            }),
            pruned: false,
            test,
        };
        // Advance the counter only once the record line is durably written:
        // a storage failure must not skip identifiers.
        self.append_line(state, &record_line_json(&record))?;
        state.next_seq = next_seq;
        state.records.push(record);
        // Incremental aggregate maintenance (T4): the record belongs to the
        // last-opened epoch, so the maintained aggregate for that epoch gains
        // one count per kind and outcome — byte-identical to what
        // build_aggregates computes over the same records.
        debug_assert_eq!(
            state.aggregates.last().map(|aggregate| aggregate.epoch),
            Some(epoch.epoch),
            "the maintained aggregates stay parallel to the open epochs"
        );
        if let Some(aggregate) = state.aggregates.last_mut() {
            *aggregate.counts_by_kind.entry(kind).or_insert(0) += 1;
            *aggregate.counts_by_outcome.entry(outcome).or_insert(0) += 1;
            aggregate.total += 1;
        }
        Ok(seq)
    }

    /// In-memory reader: the retained records, in append order — the handle's
    /// genuine rotated history ahead of the persisted disk rows.
    pub fn records(&self) -> Vec<LedgerRecord> {
        self.lock().records.clone()
    }

    /// In-memory reader: the opened epochs, in open order — the handle's
    /// rotated epoch history ahead of the persisted disk rows.
    pub fn epochs(&self) -> Vec<EpochMeta> {
        self.lock().epochs.clone()
    }

    /// Number of failed rotation attempts since construction (T7 hardening,
    /// R4): the sibling name reservation or the rename failed and the write
    /// still landed in the active file. In-memory state; a fresh ledger
    /// reports 0 and a successful rotation never increments it.
    pub fn rotation_failures(&self) -> u64 {
        self.lock().rotation_failures
    }

    /// Number of failed post-rename epoch-header re-emissions since
    /// construction (T8 item 3): the rotation succeeded but the fresh file
    /// could not carry the open epoch header, so the live file is not
    /// self-describing until the next rewrite. In-memory state; a fresh
    /// ledger reports 0 and a successful re-emit never increments it.
    pub fn epoch_reemit_failures(&self) -> u64 {
        self.lock().epoch_reemit_failures
    }

    /// The tombstone audit entries (T8 item 2), in append order: one entry
    /// per tombstoned seq, with the instant it was flipped.
    pub fn tombstone_audits(&self) -> Vec<TombstoneAudit> {
        self.lock().tombstone_audits.clone()
    }

    /// Per-epoch aggregates: counts by kind and outcome. Always available,
    /// including for epochs with zero records. O(1) in the record count
    /// (T4, S1/S2): the counters are maintained incrementally by
    /// `open_epoch_locked` and `record_locked`, so this returns the
    /// maintained state instead of rebuilding from every record on each
    /// call — byte-identical to [`aggregates_over`] over the same records.
    pub fn aggregates(&self) -> Vec<EpochAggregate> {
        self.lock().aggregates.clone()
    }

    /// Retention pruning: removes the raw payload field of every record with
    /// `seq < before_seq` and supersedes the file. Aggregates, epoch metadata
    /// and records themselves always survive; the pass is idempotent and
    /// skips only already-stripped records — a tombstoned record below the
    /// boundary keeps being stripped (the strip/tombstone skip-test split,
    /// `retention_strip_target`). The pass serializes with concurrent writers
    /// under the sidecar write lock and refreshes the persisted active state
    /// under it before rewriting, so a peer's append, tombstone or rotation
    /// is never lost to the rewrite (T4).
    pub fn prune_raw_payloads(&self, before_seq: u64) -> LedgerResult<PruneReport> {
        self.config.require_enabled()?;
        let mut state = self.lock();
        // Serialize with concurrent writers and maintenance passes: the same
        // sidecar write lock the append path takes, in the same order (the
        // in-process mutex first), held across the refresh→rewrite window so
        // a peer's append, tombstone or rotation can never interleave with
        // this rewrite and be lost to it.
        let _lock = self.acquire_write_lock()?;
        // Refresh the candidate from the persisted file under the lock: the
        // handle-local state may be stale (a peer appended, tombstoned or
        // rotated since the last read), and the rewrite supersedes the file
        // with the candidate — a stale candidate would lose the peer's state.
        let mut candidate = state.clone();
        self.refresh_from_disk(&mut candidate)?;
        let mut pruned = 0u64;
        for record in &mut candidate.records {
            if retention_strip_target(record, record.seq < before_seq) {
                record.raw_payload = None;
                record.pruned = true;
                pruned += 1;
            }
        }
        self.rewrite_file(&candidate)?;
        // Commit the refreshed, transformed state only once the rewrite
        // landed: a failed pass leaves the handle exactly as it was.
        *state = candidate;
        Ok(PruneReport {
            pruned,
            records: state.records.len() as u64,
            epochs: state.epochs.len() as u64,
        })
    }

    /// The seqs the tombstone filter would flip (S7 preview): live records
    /// matching any supplied filter, in append order. Reads only — nothing is
    /// written.
    pub fn tombstone_candidates(&self, filter: &TombstoneFilter) -> Vec<u64> {
        self.lock()
            .records
            .iter()
            .filter(|record| !record.pruned() && filter.matches(record))
            .map(LedgerRecord::seq)
            .collect()
    }

    /// Tombstone pass (S7): flips `pruned` on every live record matching the
    /// filter and supersedes the file atomically through the same rewrite the
    /// retention pass uses. No line is ever deleted, so seq and epoch
    /// integrity is preserved. Idempotent: records already pruned are never
    /// recounted, and a pass that flips nothing writes nothing. Every flip
    /// appends one `tombstone_audit` line (T8 item 2) recording the seq and
    /// the instant it flipped, so the irreversible pass leaves an audit
    /// trail of WHAT and WHEN. The pass serializes with concurrent writers
    /// under the sidecar write lock and refreshes the persisted active state
    /// under it before rewriting, so a peer's append, tombstone or rotation
    /// is never lost to the rewrite and a peer's flip is never recounted or
    /// resurrected (T4).
    pub fn tombstone(&self, filter: &TombstoneFilter) -> LedgerResult<TombstoneReport> {
        self.config.require_enabled()?;
        let mut state = self.lock();
        // Serialize with concurrent writers and maintenance passes: the same
        // sidecar write lock the append path takes, in the same order, held
        // across the refresh→rewrite window (T4).
        let _lock = self.acquire_write_lock()?;
        // Refresh under the lock: a peer's tombstone flip and audit entry
        // since the handle's last read are adopted, never overwritten.
        let mut candidate = state.clone();
        self.refresh_from_disk(&mut candidate)?;
        let mut tombstoned = 0u64;
        let audit_ms = now_epoch_ms();
        for record in &mut candidate.records {
            if retention_flip_target(record, filter.matches(record)) {
                record.pruned = true;
                tombstoned += 1;
                candidate.tombstone_audits.push(TombstoneAudit {
                    seq: record.seq,
                    tombstoned_at_ms: audit_ms,
                });
            }
        }
        if tombstoned > 0 {
            self.rewrite_file(&candidate)?;
        }
        // Commit the refreshed state only once any rewrite landed: a failed
        // pass leaves the handle exactly as it was.
        *state = candidate;
        // The maintained aggregates (T4) need no invalidation here: a
        // tombstone flip never changes a record's kind, outcome or epoch.
        Ok(TombstoneReport {
            tombstoned,
            records: state.records.len() as u64,
            epochs: state.epochs.len() as u64,
        })
    }

    /// Combined prune pass: strips the raw payloads of records below
    /// `before_seq` (the unchanged T1 behavior) AND tombstones the records
    /// matching the S7 filter, in ONE atomic rewrite. The filter matches
    /// against the payloads as they stand before the strip, so a query
    /// substring still matches a record the boundary would strip. The strip
    /// part skips only already-stripped records (a tombstoned record below
    /// the boundary is stripped too); the tombstone part skips already-
    /// flipped records. Every tombstone flip appends one `tombstone_audit`
    /// line (T8 item 2). The pass serializes with concurrent writers under
    /// the sidecar write lock and refreshes the persisted active state under
    /// it before rewriting, so a peer's append, tombstone or rotation is
    /// never lost to the rewrite (T4).
    pub fn prune_with_tombstones(
        &self,
        before_seq: u64,
        filter: &TombstoneFilter,
    ) -> LedgerResult<PruneTombstoneReport> {
        self.config.require_enabled()?;
        let mut state = self.lock();
        // Serialize with concurrent writers and maintenance passes: the same
        // sidecar write lock the append path takes, in the same order, held
        // across the refresh→rewrite window (T4).
        let _lock = self.acquire_write_lock()?;
        // Refresh under the lock: a peer's append, tombstone flip or rotation
        // since the handle's last read is adopted, never overwritten.
        let mut candidate = state.clone();
        self.refresh_from_disk(&mut candidate)?;
        let matched: Vec<bool> = candidate
            .records
            .iter()
            .map(|record| filter.matches(record))
            .collect();
        let mut pruned = 0u64;
        for record in &mut candidate.records {
            if retention_strip_target(record, record.seq < before_seq) {
                record.raw_payload = None;
                record.pruned = true;
                pruned += 1;
            }
        }
        let mut tombstoned = 0u64;
        let audit_ms = now_epoch_ms();
        for (record, matched) in candidate.records.iter_mut().zip(matched) {
            if retention_flip_target(record, matched) {
                record.pruned = true;
                tombstoned += 1;
                candidate.tombstone_audits.push(TombstoneAudit {
                    seq: record.seq,
                    tombstoned_at_ms: audit_ms,
                });
            }
        }
        if pruned > 0 || tombstoned > 0 {
            self.rewrite_file(&candidate)?;
        }
        // Commit the refreshed state only once any rewrite landed: a failed
        // pass leaves the handle exactly as it was.
        *state = candidate;
        // The maintained aggregates (T4) need no invalidation here: neither
        // the strip nor the flip changes a record's kind, outcome or epoch.
        Ok(PruneTombstoneReport {
            pruned,
            tombstoned,
            records: state.records.len() as u64,
            epochs: state.epochs.len() as u64,
        })
    }

    fn lock(&self) -> MutexGuard<'_, LedgerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn ledger_path(&self) -> LedgerResult<&Path> {
        self.config
            .ledger_path
            .as_deref()
            .ok_or_else(|| LedgerError::Storage("ledger_path is required but missing".to_string()))
    }

    /// Re-seeds [`LedgerState::next_seq`] from the persisted ledger: the
    /// highest record seq on disk plus one, never lowering the in-memory
    /// counter. Runs under the sidecar write lock (see
    /// [`UsageLedger::acquire_write_lock`]), so no other writer can append
    /// between the scan and the append that follows. The live file's last
    /// record is the high-water; when the live file carries no records (e.g.
    /// header-only right after an `open_epoch` rotation) the high-water lives
    /// in the retained rotated siblings, so those are consulted instead of
    /// seeding nothing and reusing a seq. Only the last record line of each
    /// file is parsed, never every record, and the scan is a bounded reverse
    /// block read: the common case reads only the trailing bytes it needs, so
    /// the lock's critical section stays short even on a large ledger.
    fn resync_next_seq(&self, state: &mut LedgerState) -> LedgerResult<()> {
        let path = self.ledger_path()?;
        let max_seq = match tail_record_seq(path)? {
            Some(seq) => Some(seq),
            None => rotated_history_max_seq(path)?,
        };
        if let Some(max_seq) = max_seq {
            let next = max_seq
                .checked_add(1)
                .ok_or_else(|| LedgerError::Storage("seq counter exhausted".to_string()))?;
            state.next_seq = state.next_seq.max(next);
        }
        Ok(())
    }

    /// Refreshes the handle-local state from the persisted ledger at the
    /// configured path. The retention passes call this under the sidecar
    /// write lock, before building the rewrite candidate: the handle-local
    /// state may be stale — a peer appended, tombstoned or rotated since the
    /// handle's last read — and the rewrite supersedes the file with the
    /// candidate, so a stale candidate would lose the peer's state.
    ///
    /// The complete ordered persisted snapshot is the authority for the disk
    /// rewrite: its record rows, epoch headers and audit lines are adopted
    /// verbatim — in disk order, with multiplicity — so legacy duplicate
    /// `seq` rows, unused and duplicate epoch headers and a peer's duplicate
    /// audit line all survive a rewrite intact, and the authoritative order
    /// never regresses into a low tail that could reuse a `seq`. A missing or
    /// externally emptied file therefore adopts the empty snapshot instead of
    /// resurrecting stale rows.
    ///
    /// The handle's full in-memory set is reconciled with the snapshot: the
    /// handle's rows the live file no longer carries — its genuine rotated
    /// history, in a dated sibling — are kept ahead of the adopted snapshot
    /// rows, so [`UsageLedger::records`] / [`UsageLedger::epochs`] stay
    /// complete and the retention transform still sees (and counts) them.
    /// [`Self::rotated_count`] records where the rotated history ends and the
    /// disk rows begin, and [`Self::disk_epochs`] keeps the snapshot's epoch
    /// headers verbatim, so a rewrite supersedes the live file with exactly the
    /// disk rows — never re-materializing rotated history, never collapsing a
    /// legacy duplicate row. The handle's OWN rotation boundary is never
    /// touched here and never inferred from a first-record seq (which is not
    /// one): rows a PEER rotated are simply absent from the snapshot and are
    /// never re-materialized. Counters re-seed from the persisted state (never
    /// lowering), consulting the retained siblings only for a header-only live
    /// file, and the maintained aggregates rebuild over the reconciled
    /// in-memory set. Every merge is a single linear pass. A malformed line is
    /// a loud [`LedgerError::Encoding`] error and the file is preserved: the
    /// pass never rewrites a file it cannot fully parse.
    fn refresh_from_disk(&self, state: &mut LedgerState) -> LedgerResult<()> {
        let path = self.ledger_path()?;
        let snapshot = read_ledger(path)?;

        // The retained rotated history high-water, consulted only when the
        // live file carries no records (a peer rotation moved them to a
        // sibling) so the counter re-seed never drops below the rotated tail.
        let rotated_max = if snapshot.records.is_empty() {
            rotated_history_max_seq(path)?
        } else {
            None
        };

        // Re-seed the counters from the persisted state, never lowering them.
        if let Some(max) = snapshot
            .records
            .iter()
            .map(|record| record.seq)
            .max()
            .or(rotated_max)
        {
            let next = max
                .checked_add(1)
                .ok_or_else(|| LedgerError::Storage("seq counter exhausted".to_string()))?;
            state.next_seq = state.next_seq.max(next);
        }
        if let Some(max) = snapshot.epochs.iter().map(|meta| meta.epoch).max() {
            let next = max
                .checked_add(1)
                .ok_or_else(|| LedgerError::Storage("epoch counter exhausted".to_string()))?;
            state.next_epoch = state.next_epoch.max(next);
        }

        // Records: reconcile the handle's full in-memory set with the snapshot.
        // The snapshot rows are the disk truth, adopted verbatim (disk order,
        // multiplicity). The handle's rows the live file no longer carries —
        // its genuine rotated history, in a dated sibling — are kept ahead of
        // them, so the in-memory view stays complete and the retention
        // transform still sees them. A missing or emptied file adopts the empty
        // snapshot, dropping stale rows instead of resurrecting them. The
        // handle's own rotation boundary is untouched.
        let snapshot_seqs: HashSet<u64> =
            snapshot.records.iter().map(|record| record.seq).collect();
        let rotated = state
            .records
            .iter()
            .filter(|record| !snapshot_seqs.contains(&record.seq))
            .cloned()
            .collect::<Vec<LedgerRecord>>();
        // The rotated history is the prefix of the reconciled set; the snapshot
        // rows follow it in disk order with multiplicity. `rotated_count` marks
        // the split so a rewrite supersedes the live file with exactly the disk
        // rows and never re-materializes the prefix (T4 blocker fix).
        let rotated_count = rotated.len();
        let mut records = rotated;
        records.extend(snapshot.records.iter().cloned());
        state.records = records;
        state.rotated_count = rotated_count;

        // Epochs: the same reconciliation by epoch id. The snapshot headers
        // are the disk truth (disk order, multiplicity — unused and duplicate
        // headers survive); the handle's headers the live file no longer
        // carries are kept ahead of them.
        let snapshot_epoch_ids: HashSet<u64> =
            snapshot.epochs.iter().map(|meta| meta.epoch).collect();
        let mut epochs = state
            .epochs
            .iter()
            .filter(|meta| !snapshot_epoch_ids.contains(&meta.epoch))
            .cloned()
            .collect::<Vec<EpochMeta>>();
        epochs.extend(snapshot.epochs.iter().cloned());
        state.epochs = epochs;
        // The snapshot's epoch headers are the disk rows a rewrite supersedes
        // the live file with verbatim when the handle has no rotation boundary
        // of its own — disk order, multiplicity, unused and duplicate headers
        // included (T4 blocker fix).
        state.disk_epochs = snapshot.epochs.clone();

        // Audits: the snapshot lines are the disk truth (disk order,
        // multiplicity — a peer's duplicate audit line survives). The handle's
        // own audit history the live file no longer carries (a rotation left
        // it in a sibling) is appended, so the rewrite re-emits the full
        // trail. Membership is by full row, never by seq alone, so a duplicate
        // is never collapsed. A lookup index over the snapshot rows answers
        // each membership in O(1) instead of a linear scan of the whole
        // snapshot per handle audit (R4-AUDIT-MERGE-QUADRATIC); the index is
        // never iterated for output — the snapshot rows keep their disk order
        // and multiplicity verbatim and only the handle-only rows are appended
        // after them, so identical duplicates and the handle-only suffix
        // survive exactly as a full-row scan would.
        let mut audits = snapshot.tombstone_audits;
        let snapshot_audit_rows: HashSet<TombstoneAudit> = audits.iter().cloned().collect();
        let handle_audits: Vec<TombstoneAudit> = state
            .tombstone_audits
            .iter()
            .filter(|audit| !snapshot_audit_rows.contains(audit))
            .cloned()
            .collect();
        audits.extend(handle_audits);
        state.tombstone_audits = audits;

        // The maintained aggregates rebuild over the reconciled in-memory set,
        // staying byte-identical to a fresh build over the same epochs and
        // records.
        state.aggregates = build_aggregates(&state.epochs, &state.records);
        Ok(())
    }

    /// Acquires the cross-process write lock for this ledger's path: a
    /// `BEGIN IMMEDIATE` on the dedicated sidecar with a bounded wait
    /// ([`WRITE_LOCK_BUSY_TIMEOUT_MS`]). The returned guard holds the lock
    /// until it is dropped, which commits the empty transaction and releases
    /// it. A writer that cannot take the lock within the bounded wait fails
    /// loudly with a typed [`LedgerError::Storage`] error — it never silently
    /// appends unlocked and risks reusing a seq.
    fn acquire_write_lock(&self) -> LedgerResult<WriteLock> {
        let sidecar = self.lock_sidecar_path()?;
        let conn = Connection::open(&sidecar)
            .map_err(|error| LedgerError::Storage(format!("{}: {error}", sidecar.display())))?;
        conn.busy_timeout(Duration::from_millis(WRITE_LOCK_BUSY_TIMEOUT_MS))
            .map_err(|error| LedgerError::Storage(format!("{}: {error}", sidecar.display())))?;
        conn.execute_batch("BEGIN IMMEDIATE").map_err(|error| {
            LedgerError::Storage(format!(
                "{}: could not take the ledger write lock within {WRITE_LOCK_BUSY_TIMEOUT_MS}ms: {error}",
                sidecar.display()
            ))
        })?;
        Ok(WriteLock { conn })
    }

    /// The dedicated lock sidecar for this ledger: a hidden
    /// `.<ledger-file-name>.lock` sibling in the ledger's directory. The
    /// leading dot keeps the name clear of every rotation-sibling scan (which
    /// match the `<ledger-file-name>.*` prefix), and the `.lock` extension
    /// keeps it clear of the `.jsonl` rotation-sibling pattern and the
    /// `.compact-*.json` archive pattern, so no scan ever mistakes the lock
    /// for ledger data.
    fn lock_sidecar_path(&self) -> LedgerResult<PathBuf> {
        let path = self.ledger_path()?;
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "ledger".to_owned());
        let sidecar = format!(".{name}.lock");
        Ok(match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(sidecar),
            _ => PathBuf::from(sidecar),
        })
    }

    fn append_line(&self, state: &mut LedgerState, value: &serde_json::Value) -> LedgerResult<()> {
        // Size-based rotation (the Python `_maybe_rotate` contract): a file at
        // or past DEFAULT_MAX_BYTES rotates on the next write. Rotation is
        // best-effort — a failed rotation never corrupts the active file and
        // the write still lands in it; the failure is counted on the ledger
        // state (T7 hardening, R4).
        if let Err(error) = self.maybe_rotate(state) {
            let _ = error;
        }
        let path = self.ledger_path()?;
        let line = encode_line(value)?;
        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
            .map_err(|error| LedgerError::Storage(format!("{}: {error}", path.display())))?;
        file.write_all(line.as_bytes())
            .map_err(|error| LedgerError::Storage(format!("{}: {error}", path.display())))
    }

    /// Rotates the live ledger file when it has reached [`DEFAULT_MAX_BYTES`]:
    /// renames it to a dated sibling `<path>.<UTCstamp>.jsonl` (a numeric
    /// suffix keeps a same-second rotation from ever overwriting a sibling,
    /// so no record is lost) and starts a fresh file carrying the same
    /// permissions and the open epoch header. Rename-then-create: a failed
    /// rotation leaves the active file untouched and is counted in
    /// `rotation_failures`.
    ///
    /// The sibling name is reserved with `create_new` (`O_EXCL`) before the
    /// rename lands on it: a sibling another process creates in the window
    /// can never be overwritten (POSIX rename overwrites); a reservation
    /// collision takes the next numeric suffix. The in-process mutex stays.
    fn maybe_rotate(&self, state: &mut LedgerState) -> LedgerResult<()> {
        let path = self.ledger_path()?;
        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                return Err(LedgerError::Storage(format!("{}: {error}", path.display())));
            }
        };
        if metadata.len() < DEFAULT_MAX_BYTES {
            return Ok(());
        }
        let stamp = utc_stamp(SystemTime::now());
        let permissions = metadata.permissions();
        let mut suffix: Option<u32> = None;
        let rotated = loop {
            let candidate = rotated_path(path, &stamp, suffix);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(_reserved) => break candidate,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    suffix = Some(suffix.map_or(2, |n| n + 1));
                }
                Err(error) => {
                    state.rotation_failures += 1;
                    return Err(LedgerError::Storage(format!(
                        "{}: {error}",
                        candidate.display()
                    )));
                }
            }
        };
        if let Err(error) = fs::rename(path, &rotated) {
            // The rename failed after the reservation: drop the reserved
            // empty file so a failed rotation leaves no stray sibling behind.
            let _ = fs::remove_file(&rotated);
            state.rotation_failures += 1;
            return Err(LedgerError::Storage(format!("{}: {error}", path.display())));
        }
        // The rotated prefix is now the sibling's own history: the boundary
        // marks the first record this handle writes after the rotation, so a
        // rewrite supersedes only the records at or after it and never
        // re-materializes the prefix (T7 hardening, R3/R4). The boundary is
        // the handle's own and real — never inferred from a first-record seq
        // (T4 blocker fix).
        state.rotation_boundary = Some(state.next_seq);
        // Start the fresh file with the same permissions, so a restricted
        // ledger never becomes world-readable through the rotation, and
        // re-emit the open epoch header so the live file is self-describing
        // and a reopen continues the epoch counter instead of colliding with
        // the sibling's epoch 0 (T7 hardening, R4). Both are best-effort:
        // the triggering append creates the fresh file and lands the record
        // either way. A failed re-emit is counted in `epoch_reemit_failures`
        // (T8 item 3) so the degraded state stays observable.
        Self::reemit_epoch_header(state, path, &permissions);
        Ok(())
    }

    /// Re-emits the open epoch header into the fresh post-rotation file
    /// (T7 hardening, R4): the live file stays self-describing and a reopen
    /// continues the epoch counter instead of colliding with the sibling's
    /// epoch 0. Best-effort — the triggering append creates the fresh file
    /// and lands the record either way — but every failure of the re-emit
    /// itself (the open or the write) is counted in `epoch_reemit_failures`
    /// (T8 item 3), so the degraded state (a live file that is not
    /// self-describing until the next rewrite) is observable instead of
    /// silent. The permission restore stays best-effort and uncounted: a
    /// header that landed with the wrong permissions is not a missing
    /// header.
    fn reemit_epoch_header(state: &mut LedgerState, path: &Path, permissions: &fs::Permissions) {
        let result = (|| -> LedgerResult<()> {
            let mut file = OpenOptions::new()
                .append(true)
                .create(true)
                .open(path)
                .map_err(|error| LedgerError::Storage(format!("{}: {error}", path.display())))?;
            let _ = file.set_permissions(permissions.clone());
            if let Some(meta) = state.epochs.last() {
                let line = encode_line(&epoch_line_json(meta))?;
                file.write_all(line.as_bytes()).map_err(|error| {
                    LedgerError::Storage(format!("{}: {error}", path.display()))
                })?;
            }
            Ok(())
        })();
        if result.is_err() {
            state.epoch_reemit_failures += 1;
        }
    }

    fn rewrite_file(&self, state: &LedgerState) -> LedgerResult<()> {
        let path = self.ledger_path()?;
        // The rewrite supersedes the live file with the persisted disk rows:
        // the records after the rotated-history prefix
        // (`records[rotated_count..]`), in disk order with multiplicity, so a
        // legacy duplicate `seq` row survives verbatim and rotated history —
        // this handle's own or a peer's, now in a dated sibling — is never
        // re-materialized (T4 blocker fix).
        let active: Vec<&LedgerRecord> = state.records.iter().skip(state.rotated_count).collect();
        // Epoch headers: past the handle's own (real) rotation boundary the
        // rewrite keeps the live file self-describing by writing the headers
        // the post-boundary records reference plus the open header — a stale
        // pre-rotation header whose records moved to the sibling is dropped.
        // Without the handle's own boundary the snapshot's headers are the disk
        // truth and are written verbatim — in disk order with multiplicity,
        // unused and duplicate headers included — never collapsed, reordered or
        // re-materialized (T4 blocker fix).
        let epochs: Vec<&EpochMeta> = if state.rotation_boundary.is_some() {
            let mut epochs: Vec<&EpochMeta> = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for record in &active {
                if seen.insert(record.epoch) {
                    if let Some(meta) = state.epochs.iter().find(|meta| meta.epoch == record.epoch)
                    {
                        epochs.push(meta);
                    }
                }
            }
            if let Some(last) = state.epochs.last() {
                if !seen.contains(&last.epoch) {
                    epochs.push(last);
                }
            }
            epochs
        } else {
            state.disk_epochs.iter().collect()
        };
        let mut lines: Vec<String> =
            Vec::with_capacity(epochs.len() + active.len() + state.tombstone_audits.len());
        for meta in epochs {
            lines.push(encode_line(&epoch_line_json(meta))?);
        }
        for record in active {
            lines.push(encode_line(&record_line_json(record))?);
        }
        // The audit history (T8 item 2) survives every rewrite: the audit
        // lines are re-emitted after the records, so a tombstone audit is
        // never lost to a later prune or rotation-aware rewrite.
        for audit in &state.tombstone_audits {
            lines.push(encode_line(&tombstone_audit_line_json(audit))?);
        }
        let mut scratch = path.as_os_str().to_os_string();
        scratch.push(".tmp");
        let scratch = PathBuf::from(scratch);
        // Preserve the existing ledger's permissions on the scratch file
        // before renaming: a restricted ledger must never become
        // world-readable through the rewrite.
        let preserved = match fs::metadata(path) {
            Ok(meta) => Some(meta.permissions()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(LedgerError::Storage(format!("{}: {error}", path.display())));
            }
        };
        fs::write(&scratch, lines.concat())
            .map_err(|error| LedgerError::Storage(format!("{}: {error}", scratch.display())))?;
        if let Some(permissions) = preserved {
            if let Err(error) = fs::set_permissions(&scratch, permissions) {
                let _ = fs::remove_file(&scratch);
                return Err(LedgerError::Storage(format!(
                    "{}: {error}",
                    scratch.display()
                )));
            }
        }
        if let Err(error) = fs::rename(&scratch, path) {
            let _ = fs::remove_file(&scratch);
            return Err(LedgerError::Storage(format!("{}: {error}", path.display())));
        }
        Ok(())
    }
}

/// Size of one reverse block of the bounded tail scan: the common case — the
/// last record line plus a few trailing lines — lands in a single block, so
/// the re-seed scan under the write lock reads O(block) trailing bytes instead
/// of the whole file.
const TAIL_CHUNK_BYTES: usize = 8 * 1024;

/// The seq of the last record line in the ledger at `path` — the highest seq
/// under serialized appends. The scan walks the lines back-to-front, parsing
/// each non-empty line until its top-level `type` is `record` (parsing rather
/// than a literal substring match, so any valid JSON spacing is accepted).
/// A missing file or a file with no record lines yields `None`; a malformed
/// line is a loud [`LedgerError::Encoding`] error, matching [`read_ledger`].
fn tail_record_seq(path: &Path) -> LedgerResult<Option<u64>> {
    match fs::File::open(path) {
        Ok(mut file) => tail_record_seq_reader(&mut file, path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(LedgerError::Storage(format!("{}: {error}", path.display()))),
    }
}

/// The bounded tail scan over an open handle: the fast reverse block scan, and
/// on any line it cannot settle the whole-file slow path, so the exact original
/// error line number survives.
fn tail_record_seq_reader<R: Read + Seek>(file: &mut R, path: &Path) -> LedgerResult<Option<u64>> {
    match tail_scan_chunked(file) {
        Ok(settled) => Ok(settled),
        Err(()) => tail_record_seq_whole_file(path),
    }
}

/// The streaming reverse scan: reads the file back-to-front in blocks of
/// [`TAIL_CHUNK_BYTES`], visiting each block's bytes exactly once and
/// accumulating the current line in reverse, so a line longer than a block —
/// or a long run of trailing metadata — costs linear time, never quadratic.
/// A line settles only when the newline to its left lands (or the scan reaches
/// the file start), so a block boundary may split a line — and a UTF-8
/// character inside it — without ever settling a partial line. `Err(())` marks
/// the slow path: a line the scan cannot settle (invalid UTF-8, malformed JSON,
/// a record without a seq) or an I/O anomaly, which the caller re-reads whole.
fn tail_scan_chunked<R: Read + Seek>(file: &mut R) -> Result<Option<u64>, ()> {
    let len = usize::try_from(file.seek(SeekFrom::End(0)).map_err(|_| ())?).map_err(|_| ())?;
    if len == 0 {
        return Ok(None);
    }
    let mut buf = vec![0u8; TAIL_CHUNK_BYTES];
    // The current line in reverse, reversed once when it settles.
    let mut line: Vec<u8> = Vec::new();
    // Exclusive end of the next block; the scan stops at 0 (the file start).
    let mut pos = len;
    // True for the first byte only: the file's trailing newline is not a line
    // (matches `str::lines`, which emits no final empty line).
    let mut at_end = true;
    while pos > 0 {
        let start = pos.saturating_sub(TAIL_CHUNK_BYTES);
        let block = &mut buf[..pos - start];
        file.seek(SeekFrom::Start(start as u64)).map_err(|_| ())?;
        read_chunk(file, block).map_err(|_| ())?;
        for &byte in block.iter().rev() {
            let first = at_end;
            at_end = false;
            if byte == b'\n' {
                if first && line.is_empty() {
                    continue;
                }
                // The line was accumulated in reverse; reverse it back to the
                // file's forward order (which recovers the original, valid
                // UTF-8 byte sequence) before settling it.
                line.reverse();
                if let Some(settled) = settle_line(&line)? {
                    return Ok(Some(settled));
                }
                line.clear();
            } else {
                line.push(byte);
            }
        }
        pos = start;
    }
    // The scan reached the file start: `line` holds the first line (reversed)
    // when the file does not end with a newline.
    if !line.is_empty() {
        line.reverse();
        if let Some(settled) = settle_line(&line)? {
            return Ok(Some(settled));
        }
    }
    Ok(None)
}

/// Settles one complete line (in the file's forward order): `Ok(Some(seq))`
/// for a record carrying a seq, `Ok(None)` for an empty or non-record line,
/// `Err(())` when the line cannot be settled — the caller routes that to the
/// slow path.
fn settle_line(line: &[u8]) -> Result<Option<u64>, ()> {
    let line = std::str::from_utf8(line).map_err(|_| ())?;
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }
    let value: serde_json::Value = serde_json::from_str(line).map_err(|_| ())?;
    if value.get("type").and_then(|field| field.as_str()) == Some("record") {
        return value
            .get("seq")
            .and_then(|field| field.as_u64())
            .map(Some)
            .ok_or(());
    }
    Ok(None)
}

/// Fills `buf` from `reader`, tolerating short reads; an unexpected EOF is an
/// error the caller routes to the slow path.
fn read_chunk<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<()> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..])? {
            0 => break,
            read => filled += read,
        }
    }
    if filled < buf.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "tail scan: unexpected end of file",
        ));
    }
    Ok(())
}

/// The whole-file slow path: the original read-to-string scan, kept verbatim so
/// any line the bounded scan cannot settle still reports the exact original
/// error line number.
fn tail_record_seq_whole_file(path: &Path) -> LedgerResult<Option<u64>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(LedgerError::Storage(format!("{}: {error}", path.display())));
        }
    };
    let total = text.lines().count();
    for (offset, line) in text.lines().rev().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let number = total - offset;
        let value: serde_json::Value = serde_json::from_str(line)
            .map_err(|error| LedgerError::Encoding(format!("line {number}: {error}")))?;
        if value.get("type").and_then(|field| field.as_str()) == Some("record") {
            let seq = value
                .get("seq")
                .and_then(|field| field.as_u64())
                .ok_or_else(|| {
                    LedgerError::Encoding(format!("line {number} carries no record seq"))
                })?;
            return Ok(Some(seq));
        }
    }
    Ok(None)
}

/// The highest record seq across the ledger's retained rotated siblings
/// (`<file>.<stamp>.jsonl` and `<file>.<stamp>.<n>.jsonl`). Consulted only
/// when the live file carries no records — e.g. right after an `open_epoch`
/// rotation left it header-only — so a stale peer or a reopen recovers the
/// high-water from the rotated history instead of seeding nothing and reusing
/// a seq. Siblings are append-only and rotation runs under the write lock, so
/// reading them here is race-free. A missing directory or no siblings yields
/// `None`.
fn rotated_history_max_seq(path: &Path) -> LedgerResult<Option<u64>> {
    let Some(dir) = path.parent() else {
        return Ok(None);
    };
    let Some(file_name) = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
    else {
        return Ok(None);
    };
    let prefix = format!("{file_name}.");
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(LedgerError::Storage(format!("{}: {error}", dir.display())));
        }
    };
    let mut max_seq: Option<u64> = None;
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_rotated_sibling(&name, &prefix) {
            continue;
        }
        if let Some(seq) = tail_record_seq(&entry.path())? {
            max_seq = Some(max_seq.map_or(seq, |current| current.max(seq)));
        }
    }
    Ok(max_seq)
}

/// Whether `name` is a dated rotation sibling of the ledger file: the
/// `<file>.<stamp>.jsonl` or `<file>.<stamp>.<n>.jsonl` shape with a valid
/// `YYYYMMDDTHHMMSSZ` stamp. The hidden lock sidecar, compact archives and
/// the ledger itself never match.
fn is_rotated_sibling(name: &str, prefix: &str) -> bool {
    let Some(rest) = name.strip_prefix(prefix) else {
        return false;
    };
    let Some(rest) = rest.strip_suffix(".jsonl") else {
        return false;
    };
    let (stamp, suffix) = match rest.split_once('.') {
        Some((stamp, suffix)) => (stamp, Some(suffix)),
        None => (rest, None),
    };
    if !is_utc_stamp(stamp) {
        return false;
    }
    match suffix {
        Some(suffix) => !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit()),
        None => true,
    }
}

/// Whether `stamp` has the rotation stamp shape `YYYYMMDDTHHMMSSZ`.
fn is_utc_stamp(stamp: &str) -> bool {
    let bytes = stamp.as_bytes();
    bytes.len() == 16
        && bytes[8] == b'T'
        && bytes[15] == b'Z'
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            0..=7 | 9..=14 => byte.is_ascii_digit(),
            _ => true,
        })
}

/// The dated sibling name `<path>.<stamp>.jsonl`, optionally carrying a
/// numeric suffix `<path>.<stamp>.<n>.jsonl` for a same-second rotation.
fn rotated_path(path: &Path, stamp: &str, suffix: Option<u32>) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ledger".to_owned());
    let sibling = match suffix {
        None => format!("{name}.{stamp}.jsonl"),
        Some(suffix) => format!("{name}.{stamp}.{suffix}.jsonl"),
    };
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(sibling),
        _ => PathBuf::from(sibling),
    }
}

/// The UTC stamp `YYYYMMDDTHHMMSSZ` of `moment` (the Python rotation stamp):
/// the calendar math lives in the shared [`crate::dates`] module (T8 item 9).
fn utc_stamp(moment: SystemTime) -> String {
    let secs = moment
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    crate::dates::utc_stamp_secs(secs as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scratch directory guard (T9, R3-REEMIT-TEST-LEAK): removes the
    /// directory on drop, so cleanup runs on every path — a failing
    /// assertion never leaks the scratch.
    struct ScratchDir(std::path::PathBuf);

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A fresh per-test scratch directory outside the worktree, removed on drop.
    fn scratch_dir(label: &str) -> ScratchDir {
        let dir = ScratchDir(std::env::temp_dir().join(format!(
            "rhizoma-ledger-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("the clock is after the epoch")
                .as_nanos()
        )));
        fs::create_dir_all(&dir.0).expect("the scratch directory must be creatable");
        dir
    }

    /// T8 item 3: the post-rename epoch-header re-emit is best-effort, but
    /// every failure of the re-emit itself is counted in
    /// `epoch_reemit_failures` so the degraded state is observable. A path
    /// that cannot be opened (a directory) forces the failure without any
    /// OS-level trickery; the same helper on a real path re-emits the header
    /// and never increments. Limitation: the increment path is pinned here
    /// at the helper level — an end-to-end rotation whose re-emit fails
    /// cannot be forced without OS-level fault injection, because a failed
    /// rename (the only other reachable failure) aborts before the re-emit.
    #[test]
    #[cfg(unix)]
    fn a_failed_epoch_header_reemit_counts_the_failure() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch_dir("reemit");
        let mut state = LedgerState::default();
        state.epochs.push(EpochMeta {
            epoch: 0,
            run_id: "run-a".to_owned(),
            version: "1.0.0".to_owned(),
            started_at_ms: 1_000,
        });
        let permissions = fs::Permissions::from_mode(0o644);

        // A directory cannot be opened for append: the re-emit fails and
        // the counter increments.
        UsageLedger::reemit_epoch_header(&mut state, &dir.0, &permissions);
        assert_eq!(
            state.epoch_reemit_failures, 1,
            "a failed re-emit must increment the counter"
        );

        // A real path re-emits the open epoch header and never increments.
        let path = dir.0.join("ledger.jsonl");
        UsageLedger::reemit_epoch_header(&mut state, &path, &permissions);
        assert_eq!(
            state.epoch_reemit_failures, 1,
            "a successful re-emit must never increment the counter"
        );
        let text = fs::read_to_string(&path).expect("the fresh file must exist");
        assert!(
            text.contains("\"type\":\"epoch\"") && text.contains("run-a"),
            "the open epoch header was re-emitted: {text}"
        );
        // The ScratchDir guard removes the directory on drop, on every path.
    }

    /// A `File` wrapper counting the bytes read through it: the instrumented
    /// probe behind the bounded-tail-read pin.
    struct CountingFile {
        file: fs::File,
        bytes_read: u64,
    }

    impl CountingFile {
        fn new(file: fs::File) -> Self {
            Self {
                file,
                bytes_read: 0,
            }
        }
    }

    impl Read for CountingFile {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let read = self.file.read(buf)?;
            self.bytes_read += read as u64;
            Ok(read)
        }
    }

    impl Seek for CountingFile {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.file.seek(pos)
        }
    }

    /// The tail scan reads only the trailing bytes it needs: an instrumented
    /// probe measures the actual read cost on a ledger far larger than one
    /// block. It calls the fast scan directly, so a hidden whole-file fallback
    /// cannot mask an unbounded read.
    #[test]
    fn the_tail_scan_reads_only_the_trailing_bytes_it_needs() {
        let dir = scratch_dir("tail-cost");
        let path = dir.0.join("ledger.jsonl");
        // Synthetic ledger: one epoch header plus 4000 records (~0.9 MiB) —
        // far past a single block, so a whole-file read is unmissable.
        let mut text = String::from(
            "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000}\n",
        );
        for seq in 0..4000u64 {
            text.push_str(&format!(
                "{{\"type\":\"record\",\"seq\":{seq},\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000,\"kind\":\"query\",\"outcome\":\"ok\",\"content_digest\":\"{}\",\"raw_payload\":null,\"pruned\":false}}\n",
                "0123456789abcdef".repeat(4)
            ));
        }
        fs::write(&path, &text).expect("the synthetic ledger must be writable");
        let file_size = text.len() as u64;

        let mut counting = CountingFile::new(fs::File::open(&path).expect("the ledger must open"));
        let settled = tail_scan_chunked(&mut counting).expect("the fast scan must settle");
        assert_eq!(settled, Some(3999), "the scan settles the last record seq");
        assert!(
            counting.bytes_read <= 2 * TAIL_CHUNK_BYTES as u64,
            "the bounded tail scan must read at most two blocks, read {} of {file_size} bytes",
            counting.bytes_read
        );
    }

    /// A block boundary may split a UTF-8 character inside a line. The probe
    /// tunes a padding field so a boundary lands strictly inside a 3-byte
    /// character of a non-final record line; the fast scan must still settle it.
    #[test]
    fn the_tail_scan_settles_a_utf8_character_split_by_a_chunk_boundary() {
        let dir = scratch_dir("tail-utf8");
        let path = dir.0.join("ledger.jsonl");
        // A run of 3-byte characters as the record payload: longer than any
        // block, so a block boundary inside the line splits the run.
        let payload = "日".repeat(30_000);
        let record = format!(
            "{{\"type\":\"record\",\"seq\":1,\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000,\"kind\":\"query\",\"outcome\":\"ok\",\"content_digest\":\"{}\",\"raw_payload\":\"{payload}\",\"pruned\":false}}",
            "0123456789abcdef".repeat(4)
        );
        let epoch = "{\"type\":\"epoch\",\"epoch\":0,\"run_id\":\"run-a\",\"version\":\"1.0.0\",\"started_at_ms\":1000}";
        // The audit is the final line (no trailing newline) and a non-record;
        // its `pad` field tunes the boundary phase without moving the payload.
        let mut pad = String::new();
        loop {
            let audit = format!(
                "{{\"type\":\"tombstone_audit\",\"seq\":1,\"tombstoned_at_ms\":5,\"pad\":\"{pad}\"}}"
            );
            let text = format!("{epoch}\n{record}\n{audit}");
            let len = text.len();
            let payload_start = text.find(&payload).expect("the payload is present");
            let boundary = len - TAIL_CHUNK_BYTES;
            // The boundary must fall strictly inside the payload run, and the
            // phase must put it strictly inside a 3-byte character.
            assert!(
                boundary > payload_start && boundary < payload_start + payload.len(),
                "the chunk boundary must land inside the payload run"
            );
            let phase = (boundary - payload_start) % 3;
            if phase == 1 || phase == 2 {
                fs::write(&path, &text).expect("the synthetic ledger must be writable");
                let mut counting =
                    CountingFile::new(fs::File::open(&path).expect("the ledger must open"));
                let settled = tail_scan_chunked(&mut counting).expect("the fast scan must settle");
                assert_eq!(
                    settled,
                    Some(1),
                    "the scan settles the record across the split character"
                );
                return;
            }
            pad.push('a');
        }
    }

    /// T4 (S1/S2): the maintained aggregates stay byte-identical to a fresh
    /// `build_aggregates` over the same epochs and records — the internal
    /// invariant behind the O(1) [`UsageLedger::aggregates`]. The public
    /// parity pin (against `aggregates_over`) lives in
    /// `tests/big_o_pins.rs`.
    #[test]
    fn the_maintained_aggregates_stay_identical_to_a_fresh_build() {
        let dir = scratch_dir("aggregates");
        let path = dir.0.join("ledger.jsonl");
        let ledger = UsageLedger::new(LedgerConfig::new(&path).with_enabled(true))
            .expect("an enabled ledger with a path must construct");
        ledger.open_epoch("run-a", "1.0.0", 1_000).unwrap();
        ledger
            .record(RecordKind::Query, RecordOutcome::Ok, "q1", None)
            .unwrap();
        ledger
            .record(RecordKind::Ingest, RecordOutcome::Error, "i1", None)
            .unwrap();
        ledger.open_epoch("run-b", "1.1.0", 2_000).unwrap();
        ledger
            .record(RecordKind::System, RecordOutcome::Abstain, "s1", None)
            .unwrap();
        let state = ledger.lock();
        assert_eq!(
            state.aggregates,
            build_aggregates(&state.epochs, &state.records),
            "the maintained aggregates must stay byte-identical to a fresh build"
        );
    }
}
