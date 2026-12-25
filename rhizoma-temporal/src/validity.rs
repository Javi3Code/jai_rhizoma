//! Validity algebra (ADR-005): event-time windows and record-time as-of
//! reconstruction over append-only version histories.
//!
//! Every function here is pure and total: it never reads a clock, performs I/O
//! or spawns threads (ADR-003 rule 3). Event-time windows are half-open
//! `[start, end)` with points (`start == end`) containing only their instant;
//! record-time validity is half-open `[record_time, invalidated_at)`.

use rhizoma_domain::{BiTemporal, TimeRange, Timestamp};
use serde::{Deserialize, Serialize};

/// One version row of a record's append-only history (ADR-005).
///
/// `temporal` carries the two independent axes: event time (world time) and
/// record time (knowledge time). `value` is the state/claim this version
/// asserts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalVersion {
    /// Monotonic per-record version number.
    pub version_no: u32,
    /// State or claim asserted by this version.
    pub value: String,
    /// Bi-temporal state of the version.
    pub temporal: BiTemporal,
}

impl TemporalVersion {
    /// Builds a version from its number, asserted value and bi-temporal state.
    pub fn new(version_no: u32, value: impl Into<String>, temporal: BiTemporal) -> Self {
        Self {
            version_no,
            value: value.into(),
            temporal,
        }
    }

    /// The instant this version was recorded (record time).
    pub fn record_time(&self) -> Timestamp {
        self.temporal.record_time
    }

    /// True when this version was the known state at `query_ms`: recorded at or
    /// before the query and not yet invalidated at it (half-open record window).
    ///
    /// Compares raw millisecond instants so the function stays total for any
    /// `i64` query, including values outside [`Timestamp`]'s accepted range.
    pub fn is_valid_at_millis(&self, query_ms: i64) -> bool {
        self.temporal.record_time.millis() <= query_ms
            && self
                .temporal
                .invalidated_at
                .is_none_or(|invalidated_at| query_ms < invalidated_at.millis())
    }
}

/// Which axis an as-of query is posed on (ADR-005).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AsOf {
    /// What was true in the world at `at` (event time).
    World {
        /// World-time instant.
        at: Timestamp,
    },
    /// What Rhizoma knew at `at` (record time).
    Known {
        /// Record-time instant.
        at: Timestamp,
    },
    /// What Rhizoma knew at `known_at` about the world at `world_at`.
    KnownWithWorld {
        /// Record-time instant.
        known_at: Timestamp,
        /// World-time instant.
        world_at: Timestamp,
    },
}

/// Event-time membership over half-open windows and points.
pub fn contains(range: &TimeRange, at: Timestamp) -> bool {
    range.contains(at)
}

/// Symmetric event-time overlap over half-open windows and points.
pub fn overlaps(a: &TimeRange, b: &TimeRange) -> bool {
    a.overlaps(b)
}

/// Record-time validity: was this bi-temporal state the known state at `at`?
///
/// Half-open: `record_time <= at < invalidated_at` (an open version has no
/// upper bound).
pub fn valid_at(temporal: &BiTemporal, at: Timestamp) -> bool {
    temporal.is_valid_at(at)
}

/// World-time validity: does the version's event-time window contain `at`?
///
/// A version without an event time is never valid on the world axis.
pub fn world_valid_at(temporal: &BiTemporal, at: Timestamp) -> bool {
    temporal
        .event_time
        .is_some_and(|event_time| event_time.contains(at))
}

/// Reconstructs the version known at record time `query_ms`.
///
/// Selection rules, deterministic and independent of input order:
/// 1. A version is a candidate when its half-open record window contains the
///    query: `record_time <= query_ms < invalidated_at` (or it is open).
/// 2. Among candidates the greatest `(record_time, version_no, value)` wins, so
///    a later-recorded version supersedes an earlier one and a version number
///    breaks ties for versions recorded at the same instant.
/// 3. No candidate means a no-data period: `None`.
pub fn as_of_reconstruct(
    versions: &[TemporalVersion],
    query_ms: i64,
) -> Option<&TemporalVersion> {
    versions
        .iter()
        .filter(|version| version.is_valid_at_millis(query_ms))
        .max_by(|a, b| {
            (
                a.temporal.record_time.millis(),
                a.version_no,
                a.value.as_str(),
            )
                .cmp(&(
                    b.temporal.record_time.millis(),
                    b.version_no,
                    b.value.as_str(),
                ))
        })
}

/// Orders a record's versions into its succession chain by record time.
///
/// Ascending `(record_time, version_no, value)` order; the input slice is not
/// mutated and every input version appears exactly once. Deterministic and
/// independent of input order.
pub fn succession_chain(versions: &[TemporalVersion]) -> Vec<&TemporalVersion> {
    let mut chain: Vec<&TemporalVersion> = versions.iter().collect();
    chain.sort_by(|a, b| {
        (
            a.temporal.record_time.millis(),
            a.version_no,
            a.value.as_str(),
        )
            .cmp(&(
                b.temporal.record_time.millis(),
                b.version_no,
                b.value.as_str(),
            ))
    });
    chain
}
