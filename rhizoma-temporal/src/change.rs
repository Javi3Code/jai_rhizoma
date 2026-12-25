//! Succession vs contradiction vs correction classification (ADR-005).
//!
//! The rules are pure, total and deterministic, and reuse the domain
//! [`ConflictVerdict`] vocabulary:
//!
//! | Condition | [`ConflictVerdict`] | [`ChangeClass`] |
//! | --- | --- | --- |
//! | same asserted value | `Duplicate` | `Succession` |
//! | different values, event times provably disjoint | `TemporalChange` | `Succession` |
//! | different values, overlapping/unknown event time, overlapping record validity | `Contradiction` | `Contradiction` |
//! | different values, overlapping/unknown event time, ordered record validity, event time ended before the new record time | `Unknown` resolved as a late correction | `Correction` |
//! | different values, overlapping/unknown event time, ordered record validity, event time still current/future | `Unknown` resolved as temporal evolution | `Succession` |
//!
//! Missing event time cannot prove disjointness, so it is treated as
//! overlapping; the record-time ordering then decides between evolution and a
//! late correction. Record validity is the half-open window
//! `[record_time, invalidated_at)`.

use rhizoma_domain::{BiTemporal, ConflictVerdict};
use serde::{Deserialize, Serialize};

use crate::validity::TemporalVersion;

/// How a new version relates to the previous version of the same fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeClass {
    /// Temporal evolution: the fact changed over time (or the value is
    /// unchanged, so no incompatible claim exists).
    Succession,
    /// Incompatible claims about the same event time whose record validity
    /// windows overlap.
    Contradiction,
    /// A late correction of a past event: the new version supersedes the old
    /// one after the old version closed, and the corrected event time had
    /// already ended before the correction was recorded.
    Correction,
}

impl ChangeClass {
    /// Every change class.
    pub const ALL: [ChangeClass; 3] = [
        ChangeClass::Succession,
        ChangeClass::Contradiction,
        ChangeClass::Correction,
    ];

    /// Closed serialized name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Succession => "succession",
            Self::Contradiction => "contradiction",
            Self::Correction => "correction",
        }
    }

    /// Domain conflict verdict this class corresponds to.
    ///
    /// A correction resolves a past event by superseding its version, so it is
    /// a `TemporalChange`, not a concurrent contradiction.
    pub fn conflict_verdict(self) -> ConflictVerdict {
        match self {
            Self::Succession | Self::Correction => ConflictVerdict::TemporalChange,
            Self::Contradiction => ConflictVerdict::Contradiction,
        }
    }
}

fn event_time_overlaps(previous: &TemporalVersion, next: &TemporalVersion) -> bool {
    match (
        &previous.temporal.event_time,
        &next.temporal.event_time,
    ) {
        (Some(a), Some(b)) => a.overlaps(b),
        // Unknown event time cannot prove disjointness.
        _ => true,
    }
}

fn record_windows_overlap(previous: &TemporalVersion, next: &TemporalVersion) -> bool {
    let previous_start = previous.temporal.record_time.millis();
    let previous_end = previous
        .temporal
        .invalidated_at
        .map_or(i64::MAX, |at| at.millis());
    let next_start = next.temporal.record_time.millis();
    let next_end = next
        .temporal
        .invalidated_at
        .map_or(i64::MAX, |at| at.millis());
    previous_start < next_end && next_start < previous_end
}

fn event_time_is_in_past(temporal: &BiTemporal) -> bool {
    let recorded_at = temporal.record_time.millis();
    match temporal.event_time {
        None => false,
        Some(event_time) => match (event_time.start, event_time.end) {
            (Some(start), Some(end)) if start == end => start.millis() < recorded_at,
            (_, Some(end)) => end.millis() <= recorded_at,
            // An open-ended or unbounded event time has not finished.
            _ => false,
        },
    }
}

/// Classifies the change from `previous` to `next`.
///
/// Pure and total: never panics, never reads a clock. See the module table for
/// the documented rules.
pub fn classify_change(previous: &TemporalVersion, next: &TemporalVersion) -> ChangeClass {
    let verdict = if previous.value == next.value {
        ConflictVerdict::Duplicate
    } else if !event_time_overlaps(previous, next) {
        ConflictVerdict::TemporalChange
    } else if record_windows_overlap(previous, next) {
        ConflictVerdict::Contradiction
    } else {
        ConflictVerdict::Unknown
    };

    match verdict {
        ConflictVerdict::Duplicate | ConflictVerdict::Complementary => ChangeClass::Succession,
        ConflictVerdict::TemporalChange => ChangeClass::Succession,
        ConflictVerdict::Contradiction => ChangeClass::Contradiction,
        ConflictVerdict::Unknown => {
            if event_time_is_in_past(&next.temporal) {
                ChangeClass::Correction
            } else {
                ChangeClass::Succession
            }
        }
    }
}
