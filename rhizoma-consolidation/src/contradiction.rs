//! Contradiction detection workflow (6.2).
//!
//! Two deterministic layers are composed:
//!
//! 1. **Lexical rules** — [`rhizoma_intelligence::classify_texts`] reads the two
//!    claim texts into the closed `ConflictVerdict` vocabulary with its `C1`..`C5`
//!    rule id (negation/exclusive quantifier → contradiction, change marker →
//!    temporal change, different subject/slot → complementary, same value →
//!    duplicate, otherwise unknown).
//! 2. **Bi-temporal windows** — the `rhizoma-temporal::classify_change` rules
//!    (event-time overlap first, then record-window overlap, then the late
//!    correction condition). `rhizoma-temporal` is **not** an allowed dependency
//!    of this crate (ADR-003), so [`classify_temporal_change`] implements the same
//!    contract here: differing values with provably disjoint event time are a
//!    succession; overlapping event time with overlapping record windows is a
//!    contradiction; overlapping event time with ordered windows and a past event
//!    is a late correction. Missing event time cannot prove disjointness.
//!
//! The composed verdict uses the closed vocabulary `succession` /
//! `contradiction` / `consistent` / `unknown`:
//!
//! | Lexical (`rule_id`) | Bi-temporal reading | Verdict | Confidence |
//! | --- | --- | --- | --- |
//! | equal tokens / `C4` duplicate | any | `consistent` | `1.00` |
//! | `C3` complementary | any | `consistent` | `0.75` |
//! | `C2` change marker | any | `succession` | `1.00` |
//! | `C1` contradiction | disjoint event time | `succession` | `1.00` |
//! | `C1` contradiction | overlapping record windows | `contradiction` | `1.00` |
//! | `C1` contradiction | ordered windows, past event (correction) | `succession` | `0.90` |
//! | `C1` contradiction | ordered windows, current event | `succession` | `0.75` |
//! | `C5` unknown | disjoint event time | `succession` | `0.50` |
//! | `C5` unknown | ordered windows, past event (correction) | `succession` | `0.50` |
//! | `C5` unknown | overlapping windows | `unknown` | `0.00` |
//!
//! Rules compose conservatively: a claim pair with no decisive lexical evidence
//! and overlapping windows stays `unknown` — never `contradiction` — because a
//! false positive demotes the right memory. `unknown` never discards a candidate
//! and never writes anything; both sources survive in every verdict, recorded in
//! the typed [`ContradictionRecord`] with its window evidence and a deterministic
//! confidence (never inferred from a missing provider).

use rhizoma_domain::{BiTemporal, ConflictVerdict, MemoryId, MemoryRecord, MemoryStatus, SourceRef, Timestamp};
use rhizoma_intelligence::RuleId;
use serde::{Deserialize, Serialize};

use crate::error::ConsolidationResult;
use crate::policy::ConsolidationPolicy;

/// The closed contradiction verdict vocabulary (ADR §6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Temporal evolution or late correction: the earlier claim closed before
    /// the later one was recorded (or the values are equal).
    Succession,
    /// Incompatible claims whose validity windows overlap.
    Contradiction,
    /// Compatible claims (same value or different predicate).
    Consistent,
    /// Not enough evidence to decide; nothing may be written.
    Unknown,
}

impl Verdict {
    /// Every verdict, in vocabulary order.
    pub const ALL: [Verdict; 4] = [
        Verdict::Succession,
        Verdict::Contradiction,
        Verdict::Consistent,
        Verdict::Unknown,
    ];

    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Succession => "succession",
            Self::Contradiction => "contradiction",
            Self::Consistent => "consistent",
            Self::Unknown => "unknown",
        }
    }

    /// Whether the verdict may bind state (record a contradiction row or close
    /// an earlier version).
    #[must_use]
    pub const fn is_binding(self) -> bool {
        matches!(self, Self::Contradiction | Self::Succession)
    }

    /// The domain conflict verdict this verdict corresponds to.
    #[must_use]
    pub const fn conflict_verdict(self) -> ConflictVerdict {
        match self {
            Self::Succession => ConflictVerdict::TemporalChange,
            Self::Contradiction => ConflictVerdict::Contradiction,
            Self::Consistent => ConflictVerdict::Complementary,
            Self::Unknown => ConflictVerdict::Unknown,
        }
    }
}

/// The bi-temporal reading of a pair (mirrors `rhizoma_temporal::ChangeClass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalClass {
    /// Temporal evolution (or equal values, so no incompatible claim exists).
    Succession,
    /// Incompatible claims over overlapping record windows.
    Contradiction,
    /// A late correction of a past event.
    Correction,
}

impl TemporalClass {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Succession => "succession",
            Self::Contradiction => "contradiction",
            Self::Correction => "correction",
        }
    }
}

/// One side of a classified pair: id, content and bi-temporal state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimSnapshot {
    /// Record id.
    pub id: MemoryId,
    /// Claim text as recorded.
    pub content: String,
    /// Record provenance source.
    pub source: SourceRef,
    /// Bi-temporal state of the version.
    pub bi_temporal: BiTemporal,
}

/// The window evidence behind a verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowEvidence {
    /// Earlier version's bi-temporal state.
    pub earlier: BiTemporal,
    /// Later version's bi-temporal state.
    pub later: BiTemporal,
    /// Whether the event-time windows overlap (unknown time counts as overlapping).
    pub event_time_overlaps: bool,
    /// Whether the record-validity windows overlap.
    pub record_windows_overlap: bool,
    /// Whether the later version's event time had already ended when it was recorded.
    pub event_time_ended_before_record: bool,
}

/// The typed contradiction record: verdict, rule, confidence, evidence, both
/// sources and both windows. Both sources are kept; nothing is overwritten.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContradictionRecord {
    /// Deterministic case id, `case:<earlier>-><later>`.
    pub case_id: String,
    /// Earlier claim snapshot.
    pub earlier: ClaimSnapshot,
    /// Later claim snapshot.
    pub later: ClaimSnapshot,
    /// Composed closed verdict.
    pub verdict: Verdict,
    /// Bi-temporal reading that was composed with the lexical rule.
    pub temporal_class: TemporalClass,
    /// Lexical rule that fired (`C1`..`C5`).
    pub rule_id: RuleId,
    /// Deterministic confidence in `[0, 1]` from the documented table.
    pub confidence: f64,
    /// Closed justification string naming why the verdict was reached.
    pub justification: String,
    /// Window evidence the decision used.
    pub windows: WindowEvidence,
    /// Injected instant the verdict was recorded at.
    pub recorded_at: Timestamp,
}

/// One detection case: the record plus whether it binds state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContradictionCase {
    /// The typed record.
    pub record: ContradictionRecord,
    /// Whether the case may bind state (verdict binding and confidence at or
    /// above the policy floor).
    pub binding: bool,
}

fn event_time_overlaps(earlier: &BiTemporal, later: &BiTemporal) -> bool {
    match (&earlier.event_time, &later.event_time) {
        (Some(a), Some(b)) => a.overlaps(b),
        // Unknown event time cannot prove disjointness.
        _ => true,
    }
}

fn record_windows_overlap(earlier: &BiTemporal, later: &BiTemporal) -> bool {
    let earlier_start = earlier.record_time.millis();
    let earlier_end = earlier.invalidated_at.map_or(i64::MAX, |at| at.millis());
    let later_start = later.record_time.millis();
    let later_end = later.invalidated_at.map_or(i64::MAX, |at| at.millis());
    earlier_start < later_end && later_start < earlier_end
}

fn event_time_is_in_past(temporal: &BiTemporal) -> bool {
    let recorded_at = temporal.record_time.millis();
    match temporal.event_time {
        None => false,
        Some(range) => match (range.start, range.end) {
            (Some(start), Some(end)) if start == end => start.millis() < recorded_at,
            (_, Some(end)) => end.millis() <= recorded_at,
            // An open-ended or unbounded event time has not finished.
            _ => false,
        },
    }
}

/// The bi-temporal change class of `later` relative to `earlier`.
///
/// Mirrors `rhizoma_temporal::classify_change` (ADR §6.3 table) without the
/// forbidden dependency edge. Pure and total.
#[must_use]
pub fn classify_temporal_change(
    earlier: &BiTemporal,
    later: &BiTemporal,
    values_equal: bool,
) -> TemporalClass {
    if values_equal {
        return TemporalClass::Succession;
    }
    if !event_time_overlaps(earlier, later) {
        return TemporalClass::Succession;
    }
    if record_windows_overlap(earlier, later) {
        return TemporalClass::Contradiction;
    }
    if event_time_is_in_past(later) {
        TemporalClass::Correction
    } else {
        TemporalClass::Succession
    }
}

/// Builds the window evidence of a pair.
#[must_use]
pub fn window_evidence(earlier: &BiTemporal, later: &BiTemporal) -> WindowEvidence {
    WindowEvidence {
        earlier: earlier.clone(),
        later: later.clone(),
        event_time_overlaps: event_time_overlaps(earlier, later),
        record_windows_overlap: record_windows_overlap(earlier, later),
        event_time_ended_before_record: event_time_is_in_past(later),
    }
}

fn snapshot(record: &MemoryRecord) -> ClaimSnapshot {
    ClaimSnapshot {
        id: record.id.clone(),
        content: record.content.clone(),
        source: record.provenance.source.clone(),
        bi_temporal: record.bi_temporal.clone(),
    }
}

/// Classifies an ordered claim pair into the typed [`ContradictionRecord`].
pub fn classify_records(
    earlier: &MemoryRecord,
    later: &MemoryRecord,
    recorded_at: Timestamp,
) -> ConsolidationResult<ContradictionRecord> {
    let earlier_tokens = rhizoma_intelligence::normalize_tokens(&earlier.content);
    let later_tokens = rhizoma_intelligence::normalize_tokens(&later.content);
    let values_equal = earlier_tokens == later_tokens;
    let pair = rhizoma_intelligence::classify_texts(&earlier.content, &later.content);
    let temporal_class =
        classify_temporal_change(&earlier.bi_temporal, &later.bi_temporal, values_equal);
    let windows = window_evidence(&earlier.bi_temporal, &later.bi_temporal);

    let (verdict, confidence, justification) = if values_equal {
        (Verdict::Consistent, 1.0, "values_equal")
    } else {
        match pair.verdict {
            ConflictVerdict::Duplicate => (Verdict::Consistent, 1.0, "lexical_duplicate_value"),
            ConflictVerdict::Complementary => {
                (Verdict::Consistent, 0.75, "lexical_complementary")
            }
            ConflictVerdict::TemporalChange => {
                (Verdict::Succession, 1.0, "lexical_change_marker")
            }
            ConflictVerdict::Contradiction => match temporal_class {
                TemporalClass::Contradiction => (
                    Verdict::Contradiction,
                    1.0,
                    "lexical_exclusive_overlapping_record_windows",
                ),
                TemporalClass::Correction => (
                    Verdict::Succession,
                    0.9,
                    "temporal_correction_closed_window_past_event",
                ),
                TemporalClass::Succession if !windows.event_time_overlaps => {
                    (Verdict::Succession, 1.0, "temporal_disjoint_event_time")
                }
                TemporalClass::Succession => {
                    (Verdict::Succession, 0.75, "temporal_succession_ordered_windows")
                }
            },
            ConflictVerdict::Unknown => match temporal_class {
                TemporalClass::Contradiction => (
                    Verdict::Unknown,
                    0.0,
                    "insufficient_evidence_overlapping_windows",
                ),
                TemporalClass::Correction => (
                    Verdict::Succession,
                    0.5,
                    "temporal_correction_without_lexical_rule",
                ),
                TemporalClass::Succession => (
                    Verdict::Succession,
                    0.5,
                    "temporal_succession_without_lexical_rule",
                ),
            },
        }
    };

    Ok(ContradictionRecord {
        case_id: format!("case:{}->{}", earlier.id, later.id),
        earlier: snapshot(earlier),
        later: snapshot(later),
        verdict,
        temporal_class,
        rule_id: pair.rule_id,
        confidence,
        justification: justification.to_string(),
        windows,
        recorded_at,
    })
}

/// Evaluates the active records of one scope and returns every binding-classified
/// case (`contradiction` or `succession`), ordered by `(record_time, id)`.
///
/// `consistent` and `unknown` pairs are never returned: an `unknown` verdict
/// discards nothing and writes nothing. Cases below the policy's confidence floor
/// are returned with `binding = false` so they are visible without being written.
pub fn detect_claims(
    records: &[MemoryRecord],
    policy: &ConsolidationPolicy,
    now: Timestamp,
) -> ConsolidationResult<Vec<ContradictionCase>> {
    policy.validate()?;
    if !policy.contradiction.rules_enabled {
        return Ok(Vec::new());
    }
    let mut active: Vec<&MemoryRecord> = records
        .iter()
        .filter(|record| record.status == MemoryStatus::Active)
        .collect();
    active.sort_by(|left, right| {
        (
            left.bi_temporal.record_time.millis(),
            left.id.as_str(),
        )
            .cmp(&(right.bi_temporal.record_time.millis(), right.id.as_str()))
    });

    let mut cases = Vec::new();
    let mut evaluated = 0usize;
    'outer: for left in 0..active.len() {
        for right in (left + 1)..active.len() {
            if evaluated >= policy.contradiction.max_pairs_per_query {
                break 'outer;
            }
            evaluated += 1;
            let record = classify_records(active[left], active[right], now)?;
            if !record.verdict.is_binding() {
                continue;
            }
            let binding = record.confidence >= policy.contradiction.confidence_floor;
            cases.push(ContradictionCase { record, binding });
        }
    }
    Ok(cases)
}
