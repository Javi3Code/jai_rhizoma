//! The caretaker's deterministic retention score.
//!
//! The audited curve (`memory_retention.retention_score`): an Ebbinghaus decay
//! from the record's evidence instant halving every `RETENTION_HALF_LIFE_DAYS`
//! (30 days), plus the stated salience boost `SALIENCE_BOOST * importance`,
//! clamped into `[0, 1]`. An already-closed record scores exactly `0.0`
//! whatever its other evidence — scored zero, never deleted.
//!
//! Nothing here reads the clock or does I/O: the caller injects the instant.

use rhizoma_domain::{MemoryRecord, MemoryStatus};

use crate::gaia::config::RETENTION_HALF_LIFE_DAYS;
use crate::gaia::error::ARCHIVED_TAG;

/// The stated salience boost ceiling of the audited curve.
pub const SALIENCE_BOOST: f64 = 0.25;

const MS_PER_DAY: f64 = 86_400_000.0;

/// One scored record of the ranking.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScoreRow {
    /// Record id.
    pub id: String,
    /// Retention score within `[0, 1]`.
    pub score: f64,
}

/// The retention score of one record at `now_ms`, within `[0, 1]`.
#[must_use]
pub fn retention_score(record: &MemoryRecord, now_ms: i64) -> f64 {
    let closed = record.bi_temporal.invalidated_at.is_some()
        || matches!(
            record.status,
            MemoryStatus::Superseded | MemoryStatus::Purged | MemoryStatus::Quarantined
        );
    if closed {
        return 0.0;
    }
    let evidence = record
        .bi_temporal
        .valid_from
        .map_or_else(|| record.created_at.millis(), |from| from.millis());
    let age_days = ((now_ms - evidence) as f64 / MS_PER_DAY).max(0.0);
    let decay = 0.5_f64.powf(age_days / RETENTION_HALF_LIFE_DAYS);
    (decay + SALIENCE_BOOST * record.importance).clamp(0.0, 1.0)
}

/// Whether the record already carries the caretaker's archive mark.
#[must_use]
pub fn is_archived(record: &MemoryRecord) -> bool {
    record.tags.contains(ARCHIVED_TAG)
}

/// The retention ranking of the window: score descending, id ascending.
#[must_use]
pub fn ranking(window: &[MemoryRecord], now_ms: i64) -> Vec<ScoreRow> {
    let mut rows: Vec<ScoreRow> = window
        .iter()
        .map(|record| ScoreRow {
            id: record.id.to_string(),
            score: retention_score(record, now_ms),
        })
        .collect();
    rows.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.id.cmp(&right.id))
    });
    rows
}

/// The archive candidates of the window: records whose retention score is
/// strictly below `threshold`, score descending then id ascending.
#[must_use]
pub fn archive_candidates(
    window: &[MemoryRecord],
    threshold: f64,
    now_ms: i64,
) -> Vec<ScoreRow> {
    let mut rows: Vec<ScoreRow> = window
        .iter()
        .filter(|record| retention_score(record, now_ms) < threshold)
        .map(|record| ScoreRow {
            id: record.id.to_string(),
            score: retention_score(record, now_ms),
        })
        .collect();
    rows.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.id.cmp(&right.id))
    });
    rows
}
