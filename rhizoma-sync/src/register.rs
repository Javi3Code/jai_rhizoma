//! Actor-keyed multi-value field registers and conflict-as-data records
//! (ADR-017, §2.15).
//!
//! One register holds the maximal (non-causally-dominated) write versions of a
//! record field. When more than one maximal version survives, the field is in
//! conflict: every competing version stays recoverable in a [`ConflictRecord`]
//! and materialisation picks one deterministic winner by `(counter, actor)` so
//! replicas converge without ever silently overwriting the loser.

use std::collections::BTreeMap;

use rhizoma_domain::{AgentId, MemoryId, MemoryRecord};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{SyncError, SyncResult};
use crate::version::{OpStamp, VersionVector};

/// Record field addressed by a register or a conflict record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldName {
    /// The record creation payload (a whole [`MemoryRecord`]); concurrent
    /// creations of the same id compete here as data, never overwrite.
    Record,
    /// Canonical text content.
    Content,
    /// Importance score within `[0, 1]`.
    Importance,
    /// Confidence score within `[0, 1]`.
    Confidence,
}

impl FieldName {
    /// Every field, in stable order.
    pub const ALL: [FieldName; 4] = [
        FieldName::Record,
        FieldName::Content,
        FieldName::Importance,
        FieldName::Confidence,
    ];

    /// Closed serialized field name (also the `conflicts.field` column value).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Record => "record",
            Self::Content => "content",
            Self::Importance => "importance",
            Self::Confidence => "confidence",
        }
    }
}

/// One write version of a field: its stamp, the causally observed history the
/// writer had before writing (`seen`) and the written value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterVersion {
    /// Operation stamp (actor, counter, timestamp).
    pub stamp: OpStamp,
    /// Version vector the actor had observed before this write.
    pub seen: VersionVector,
    /// Field value.
    pub value: Value,
}

/// One competing version inside a [`ConflictRecord`]: actor, counter and value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictVersion {
    /// Writer of the competing version.
    pub actor: AgentId,
    /// Per-actor counter of the competing write.
    pub counter: u64,
    /// Written value (both versions survive and stay recoverable).
    pub value: Value,
}

/// Conflict stored as data, keyed by `(record_id, field)`; it carries every
/// competing version so no concurrent write is silently discarded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictRecord {
    /// Record the conflict belongs to.
    pub record_id: MemoryId,
    /// Field whose maximal version set has more than one entry.
    pub field: FieldName,
    /// Every competing version, deterministically ordered by `(counter, actor)`.
    pub versions: Vec<ConflictVersion>,
}

/// A per-field multi-value register snapshot handed to a [`MergePolicy`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordVersion {
    /// Record the register belongs to.
    pub record_id: MemoryId,
    /// Field the register holds.
    pub field: FieldName,
    /// Candidate versions of the field.
    pub entries: Vec<RegisterVersion>,
}

/// Result of merging two register snapshots.
#[derive(Debug, Clone, PartialEq)]
pub enum MergeOutcome {
    /// Neither side had an entry.
    Empty,
    /// Exactly one causally maximal version survives.
    Resolved {
        /// The surviving maximal version.
        winner: RegisterVersion,
    },
    /// Two or more concurrent versions survive: the conflict is data.
    Conflict(ConflictRecord),
}

/// Merge policy seam (§2.15): merges two views of one record field.
pub trait MergePolicy {
    /// Merges `local` and `remote` into a [`MergeOutcome`].
    fn merge(&self, local: &RecordVersion, remote: &RecordVersion) -> MergeOutcome;
}

/// Hand-rolled per-field merge chosen by ADR-017.
#[derive(Debug, Clone, Copy, Default)]
pub struct PerFieldMergePolicy;

impl MergePolicy for PerFieldMergePolicy {
    fn merge(&self, local: &RecordVersion, remote: &RecordVersion) -> MergeOutcome {
        let mut entries = Vec::with_capacity(local.entries.len() + remote.entries.len());
        entries.extend(local.entries.iter().cloned());
        entries.extend(remote.entries.iter().cloned());
        let (_maximal, outcome) = merge_register_versions(&local.record_id, local.field, entries);
        outcome
    }
}

/// Stored maximal version set of one record field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FieldRegister {
    entries: Vec<RegisterVersion>,
}

impl FieldRegister {
    /// The maximal versions currently held, ordered by `(counter, actor)`.
    pub fn entries(&self) -> &[RegisterVersion] {
        &self.entries
    }

    /// Whether more than one concurrent version survives (conflict state).
    pub fn is_conflicted(&self) -> bool {
        self.entries.len() > 1
    }

    /// Deterministic materialisation winner: the greatest `(counter, actor)`
    /// among the maximal versions.
    pub fn winner(&self) -> Option<&RegisterVersion> {
        self.entries.iter().max_by(|left, right| {
            (left.stamp.counter, &left.stamp.actor).cmp(&(right.stamp.counter, &right.stamp.actor))
        })
    }

    /// Replaces the held maximal versions.
    pub fn set_entries(&mut self, entries: Vec<RegisterVersion>) {
        self.entries = entries;
    }

    /// Merges one write version into the register through the single per-field
    /// algebra, returning the resulting conflict record when one exists.
    pub(crate) fn merge_version(
        &mut self,
        record_id: &MemoryId,
        field: FieldName,
        version: RegisterVersion,
    ) -> Option<ConflictRecord> {
        let mut candidates = self.entries.clone();
        candidates.push(version);
        let (maximal, outcome) = merge_register_versions(record_id, field, candidates);
        self.entries = maximal;
        match outcome {
            MergeOutcome::Conflict(conflict) => Some(conflict),
            _ => None,
        }
    }

    /// Conflict record for the current maximal set, when it is conflicted.
    pub fn conflict(&self, record_id: &MemoryId, field: FieldName) -> Option<ConflictRecord> {
        if !self.is_conflicted() {
            return None;
        }
        Some(conflict_record(record_id, field, &self.entries))
    }
}

pub(crate) type ConflictMap = BTreeMap<(MemoryId, FieldName), ConflictRecord>;

pub(crate) fn conflict_record(
    record_id: &MemoryId,
    field: FieldName,
    entries: &[RegisterVersion],
) -> ConflictRecord {
    ConflictRecord {
        record_id: record_id.clone(),
        field,
        versions: entries
            .iter()
            .map(|entry| ConflictVersion {
                actor: entry.stamp.actor.clone(),
                counter: entry.stamp.counter,
                value: entry.value.clone(),
            })
            .collect(),
    }
}

/// Causal dominance between two write versions of the same field.
///
/// A write dominates a concurrent one when it is later in the same actor's
/// sequence, or when its `seen` version vector covers the other write's stamp.
pub(crate) fn dominates(later: &RegisterVersion, earlier: &RegisterVersion) -> bool {
    if later.stamp.actor == earlier.stamp.actor {
        return later.stamp.counter > earlier.stamp.counter;
    }
    later
        .seen
        .covers_counter(&earlier.stamp.actor, earlier.stamp.counter)
}

fn canonical_value(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

fn canonical_seen(seen: &VersionVector) -> String {
    serde_json::to_string(seen).unwrap_or_default()
}

/// The single register algebra shared by [`PerFieldMergePolicy`] and the op
/// apply path: deduplicates identical stamps, drops causally dominated
/// versions, orders the maximal set by `(counter, actor)` and reports a
/// conflict record when more than one maximal version survives.
pub(crate) fn merge_register_versions(
    record_id: &MemoryId,
    field: FieldName,
    entries: Vec<RegisterVersion>,
) -> (Vec<RegisterVersion>, MergeOutcome) {
    let mut ordered = entries;
    ordered.sort_by(|left, right| {
        (left.stamp.counter, &left.stamp.actor).cmp(&(right.stamp.counter, &right.stamp.actor))
    });
    // Deterministic dedup of identical (actor, counter) stamps: within a tied
    // stamp group the canonical (value, seen) minimum wins, so a duplicated or
    // forged redelivery cannot fork the register.
    let mut deduped: Vec<RegisterVersion> = Vec::with_capacity(ordered.len());
    let mut cursor = 0usize;
    while cursor < ordered.len() {
        let mut end = cursor + 1;
        while end < ordered.len()
            && ordered[end].stamp.actor == ordered[cursor].stamp.actor
            && ordered[end].stamp.counter == ordered[cursor].stamp.counter
        {
            end += 1;
        }
        if end - cursor == 1 {
            deduped.push(ordered[cursor].clone());
        } else {
            let chosen = ordered[cursor..end]
                .iter()
                .min_by(|left, right| {
                    (canonical_value(&left.value), canonical_seen(&left.seen))
                        .cmp(&(canonical_value(&right.value), canonical_seen(&right.seen)))
                })
                .expect("a tie group has at least two entries");
            deduped.push(chosen.clone());
        }
        cursor = end;
    }

    let maximal: Vec<RegisterVersion> = deduped
        .iter()
        .enumerate()
        .filter(|(index, candidate)| {
            !deduped.iter().enumerate().any(|(other_index, other)| {
                other_index != *index
                    && dominates(other, candidate)
                    && !dominates(candidate, other)
            })
        })
        .map(|(_, candidate)| candidate.clone())
        .collect();

    let outcome = match maximal.len() {
        0 => MergeOutcome::Empty,
        1 => MergeOutcome::Resolved {
            winner: maximal[0].clone(),
        },
        _ => MergeOutcome::Conflict(conflict_record(record_id, field, &maximal)),
    };
    (maximal, outcome)
}

/// Validates the payload value for a field against the domain invariants, so a
/// malformed remote op is refused before it touches replica state.
pub(crate) fn validate_field_value(field: FieldName, value: &Value) -> SyncResult<()> {
    match field {
        FieldName::Record => {
            let record: MemoryRecord = serde_json::from_value(value.clone())
                .map_err(|error| SyncError::InvalidPayload(format!("record payload: {error}")))?;
            record
                .validate()
                .map_err(|error| SyncError::InvalidPayload(format!("record payload: {error}")))?;
            Ok(())
        }
        FieldName::Content => {
            let Some(text) = value.as_str() else {
                return Err(SyncError::InvalidPayload(format!(
                    "content must be a string, got {}",
                    value_type_name(value)
                )));
            };
            if text.trim().is_empty() {
                return Err(SyncError::InvalidPayload(
                    "content must not be empty".to_string(),
                ));
            }
            Ok(())
        }
        FieldName::Importance => validate_score("importance", value),
        FieldName::Confidence => validate_score("confidence", value),
    }
}

fn value_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn validate_score(field: &str, value: &Value) -> SyncResult<()> {
    let Some(score) = value.as_f64() else {
        return Err(SyncError::InvalidPayload(format!(
            "{field} must be a number, got {}",
            value_type_name(value)
        )));
    };
    if !score.is_finite() || !(0.0..=1.0).contains(&score) {
        return Err(SyncError::InvalidPayload(format!(
            "{field} must be finite and within [0, 1], got {score}"
        )));
    }
    Ok(())
}
