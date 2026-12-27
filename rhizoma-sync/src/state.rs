//! Replica state and the single op apply path (ADR-017).
//!
//! Local writes and remote deltas both go through [`ReplicaState::apply`]: the
//! entry is validated first, a counter already covered by the version vector is
//! skipped idempotently, and every field write enters its register through the
//! same per-field algebra. Sync never deletes a record: records only gain
//! versions and conflicts.

use std::collections::BTreeMap;

use rhizoma_domain::{AgentId, MemoryId, MemoryRecord, MemoryStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{SyncError, SyncResult};
use crate::oplog::{OpEntry, OpPayload};
use crate::register::{ConflictMap, ConflictRecord, FieldName, FieldRegister, RegisterVersion};
use crate::tags::{TagElementId, TagOrSet};
use crate::version::VersionVector;

/// Per-record CRDT state: creation register, field registers and tag OR-Set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordState {
    record: FieldRegister,
    fields: BTreeMap<FieldName, FieldRegister>,
    tags: TagOrSet,
}

impl RecordState {
    /// Empty record state (placeholder until a creation op arrives).
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether a creation payload exists for this record.
    pub fn exists(&self) -> bool {
        !self.record.entries().is_empty()
    }

    /// The register of one field, when it has entries.
    pub fn register(&self, field: FieldName) -> Option<&FieldRegister> {
        if field == FieldName::Record {
            if self.record.entries().is_empty() {
                None
            } else {
                Some(&self.record)
            }
        } else {
            self.fields.get(&field)
        }
    }

    /// Mutable access to one field register (creates it on demand).
    pub fn register_mut(&mut self, field: FieldName) -> &mut FieldRegister {
        if field == FieldName::Record {
            &mut self.record
        } else {
            self.fields.entry(field).or_default()
        }
    }

    /// The observed-remove tag set.
    pub fn tags(&self) -> &TagOrSet {
        &self.tags
    }

    /// Mutable access to the tag OR-Set.
    pub fn tags_mut(&mut self) -> &mut TagOrSet {
        &mut self.tags
    }

    /// Materialises the current deterministic winner into a canonical record.
    pub fn materialize(&self, _id: &MemoryId, conflicted: bool) -> SyncResult<MemoryRecord> {
        let winner = self.record.winner().ok_or_else(|| {
            SyncError::InvalidPayload(
                "cannot materialize a record without a creation payload".to_string(),
            )
        })?;
        let mut record: MemoryRecord = serde_json::from_value(winner.value.clone())
            .map_err(|error| SyncError::InvalidPayload(format!("record payload: {error}")))?;
        if let Some(register) = self.fields.get(&FieldName::Content) {
            if let Some(entry) = register.winner() {
                let text = entry.value.as_str().ok_or_else(|| {
                    SyncError::InvalidPayload("content must be a string".to_string())
                })?;
                record.content = text.to_string();
            }
        }
        if let Some(register) = self.fields.get(&FieldName::Importance) {
            if let Some(entry) = register.winner() {
                record.importance = entry.value.as_f64().ok_or_else(|| {
                    SyncError::InvalidPayload("importance must be a number".to_string())
                })?;
            }
        }
        if let Some(register) = self.fields.get(&FieldName::Confidence) {
            if let Some(entry) = register.winner() {
                record.confidence = entry.value.as_f64().ok_or_else(|| {
                    SyncError::InvalidPayload("confidence must be a number".to_string())
                })?;
            }
        }
        record.tags = self.tags.live_tags();
        if conflicted {
            record.status = MemoryStatus::Quarantined;
        }
        record
            .validate()
            .map_err(|error| SyncError::InvalidPayload(format!("materialized record: {error}")))?;
        Ok(record)
    }
}

/// Outcome of applying one entry: applied for the first time, or an idempotent
/// duplicate already covered by the local version vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyStatus {
    /// The entry was applied and advanced the version vector.
    Applied,
    /// The counter was already covered; nothing changed.
    Duplicate,
}

/// Result of one apply call.
#[derive(Debug, Clone, PartialEq)]
pub struct ApplyOutcome {
    /// Whether the entry applied or was skipped as a duplicate.
    pub status: ApplyStatus,
    /// Current conflict records created or still open on the touched field.
    pub conflicts: Vec<ConflictRecord>,
}

/// Replica CRDT state: version vector plus per-record registers and tag sets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplicaState {
    /// Highest contiguous applied counter per actor (the compaction checkpoint).
    pub version: VersionVector,
    /// Record states, keyed by stable record id.
    pub records: BTreeMap<MemoryId, RecordState>,
    /// Applied entries above an actor's contiguous floor while an earlier
    /// counter is still in flight; held whole so redelivery is deduplicated by
    /// stamp and a conflicting payload refused; drained as the gap fills.
    #[serde(default)]
    applied_above_floor: BTreeMap<AgentId, BTreeMap<u64, OpEntry>>,
    /// Every applied entry, keyed by `(actor, counter)`, kept so a stamp the
    /// version vector already covers is still compared in full on redelivery:
    /// an identical entry is an idempotent duplicate and any differing field
    /// (timestamp, seen vector or payload) is refused, never silently accepted.
    #[serde(default)]
    applied_stamps: BTreeMap<AgentId, BTreeMap<u64, OpEntry>>,
}

impl ReplicaState {
    /// Empty state.
    pub fn new() -> Self {
        Self::default()
    }

    /// The single apply path for local and remote operations.
    ///
    /// A malformed payload is refused before any mutation; a stamp already
    /// applied (covered by the local version vector or buffered above a gap)
    /// is skipped idempotently when the whole entry is identical and refused
    /// when any differing field reuses it; a field write enters its multi-value
    /// register through the per-field algebra and reports a conflict record
    /// when more than one concurrent version survives.
    pub fn apply(&mut self, entry: &OpEntry) -> SyncResult<ApplyOutcome> {
        self.apply_inner(entry, true)
    }

    // Previously accepted durable logs must remain readable even when an old
    // checkpoint already exceeds the admission limit.
    pub(crate) fn replay(&mut self, entry: &OpEntry) -> SyncResult<ApplyOutcome> {
        self.apply_inner(entry, false)
    }

    fn apply_inner(&mut self, entry: &OpEntry, enforce_limit: bool) -> SyncResult<ApplyOutcome> {
        if let Some(outcome) = self.seen_stamp(entry)? {
            return Ok(outcome);
        }

        if enforce_limit
            && entry.stamp.counter > self.version.get(&entry.stamp.actor).saturating_add(1)
            && self
                .applied_above_floor
                .values()
                .map(BTreeMap::len)
                .sum::<usize>()
                >= 1024
        {
            return Err(SyncError::InvalidOpLog(
                "pending limit (1024) reached; deliver missing counters first".into(),
            ));
        }
        let record_id = entry.record_id().clone();
        let record_state = self.records.entry(record_id.clone()).or_default();
        let touched: Option<ConflictRecord> = match &entry.payload {
            OpPayload::CreateRecord { record } => {
                let value = serde_json::to_value(record.as_ref()).map_err(|error| {
                    SyncError::Serialization(format!("record payload: {error}"))
                })?;
                let version = RegisterVersion {
                    stamp: entry.stamp.clone(),
                    seen: entry.seen.clone(),
                    value,
                };
                let conflict =
                    record_state
                        .record
                        .merge_version(&record_id, FieldName::Record, version);
                // Base tags carried by the creation payload enter the
                // observed-remove OR-Set as deterministic add elements keyed
                // by the create op's stamp, so a later remove can tombstone
                // exactly what its writer observed.
                for tag in &record.tags {
                    record_state.tags.add(TagElementId {
                        tag: tag.clone(),
                        actor: entry.stamp.actor.clone(),
                        counter: entry.stamp.counter,
                    });
                }
                conflict.or_else(|| record_state.record.conflict(&record_id, FieldName::Record))
            }
            OpPayload::SetField { field, value, .. } => {
                let version = RegisterVersion {
                    stamp: entry.stamp.clone(),
                    seen: entry.seen.clone(),
                    value: value.clone(),
                };
                let register = record_state.register_mut(*field);
                let conflict = register.merge_version(&record_id, *field, version);
                conflict.or_else(|| register.conflict(&record_id, *field))
            }
            OpPayload::AddTag { tag, .. } => {
                record_state.tags.add(TagElementId {
                    tag: tag.clone(),
                    actor: entry.stamp.actor.clone(),
                    counter: entry.stamp.counter,
                });
                None
            }
            OpPayload::RemoveTag { observed, .. } => {
                record_state.tags.remove(observed);
                None
            }
        };

        self.mark_applied(entry);
        Ok(ApplyOutcome {
            status: ApplyStatus::Applied,
            conflicts: touched.into_iter().collect(),
        })
    }

    /// Classifies `entry`'s stamp without mutating: an already-applied stamp
    /// is a duplicate when the whole entry matches, an error when any field
    /// differs (covered by the version vector or buffered above a gap), and
    /// `Ok(None)` when the entry is new.
    fn seen_stamp(&self, entry: &OpEntry) -> SyncResult<Option<ApplyOutcome>> {
        entry.validate()?;
        if let Some(applied) = self
            .applied_stamps
            .get(&entry.stamp.actor)
            .and_then(|applied| applied.get(&entry.stamp.counter))
        {
            return stamp_verdict(applied, entry);
        }
        if self
            .version
            .covers_counter(&entry.stamp.actor, entry.stamp.counter)
        {
            return Err(SyncError::InvalidOpLog(format!(
                "version vector covers actor {} counter {} without an applied entry to verify it",
                entry.stamp.actor, entry.stamp.counter
            )));
        }
        let Some(buffered) = self
            .applied_above_floor
            .get(&entry.stamp.actor)
            .and_then(|pending| pending.get(&entry.stamp.counter))
        else {
            return Ok(None);
        };
        stamp_verdict(buffered, entry)
    }

    /// Non-mutating apply preview: the conflict records the touched record
    /// would carry after `entry` applies, or `None` for a duplicate stamp.
    pub(crate) fn preview_conflicts(
        &self,
        entry: &OpEntry,
    ) -> SyncResult<Option<Vec<ConflictRecord>>> {
        if self.seen_stamp(entry)?.is_some() {
            return Ok(None);
        }
        let record_id = entry.record_id().clone();
        let mut scratch = ReplicaState::new();
        if let Some(record) = self.records.get(&record_id) {
            scratch.records.insert(record_id.clone(), record.clone());
        }
        scratch.apply(entry)?;
        Ok(Some(scratch.conflicts_for(&record_id)))
    }

    /// Advances the contiguous version-vector floor for `actor` after applying
    /// `counter`; an out-of-order counter is buffered and drained as soon as the
    /// gap fills, so arbitrary delivery orders converge while the vector still
    /// means "every counter up to here was applied".
    fn mark_applied(&mut self, entry: &OpEntry) {
        let actor = &entry.stamp.actor;
        let counter = entry.stamp.counter;
        self.applied_stamps
            .entry(actor.clone())
            .or_default()
            .insert(counter, entry.clone());
        self.applied_above_floor
            .entry(actor.clone())
            .or_default()
            .insert(counter, entry.clone());
        let mut next = self.version.get(actor) + 1;
        loop {
            let drained = match self.applied_above_floor.get_mut(actor) {
                Some(buffered) => buffered.remove(&next).is_some(),
                None => false,
            };
            if !drained {
                break;
            }
            self.version.set(actor, next);
            next += 1;
        }
        if self
            .applied_above_floor
            .get(actor)
            .is_some_and(BTreeMap::is_empty)
        {
            self.applied_above_floor.remove(actor);
        }
    }

    /// Every current conflict record, keyed by `(record_id, field)`.
    pub fn conflicts(&self) -> ConflictMap {
        let mut out = ConflictMap::new();
        for (id, record) in &self.records {
            for field in FieldName::ALL {
                if let Some(register) = record.register(field) {
                    if let Some(conflict) = register.conflict(id, field) {
                        out.insert((id.clone(), field), conflict);
                    }
                }
            }
        }
        out
    }

    /// Current conflict records of one record, in field order.
    pub fn conflicts_for(&self, id: &MemoryId) -> Vec<ConflictRecord> {
        let Some(record) = self.records.get(id) else {
            return Vec::new();
        };
        FieldName::ALL
            .into_iter()
            .filter_map(|field| {
                record
                    .register(field)
                    .and_then(|register| register.conflict(id, field))
            })
            .collect()
    }

    /// Deterministic materialised record for `id`, or `None` when no creation
    /// op has arrived yet. A conflicted record is materialised with the
    /// deterministic winner and marked `Quarantined`; it is never deleted.
    pub fn materialize(&self, id: &MemoryId) -> SyncResult<Option<MemoryRecord>> {
        let Some(record) = self.records.get(id) else {
            return Ok(None);
        };
        if !record.exists() {
            return Ok(None);
        }
        let conflicted = !self.conflicts_for(id).is_empty();
        record.materialize(id, conflicted).map(Some)
    }

    /// The current version vector, usable as a compaction checkpoint.
    pub fn checkpoint(&self) -> VersionVector {
        self.version.clone()
    }
}

fn duplicate_outcome() -> ApplyOutcome {
    ApplyOutcome {
        status: ApplyStatus::Duplicate,
        conflicts: Vec::new(),
    }
}

/// Verdict for a stamp already applied: an identical whole entry is a
/// duplicate, any differing field is refused instead of silently accepted.
fn stamp_verdict(applied: &OpEntry, entry: &OpEntry) -> SyncResult<Option<ApplyOutcome>> {
    if *applied == *entry {
        Ok(Some(duplicate_outcome()))
    } else {
        Err(SyncError::InvalidOpLog(format!(
            "op log already holds a different entry for actor {} counter {}",
            entry.stamp.actor, entry.stamp.counter
        )))
    }
}

/// Builds the JSON value persisted for a record creation payload.
#[allow(dead_code)]
pub(crate) fn record_value(record: &MemoryRecord) -> SyncResult<Value> {
    serde_json::to_value(record)
        .map_err(|error| SyncError::Serialization(format!("record payload: {error}")))
}
