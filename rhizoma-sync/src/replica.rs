//! Replica operations, op-log exchange, durable checkpoints and the fixed
//! two-replica sync flow (ADR-017).
//!
//! Local operations and remote deltas both flow through [`ReplicaState::apply`]
//! (`state.apply`); this module only builds local op stamps, persists log rows
//! and exposes the export/import surface. Sync never deletes a record.
//!
//! Durable reconstruction is single-truth: the persisted `oplog` rows carry the
//! operations since the last checkpoint, and the additive `sync_checkpoint` meta
//! value holds the compacted state (version vector + registers + tags) that the
//! checkpoint covered. `conflicts` rows are the queryable conflict-as-data
//! projection kept in step with the state on every applied operation.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{AgentId, MemoryId, MemoryRecord, Timestamp};
use rhizoma_storage::Store;
use serde_json::Value;

use crate::error::{SyncError, SyncResult};
use crate::oplog::{CompactionReport, OpEntry, OpLog, OpPayload};
use crate::register::{ConflictRecord, FieldName};
use crate::state::{ApplyOutcome, ApplyStatus, RecordState, ReplicaState};
use crate::version::{OpStamp, VersionVector};

/// Additive meta key holding the compacted state snapshot at the last checkpoint.
pub const META_CHECKPOINT_KEY: &str = "sync_checkpoint";

/// Result of applying a batch of remote op entries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MergeReport {
    /// Entries applied for the first time.
    pub applied: usize,
    /// Entries skipped as idempotent duplicates already covered locally.
    pub duplicates: usize,
    /// Current conflict records of every record the batch touched.
    pub conflicts: Vec<ConflictRecord>,
}

/// One replica: actor identity, CRDT state, op log and optional canonical store.
#[derive(Debug)]
pub struct Replica {
    actor: AgentId,
    state: ReplicaState,
    oplog: OpLog,
    store: Option<Store>,
}

impl Replica {
    /// Ephemeral in-memory replica for `actor`.
    pub fn new(actor: AgentId) -> Self {
        Self {
            actor,
            state: ReplicaState::new(),
            oplog: OpLog::new(),
            store: None,
        }
    }

    /// Opens a durable replica backed by `store`: loads the compacted checkpoint
    /// snapshot (when present) and replays every persisted op-log row through
    /// the single apply path.
    pub fn open(actor: AgentId, store: Store) -> SyncResult<Self> {
        let mut state = ReplicaState::new();
        if let Some(raw) = store.meta_value(META_CHECKPOINT_KEY)? {
            state = serde_json::from_str::<ReplicaState>(&raw).map_err(|error| {
                SyncError::Persistence(format!("corrupt sync checkpoint snapshot: {error}"))
            })?;
        }
        let mut oplog = OpLog::new();
        for row in store.oplog_entries()? {
            let row_actor = AgentId::new(row.actor).map_err(|error| {
                SyncError::Persistence(format!("persisted op-log actor is invalid: {error}"))
            })?;
            let at = Timestamp::from_millis(row.at_ms).map_err(|error| {
                SyncError::Persistence(format!("persisted op-log timestamp is invalid: {error}"))
            })?;
            let seen: VersionVector = serde_json::from_str(&row.seen_json).map_err(|error| {
                SyncError::Persistence(format!("persisted op-log seen vector is corrupt: {error}"))
            })?;
            let payload: OpPayload = serde_json::from_str(&row.payload_json).map_err(|error| {
                SyncError::Persistence(format!("persisted op-log payload is corrupt: {error}"))
            })?;
            let entry = OpEntry {
                stamp: OpStamp {
                    actor: row_actor,
                    counter: row.counter,
                    at,
                },
                seen,
                payload,
            };
            entry.validate().map_err(|error| {
                SyncError::Persistence(format!("persisted op-log entry is invalid: {error}"))
            })?;
            let covered = state
                .version
                .covers_counter(&entry.stamp.actor, entry.stamp.counter);
            state.replay(&entry).map_err(|error| {
                SyncError::Persistence(format!("persisted op-log entry cannot be applied: {error}"))
            })?;
            // The retained log mirrors every persisted stamp the loaded
            // checkpoint does not cover, whether replay applied it or
            // deduplicated it against the snapshot state.
            if !covered {
                oplog.append(entry)?;
            }
        }
        Ok(Self {
            actor,
            state,
            oplog,
            store: Some(store),
        })
    }

    /// The replica's actor identity.
    pub fn actor(&self) -> &AgentId {
        &self.actor
    }

    /// The CRDT state of this replica.
    pub fn state(&self) -> &ReplicaState {
        &self.state
    }

    /// The retained op log of this replica.
    pub fn oplog(&self) -> &OpLog {
        &self.oplog
    }

    /// The attached canonical store, when this replica persists to one.
    pub fn store(&self) -> Option<&Store> {
        self.store.as_ref()
    }

    /// Creates a record through the create-record register (sync never deletes).
    pub fn create_record(&mut self, record: MemoryRecord, at: Timestamp) -> SyncResult<OpEntry> {
        record
            .validate()
            .map_err(|error| SyncError::InvalidPayload(format!("record payload: {error}")))?;
        let entry = self.next_entry(
            OpPayload::CreateRecord {
                record: Box::new(record),
            },
            at,
        );
        self.apply_and_record(&entry)?;
        Ok(entry)
    }

    /// Writes one field of an existing record.
    pub fn set_field(
        &mut self,
        id: &MemoryId,
        field: FieldName,
        value: Value,
        at: Timestamp,
    ) -> SyncResult<OpEntry> {
        if field == FieldName::Record {
            return Err(SyncError::InvalidPayload(
                "the record field is set only through create_record".to_string(),
            ));
        }
        self.require_record(id)?;
        let entry = self.next_entry(
            OpPayload::SetField {
                record_id: id.clone(),
                field,
                value,
            },
            at,
        );
        self.apply_and_record(&entry)?;
        Ok(entry)
    }

    /// Adds a tag to an existing record.
    pub fn add_tag(&mut self, id: &MemoryId, tag: &str, at: Timestamp) -> SyncResult<OpEntry> {
        crate::tags::validate_tag(tag)?;
        self.require_record(id)?;
        let entry = self.next_entry(
            OpPayload::AddTag {
                record_id: id.clone(),
                tag: tag.to_string(),
            },
            at,
        );
        self.apply_and_record(&entry)?;
        Ok(entry)
    }

    /// Removes a tag by tombstoning the add elements this replica currently observes.
    pub fn remove_tag(&mut self, id: &MemoryId, tag: &str, at: Timestamp) -> SyncResult<OpEntry> {
        crate::tags::validate_tag(tag)?;
        let observed = {
            let record = self.require_record(id)?;
            record.tags().elements_for_tag(tag)
        };
        if observed.is_empty() {
            return Err(SyncError::InvalidTagOp(format!(
                "no live add element observed for tag `{tag}` on record {id}"
            )));
        }
        let entry = self.next_entry(
            OpPayload::RemoveTag {
                record_id: id.clone(),
                tag: tag.to_string(),
                observed,
            },
            at,
        );
        self.apply_and_record(&entry)?;
        Ok(entry)
    }

    /// Applies a batch of remote op entries through the single apply path.
    ///
    /// Stages the batch and publishes it only after the SQLite transaction
    /// commits. At most 1024 out-of-order entries may await gaps across actors;
    /// redelivery and gap closure remain possible at capacity.
    pub fn apply_remote(&mut self, entries: &[OpEntry]) -> SyncResult<MergeReport> {
        if entries.is_empty() {
            return Ok(MergeReport::default());
        }
        for entry in entries {
            entry.validate()?;
        }
        let mut state = self.state.clone();
        let mut log = self.oplog.clone();
        let mut report = MergeReport::default();
        let mut touched = BTreeSet::new();
        let mut changed = BTreeMap::new();
        let mut rows = Vec::new();
        for entry in entries {
            touched.insert(entry.record_id().clone());
            if state.apply(entry)?.status == ApplyStatus::Duplicate {
                report.duplicates += 1;
                continue;
            }
            log.append(entry.clone())?;
            report.applied += 1;
            if self.store.is_some() {
                changed.insert(entry.record_id(), entry.stamp.at.millis());
                rows.push(rhizoma_storage::OplogRow {
                    actor: entry.stamp.actor.to_string(),
                    counter: entry.stamp.counter,
                    at_ms: entry.stamp.at.millis(),
                    seen_json: encode(&entry.seen)?,
                    payload_json: encode(&entry.payload)?,
                });
            }
        }
        let mut projections = Vec::new();
        for id in touched {
            let conflicts = state.conflicts_for(&id);
            if let Some(at) = changed.get(&id) {
                for field in FieldName::ALL {
                    let versions = conflicts
                        .iter()
                        .find(|c| c.field == field)
                        .map(|c| encode(&c.versions))
                        .transpose()?;
                    projections.push((id.to_string(), field.as_str().to_owned(), versions, *at));
                }
            }
            report.conflicts.extend(conflicts);
        }
        if let Some(store) = &self.store {
            if !rows.is_empty() {
                store.commit_sync_batch(rows, projections)?;
            }
        }
        self.state = state;
        self.oplog = log;
        Ok(report)
    }

    /// Import a single sender's file. The trusted local host MUST authenticate
    /// the sender independently of the JSON. This does not verify signatures,
    /// record ownership, or the causal claims made by a trusted sender.
    pub fn import_oplog_json_from(
        &mut self,
        authenticated: &AgentId,
        raw: &str,
    ) -> SyncResult<MergeReport> {
        let log = OpLog::import_json(raw)?;
        if log
            .entries()
            .iter()
            .any(|entry| &entry.stamp.actor != authenticated)
        {
            return Err(SyncError::InvalidOpLog(
                "operation actor differs from authenticated sender".into(),
            ));
        }
        self.apply_remote(log.entries())
    }

    /// Export only retained operations authored here, excluding relayed stamps.
    /// Use one file per authenticated author for peer exchange.
    pub fn export_authored_json(&self) -> SyncResult<String> {
        let entries: Vec<_> = self
            .oplog
            .entries()
            .iter()
            .filter(|e| e.stamp.actor == self.actor)
            .collect();
        encode(&entries)
    }

    /// Restore a trusted multi-actor JSON snapshot without checking its source.
    /// Never pass peer files here: use [`Self::import_oplog_json_from`] instead.
    pub fn import_oplog_json(&mut self, raw: &str) -> SyncResult<MergeReport> {
        let log = OpLog::import_json(raw)?;
        self.apply_remote(log.entries())
    }

    /// Exports the retained op log as canonical JSON.
    pub fn export_oplog_json(&self) -> SyncResult<String> {
        self.oplog.export_json()
    }

    /// Exports the entries the peer's version vector does not cover.
    pub fn export_delta_json(&self, peer_version: &VersionVector) -> SyncResult<String> {
        self.oplog.export_delta_json(peer_version)
    }

    /// Compacts the in-memory op log at the current version-vector checkpoint;
    /// state and conflict records are retained.
    pub fn checkpoint(&mut self) -> CompactionReport {
        self.oplog.compact(&self.state.version)
    }

    /// Compacts durably: persists the state snapshot at the version-vector
    /// checkpoint and prunes every persisted op-log row the checkpoint covers.
    pub fn compact_store(&mut self) -> SyncResult<CompactionReport> {
        let version = self.state.version.clone();
        let report = self.oplog.compact(&version);
        if let Some(store) = &self.store {
            let snapshot = serde_json::to_string(&self.state).map_err(|error| {
                SyncError::Serialization(format!("cannot encode sync checkpoint: {error}"))
            })?;
            store.set_meta_value(META_CHECKPOINT_KEY, &snapshot)?;
            let checkpoint: Vec<(String, u64)> = version
                .0
                .iter()
                .map(|(actor, counter)| (actor.to_string(), *counter))
                .collect();
            store.compact_oplog_through(&checkpoint)?;
        }
        Ok(report)
    }

    /// Deterministic materialised record, or `None` when the record is unknown.
    pub fn materialize(&self, id: &MemoryId) -> SyncResult<Option<MemoryRecord>> {
        self.state.materialize(id)
    }

    /// Every current conflict record, ordered by `(record_id, field)`.
    pub fn conflicts(&self) -> Vec<ConflictRecord> {
        self.state.conflicts().into_values().collect()
    }

    /// Current conflict records of one record, in field order.
    pub fn conflicts_for(&self, id: &MemoryId) -> Vec<ConflictRecord> {
        self.state.conflicts_for(id)
    }

    fn require_record(&self, id: &MemoryId) -> SyncResult<&RecordState> {
        match self.state.records.get(id) {
            Some(record) if record.exists() => Ok(record),
            _ => Err(SyncError::UnknownRecord(id.to_string())),
        }
    }

    fn next_entry(&self, payload: OpPayload, at: Timestamp) -> OpEntry {
        let seen = self.state.version.clone();
        let counter = seen.get(&self.actor) + 1;
        OpEntry {
            stamp: OpStamp {
                actor: self.actor.clone(),
                counter,
                at,
            },
            seen,
            payload,
        }
    }

    fn apply_and_record(&mut self, entry: &OpEntry) -> SyncResult<ApplyOutcome> {
        // Stamp uniqueness and duplicate rejection decide before any in-memory
        // CRDT state or version-vector mutation: an identical already-seen
        // stamp is an idempotent duplicate, a different payload for a seen
        // stamp (buffered in state or retained in the op log) is refused.
        let Some(conflicts) = self.state.preview_conflicts(entry)? else {
            return Ok(ApplyOutcome {
                status: ApplyStatus::Duplicate,
                conflicts: Vec::new(),
            });
        };
        if self.oplog.has_conflicting_stamp(entry) {
            return Err(SyncError::InvalidOpLog(format!(
                "op log already holds a different entry for actor {} counter {}",
                entry.stamp.actor, entry.stamp.counter
            )));
        }
        // Durable append and conflict rows persist before any in-memory
        // mutation, so a persistence failure leaves state, version vector and
        // op log unchanged and a later redelivery succeeds.
        self.persist_after_apply(entry, &conflicts)?;
        self.oplog.append(entry.clone())?;
        self.state.apply(entry)
    }

    fn persist_after_apply(&self, entry: &OpEntry, conflicts: &[ConflictRecord]) -> SyncResult<()> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        let seen_json = serde_json::to_string(&entry.seen).map_err(|error| {
            SyncError::Serialization(format!("cannot encode seen vector: {error}"))
        })?;
        let payload_json = serde_json::to_string(&entry.payload).map_err(|error| {
            SyncError::Serialization(format!("cannot encode op payload: {error}"))
        })?;
        store.append_oplog_entry(
            entry.stamp.actor.as_str(),
            entry.stamp.counter,
            entry.stamp.at.millis(),
            &seen_json,
            &payload_json,
        )?;

        let record_id = entry.record_id();
        let at_ms = entry.stamp.at.millis();
        for field in FieldName::ALL {
            match conflicts.iter().find(|conflict| conflict.field == field) {
                Some(conflict) => {
                    let versions_json =
                        serde_json::to_string(&conflict.versions).map_err(|error| {
                            SyncError::Serialization(format!(
                                "cannot encode conflict versions: {error}"
                            ))
                        })?;
                    store.upsert_conflict(
                        record_id.as_str(),
                        field.as_str(),
                        &versions_json,
                        at_ms,
                    )?;
                }
                None => {
                    store.clear_conflict(record_id.as_str(), field.as_str())?;
                }
            }
        }
        Ok(())
    }
}

fn encode(value: &impl serde::Serialize) -> SyncResult<String> {
    serde_json::to_string(value).map_err(|e| SyncError::Serialization(e.to_string()))
}
