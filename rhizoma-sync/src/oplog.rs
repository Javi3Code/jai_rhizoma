//! Append-only operation log with canonical export/import and bounded
//! compaction at version-vector checkpoints (ADR-017, §2.15).

use rhizoma_domain::{AgentId, MemoryId, MemoryRecord};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{SyncError, SyncResult};
use crate::register::{validate_field_value, FieldName};
use crate::tags::{validate_tag, TagElementId};
use crate::version::{OpStamp, VersionVector};

/// One operation payload: the sync delta applied idempotently by a replica.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OpPayload {
    /// Introduces a record (its creation payload) into the replica state.
    CreateRecord {
        /// The full canonical record at creation (boxed to keep the enum small).
        record: Box<MemoryRecord>,
    },
    /// Writes one record field through its actor-keyed multi-value register.
    SetField {
        /// Record the field belongs to.
        record_id: MemoryId,
        /// Field written.
        field: FieldName,
        /// Written value.
        value: Value,
    },
    /// Adds one tag as an observed-remove OR-Set element.
    AddTag {
        /// Record the tag is added to.
        record_id: MemoryId,
        /// Tag value added.
        tag: String,
    },
    /// Removes exactly the observed add elements it carries.
    RemoveTag {
        /// Record the tag is removed from.
        record_id: MemoryId,
        /// Tag value the observed elements belong to.
        tag: String,
        /// Exact observed add element ids tombstoned by this op.
        observed: Vec<TagElementId>,
    },
}

/// One append-only operation-log entry: the sync payload plus its causal
/// position (`stamp`) and the history its author had observed (`seen`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpEntry {
    /// Operation stamp (actor, counter, timestamp).
    pub stamp: OpStamp,
    /// Version vector the author had observed before writing.
    pub seen: VersionVector,
    /// Operation payload.
    pub payload: OpPayload,
}

impl OpEntry {
    /// Validates the stamp and payload against the sync/domain invariants.
    pub fn validate(&self) -> SyncResult<()> {
        if self.stamp.counter == 0 {
            return Err(SyncError::InvalidPayload(
                "op stamp counter must be at least 1".to_string(),
            ));
        }
        match &self.payload {
            OpPayload::CreateRecord { record } => record
                .validate()
                .map_err(|error| SyncError::InvalidPayload(format!("record payload: {error}"))),
            OpPayload::SetField {
                record_id: _,
                field,
                value,
            } => {
                if *field == FieldName::Record {
                    return Err(SyncError::InvalidPayload(
                        "the record field is set only through a create_record op".to_string(),
                    ));
                }
                validate_field_value(*field, value)
            }
            OpPayload::AddTag { record_id: _, tag } => validate_tag(tag),
            OpPayload::RemoveTag {
                record_id: _,
                tag,
                observed,
            } => {
                validate_tag(tag)?;
                if observed.is_empty() {
                    return Err(SyncError::InvalidTagOp(
                        "an observed-remove op must carry at least one observed add element"
                            .to_string(),
                    ));
                }
                for element in observed {
                    validate_tag(&element.tag)?;
                    if element.counter == 0 {
                        return Err(SyncError::InvalidTagOp(
                            "observed add element counter must be at least 1".to_string(),
                        ));
                    }
                    if element.tag != *tag {
                        return Err(SyncError::InvalidTagOp(format!(
                            "observed element tag `{}` does not match remove tag `{tag}`",
                            element.tag
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    /// The record this operation targets (exists or is created).
    pub fn record_id(&self) -> &MemoryId {
        match &self.payload {
            OpPayload::CreateRecord { record } => &record.id,
            OpPayload::SetField { record_id, .. }
            | OpPayload::AddTag { record_id, .. }
            | OpPayload::RemoveTag { record_id, .. } => record_id,
        }
    }
}

/// Result of compacting an op log at a version-vector checkpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionReport {
    /// Entries removed because the checkpoint covered their stamps.
    pub removed: usize,
    /// Entries retained after compaction.
    pub retained: usize,
}

/// Append-only operation log, canonically ordered by `(counter, actor)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OpLog {
    entries: Vec<OpEntry>,
}

impl OpLog {
    /// Empty log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a canonical log from entries, validating and deduplicating them.
    pub fn from_entries(entries: Vec<OpEntry>) -> SyncResult<Self> {
        let mut log = Self::new();
        for entry in entries {
            log.append(entry)?;
        }
        Ok(log)
    }

    /// Appends one entry; an identical stamp is an idempotent no-op (`Ok(false)`),
    /// while the same `(actor, counter)` with different payload is refused.
    pub fn append(&mut self, entry: OpEntry) -> SyncResult<bool> {
        entry.validate()?;
        let entry_counter = entry.stamp.counter;
        let entry_actor = entry.stamp.actor.clone();
        match self
            .entries
            .binary_search_by(|probe| {
                (probe.stamp.counter, &probe.stamp.actor).cmp(&(entry_counter, &entry_actor))
            }) {
            Ok(index) => {
                if self.entries[index] == entry {
                    Ok(false)
                } else {
                    Err(SyncError::InvalidOpLog(format!(
                        "op log already holds a different entry for actor {} counter {}",
                        entry.stamp.actor, entry.stamp.counter
                    )))
                }
            }
            Err(index) => {
                self.entries.insert(index, entry);
                Ok(true)
            }
        }
    }

    /// Number of retained entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the log has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entries in canonical order.
    pub fn entries(&self) -> &[OpEntry] {
        &self.entries
    }

    /// Whether an entry for `(actor, counter)` is already present.
    pub fn contains_stamp(&self, actor: &AgentId, counter: u64) -> bool {
        self.entries
            .binary_search_by(|probe| {
                (probe.stamp.counter, &probe.stamp.actor).cmp(&(counter, actor))
            })
            .is_ok()
    }

    /// Whether the log already holds a different entry for the same
    /// `(actor, counter)` stamp as `entry`.
    pub fn has_conflicting_stamp(&self, entry: &OpEntry) -> bool {
        match self.entries.binary_search_by(|probe| {
            (probe.stamp.counter, &probe.stamp.actor)
                .cmp(&(entry.stamp.counter, &entry.stamp.actor))
        }) {
            Ok(index) => self.entries[index] != *entry,
            Err(_) => false,
        }
    }

    /// Canonical JSON export of the whole log.
    pub fn export_json(&self) -> SyncResult<String> {
        encode_entries(&self.entries)
    }

    /// Decodes a canonical JSON op log; malformed encodings are a typed error.
    pub fn import_json(raw: &str) -> SyncResult<Self> {
        let entries = decode_entries(raw)?;
        Self::from_entries(entries)
    }

    /// Decodes an op log from raw bytes (fuzz-friendly deterministic entry point);
    /// invalid UTF-8 or JSON is refused with a typed error and never panics.
    pub fn import_bytes(raw: &[u8]) -> SyncResult<Self> {
        let text = std::str::from_utf8(raw)
            .map_err(|error| SyncError::InvalidOpLog(format!("op log is not UTF-8: {error}")))?;
        Self::import_json(text)
    }

    /// Canonical JSON export of the entries the checkpoint does not cover.
    pub fn export_delta_json(&self, checkpoint: &VersionVector) -> SyncResult<String> {
        encode_entries(&self.delta_since(checkpoint))
    }

    /// Entries whose stamp is not covered by `checkpoint`.
    pub fn delta_since(&self, checkpoint: &VersionVector) -> Vec<OpEntry> {
        self.entries
            .iter()
            .filter(|entry| !checkpoint.covers_counter(&entry.stamp.actor, entry.stamp.counter))
            .cloned()
            .collect()
    }

    /// Compacts the log: drops every entry covered by the version-vector
    /// `checkpoint` and keeps the rest. State and conflicts live outside the log,
    /// so compaction never deletes a record.
    pub fn compact(&mut self, checkpoint: &VersionVector) -> CompactionReport {
        let before = self.entries.len();
        self.entries
            .retain(|entry| !checkpoint.covers_counter(&entry.stamp.actor, entry.stamp.counter));
        let retained = self.entries.len();
        CompactionReport {
            removed: before - retained,
            retained,
        }
    }
}

pub(crate) fn encode_entries(entries: &[OpEntry]) -> SyncResult<String> {
    serde_json::to_string(entries)
        .map_err(|error| SyncError::Serialization(format!("cannot encode op log: {error}")))
}

pub(crate) fn decode_entries(raw: &str) -> SyncResult<Vec<OpEntry>> {
    serde_json::from_str::<Vec<OpEntry>>(raw)
        .map_err(|error| SyncError::InvalidOpLog(format!("cannot decode op log: {error}")))
}
