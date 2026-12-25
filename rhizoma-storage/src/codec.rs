//! Row codec between [`rhizoma_domain::MemoryRecord`] and the canonical tables.
//!
//! `records` stores the decomposed, queryable projection (one column per record
//! field plus the bi-temporal millisecond fields, the version and the content
//! fingerprint). `record_history` stores the full canonical JSON snapshot of
//! every version so as-of reconstruction never depends on the current row.

use std::collections::BTreeSet;

use rhizoma_domain::{
    AgentId, BiTemporal, EntityKey, Granularity, KindBody, MemoryId, MemoryKind, MemoryRecord,
    MemoryStatus, Provenance, Relation, RetentionPolicy, Scope, SourceRef, TimeRange, Timestamp,
};
use rusqlite::Row;
use rusqlite::types::Value;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{StorageError, StorageResult};

/// Column list of `records`, in the exact order used by every SQL statement and
/// by [`RecordRow::from_row`].
pub(crate) const RECORD_COLUMNS: [&str; 28] = [
    "id",
    "content",
    "kind",
    "scope",
    "owner",
    "provenance",
    "source",
    "created_at_ms",
    "updated_at_ms",
    "record_time_ms",
    "event_start_ms",
    "event_end_ms",
    "event_granularity",
    "valid_from_ms",
    "valid_until_ms",
    "invalidated_at_ms",
    "confidence",
    "importance",
    "tags",
    "entities",
    "relations",
    "references_json",
    "status",
    "metadata",
    "retention",
    "body",
    "version",
    "content_fingerprint",
];

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64-bit hash: deterministic, dependency-free content fingerprint.
pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn to_json<T: Serialize>(value: &T, field: &str) -> StorageResult<String> {
    serde_json::to_string(value)
        .map_err(|error| StorageError::InvalidInput(format!("cannot serialize {field}: {error}")))
}

fn from_json<T: DeserializeOwned>(raw: &str, field: &str) -> StorageResult<T> {
    serde_json::from_str(raw)
        .map_err(|error| StorageError::Integrity(format!("corrupt {field} column: {error}")))
}

fn kind_from_name(raw: &str) -> StorageResult<MemoryKind> {
    MemoryKind::ALL
        .into_iter()
        .find(|kind| kind.as_str() == raw)
        .ok_or_else(|| StorageError::Integrity(format!("unknown record kind {raw:?}")))
}

fn status_from_name(raw: &str) -> StorageResult<MemoryStatus> {
    MemoryStatus::ALL
        .into_iter()
        .find(|status| status.as_str() == raw)
        .ok_or_else(|| StorageError::Integrity(format!("unknown record status {raw:?}")))
}

fn granularity_name(granularity: Granularity) -> &'static str {
    match granularity {
        Granularity::Instant => "instant",
        Granularity::Millisecond => "millisecond",
        Granularity::Second => "second",
        Granularity::Minute => "minute",
        Granularity::Hour => "hour",
        Granularity::Day => "day",
        Granularity::Month => "month",
        Granularity::Year => "year",
    }
}

fn granularity_from_name(raw: &str) -> StorageResult<Granularity> {
    match raw {
        "instant" => Ok(Granularity::Instant),
        "millisecond" => Ok(Granularity::Millisecond),
        "second" => Ok(Granularity::Second),
        "minute" => Ok(Granularity::Minute),
        "hour" => Ok(Granularity::Hour),
        "day" => Ok(Granularity::Day),
        "month" => Ok(Granularity::Month),
        "year" => Ok(Granularity::Year),
        other => Err(StorageError::Integrity(format!(
            "unknown event-time granularity {other:?}"
        ))),
    }
}

fn timestamp_from_ms(millis: i64, field: &str) -> StorageResult<Timestamp> {
    Timestamp::from_millis(millis)
        .map_err(|error| StorageError::Integrity(format!("invalid {field}: {error}")))
}

fn optional_timestamp(millis: Option<i64>, field: &str) -> StorageResult<Option<Timestamp>> {
    match millis {
        None => Ok(None),
        Some(millis) => Ok(Some(timestamp_from_ms(millis, field)?)),
    }
}

/// Full canonical JSON snapshot of a record, used by `record_history`.
pub(crate) fn record_snapshot(record: &MemoryRecord) -> StorageResult<String> {
    to_json(record, "record snapshot")
}

/// Decodes and re-validates a history snapshot.
pub(crate) fn record_from_snapshot(raw: &str) -> StorageResult<MemoryRecord> {
    let record: MemoryRecord = from_json(raw, "history snapshot")?;
    record.validate().map_err(|error| {
        StorageError::Integrity(format!(
            "history snapshot violates record invariants: {error}"
        ))
    })?;
    Ok(record)
}

/// Content fingerprint of a record: FNV-1a over its canonical JSON snapshot.
pub(crate) fn record_fingerprint(record: &MemoryRecord) -> StorageResult<i64> {
    Ok(fnv1a(record_snapshot(record)?.as_bytes()) as i64)
}

/// One row of `records`, the current-state projection of a [`MemoryRecord`].
#[derive(Debug, Clone)]
pub(crate) struct RecordRow {
    pub id: String,
    pub content: String,
    pub kind: String,
    pub scope: String,
    pub owner: String,
    pub provenance: String,
    pub source: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub record_time_ms: i64,
    pub event_start_ms: Option<i64>,
    pub event_end_ms: Option<i64>,
    pub event_granularity: Option<String>,
    pub valid_from_ms: Option<i64>,
    pub valid_until_ms: Option<i64>,
    pub invalidated_at_ms: Option<i64>,
    pub confidence: f64,
    pub importance: f64,
    pub tags: String,
    pub entities: String,
    pub relations: String,
    pub references_json: String,
    pub status: String,
    pub metadata: String,
    pub retention: String,
    pub body: String,
    pub version: i64,
    pub content_fingerprint: i64,
}

impl RecordRow {
    /// Projects a record into the canonical row shape.
    pub(crate) fn from_record(
        record: &MemoryRecord,
        version: i64,
        content_fingerprint: i64,
    ) -> StorageResult<Self> {
        let (event_start_ms, event_end_ms, event_granularity) = match &record.bi_temporal.event_time
        {
            Some(range) => (
                range.start.map(Timestamp::millis),
                range.end.map(Timestamp::millis),
                Some(granularity_name(range.granularity).to_string()),
            ),
            None => (None, None, None),
        };
        Ok(Self {
            id: record.id.as_str().to_string(),
            content: record.content.clone(),
            kind: record.kind.as_str().to_string(),
            scope: to_json(&record.scope, "scope")?,
            owner: record.owner.as_str().to_string(),
            provenance: to_json(&record.provenance, "provenance")?,
            source: to_json(&record.provenance.source, "source")?,
            created_at_ms: record.created_at.millis(),
            updated_at_ms: record.updated_at.millis(),
            record_time_ms: record.bi_temporal.record_time.millis(),
            event_start_ms,
            event_end_ms,
            event_granularity,
            valid_from_ms: record.bi_temporal.valid_from.map(Timestamp::millis),
            valid_until_ms: record.bi_temporal.valid_until.map(Timestamp::millis),
            invalidated_at_ms: record.bi_temporal.invalidated_at.map(Timestamp::millis),
            confidence: record.confidence,
            importance: record.importance,
            tags: to_json(&record.tags, "tags")?,
            entities: to_json(&record.entities, "entities")?,
            relations: to_json(&record.relations, "relations")?,
            references_json: to_json(&record.references, "references")?,
            status: record.status.as_str().to_string(),
            metadata: to_json(&record.metadata, "metadata")?,
            retention: to_json(&record.retention_policy, "retention")?,
            body: to_json(&record.body, "body")?,
            version,
            content_fingerprint,
        })
    }

    /// Reads a `records` row selected with [`RECORD_COLUMNS`] order.
    pub(crate) fn from_row(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            content: row.get(1)?,
            kind: row.get(2)?,
            scope: row.get(3)?,
            owner: row.get(4)?,
            provenance: row.get(5)?,
            source: row.get(6)?,
            created_at_ms: row.get(7)?,
            updated_at_ms: row.get(8)?,
            record_time_ms: row.get(9)?,
            event_start_ms: row.get(10)?,
            event_end_ms: row.get(11)?,
            event_granularity: row.get(12)?,
            valid_from_ms: row.get(13)?,
            valid_until_ms: row.get(14)?,
            invalidated_at_ms: row.get(15)?,
            confidence: row.get(16)?,
            importance: row.get(17)?,
            tags: row.get(18)?,
            entities: row.get(19)?,
            relations: row.get(20)?,
            references_json: row.get(21)?,
            status: row.get(22)?,
            metadata: row.get(23)?,
            retention: row.get(24)?,
            body: row.get(25)?,
            version: row.get(26)?,
            content_fingerprint: row.get(27)?,
        })
    }

    /// SQL bindings for an insert/upsert, in [`RECORD_COLUMNS`] order.
    pub(crate) fn sql_values(&self) -> Vec<Value> {
        vec![
            Value::Text(self.id.clone()),
            Value::Text(self.content.clone()),
            Value::Text(self.kind.clone()),
            Value::Text(self.scope.clone()),
            Value::Text(self.owner.clone()),
            Value::Text(self.provenance.clone()),
            Value::Text(self.source.clone()),
            Value::Integer(self.created_at_ms),
            Value::Integer(self.updated_at_ms),
            Value::Integer(self.record_time_ms),
            self.event_start_ms.map_or(Value::Null, Value::Integer),
            self.event_end_ms.map_or(Value::Null, Value::Integer),
            self.event_granularity
                .clone()
                .map_or(Value::Null, Value::Text),
            self.valid_from_ms.map_or(Value::Null, Value::Integer),
            self.valid_until_ms.map_or(Value::Null, Value::Integer),
            self.invalidated_at_ms.map_or(Value::Null, Value::Integer),
            Value::Real(self.confidence),
            Value::Real(self.importance),
            Value::Text(self.tags.clone()),
            Value::Text(self.entities.clone()),
            Value::Text(self.relations.clone()),
            Value::Text(self.references_json.clone()),
            Value::Text(self.status.clone()),
            Value::Text(self.metadata.clone()),
            Value::Text(self.retention.clone()),
            Value::Text(self.body.clone()),
            Value::Integer(self.version),
            Value::Integer(self.content_fingerprint),
        ]
    }

    /// Rebuilds the canonical record from the row and re-validates it.
    pub(crate) fn to_record(&self) -> StorageResult<MemoryRecord> {
        let event_time = match (
            &self.event_granularity,
            self.event_start_ms,
            self.event_end_ms,
        ) {
            (None, None, None) => None,
            (None, _, _) => {
                return Err(StorageError::Integrity(
                    "event time bounds without a granularity".to_string(),
                ));
            }
            (Some(granularity), start, end) => Some(TimeRange {
                start: optional_timestamp(start, "event_start_ms")?,
                end: optional_timestamp(end, "event_end_ms")?,
                granularity: granularity_from_name(granularity)?,
            }),
        };
        let provenance: Provenance = from_json(&self.provenance, "provenance")?;
        let source: SourceRef = from_json(&self.source, "source")?;
        if source != provenance.source {
            return Err(StorageError::Integrity(
                "source projection does not match the provenance chain".to_string(),
            ));
        }
        let bi_temporal = BiTemporal {
            event_time,
            record_time: timestamp_from_ms(self.record_time_ms, "record_time_ms")?,
            valid_from: optional_timestamp(self.valid_from_ms, "valid_from_ms")?,
            valid_until: optional_timestamp(self.valid_until_ms, "valid_until_ms")?,
            invalidated_at: optional_timestamp(self.invalidated_at_ms, "invalidated_at_ms")?,
        };
        let record = MemoryRecord {
            id: MemoryId::new(self.id.clone())
                .map_err(|error| StorageError::Integrity(format!("invalid record id: {error}")))?,
            content: self.content.clone(),
            kind: kind_from_name(&self.kind)?,
            scope: from_json::<Scope>(&self.scope, "scope")?,
            owner: AgentId::new(self.owner.clone())
                .map_err(|error| StorageError::Integrity(format!("invalid owner: {error}")))?,
            provenance,
            created_at: timestamp_from_ms(self.created_at_ms, "created_at_ms")?,
            updated_at: timestamp_from_ms(self.updated_at_ms, "updated_at_ms")?,
            bi_temporal,
            confidence: self.confidence,
            importance: self.importance,
            tags: from_json::<BTreeSet<String>>(&self.tags, "tags")?,
            entities: from_json::<BTreeSet<EntityKey>>(&self.entities, "entities")?,
            relations: from_json::<Vec<Relation>>(&self.relations, "relations")?,
            references: from_json::<Vec<MemoryId>>(&self.references_json, "references_json")?,
            status: status_from_name(&self.status)?,
            metadata: from_json::<serde_json::Map<String, serde_json::Value>>(
                &self.metadata,
                "metadata",
            )?,
            retention_policy: from_json::<RetentionPolicy>(&self.retention, "retention")?,
            body: from_json::<KindBody>(&self.body, "body")?,
        };
        record.validate().map_err(|error| {
            StorageError::Integrity(format!(
                "record {} violates its invariants: {error}",
                self.id
            ))
        })?;
        Ok(record)
    }
}
