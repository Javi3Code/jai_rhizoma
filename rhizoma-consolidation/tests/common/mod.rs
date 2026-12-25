//! Shared builders for the `rhizoma-consolidation` integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

use rhizoma_ai::{
    CapabilityKind, Completer, Completion, CompletionRequest, ProviderError, ProviderKind,
    ProviderResult,
};
use rhizoma_consolidation::{AgentPrincipal, ConsolidationPolicy};
use rhizoma_domain::{
    AgentId, BiTemporal, Clock, DomainError, DomainResult, EntityKey, EpisodicBody, Granularity,
    KindBody, MemoryId, MemoryKind, MemoryRecord, MemoryRepository, RecordQuery, Scope,
    SemanticBody, SourceRef, TimeRange, Timestamp,
};

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

pub fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

pub fn entity(raw: &str) -> EntityKey {
    EntityKey::new(raw).expect("valid entity key")
}

pub fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

pub fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("valid source")
}

pub fn principal(raw: &str) -> AgentPrincipal {
    AgentPrincipal::new(agent(raw))
}

pub fn private_scope(owner: &str) -> Scope {
    Scope::Private(agent(owner))
}

/// A valid `Active` semantic record owned by `owner` in a private scope.
pub fn semantic_record(id_raw: &str, content: &str, owner: &str, created_ms: i64) -> MemoryRecord {
    record_of_kind(
        id_raw,
        content,
        MemoryKind::Semantic,
        owner,
        created_ms,
    )
}

/// A valid `Active` episodic record owned by `owner` in a private scope.
pub fn episodic_record(
    id_raw: &str,
    content: &str,
    owner: &str,
    created_ms: i64,
    tags: &[&str],
) -> MemoryRecord {
    let mut record = record_of_kind(id_raw, content, MemoryKind::Episodic, owner, created_ms);
    for tag in tags {
        record.tags.insert((*tag).to_string());
    }
    record.validate().expect("valid episodic record");
    record
}

fn record_of_kind(
    id_raw: &str,
    content: &str,
    kind: MemoryKind,
    owner: &str,
    created_ms: i64,
) -> MemoryRecord {
    let body = match kind {
        MemoryKind::Episodic => KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![agent(owner)],
                vec![content.to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        _ => KindBody::Semantic(
            SemanticBody::new(id_raw, content, Some("domain".to_string()))
                .expect("valid semantic body"),
        ),
    };
    MemoryRecord::new(
        id(id_raw),
        content,
        kind,
        body,
        private_scope(owner),
        agent(owner),
        source(),
        ts(created_ms),
    )
    .expect("valid record")
}

pub fn with_tags(mut record: MemoryRecord, tags: &[&str]) -> MemoryRecord {
    for tag in tags {
        record.tags.insert((*tag).to_string());
    }
    record
}

pub fn with_entities(mut record: MemoryRecord, entities: &[&str]) -> MemoryRecord {
    for key in entities {
        record.entities.insert(entity(key));
    }
    record
}

pub fn with_importance(mut record: MemoryRecord, importance: f64) -> MemoryRecord {
    record.importance = importance;
    record.validate().expect("valid record");
    record
}

/// Sets the record's event-time window on the world axis.
pub fn with_event_time(
    mut record: MemoryRecord,
    start_ms: Option<i64>,
    end_ms: Option<i64>,
) -> MemoryRecord {
    let range = TimeRange::new(
        start_ms.map(ts),
        end_ms.map(ts),
        Granularity::Millisecond,
    )
    .expect("valid event time range");
    record.bi_temporal.event_time = Some(range);
    record.validate().expect("valid record");
    record
}

/// Sets the record's own validity window.
pub fn with_record_time(mut record: MemoryRecord, record_ms: i64) -> MemoryRecord {
    record.bi_temporal = BiTemporal::new(ts(record_ms));
    record.updated_at = ts(record_ms.max(record.created_at.millis()));
    record.validate().expect("valid record");
    record
}

/// Closes a record at `at_ms` (status `Superseded`) keeping its history window.
pub fn closed_at(mut record: MemoryRecord, at_ms: i64) -> MemoryRecord {
    let at = ts(at_ms);
    record.bi_temporal = record
        .bi_temporal
        .invalidate(at)
        .expect("can invalidate open record");
    record.bi_temporal.record_time = at;
    record.status = rhizoma_domain::MemoryStatus::Superseded;
    if at > record.updated_at {
        record.updated_at = at;
    }
    record.validate().expect("valid closed record");
    record
}

pub fn enabled_policy() -> ConsolidationPolicy {
    ConsolidationPolicy::enabled_default()
}

/// Records `record` in `other` with the append-only stamps cleared for
/// comparison: `updated_at` and `bi_temporal.record_time` are the two fields
/// the store necessarily moves forward.
pub fn restored_matches(restored: &MemoryRecord, previous: &MemoryRecord) -> bool {
    restored.id == previous.id
        && restored.content == previous.content
        && restored.kind == previous.kind
        && restored.scope == previous.scope
        && restored.owner == previous.owner
        && restored.provenance == previous.provenance
        && restored.created_at == previous.created_at
        && restored.confidence == previous.confidence
        && restored.importance == previous.importance
        && restored.tags == previous.tags
        && restored.entities == previous.entities
        && restored.relations == previous.relations
        && restored.references == previous.references
        && restored.status == previous.status
        && restored.metadata == previous.metadata
        && restored.retention_policy == previous.retention_policy
        && restored.body == previous.body
        && restored.bi_temporal.event_time == previous.bi_temporal.event_time
        && restored.bi_temporal.valid_from == previous.bi_temporal.valid_from
        && restored.bi_temporal.valid_until == previous.bi_temporal.valid_until
        && restored.bi_temporal.invalidated_at == previous.bi_temporal.invalidated_at
}

/// A clock whose instant the test moves explicitly.
pub struct StepClock {
    millis: AtomicI64,
}

impl StepClock {
    pub fn new(millis: i64) -> Self {
        Self {
            millis: AtomicI64::new(millis),
        }
    }

    pub fn set(&self, millis: i64) {
        self.millis.store(millis, Ordering::SeqCst);
    }

    pub fn advance(&self, delta_ms: i64) {
        self.millis.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for StepClock {
    fn now(&self) -> Timestamp {
        ts(self.millis.load(Ordering::SeqCst))
    }
}

/// In-memory [`MemoryRepository`] enforcing the append-only record-time rule
/// of the canonical store, with an optional injected `put` failure.
pub struct TestRepository {
    records: Mutex<BTreeMap<MemoryId, MemoryRecord>>,
    fail_put_at: Mutex<Option<usize>>,
    puts: Mutex<usize>,
}

impl TestRepository {
    pub fn new() -> Self {
        Self {
            records: Mutex::new(BTreeMap::new()),
            fail_put_at: Mutex::new(None),
            puts: Mutex::new(0),
        }
    }

    pub fn seeded(records: &[MemoryRecord]) -> Self {
        let repository = Self::new();
        for record in records {
            repository
                .put(record)
                .expect("seed records have strictly increasing record time per id");
        }
        repository
    }

    /// Makes the `n`-th `put` call (1-based) fail with a storage-style error.
    pub fn fail_put_at(&self, nth: usize) {
        *self.fail_put_at.lock().expect("lock") = Some(nth);
    }

    pub fn put_count(&self) -> usize {
        *self.puts.lock().expect("lock")
    }

    pub fn snapshot(&self) -> BTreeMap<MemoryId, MemoryRecord> {
        self.records.lock().expect("lock").clone()
    }
}

impl Default for TestRepository {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryRepository for TestRepository {
    fn get(&self, id: &MemoryId) -> DomainResult<Option<MemoryRecord>> {
        Ok(self.records.lock().expect("lock").get(id).cloned())
    }

    fn put(&self, record: &MemoryRecord) -> DomainResult<()> {
        record.validate()?;
        let mut puts = self.puts.lock().expect("lock");
        *puts += 1;
        let index = *puts;
        let fail_at = *self.fail_put_at.lock().expect("lock");
        if fail_at == Some(index) {
            return Err(DomainError::Serialization(
                "injected put failure".to_string(),
            ));
        }
        let mut records = self.records.lock().expect("lock");
        if let Some(existing) = records.get(&record.id) {
            if record.bi_temporal.record_time <= existing.bi_temporal.record_time {
                return Err(DomainError::InvalidInvalidation(format!(
                    "record time {} does not advance past {} for {}",
                    record.bi_temporal.record_time.millis(),
                    existing.bi_temporal.record_time.millis(),
                    record.id
                )));
            }
        }
        records.insert(record.id.clone(), record.clone());
        Ok(())
    }

    fn delete(&self, id: &MemoryId) -> DomainResult<bool> {
        Ok(self.records.lock().expect("lock").remove(id).is_some())
    }

    fn list(&self, query: &RecordQuery) -> DomainResult<Vec<MemoryRecord>> {
        let mut records: Vec<MemoryRecord> = self
            .records
            .lock()
            .expect("lock")
            .values()
            .filter(|record| {
                (query.kinds.is_empty() || query.kinds.contains(&record.kind))
                    && query.status.is_none_or(|status| status == record.status)
                    && query
                        .agent
                        .as_ref()
                        .is_none_or(|agent| record.scope.can_read(agent))
            })
            .cloned()
            .collect();
        records.sort_by(|left, right| {
            (left.created_at.millis(), left.id.as_str())
                .cmp(&(right.created_at.millis(), right.id.as_str()))
        });
        if let Some(limit) = query.limit {
            records.truncate(limit);
        }
        Ok(records)
    }
}

/// A deterministic injected completer for the summary path.
pub enum FakeCompleter {
    Reply(String),
    Fail,
    Blank,
    Unavailable,
}

impl FakeCompleter {
    fn complete_reply(&self) -> ProviderResult<Completion> {
        match self {
            Self::Reply(text) => Ok(Completion {
                text: text.clone(),
                finish_reason: "stop".to_string(),
            }),
            Self::Blank => Ok(Completion {
                text: "   ".to_string(),
                finish_reason: "stop".to_string(),
            }),
            Self::Fail | Self::Unavailable => Err(ProviderError::Transport {
                capability: CapabilityKind::Complete,
                detail: "injected failure".to_string(),
            }),
        }
    }
}

impl Completer for FakeCompleter {
    fn kind(&self) -> ProviderKind {
        ProviderKind::LoopbackHttp
    }

    fn name(&self) -> String {
        "test-completer".to_string()
    }

    fn is_available(&self) -> bool {
        !matches!(self, Self::Unavailable)
    }

    fn complete(&self, _request: &CompletionRequest) -> ProviderResult<Completion> {
        self.complete_reply()
    }
}
