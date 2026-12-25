//! Shared helpers for the `rhizoma-storage` integration tests.

// Each integration test binary uses a different subset of these helpers.
#![allow(dead_code)]

use rhizoma_domain::{
    AgentId, EntityKey, EpisodicBody, KindBody, MemoryId, MemoryRecord, MemoryStatus,
    MetamemoryBody, ProceduralBody, ProspectiveBody, RelationKind, RelationalBody, SemanticBody,
    SourceRef, TemporalBody, TemporalState, Timestamp, WorkingBody,
};

pub fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid record id")
}

pub fn entity(raw: &str) -> EntityKey {
    EntityKey::new(raw).expect("valid entity key")
}

pub fn ts(ms: i64) -> Timestamp {
    Timestamp::from_millis(ms).expect("valid timestamp")
}

pub fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("valid source")
}

/// A minimal, valid `Semantic` record recorded at `at_ms`.
pub fn record(id_raw: &str, content: &str, at_ms: i64) -> MemoryRecord {
    let at = ts(at_ms);
    let mut record = MemoryRecord::new(
        id(id_raw),
        content,
        rhizoma_domain::MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new("concept", format!("definition of {content}"), None).unwrap(),
        ),
        rhizoma_domain::Scope::Global,
        agent("agent:test"),
        source(),
        at,
    )
    .expect("valid record");
    record.bi_temporal.record_time = at;
    record.updated_at = at;
    record.validate().expect("valid record");
    record
}

/// A `Semantic` record with a fresh `record_time` at `at_ms`, keeping the given id.
pub fn version(id_raw: &str, content: &str, at_ms: i64) -> MemoryRecord {
    record(id_raw, content, at_ms)
}

/// One fully populated record per memory kind (A–H): every optional field is set
/// so the round-trip test covers the whole canonical shape.
pub fn record_of_every_kind(index: usize) -> MemoryRecord {
    use rhizoma_domain::{
        Granularity, MemoryKind, Relation, RetentionClass, RetentionPolicy, Scope, TimeRange,
    };
    use std::time::Duration;

    let kind = MemoryKind::ALL[index];
    let body = match kind {
        MemoryKind::Episodic => KindBody::Episodic(
            EpisodicBody::new(
                format!("session-{index}"),
                vec![agent("agent:ada"), agent("agent:grace")],
                vec!["first turn".to_string(), "second turn".to_string()],
                Some("derived gist".to_string()),
            )
            .unwrap(),
        ),
        MemoryKind::Semantic => KindBody::Semantic(
            SemanticBody::new(
                "rust-edition",
                "edition 2024",
                Some("preferences".to_string()),
            )
            .unwrap(),
        ),
        MemoryKind::Procedural => KindBody::Procedural(
            ProceduralBody::new(
                vec!["build".to_string(), "test".to_string()],
                vec!["cargo available".to_string()],
                Some("green suite".to_string()),
            )
            .unwrap(),
        ),
        MemoryKind::Temporal => KindBody::Temporal(
            TemporalBody::new(vec![
                TemporalState::new("draft", Some(ts(1_000)), Some(ts(2_000))),
                TemporalState::new("final", Some(ts(2_000)), None),
            ])
            .unwrap(),
        ),
        MemoryKind::Prospective => KindBody::Prospective(
            ProspectiveBody::new(
                "pending",
                Some(ts(9_000)),
                Some("release".to_string()),
                None,
            )
            .unwrap(),
        ),
        MemoryKind::Working => {
            KindBody::Working(WorkingBody::new("session-working", 60_000, 2048).unwrap())
        }
        MemoryKind::Relational => KindBody::Relational(
            RelationalBody::new(
                (entity("person:ada"), entity("project:rhizoma")),
                RelationKind::InProject,
            )
            .unwrap(),
        ),
        MemoryKind::Metamemory => KindBody::Metamemory(
            MetamemoryBody::new(
                vec!["rust".to_string()],
                vec!["quantum gravity".to_string()],
                Some(0.25),
                Vec::new(),
            )
            .unwrap(),
        ),
    };
    let at = ts(10_000 + index as i64 * 1_000);
    let mut record = MemoryRecord::new(
        id(&format!("rec-{index}")),
        format!("content {index}"),
        kind,
        body,
        Scope::Private(agent("agent:ada")),
        agent("agent:ada"),
        source(),
        at,
    )
    .unwrap();
    record.updated_at = ts(20_000 + index as i64);
    record.bi_temporal.record_time = ts(20_000 + index as i64);
    record.bi_temporal.event_time =
        Some(TimeRange::new(Some(ts(1_000)), Some(ts(5_000)), Granularity::Hour).unwrap());
    record.bi_temporal = record
        .bi_temporal
        .with_validity(Some(ts(3_000)), Some(ts(8_000)))
        .unwrap();
    record.confidence = 0.8125;
    record.importance = 0.3125;
    record.tags.insert("alpha".to_string());
    record.tags.insert("beta".to_string());
    record.entities.insert(entity("person:ada"));
    record.entities.insert(entity("project:rhizoma"));
    record.relations.push(
        Relation::new(
            id(&format!("rec-{index}")),
            id("rec-0"),
            RelationKind::Mentions,
            0.75,
            source(),
        )
        .unwrap(),
    );
    record.references.push(id("rec-0"));
    record
        .metadata
        .insert("note".to_string(), serde_json::json!("metadata value"));
    record
        .metadata
        .insert("count".to_string(), serde_json::json!(3));
    record.retention_policy = RetentionPolicy::new(
        RetentionClass::Ephemeral,
        Some(Duration::from_millis(60_000)),
        Some(Duration::from_millis(30_000)),
    )
    .unwrap();
    record.status = MemoryStatus::Active;
    record.validate().expect("fully populated record is valid");
    record
}

/// Path of a SQLite sidecar (`-wal`, `-shm`).
pub fn sidecar(path: &std::path::Path, suffix: &str) -> std::path::PathBuf {
    let mut raw = path.as_os_str().to_os_string();
    raw.push(suffix);
    std::path::PathBuf::from(raw)
}
