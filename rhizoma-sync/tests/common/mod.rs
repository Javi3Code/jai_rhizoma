//! Shared helpers for the `rhizoma-sync` integration tests.
#![allow(dead_code)]

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef,
    Timestamp,
};

pub fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid record id")
}

pub fn ts(ms: i64) -> Timestamp {
    Timestamp::from_millis(ms).expect("valid timestamp")
}

pub fn record(id_raw: &str, content: &str) -> MemoryRecord {
    let at = ts(1_000);
    let body = SemanticBody::new("concept", format!("definition of {content}"), None)
        .expect("valid semantic body");
    let mut record = MemoryRecord::new(
        id(id_raw),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        Scope::Global,
        agent("agent:a"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        at,
    )
    .expect("valid record");
    record.bi_temporal.record_time = at;
    record.validate().expect("valid record");
    record
}
