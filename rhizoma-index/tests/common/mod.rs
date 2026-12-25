//! Shared helpers for the `rhizoma-index` integration tests.

#![allow(dead_code)]

use std::collections::BTreeSet;

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef,
    Timestamp,
};

pub fn ts(ms: i64) -> Timestamp {
    Timestamp::from_millis(ms).expect("valid timestamp")
}

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

/// A valid `Semantic` record with canonical `content`, normalized `tags` and a
/// deterministic `updated_at` instant.
pub fn record(id_raw: &str, content: &str, tags: &[&str], updated_at_ms: i64) -> MemoryRecord {
    let at = ts(updated_at_ms);
    let mut record = MemoryRecord::new(
        id(id_raw),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new("concept", format!("definition of {id_raw}"), None)
                .expect("valid semantic body"),
        ),
        Scope::Global,
        AgentId::new("agent:test").expect("valid agent id"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        at,
    )
    .expect("valid record");
    record.tags = tags
        .iter()
        .map(|tag| (*tag).to_string())
        .collect::<BTreeSet<_>>();
    record.validate().expect("valid record");
    record
}
