//! Shared builders for the `rhizoma-context` integration tests.

#![allow(dead_code)]

use rhizoma_context::ContextItem;
use rhizoma_domain::{
    AgentId, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp, WorkingBody,
};

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

pub fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

pub fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

pub fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("valid source")
}

/// A plain context item with an id, a title and a score.
pub fn item(id_raw: &str, title: &str, content: &str, score: f64) -> ContextItem {
    ContextItem::new(content)
        .with_id(id(id_raw))
        .with_title(title)
        .with_score(score)
}

/// A content-only item: no id, no title, only its rendered text is charged.
pub fn plain(content: &str, score: f64) -> ContextItem {
    ContextItem::new(content).with_score(score)
}

/// An episode item: the default compactable kind, with its tags.
pub fn episode(id_raw: &str, title: &str, content: &str, tags: &[&str]) -> ContextItem {
    ContextItem::new(content)
        .with_id(id(id_raw))
        .with_title(title)
        .with_kind("episode")
        .with_tags(tags.iter().map(|tag| (*tag).to_string()).collect())
}

/// A valid episodic `MemoryRecord` owned by `owner`.
pub fn episodic_record(
    id_raw: &str,
    content: &str,
    scope: Scope,
    owner: &str,
    created_ms: i64,
) -> MemoryRecord {
    MemoryRecord::new(
        id(id_raw),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![agent(owner)],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        scope,
        agent(owner),
        source(),
        ts(created_ms),
    )
    .expect("valid episodic record")
}

/// A valid working-memory (kind F) `MemoryRecord` whose `updated_at` is
/// `updated_ms`.
#[allow(clippy::too_many_arguments)]
pub fn working_record(
    id_raw: &str,
    content: &str,
    session: &str,
    ttl_ms: u64,
    token_budget: u32,
    scope: Scope,
    owner: &str,
    updated_ms: i64,
) -> MemoryRecord {
    let mut record = MemoryRecord::new(
        id(id_raw),
        content,
        MemoryKind::Working,
        KindBody::Working(
            WorkingBody::new(session, ttl_ms, token_budget).expect("valid working body"),
        ),
        scope,
        agent(owner),
        source(),
        ts(updated_ms),
    )
    .expect("valid working record");
    record.updated_at = ts(updated_ms);
    record
}
