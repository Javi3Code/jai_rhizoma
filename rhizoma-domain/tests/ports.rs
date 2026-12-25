use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_domain::record::{
    EpisodicBody, KindBody, MetamemoryBody, ProceduralBody, ProspectiveBody, RelationalBody,
    SemanticBody, TemporalBody, TemporalState, WorkingBody,
};
use rhizoma_domain::{
    AgentId, Clock, DomainResult, EntityKey, FixedClock, IdGenerator, MemoryId, MemoryKind,
    MemoryRecord, MemoryRepository, MemoryStatus, RecordQuery, RelationKind, Scope, SourceRef,
    Timestamp,
};

struct SequentialIds {
    next: AtomicU64,
}

impl IdGenerator for SequentialIds {
    fn next_id(&self) -> MemoryId {
        let value = self.next.fetch_add(1, Ordering::SeqCst);
        MemoryId::new(format!("mem-{value}")).expect("generated id is valid")
    }
}

#[derive(Default)]
struct InMemoryRepository {
    records: Mutex<BTreeMap<MemoryId, MemoryRecord>>,
}

impl MemoryRepository for InMemoryRepository {
    fn get(&self, id: &MemoryId) -> DomainResult<Option<MemoryRecord>> {
        let records = self.records.lock().expect("repository lock");
        Ok(records.get(id).cloned())
    }

    fn put(&self, record: &MemoryRecord) -> DomainResult<()> {
        let mut records = self.records.lock().expect("repository lock");
        records.insert(record.id.clone(), record.clone());
        Ok(())
    }

    fn delete(&self, id: &MemoryId) -> DomainResult<bool> {
        let mut records = self.records.lock().expect("repository lock");
        Ok(records.remove(id).is_some())
    }

    fn list(&self, query: &RecordQuery) -> DomainResult<Vec<MemoryRecord>> {
        let records = self.records.lock().expect("repository lock");
        let mut out: Vec<MemoryRecord> = records
            .values()
            .filter(|record| query.kinds.is_empty() || query.kinds.contains(&record.kind))
            .filter(|record| query.status.is_none_or(|status| record.status == status))
            .filter(|record| {
                query
                    .agent
                    .as_ref()
                    .is_none_or(|agent| record.scope.can_read(agent))
            })
            .cloned()
            .collect();
        if let Some(limit) = query.limit {
            out.truncate(limit);
        }
        Ok(out)
    }
}

fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

fn agent(name: &str) -> AgentId {
    AgentId::new(name).expect("valid agent")
}

fn body_for(kind: MemoryKind) -> KindBody {
    let agent = agent("body-agent");
    match kind {
        MemoryKind::Episodic => KindBody::Episodic(
            EpisodicBody::new("session-1", vec![agent], Vec::new(), None)
                .expect("valid episodic body"),
        ),
        MemoryKind::Semantic => KindBody::Semantic(
            SemanticBody::new("concept", "definition", None).expect("valid semantic body"),
        ),
        MemoryKind::Procedural => KindBody::Procedural(
            ProceduralBody::new(vec!["step".to_string()], Vec::new(), None)
                .expect("valid procedural body"),
        ),
        MemoryKind::Temporal => KindBody::Temporal(
            TemporalBody::new(vec![TemporalState::new("state", None, None)])
                .expect("valid temporal body"),
        ),
        MemoryKind::Prospective => KindBody::Prospective(
            ProspectiveBody::new("pending", Some(ts(500)), None, None)
                .expect("valid prospective body"),
        ),
        MemoryKind::Working => KindBody::Working(
            WorkingBody::new("session-1", 30_000, 1_024).expect("valid working body"),
        ),
        MemoryKind::Relational => KindBody::Relational(
            RelationalBody::new(
                (
                    EntityKey::new("person:ada").expect("valid key"),
                    EntityKey::new("project:rhizoma").expect("valid key"),
                ),
                RelationKind::InProject,
            )
            .expect("valid relational body"),
        ),
        MemoryKind::Metamemory => KindBody::Metamemory(
            MetamemoryBody::new(Vec::new(), Vec::new(), None, Vec::new())
                .expect("valid metamemory body"),
        ),
    }
}

fn record(id: &str, kind: MemoryKind, scope: Scope, owner: AgentId, created: i64) -> MemoryRecord {
    MemoryRecord::new(
        MemoryId::new(id).expect("valid id"),
        format!("content for {id}"),
        kind,
        body_for(kind),
        scope,
        owner,
        SourceRef::new("local", None, None).expect("valid source"),
        ts(created),
    )
    .expect("valid record")
}

#[test]
fn clock_and_id_generator_are_usable_as_trait_objects() {
    let clock: Box<dyn Clock> = Box::new(FixedClock::new(ts(42)));
    assert_eq!(clock.now(), ts(42));

    let ids: Box<dyn IdGenerator> = Box::new(SequentialIds {
        next: AtomicU64::new(0),
    });
    let first = ids.next_id();
    let second = ids.next_id();
    assert_ne!(first, second);
    assert_eq!(first.as_str(), "mem-0");
    assert_eq!(second.as_str(), "mem-1");
}

#[test]
fn repository_contract_round_trips_records() {
    let repository: Box<dyn MemoryRepository> = Box::new(InMemoryRepository::default());
    let alice = agent("alice");
    let first = record(
        "mem-1",
        MemoryKind::Semantic,
        Scope::Private(alice.clone()),
        alice,
        100,
    );

    assert_eq!(repository.get(&first.id).expect("get"), None);
    repository.put(&first).expect("put");
    assert_eq!(repository.get(&first.id).expect("get"), Some(first.clone()));
    assert!(repository.delete(&first.id).expect("delete"));
    assert!(!repository.delete(&first.id).expect("delete again"));
    assert_eq!(repository.get(&first.id).expect("get"), None);
}

#[test]
fn repository_list_honours_kinds_status_agent_and_limit() {
    let repository: Box<dyn MemoryRepository> = Box::new(InMemoryRepository::default());
    let alice = agent("alice");
    let bob = agent("bob");

    let semantic = record(
        "mem-1",
        MemoryKind::Semantic,
        Scope::Private(alice.clone()),
        alice.clone(),
        100,
    );
    let mut superseded = record(
        "mem-2",
        MemoryKind::Episodic,
        Scope::Shared(vec![alice.clone(), bob.clone()]),
        alice.clone(),
        110,
    );
    let superseded_state = superseded.with_invalidation(ts(200)).expect("invalidate");
    superseded = superseded_state;
    let global = record(
        "mem-3",
        MemoryKind::Episodic,
        Scope::Global,
        bob.clone(),
        120,
    );

    for item in [&semantic, &superseded, &global] {
        repository.put(item).expect("put");
    }

    let by_kind = repository
        .list(&RecordQuery {
            kinds: vec![MemoryKind::Semantic],
            ..RecordQuery::default()
        })
        .expect("list");
    assert_eq!(by_kind, vec![semantic.clone()]);

    let by_status = repository
        .list(&RecordQuery {
            status: Some(MemoryStatus::Superseded),
            ..RecordQuery::default()
        })
        .expect("list");
    assert_eq!(by_status, vec![superseded.clone()]);

    let visible_to_bob = repository
        .list(&RecordQuery {
            agent: Some(bob.clone()),
            ..RecordQuery::default()
        })
        .expect("list");
    assert_eq!(visible_to_bob, vec![superseded.clone(), global.clone()]);

    let limited = repository
        .list(&RecordQuery {
            limit: Some(1),
            ..RecordQuery::default()
        })
        .expect("list");
    assert_eq!(limited.len(), 1);
}
