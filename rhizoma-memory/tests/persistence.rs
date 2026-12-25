//! Persistence contract: the eight kinds round-trip through the public
//! interface, the `MemoryRepository` port refuses duplicate versions and the
//! engine resolves its store path from the domain settings chain.

mod common;

use std::sync::Arc;

use common::{FakeEnv, Fixture, NoFiles, StepClock, agent, id, record, ts};
use rhizoma_domain::{
    Clock, DomainError, MemoryKind, MemoryRepository, MemoryStatus, OpKind, RecordQuery,
    RhizomaSettings, Scope,
};
use rhizoma_memory::{MemoryEngine, MemoryError};

#[test]
fn roundtrip_all_eight_kinds_through_the_public_interface() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let scope = Scope::Private(ada.clone());
    let mut created = Vec::new();

    for (index, kind) in MemoryKind::ALL.iter().enumerate() {
        let built = record(
            *kind,
            &format!("rec-{index}"),
            scope.clone(),
            &ada,
            ts(1_000 + index as i64),
        );
        let stored = fixture
            .engine
            .write(&ada, built)
            .expect("write succeeds for every kind");
        created.push(stored);
    }

    assert_eq!(created.len(), 8);
    let letters: Vec<char> = MemoryKind::ALL
        .iter()
        .map(MemoryKind::type_letter)
        .collect();
    assert_eq!(letters, vec!['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']);

    for (index, kind) in MemoryKind::ALL.iter().enumerate() {
        let expected = &created[index];
        assert_eq!(expected.kind, *kind);
        assert_eq!(expected.body.kind(), *kind);
        let loaded = fixture
            .engine
            .get(&ada, &expected.id)
            .expect("read succeeds")
            .expect("record is present");
        assert_eq!(&loaded, expected);
        let via_port = fixture
            .engine
            .repository()
            .get(&expected.id)
            .expect("port read succeeds");
        assert_eq!(via_port.as_ref(), Some(expected));
    }

    let listed = fixture
        .engine
        .list(&ada, &RecordQuery::default())
        .expect("list succeeds");
    assert_eq!(listed.len(), 8);
    let report = fixture.engine.verify().expect("verify succeeds");
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_records, 8);
}

#[test]
fn repository_port_refuses_a_duplicate_id_version() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let built = record(
        MemoryKind::Semantic,
        "rec-dup",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    let repository = fixture.engine.repository();
    repository.put(&built).expect("first version accepted");

    let error = repository
        .put(&built)
        .expect_err("the same record time twice is refused");
    match error {
        DomainError::InvalidInvalidation(message) => {
            assert!(
                message.contains("duplicate record id/version"),
                "unexpected conflict message: {message}"
            );
        }
        other => panic!("expected a version conflict, got {other:?}"),
    }

    assert_eq!(
        repository
            .get(&id("rec-dup"))
            .expect("read")
            .expect("present"),
        built
    );
}

#[test]
fn version_append_preserves_created_at_and_accumulates_provenance() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let scope = Scope::Private(ada.clone());
    let built = record(
        MemoryKind::Semantic,
        "rec-versioned",
        scope,
        &ada,
        ts(1_000),
    );
    let first = fixture.engine.write(&ada, built).expect("create");
    assert_eq!(first.provenance.contributions.len(), 1);
    assert_eq!(first.provenance.contributions[0].operation, OpKind::Create);
    assert_eq!(first.provenance.contributions[0].actor, ada);

    let mut second_input = first.clone();
    second_input.content = "updated content".to_string();
    let second = fixture.engine.write(&ada, second_input).expect("update");

    assert_eq!(second.created_at, first.created_at);
    assert!(second.updated_at > first.updated_at);
    assert_eq!(second.bi_temporal.record_time, second.updated_at);
    assert_eq!(second.content, "updated content");
    assert_eq!(second.provenance.contributions.len(), 2);
    assert_eq!(second.provenance.contributions[0].operation, OpKind::Create);
    assert_eq!(second.provenance.contributions[1].operation, OpKind::Update);
    assert_eq!(second.provenance.contributions[1].actor, ada);
    assert_eq!(
        fixture
            .engine
            .get(&ada, &id("rec-versioned"))
            .expect("read")
            .expect("present"),
        second
    );

    // The earlier version stays reconstructable on the record-time axis.
    let as_of_first = fixture
        .engine
        .get_as_of(&ada, &id("rec-versioned"), first.updated_at)
        .expect("as-of read")
        .expect("earlier version present");
    assert_eq!(as_of_first.content, first.content);
    assert_eq!(as_of_first.status, MemoryStatus::Active);
    assert!(fixture.engine.verify().expect("verify").is_clean());
}

#[test]
fn open_without_a_configured_store_path_is_refused() {
    let clock: Arc<dyn Clock> = Arc::new(StepClock::new(1_000));
    let error = MemoryEngine::open(RhizomaSettings::default(), clock)
        .expect_err("no local_store_path is configured");
    match error {
        MemoryError::Configuration(message) => {
            assert!(
                message.contains("local_store_path"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected a configuration error, got {other:?}"),
    }
}

#[test]
fn open_resolves_the_store_path_from_the_settings_chain() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("store").join("rhizoma.sqlite3");
    let raw_path = db_path.to_string_lossy().to_string();
    let env = FakeEnv::with(&[("RHIZOMA_LOCAL_STORE_PATH", raw_path.as_str())]);
    let settings = rhizoma_domain::resolve_settings(&env, &NoFiles, dir.path())
        .expect("settings resolve from the chain");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some(raw_path.as_str())
    );

    let clock: Arc<dyn Clock> = Arc::new(StepClock::new(2_000));
    let engine = MemoryEngine::open(settings, clock).expect("engine opens the configured store");
    let ada = agent("agent:ada");
    engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-open",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("write succeeds");
    assert!(
        engine.store().path().exists(),
        "the configured store file exists"
    );
    assert!(engine.verify().expect("verify").is_clean());
    assert_eq!(
        engine
            .list(&ada, &RecordQuery::default())
            .expect("list")
            .len(),
        1
    );
}
