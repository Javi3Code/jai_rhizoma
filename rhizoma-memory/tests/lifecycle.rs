//! Lifecycle contract: invalidation and purge are append-only (history is never
//! mutated in place) and bi-temporal as-of reads reconstruct the previous state.

mod common;

use common::{Fixture, agent, id, record, ts};
use rhizoma_domain::{
    DomainError, MemoryKind, MemoryRepository, MemoryStatus, OpKind, RecordQuery, Scope,
};
use rhizoma_memory::MemoryError;

fn fixture_with_record() -> (
    Fixture,
    rhizoma_domain::AgentId,
    rhizoma_domain::MemoryRecord,
) {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let built = record(
        MemoryKind::Semantic,
        "rec-lifecycle",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    let created = fixture.engine.write(&ada, built).expect("create");
    (fixture, ada, created)
}

#[test]
fn invalidation_preserves_history_on_the_record_time_axis() {
    let (fixture, ada, first) = fixture_with_record();
    assert!(
        fixture
            .engine
            .invalidate(&ada, &id("rec-lifecycle"), ts(50_000))
            .expect("invalidate")
    );

    let current = fixture
        .engine
        .get(&ada, &id("rec-lifecycle"))
        .expect("read")
        .expect("present");
    assert_eq!(current.status, MemoryStatus::Superseded);
    assert_eq!(current.bi_temporal.invalidated_at, Some(ts(50_000)));
    assert_eq!(
        current.provenance.contributions.last().map(|c| c.operation),
        Some(OpKind::Invalidate)
    );

    // The previous version is intact and non-mutating.
    let before = fixture
        .engine
        .get_as_of(&ada, &id("rec-lifecycle"), first.updated_at)
        .expect("as-of read")
        .expect("previous version present");
    assert_eq!(before, first);
    assert_eq!(before.status, MemoryStatus::Active);
    assert!(before.bi_temporal.invalidated_at.is_none());

    let after = fixture
        .engine
        .get_as_of(&ada, &id("rec-lifecycle"), ts(50_000))
        .expect("as-of read")
        .expect("closed version present");
    assert_eq!(after.status, MemoryStatus::Superseded);

    let report = fixture.engine.verify().expect("verify");
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, 2);
}

#[test]
fn logical_delete_keeps_the_record_and_its_history() {
    let (fixture, ada, first) = fixture_with_record();
    assert!(
        fixture
            .engine
            .delete(&ada, &id("rec-lifecycle"), ts(60_000))
            .expect("delete")
    );

    let current = fixture
        .engine
        .get(&ada, &id("rec-lifecycle"))
        .expect("read")
        .expect("the row is kept");
    assert_eq!(current.status, MemoryStatus::Purged);
    assert_eq!(current.bi_temporal.invalidated_at, Some(ts(60_000)));
    assert_eq!(
        current.provenance.contributions.last().map(|c| c.operation),
        Some(OpKind::Purge)
    );

    let history = fixture
        .engine
        .get_as_of(&ada, &id("rec-lifecycle"), first.updated_at)
        .expect("as-of read")
        .expect("previous version present");
    assert_eq!(history, first);
    assert_eq!(history.status, MemoryStatus::Active);

    let report = fixture.engine.verify().expect("verify");
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, 2);
}

#[test]
fn closing_an_absent_record_reports_false() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    assert!(
        !fixture
            .engine
            .invalidate(&ada, &id("rec-missing"), ts(5_000))
            .expect("invalidate")
    );
    assert!(
        !fixture
            .engine
            .delete(&ada, &id("rec-missing"), ts(5_000))
            .expect("delete")
    );
}

#[test]
fn invalidating_twice_is_refused() {
    let (fixture, ada, _) = fixture_with_record();
    assert!(
        fixture
            .engine
            .invalidate(&ada, &id("rec-lifecycle"), ts(50_000))
            .expect("first invalidation")
    );
    let fingerprint = fixture.engine.content_fingerprint();
    let error = fixture
        .engine
        .invalidate(&ada, &id("rec-lifecycle"), ts(60_000))
        .expect_err("second invalidation is refused");
    match error {
        MemoryError::Domain(DomainError::InvalidInvalidation(message)) => {
            assert!(
                message.contains("already invalidated"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected an invalid invalidation, got {other:?}"),
    }
    assert_eq!(fixture.engine.content_fingerprint(), fingerprint);
}

#[test]
fn invalidation_before_the_record_time_is_refused() {
    let (fixture, ada, first) = fixture_with_record();
    let error = fixture
        .engine
        .invalidate(&ada, &id("rec-lifecycle"), ts(500))
        .expect_err("an invalidation before the record time is refused");
    assert!(matches!(
        error,
        MemoryError::Domain(DomainError::InvalidInvalidation(_))
    ));
    assert_eq!(
        fixture
            .engine
            .get(&ada, &id("rec-lifecycle"))
            .expect("read")
            .expect("present"),
        first
    );
}

#[test]
fn update_of_an_absent_record_is_not_found() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let missing = record(
        MemoryKind::Semantic,
        "rec-absent",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    let error = fixture
        .engine
        .update(&ada, missing)
        .expect_err("update requires an existing record");
    assert!(matches!(error, MemoryError::NotFound(_)), "got {error:?}");
}

#[test]
fn write_refuses_a_closed_status_and_points_at_invalidate() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let mut closed = record(
        MemoryKind::Semantic,
        "rec-closed",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    closed.status = MemoryStatus::Superseded;
    closed.bi_temporal.invalidated_at = Some(ts(5_000));
    let error = fixture
        .engine
        .write(&ada, closed)
        .expect_err("closed records are not written through the open write path");
    match error {
        MemoryError::Conflict(message) => {
            assert!(
                message.contains("invalidate"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected a conflict, got {other:?}"),
    }
    assert!(
        fixture
            .engine
            .list(&ada, &RecordQuery::default())
            .expect("list")
            .is_empty()
    );
}

#[test]
fn repository_invalidation_uses_with_invalidation_and_refuses_duplicates() {
    let (fixture, ada, first) = fixture_with_record();
    let repository = fixture.engine.repository();

    assert!(
        repository
            .invalidate(&id("rec-lifecycle"), ts(50_000))
            .expect("invalidate through the port")
    );

    let current = repository
        .get(&id("rec-lifecycle"))
        .expect("read")
        .expect("present");
    assert_eq!(current.status, MemoryStatus::Superseded);
    assert_eq!(current.bi_temporal.invalidated_at, Some(ts(50_000)));

    let history = fixture
        .engine
        .get_as_of(&ada, &id("rec-lifecycle"), first.updated_at)
        .expect("as-of read")
        .expect("previous version present");
    assert_eq!(history, first);
    assert!(fixture.engine.verify().expect("verify").is_clean());

    // A second invalidation at the same instant is a duplicate version conflict.
    let error = repository
        .invalidate(&id("rec-lifecycle"), ts(50_000))
        .expect_err("duplicate version is refused");
    match error {
        MemoryError::Domain(DomainError::InvalidInvalidation(_)) => {}
        other => panic!("expected an invalid invalidation, got {other:?}"),
    }

    // A port delete is a logical purge of an open record that keeps history.
    let fresh = fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-port-delete",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("second record created");
    assert!(
        repository
            .delete(&id("rec-port-delete"))
            .expect("delete through the port")
    );
    let purged = fixture
        .engine
        .get(&ada, &id("rec-port-delete"))
        .expect("read")
        .expect("the row is kept");
    assert_eq!(purged.status, MemoryStatus::Purged);
    let purged_history = fixture
        .engine
        .get_as_of(&ada, &id("rec-port-delete"), fresh.updated_at)
        .expect("as-of read")
        .expect("previous version present");
    assert_eq!(purged_history, fresh);
    assert!(
        !repository
            .delete(&id("absent"))
            .expect("deleting an absent record")
    );
    assert!(fixture.engine.verify().expect("verify").is_clean());
}
