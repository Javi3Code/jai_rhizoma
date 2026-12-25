//! Scope and permission enforcement (ADR-011): every read and write funnels
//! through the same principal check and an unauthorised access is a typed
//! `MemoryError::ScopeDenied` that leaves the store untouched.

mod common;

use common::{Fixture, agent, id, record, ts};
use rhizoma_domain::{MemoryKind, RecordQuery, Scope};
use rhizoma_memory::MemoryError;

fn assert_scope_denied(error: MemoryError, expected_agent: &str, expected_action: &str) {
    match error {
        MemoryError::ScopeDenied { agent, action } => {
            assert_eq!(agent, expected_agent);
            assert_eq!(action, expected_action);
        }
        other => panic!("expected ScopeDenied, got {other:?}"),
    }
}

#[test]
fn private_record_read_is_denied_for_another_agent() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let created = fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-private",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("owner creates");

    assert_eq!(
        fixture
            .engine
            .get(&ada, &created.id)
            .expect("owner reads")
            .expect("present"),
        created
    );

    let denial = fixture
        .engine
        .get(&grace, &created.id)
        .expect_err("another agent is denied");
    assert_scope_denied(denial, "agent:grace", "read");

    let grace_list = fixture
        .engine
        .list(&grace, &RecordQuery::default())
        .expect("list succeeds");
    assert!(
        grace_list.is_empty(),
        "the private record is invisible to grace"
    );
    let ada_list = fixture
        .engine
        .list(&ada, &RecordQuery::default())
        .expect("list succeeds");
    assert_eq!(ada_list.len(), 1);
}

#[test]
fn private_record_write_is_denied_and_leaves_the_store_unchanged() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let created = fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-private",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("owner creates");
    let fingerprint_before = fixture.engine.content_fingerprint();
    let counter_before = fixture.engine.verify().expect("verify").write_counter;

    let mut forged = created.clone();
    forged.content = "hijacked".to_string();
    forged.updated_at = ts(9_000);
    forged.bi_temporal.record_time = ts(9_000);
    let denial = fixture
        .engine
        .write(&grace, forged)
        .expect_err("another agent may not write the record");
    assert_scope_denied(denial, "agent:grace", "write");

    assert_eq!(fixture.engine.content_fingerprint(), fingerprint_before);
    assert_eq!(
        fixture.engine.verify().expect("verify").write_counter,
        counter_before
    );
    let current = fixture
        .engine
        .get(&ada, &id("rec-private"))
        .expect("owner reads")
        .expect("present");
    assert_eq!(current.content, created.content);
    assert_eq!(current.provenance.contributions.len(), 1);
}

#[test]
fn closing_another_agents_record_is_denied() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-closing",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("owner creates");

    let invalidation = fixture
        .engine
        .invalidate(&grace, &id("rec-closing"), ts(5_000))
        .expect_err("invalidation is denied");
    assert_scope_denied(invalidation, "agent:grace", "write");

    let deletion = fixture
        .engine
        .delete(&grace, &id("rec-closing"), ts(5_000))
        .expect_err("deletion is denied");
    assert_scope_denied(deletion, "agent:grace", "write");

    let current = fixture
        .engine
        .get(&ada, &id("rec-closing"))
        .expect("owner reads")
        .expect("present");
    assert_eq!(current.status, rhizoma_domain::MemoryStatus::Active);
}

#[test]
fn create_on_behalf_of_another_owner_is_denied() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let on_behalf = record(
        MemoryKind::Semantic,
        "rec-forged-owner",
        Scope::Global,
        &ada,
        ts(1_000),
    );
    let denial = fixture
        .engine
        .write(&grace, on_behalf)
        .expect_err("grace may not create a record owned by ada");
    assert_scope_denied(
        denial,
        "agent:grace",
        "create a record owned by another agent",
    );
    assert!(
        fixture
            .engine
            .list(&ada, &RecordQuery::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn shared_scope_is_writable_by_members_only() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let bob = agent("agent:bob");
    let shared = Scope::shared(vec![ada.clone(), grace.clone()]).expect("valid shared scope");
    let created = fixture
        .engine
        .write(
            &ada,
            record(MemoryKind::Semantic, "rec-shared", shared, &ada, ts(1_000)),
        )
        .expect("member creates");

    assert!(
        fixture
            .engine
            .get(&grace, &created.id)
            .expect("member reads")
            .is_some()
    );
    let mut updated = created.clone();
    updated.content = "member edit".to_string();
    fixture
        .engine
        .write(&grace, updated)
        .expect("member may write");

    let denial = fixture
        .engine
        .get(&bob, &created.id)
        .expect_err("non-member is denied");
    assert_scope_denied(denial, "agent:bob", "read");
}

#[test]
fn global_scope_is_readable_by_every_agent() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let created = fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-global",
                Scope::Global,
                &ada,
                ts(1_000),
            ),
        )
        .expect("global record created");
    assert_eq!(
        fixture
            .engine
            .get(&grace, &created.id)
            .expect("read")
            .expect("present"),
        created
    );
}

#[test]
fn list_enforces_the_agent_scope_even_when_the_query_omits_it() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-ada-private",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("ada private");
    fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-global",
                Scope::Global,
                &ada,
                ts(1_001),
            ),
        )
        .expect("global");
    fixture
        .engine
        .write(
            &grace,
            record(
                MemoryKind::Semantic,
                "rec-grace-private",
                Scope::Private(grace.clone()),
                &grace,
                ts(1_002),
            ),
        )
        .expect("grace private");

    // A query that names no agent (or another agent) still only returns what
    // the calling agent may read.
    let query = RecordQuery {
        agent: None,
        ..RecordQuery::default()
    };
    let grace_list = fixture.engine.list(&grace, &query).expect("list");
    let grace_ids: Vec<&str> = grace_list.iter().map(|record| record.id.as_str()).collect();
    assert_eq!(grace_ids, vec!["rec-global", "rec-grace-private"]);

    let spoofed = RecordQuery {
        agent: Some(ada.clone()),
        ..RecordQuery::default()
    };
    let grace_list = fixture.engine.list(&grace, &spoofed).expect("list");
    assert_eq!(grace_list.len(), 2, "the caller's identity always wins");
}
