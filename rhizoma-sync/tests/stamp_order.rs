//! Regression tests for stamp uniqueness, buffered-op dedup and durable ordering.

mod common;

use common::{agent, id, record, ts};
use rhizoma_storage::{Store as CanonicalStore, StoreConfig};
use rhizoma_sync::{
    ApplyStatus, FieldName, OpEntry, OpPayload, OpStamp, Replica, ReplicaState, VersionVector,
};
use tempfile::tempdir;

fn create_entry(actor_raw: &str, counter: u64, content: &str) -> OpEntry {
    OpEntry {
        stamp: OpStamp {
            actor: agent(actor_raw),
            counter,
            at: ts(1_000 + counter as i64),
        },
        seen: VersionVector::new(),
        payload: OpPayload::CreateRecord {
            record: Box::new(record("rec-1", content)),
        },
    }
}

#[test]
fn conflicting_payload_for_a_buffered_stamp_is_refused_before_any_state_change() {
    let dir = tempdir().unwrap();
    let store = CanonicalStore::open(dir.path().join("a.db"), StoreConfig::default()).unwrap();
    let mut replica = Replica::open(agent("agent:a"), store).unwrap();
    replica
        .apply_remote(&[create_entry("agent:b", 2, "zzz-base")])
        .unwrap();
    let before = replica.state().clone();
    let log_before = replica.export_oplog_json().unwrap();

    let error = replica
        .apply_remote(&[create_entry("agent:b", 2, "aaa-poison")])
        .unwrap_err();
    assert!(
        error.to_string().contains("different entry"),
        "got: {error}"
    );
    assert_eq!(
        replica.state(),
        &before,
        "rejected stamp must not touch state"
    );
    assert_eq!(replica.export_oplog_json().unwrap(), log_before);
    assert_eq!(replica.state().version.get(&agent("agent:b")), 0);
    assert_eq!(
        replica.materialize(&id("rec-1")).unwrap().unwrap().content,
        "zzz-base"
    );

    drop(replica);
    let reopened = Replica::open(
        agent("agent:a"),
        CanonicalStore::open(dir.path().join("a.db"), StoreConfig::default()).unwrap(),
    )
    .unwrap();
    assert_eq!(reopened.state(), &before);
    assert_eq!(
        reopened.materialize(&id("rec-1")).unwrap().unwrap().content,
        "zzz-base",
        "materialised data must not revert on reload"
    );
}

#[test]
fn buffered_out_of_order_redelivery_is_an_idempotent_duplicate() {
    let entry = create_entry("agent:b", 2, "zzz-base");
    let mut replica = Replica::new(agent("agent:a"));
    let first = replica.apply_remote(std::slice::from_ref(&entry)).unwrap();
    assert_eq!((first.applied, first.duplicates), (1, 0));
    let before = replica.state().clone();
    let log_before = replica.export_oplog_json().unwrap();

    let second = replica.apply_remote(std::slice::from_ref(&entry)).unwrap();
    assert_eq!(
        (second.applied, second.duplicates),
        (0, 1),
        "redelivery of a buffered stamp must be reported as a duplicate"
    );
    assert_eq!(replica.state(), &before);
    assert_eq!(replica.export_oplog_json().unwrap(), log_before);

    // The apply path itself deduplicates buffered stamps as well.
    let mut state = ReplicaState::new();
    assert_eq!(state.apply(&entry).unwrap().status, ApplyStatus::Applied);
    let buffered = state.clone();
    let outcome = state.apply(&entry).unwrap();
    assert_eq!(outcome.status, ApplyStatus::Duplicate);
    assert_eq!(state, buffered);

    // Filling the gap drains the buffered stamp into the contiguous vector.
    replica
        .apply_remote(&[create_entry("agent:b", 1, "base-one")])
        .unwrap();
    assert_eq!(replica.state().version.get(&agent("agent:b")), 2);
    let third = replica.apply_remote(std::slice::from_ref(&entry)).unwrap();
    assert_eq!((third.applied, third.duplicates), (0, 1));
}

#[test]
fn conflicting_payload_for_a_covered_stamp_is_refused_and_reload_agrees() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("a.db");
    let mut replica = Replica::open(
        agent("agent:a"),
        CanonicalStore::open(&path, StoreConfig::default()).unwrap(),
    )
    .unwrap();

    let base = create_entry("agent:b", 1, "zzz-base");
    replica.apply_remote(std::slice::from_ref(&base)).unwrap();
    assert_eq!(replica.state().version.get(&agent("agent:b")), 1);
    let before = replica.state().clone();
    let log_before = replica.export_oplog_json().unwrap();
    let rows_before = replica.store().unwrap().oplog_entries().unwrap();

    // A covered stamp with a different payload is equivocation, never a duplicate;
    // the same payload with a different at_ms is a different row and refused too.
    let poison = create_entry("agent:b", 1, "aaa-poison");
    let mut restamped = create_entry("agent:b", 1, "zzz-base");
    restamped.stamp.at = ts(9_999);
    for forged in [&poison, &restamped] {
        let error = replica
            .apply_remote(std::slice::from_ref(forged))
            .unwrap_err();
        assert!(
            error.to_string().contains("different entry"),
            "got: {error}"
        );
        assert_eq!(
            replica.state(),
            &before,
            "refused stamp must not touch state"
        );
        assert_eq!(replica.export_oplog_json().unwrap(), log_before);
        assert_eq!(
            replica.store().unwrap().oplog_entries().unwrap(),
            rows_before
        );
    }

    // The single apply path refuses a covered conflicting stamp as well.
    let mut state = replica.state().clone();
    assert!(state.apply(&poison).is_err());
    assert_eq!(state, before);

    // An identical redelivery stays an idempotent duplicate.
    let duplicate = replica.apply_remote(std::slice::from_ref(&base)).unwrap();
    assert_eq!((duplicate.applied, duplicate.duplicates), (0, 1));
    assert_eq!(replica.state(), &before);

    drop(replica);
    let reopened = Replica::open(
        agent("agent:a"),
        CanonicalStore::open(&path, StoreConfig::default()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        reopened.state(),
        &before,
        "reload replay matches live state"
    );
    assert_eq!(reopened.export_oplog_json().unwrap(), log_before);
    assert_eq!(
        reopened.store().unwrap().oplog_entries().unwrap(),
        rows_before
    );
}

#[test]
fn persistence_failure_leaves_state_and_oplog_unchanged_for_redelivery() {
    let dir = tempdir().unwrap();
    let store = CanonicalStore::open(dir.path().join("a.db"), StoreConfig::default()).unwrap();
    let mut replica = Replica::open(agent("agent:a"), store).unwrap();

    // Poison the durable op-log row for (agent:a, 1) so the durable append fails.
    replica
        .store()
        .unwrap()
        .append_oplog_entry("agent:a", 1, 1_000, "{}", r#"{"op":"poison"}"#)
        .unwrap();
    let entry = create_entry("agent:a", 1, "zzz-base");
    let before = replica.state().clone();
    let error = replica
        .apply_remote(std::slice::from_ref(&entry))
        .unwrap_err();
    assert!(error.to_string().contains("oplog stamp"), "got: {error}");
    assert_eq!(
        replica.state(),
        &before,
        "failed persistence must not advance state"
    );
    assert_eq!(replica.state().version.get(&agent("agent:a")), 0);
    assert!(replica.oplog().is_empty());
    assert!(replica.materialize(&id("rec-1")).unwrap().is_none());

    // Clearing the poisoned durable row lets the same op redeliver successfully.
    replica
        .store()
        .unwrap()
        .compact_oplog_through(&[("agent:a".to_string(), 1)])
        .unwrap();
    let report = replica.apply_remote(std::slice::from_ref(&entry)).unwrap();
    assert_eq!((report.applied, report.duplicates), (1, 0));
    assert_eq!(replica.oplog().len(), 1);
    assert_eq!(
        replica.materialize(&id("rec-1")).unwrap().unwrap().content,
        "zzz-base"
    );

    // A local write hitting the same durable failure is refused atomically too.
    replica
        .store()
        .unwrap()
        .append_oplog_entry("agent:a", 2, 1_010, "{}", r#"{"op":"poison"}"#)
        .unwrap();
    let before = replica.state().clone();
    let error = replica
        .set_field(
            &id("rec-1"),
            FieldName::Content,
            serde_json::json!("A-edit"),
            ts(1_010),
        )
        .unwrap_err();
    assert!(error.to_string().contains("oplog stamp"), "got: {error}");
    assert_eq!(replica.state(), &before);
    assert_eq!(replica.oplog().len(), 1);
}
