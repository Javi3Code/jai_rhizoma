mod common;

use std::fs;
use std::path::PathBuf;

use common::{agent, id, record, ts};
use rhizoma_storage::{Store as CanonicalStore, StoreConfig};
use rhizoma_sync::{FieldName, Replica};
use tempfile::tempdir;

fn store(dir: &std::path::Path, name: &str) -> CanonicalStore {
    CanonicalStore::open(dir.join(name), StoreConfig::default()).expect("open canonical store")
}

fn write_export(dir: &std::path::Path, name: &str, replica: &Replica) -> PathBuf {
    let path = dir.join(name);
    let payload = replica.export_authored_json().expect("export op log");
    fs::write(&path, payload).expect("write exported op log");
    path
}

fn read_export(path: &PathBuf) -> String {
    fs::read_to_string(path).expect("read exported op log")
}

#[test]
fn two_replicas_exchange_op_logs_over_files_and_converge_with_conflict_records() {
    let root = tempdir().unwrap();
    let mail = root.path().join("mail");
    let data_a = root.path().join("replica-a");
    let data_b = root.path().join("replica-b");
    fs::create_dir_all(&mail).unwrap();
    fs::create_dir_all(&data_a).unwrap();
    fs::create_dir_all(&data_b).unwrap();

    let mut a = Replica::open(agent("agent:a"), store(&data_a, "rhizoma.db")).unwrap();
    let mut b = Replica::open(agent("agent:b"), store(&data_b, "rhizoma.db")).unwrap();

    // Replica A seeds two records and mails its op log to B.
    a.create_record(record("rec-1", "base-one"), ts(1_000))
        .unwrap();
    a.create_record(record("rec-2", "base-two"), ts(1_001))
        .unwrap();
    a.add_tag(&id("rec-1"), "t0", ts(1_002)).unwrap();
    let a1 = write_export(&mail, "a-round1.json", &a);
    assert!(a1.is_file());

    // B applies A's round-1 export, then both write concurrently.
    let report = b
        .import_oplog_json_from(a.actor(), &read_export(&a1))
        .unwrap();
    assert!(report.duplicates == 0 && report.applied > 0);
    assert!(b.materialize(&id("rec-1")).unwrap().is_some());

    a.set_field(
        &id("rec-1"),
        FieldName::Content,
        serde_json::json!("A-edit"),
        ts(1_010),
    )
    .unwrap();
    b.set_field(
        &id("rec-1"),
        FieldName::Content,
        serde_json::json!("B-edit"),
        ts(1_011),
    )
    .unwrap();
    b.add_tag(&id("rec-2"), "tagB", ts(1_012)).unwrap();
    b.create_record(record("rec-3", "from-b"), ts(1_013))
        .unwrap();
    a.add_tag(&id("rec-1"), "tagA", ts(1_014)).unwrap();

    let a2 = write_export(&mail, "a-round2.json", &a);
    let b1 = write_export(&mail, "b-round1.json", &b);

    let a_import = a
        .import_oplog_json_from(b.actor(), &read_export(&b1))
        .unwrap();
    let b_import = b
        .import_oplog_json_from(a.actor(), &read_export(&a2))
        .unwrap();
    assert!(a_import.applied > 0);
    assert!(b_import.applied > 0);

    // Both replicas converge: same materialized records and conflict records.
    for key in ["rec-1", "rec-2", "rec-3"] {
        let ma = a
            .materialize(&id(key))
            .unwrap()
            .expect("record survives on A");
        let mb = b
            .materialize(&id(key))
            .unwrap()
            .expect("record survives on B");
        assert_eq!(ma, mb, "materialized record {key} must converge");
    }
    assert_eq!(
        a.conflicts(),
        b.conflicts(),
        "conflict records must converge"
    );
    let conflicts = a.conflicts_for(&id("rec-1"));
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].field, FieldName::Content);
    assert_eq!(conflicts[0].versions.len(), 2);
    let mut values: Vec<String> = conflicts[0]
        .versions
        .iter()
        .map(|v| v.value.as_str().unwrap_or_default().to_string())
        .collect();
    values.sort();
    assert_eq!(values, vec!["A-edit".to_string(), "B-edit".to_string()]);

    let rec1 = a.materialize(&id("rec-1")).unwrap().unwrap();
    assert!(rec1.tags.contains("t0") && rec1.tags.contains("tagA"));
    let rec2 = a.materialize(&id("rec-2")).unwrap().unwrap();
    assert!(rec2.tags.contains("tagB"));

    // Additive persistence: each replica's own store holds its oplog and the
    // converged conflict row with both sources; the record tables are untouched.
    for replica in [&a, &b] {
        let canonical = replica.store().expect("store attached");
        assert!(canonical.oplog_len().unwrap() > 0, "oplog rows persisted");
        let rows = canonical.conflicts(Some("rec-1")).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].versions_json.contains("A-edit"));
        assert!(rows[0].versions_json.contains("B-edit"));
    }
    let before_records_a = a.store().unwrap().verify().unwrap().checked_records;
    let before_records_b = b.store().unwrap().verify().unwrap().checked_records;
    assert_eq!(
        before_records_a, 0,
        "sync tables do not fabricate records rows"
    );
    assert_eq!(before_records_b, 0);

    // Compaction on A prunes its persisted oplog; reopening A still converges.
    let expected_a_state = a.state().clone();
    let expected_a_conflicts = a.conflicts();
    let expected_a_rec1 = a.materialize(&id("rec-1")).unwrap();
    a.compact_store().unwrap();
    assert_eq!(a.store().unwrap().oplog_len().unwrap(), 0);
    drop(a);

    let reopened_a = Replica::open(agent("agent:a"), store(&data_a, "rhizoma.db")).unwrap();
    assert_eq!(reopened_a.state(), &expected_a_state);
    assert_eq!(reopened_a.conflicts(), expected_a_conflicts);
    assert_eq!(
        reopened_a.materialize(&id("rec-1")).unwrap(),
        expected_a_rec1
    );
}

#[test]
fn full_op_log_files_enable_a_third_replica_to_catch_up_without_loss() {
    let root = tempdir().unwrap();
    let mail = root.path().join("mail");
    fs::create_dir_all(&mail).unwrap();

    let mut a = Replica::new(agent("agent:a"));
    let mut b = Replica::new(agent("agent:b"));
    a.create_record(record("rec-1", "base"), ts(1_000)).unwrap();
    b.import_oplog_json(&a.export_oplog_json().unwrap())
        .unwrap();
    a.set_field(
        &id("rec-1"),
        FieldName::Importance,
        serde_json::json!(0.3),
        ts(1_010),
    )
    .unwrap();
    b.set_field(
        &id("rec-1"),
        FieldName::Confidence,
        serde_json::json!(0.7),
        ts(1_011),
    )
    .unwrap();
    let a_file = write_export(&mail, "a.json", &a);
    let b_file = write_export(&mail, "b.json", &b);
    a.import_oplog_json_from(b.actor(), &read_export(&b_file))
        .unwrap();
    b.import_oplog_json_from(a.actor(), &read_export(&a_file))
        .unwrap();

    let mut c = Replica::new(agent("agent:c"));
    c.import_oplog_json_from(a.actor(), &read_export(&a_file))
        .unwrap();
    c.import_oplog_json_from(b.actor(), &read_export(&b_file))
        .unwrap();
    assert_eq!(
        c.state(),
        a.state(),
        "a full-log catch-up reaches the same state"
    );
    assert_eq!(
        c.materialize(&id("rec-1")).unwrap(),
        a.materialize(&id("rec-1")).unwrap()
    );
}

#[test]
fn conflicting_tail_rolls_back_remote_prefix_and_allows_retry() {
    let mut origin = Replica::new(agent("a"));
    let first = origin.create_record(record("one", "one"), ts(1)).unwrap();
    let mut conflict = first.clone();
    conflict.stamp.at = ts(2);
    let mut receiver = Replica::new(agent("b"));
    let before = receiver.state().clone();
    assert!(receiver.apply_remote(&[first.clone(), conflict]).is_err());
    assert_eq!(receiver.state(), &before);
    assert!(receiver.oplog().entries().is_empty());
    assert_eq!(receiver.apply_remote(&[first]).unwrap().applied, 1);
}

#[test]
fn sqlite_rejection_rolls_back_remote_prefix_and_conflict_projection() {
    let dir = tempdir().unwrap();
    let mut receiver = Replica::open(agent("b"), store(dir.path(), "db")).unwrap();
    receiver
        .create_record(record("one", "local"), ts(1))
        .unwrap();
    let mut origin = Replica::new(agent("a"));
    let first = origin
        .create_record(record("one", "remote"), ts(2))
        .unwrap();
    let second = origin
        .create_record(record("two", "second"), ts(3))
        .unwrap();
    let db = receiver.store().unwrap();
    db.append_oplog_entry("a", 2, 4, "{}", "{}").unwrap();
    let rows = db.oplog_entries().unwrap();
    let before = receiver.state().clone();
    let log = receiver.oplog().clone();
    assert!(receiver.apply_remote(&[first, second]).is_err());
    assert_eq!(receiver.store().unwrap().oplog_entries().unwrap(), rows);
    assert!(
        receiver
            .store()
            .unwrap()
            .conflicts(None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(receiver.state(), &before);
    assert_eq!(receiver.oplog(), &log);
}

#[test]
fn pending_limit_is_global_but_does_not_block_duplicates_or_gap_closure() {
    let mut origin = Replica::new(agent("a"));
    let first = origin.create_record(record("one", "one"), ts(1)).unwrap();
    let mut receiver = Replica::new(agent("b"));
    let pending: Vec<_> = (2..=1025)
        .map(|counter| origin.add_tag(&id("one"), "t", ts(counter)).unwrap())
        .collect();
    assert_eq!(receiver.apply_remote(&pending).unwrap().applied, 1024);
    let mut other = Replica::new(agent("c"));
    other.create_record(record("two", "two"), ts(1)).unwrap();
    let extra = other.add_tag(&id("two"), "t", ts(2)).unwrap();
    let before = receiver.state().clone();
    assert!(receiver.apply_remote(std::slice::from_ref(&extra)).is_err());
    assert_eq!(receiver.state(), &before);
    assert_eq!(receiver.oplog().entries().len(), 1024);
    assert_eq!(receiver.apply_remote(&pending[..1]).unwrap().duplicates, 1);
    assert_eq!(receiver.apply_remote(&[first, extra]).unwrap().applied, 2);
    assert_eq!(receiver.state().version.get(origin.actor()), 1025);
}

#[test]
fn host_identity_is_required_for_every_entry_even_on_redelivery() {
    let root = tempdir().unwrap();
    let mut receiver = Replica::open(agent("receiver"), store(root.path(), "db")).unwrap();
    let mut a = Replica::new(agent("a"));
    let mut b = Replica::new(agent("b"));
    a.create_record(record("one", "one"), ts(1)).unwrap();
    b.create_record(record("two", "two"), ts(2)).unwrap();
    let only_a = a.export_oplog_json().unwrap();
    a.apply_remote(b.oplog().entries()).unwrap();
    let mixed = a.export_oplog_json().unwrap();
    let before = receiver.state().clone();
    for (actor, raw) in [(b.actor(), &only_a), (a.actor(), &mixed)] {
        let error = receiver.import_oplog_json_from(actor, raw).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid op log: operation actor differs from authenticated sender"
        );
        assert_eq!(receiver.state(), &before);
        assert!(receiver.oplog().entries().is_empty());
        assert!(
            receiver
                .store()
                .unwrap()
                .oplog_entries()
                .unwrap()
                .is_empty()
        );
        assert!(
            receiver
                .store()
                .unwrap()
                .conflicts(None)
                .unwrap()
                .is_empty()
        );
    }
    assert_eq!(a.export_authored_json().unwrap(), only_a);
    assert_eq!(
        receiver
            .import_oplog_json_from(a.actor(), &only_a)
            .unwrap()
            .applied,
        1
    );
    assert_eq!(
        receiver
            .import_oplog_json_from(a.actor(), &only_a)
            .unwrap()
            .duplicates,
        1
    );
    assert!(receiver.import_oplog_json_from(b.actor(), &only_a).is_err());
    assert_eq!(receiver.store().unwrap().oplog_entries().unwrap().len(), 1);
}

#[test]
fn lagging_peer_needs_retained_author_history_after_compaction() {
    let root = tempdir().unwrap();
    let mut origin = Replica::open(agent("origin"), store(root.path(), "origin.db")).unwrap();
    origin
        .create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    let history = origin.export_authored_json().unwrap();
    origin.compact_store().unwrap();
    drop(origin);
    let origin = Replica::open(agent("origin"), store(root.path(), "origin.db")).unwrap();
    let mut peer = Replica::open(agent("peer"), store(root.path(), "peer.db")).unwrap();
    let empty = origin.export_authored_json().unwrap();
    let before = peer.state().clone();
    let report = peer.import_oplog_json_from(origin.actor(), &empty).unwrap();
    assert_eq!((report.applied, report.duplicates), (0, 0));
    assert_eq!(peer.state(), &before);
    assert_eq!(peer.store().unwrap().oplog_len().unwrap(), 0);
    assert_ne!(peer.state(), origin.state());

    let applied = peer
        .import_oplog_json_from(origin.actor(), &history)
        .unwrap();
    assert!(applied.applied > 0);
    assert_eq!(applied.duplicates, 0);
    assert_eq!(peer.state(), origin.state());
    drop(peer);
    let mut reopened = Replica::open(agent("peer"), store(root.path(), "peer.db")).unwrap();
    assert_eq!(reopened.state(), origin.state());
    let replay = reopened
        .import_oplog_json_from(origin.actor(), &history)
        .unwrap();
    assert_eq!((replay.applied, replay.duplicates), (0, applied.applied));
    assert_eq!(reopened.state(), origin.state());
}
