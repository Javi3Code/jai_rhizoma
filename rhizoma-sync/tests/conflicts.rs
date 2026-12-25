mod common;

use common::{agent, id, record, ts};
use rhizoma_domain::MemoryStatus;
use rhizoma_storage::{Store as CanonicalStore, StoreConfig};
use rhizoma_sync::{FieldName, Replica};
use tempfile::tempdir;

fn open_store(dir: &std::path::Path, name: &str) -> CanonicalStore {
    CanonicalStore::open(dir.join(name), StoreConfig::default()).expect("open store")
}

#[test]
fn concurrent_write_produces_conflict_record_with_both_sources() {
    let mut ra = Replica::new(agent("agent:a"));
    let mut rb = Replica::new(agent("agent:b"));
    let rec = id("rec-1");
    ra.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    rb.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();

    ra.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("A-edit"),
        ts(1_010),
    )
    .unwrap();
    rb.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("B-edit"),
        ts(1_011),
    )
    .unwrap();

    let export_a = ra.export_oplog_json().unwrap();
    let export_b = rb.export_oplog_json().unwrap();
    ra.import_oplog_json(&export_b).unwrap();
    rb.import_oplog_json(&export_a).unwrap();

    for replica in [&ra, &rb] {
        let conflicts = replica.conflicts_for(&rec);
        assert_eq!(
            conflicts.len(),
            1,
            "one conflict record for the content field"
        );
        let conflict = &conflicts[0];
        assert_eq!(conflict.record_id, rec);
        assert_eq!(conflict.field, FieldName::Content);
        assert_eq!(
            conflict.versions.len(),
            2,
            "both competing versions survive"
        );
        let mut actors: Vec<String> = conflict
            .versions
            .iter()
            .map(|version| version.actor.to_string())
            .collect();
        actors.sort();
        assert_eq!(actors, vec!["agent:a".to_string(), "agent:b".to_string()]);
        let mut values: Vec<String> = conflict
            .versions
            .iter()
            .map(|version| version.value.as_str().unwrap_or_default().to_string())
            .collect();
        values.sort();
        assert_eq!(values, vec!["A-edit".to_string(), "B-edit".to_string()]);
        for version in &conflict.versions {
            assert!(version.counter >= 1, "every version carries its counter");
        }
        let materialized = replica.materialize(&rec).unwrap().expect("record survives");
        assert_eq!(
            materialized.status,
            MemoryStatus::Quarantined,
            "conflicted record is marked, never deleted"
        );
    }

    let materialized_a = ra.materialize(&rec).unwrap().unwrap();
    let materialized_b = rb.materialize(&rec).unwrap().unwrap();
    assert_eq!(materialized_a, materialized_b, "winner is deterministic");
    assert_eq!(
        materialized_a.content, "A-edit",
        "highest (counter, actor) wins: (agent:a, 2) over (agent:b, 1)"
    );
}

#[test]
fn causally_later_write_resolves_the_conflict_and_clears_the_record() {
    let mut ra = Replica::new(agent("agent:a"));
    let mut rb = Replica::new(agent("agent:b"));
    let rec = id("rec-1");
    ra.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    rb.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();

    ra.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("A-edit"),
        ts(1_010),
    )
    .unwrap();
    rb.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("B-edit"),
        ts(1_011),
    )
    .unwrap();
    ra.import_oplog_json(&rb.export_oplog_json().unwrap())
        .unwrap();
    assert_eq!(ra.conflicts_for(&rec).len(), 1);

    // A saw B's write, so this write causally dominates both concurrent versions.
    ra.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("A-final"),
        ts(1_020),
    )
    .unwrap();
    rb.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();

    for replica in [&ra, &rb] {
        assert!(
            replica.conflicts_for(&rec).is_empty(),
            "a causally dominating write resolves the conflict"
        );
        let materialized = replica.materialize(&rec).unwrap().unwrap();
        assert_eq!(materialized.content, "A-final");
        assert_eq!(materialized.status, MemoryStatus::Active);
    }
}

#[test]
fn conflict_rows_are_persisted_as_data_and_survive_reload() {
    let dir = tempdir().unwrap();
    let mut ra = Replica::open(agent("agent:a"), open_store(dir.path(), "a.db")).unwrap();
    let mut rb = Replica::open(agent("agent:b"), open_store(dir.path(), "b.db")).unwrap();
    let rec = id("rec-1");
    ra.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    rb.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();
    ra.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("A-edit"),
        ts(1_010),
    )
    .unwrap();
    rb.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("B-edit"),
        ts(1_011),
    )
    .unwrap();
    ra.import_oplog_json(&rb.export_oplog_json().unwrap())
        .unwrap();

    let rows = ra
        .store()
        .expect("store attached")
        .conflicts(Some("rec-1"))
        .unwrap();
    assert_eq!(
        rows.len(),
        1,
        "conflict row persisted in the additive table"
    );
    assert_eq!(rows[0].field, "content");
    assert!(rows[0].versions_json.contains("A-edit"));
    assert!(rows[0].versions_json.contains("B-edit"));

    let expected = ra.state().clone();
    let expected_conflicts = ra.conflicts();
    drop(ra);
    let reopened = Replica::open(agent("agent:a"), open_store(dir.path(), "a.db")).unwrap();
    assert_eq!(reopened.state(), &expected);
    assert_eq!(reopened.conflicts(), expected_conflicts);
}

#[test]
fn observed_remove_tag_or_set_converges_and_survives_reordering() {
    let mut ra = Replica::new(agent("agent:a"));
    let mut rb = Replica::new(agent("agent:b"));
    let rec = id("rec-1");
    let mut base = record("rec-1", "base");
    base.tags.insert("t0".to_string());
    base.tags.insert("t1".to_string());
    base.tags.insert("t2".to_string());
    ra.create_record(base, ts(1_000)).unwrap();
    rb.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();

    let remove_t0 = ra.remove_tag(&rec, "t0", ts(1_010)).unwrap();
    let remove_t1 = rb.remove_tag(&rec, "t1", ts(1_011)).unwrap();
    let add_a = ra.add_tag(&rec, "tagA", ts(1_012)).unwrap();
    let add_b = rb.add_tag(&rec, "tagB", ts(1_013)).unwrap();

    assert_eq!(
        ra.state()
            .records
            .values()
            .next()
            .unwrap()
            .tags()
            .live_tags(),
        std::collections::BTreeSet::from(["t1".to_string(), "t2".to_string(), "tagA".to_string()])
    );

    let export_a = ra.export_oplog_json().unwrap();
    let export_b = rb.export_oplog_json().unwrap();
    ra.import_oplog_json(&export_b).unwrap();
    rb.import_oplog_json(&export_a).unwrap();

    let expected = std::collections::BTreeSet::from([
        "t2".to_string(),
        "tagA".to_string(),
        "tagB".to_string(),
    ]);
    for replica in [&ra, &rb] {
        let materialized = replica.materialize(&rec).unwrap().unwrap();
        assert_eq!(
            materialized.tags, expected,
            "observed-remove OR-Set drops only the observed removed tags"
        );
    }
    for entry in [&remove_t0, &remove_t1, &add_a, &add_b] {
        assert_eq!(entry.record_id(), &rec);
    }

    // Reordering the whole log yields the same live tags.
    let mut forward = Replica::new(agent("agent:f"));
    forward
        .apply_remote(&[
            remove_t0.clone(),
            remove_t1.clone(),
            add_a.clone(),
            add_b.clone(),
        ])
        .unwrap();
    forward
        .import_oplog_json(&rb.export_oplog_json().unwrap())
        .unwrap();
    forward.import_oplog_json(&export_a).unwrap();
    let mut reversed = Replica::new(agent("agent:r"));
    reversed
        .apply_remote(&[
            add_b.clone(),
            add_a.clone(),
            remove_t1.clone(),
            remove_t0.clone(),
        ])
        .unwrap();
    reversed.import_oplog_json(&export_a).unwrap();
    reversed.import_oplog_json(&export_b).unwrap();
    assert_eq!(
        forward.materialize(&rec).unwrap(),
        reversed.materialize(&rec).unwrap()
    );

    // Remove-then-re-add of the same tag value survives as a new element id.
    let mut rc = Replica::new(agent("agent:c"));
    rc.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();
    rc.remove_tag(&rec, "tagA", ts(1_020)).unwrap();
    let re_add = rc.add_tag(&rec, "tagA", ts(1_021)).unwrap();
    let mut keeper = Replica::new(agent("agent:k"));
    keeper
        .import_oplog_json(&rc.export_oplog_json().unwrap())
        .unwrap();
    assert!(
        keeper
            .materialize(&rec)
            .unwrap()
            .unwrap()
            .tags
            .contains("tagA")
    );
    assert_eq!(re_add.record_id(), &rec);
}

#[test]
fn unknown_record_operations_are_typed_errors_and_leave_state_untouched() {
    let mut ra = Replica::new(agent("agent:a"));
    let before = ra.state().clone();
    let error = ra
        .set_field(
            &id("missing"),
            FieldName::Content,
            serde_json::json!("x"),
            ts(1_000),
        )
        .unwrap_err();
    assert!(error.to_string().contains("missing"));
    assert_eq!(ra.state(), &before);
    assert_eq!(ra.oplog().len(), 0);
    let error = ra.remove_tag(&id("missing"), "t0", ts(1_001)).unwrap_err();
    assert!(error.to_string().contains("missing"));
}

#[test]
fn two_agents_with_shared_workspace_records_carry_conflict_sources() {
    let mut ra = Replica::new(agent("agent:a"));
    let mut rb = Replica::new(agent("agent:b"));
    let rec = id("rec-shared");
    ra.create_record(record("rec-shared", "base"), ts(1_000))
        .unwrap();
    rb.import_oplog_json(&ra.export_oplog_json().unwrap())
        .unwrap();
    ra.set_field(
        &rec,
        FieldName::Importance,
        serde_json::json!(0.2),
        ts(1_010),
    )
    .unwrap();
    rb.set_field(
        &rec,
        FieldName::Importance,
        serde_json::json!(0.8),
        ts(1_011),
    )
    .unwrap();
    ra.import_oplog_json(&rb.export_oplog_json().unwrap())
        .unwrap();
    let conflicts = ra.conflicts_for(&rec);
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].field, FieldName::Importance);
    assert_eq!(conflicts[0].versions.len(), 2);
    let materialized = ra.materialize(&rec).unwrap().unwrap();
    assert!((materialized.importance - 0.2).abs() < f64::EPSILON);
}
