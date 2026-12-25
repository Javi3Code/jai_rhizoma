mod common;

use common::{agent, record, ts};
use proptest::prelude::*;
use rhizoma_sync::{
    FieldName, MergeOutcome, MergePolicy, OpStamp, PerFieldMergePolicy, RecordVersion,
    RegisterVersion, Replica, VersionVector,
};

fn rv(id: &str, entry_actor: &str, counter: u64, value: &str) -> RegisterVersion {
    let _ = id;
    RegisterVersion {
        stamp: OpStamp {
            actor: agent(entry_actor),
            counter,
            at: ts(1_000 + counter as i64),
        },
        seen: VersionVector::new(),
        value: serde_json::Value::String(value.to_string()),
    }
}

#[test]
fn version_vector_covers_and_merge_are_order_independent() {
    let a = agent("agent:a");
    let b = agent("agent:b");
    let mut left = VersionVector::new();
    left.set(&a, 2);
    left.set(&b, 1);
    let mut right = VersionVector::new();
    right.set(&a, 1);
    right.set(&b, 3);

    assert!(left.covers_counter(&a, 2));
    assert!(!left.covers_counter(&a, 3));
    assert!(left.covers(&VersionVector::new()));
    assert!(left.covers(&left));
    assert!(!left.covers(&right));
    assert!(!right.covers(&left));

    let mut ab = left.clone();
    ab.merge_assign(&right);
    let mut ba = right.clone();
    ba.merge_assign(&left);
    assert_eq!(ab, ba, "version-vector merge must be commutative");
    assert_eq!(ab.get(&a), 2);
    assert_eq!(ab.get(&b), 3);

    let mut merged = ab.clone();
    merged.merge_assign(&ab);
    assert_eq!(merged, ab, "version-vector merge must be idempotent");

    let mut counter = VersionVector::new();
    assert_eq!(counter.increment(&a), 1);
    assert_eq!(counter.increment(&a), 2);
    assert_eq!(counter.get(&a), 2);
    let mut only_a = VersionVector::new();
    only_a.set(&a, 2);
    assert!(counter.covers(&only_a));
}

#[test]
fn per_field_merge_policy_is_commutative_and_idempotent() {
    let policy = PerFieldMergePolicy;
    let local = RecordVersion {
        record_id: common::id("rec-1"),
        field: FieldName::Content,
        entries: vec![rv("rec-1", "agent:a", 1, "A-edit")],
    };
    let remote = RecordVersion {
        record_id: common::id("rec-1"),
        field: FieldName::Content,
        entries: vec![rv("rec-1", "agent:b", 1, "B-edit")],
    };
    let forward = policy.merge(&local, &remote);
    let backward = policy.merge(&remote, &local);
    assert_eq!(forward, backward, "per-field merge must be commutative");
    match &forward {
        MergeOutcome::Conflict(conflict) => {
            assert_eq!(conflict.versions.len(), 2);
            let values: Vec<String> = conflict
                .versions
                .iter()
                .map(|v| v.value.as_str().unwrap_or_default().to_string())
                .collect();
            assert_eq!(values, vec!["A-edit".to_string(), "B-edit".to_string()]);
        }
        other => panic!("expected a conflict outcome, got {other:?}"),
    }

    let both = RecordVersion {
        record_id: common::id("rec-1"),
        field: FieldName::Content,
        entries: vec![
            rv("rec-1", "agent:a", 1, "A-edit"),
            rv("rec-1", "agent:b", 1, "B-edit"),
        ],
    };
    assert_eq!(
        policy.merge(&both, &both),
        policy.merge(&both, &both),
        "merging a version set with itself must be idempotent"
    );
    assert_eq!(policy.merge(&both, &both), forward);

    let empty = RecordVersion {
        record_id: common::id("rec-1"),
        field: FieldName::Content,
        entries: Vec::new(),
    };
    assert_eq!(policy.merge(&empty, &empty), MergeOutcome::Empty);
    assert_eq!(policy.merge(&empty, &local), policy.merge(&local, &empty));
    match policy.merge(&local, &empty) {
        MergeOutcome::Resolved { winner } => assert_eq!(winner.value, local.entries[0].value),
        other => panic!("expected resolved, got {other:?}"),
    }
}

#[test]
fn three_replica_merges_converge_under_every_apply_order() {
    let a = agent("agent:a");
    let b = agent("agent:b");
    let c = agent("agent:c");

    let mut origin = Replica::new(a.clone());
    origin
        .create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    let base_export = origin.export_oplog_json().unwrap();

    let mut ra = Replica::new(a.clone());
    ra.import_oplog_json(&base_export).unwrap();
    let mut rb = Replica::new(b.clone());
    rb.import_oplog_json(&base_export).unwrap();
    let mut rc = Replica::new(c.clone());
    rc.import_oplog_json(&base_export).unwrap();

    let all_entries = [
        ra.set_field(
            &common::id("rec-1"),
            FieldName::Content,
            serde_json::Value::String("A-edit".to_string()),
            ts(1_010),
        )
        .unwrap(),
        rb.set_field(
            &common::id("rec-1"),
            FieldName::Content,
            serde_json::Value::String("B-edit".to_string()),
            ts(1_011),
        )
        .unwrap(),
        rc.set_field(
            &common::id("rec-1"),
            FieldName::Content,
            serde_json::Value::String("C-edit".to_string()),
            ts(1_012),
        )
        .unwrap(),
        ra.add_tag(&common::id("rec-1"), "tagA", ts(1_013)).unwrap(),
        rb.add_tag(&common::id("rec-1"), "tagB", ts(1_014)).unwrap(),
    ];

    let orders: [[usize; 5]; 6] = [
        [0, 1, 2, 3, 4],
        [0, 1, 2, 4, 3],
        [4, 3, 2, 1, 0],
        [2, 0, 4, 1, 3],
        [1, 3, 0, 2, 4],
        [3, 4, 0, 2, 1],
    ];
    let mut requested = Vec::new();
    for order in orders {
        let mut merged = Replica::new(agent("agent:merge"));
        merged.import_oplog_json(&base_export).unwrap();
        for index in order {
            let entry = all_entries[index].clone();
            merged.apply_remote(std::slice::from_ref(&entry)).unwrap();
        }
        let materialized = merged.materialize(&common::id("rec-1")).unwrap().unwrap();
        let conflicts = merged.conflicts();
        requested.push((merged.state().clone(), materialized, conflicts));
    }
    for candidate in &requested[1..] {
        assert_eq!(
            candidate.0, requested[0].0,
            "merged state must not depend on order"
        );
        assert_eq!(
            candidate.1, requested[0].1,
            "materialized record must not depend on order"
        );
        assert_eq!(
            candidate.2, requested[0].2,
            "conflict records must not depend on order"
        );
    }
    let conflict = &requested[0].2[0];
    assert_eq!(
        conflict.versions.len(),
        3,
        "every concurrent version must survive"
    );
}

#[test]
fn merge_is_associative_over_two_exchange_sequences() {
    let a = agent("agent:a");
    let b = agent("agent:b");
    let c = agent("agent:c");

    let mut seed = Replica::new(a.clone());
    seed.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    seed.add_tag(&common::id("rec-1"), "t0", ts(1_001)).unwrap();
    let base = seed.export_oplog_json().unwrap();

    let mut ra = Replica::new(a.clone());
    ra.import_oplog_json(&base).unwrap();
    let mut rb = Replica::new(b.clone());
    rb.import_oplog_json(&base).unwrap();
    let mut rc = Replica::new(c.clone());
    rc.import_oplog_json(&base).unwrap();

    ra.set_field(
        &common::id("rec-1"),
        FieldName::Content,
        serde_json::Value::String("A".to_string()),
        ts(1_010),
    )
    .unwrap();
    rb.set_field(
        &common::id("rec-1"),
        FieldName::Content,
        serde_json::Value::String("B".to_string()),
        ts(1_011),
    )
    .unwrap();
    rb.add_tag(&common::id("rec-1"), "tagB", ts(1_012)).unwrap();
    rc.set_field(
        &common::id("rec-1"),
        FieldName::Importance,
        serde_json::json!(0.9),
        ts(1_013),
    )
    .unwrap();
    rc.add_tag(&common::id("rec-1"), "tagC", ts(1_014)).unwrap();

    let export_a = ra.export_oplog_json().unwrap();
    let export_b = rb.export_oplog_json().unwrap();
    let export_c = rc.export_oplog_json().unwrap();

    // (A merge B) merge C
    let mut ab = Replica::new(agent("agent:ab"));
    ab.import_oplog_json(&export_a).unwrap();
    ab.import_oplog_json(&export_b).unwrap();
    let ab_export = ab.export_oplog_json().unwrap();

    let mut left = Replica::new(agent("agent:left"));
    left.import_oplog_json(&ab_export).unwrap();
    left.import_oplog_json(&export_c).unwrap();

    // A merge (B merge C)
    let mut bc = Replica::new(agent("agent:bc"));
    bc.import_oplog_json(&export_b).unwrap();
    bc.import_oplog_json(&export_c).unwrap();
    let bc_export = bc.export_oplog_json().unwrap();

    let mut right = Replica::new(agent("agent:right"));
    right.import_oplog_json(&export_a).unwrap();
    right.import_oplog_json(&bc_export).unwrap();

    assert_eq!(
        left.state(),
        right.state(),
        "associative merge must converge"
    );
    assert_eq!(left.conflicts(), right.conflicts());
    assert_eq!(
        left.materialize(&common::id("rec-1")).unwrap(),
        right.materialize(&common::id("rec-1")).unwrap()
    );
}

#[test]
fn redelivered_delta_is_idempotent() {
    let mut ra = Replica::new(agent("agent:a"));
    ra.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    ra.set_field(
        &common::id("rec-1"),
        FieldName::Content,
        serde_json::Value::String("A".to_string()),
        ts(1_010),
    )
    .unwrap();
    let delta = ra.export_oplog_json().unwrap();

    let mut rb = Replica::new(agent("agent:b"));
    let first = rb.import_oplog_json(&delta).unwrap();
    let state_once = rb.state().clone();
    let conflicts_once = rb.conflicts();
    let log_once = rb.export_oplog_json().unwrap();

    let second = rb.import_oplog_json(&delta).unwrap();
    assert!(first.applied > 0);
    assert_eq!(
        second.applied, 0,
        "redelivered delta must not apply new ops"
    );
    assert_eq!(
        rb.state(),
        &state_once,
        "redelivery must leave state unchanged"
    );
    assert_eq!(rb.conflicts(), conflicts_once);
    assert_eq!(rb.export_oplog_json().unwrap(), log_once);
}

#[test]
fn merge_is_non_lossy_for_records_and_concurrent_values() {
    let mut ra = Replica::new(agent("agent:a"));
    let mut rb = Replica::new(agent("agent:b"));
    ra.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    ra.create_record(record("rec-2", "base2"), ts(1_001))
        .unwrap();
    let base = ra.export_oplog_json().unwrap();
    rb.import_oplog_json(&base).unwrap();

    ra.set_field(
        &common::id("rec-1"),
        FieldName::Content,
        serde_json::Value::String("A-edit".to_string()),
        ts(1_010),
    )
    .unwrap();
    rb.set_field(
        &common::id("rec-1"),
        FieldName::Content,
        serde_json::Value::String("B-edit".to_string()),
        ts(1_011),
    )
    .unwrap();
    rb.create_record(record("rec-3", "from-b"), ts(1_012))
        .unwrap();
    rb.set_field(
        &common::id("rec-2"),
        FieldName::Confidence,
        serde_json::json!(0.25),
        ts(1_013),
    )
    .unwrap();

    let export_a = ra.export_oplog_json().unwrap();
    let export_b = rb.export_oplog_json().unwrap();
    ra.import_oplog_json(&export_b).unwrap();
    rb.import_oplog_json(&export_a).unwrap();

    for replica in [&ra, &rb] {
        for key in ["rec-1", "rec-2", "rec-3"] {
            assert!(
                replica.materialize(&common::id(key)).unwrap().is_some(),
                "sync must never lose a record: {key} disappeared"
            );
        }
    }
    let conflicts = ra.conflicts_for(&common::id("rec-1"));
    assert_eq!(conflicts.len(), 1);
    let values: Vec<String> = conflicts[0]
        .versions
        .iter()
        .map(|version| version.value.as_str().unwrap_or_default().to_string())
        .collect();
    assert!(
        values.contains(&"A-edit".to_string()) && values.contains(&"B-edit".to_string()),
        "both concurrent content versions must be recoverable, got {values:?}"
    );
}

proptest! {
    #[test]
    fn merge_policy_never_panics_and_is_commutative(
        a_counter in 1u64..6,
        b_counter in 1u64..6,
        a_sees_b in any::<bool>(),
        b_sees_a in any::<bool>(),
        a_value in "[A-Za-z0-9]{1,12}",
        b_value in "[A-Za-z0-9]{1,12}",
    ) {
        let policy = PerFieldMergePolicy;
        let mut seen_a = VersionVector::new();
        if a_sees_b { seen_a.set(&agent("agent:b"), b_counter); }
        let mut seen_b = VersionVector::new();
        if b_sees_a { seen_b.set(&agent("agent:a"), a_counter); }
        let local = RecordVersion {
            record_id: common::id("rec-p"),
            field: FieldName::Content,
            entries: vec![RegisterVersion {
                stamp: OpStamp { actor: agent("agent:a"), counter: a_counter, at: ts(1_000) },
                seen: seen_a,
                value: serde_json::Value::String(a_value),
            }],
        };
        let remote = RecordVersion {
            record_id: common::id("rec-p"),
            field: FieldName::Content,
            entries: vec![RegisterVersion {
                stamp: OpStamp { actor: agent("agent:b"), counter: b_counter, at: ts(1_001) },
                seen: seen_b,
                value: serde_json::Value::String(b_value),
            }],
        };
        prop_assert_eq!(policy.merge(&local, &remote), policy.merge(&remote, &local));
        let once = policy.merge(&local, &remote);
        let twice = policy.merge(&local, &remote);
        prop_assert_eq!(once, twice);
    }
}
