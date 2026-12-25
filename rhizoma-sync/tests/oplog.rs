mod common;

use common::{agent, id, record, ts};
use rhizoma_storage::{Store as CanonicalStore, StoreConfig};
use rhizoma_sync::{FieldName, OpLog, OpPayload, OpStamp, Replica, VersionVector};
use tempfile::tempdir;

fn entry(actor: &str, counter: u64, at_ms: i64, value: &str) -> rhizoma_sync::oplog::OpEntry {
    rhizoma_sync::oplog::OpEntry {
        stamp: OpStamp {
            actor: agent(actor),
            counter,
            at: ts(at_ms),
        },
        seen: VersionVector::new(),
        payload: OpPayload::SetField {
            record_id: id("rec-1"),
            field: FieldName::Content,
            value: serde_json::json!(value),
        },
    }
}

#[test]
fn op_log_is_append_only_canonical_and_round_trips_byte_for_byte() {
    let mut log = OpLog::new();
    assert!(log.is_empty());
    assert_eq!(log.len(), 0);
    assert!(log.append(entry("agent:b", 1, 1_002, "B")).unwrap());
    assert!(log.append(entry("agent:a", 2, 1_003, "A2")).unwrap());
    assert!(log.append(entry("agent:a", 1, 1_001, "A1")).unwrap());
    assert_eq!(log.len(), 3);
    let order: Vec<(String, u64)> = log
        .entries()
        .iter()
        .map(|e| (e.stamp.actor.to_string(), e.stamp.counter))
        .collect();
    assert_eq!(
        order,
        vec![
            ("agent:a".to_string(), 1),
            ("agent:b".to_string(), 1),
            ("agent:a".to_string(), 2)
        ],
        "log is canonically ordered by (counter, actor)"
    );
    assert!(log.contains_stamp(&agent("agent:a"), 2));
    assert!(!log.contains_stamp(&agent("agent:a"), 3));

    let duplicate = entry("agent:a", 1, 1_001, "A1");
    assert!(
        !log.append(duplicate).unwrap(),
        "re-appending an identical entry is idempotent"
    );
    assert_eq!(log.len(), 3);
    let tampered = entry("agent:a", 1, 1_001, "A1-forged");
    let error = log.append(tampered).unwrap_err();
    assert!(error.to_string().contains("op log") || error.to_string().contains("payload"));

    let exported = log.export_json().unwrap();
    let decoded = OpLog::import_json(&exported).unwrap();
    assert_eq!(decoded, log);
    assert_eq!(decoded.export_json().unwrap(), exported);
    let from_bytes = OpLog::import_bytes(exported.as_bytes()).unwrap();
    assert_eq!(from_bytes, log);

    let rebuilt = OpLog::from_entries(vec![
        entry("agent:a", 2, 1_003, "A2"),
        entry("agent:a", 1, 1_001, "A1"),
        entry("agent:b", 1, 1_002, "B"),
    ])
    .unwrap();
    assert_eq!(rebuilt.export_json().unwrap(), exported);
}

#[test]
fn malformed_op_log_encodings_are_typed_errors_never_panics() {
    for raw in [
        "not json",
        "",
        "null",
        "{}",
        "[{}]",
        "[{\"stamp\":{\"actor\":\"\",\"counter\":0,\"at\":0}}]",
        "{\"entries\":[]}",
    ] {
        let error = OpLog::import_json(raw).expect_err("malformed op log must be refused");
        let message = error.to_string();
        assert!(
            message.contains("op log")
                || message.contains("payload")
                || message.contains("serialization"),
            "error must name the defect, got {message}"
        );
    }
    assert!(OpLog::from_entries(vec![]).unwrap().is_empty());
    let invalid_counter_zero = entry("agent:a", 0, 1_000, "zero");
    let error = OpLog::from_entries(vec![invalid_counter_zero]).unwrap_err();
    assert!(error.to_string().contains("counter") || error.to_string().contains("op log"));
    assert!(OpLog::import_bytes(&[0xff, 0xfe, 0x00]).is_err());
}

#[test]
fn invalid_remote_payload_is_refused_before_any_state_mutation() {
    let mut replica = Replica::new(agent("agent:a"));
    let rec = id("rec-1");
    replica
        .create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    let state_before = replica.state().clone();
    let log_before = replica.export_oplog_json().unwrap();

    let malformed = "[{\"stamp\":{\"actor\":\"agent:bad\",\"counter\":1,\"at\":1010},\"seen\":{},\"payload\":{\"op\":\"set_field\",\"record_id\":\"rec-1\",\"field\":\"importance\",\"value\":\"oops\"}}]";
    let error = replica
        .import_oplog_json(malformed)
        .expect_err("invalid score payload must be refused");
    assert!(error.to_string().contains("payload"), "got {error}");
    assert_eq!(replica.state(), &state_before, "state must stay unchanged");
    assert_eq!(replica.export_oplog_json().unwrap(), log_before);

    let bad_tag = "[{\"stamp\":{\"actor\":\"agent:bad\",\"counter\":1,\"at\":1010},\"seen\":{},\"payload\":{\"op\":\"remove_tag\",\"record_id\":\"rec-1\",\"tag\":\"t0\",\"observed\":[]}}]";
    assert!(replica.import_oplog_json(bad_tag).is_err());
    assert_eq!(replica.state(), &state_before);
    assert!(
        replica
            .remove_tag(&rec, "ghost", ts(1_020))
            .unwrap_err()
            .to_string()
            .contains("ghost")
    );
    assert_eq!(replica.state(), &state_before);
}

#[test]
fn delta_since_checkpoint_excludes_covered_entries() {
    let mut log = OpLog::new();
    log.append(entry("agent:a", 1, 1_001, "A1")).unwrap();
    log.append(entry("agent:a", 2, 1_002, "A2")).unwrap();
    log.append(entry("agent:b", 1, 1_003, "B1")).unwrap();
    let mut checkpoint = VersionVector::new();
    checkpoint.set(&agent("agent:a"), 1);
    let delta = log.delta_since(&checkpoint);
    assert_eq!(delta.len(), 2);
    let delta_json = log.export_delta_json(&checkpoint).unwrap();
    let decoded = OpLog::import_json(&delta_json).unwrap();
    assert_eq!(decoded.entries(), delta.as_slice());

    let mut full = VersionVector::new();
    full.set(&agent("agent:a"), 2);
    full.set(&agent("agent:b"), 1);
    assert!(log.delta_since(&full).is_empty());
}

#[test]
fn compaction_at_version_vector_checkpoints_is_bounded_and_keeps_state() {
    let mut ra = Replica::new(agent("agent:a"));
    let rec = id("rec-1");
    ra.create_record(record("rec-1", "base"), ts(1_000))
        .unwrap();
    ra.add_tag(&rec, "t0", ts(1_001)).unwrap();

    for round in 0..10u64 {
        for step in 0..5u64 {
            let counter = round * 5 + step;
            ra.set_field(
                &rec,
                FieldName::Content,
                serde_json::json!(format!("v{counter}")),
                ts(2_000 + counter as i64),
            )
            .unwrap();
        }
        let checkpoint = ra.state().version.clone();
        let before = ra.oplog().len();
        let report = ra.checkpoint();
        assert_eq!(
            report.removed, before,
            "checkpoint covers every applied entry"
        );
        assert_eq!(report.retained, 0);
        assert_eq!(ra.oplog().len(), 0, "op log stays bounded after checkpoint");
        let _ = checkpoint;
    }

    let materialized = ra.materialize(&rec).unwrap().unwrap();
    assert_eq!(materialized.content, "v49");
    assert!(
        materialized.tags.contains("t0"),
        "state survives complete op-log compaction"
    );
    ra.set_field(
        &rec,
        FieldName::Content,
        serde_json::json!("after"),
        ts(9_000),
    )
    .unwrap();
    assert_eq!(ra.oplog().len(), 1, "only post-checkpoint ops are retained");
}

#[test]
fn compaction_leaves_uncovered_actors_untouched() {
    let mut log = OpLog::new();
    log.append(entry("agent:a", 1, 1_001, "A1")).unwrap();
    log.append(entry("agent:a", 2, 1_002, "A2")).unwrap();
    log.append(entry("agent:b", 1, 1_003, "B1")).unwrap();
    let mut checkpoint = VersionVector::new();
    checkpoint.set(&agent("agent:a"), 1);
    let report = log.compact(&checkpoint);
    assert_eq!(report.removed, 1);
    assert_eq!(report.retained, 2);
    assert_eq!(log.len(), 2);
    assert!(!log.contains_stamp(&agent("agent:a"), 1));
    assert!(log.contains_stamp(&agent("agent:a"), 2));
    assert!(log.contains_stamp(&agent("agent:b"), 1));
}

#[test]
fn persisted_oplog_compaction_prunes_rows_and_reload_keeps_merged_state() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("a.db");
    let mut ra = Replica::open(
        agent("agent:a"),
        CanonicalStore::open(&path, StoreConfig::default()).unwrap(),
    )
    .unwrap();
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
    let store_len = ra.store().unwrap().oplog_len().unwrap();
    assert_eq!(store_len, ra.oplog().len(), "every applied op is persisted");

    let report = ra.compact_store().unwrap();
    assert_eq!(report.retained, 0);
    assert_eq!(ra.store().unwrap().oplog_len().unwrap(), 0, "rows pruned");
    assert_eq!(
        ra.conflicts_for(&rec).len(),
        1,
        "conflicts survive compaction"
    );
    assert_eq!(ra.state().records.len(), 1, "records survive compaction");
    let expected_state = ra.state().clone();
    let expected_conflicts = ra.conflicts();
    let expected_record = ra.materialize(&rec).unwrap();
    drop(ra);

    let reloaded = Replica::open(
        agent("agent:a"),
        CanonicalStore::open(&path, StoreConfig::default()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        reloaded.state(),
        &expected_state,
        "checkpoint snapshot restores state"
    );
    assert_eq!(reloaded.conflicts(), expected_conflicts);
    assert_eq!(reloaded.materialize(&rec).unwrap(), expected_record);
}
