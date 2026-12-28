//! Persistence contract of the canonical SQLite store (ADR-006): open/migrate,
//! round-trip, duplicate refusal, loud unknown-version refusal, bi-temporal
//! as-of reconstruction and the O(1) fingerprint invalidation signal.

mod common;

use common::{id, record, record_of_every_kind, ts, version};
use rhizoma_domain::{RecordQuery, Scope};
use rhizoma_storage::{
    Fingerprint, IntegrityProblemKind, SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, StorageError,
    Store, StoreConfig,
};
use std::path::Path;
use tempfile::TempDir;

fn open_fixture() -> (TempDir, Store, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("data").join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).expect("open canonical store");
    (dir, store, path)
}

fn error_of<T>(result: Result<T, StorageError>) -> StorageError {
    match result {
        Ok(_) => panic!("expected a failure, got Ok"),
        Err(error) => error,
    }
}

#[test]
fn store_is_send_and_sync_and_fingerprint_formats() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Store>();
    assert_eq!(SCHEMA_VERSION, 1);
    assert!(SUPPORTED_SCHEMA_VERSIONS.contains(&SCHEMA_VERSION));
    let fingerprint = Fingerprint::from_value(42);
    assert_eq!(fingerprint.value(), 42);
    assert_eq!(fingerprint.to_string(), "42");
}

#[test]
fn open_creates_the_database_directory_applies_schema_and_verifies_clean() {
    let (dir, store, path) = open_fixture();
    assert!(path.is_file(), "open must create the database file");
    assert!(path.starts_with(dir.path()));
    assert_eq!(store.schema_version(), SCHEMA_VERSION);

    let empty = store.verify().expect("verify on a fresh store");
    assert!(
        empty.is_clean(),
        "fresh store must be clean: {:?}",
        empty.problems
    );
    assert_eq!(empty.checked_records, 0);
    assert_eq!(empty.checked_history_rows, 0);

    store.put(&record("rec-1", "first", 1_000)).unwrap();
    store.put(&record("rec-2", "second", 1_001)).unwrap();
    let report = store.verify().expect("verify on a populated store");
    assert!(
        report.is_clean(),
        "populated store must be clean: {:?}",
        report.problems
    );
    assert_eq!(report.checked_records, 2);
    assert_eq!(report.checked_history_rows, 2);
    assert_eq!(report.write_counter, 2);
}

#[test]
fn open_with_zero_read_pool_still_serves_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let config = StoreConfig {
        read_pool_size: 0,
        ..StoreConfig::default()
    };
    let store = Store::open(&path, config).expect("open with clamped read pool");
    store.put(&record("rec-1", "first", 1_000)).unwrap();
    assert_eq!(store.list(&RecordQuery::default()).unwrap().len(), 1);
}

#[test]
fn roundtrip_preserves_every_field_for_all_eight_kinds() {
    let (_dir, store, _path) = open_fixture();
    for index in 0..8 {
        let original = record_of_every_kind(index);
        store.put(&original).unwrap();
        let loaded = store
            .get(&original.id, None)
            .unwrap()
            .expect("record must be present");
        assert_eq!(
            loaded, original,
            "round-trip mismatch for kind index {index}"
        );
    }
    let listed = store.list(&RecordQuery::default()).unwrap();
    assert_eq!(listed.len(), 8);
    for index in 0..8 {
        let expected = record_of_every_kind(index);
        assert!(
            listed.contains(&expected),
            "list must return record {index} unchanged"
        );
    }
    assert!(store.verify().unwrap().is_clean());
}

#[test]
fn duplicate_id_and_version_is_refused_without_side_effects() {
    let (_dir, store, _path) = open_fixture();
    let original = record("dup-1", "first", 1_000);
    store.put(&original).unwrap();
    let fingerprint_before = store.content_fingerprint();

    let error = error_of(store.put(&original));
    match &error {
        StorageError::Conflict(message) => {
            assert!(
                message.contains("duplicate"),
                "conflict message must name the duplicate: {message}"
            );
            assert!(
                message.contains("dup-1"),
                "conflict message must name the record: {message}"
            );
        }
        other => panic!("expected Conflict, got {other:?}"),
    }
    match &error {
        StorageError::Conflict(message) => {
            assert_eq!(
                error.to_string(),
                format!("conflict: {message}"),
                "the conflict message shape is the audited prefix plus the detail"
            );
        }
        _ => unreachable!(),
    }

    assert_eq!(
        store.content_fingerprint(),
        fingerprint_before,
        "a refused write must not advance the write counter"
    );
    assert_eq!(store.get(&id("dup-1"), None).unwrap().unwrap(), original);
    assert_eq!(store.list(&RecordQuery::default()).unwrap().len(), 1);
    let report = store.verify().unwrap();
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, 1);
}

#[test]
fn a_second_version_is_appended_and_a_record_time_regression_is_refused() {
    let (_dir, store, _path) = open_fixture();
    store.put(&version("chain-1", "one", 1_000)).unwrap();
    store.put(&version("chain-1", "two", 2_000)).unwrap();

    let error = error_of(store.put(&version("chain-1", "late", 1_500)));
    assert!(
        matches!(&error, StorageError::Conflict(message) if message.contains("precedes")),
        "a record time before the current version must be refused: {error:?}"
    );

    let current = store.get(&id("chain-1"), None).unwrap().unwrap();
    assert_eq!(current.content, "two");
    assert_eq!(store.content_fingerprint().value(), 2);
    let report = store.verify().unwrap();
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_records, 1);
    assert_eq!(report.checked_history_rows, 2);
}

#[test]
fn unknown_schema_version_is_refused_loudly_on_open_and_restore() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("future.sqlite3");
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL); PRAGMA user_version = 99;")
            .unwrap();
    }

    let error = error_of(Store::open(&path, StoreConfig::default()));
    match &error {
        StorageError::UnsupportedSchemaVersion(version) => assert_eq!(*version, 99),
        other => panic!("expected UnsupportedSchemaVersion, got {other:?}"),
    }
    assert_eq!(error.to_string(), "unsupported schema version: 99");

    let dest = dir.path().join("restored.sqlite3");
    let restore_error = error_of(Store::restore(&path, &dest));
    assert!(
        matches!(&restore_error, StorageError::UnsupportedSchemaVersion(99)),
        "restore must refuse an unknown source version: {restore_error:?}"
    );
    assert_eq!(restore_error.to_string(), "unsupported schema version: 99");
    assert!(
        !dest.exists(),
        "a refused restore must not leave a destination file behind"
    );
}

#[test]
fn as_of_reconstructs_each_of_three_changes() {
    let (_dir, store, _path) = open_fixture();
    let first = version("asof-1", "one", 1_000);
    let second = version("asof-1", "two", 2_000);
    let third = version("asof-1", "three", 3_000);
    store.put(&first).unwrap();
    store.put(&second).unwrap();
    store.put(&third).unwrap();

    let cases: [(i64, Option<&rhizoma_domain::MemoryRecord>); 6] = [
        (500, None),
        (1_000, Some(&first)),
        (1_999, Some(&first)),
        (2_000, Some(&second)),
        (2_500, Some(&second)),
        (9_000, Some(&third)),
    ];
    for (at_ms, expected) in cases {
        let got = store.get(&id("asof-1"), Some(at_ms)).unwrap();
        match expected {
            None => assert!(got.is_none(), "as-of {at_ms} must be absent, got {:?}", got),
            Some(expected) => assert_eq!(
                got.as_ref(),
                Some(expected),
                "as-of {at_ms} must reconstruct the right version"
            ),
        }
    }
    assert_eq!(
        store.get(&id("asof-1"), Some(3_000)).unwrap().as_ref(),
        Some(&third)
    );
    assert_eq!(
        store.get(&id("asof-1"), None).unwrap().as_ref(),
        Some(&third)
    );
    assert_eq!(store.verify().unwrap().checked_history_rows, 3);
}

#[test]
fn fingerprint_advances_on_every_write_and_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    let f0 = store.content_fingerprint();
    assert_eq!(f0.value(), 0, "a fresh store has written nothing");

    store.put(&record("fp-1", "one", 1_000)).unwrap();
    let f1 = store.content_fingerprint();
    assert!(f1.value() > f0.value(), "put must advance the fingerprint");

    // A refused duplicate write must not advance the invalidation signal.
    let _ = error_of(store.put(&record("fp-1", "one", 1_000)));
    assert_eq!(store.content_fingerprint(), f1);

    store.put(&version("fp-1", "two", 2_000)).unwrap();
    let f2 = store.content_fingerprint();
    assert!(f2 > f1);

    store.invalidate(&id("fp-1"), ts(3_000)).unwrap();
    let f3 = store.content_fingerprint();
    assert!(f3 > f2);

    store.put(&record("fp-2", "other", 4_000)).unwrap();
    store.delete(&id("fp-2"), ts(5_000)).unwrap();
    let f5 = store.content_fingerprint();
    assert!(f5 > f3);

    drop(store);
    let reopened = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(
        reopened.content_fingerprint(),
        f5,
        "the write counter must be persisted and reloaded"
    );
    assert!(reopened.verify().unwrap().is_clean());
}

#[test]
fn invalidate_and_delete_close_versions_without_erasing_history() {
    let (_dir, store, _path) = open_fixture();
    store.put(&version("inv-1", "one", 1_000)).unwrap();
    store.put(&version("inv-1", "two", 2_000)).unwrap();

    assert!(store.invalidate(&id("inv-1"), ts(3_000)).unwrap());
    let closed = store.get(&id("inv-1"), None).unwrap().unwrap();
    assert_eq!(closed.bi_temporal.invalidated_at, Some(ts(3_000)));
    assert_eq!(
        closed.status,
        rhizoma_domain::MemoryStatus::Superseded,
        "invalidate must mark the record Superseded"
    );
    assert_eq!(
        store
            .get(&id("inv-1"), Some(2_500))
            .unwrap()
            .unwrap()
            .content,
        "two",
        "as-of before the invalidation must still see the live version"
    );
    assert_eq!(
        store
            .get(&id("inv-1"), Some(9_000))
            .unwrap()
            .unwrap()
            .status,
        rhizoma_domain::MemoryStatus::Superseded
    );

    let double = error_of(store.invalidate(&id("inv-1"), ts(3_500)));
    assert!(
        matches!(&double, StorageError::Conflict(message) if message.contains("inv-1")),
        "double invalidation must be refused: {double:?}"
    );
    assert!(!store.invalidate(&id("missing"), ts(3_000)).unwrap());
    assert!(!store.delete(&id("missing"), ts(3_000)).unwrap());

    store.put(&record("del-1", "to purge", 1_000)).unwrap();
    assert!(store.delete(&id("del-1"), ts(2_000)).unwrap());
    let purged = store.get(&id("del-1"), None).unwrap().unwrap();
    assert_eq!(purged.status, rhizoma_domain::MemoryStatus::Purged);
    assert_eq!(purged.bi_temporal.invalidated_at, Some(ts(2_000)));
    assert_eq!(
        store
            .get(&id("del-1"), Some(1_500))
            .unwrap()
            .unwrap()
            .status,
        rhizoma_domain::MemoryStatus::Active,
        "logical delete must keep the prior active version in history"
    );

    let report = store.verify().unwrap();
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, 5);
}

#[test]
fn list_filters_by_kind_status_agent_and_limit() {
    let (_dir, store, _path) = open_fixture();
    let private = {
        let mut r = record("list-1", "private", 1_000);
        r.scope = Scope::Private(common::agent("agent:ada"));
        r.owner = common::agent("agent:ada");
        r.validate().unwrap();
        r
    };
    store.put(&private).unwrap();
    store.put(&record("list-2", "global one", 1_001)).unwrap();
    store.put(&record("list-3", "global two", 1_002)).unwrap();
    store.invalidate(&id("list-3"), ts(2_000)).unwrap();

    let all = store.list(&RecordQuery::default()).unwrap();
    assert_eq!(all.len(), 3);

    let semantic_only = store
        .list(&RecordQuery {
            kinds: vec![rhizoma_domain::MemoryKind::Semantic],
            ..RecordQuery::default()
        })
        .unwrap();
    assert_eq!(semantic_only.len(), 3);

    let episodic_only = store
        .list(&RecordQuery {
            kinds: vec![rhizoma_domain::MemoryKind::Episodic],
            ..RecordQuery::default()
        })
        .unwrap();
    assert!(episodic_only.is_empty());

    let active = store
        .list(&RecordQuery {
            status: Some(rhizoma_domain::MemoryStatus::Active),
            ..RecordQuery::default()
        })
        .unwrap();
    assert_eq!(active.len(), 2);

    let superseded = store
        .list(&RecordQuery {
            status: Some(rhizoma_domain::MemoryStatus::Superseded),
            ..RecordQuery::default()
        })
        .unwrap();
    assert_eq!(superseded.len(), 1);

    let ada = store
        .list(&RecordQuery {
            agent: Some(common::agent("agent:ada")),
            ..RecordQuery::default()
        })
        .unwrap();
    assert_eq!(ada.len(), 3, "Global records are readable by every agent");
    let grace = store
        .list(&RecordQuery {
            agent: Some(common::agent("agent:grace")),
            ..RecordQuery::default()
        })
        .unwrap();
    assert_eq!(
        grace.len(),
        2,
        "another agent must not read the private record"
    );

    let limited = store
        .list(&RecordQuery {
            limit: Some(1),
            ..RecordQuery::default()
        })
        .unwrap();
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].id, id("list-1"));
}

#[test]
fn invalid_record_is_rejected_as_invalid_input_without_writing() {
    let (_dir, store, _path) = open_fixture();
    let mut bad = record("bad-1", "x", 1_000);
    bad.content = "   ".to_string();
    let error = error_of(store.put(&bad));
    assert!(
        matches!(&error, StorageError::InvalidInput(message) if message.contains("invalid record")),
        "expected InvalidInput, got {error:?}"
    );
    assert_eq!(store.content_fingerprint().value(), 0);
    assert!(store.list(&RecordQuery::default()).unwrap().is_empty());
    assert!(store.verify().unwrap().is_clean());
}

#[test]
fn tampered_record_row_fails_structured_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    store.put(&record("tamper-1", "original", 1_000)).unwrap();
    drop(store);

    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute(
            "UPDATE records SET body = '{not-json' WHERE id = 'tamper-1'",
            [],
        )
        .unwrap();
    }

    let error = error_of(Store::open(&path, StoreConfig::default()));
    match &error {
        StorageError::Integrity(message) => {
            assert!(
                message.contains("tamper-1"),
                "integrity message must name the offending record: {message}"
            );
        }
        other => panic!("expected Integrity, got {other:?}"),
    }
}

#[test]
fn content_tampering_is_detected_by_the_record_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    store.put(&record("tamper-2", "original", 1_000)).unwrap();
    drop(store);

    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute(
            "UPDATE records SET content = 'tampered' WHERE id = 'tamper-2'",
            [],
        )
        .unwrap();
    }

    let error = error_of(Store::open(&path, StoreConfig::default()));
    match &error {
        StorageError::Integrity(message) => assert!(
            message.contains("fingerprint"),
            "integrity message must name the fingerprint drift: {message}"
        ),
        other => panic!("expected Integrity, got {other:?}"),
    }
}

#[test]
fn verification_preserves_current_and_historical_corruption_order() {
    let (_dir, store, path) = open_fixture();
    // Exercise both sides of the 1,024/1,025 split with two version
    // chains and a missing current version. SQLite binary ordering puts
    // the 1,023 "a0..." rows before "a1" and "b0..." after "b".
    let mut rows: Vec<_> = (0..1023)
        .map(|n| record(&format!("a0{n}"), "left", 1))
        .chain((0..1022).map(|n| record(&format!("b0{n}"), "right", 1)))
        .collect();
    rows.extend([
        record("a1", "initial", 1),
        record("b", "second", 1),
        record("c", "third", 1),
    ]);
    store.put_batch(&rows).unwrap();
    store.put(&version("a1", "updated", 2)).unwrap();
    let db = rusqlite::Connection::open(path).unwrap();
    db.execute_batch(
        "UPDATE record_history SET snapshot = '{' WHERE record_id IN ('a1','c');
         DELETE FROM record_history WHERE record_id = 'b';",
    )
    .unwrap();
    let report = store.verify().unwrap();
    use IntegrityProblemKind::{CorruptRow, MissingHistory};
    assert_eq!(
        (
            report.checked_records,
            report.checked_history_rows,
            report.write_counter
        ),
        (2048, 2048, 2049)
    );
    let observed: Vec<_> = report
        .problems
        .iter()
        .map(|p| (p.record_id.as_deref().unwrap(), &p.kind))
        .collect();
    assert_eq!(
        observed,
        [
            ("a1", &CorruptRow),
            ("b", &MissingHistory),
            ("c", &CorruptRow),
            ("a1", &CorruptRow),
            ("a1", &CorruptRow),
            ("c", &CorruptRow)
        ]
    );
    assert!(report.problems[3].detail.contains("version 1"));
    assert!(report.problems[4].detail.contains("version 2"));

    // Historical fingerprints were not read by the current-version check.
    db.execute_batch("UPDATE record_history SET content_fingerprint = 'invalid' WHERE record_id = 'a1' AND version_no = 1;").unwrap();
    assert_eq!(store.verify().unwrap().problems.len(), observed.len());
    db.execute_batch("UPDATE record_history SET content_fingerprint = 'invalid' WHERE record_id = 'a1' AND version_no = 2;").unwrap();
    assert!(
        matches!(store.verify(), Err(StorageError::Sqlite(rusqlite::Error::InvalidColumnType(1, column, _))) if column == "content_fingerprint")
    );
}

#[test]
fn missing_history_row_is_reported_as_missing_history() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    store.put(&record("tamper-3", "original", 1_000)).unwrap();
    drop(store);

    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute(
            "DELETE FROM record_history WHERE record_id = 'tamper-3'",
            [],
        )
        .unwrap();
    }

    let error = error_of(Store::open(&path, StoreConfig::default()));
    match &error {
        StorageError::Integrity(message) => assert!(
            message.contains("missing history") || message.contains("tamper-3"),
            "integrity message must name the missing history: {message}"
        ),
        other => panic!("expected Integrity, got {other:?}"),
    }
}

#[test]
fn corrupted_database_file_is_a_structured_failure_not_a_panic() {
    use std::io::{Seek, SeekFrom, Write};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    for index in 0..40 {
        store
            .put(&record(
                &format!("corrupt-{index}"),
                &format!("payload {index} {}", "x".repeat(200)),
                1_000 + index as i64,
            ))
            .unwrap();
    }
    drop(store);

    let len = std::fs::metadata(&path).unwrap().len();
    assert!(len > 8_192, "fixture database must span several pages");
    {
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(4_096)).unwrap();
        file.write_all(&[0xFF_u8; 16]).unwrap();
        file.sync_all().unwrap();
    }

    let error = error_of(Store::open(&path, StoreConfig::default()));
    match &error {
        StorageError::Integrity(message) => assert!(!message.is_empty()),
        StorageError::Sqlite(_) => {}
        other => panic!("expected a structured Integrity or Sqlite failure, got {other:?}"),
    }
    assert!(
        !error.to_string().is_empty(),
        "a corrupt store must fail with a human-readable structured error"
    );
}

#[test]
fn integrity_problem_kind_is_exposed_for_reports() {
    let problem_kind = IntegrityProblemKind::FingerprintMismatch;
    assert_eq!(problem_kind, IntegrityProblemKind::FingerprintMismatch);
    assert_ne!(problem_kind, IntegrityProblemKind::MissingHistory);
}

#[test]
fn restore_is_visible_on_a_path_that_did_not_exist_before() {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("source").join("rhizoma.sqlite3");
    let store = Store::open(&source_path, StoreConfig::default()).unwrap();
    store.put(&record("restore-1", "one", 1_000)).unwrap();
    store.put(&record("restore-2", "two", 2_000)).unwrap();
    drop(store);

    let dest = dir
        .path()
        .join("nested")
        .join("dest")
        .join("rhizoma.sqlite3");
    Store::restore(&source_path, &dest).expect("restore into a fresh path");
    assert!(dest.is_file());
    assert!(Path::new(&dest).exists());

    let restored = Store::open(&dest, StoreConfig::default()).unwrap();
    assert_eq!(restored.list(&RecordQuery::default()).unwrap().len(), 2);
    assert!(restored.verify().unwrap().is_clean());
}

#[test]
fn bundled_sqlite_compiles_fts5_for_the_derived_index_layer() {
    // rusqlite 0.38 has no separate `fts5` feature: the bundled SQLite build
    // enables SQLITE_ENABLE_FTS5 itself (ADR-007 keeps FTS5 in the canonical file).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    drop(store);

    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute_batch(
        "CREATE VIRTUAL TABLE probe_fts USING fts5(content);
         INSERT INTO probe_fts (content) VALUES ('hello world');",
    )
    .expect("FTS5 must be available in the bundled SQLite build");
    let hits: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM probe_fts WHERE probe_fts MATCH 'hello'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(hits, 1, "an FTS5 MATCH query must find the indexed row");
}
