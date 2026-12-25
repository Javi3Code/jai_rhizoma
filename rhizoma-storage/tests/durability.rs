//! Durability contract: backup/restore/compact, WAL crash images and concurrent
//! readers against the single writer actor.

mod common;

use common::{id, record, sidecar};
use rhizoma_domain::RecordQuery;
use rhizoma_storage::{StorageError, Store, StoreConfig};
use std::fs;
use std::path::Path;
use std::sync::Arc;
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
fn backup_restore_and_compact_round_trip() {
    let (dir, store, path) = open_fixture();
    for index in 0..3 {
        store
            .put(&record(
                &format!("rec-{index}"),
                &format!("content {index}"),
                1_000 + index as i64,
            ))
            .unwrap();
    }

    let backup_path = dir.path().join("backups").join("backup-1.sqlite3");
    store.backup(&backup_path).expect("first backup");
    assert!(
        backup_path.is_file(),
        "backup must create the destination file"
    );
    // A second backup over the same destination is an atomic replacement.
    store
        .backup(&backup_path)
        .expect("second backup over existing file");

    let backup_store = Store::open(&backup_path, StoreConfig::default()).unwrap();
    assert_eq!(backup_store.list(&RecordQuery::default()).unwrap().len(), 3);
    let backup_report = backup_store.verify().unwrap();
    assert!(backup_report.is_clean(), "{:?}", backup_report.problems);
    drop(backup_store);

    // The original diverges after the backup.
    store.put(&record("rec-3", "after backup", 5_000)).unwrap();
    assert_eq!(store.list(&RecordQuery::default()).unwrap().len(), 4);
    drop(store);

    // Restore replaces the canonical file atomically from the version-gated backup.
    Store::restore(&backup_path, &path).expect("restore backup over the canonical path");
    assert!(
        !sidecar(&path, "-wal").exists(),
        "restore must not leave a stale WAL beside the replaced file"
    );

    let reopened = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(reopened.list(&RecordQuery::default()).unwrap().len(), 3);
    assert!(reopened.get(&id("rec-3"), None).unwrap().is_none());

    reopened.compact().expect("compact");
    assert!(reopened.verify().unwrap().is_clean());
    assert_eq!(reopened.list(&RecordQuery::default()).unwrap().len(), 3);
    assert_eq!(
        reopened.content_fingerprint().value(),
        3,
        "the write counter restored from the backup is the backed-up value (three puts)"
    );
}

#[test]
fn backup_preserves_the_write_counter_and_open_after_backup_keeps_working() {
    let (dir, store, _path) = open_fixture();
    store.put(&record("bp-1", "one", 1_000)).unwrap();
    let fp_before = store.content_fingerprint();

    let backup_path = dir.path().join("backup.sqlite3");
    store.backup(&backup_path).unwrap();
    assert_eq!(
        store.content_fingerprint(),
        fp_before,
        "backup must not count as a write"
    );

    let backup_store = Store::open(&backup_path, StoreConfig::default()).unwrap();
    assert_eq!(backup_store.content_fingerprint(), fp_before);
    assert_eq!(
        backup_store
            .get(&id("bp-1"), None)
            .unwrap()
            .unwrap()
            .content,
        "one"
    );
}

#[test]
fn restore_refuses_a_corrupt_source_without_touching_the_destination() {
    let (dir, store, path) = open_fixture();
    store.put(&record("keep-1", "one", 1_000)).unwrap();
    drop(store);

    let bad_source = dir.path().join("bad-source.sqlite3");
    fs::copy(&path, &bad_source).unwrap();
    {
        let conn = rusqlite::Connection::open(&bad_source).unwrap();
        conn.execute(
            "UPDATE records SET body = '{broken' WHERE id = 'keep-1'",
            [],
        )
        .unwrap();
    }

    let dest = dir.path().join("dest.sqlite3");
    let error = error_of(Store::restore(&bad_source, &dest));
    assert!(
        matches!(&error, StorageError::Integrity(_)),
        "restore must verify the source before replacing the destination: {error:?}"
    );
    assert!(
        !dest.exists(),
        "a refused restore must not create the destination"
    );
}

#[test]
fn wal_crash_image_replays_on_reopen() {
    let (dir, store, path) = open_fixture();
    for index in 0..20 {
        store
            .put(&record(
                &format!("crash-{index}"),
                &format!("line {index}"),
                5_000 + index as i64,
            ))
            .unwrap();
    }

    let wal = sidecar(&path, "-wal");
    assert!(
        wal.is_file(),
        "an open WAL store must have an active -wal sidecar to make a crash image meaningful"
    );

    // Copy the database and its WAL while the store is still open: this is the
    // on-disk image a hard crash would leave behind (no graceful close, no checkpoint).
    let crash_dir = dir.path().join("crash-image");
    fs::create_dir_all(&crash_dir).unwrap();
    let crash_path = crash_dir.join("rhizoma.sqlite3");
    fs::copy(&path, &crash_path).unwrap();
    for suffix in ["-wal", "-shm"] {
        let src = sidecar(&path, suffix);
        if src.is_file() {
            fs::copy(&src, sidecar(&crash_path, suffix)).unwrap();
        }
    }

    let recovered =
        Store::open(&crash_path, StoreConfig::default()).expect("crash image must recover");
    let recovered_records = recovered.list(&RecordQuery::default()).unwrap();
    assert_eq!(
        recovered_records.len(),
        20,
        "every committed write must survive the crash image"
    );
    let report = recovered.verify().unwrap();
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_records, 20);

    // The original store is unaffected and still accepts writes.
    store.put(&record("crash-20", "line 20", 6_000)).unwrap();
    assert_eq!(store.list(&RecordQuery::default()).unwrap().len(), 21);
}

#[test]
fn writer_actor_serializes_concurrent_writers_and_readers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Arc::new(
        Store::open(
            &path,
            StoreConfig {
                read_pool_size: 2,
                busy_timeout_ms: 5_000,
            },
        )
        .expect("open store"),
    );

    let mut handles = Vec::new();
    for writer in 0..4u32 {
        let store = Arc::clone(&store);
        handles.push(std::thread::spawn(move || {
            for index in 0..25u32 {
                let record = record(
                    &format!("w{writer}-r{index}"),
                    &format!("writer {writer} record {index}"),
                    10_000 + i64::from(writer) * 1_000 + i64::from(index),
                );
                store.put(&record).expect("concurrent put must succeed");
            }
        }));
    }
    for _ in 0..2 {
        let store = Arc::clone(&store);
        handles.push(std::thread::spawn(move || {
            for _ in 0..60 {
                let listed = store
                    .list(&RecordQuery::default())
                    .expect("concurrent list");
                assert!(listed.len() <= 100, "never more records than were written");
                let _ = store.get(&id("w0-r0"), None).expect("concurrent get");
            }
        }));
    }
    for handle in handles {
        handle.join().expect("worker thread must not panic");
    }

    let all = store.list(&RecordQuery::default()).unwrap();
    assert_eq!(
        all.len(),
        100,
        "the writer actor must serialize every committed write"
    );
    let report = store.verify().unwrap();
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_records, 100);
    assert_eq!(report.checked_history_rows, 100);
    assert_eq!(store.content_fingerprint().value(), 100);
}

#[test]
fn concurrent_as_of_reads_never_fail_during_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rhizoma.sqlite3");
    let store = Arc::new(Store::open(&path, StoreConfig::default()).unwrap());
    store.put(&record("shared-0", "base", 1_000)).unwrap();

    let writer = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || {
            for index in 1..20i64 {
                store
                    .put(&record(
                        "shared-0",
                        &format!("version {index}"),
                        1_000 + index * 100,
                    ))
                    .expect("version write");
            }
        })
    };
    let reader = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || {
            for _ in 0..100 {
                let current = store
                    .get(&id("shared-0"), None)
                    .expect("read current")
                    .unwrap();
                assert!(
                    current.content.starts_with("base") || current.content.starts_with("version")
                );
                let at = store
                    .get(&id("shared-0"), Some(1_050))
                    .expect("read as-of")
                    .unwrap();
                assert_eq!(
                    at.content, "base",
                    "as-of before any change stays the original version"
                );
            }
        })
    };
    writer.join().unwrap();
    reader.join().unwrap();

    let report = store.verify().unwrap();
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, 20);
    assert!(Path::new(&path).is_file());
}
