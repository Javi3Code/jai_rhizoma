//! Import timestamp contract (regression for the epoch-0 import bug):
//!
//! Engram writes instants with SQLite `datetime('now')` — the naive
//! `YYYY-MM-DD HH:MM:SS` shape, UTC, no `T` and no offset designator. Those
//! instants (plus ISO-8601 ones with `T`/`Z`/offsets and fractional seconds)
//! must convert to the correct UTC epoch milliseconds in the canonical store.
//! Unparseable or NULL instants must degrade to epoch 0 without failing the
//! run. The repair path backfills epoch-0 records idempotently and never
//! overwrites a non-zero timestamp.

use std::path::Path;

use rhizoma_domain::{MemoryId, MemoryRecord};
use rhizoma_storage::import::{ImportConfig, ImportSource, import};
use rhizoma_storage::{Store, StoreConfig};
use rusqlite::Connection;
use tempfile::TempDir;

fn root() -> TempDir {
    tempfile::tempdir().expect("tempdir")
}

fn store_fixture(root: &Path) -> (Store, std::path::PathBuf) {
    let path = root.join("store").join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).expect("open canonical store");
    (store, path)
}

fn source_dir(root: &Path) -> std::path::PathBuf {
    let dir = root.join("sources");
    std::fs::create_dir_all(&dir).expect("create source dir");
    dir
}

/// Engram-shaped `observations` table with the full optional column set the
/// reader projects (including the `datetime('now')` instant columns).
fn create_engram_db(path: &Path) -> Connection {
    let conn = Connection::open(path).expect("create engram fixture");
    conn.execute_batch(
        "CREATE TABLE observations (
            id TEXT PRIMARY KEY NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            tags TEXT NOT NULL,
            metadata TEXT NOT NULL,
            type TEXT,
            project TEXT,
            scope TEXT,
            session_id TEXT,
            topic_key TEXT,
            created_at TEXT,
            updated_at TEXT,
            deleted_at TEXT,
            expires_at TEXT,
            normalized_hash TEXT,
            revision_count INTEGER
        );",
    )
    .expect("create engram observations");
    conn
}

fn insert_engram_row(
    conn: &Connection,
    id: &str,
    created_at: Option<&str>,
    updated_at: Option<&str>,
    expires_at: Option<&str>,
) {
    conn.execute(
        "INSERT INTO observations (id, title, content, tags, metadata, created_at, updated_at, \
         expires_at) \
         VALUES (?1, ?2, ?3, '[]', '{}', ?4, ?5, ?6)",
        rusqlite::params![
            id,
            format!("title {id}"),
            format!("content {id}"),
            created_at,
            updated_at,
            expires_at
        ],
    )
    .expect("insert engram row");
}

fn record_of(store: &Store, id: &str) -> MemoryRecord {
    store
        .get(&MemoryId::new(id.to_string()).expect("valid id"), None)
        .expect("get record")
        .unwrap_or_else(|| panic!("record {id} missing from the store"))
}

/// Raw `created_at_ms` of one record straight from the canonical table.
fn raw_created_at_ms(store_path: &Path, id: &str) -> i64 {
    let conn = Connection::open(store_path).expect("open store for raw read");
    conn.query_row(
        "SELECT created_at_ms FROM records WHERE id = ?1",
        rusqlite::params![id],
        |row| row.get(0),
    )
    .expect("raw created_at_ms")
}

/// Engram `datetime('now')` instants (`YYYY-MM-DD HH:MM:SS`, UTC, no `T`)
/// land as the correct non-zero epoch milliseconds in the canonical store.
#[test]
fn engram_naive_datetime_instants_import_as_utc_epoch_millis() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("engram.db");
    {
        let conn = create_engram_db(&source);
        // The exact shapes observed in the live ~/.engram/engram.db.
        insert_engram_row(
            &conn,
            "eng-1",
            Some("2026-11-27 18:39:04"),
            Some("2026-11-27 18:39:04"),
            None,
        );
        insert_engram_row(
            &conn,
            "eng-2",
            Some("2026-12-06 17:40:53.699678000"),
            Some("2026-12-06 17:40:53.699678000"),
            None,
        );
        drop(conn);
    }

    let (store, store_path) = store_fixture(root.path());
    let sources = vec![ImportSource::Engram { path: source }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import engram");
    assert_eq!(report.imported, 2);
    assert!(
        report.verify.clean,
        "verify must be clean: {:?}",
        report.verify.problems
    );

    // 2026-11-27 18:39:04 UTC == 1_795_804_744_000 ms.
    let rec1 = record_of(&store, "eng-1");
    assert_eq!(rec1.created_at.millis(), 1_795_804_744_000);
    assert_eq!(rec1.updated_at.millis(), 1_795_804_744_000);
    assert_eq!(rec1.bi_temporal.record_time.millis(), 1_795_804_744_000);
    assert_eq!(raw_created_at_ms(&store_path, "eng-1"), 1_795_804_744_000);

    // Fractional seconds truncate to milliseconds: .699678 -> 699 ms.
    let rec2 = record_of(&store, "eng-2");
    assert_eq!(rec2.created_at.millis(), 1_796_578_853_699);
    assert_eq!(rec2.updated_at.millis(), 1_796_578_853_699);
    assert_eq!(raw_created_at_ms(&store_path, "eng-2"), 1_796_578_853_699);
}

/// A LocalStore source carrying the same naive shapes converts identically
/// (valid_from becomes the event-time instant).
#[test]
fn local_store_naive_instants_import_as_utc_epoch_millis() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("store.sqlite3");
    {
        let conn = Connection::open(&source).expect("create local store fixture");
        conn.execute_batch("PRAGMA user_version = 1;")
            .expect("stamp schema version");
        conn.execute_batch(
            "CREATE TABLE observations (
                key TEXT PRIMARY KEY NOT NULL,
                id TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL,
                valid_from TEXT,
                salience REAL NOT NULL DEFAULT 0.0,
                valence REAL NOT NULL DEFAULT 0.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                vector BLOB,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );",
        )
        .expect("create observations table");
        conn.execute(
            "INSERT INTO observations (key, id, title, content, tags, valid_from, created_at, \
             updated_at) \
             VALUES ('k1', 'ls-1', 'Naive note', 'naive instant row', '[]', \
             '2026-01-02 03:04:05', '2026-01-02 03:04:05', '2026-01-02 05:04:05')",
            [],
        )
        .expect("insert local row");
        drop(conn);
    }

    let (store, store_path) = store_fixture(root.path());
    let sources = vec![ImportSource::LocalStore { path: source }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import local store");
    assert_eq!(report.imported, 1);

    // 2026-01-02 03:04:05 UTC == 1_767_323_045_000 ms (same instant as the
    // `...T03:04:05Z` shape already pinned by the import contract tests).
    let rec = record_of(&store, "ls-1");
    assert_eq!(rec.created_at.millis(), 1_767_323_045_000);
    assert_eq!(rec.updated_at.millis(), 1_767_330_245_000);
    assert_eq!(
        rec.bi_temporal
            .event_time
            .and_then(|range| range.start)
            .map(|start| start.millis()),
        Some(1_767_323_045_000)
    );
    assert_eq!(raw_created_at_ms(&store_path, "ls-1"), 1_767_323_045_000);
}

/// NULL and unparseable instants degrade to epoch 0 without failing the run;
/// the affected rows are reported as transformed, the run stays clean.
#[test]
fn unparseable_or_null_instants_degrade_to_epoch_zero_without_failing() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("engram.db");
    {
        let conn = create_engram_db(&source);
        insert_engram_row(&conn, "eng-null", None, None, None);
        insert_engram_row(&conn, "eng-garbage", Some("not-a-date"), Some(""), None);
        insert_engram_row(
            &conn,
            "eng-good",
            Some("2026-11-27 18:39:04"),
            Some("2026-11-27 18:39:04"),
            Some("2027-01-01 00:00:00"),
        );
        drop(conn);
    }

    let (store, store_path) = store_fixture(root.path());
    let sources = vec![ImportSource::Engram { path: source }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import must not fail");
    assert_eq!(report.rejected, 0, "a bad instant never rejects a row");
    assert!(report.verify.clean);
    // Only the unparseable instant counts as a transformation; a NULL instant
    // is simply absent (existing contract) and degrades to 0 silently.
    assert_eq!(
        report.transformed, 1,
        "the garbage instant row is the one transformation: {:?}",
        report
    );

    let null_rec = record_of(&store, "eng-null");
    assert_eq!(null_rec.created_at.millis(), 0);
    assert_eq!(null_rec.updated_at.millis(), 0);
    assert_eq!(null_rec.bi_temporal.record_time.millis(), 0);
    assert_eq!(raw_created_at_ms(&store_path, "eng-null"), 0);

    let garbage_rec = record_of(&store, "eng-garbage");
    assert_eq!(garbage_rec.created_at.millis(), 0);
    assert_eq!(raw_created_at_ms(&store_path, "eng-garbage"), 0);

    // The good row in the same run is unaffected.
    let good_rec = record_of(&store, "eng-good");
    assert_eq!(good_rec.created_at.millis(), 1_795_804_744_000);
    // expires_at rides as metadata text (audited adapter shape, unchanged).
    assert_eq!(
        good_rec.metadata.get("expires_at").and_then(|v| v.as_str()),
        Some("2027-01-01 00:00:00")
    );
}
