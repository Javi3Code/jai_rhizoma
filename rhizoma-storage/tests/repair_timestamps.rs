//! Repair/backfill contract for epoch-0 imported records: the repair path
//! re-reads the source instants and updates records whose `created_at_ms` is
//! 0 — idempotent, transactional, never overwriting a non-zero timestamp, and
//! skipping records it cannot safely repair (closed versions, no source match).

use std::path::Path;

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, RecordQuery, Scope, SemanticBody,
    SourceRef, Timestamp,
};
use rhizoma_storage::import::{ImportSource, RepairAction, repair_record_timestamps};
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

fn ts(ms: i64) -> Timestamp {
    Timestamp::from_millis(ms).expect("valid timestamp")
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

fn epoch0_record(id: &str, content: &str) -> MemoryRecord {
    MemoryRecord::new(
        MemoryId::new(id.to_string()).expect("valid id"),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new(format!("title {id}"), content.to_string(), None)
                .expect("valid body"),
        ),
        Scope::Global,
        AgentId::new("importer").expect("valid agent"),
        SourceRef::new("engram", None, None).expect("valid source"),
        ts(0),
    )
    .expect("epoch-0 record")
}

/// The repair path backfills epoch-0 records from the source instants:
/// idempotent, transactional, and it never overwrites a non-zero timestamp.
#[test]
fn repair_backfills_epoch_zero_records_idempotently() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("engram.db");
    {
        let conn = create_engram_db(&source);
        insert_engram_row(
            &conn,
            "eng-1",
            Some("2026-11-27 18:39:04"),
            Some("2026-12-06 17:40:53.699678000"),
            None,
        );
        insert_engram_row(
            &conn,
            "eng-2",
            Some("2026-11-27 18:39:04"),
            Some("2026-11-27 18:39:04"),
            None,
        );
        drop(conn);
    }

    let (store, _store_path) = store_fixture(root.path());
    // Seed the store the way the buggy import left it: epoch-0 records whose
    // ids match the source rows.
    store
        .put(&epoch0_record("eng-1", "content eng-1"))
        .expect("seed");
    store
        .put(&epoch0_record("eng-2", "content eng-2"))
        .expect("seed");
    // A record with a non-zero created_at that must never be overwritten.
    let keep = MemoryRecord::new(
        MemoryId::new("keep-1".to_string()).expect("valid id"),
        "keep content",
        MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new("keep title", "keep content", None).expect("valid body"),
        ),
        Scope::Global,
        AgentId::new("agent:test").expect("valid agent"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        ts(1_700_000_000_000),
    )
    .expect("keep record");
    store.put(&keep).expect("seed non-zero record");

    let sources = vec![ImportSource::Engram {
        path: source.clone(),
    }];
    let report = repair_record_timestamps(&store, &sources).expect("repair run");
    assert_eq!(report.scanned, 3);
    assert_eq!(report.repaired, 2);
    assert_eq!(report.skipped, 1, "the non-zero record is never touched");

    let rec1 = record_of(&store, "eng-1");
    assert_eq!(rec1.created_at.millis(), 1_795_804_744_000);
    assert_eq!(rec1.updated_at.millis(), 1_796_578_853_699);
    assert_eq!(rec1.bi_temporal.record_time.millis(), 1_795_804_744_000);
    assert_eq!(store.record_version(&rec1.id).expect("version"), Some(2));

    let rec2 = record_of(&store, "eng-2");
    assert_eq!(rec2.created_at.millis(), 1_795_804_744_000);
    assert_eq!(rec2.updated_at.millis(), 1_795_804_744_000);

    // The non-zero record is untouched and still version 1.
    let kept = record_of(&store, "keep-1");
    assert_eq!(kept.created_at.millis(), 1_700_000_000_000);
    assert_eq!(kept.updated_at.millis(), 1_700_000_000_000);
    assert_eq!(store.record_version(&kept.id).expect("version"), Some(1));

    // Idempotent: a second run repairs nothing and appends no version.
    let again = repair_record_timestamps(&store, &sources).expect("second repair run");
    assert_eq!(again.scanned, 3);
    assert_eq!(again.repaired, 0);
    assert_eq!(store.record_version(&rec1.id).expect("version"), Some(2));
    assert_eq!(
        record_of(&store, "eng-1").created_at.millis(),
        1_795_804_744_000
    );

    // The store stays verifiable after the repair writes.
    let verify = store.verify().expect("verify");
    assert!(verify.is_clean(), "{:?}", verify.problems);
    // Full-store listing still round-trips every record.
    let all = store.list(&RecordQuery::default()).expect("list");
    assert_eq!(all.len(), 3);
}

/// The repair path skips records it cannot safely repair: closed (invalidated)
/// epoch-0 records and epoch-0 records with no matching source row.
#[test]
fn repair_skips_closed_and_unmatched_records() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("engram.db");
    {
        let conn = create_engram_db(&source);
        insert_engram_row(
            &conn,
            "eng-1",
            Some("2026-11-27 18:39:04"),
            Some("2026-11-27 18:39:04"),
            None,
        );
        drop(conn);
    }

    let (store, _store_path) = store_fixture(root.path());
    // `eng-1` matches the source row (valid instants) but is closed: the
    // repair must skip it rather than fabricate an invalidation instant.
    let mut closed = epoch0_record("eng-1", "content eng-1");
    closed.bi_temporal = closed
        .bi_temporal
        .invalidate(ts(0))
        .expect("invalidate at epoch");
    store.put(&closed).expect("seed closed record");

    let unmatched = epoch0_record("eng-unmatched", "unmatched content");
    store.put(&unmatched).expect("seed unmatched record");

    let sources = vec![ImportSource::Engram { path: source }];
    let report = repair_record_timestamps(&store, &sources).expect("repair run");
    assert_eq!(report.scanned, 2);
    assert_eq!(report.repaired, 0);
    assert_eq!(report.skipped, 2);
    assert!(
        report
            .details
            .iter()
            .all(|detail| detail.action == RepairAction::Skipped),
        "no record is repaired: {:?}",
        report.details
    );

    // Both records are untouched.
    assert_eq!(record_of(&store, "eng-1").created_at.millis(), 0);
    assert_eq!(record_of(&store, "eng-unmatched").created_at.millis(), 0);
    assert_eq!(
        store
            .record_version(&MemoryId::new("eng-1".to_string()).expect("id"))
            .expect("version"),
        Some(1)
    );
}
