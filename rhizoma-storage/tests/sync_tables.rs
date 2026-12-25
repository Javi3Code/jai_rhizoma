//! Additive sync persistence tests: `oplog` and `conflicts` live alongside the
//! untouched schema v1 tables (`meta`, `records`, `record_history`).

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef,
    Timestamp,
};
use rhizoma_storage::{ConflictRow, OplogRow, StorageError, Store, StoreConfig};
use rusqlite::Connection;
use tempfile::tempdir;

const LEGACY_META: &str = "CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
)";
const LEGACY_RECORDS: &str = "CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY NOT NULL,
    content TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL,
    owner TEXT NOT NULL,
    provenance TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    record_time_ms INTEGER NOT NULL,
    event_start_ms INTEGER,
    event_end_ms INTEGER,
    event_granularity TEXT,
    valid_from_ms INTEGER,
    valid_until_ms INTEGER,
    invalidated_at_ms INTEGER,
    confidence REAL NOT NULL,
    importance REAL NOT NULL,
    tags TEXT NOT NULL,
    entities TEXT NOT NULL,
    relations TEXT NOT NULL,
    references_json TEXT NOT NULL,
    status TEXT NOT NULL,
    metadata TEXT NOT NULL,
    retention TEXT NOT NULL,
    body TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_fingerprint INTEGER NOT NULL
)";
const LEGACY_HISTORY: &str = "CREATE TABLE IF NOT EXISTS record_history (
    record_id TEXT NOT NULL,
    version_no INTEGER NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    superseded_at_ms INTEGER,
    change_kind TEXT NOT NULL,
    content_fingerprint INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    PRIMARY KEY (record_id, version_no),
    FOREIGN KEY (record_id) REFERENCES records (id)
)";

fn normalize(sql: &str) -> String {
    sql.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn legacy_database(path: &std::path::Path) {
    let conn = Connection::open(path).expect("create legacy database");
    conn.execute_batch(&format!(
        "{LEGACY_META};\n{LEGACY_RECORDS};\n\
         CREATE INDEX IF NOT EXISTS idx_records_kind ON records (kind);\n\
         CREATE INDEX IF NOT EXISTS idx_records_status ON records (status);\n\
         CREATE INDEX IF NOT EXISTS idx_records_owner ON records (owner);\n\
         {LEGACY_HISTORY};\n\
         CREATE UNIQUE INDEX IF NOT EXISTS idx_history_recorded_at \
             ON record_history (record_id, recorded_at_ms);\n\
         INSERT OR IGNORE INTO meta (key, value) VALUES ('write_counter', '0');\n\
         PRAGMA user_version = 1;"
    ))
    .expect("seed legacy schema v1");
}

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("agent")
}

fn record(id_raw: &str, content: &str, at_ms: i64) -> MemoryRecord {
    let at = Timestamp::from_millis(at_ms).expect("timestamp");
    let body = SemanticBody::new("concept", format!("definition of {content}"), None).unwrap();
    let mut record = MemoryRecord::new(
        MemoryId::new(id_raw).expect("id"),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        Scope::Global,
        agent("agent:test"),
        SourceRef::new("rhizoma", None, None).unwrap(),
        at,
    )
    .unwrap();
    record.bi_temporal.record_time = at;
    record.updated_at = at;
    record.validate().unwrap();
    record
}

fn table_names(path: &std::path::Path) -> Vec<String> {
    let conn = Connection::open(path).unwrap();
    let mut statement = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .unwrap();
    statement
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

fn table_sql(path: &std::path::Path, table: &str) -> String {
    let conn = Connection::open(path).unwrap();
    conn.query_row(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [table],
        |row| row.get::<_, String>(0),
    )
    .unwrap()
}

#[test]
fn additive_tables_keep_legacy_schema_v1_and_preserve_existing_rows() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("legacy.db");
    legacy_database(&path);
    assert_eq!(
        table_names(&path),
        vec!["meta", "record_history", "records"]
    );
    let legacy_sql: Vec<(String, String)> = ["meta", "records", "record_history"]
        .iter()
        .map(|table| (table.to_string(), normalize(&table_sql(&path, table))))
        .collect();

    let store = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(store.schema_version(), 1);
    assert_eq!(store.schema_version(), rhizoma_storage::SCHEMA_VERSION);
    assert!(store.verify().unwrap().is_clean());
    let tables = table_names(&path);
    for expected in ["meta", "records", "record_history", "oplog", "conflicts"] {
        assert!(
            tables.contains(&expected.to_string()),
            "missing table {expected}"
        );
    }
    for (table, before) in &legacy_sql {
        assert_eq!(
            normalize(&table_sql(&path, table)),
            *before,
            "schema v1 table `{table}` must remain byte-for-byte unchanged"
        );
    }
    let user_version: i64 = Connection::open(&path)
        .unwrap()
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(user_version, 1, "additive tables do not bump user_version");

    store.put(&record("rec-1", "first", 1_000)).unwrap();
    store.put(&record("rec-1", "second", 1_001)).unwrap();
    store.put(&record("rec-2", "other", 1_002)).unwrap();
    let fingerprint_before = store.content_fingerprint();
    let current_before = store.get(&MemoryId::new("rec-1").unwrap(), None).unwrap();
    let as_of_before = store
        .get(&MemoryId::new("rec-1").unwrap(), Some(1_000))
        .unwrap();

    assert!(
        store
            .append_oplog_entry("agent:a", 1, 1_010, "{}", "{\"op\":\"x\"}")
            .unwrap()
    );
    store
        .upsert_conflict(
            "rec-1",
            "content",
            "[{\"actor\":\"agent:a\",\"counter\":1,\"value\":\"x\"}]",
            1_011,
        )
        .unwrap();
    assert_eq!(
        store.content_fingerprint(),
        fingerprint_before,
        "sync metadata writes never bump the record write counter"
    );
    drop(store);

    let reopened = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(reopened.schema_version(), 1);
    assert_eq!(
        reopened
            .get(&MemoryId::new("rec-1").unwrap(), None)
            .unwrap(),
        current_before
    );
    assert_eq!(
        reopened
            .get(&MemoryId::new("rec-1").unwrap(), Some(1_000))
            .unwrap(),
        as_of_before
    );
    assert_eq!(reopened.oplog_len().unwrap(), 1);
    assert_eq!(reopened.conflicts(None).unwrap().len(), 1);
    assert!(reopened.verify().unwrap().is_clean());
}

#[test]
fn oplog_table_is_append_only_idempotent_and_compacts_at_checkpoints() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("sync.db"), StoreConfig::default()).unwrap();

    assert!(
        store
            .append_oplog_entry("agent:a", 1, 1_001, "{}", "{\"op\":\"add_tag\"}")
            .unwrap()
    );
    assert!(
        !store
            .append_oplog_entry("agent:a", 1, 1_001, "{}", "{\"op\":\"add_tag\"}")
            .unwrap(),
        "identical append is idempotent"
    );
    let error = store
        .append_oplog_entry("agent:a", 1, 1_001, "{}", "{\"op\":\"other\"}")
        .expect_err("same stamp with different payload must be refused");
    assert!(matches!(error, StorageError::Conflict(_)), "got {error:?}");
    assert!(matches!(
        store.append_oplog_entry("agent:a", 0, 1_001, "{}", "{}"),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.append_oplog_entry(" ", 1, 1_001, "{}", "{}"),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.append_oplog_entry("agent:a", 2, 1_002, "not-json", "{}"),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.append_oplog_entry("agent:a", 2, 1_002, "{}", "not-json"),
        Err(StorageError::InvalidInput(_))
    ));

    store
        .append_oplog_entry("agent:b", 1, 1_003, "{}", "{\"op\":\"b\"}")
        .unwrap();
    store
        .append_oplog_entry("agent:a", 2, 1_004, "{}", "{\"op\":\"a2\"}")
        .unwrap();
    assert_eq!(store.oplog_len().unwrap(), 3);
    let rows: Vec<OplogRow> = store.oplog_entries().unwrap();
    let order: Vec<(String, u64)> = rows.iter().map(|r| (r.actor.clone(), r.counter)).collect();
    assert_eq!(
        order,
        vec![
            ("agent:a".to_string(), 1),
            ("agent:b".to_string(), 1),
            ("agent:a".to_string(), 2)
        ]
    );
    assert_eq!(rows[0].at_ms, 1_001);
    assert_eq!(rows[0].payload_json, "{\"op\":\"add_tag\"}");

    let removed = store
        .compact_oplog_through(&[("agent:a".to_string(), 1)])
        .unwrap();
    assert_eq!(removed, 1);
    assert_eq!(store.oplog_len().unwrap(), 2);
    assert_eq!(
        store
            .compact_oplog_through(&[("agent:a".to_string(), 1)])
            .unwrap(),
        0,
        "compaction is idempotent"
    );
    assert_eq!(
        store
            .compact_oplog_through(&[("agent:a".to_string(), 2)])
            .unwrap(),
        1
    );
    let remaining = store.oplog_entries().unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].actor, "agent:b");
    assert_eq!(remaining[0].counter, 1);
}

#[test]
fn oplog_identical_append_requires_the_full_row_including_timestamp() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("sync-ts.db"), StoreConfig::default()).unwrap();

    assert!(
        store
            .append_oplog_entry("agent:a", 1, 1_001, "{}", "{\"op\":\"add_tag\"}")
            .unwrap()
    );
    assert!(
        !store
            .append_oplog_entry("agent:a", 1, 1_001, "{}", "{\"op\":\"add_tag\"}")
            .unwrap(),
        "a fully identical row is an idempotent append"
    );

    let error = store
        .append_oplog_entry("agent:a", 1, 1_999, "{}", "{\"op\":\"add_tag\"}")
        .expect_err("same stamp with a different at_ms must be refused, not deduplicated");
    assert!(matches!(error, StorageError::Conflict(_)), "got {error:?}");
    assert_eq!(
        store.oplog_len().unwrap(),
        1,
        "refused append leaves the log unchanged"
    );
    let rows = store.oplog_entries().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].at_ms, 1_001, "stored timestamp is not overwritten");
    assert_eq!(rows[0].payload_json, "{\"op\":\"add_tag\"}");
}

#[test]
fn conflicts_table_stores_both_versions_and_can_be_cleared() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("conflicts.db"), StoreConfig::default()).unwrap();

    let versions = "[{\"actor\":\"agent:a\",\"counter\":1,\"value\":\"A\"},\
                    {\"actor\":\"agent:b\",\"counter\":1,\"value\":\"B\"}]";
    store
        .upsert_conflict("rec-1", "content", versions, 1_010)
        .unwrap();
    store
        .upsert_conflict(
            "rec-2",
            "importance",
            "[{\"actor\":\"agent:a\",\"counter\":2,\"value\":0.5}]",
            1_011,
        )
        .unwrap();
    assert!(matches!(
        store.upsert_conflict("rec-1", "content", "not-json", 1_012),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.upsert_conflict("rec-1", " ", versions, 1_012),
        Err(StorageError::InvalidInput(_))
    ));

    let all: Vec<ConflictRow> = store.conflicts(None).unwrap();
    assert_eq!(all.len(), 2);
    let rec1: Vec<ConflictRow> = store.conflicts(Some("rec-1")).unwrap();
    assert_eq!(rec1.len(), 1);
    assert_eq!(rec1[0].field, "content");
    assert_eq!(rec1[0].versions_json, versions);
    assert_eq!(rec1[0].recorded_at_ms, 1_010);
    assert!(store.conflicts(Some("rec-missing")).unwrap().is_empty());

    let updated = "[{\"actor\":\"agent:c\",\"counter\":3,\"value\":\"C\"}]";
    store
        .upsert_conflict("rec-1", "content", updated, 1_020)
        .unwrap();
    let rec1 = store.conflicts(Some("rec-1")).unwrap();
    assert_eq!(rec1.len(), 1);
    assert_eq!(rec1[0].versions_json, updated);
    assert_eq!(rec1[0].recorded_at_ms, 1_020);

    assert!(store.clear_conflict("rec-1", "content").unwrap());
    assert!(!store.clear_conflict("rec-1", "content").unwrap());
    assert!(store.conflicts(Some("rec-1")).unwrap().is_empty());
    assert_eq!(store.conflicts(None).unwrap().len(), 1);
}

#[test]
fn additive_meta_values_are_persisted_and_reserved_keys_are_refused() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("meta.db");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(store.meta_value("sync_checkpoint").unwrap(), None);
    let fingerprint = store.content_fingerprint();

    store
        .set_meta_value("sync_checkpoint", "{\"version\":{\"agent:a\":3}}")
        .unwrap();
    assert_eq!(
        store.meta_value("sync_checkpoint").unwrap().as_deref(),
        Some("{\"version\":{\"agent:a\":3}}")
    );
    store
        .set_meta_value("sync_checkpoint", "{\"version\":{}}")
        .unwrap();
    assert_eq!(
        store.meta_value("sync_checkpoint").unwrap().as_deref(),
        Some("{\"version\":{}}")
    );
    assert_eq!(store.content_fingerprint(), fingerprint);

    for reserved in ["schema_version", "write_counter", "migration_journal", " "] {
        let error = store
            .set_meta_value(reserved, "x")
            .expect_err("reserved or blank meta key must be refused");
        assert!(
            matches!(error, StorageError::InvalidInput(_)),
            "got {error:?}"
        );
    }
    drop(store);

    let reopened = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(
        reopened.meta_value("sync_checkpoint").unwrap().as_deref(),
        Some("{\"version\":{}}")
    );
    assert!(reopened.verify().unwrap().is_clean());
}

#[test]
fn sync_tables_survive_backup_and_restore() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("src.db"), StoreConfig::default()).unwrap();
    store
        .append_oplog_entry("agent:a", 1, 1_001, "{}", "{\"op\":\"x\"}")
        .unwrap();
    store
        .upsert_conflict(
            "rec-1",
            "content",
            "[{\"actor\":\"agent:a\",\"counter\":1,\"value\":\"x\"}]",
            1_002,
        )
        .unwrap();
    let backup = dir.path().join("backup.db");
    store.backup(&backup).unwrap();
    let restored = dir.path().join("restored.db");
    Store::restore(&backup, &restored).unwrap();

    for path in [backup, restored] {
        let opened = Store::open(&path, StoreConfig::default()).unwrap();
        assert_eq!(opened.schema_version(), 1);
        assert_eq!(opened.oplog_entries().unwrap().len(), 1);
        assert_eq!(opened.conflicts(None).unwrap().len(), 1);
        assert!(opened.verify().unwrap().is_clean());
    }
}
