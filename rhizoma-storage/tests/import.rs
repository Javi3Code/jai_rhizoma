//! Legacy import contract (ADR Part 4): probe/backup/transform/write/checkpoint/
//! verify/report over synthetic copies of every audited source shape.
//!
//! Every SQLite source is opened read-only and never written; the four required
//! report buckets (`imported`/`rejected`/`transformed`/`pending`, plus `skipped`
//! for cache sidecars that are not canonical truth) reconcile against the rows
//! observed by the probe.

use std::path::{Path, PathBuf};

use rhizoma_domain::{MemoryId, MemoryStatus, RecordQuery};
use rhizoma_storage::import::{
    ImportConfig, ImportError, ImportReport, ImportSource, SidecarKind, SourceKind, import,
    resume_import,
};
use rhizoma_storage::{Store, StoreConfig};
use rusqlite::{Connection, params};
use tempfile::TempDir;

/// Zlib stream (`zlib.compress`) of [`COMPRESSED_PLAIN`], generated once.
const ZLIB_CONTENT: &[u8] = &[
    120, 156, 75, 206, 207, 45, 40, 74, 45, 46, 78, 77, 81, 40, 51, 82, 200, 77, 205, 205, 47, 170,
    84, 72, 76, 202, 47, 45, 81, 72, 73, 45, 200, 201, 175, 204, 77, 205, 43, 41, 6, 0, 27, 230,
    14, 198,
];
const COMPRESSED_PLAIN: &str = "compressed v2 memory about deployments";

fn root() -> TempDir {
    tempfile::tempdir().expect("tempdir")
}

fn store_fixture(root: &Path) -> (Store, PathBuf) {
    let path = root.join("store").join("rhizoma.sqlite3");
    let store = Store::open(&path, StoreConfig::default()).expect("open canonical store");
    (store, path)
}

fn memory_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid record id")
}

fn source_dir(root: &Path) -> PathBuf {
    let dir = root.join("sources");
    std::fs::create_dir_all(&dir).expect("create source dir");
    dir
}

fn create_local_store_db(path: &Path, user_version: i64) -> Connection {
    let conn = Connection::open(path).expect("create local store fixture");
    conn.execute_batch(&format!("PRAGMA user_version = {user_version};"))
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
    conn
}

/// Inserts one LocalStore row; `content` may be text or a compressed blob.
// Mirrors the audited LocalStore row columns one for one.
#[allow(clippy::too_many_arguments)]
fn insert_local_row(
    conn: &Connection,
    key: &str,
    id: &str,
    title: &str,
    content: &rusqlite::types::Value,
    tags: &str,
    valid_from: Option<&str>,
    salience: f64,
    valence: f64,
    metadata: &str,
    created_at: &str,
) {
    conn.execute(
        "INSERT INTO observations (key, id, title, content, source, tags, valid_from, \
         salience, valence, metadata, vector, created_at, updated_at) \
         VALUES (?1, ?2, ?3, ?4, 'local', ?5, ?6, ?7, ?8, ?9, NULL, ?10, ?10)",
        params![
            key, id, title, content, tags, valid_from, salience, valence, metadata, created_at
        ],
    )
    .expect("insert local row");
}

fn text(value: &str) -> rusqlite::types::Value {
    rusqlite::types::Value::Text(value.to_string())
}

fn record_of(store: &Store, id: &str) -> rhizoma_domain::MemoryRecord {
    store
        .get(&memory_id(id), None)
        .expect("get record")
        .unwrap_or_else(|| panic!("record {id} must exist"))
}

fn all_records(store: &Store) -> Vec<rhizoma_domain::MemoryRecord> {
    store.list(&RecordQuery::default()).expect("list records")
}

fn local_store_v1_fixture(path: &Path) {
    let conn = create_local_store_db(path, 1);
    insert_local_row(
        &conn,
        "k1",
        "rec-1",
        "Deploy notes",
        &text("Deploy runs on Fridays"),
        "[\"deploy-ops\",\"ops\"]",
        Some("2026-01-02T03:04:05Z"),
        0.9,
        0.2,
        "{\"team\":\"core\"}",
        "2026-01-02T03:04:05Z",
    );
    insert_local_row(
        &conn,
        "k2",
        "rec-2",
        "Second note",
        &text("Second content"),
        "[]",
        None,
        0.5,
        0.0,
        "{}",
        "2026-01-03T00:00:00Z",
    );
}

#[test]
fn local_store_v1_imports_rows_and_preserves_ids_and_provenance() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("store.sqlite3");
    local_store_v1_fixture(&source);

    let (store, _store_path) = store_fixture(root.path());
    let sources = vec![ImportSource::LocalStore {
        path: source.clone(),
    }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import local v1");

    assert_eq!(report.imported, 2);
    assert_eq!(report.transformed, 0);
    assert_eq!(report.rejected, 0);
    assert_eq!(report.pending, 0);
    assert_eq!(report.skipped, 0);
    assert!(
        report.verify.clean,
        "verify must be clean: {:?}",
        report.verify.problems
    );
    assert_eq!(report.sources.len(), 1);
    assert_eq!(report.sources[0].kind, SourceKind::LocalStore);
    assert_eq!(report.sources[0].version, Some(1));
    assert_eq!(report.sources[0].rows_total, 2);

    let rec1 = record_of(&store, "rec-1");
    assert_eq!(rec1.content, "Deploy runs on Fridays");
    assert_eq!(rec1.importance, 0.9);
    assert_eq!(rec1.provenance.source.system, "local_store");
    assert_eq!(rec1.provenance.source.original_key.as_deref(), Some("k1"));
    assert!(rec1.tags.contains("deploy-ops"));
    assert!(rec1.tags.contains("ops"));
    assert_eq!(
        rec1.metadata.get("team").and_then(|value| value.as_str()),
        Some("core")
    );
    assert_eq!(
        rec1.bi_temporal
            .event_time
            .and_then(|range| range.start)
            .map(|start| start.millis()),
        Some(1_767_323_045_000)
    );
    assert_eq!(rec1.created_at.millis(), 1_767_323_045_000);

    let rec2 = record_of(&store, "rec-2");
    assert_eq!(rec2.content, "Second content");
    assert_eq!(rec2.provenance.source.original_key.as_deref(), Some("k2"));
}

#[test]
fn local_store_v2_decodes_compressed_content_markers() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("store.sqlite3");
    let conn = create_local_store_db(&source, 2);
    let mut blob = b"RZC1".to_vec();
    blob.extend_from_slice(ZLIB_CONTENT);
    insert_local_row(
        &conn,
        "k1",
        "v2-1",
        "Compressed note",
        &rusqlite::types::Value::Blob(blob),
        "[\"deploy-ops\"]",
        Some("2026-01-02T03:04:05Z"),
        0.8,
        0.0,
        "{}",
        "2026-01-02T03:04:05Z",
    );
    insert_local_row(
        &conn,
        "k2",
        "v2-2",
        "Plain note",
        &text("plain v2 row"),
        "[]",
        None,
        0.5,
        0.0,
        "{}",
        "2026-01-03T00:00:00Z",
    );
    drop(conn);

    let (store, _) = store_fixture(root.path());
    let sources = vec![ImportSource::LocalStore { path: source }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import local v2");

    assert_eq!(report.sources[0].version, Some(2));
    assert_eq!(
        report.transformed, 1,
        "the compressed row is a transformation"
    );
    assert_eq!(report.imported, 1, "the plain row is imported verbatim");
    assert_eq!(report.rejected, 0);

    let decoded = record_of(&store, "v2-1");
    assert_eq!(decoded.content, COMPRESSED_PLAIN);
    assert_eq!(record_of(&store, "v2-2").content, "plain v2 row");
}

#[test]
fn engram_shaped_database_imports_read_only() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("engram.db");
    {
        let conn = Connection::open(&source).expect("create engram fixture");
        conn.execute_batch(
            "CREATE TABLE observations (
                id TEXT PRIMARY KEY NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                metadata TEXT NOT NULL
            );",
        )
        .expect("create engram observations");
        conn.execute(
            "INSERT INTO observations (id, title, content, tags, metadata) \
             VALUES ('eng-1', 'Engram one', 'Engram content one', '[\"engram\",\"ops\"]', \
             '{\"project\":\"rhizoma\"}')",
            [],
        )
        .expect("insert engram row 1");
        conn.execute(
            "INSERT INTO observations (id, title, content, tags, metadata) \
             VALUES ('eng-2', 'Engram two', 'Engram content two', '[]', '{}')",
            [],
        )
        .expect("insert engram row 2");
    }

    let (store, _) = store_fixture(root.path());
    let sources = vec![ImportSource::Engram { path: source }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import engram");

    assert_eq!(report.sources[0].kind, SourceKind::Engram);
    assert_eq!(report.imported, 2);
    assert_eq!(report.rejected, 0);
    assert_eq!(report.sources[0].rows_total, 2);

    let record = record_of(&store, "eng-1");
    assert_eq!(record.content, "Engram content one");
    assert_eq!(record.provenance.source.system, "engram");
    assert_eq!(
        record.provenance.source.original_key.as_deref(),
        Some("eng-1")
    );
    assert!(record.tags.contains("engram"));
    assert!(record.tags.contains("ops"));
    assert_eq!(
        record
            .metadata
            .get("project")
            .and_then(|value| value.as_str()),
        Some("rhizoma")
    );
}

#[test]
fn memory_graph_edges_become_deterministic_records() {
    let root = root();
    let dir = source_dir(root.path());
    let source = dir.join("memory_graph.sqlite3");
    {
        let conn = Connection::open(&source).expect("create graph fixture");
        conn.execute_batch(
            "CREATE TABLE relations (
                src_id TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                weight REAL NOT NULL,
                valid_from TEXT,
                invalid_at TEXT,
                PRIMARY KEY (src_id, dst_id, kind)
            );
            CREATE TABLE memory_graph_meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO memory_graph_meta (key, value) VALUES ('version', '1');
            INSERT INTO relations (src_id, dst_id, kind, weight, valid_from, invalid_at) \
             VALUES ('rec-1', 'rec-2', 'relates_to', 0.75, '2026-01-02T00:00:00Z', NULL);
            INSERT INTO relations (src_id, dst_id, kind, weight, valid_from, invalid_at) \
             VALUES ('rec-2', 'rec-3', 'derives_from', 0.25, NULL, NULL);",
        )
        .expect("seed graph fixture");
    }

    let (store, _) = store_fixture(root.path());
    let sources = vec![ImportSource::MemoryGraph {
        path: source.clone(),
    }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import graph");

    assert_eq!(report.sources[0].kind, SourceKind::MemoryGraph);
    assert_eq!(report.sources[0].version, Some(1));
    assert_eq!(report.transformed, 2);
    assert_eq!(report.imported, 0);
    assert_eq!(report.rejected, 0);

    let records = all_records(&store);
    assert_eq!(records.len(), 2);
    let mut contents: Vec<&str> = records
        .iter()
        .map(|record| record.content.as_str())
        .collect();
    contents.sort_unstable();
    assert_eq!(
        contents,
        vec!["rec-1 relates_to rec-2", "rec-2 derives_from rec-3"]
    );
    let first = records
        .iter()
        .find(|record| record.content == "rec-1 relates_to rec-2")
        .expect("first edge record");
    assert_eq!(
        first
            .metadata
            .get("src_id")
            .and_then(|value| value.as_str()),
        Some("rec-1")
    );
    assert_eq!(
        first
            .metadata
            .get("dst_id")
            .and_then(|value| value.as_str()),
        Some("rec-2")
    );
    assert_eq!(
        first.metadata.get("kind").and_then(|value| value.as_str()),
        Some("relates_to")
    );
    assert_eq!(first.provenance.source.system, "memory_graph");

    // Same source into a second store yields identical ids and contents.
    let (second_store, _) = store_fixture(&root.path().join("second"));
    let second_report =
        import(&second_store, &sources, &ImportConfig::default()).expect("second graph import");
    assert_eq!(second_report.imported, report.imported);
    assert_eq!(second_report.transformed, report.transformed);
    let first_ids: Vec<String> = records.iter().map(|r| r.id.as_str().to_string()).collect();
    let second_records = all_records(&second_store);
    let second_ids: Vec<String> = second_records
        .iter()
        .map(|r| r.id.as_str().to_string())
        .collect();
    assert_eq!(first_ids, second_ids);
}

#[test]
fn gaia_state_imports_quarantine_records_and_skips_trace_and_audit_artifacts() {
    let root = root();
    let dir = source_dir(root.path()).join("gaia");
    std::fs::create_dir_all(dir.join("quarantine")).expect("quarantine dir");
    std::fs::write(
        dir.join("state.json"),
        "{\"schema_version\":1,\"cursor\":{\"last_key\":null},\"counters\":{}}",
    )
    .expect("state.json");
    std::fs::write(
        dir.join("quarantine").join("q-1.json"),
        "{\"key\":\"q-1\",\"content\":\"quarantined note\",\"reason\":\"superseded\",\
         \"created_at\":\"2026-01-02T03:04:05Z\",\"expires_at\":\"2026-04-02T03:04:05Z\",\
         \"observation\":{\"id\":\"q-1\",\"title\":\"Quarantined\"}}",
    )
    .expect("quarantine record");
    std::fs::write(dir.join("trace.jsonl"), "{\"op\":\"review\"}\n").expect("trace.jsonl");
    std::fs::write(dir.join("undo.jsonl"), "{\"op\":\"restore\"}\n").expect("undo.jsonl");

    let (store, _) = store_fixture(root.path());
    let sources = vec![ImportSource::GaiaState { dir }];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import gaia");

    assert_eq!(report.sources[0].kind, SourceKind::GaiaState);
    assert_eq!(report.sources[0].version, Some(1));
    assert_eq!(report.transformed, 1);
    assert_eq!(report.skipped, 2);
    assert_eq!(report.rejected, 0);
    assert_eq!(report.sources[0].rows_total, 3);

    let record = record_of(&store, "q-1");
    assert_eq!(record.content, "quarantined note");
    assert_eq!(record.status, MemoryStatus::Quarantined);
    assert_eq!(
        record
            .metadata
            .get("quarantine_reason")
            .and_then(|value| value.as_str()),
        Some("superseded")
    );
    assert_eq!(
        record
            .metadata
            .get("expires_at")
            .and_then(|value| value.as_str()),
        Some("2026-04-02T03:04:05Z")
    );
    assert_eq!(record.provenance.source.system, "gaia");
}

#[test]
fn json_array_jsonl_and_markdown_exports_go_through_the_audited_adapter() {
    let root = root();
    let dir = source_dir(root.path());

    let json_path = dir.join("export.json");
    std::fs::write(
        &json_path,
        r#"[
            {"id":"j1","content":"plain fact","title":"Plain","tags":["deploy-ops"],"salience":0.7},
            {"id":"j2","title":"no content here"},
            {"text":"alias body","name":"Alias title","labels":"Ops, Core","salience":5,"extra":"x"}
        ]"#,
    )
    .expect("json export");

    let jsonl_path = dir.join("export.jsonl");
    std::fs::write(
        &jsonl_path,
        "{\"id\":\"l1\",\"content\":\"line one\"}\nnot json\n{\"id\":\"l3\"}\n",
    )
    .expect("jsonl export");

    let markdown_path = dir.join("export.md");
    std::fs::write(
        &markdown_path,
        "## First note\nalpha body\n\n## Empty heading\n",
    )
    .expect("markdown export");

    let (store, _) = store_fixture(root.path());
    let sources = vec![
        ImportSource::JsonArray { path: json_path },
        ImportSource::Jsonl { path: jsonl_path },
        ImportSource::Markdown {
            path: markdown_path,
        },
    ];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import exports");

    assert_eq!(report.sources[0].kind, SourceKind::JsonExport);
    assert_eq!(report.sources[0].rows_total, 3);
    assert_eq!(report.sources[0].imported, 1);
    assert_eq!(report.sources[0].rejected, 1);
    assert_eq!(report.sources[0].transformed, 1);

    assert_eq!(report.sources[1].kind, SourceKind::JsonlExport);
    assert_eq!(report.sources[1].rows_total, 3);
    assert_eq!(report.sources[1].imported, 1);
    assert_eq!(report.sources[1].rejected, 2);

    assert_eq!(report.sources[2].kind, SourceKind::MarkdownExport);
    assert_eq!(report.sources[2].rows_total, 2);
    assert_eq!(report.sources[2].transformed, 1);
    assert_eq!(report.sources[2].rejected, 1);

    assert_eq!(report.imported, 2);
    assert_eq!(report.transformed, 2);
    assert_eq!(report.rejected, 4);
    assert_eq!(report.pending, 0);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.rejected_rows.len(), 4);

    // Rejected rows carry a reason and a source key.
    for rejected in &report.rejected_rows {
        assert!(!rejected.reason.is_empty());
        assert!(!rejected.source_key.is_empty());
        assert!(!rejected.source.is_empty());
    }
    assert!(
        report
            .rejected_rows
            .iter()
            .any(|row| row.reason == "missing_content")
    );
    assert!(
        report
            .rejected_rows
            .iter()
            .any(|row| row.reason == "invalid_json")
    );

    // Imported row preserved verbatim.
    let plain = record_of(&store, "j1");
    assert_eq!(plain.content, "plain fact");
    assert_eq!(plain.importance, 0.7);
    assert!(plain.tags.contains("deploy-ops"));

    // Derived id matches the audited Python `hashlib.blake2b(..., digest_size=8)` rule.
    let derived = record_of(&store, "migration-9caffc01a22bef18");
    assert_eq!(derived.content, "alias body");
    assert_eq!(derived.importance, 1.0, "salience 5 is clamped to 1.0");
    // The audited adapter treats a single string as one tag.
    assert!(derived.tags.contains("ops-core"));
    assert_eq!(
        derived
            .metadata
            .get("extra")
            .and_then(|value| value.as_str()),
        Some("x")
    );

    // Markdown section became a record.
    let markdown_record = all_records(&store)
        .into_iter()
        .find(|record| record.content == "alpha body")
        .expect("markdown record");
    assert_eq!(markdown_record.provenance.source.system, "markdown_export");
}

#[test]
fn sidecar_shapes_are_probed_and_skipped_as_cache_not_truth() {
    let root = root();
    let dir = source_dir(root.path());

    let embeddings = dir.join("embeddings.json");
    std::fs::write(
        &embeddings,
        "{\"sidecar_version\":1,\"h1\":[0.1,0.2],\"h2\":[0.3,0.4]}",
    )
    .expect("embeddings sidecar");
    let rerank = dir.join("rerank.json");
    std::fs::write(&rerank, "{\"version\":2,\"entries\":{\"q1\":{\"d1\":1.0}}}")
        .expect("rerank sidecar");
    let ann = dir.join("ann_index.json");
    std::fs::write(
        &ann,
        "{\"sidecar_version\":1,\"fingerprint\":[1,2],\"k\":2,\"seed\":1,\
         \"max_iter\":8,\"n\":2,\"dim\":2,\"centroids\":[[0.0,0.0],[1.0,1.0]],\
         \"assignments\":[0,1]}",
    )
    .expect("ann sidecar");

    let (store, _) = store_fixture(root.path());
    let sources = vec![
        ImportSource::Sidecar {
            kind: SidecarKind::Embeddings,
            path: embeddings,
        },
        ImportSource::Sidecar {
            kind: SidecarKind::Rerank,
            path: rerank,
        },
        ImportSource::Sidecar {
            kind: SidecarKind::AnnIndex,
            path: ann,
        },
    ];
    let report = import(&store, &sources, &ImportConfig::default()).expect("import sidecars");

    assert_eq!(report.sources[0].kind, SourceKind::EmbeddingsSidecar);
    assert_eq!(report.sources[0].rows_total, 2);
    assert_eq!(report.sources[0].skipped, 2);
    assert_eq!(report.sources[1].kind, SourceKind::RerankSidecar);
    assert_eq!(report.sources[1].rows_total, 1);
    assert_eq!(report.sources[1].skipped, 1);
    assert_eq!(report.sources[2].kind, SourceKind::AnnIndexSidecar);
    assert_eq!(report.sources[2].rows_total, 1);
    assert_eq!(report.sources[2].skipped, 1);

    assert_eq!(report.imported, 0);
    assert_eq!(report.transformed, 0);
    assert_eq!(report.rejected, 0);
    assert_eq!(report.pending, 0);
    assert_eq!(report.skipped, 4);
    assert!(
        all_records(&store).is_empty(),
        "cache sidecars are never truth"
    );
}

#[test]
fn unknown_schema_versions_and_unknown_formats_are_refused_loudly_before_any_write() {
    let root = root();
    let dir = source_dir(root.path());

    // LocalStore with an unsupported user_version.
    let local = dir.join("store.sqlite3");
    let conn = create_local_store_db(&local, 99);
    insert_local_row(
        &conn,
        "k1",
        "rec-1",
        "t",
        &text("c"),
        "[]",
        None,
        0.5,
        0.0,
        "{}",
        "2026-01-02T03:04:05Z",
    );
    drop(conn);

    let (store, store_path) = store_fixture(root.path());
    let backup = store_path.with_file_name("rhizoma.sqlite3.import-backup.sqlite3");
    let error = import(
        &store,
        &[ImportSource::LocalStore { path: local }],
        &ImportConfig::default(),
    )
    .expect_err("unknown version must refuse");
    assert!(
        error.to_string().contains("unsupported schema version: 99"),
        "unexpected refusal: {error}"
    );
    assert!(all_records(&store).is_empty(), "nothing may be written");
    assert!(
        !backup.exists(),
        "nothing may be backed up before a refusal"
    );
    assert!(store.verify().expect("verify").is_clean());

    // memory_graph with an unsupported version.
    let graph = dir.join("memory_graph.sqlite3");
    {
        let conn = Connection::open(&graph).expect("graph fixture");
        conn.execute_batch(
            "CREATE TABLE relations (src_id TEXT, dst_id TEXT, kind TEXT, weight REAL, \
             valid_from TEXT, invalid_at TEXT);
             CREATE TABLE memory_graph_meta (key TEXT PRIMARY KEY, value TEXT);
             INSERT INTO memory_graph_meta (key, value) VALUES ('version', '7');",
        )
        .expect("seed graph");
    }
    let error = import(
        &store,
        &[ImportSource::MemoryGraph { path: graph }],
        &ImportConfig::default(),
    )
    .expect_err("unknown graph version must refuse");
    assert!(
        error.to_string().contains("unsupported schema version: 7"),
        "unexpected refusal: {error}"
    );

    // Gaia state with an unsupported schema version.
    let gaia = dir.join("gaia");
    std::fs::create_dir_all(&gaia).expect("gaia dir");
    std::fs::write(gaia.join("state.json"), "{\"schema_version\":9}").expect("state");
    let error = import(
        &store,
        &[ImportSource::GaiaState { dir: gaia }],
        &ImportConfig::default(),
    )
    .expect_err("unknown gaia version must refuse");
    assert!(
        error.to_string().contains("unsupported schema version: 9"),
        "unexpected refusal: {error}"
    );

    // A LocalStore file stamped version 0 refuses loudly with version 0.
    let unstamped = dir.join("unstamped.sqlite3");
    {
        let conn = Connection::open(&unstamped).expect("unknown fixture");
        conn.execute_batch("CREATE TABLE other (a TEXT);")
            .expect("seed unknown");
    }
    let error = import(
        &store,
        &[ImportSource::LocalStore { path: unstamped }],
        &ImportConfig::default(),
    )
    .expect_err("unstamped store must refuse");
    assert!(
        error.to_string().contains("unsupported schema version: 0"),
        "unexpected refusal: {error}"
    );

    // Unknown format: a Gaia directory without state.json.
    let empty_gaia = dir.join("empty_gaia");
    std::fs::create_dir_all(&empty_gaia).expect("empty gaia");
    let error = import(
        &store,
        &[ImportSource::GaiaState { dir: empty_gaia }],
        &ImportConfig::default(),
    )
    .expect_err("unknown format must refuse");
    assert!(
        error.to_string().contains("unknown import source format"),
        "unexpected refusal: {error}"
    );

    // Sidecar with an unsupported sidecar_version.
    let embeddings = dir.join("embeddings.json");
    std::fs::write(&embeddings, "{\"sidecar_version\":2,\"h1\":[0.1]}").expect("sidecar");
    let error = import(
        &store,
        &[ImportSource::Sidecar {
            kind: SidecarKind::Embeddings,
            path: embeddings,
        }],
        &ImportConfig::default(),
    )
    .expect_err("unknown sidecar version must refuse");
    assert!(
        error.to_string().contains("unsupported schema version: 2"),
        "unexpected refusal: {error}"
    );
    assert!(all_records(&store).is_empty(), "refusals must never write");
}

#[test]
fn sources_are_opened_read_only_and_file_hashes_are_unchanged() {
    let root = root();
    let dir = source_dir(root.path());

    let local = dir.join("store.sqlite3");
    local_store_v1_fixture(&local);
    let engram = dir.join("engram.db");
    {
        let conn = Connection::open(&engram).expect("engram fixture");
        conn.execute_batch(
            "CREATE TABLE observations (id TEXT PRIMARY KEY NOT NULL, title TEXT NOT NULL, \
             content TEXT NOT NULL, tags TEXT NOT NULL, metadata TEXT NOT NULL);
             INSERT INTO observations (id, title, content, tags, metadata) \
             VALUES ('eng-1', 't', 'content one', '[]', '{}');",
        )
        .expect("seed engram");
    }

    // Make both source files read-only: any write attempt would fail.
    let local_original = std::fs::metadata(&local).expect("meta").permissions();
    let mut local_permissions = local_original.clone();
    local_permissions.set_readonly(true);
    std::fs::set_permissions(&local, local_permissions).expect("chmod local");
    let engram_original = std::fs::metadata(&engram).expect("meta").permissions();
    let mut engram_permissions = engram_original.clone();
    engram_permissions.set_readonly(true);
    std::fs::set_permissions(&engram, engram_permissions).expect("chmod engram");

    let local_before = std::fs::read(&local).expect("read local bytes");
    let engram_before = std::fs::read(&engram).expect("read engram bytes");

    let (store, _) = store_fixture(root.path());
    let report = import(
        &store,
        &[
            ImportSource::LocalStore {
                path: local.clone(),
            },
            ImportSource::Engram {
                path: engram.clone(),
            },
        ],
        &ImportConfig::default(),
    )
    .expect("read-only import succeeds");
    assert_eq!(report.imported, 3);
    assert!(report.verify.clean);

    assert_eq!(std::fs::read(&local).expect("read local"), local_before);
    assert_eq!(std::fs::read(&engram).expect("read engram"), engram_before);
    assert!(
        !dir.join("store.sqlite3-wal").exists() && !dir.join("store.sqlite3-shm").exists(),
        "read-only open must not leave WAL sidecars beside the source"
    );

    // Restore the original permissions so the temp dir is cleaned up normally.
    std::fs::set_permissions(&local, local_original).expect("chmod local back");
    std::fs::set_permissions(&engram, engram_original).expect("chmod engram back");
}

#[test]
fn interrupted_import_resumes_at_the_last_committed_batch() {
    let root = root();
    let dir = source_dir(root.path());
    let export = dir.join("export.json");
    let mut records = Vec::new();
    for index in 1..=5 {
        records.push(format!(
            "{{\"id\":\"r{index}\",\"content\":\"record {index}\"}}"
        ));
    }
    std::fs::write(&export, format!("[{}]", records.join(","))).expect("export");

    let (store, store_path) = store_fixture(root.path());
    let sources = vec![ImportSource::JsonArray { path: export }];
    let interrupted_config = ImportConfig {
        batch_size: 2,
        interrupt_after_batches: Some(1),
        ..ImportConfig::default()
    };
    let error = import(&store, &sources, &interrupted_config).expect_err("interrupt must abort");
    let report = match error {
        ImportError::Interrupted(report) => *report,
        other => panic!("expected Interrupted, got {other}"),
    };
    assert_eq!(report.imported, 2);
    assert_eq!(report.pending, 3);
    assert_eq!(report.sources[0].rows_total, 5);
    assert_eq!(all_records(&store).len(), 2);
    let journal_path = store_path.with_file_name("rhizoma.sqlite3.import-journal.json");
    assert!(journal_path.is_file(), "checkpoint journal must exist");
    let journal_text = std::fs::read_to_string(&journal_path).expect("read journal");
    assert!(!journal_text.trim().is_empty());

    // Resume with the same batch size and no injected fault.
    let resume_config = ImportConfig {
        batch_size: 2,
        interrupt_after_batches: None,
        ..ImportConfig::default()
    };
    let resumed = resume_import(&store, &sources, &resume_config).expect("resume completes");
    assert_eq!(resumed.imported, 5);
    assert_eq!(resumed.pending, 0);
    assert_eq!(resumed.sources[0].rows_total, 5);
    assert!(resumed.verify.clean);
    let ids: Vec<String> = all_records(&store)
        .iter()
        .map(|record| record.id.as_str().to_string())
        .collect();
    assert_eq!(ids, vec!["r1", "r2", "r3", "r4", "r5"]);
}

#[test]
fn idempotent_rerun_does_not_duplicate_conflicts_or_change_counts() {
    let root = root();
    let dir = source_dir(root.path());
    let export = dir.join("export.json");
    std::fs::write(
        &export,
        "[{\"id\":\"a\",\"content\":\"alpha\"},{\"id\":\"b\",\"content\":\"beta\"},\
         {\"id\":\"c\",\"content\":\"gamma\"}]",
    )
    .expect("export");

    let (store, store_path) = store_fixture(root.path());
    let sources = vec![ImportSource::JsonArray { path: export }];
    let first = import(&store, &sources, &ImportConfig::default()).expect("first import");
    assert_eq!(first.imported, 3);
    assert!(!first.already_imported);

    let fingerprint_before = store.content_fingerprint();
    let records_before = all_records(&store);
    let backup = store_path.with_file_name("rhizoma.sqlite3.import-backup.sqlite3");
    assert!(
        backup.is_file(),
        "backup is written to the deterministic sibling path"
    );
    assert_eq!(first.backup_path.as_deref(), Some(backup.as_path()));

    let second = import(&store, &sources, &ImportConfig::default()).expect("second import");
    assert!(
        second.already_imported,
        "same source digest is a no-op re-run"
    );
    assert_eq!(second.run_id, first.run_id);
    assert_eq!(second.imported, first.imported);
    assert_eq!(second.rejected, first.rejected);
    assert_eq!(second.transformed, first.transformed);
    assert_eq!(second.pending, 0);
    assert_eq!(store.content_fingerprint(), fingerprint_before);
    assert_eq!(all_records(&store), records_before);

    // A policy change starts a new run id but still never duplicates a record.
    let changed = ImportConfig {
        policy_version: 2,
        ..ImportConfig::default()
    };
    let third = import(&store, &sources, &changed).expect("policy change re-run");
    assert_ne!(third.run_id, first.run_id);
    assert!(!third.already_imported);
    assert_eq!(third.imported, 3);
    assert_eq!(store.content_fingerprint(), fingerprint_before);
    assert_eq!(all_records(&store), records_before);
    assert!(store.verify().expect("verify").is_clean());
}

#[test]
fn backup_is_taken_before_writes_into_a_deterministic_sibling() {
    let root = root();
    let dir = source_dir(root.path());
    let export = dir.join("export.json");
    std::fs::write(&export, "[{\"id\":\"a\",\"content\":\"alpha\"}]").expect("export");

    let (store, store_path) = store_fixture(root.path());
    let report = import(
        &store,
        &[ImportSource::JsonArray { path: export }],
        &ImportConfig::default(),
    )
    .expect("import");

    let backup = store_path.with_file_name("rhizoma.sqlite3.import-backup.sqlite3");
    assert_eq!(report.backup_path.as_deref(), Some(backup.as_path()));
    assert!(backup.is_file());
    // The backup was taken before the first write: it holds zero records.
    let backed_up = Store::open(&backup, StoreConfig::default()).expect("open backup");
    assert!(all_records(&backed_up).is_empty());
    assert!(backed_up.verify().expect("verify backup").is_clean());
    assert_eq!(report.imported, 1);
    assert_eq!(all_records(&store).len(), 1);
}

#[test]
fn report_buckets_reconcile_and_serialize_deterministically() {
    let root = root();
    let dir = source_dir(root.path());

    let local = dir.join("store.sqlite3");
    local_store_v1_fixture(&local);
    let export = dir.join("export.json");
    std::fs::write(
        &export,
        "[{\"id\":\"j1\",\"content\":\"plain fact\"},{\"id\":\"j2\"}]",
    )
    .expect("export");
    let embeddings = dir.join("embeddings.json");
    std::fs::write(
        &embeddings,
        "{\"sidecar_version\":1,\"h1\":[0.1],\"h2\":[0.2]}",
    )
    .expect("sidecar");

    let (store, _) = store_fixture(root.path());
    let report: ImportReport = import(
        &store,
        &[
            ImportSource::LocalStore { path: local },
            ImportSource::JsonArray { path: export },
            ImportSource::Sidecar {
                kind: SidecarKind::Embeddings,
                path: embeddings,
            },
        ],
        &ImportConfig::default(),
    )
    .expect("import");

    let rows_total: u64 = report.sources.iter().map(|source| source.rows_total).sum();
    assert_eq!(rows_total, 2 + 2 + 2);
    assert_eq!(
        report.imported + report.transformed + report.rejected + report.pending + report.skipped,
        rows_total,
        "the buckets must reconcile with the probed rows"
    );
    for source in &report.sources {
        assert_eq!(
            source.imported
                + source.transformed
                + source.rejected
                + source.pending
                + source.skipped,
            source.rows_total,
            "per-source buckets must reconcile"
        );
    }
    let source_sum_imported: u64 = report.sources.iter().map(|source| source.imported).sum();
    assert_eq!(source_sum_imported, report.imported);
    let rejected_from_sources: usize = report
        .sources
        .iter()
        .map(|source| source.rejected_rows.len())
        .sum();
    assert_eq!(rejected_from_sources, report.rejected_rows.len());

    // Deterministic serialization: the same report serializes byte-identically.
    let first_json = serde_json::to_string(&report).expect("serialize report");
    let second_json = serde_json::to_string(&report).expect("serialize report again");
    assert_eq!(first_json, second_json);
    for bucket in ["imported", "rejected", "transformed", "pending"] {
        assert!(
            first_json.contains(&format!("\"{bucket}\":")),
            "serialized report must carry the {bucket} bucket: {first_json}"
        );
    }
    let rejected = report.rejected_rows.first().expect("one rejected row");
    assert_eq!(rejected.reason, "missing_content");
    assert_eq!(rejected.source_key, "[1]");
    assert!(!rejected.source.is_empty());
}
