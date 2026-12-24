//! FTS5 derived table management on an injected `&rusqlite::Connection` (ADR-007).

mod common;

use common::{id, record};
use rhizoma_domain::MemoryRecord;
use rhizoma_index::{
    FTS_INDEX_VERSION, FTS_META_TABLE, FTS_TABLE, IndexReport, RebuildReport, ScoredHit,
    ensure_fts5_schema, index_record, rebuild_from, remove_record, search_bm25, verify_index,
};
use rusqlite::Connection;

fn conn() -> Connection {
    Connection::open_in_memory().expect("in-memory sqlite connection")
}

fn derived_dump(conn: &Connection) -> Vec<(String, String, String, i64, i64)> {
    let mut statement = conn
        .prepare(
            "SELECT record_id, content, tags, updated_at_ms, fingerprint \
             FROM derived_fts_records ORDER BY record_id",
        )
        .expect("select derived rows");
    statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, i64>(4)?,
            ))
        })
        .expect("map derived rows")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect derived rows")
}

fn row_count(conn: &Connection) -> i64 {
    conn.query_row("SELECT COUNT(*) FROM derived_fts_records", [], |row| row.get(0))
        .expect("count derived rows")
}

fn search_ids(conn: &Connection, query: &str) -> Vec<String> {
    search_bm25(conn, query, None)
        .expect("query succeeds")
        .into_iter()
        .map(|hit| hit.doc_id)
        .collect()
}

#[test]
fn ensure_schema_is_idempotent_and_only_creates_named_derived_tables() {
    let conn = conn();
    ensure_fts5_schema(&conn).expect("first run");
    ensure_fts5_schema(&conn).expect("second run is idempotent");

    let mut statement = conn
        .prepare("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name")
        .expect("list tables");
    let names: Vec<String> = statement
        .query_map([], |row| row.get(0))
        .expect("map tables")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect tables");
    // FTS5 also creates its own shadow tables (`..._data`, `..._idx`, ...); every
    // object this crate creates is under the `derived_fts_` prefix and no
    // canonical table is claimed.
    assert!(names.contains(&FTS_TABLE.to_string()));
    assert!(names.contains(&FTS_META_TABLE.to_string()));
    assert!(
        names.iter().all(|name| name.starts_with("derived_fts_")),
        "unexpected object created by the derived index: {names:?}"
    );
    assert!(!names.iter().any(|name| name == "records"));
}

#[test]
fn index_and_search_bm25_rank_by_bm25_then_recency_then_id() {
    let conn = conn();
    let records = vec![
        record("doc-a", "rust rust rust memory", &[], 100),
        record("doc-b", "rust memory vector cache", &[], 300),
        record("doc-c", "vector graph store", &[], 200),
        record("doc-d", "graph cache index", &[], 50),
        record("doc-e", "cache store query", &[], 60),
    ];
    rebuild_from(&conn, &records).expect("rebuild derived index");

    let rust_hits = search_bm25(&conn, "rust", None).expect("query succeeds");
    assert_eq!(
        rust_hits,
        vec![
            ScoredHit {
                doc_id: "doc-a".to_string(),
                score: rust_hits[0].score,
                updated_at_ms: 100,
            },
            ScoredHit {
                doc_id: "doc-b".to_string(),
                score: rust_hits[1].score,
                updated_at_ms: 300,
            },
        ]
    );
    assert!(rust_hits[0].score > rust_hits[1].score);
    assert!(rust_hits[1].score > 0.0);

    let vector_hits = search_bm25(&conn, "vector", None).expect("query succeeds");
    assert_eq!(
        vector_hits.iter().map(|hit| hit.doc_id.as_str()).collect::<Vec<_>>(),
        vec!["doc-c", "doc-b"]
    );
    assert!(vector_hits[0].score > vector_hits[1].score);

    assert_eq!(search_bm25(&conn, "rust", Some(1)).unwrap().len(), 1);
    assert!(search_bm25(&conn, "rust", Some(0)).unwrap().is_empty());
}

#[test]
fn fts5_bm25_tie_break_is_deterministic() {
    let tied = conn();
    let records = vec![
        record("doc-z", "shared token", &[], 500),
        record("doc-m", "shared token", &[], 500),
    ];
    rebuild_from(&tied, &records).expect("rebuild derived index");
    assert_eq!(search_ids(&tied, "shared"), vec!["doc-m", "doc-z"]);

    let recent = vec![
        record("doc-old", "shared token", &[], 100),
        record("doc-new", "shared token", &[], 900),
    ];
    let other_conn = conn();
    rebuild_from(&other_conn, &recent).expect("rebuild derived index");
    assert_eq!(search_ids(&other_conn, "shared"), vec!["doc-new", "doc-old"]);
}

#[test]
fn fts5_search_uses_match_tokenizes_queries_and_declines_substrings() {
    let conn = conn();
    let records = vec![
        record("doc-cat", "cat", &[], 100),
        record("doc-long", "category concatenate", &[], 200),
    ];
    rebuild_from(&conn, &records).expect("rebuild derived index");

    assert_eq!(search_ids(&conn, "cat"), vec!["doc-cat"]);
    assert!(search_ids(&conn, "cate").is_empty());
    assert_eq!(search_ids(&conn, "category"), vec!["doc-long"]);
    assert_eq!(search_ids(&conn, "CATEGORY!"), vec!["doc-long"]);
    assert!(search_ids(&conn, "").is_empty());
    assert!(search_ids(&conn, "!!!").is_empty());
    assert!(search_ids(&conn, "omega").is_empty());

    // FTS5 syntax characters in user input are tokenized, never executed as operators.
    let hits = search_bm25(&conn, "\"category\" OR * NEAR(", None).expect("query must not fail");
    assert_eq!(
        hits.iter().map(|hit| hit.doc_id.as_str()).collect::<Vec<_>>(),
        vec!["doc-long"]
    );
}

#[test]
fn index_record_replaces_existing_rows_and_tags_are_searchable() {
    let conn = conn();
    let first = record("doc-x", "alpha", &["Rust"], 100);
    index_record(&conn, &first).expect("index record");
    assert_eq!(
        search_ids(&conn, "alpha"),
        vec!["doc-x"],
        "content token must match"
    );
    assert_eq!(search_ids(&conn, "rust"), vec!["doc-x"], "tag token must match");

    let second = record("doc-x", "beta", &["Memory"], 200);
    index_record(&conn, &second).expect("re-index record");
    assert!(search_ids(&conn, "alpha").is_empty());
    assert!(search_ids(&conn, "rust").is_empty());
    assert_eq!(search_ids(&conn, "beta"), vec!["doc-x"]);
    assert_eq!(row_count(&conn), 1);
}

#[test]
fn remove_record_drops_the_derived_row() {
    let conn = conn();
    let rec = record("doc-x", "alpha beta", &[], 100);
    index_record(&conn, &rec).expect("index record");
    assert_eq!(row_count(&conn), 1);

    assert!(remove_record(&conn, &id("doc-x")).expect("remove record"));
    assert!(!remove_record(&conn, &id("doc-x")).expect("second remove is false"));
    assert_eq!(row_count(&conn), 0);
    assert!(search_ids(&conn, "alpha").is_empty());
}

#[test]
fn rebuild_from_equals_fresh_build() {
    let corpus: Vec<MemoryRecord> = vec![
        record("doc-a", "alpha beta", &["Rust"], 100),
        record("doc-b", "beta gamma", &[], 200),
    ];

    let fresh = conn();
    ensure_fts5_schema(&fresh).expect("schema");
    for record in &corpus {
        index_record(&fresh, record).expect("index record");
    }

    let rebuilt = conn();
    ensure_fts5_schema(&rebuilt).expect("schema");
    index_record(&rebuilt, &record("stale-1", "junk content", &["Junk"], 1)).expect("junk");
    index_record(&rebuilt, &record("doc-a", "old content", &[], 5)).expect("junk");
    let report = rebuild_from(&rebuilt, &corpus).expect("rebuild derived index");

    assert_eq!(
        report,
        RebuildReport {
            documents: 2,
            terms: 4,
            postings: 5,
            tokens: 5,
        }
    );
    assert_eq!(derived_dump(&rebuilt), derived_dump(&fresh));
    assert!(verify_index(&rebuilt, &corpus).expect("verify").is_clean());

    for query in ["alpha", "beta", "gamma", "rust", "alpha beta", "omega"] {
        assert_eq!(
            search_bm25(&rebuilt, query, None).expect("query rebuilt"),
            search_bm25(&fresh, query, None).expect("query fresh"),
            "query `{query}` diverged between fresh build and rebuild"
        );
    }
}

#[test]
fn verify_index_reports_clean_missing_extra_and_mismatched_records() {
    let conn = conn();
    let alpha = record("doc-a", "alpha", &[], 100);
    let beta_canonical = record("doc-b", "beta", &[], 200);
    let gamma = record("doc-c", "gamma", &[], 300);
    let beta_stale = record("doc-b", "beta stale text", &[], 200);
    let ghost = record("ghost", "ghost content", &[], 900);

    ensure_fts5_schema(&conn).expect("schema");
    index_record(&conn, &alpha).expect("index alpha");
    index_record(&conn, &beta_stale).expect("index stale beta");
    index_record(&conn, &ghost).expect("index ghost");

    let report = verify_index(&conn, &[alpha.clone(), beta_canonical.clone(), gamma.clone()])
        .expect("verify");
    assert_eq!(report.indexed, 3);
    assert_eq!(report.missing, vec!["doc-c".to_string()]);
    assert_eq!(report.extra, vec!["ghost".to_string()]);
    assert_eq!(report.mismatches.len(), 1);
    assert_eq!(report.mismatches[0].record_id, "doc-b");
    assert_ne!(report.mismatches[0].expected, report.mismatches[0].actual);
    assert_eq!(report.mismatches[0].expected.len(), 16);
    assert_eq!(report.mismatches[0].actual.len(), 16);
    assert!(!report.is_clean());

    // Repair: re-index the canonical beta, drop the ghost, index gamma.
    index_record(&conn, &beta_canonical).expect("repair beta");
    assert!(remove_record(&conn, &id("ghost")).expect("drop ghost"));
    index_record(&conn, &gamma).expect("index gamma");
    let cleaned = verify_index(&conn, &[alpha, beta_canonical, gamma]).expect("verify");
    assert_eq!(
        cleaned,
        IndexReport {
            indexed: 3,
            missing: Vec::new(),
            extra: Vec::new(),
            mismatches: Vec::new(),
        }
    );
    assert!(cleaned.is_clean());
}

#[test]
fn verify_and_search_do_not_create_derived_tables() {
    let conn = conn();
    let records = vec![record("doc-a", "alpha", &[], 100)];

    let report = verify_index(&conn, &records).expect("verify without derived tables");
    assert_eq!(
        report,
        IndexReport {
            indexed: 0,
            missing: vec!["doc-a".to_string()],
            extra: Vec::new(),
            mismatches: Vec::new(),
        }
    );
    assert!(search_bm25(&conn, "alpha", None).expect("search without tables").is_empty());

    let tables: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'",
            [],
            |row| row.get(0),
        )
        .expect("count tables");
    assert_eq!(tables, 0, "read paths must never create derived tables");
}

#[test]
fn remove_and_rebuild_do_not_scan_per_row_on_large_corpus() {
    let conn = conn();
    let records: Vec<MemoryRecord> = (0..5_000)
        .map(|index| {
            record(
                &format!("doc-{index:05}"),
                &format!("alpha beta gamma token{index} shared"),
                &["Rust"],
                1_000 + index as i64,
            )
        })
        .collect();
    rebuild_from(&conn, &records).expect("initial rebuild");
    assert_eq!(row_count(&conn), 5_000);
    assert!(verify_index(&conn, &records).expect("verify initial").is_clean());

    let start = std::time::Instant::now();
    for rec in &records {
        assert!(remove_record(&conn, &rec.id).expect("remove record"));
    }
    assert_eq!(row_count(&conn), 0);
    for rec in &records {
        assert!(!remove_record(&conn, &rec.id).expect("second remove is false"));
    }
    let report = rebuild_from(&conn, &records).expect("rebuild after removing every row");
    assert_eq!(report.documents, 5_000);
    let second = rebuild_from(&conn, &records).expect("idempotent rebuild");
    assert_eq!(second, report, "rebuild must be idempotent");
    let elapsed = start.elapsed();

    assert_eq!(row_count(&conn), 5_000);
    assert!(
        verify_index(&conn, &records)
            .expect("verify after rebuild")
            .is_clean()
    );
    assert_eq!(search_ids(&conn, "token4999"), vec!["doc-04999"]);
    assert_eq!(search_ids(&conn, "zzz"), Vec::<String>::new());
    // Generous bound: an O(n) remove + rebuild completes in well under a
    // second, while a per-row full scan (`WHERE record_id = ?1` over an
    // UNINDEXED column) blows past this on 5 000 rows.
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "remove + rebuild of 5 000 rows took {elapsed:?}; expected no per-row full scan"
    );
}

#[test]
fn derived_meta_records_the_index_version() {
    let conn = conn();
    ensure_fts5_schema(&conn).expect("schema");
    let version: String = conn
        .query_row(
            "SELECT value FROM derived_fts_meta WHERE key = 'index_version'",
            [],
            |row| row.get(0),
        )
        .expect("index version row");
    assert_eq!(version, FTS_INDEX_VERSION.to_string());
}
