//! Shared fixtures for the `rhizoma-graph` integration tests.
//!
//! The canonical `records` table lives in the store schema (ADR-006); the
//! derived graph crate never owns it and never depends on `rhizoma-storage`, so
//! these fixtures declare the minimal projection of the canonical table the
//! graph layer reads: `id`, `entities`, `relations`, `kind`, `body`, `source`.

// Each integration test binary uses a different subset of these helpers.
#![allow(dead_code)]

use rhizoma_domain::SourceRef;
use rusqlite::Connection;

/// Minimal canonical `records` fixture (the columns the graph layer reads).
pub const CANONICAL_RECORDS_FIXTURE: &str = r#"
CREATE TABLE records (
    id TEXT PRIMARY KEY NOT NULL,
    entities TEXT NOT NULL,
    relations TEXT NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL,
    source TEXT NOT NULL
);
"#;

/// Opens an in-memory connection that already holds the canonical fixture table.
pub fn open_canonical() -> Connection {
    let conn = Connection::open_in_memory().expect("open in-memory canonical fixture");
    conn.execute_batch(CANONICAL_RECORDS_FIXTURE)
        .expect("create canonical records fixture");
    conn
}

/// Opens a bare in-memory connection with no schema at all.
pub fn open_bare() -> Connection {
    Connection::open_in_memory().expect("open bare in-memory connection")
}

/// JSON of the default test source (`{"system":"rhizoma",...}`).
pub fn source_json() -> String {
    let source = SourceRef::new("rhizoma", None, None).expect("valid source");
    serde_json::to_string(&source).expect("serialize source")
}

/// Inserts one canonical record row in the exact shape `rhizoma-storage` writes.
pub fn insert_record(
    conn: &Connection,
    id: &str,
    entities: &[&str],
    relations: serde_json::Value,
    kind: &str,
    body: serde_json::Value,
) {
    let entities_json = serde_json::to_string(&entities).expect("serialize entities");
    let relations_json = serde_json::to_string(&relations).expect("serialize relations");
    let body_json = serde_json::to_string(&body).expect("serialize body");
    conn.execute(
        "INSERT INTO records (id, entities, relations, kind, body, source) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        rusqlite::params![
            id,
            entities_json,
            relations_json,
            kind,
            body_json,
            source_json(),
        ],
    )
    .expect("insert canonical record fixture");
}

/// JSON shape of one `rhizoma_domain::Relation` as stored in `records.relations`.
pub fn relation_json(from: &str, to: &str, kind: &str, weight: f64) -> serde_json::Value {
    serde_json::json!({
        "from": from,
        "to": to,
        "kind": kind,
        "weight": weight,
        "provenance": { "system": "rhizoma", "store": null, "original_key": null }
    })
}

/// Minimal non-relational body JSON (a `Semantic` payload).
pub fn semantic_body() -> serde_json::Value {
    serde_json::json!({
        "semantic": {
            "kind_version": 1,
            "concept": "concept",
            "definition": "definition",
            "domain": null
        }
    })
}

/// Body JSON of a `Relational` (kind G) record with two entity endpoints.
pub fn relational_body(subject: &str, object: &str, relation_kind: &str) -> serde_json::Value {
    serde_json::json!({
        "relational": {
            "kind_version": 1,
            "endpoints": [subject, object],
            "relation_kind": relation_kind
        }
    })
}

/// Dumps every derived edge row in the deterministic table order.
pub fn edge_rows(conn: &Connection) -> Vec<String> {
    let mut statement = conn
        .prepare(
            "SELECT from_kind, from_key, to_kind, to_key, kind, weight, provenance \
             FROM graph_edges \
             ORDER BY from_kind, from_key, to_kind, to_key, kind",
        )
        .expect("prepare edge dump");
    let rows = statement
        .query_map([], |row| {
            Ok(format!(
                "{}|{}|{}|{}|{}|{:.6}|{}",
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, String>(6)?,
            ))
        })
        .expect("query edge dump");
    rows.map(|row| row.expect("decode edge row")).collect()
}
