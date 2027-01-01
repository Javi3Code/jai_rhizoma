//! Anchor-link construction mode (M6, absorption-promotion-2027-01):
//! deterministic entity/keyword extraction, record linking through shared
//! anchors, incremental construction, rebuild parity and verification — all
//! through the public API of `rhizoma_graph::anchor_links`.

use rhizoma_graph::{
    AnchorLinkProblemKind, GraphError, anchor_links_of, anchors_of, ensure_anchor_link_schema,
    extract_anchors, link_record, rebuild_anchor_links, verify_anchor_links,
};
use rusqlite::Connection;

/// Minimal canonical `records` projection the anchor-link layer reads: the
/// store writes `content` and `entities` alongside the id (ADR-006 shape);
/// the derived layer never owns the canonical table.
const CANONICAL_RECORDS_FIXTURE: &str = r#"
CREATE TABLE records (
    id TEXT PRIMARY KEY NOT NULL,
    content TEXT NOT NULL,
    entities TEXT NOT NULL
);
"#;

fn open_records() -> Connection {
    let conn = Connection::open_in_memory().expect("open in-memory connection");
    conn.execute_batch(CANONICAL_RECORDS_FIXTURE)
        .expect("create canonical records fixture");
    conn
}

fn insert_record(conn: &Connection, id: &str, content: &str, entities: &[&str]) {
    let entities_json = serde_json::to_string(&entities).expect("serialize entities");
    conn.execute(
        "INSERT INTO records (id, content, entities) VALUES (?1, ?2, ?3)",
        rusqlite::params![id, content, entities_json],
    )
    .expect("insert canonical record fixture");
}

fn links(conn: &Connection, id: &str) -> Vec<(String, usize)> {
    anchor_links_of(conn, id)
        .expect("links of a constructed record")
        .into_iter()
        .map(|link| (link.record, link.shared_count))
        .collect()
}

// ---------------------------------------------------------------------------
// Anchor extraction: determinism and normalization.
// ---------------------------------------------------------------------------

#[test]
fn anchor_extraction_is_deterministic_and_normalized() {
    // Same input always yields the same anchor list.
    let first = extract_anchors("The Café RUST compiler!", &[]).expect("anchors");
    let second = extract_anchors("The Café RUST compiler!", &[]).expect("anchors");
    assert_eq!(first, second, "extraction must be deterministic");

    // The tokenizer folds diacritics and lowercases: both surfaces agree.
    let folded = extract_anchors("The café RUST compiler", &[]).expect("anchors");
    assert_eq!(first, folded, "token normalization must agree");

    // Anchors are distinct and sorted.
    let mut sorted = first.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(first, sorted, "anchors must be distinct and sorted");
    assert!(first.contains(&"rust".to_string()));
    assert!(first.contains(&"compiler".to_string()));

    // Entity surfaces go through the crate canonicalisation: casefolded and
    // whitespace-collapsed, never a second normalizer.
    let with_entities =
        extract_anchors("a meeting with josé", &["  JOSÉ ", "Ana"]).expect("anchors with entities");
    assert!(
        with_entities.contains(&"josé".to_string()),
        "entity surface must be canonicalized: {with_entities:?}"
    );
    assert!(with_entities.contains(&"ana".to_string()));

    // A blank entity surface is refused loudly, never cached or skipped.
    let blank = extract_anchors("text", &["   "]);
    assert!(
        matches!(blank, Err(GraphError::BlankKey)),
        "blank entity must be refused: {blank:?}"
    );

    // Empty content and empty entities yield no anchors, not an error.
    assert!(extract_anchors("", &[]).expect("empty anchors").is_empty());
    assert!(
        extract_anchors("!!! ???", &[])
            .expect("punctuation-only anchors")
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// Linking through shared anchors.
// ---------------------------------------------------------------------------

#[test]
fn one_shared_anchor_creates_a_link_between_the_two_records() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure anchor-link schema");
    insert_record(&conn, "rec-a", "the rust compiler is fast", &[]);
    insert_record(&conn, "rec-b", "a tool written in rust", &[]);

    link_record(&conn, "rec-a", "the rust compiler is fast", &[]).expect("link a");
    link_record(&conn, "rec-b", "a tool written in rust", &[]).expect("link b");

    let a_links = links(&conn, "rec-a");
    let b_links = links(&conn, "rec-b");
    assert_eq!(a_links, vec![("rec-b".to_string(), 1)]);
    assert_eq!(b_links, vec![("rec-a".to_string(), 1)]);

    // The shared anchor itself is observable on both sides.
    assert!(
        anchors_of(&conn, "rec-a")
            .expect("anchors of a")
            .contains(&"rust".to_string())
    );
    assert!(
        anchors_of(&conn, "rec-b")
            .expect("anchors of b")
            .contains(&"rust".to_string())
    );

    let report = verify_anchor_links(&conn).expect("verify");
    assert!(
        report.ok,
        "clean construction must verify: {:?}",
        report.problems
    );
    assert_eq!(report.edge_count, 1);
}

#[test]
fn entity_anchor_alone_links_two_records() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure anchor-link schema");
    // No shared token at all: the only shared anchor is the canonical entity.
    insert_record(&conn, "rec-a", "met the team", &["Ada Lovelace"]);
    insert_record(&conn, "rec-b", "wrote notes", &["  ada   lovelace "]);

    link_record(&conn, "rec-a", "met the team", &["Ada Lovelace"]).expect("link a");
    link_record(&conn, "rec-b", "wrote notes", &["  ada   lovelace "]).expect("link b");

    assert_eq!(links(&conn, "rec-a"), vec![("rec-b".to_string(), 1)]);
    assert_eq!(links(&conn, "rec-b"), vec![("rec-a".to_string(), 1)]);
}

#[test]
fn no_shared_anchor_creates_no_link() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure anchor-link schema");
    insert_record(&conn, "rec-a", "alpha beta", &[]);
    insert_record(&conn, "rec-b", "gamma delta", &[]);

    link_record(&conn, "rec-a", "alpha beta", &[]).expect("link a");
    link_record(&conn, "rec-b", "gamma delta", &[]).expect("link b");

    assert!(links(&conn, "rec-a").is_empty());
    assert!(links(&conn, "rec-b").is_empty());

    // Postings still exist; only the derived edge table stays empty.
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(
        report.ok,
        "clean construction must verify: {:?}",
        report.problems
    );
    assert_eq!(report.edge_count, 0);
    assert!(report.posting_count > 0);
}

// ---------------------------------------------------------------------------
// Incremental construction: add and update link only the touched record.
// ---------------------------------------------------------------------------

#[test]
fn incremental_add_links_only_the_new_record() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure anchor-link schema");
    insert_record(&conn, "rec-a", "rust compiler", &[]);
    insert_record(&conn, "rec-b", "rust tooling", &[]);

    link_record(&conn, "rec-a", "rust compiler", &[]).expect("link a");
    link_record(&conn, "rec-b", "rust tooling", &[]).expect("link b");
    let before_a = links(&conn, "rec-a");
    assert_eq!(before_a, vec![("rec-b".to_string(), 1)]);

    // A third record sharing anchors with both: only its own links appear.
    insert_record(&conn, "rec-c", "rust tooling garden", &[]);
    link_record(&conn, "rec-c", "rust tooling garden", &[]).expect("link c");

    // The pre-existing A-B link is undisturbed (same partner, same count).
    assert_eq!(
        links(&conn, "rec-a"),
        vec![("rec-b".to_string(), 1), ("rec-c".to_string(), 1)]
    );
    assert_eq!(
        links(&conn, "rec-b"),
        vec![("rec-a".to_string(), 1), ("rec-c".to_string(), 2)]
    );
    // C shares "rust","tooling" with B and only "rust" with A.
    assert_eq!(
        links(&conn, "rec-c"),
        vec![("rec-a".to_string(), 1), ("rec-b".to_string(), 2)]
    );
}

#[test]
fn update_relinks_only_the_updated_record_and_leaves_others_alone() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure anchor-link schema");
    insert_record(&conn, "rec-a", "rust compiler", &[]);
    insert_record(&conn, "rec-b", "rust tooling", &[]);
    insert_record(&conn, "rec-c", "garden tools", &[]);

    link_record(&conn, "rec-a", "rust compiler", &[]).expect("link a");
    link_record(&conn, "rec-b", "rust tooling", &[]).expect("link b");
    link_record(&conn, "rec-c", "garden tools", &[]).expect("link c");
    // A-B is the only link; C is unrelated.
    assert_eq!(links(&conn, "rec-a"), vec![("rec-b".to_string(), 1)]);

    // Update A so it no longer shares an anchor with B: its links are
    // recomputed; the untouched B-C relation (absent here) and every other
    // record's postings stay exactly as they were.
    let b_anchors_before = anchors_of(&conn, "rec-b").expect("anchors of b");
    conn.execute(
        "UPDATE records SET content = 'unrelated' WHERE id = 'rec-a'",
        [],
    )
    .expect("update canonical content");

    link_record(&conn, "rec-a", "unrelated", &[]).expect("relink a");
    assert!(
        links(&conn, "rec-a").is_empty(),
        "stale link must be removed"
    );
    assert!(
        links(&conn, "rec-b").is_empty(),
        "stale link must be removed"
    );
    assert_eq!(
        anchors_of(&conn, "rec-b").expect("anchors of b after"),
        b_anchors_before,
        "the untouched record keeps its postings"
    );
}

// ---------------------------------------------------------------------------
// Rebuild parity: a rebuild from scratch equals incremental construction.
// ---------------------------------------------------------------------------

#[test]
fn rebuild_from_scratch_equals_incremental_construction() {
    let rows = [
        ("rec-a", "rust compiler design", vec!["Ada Lovelace"]),
        ("rec-b", "rust tooling guide", vec!["ada lovelace"]),
        ("rec-c", "garden tools rust", vec![]),
        ("rec-d", "compiler notes", vec![]),
    ];

    // Incremental construction, one record at a time.
    let incremental = open_records();
    ensure_anchor_link_schema(&incremental).expect("ensure schema");
    for (id, content, entities) in &rows {
        insert_record(&incremental, id, content, entities);
    }
    for (id, content, entities) in &rows {
        link_record(&incremental, id, content, entities).expect("incremental link");
    }

    // A rebuild from the same canonical rows.
    let rebuilt = open_records();
    ensure_anchor_link_schema(&rebuilt).expect("ensure schema");
    for (id, content, entities) in &rows {
        insert_record(&rebuilt, id, content, entities);
    }
    let report = rebuild_anchor_links(&rebuilt).expect("rebuild");
    assert_eq!(report.records_scanned, rows.len());
    assert!(report.edges_written > 0);

    for (id, _, _) in &rows {
        assert_eq!(
            anchors_of(&incremental, id).expect("incremental anchors"),
            anchors_of(&rebuilt, id).expect("rebuilt anchors"),
            "anchors of {id} must match"
        );
        assert_eq!(
            links(&incremental, id),
            links(&rebuilt, id),
            "links of {id} must match"
        );
    }
    let incremental_verify = verify_anchor_links(&incremental).expect("verify incremental");
    let rebuilt_verify = verify_anchor_links(&rebuilt).expect("verify rebuilt");
    assert!(incremental_verify.ok && rebuilt_verify.ok);
    assert_eq!(incremental_verify.edge_count, rebuilt_verify.edge_count);
    assert_eq!(
        incremental_verify.posting_count,
        rebuilt_verify.posting_count
    );

    // Rebuilding twice is byte-identical (idempotent).
    let second = rebuild_anchor_links(&rebuilt).expect("second rebuild");
    assert_eq!(second.edges_written, report.edges_written);
    assert_eq!(second.edges_cleared, report.edges_written);
}

// ---------------------------------------------------------------------------
// Verification detects a corrupted or stale derived structure.
// ---------------------------------------------------------------------------

fn built_store() -> Connection {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure schema");
    insert_record(&conn, "rec-a", "rust compiler", &[]);
    insert_record(&conn, "rec-b", "rust tooling", &[]);
    link_record(&conn, "rec-a", "rust compiler", &[]).expect("link a");
    link_record(&conn, "rec-b", "rust tooling", &[]).expect("link b");
    conn
}

#[test]
fn verify_accepts_a_clean_construction() {
    let conn = built_store();
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(report.ok, "{:?}", report.problems);
    assert_eq!(report.edge_count, 1);
    assert!(report.posting_count > 0);
    assert!(report.problems.is_empty());
}

#[test]
fn verify_detects_missing_and_extra_and_divergent_edges() {
    // A deleted derived edge is a missing edge.
    let conn = built_store();
    conn.execute("DELETE FROM anchor_link_edges", [])
        .expect("delete edge");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::MissingEdge)
    );

    // An edge whose shared count diverges from the canonical one is detected.
    let conn = built_store();
    conn.execute(
        "UPDATE anchor_link_edges SET shared_count = 7 WHERE record_a = 'rec-a'",
        [],
    )
    .expect("diverge the edge");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::DivergentEdge)
    );

    let conn = built_store();
    conn.execute(
        "INSERT INTO anchor_link_edges (record_a, record_b, shared_count) \
         VALUES ('rec-a', 'rec-d', 1)",
        [],
    )
    .expect("insert extra edge");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::ExtraEdge)
    );
}

#[test]
fn verify_detects_dangling_endpoints_and_invalid_rows() {
    // A posting for a record absent from the canonical table dangles.
    let conn = built_store();
    conn.execute(
        "INSERT INTO anchor_link_postings (anchor, record_id) VALUES ('ghost', 'rec-zz')",
        [],
    )
    .expect("insert dangling posting");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| { problem.kind == AnchorLinkProblemKind::DanglingRecordEndpoint })
    );

    // An edge row with unsorted endpoints is a corrupt row, not silently fixed.
    let conn = built_store();
    conn.execute(
        "INSERT INTO anchor_link_edges (record_a, record_b, shared_count) \
         VALUES ('rec-zz', 'rec-aa', 1)",
        [],
    )
    .expect("insert unsorted edge");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::InvalidRow)
    );

    // A zero shared count is not a link.
    let conn = built_store();
    conn.execute(
        "INSERT INTO anchor_link_edges (record_a, record_b, shared_count) \
         VALUES ('rec-a', 'rec-c', 0)",
        [],
    )
    .expect("insert zero edge");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::InvalidRow)
    );
}

#[test]
fn verify_detects_a_stale_index_version_and_a_missing_schema() {
    let conn = built_store();
    conn.execute(
        "UPDATE anchor_link_meta SET value = '999' WHERE key = 'index_version'",
        [],
    )
    .expect("stale version");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| { problem.kind == AnchorLinkProblemKind::IndexVersionMismatch })
    );

    // ensure refuses a store declaring a different version, loudly.
    assert!(matches!(
        ensure_anchor_link_schema(&conn),
        Err(GraphError::AnchorLinkVersionMismatch { found: 999, .. })
    ));

    // Dropping the derived tables is a missing schema, detected loudly.
    let conn = built_store();
    conn.execute_batch(
        "DROP TABLE anchor_link_edges; DROP TABLE anchor_link_postings; DROP TABLE anchor_link_meta;",
    )
    .expect("drop derived tables");
    let report = verify_anchor_links(&conn).expect("verify");
    assert!(!report.ok);
    assert!(
        report
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::MissingSchema)
    );
}

// ---------------------------------------------------------------------------
// Boundaries: empty store and single record.
// ---------------------------------------------------------------------------

#[test]
fn empty_store_and_single_record_boundaries() {
    // Empty canonical table: rebuild writes nothing and verifies clean.
    let conn = open_records();
    let report = rebuild_anchor_links(&conn).expect("rebuild empty");
    assert_eq!(report.records_scanned, 0);
    assert_eq!(report.edges_written, 0);
    let verify = verify_anchor_links(&conn).expect("verify empty");
    assert!(verify.ok, "{:?}", verify.problems);
    assert_eq!(verify.edge_count, 0);
    assert_eq!(verify.posting_count, 0);

    // Single record: anchors exist, but there is nothing to link.
    insert_record(&conn, "rec-only", "one rust record", &[]);
    let report = rebuild_anchor_links(&conn).expect("rebuild single");
    assert_eq!(report.records_scanned, 1);
    assert_eq!(report.edges_written, 0);
    assert!(
        anchors_of(&conn, "rec-only")
            .expect("anchors")
            .contains(&"rust".to_string())
    );
    assert!(links(&conn, "rec-only").is_empty());
    let verify = verify_anchor_links(&conn).expect("verify single");
    assert!(verify.ok, "{:?}", verify.problems);

    // Linking the single record directly is equally link-free.
    link_record(&conn, "rec-only", "one rust record", &[]).expect("link single");
    assert!(links(&conn, "rec-only").is_empty());
    let verify = verify_anchor_links(&conn).expect("verify after link");
    assert!(verify.ok, "{:?}", verify.problems);
}

// ---------------------------------------------------------------------------
// Input validation and schema hygiene.
// ---------------------------------------------------------------------------

#[test]
fn ensure_schema_is_idempotent_and_refuses_invalid_inputs() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("first ensure");
    ensure_anchor_link_schema(&conn).expect("second ensure is a no-op");
    let version: String = conn
        .query_row(
            "SELECT value FROM anchor_link_meta WHERE key = 'index_version'",
            [],
            |row| row.get(0),
        )
        .expect("index_version row");
    assert_eq!(
        version,
        rhizoma_graph::ANCHOR_LINK_INDEX_VERSION.to_string()
    );

    // An invalid record identifier is refused loudly.
    let err = link_record(&conn, "  ", "content", &[]).expect_err("blank id must fail");
    assert!(matches!(err, GraphError::InvalidKey { .. }), "{err}");

    // Reading links of an unknown record is an empty list, not an error.
    assert!(
        anchor_links_of(&conn, "rec-unknown")
            .expect("unknown links")
            .is_empty()
    );
    assert!(
        anchors_of(&conn, "rec-unknown")
            .expect("unknown anchors")
            .is_empty()
    );
}
