//! Anchor-link construction mode (M6, absorption-promotion-2027-01):
//! deterministic entity/keyword extraction, record linking through shared
//! anchors, incremental construction, rebuild parity and verification — all
//! through the public API of `rhizoma_graph::anchor_links` — plus the pin
//! that the resolved `RHIZOMA_ANCHOR_LINKS` knob stays inert until
//! construction is explicitly invoked (T9, advisory R3-anchor-knob-unconsumed).

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use rhizoma_domain::config::{ANCHOR_LINKS_ENV, Env, Fs, resolve_settings};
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
// Non-canonical record ids: the loud-detection contract end to end.
// ---------------------------------------------------------------------------

#[test]
fn link_record_with_noncanonical_record_id_is_detected_loudly_by_verify() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure schema");
    // A canonical partner sharing the anchor "rust" with the ghost record.
    insert_record(&conn, "rec-real", "rust compiler notes", &[]);
    link_record(&conn, "rec-real", "rust compiler notes", &[]).expect("link real");

    // A well-formed record id absent from the canonical `records` table:
    // link_record validates the id shape only — canonical existence is the
    // documented loud-detection contract of verify_anchor_links, not a
    // construction-time refusal.
    let report = link_record(&conn, "rec-ghost", "rust tooling guide", &[]).expect("link ghost");
    assert_eq!(report.anchors, 3, "rust, tooling, guide");
    assert_eq!(report.links_added, 1, "shares rust with rec-real");
    assert_eq!(report.links_removed, 0);

    let verify = verify_anchor_links(&conn).expect("verify");
    assert!(!verify.ok);
    assert_eq!(verify.edge_count, 1);
    assert_eq!(verify.posting_count, 6);
    // The ghost's postings and its edge endpoint both dangle.
    let dangling: Vec<&str> = verify
        .problems
        .iter()
        .filter(|problem| problem.kind == AnchorLinkProblemKind::DanglingRecordEndpoint)
        .map(|problem| problem.detail.as_str())
        .collect();
    assert!(
        dangling
            .iter()
            .any(|detail| detail.contains("posting") && detail.contains("rec-ghost")),
        "dangling posting must be reported: {dangling:?}"
    );
    assert!(
        dangling
            .iter()
            .any(|detail| detail.contains("link endpoint") && detail.contains("rec-ghost")),
        "dangling link endpoint must be reported: {dangling:?}"
    );
    // The ghost rows are also extra against the canonical projection.
    assert!(
        verify
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::ExtraPosting)
    );
    assert!(
        verify
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::ExtraEdge)
    );

    // The derived rows are disposable: a rebuild from the canonical table
    // alone restores a clean structure.
    rebuild_anchor_links(&conn).expect("rebuild");
    let verify = verify_anchor_links(&conn).expect("verify after rebuild");
    assert!(verify.ok, "{:?}", verify.problems);
    assert_eq!(verify.edge_count, 0);
}

// ---------------------------------------------------------------------------
// Parity guarantee: a property of the construction contract, not of any
// single call. link_record is partial; rebuild is the reconciler.
// ---------------------------------------------------------------------------

#[test]
fn rebuild_parity_holds_when_a_record_is_relinked_after_its_anchors_change() {
    // The construction contract: write the canonical row, then link. When a
    // record's anchors change, the contract is honoured by re-linking it —
    // and parity with a rebuild must hold under that contract.
    let incremental = open_records();
    ensure_anchor_link_schema(&incremental).expect("ensure schema");
    insert_record(&incremental, "rec-a", "rust compiler", &[]);
    insert_record(&incremental, "rec-b", "rust tooling", &[]);
    insert_record(&incremental, "rec-c", "tooling notes", &[]);
    link_record(&incremental, "rec-a", "rust compiler", &[]).expect("link a");
    link_record(&incremental, "rec-b", "rust tooling", &[]).expect("link b");
    link_record(&incremental, "rec-c", "tooling notes", &[]).expect("link c");
    // A-B links through "rust"; B-C through "tooling".
    assert_eq!(links(&incremental, "rec-a"), vec![("rec-b".to_string(), 1)]);

    // A's canonical row changes (its anchors are removed/renamed) and A is
    // re-linked: the documented write-then-link contract.
    incremental
        .execute(
            "UPDATE records SET content = 'garden tools' WHERE id = 'rec-a'",
            [],
        )
        .expect("update canonical content");
    link_record(&incremental, "rec-a", "garden tools", &[]).expect("relink a");

    let rebuilt = open_records();
    ensure_anchor_link_schema(&rebuilt).expect("ensure schema");
    insert_record(&rebuilt, "rec-a", "garden tools", &[]);
    insert_record(&rebuilt, "rec-b", "rust tooling", &[]);
    insert_record(&rebuilt, "rec-c", "tooling notes", &[]);
    let report = rebuild_anchor_links(&rebuilt).expect("rebuild");
    assert!(report.edges_written > 0);

    for id in ["rec-a", "rec-b", "rec-c"] {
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
    // A no longer shares anything; B-C remains.
    assert!(links(&incremental, "rec-a").is_empty());
    assert_eq!(links(&incremental, "rec-b"), vec![("rec-c".to_string(), 1)]);
    let incremental_verify = verify_anchor_links(&incremental).expect("verify incremental");
    let rebuilt_verify = verify_anchor_links(&rebuilt).expect("verify rebuilt");
    assert!(incremental_verify.ok && rebuilt_verify.ok);
    assert_eq!(incremental_verify.edge_count, rebuilt_verify.edge_count);
    assert_eq!(
        incremental_verify.posting_count,
        rebuilt_verify.posting_count
    );
}

#[test]
fn stale_derived_rows_diverge_loudly_until_rebuild_reconciles() {
    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure schema");
    insert_record(&conn, "rec-a", "rust compiler", &[]);
    insert_record(&conn, "rec-b", "rust tooling", &[]);
    link_record(&conn, "rec-a", "rust compiler", &[]).expect("link a");
    link_record(&conn, "rec-b", "rust tooling", &[]).expect("link b");
    assert_eq!(links(&conn, "rec-a"), vec![("rec-b".to_string(), 1)]);

    // A's canonical row changes without a re-link: the derived layer goes
    // stale. link_record is a partial operation — re-linking the *other*
    // record recomputes only that record against the stale postings and
    // does not reconcile the divergence.
    conn.execute(
        "UPDATE records SET content = 'garden tools' WHERE id = 'rec-a'",
        [],
    )
    .expect("update canonical content");
    link_record(&conn, "rec-b", "rust tooling", &[]).expect("relink b");

    let verify = verify_anchor_links(&conn).expect("verify");
    assert!(!verify.ok, "the divergence must stay loud");
    assert!(
        verify
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::ExtraEdge)
    );
    assert!(
        verify
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::ExtraPosting)
    );
    assert!(
        verify
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::MissingPosting)
    );

    // rebuild_anchor_links is the deterministic reconciler: it derives the
    // whole layer from the canonical table alone, whatever the prior state.
    rebuild_anchor_links(&conn).expect("rebuild");
    let verify = verify_anchor_links(&conn).expect("verify after rebuild");
    assert!(verify.ok, "{:?}", verify.problems);
    assert!(links(&conn, "rec-a").is_empty());
    assert!(links(&conn, "rec-b").is_empty());
}

// ---------------------------------------------------------------------------
// Frequent-anchor fan-out bound: deterministic, parity-preserving.
// ---------------------------------------------------------------------------

#[test]
fn frequent_anchor_fanout_is_bounded_and_parity_holds_under_the_bound() {
    let cap = rhizoma_graph::ANCHOR_FANOUT_CAP;
    let total = cap + 2; // the bound is active: fan-out exceeds the cap.
    let rows: Vec<(String, String)> = (0..total)
        .map(|index| (format!("rec-{index:03}"), format!("rust unique{index}")))
        .collect();

    // Incremental construction in sorted record-id order (the construction
    // contract under the bound).
    let incremental = open_records();
    ensure_anchor_link_schema(&incremental).expect("ensure schema");
    for (id, content) in &rows {
        insert_record(&incremental, id, content, &[]);
    }
    for (id, content) in &rows {
        link_record(&incremental, id, content, &[]).expect("link");
    }

    // Rebuild from the same canonical rows.
    let rebuilt = open_records();
    ensure_anchor_link_schema(&rebuilt).expect("ensure schema");
    for (id, content) in &rows {
        insert_record(&rebuilt, id, content, &[]);
    }
    let report = rebuild_anchor_links(&rebuilt).expect("rebuild");

    // The bound: the frequent anchor contributes at most C(cap, 2) links —
    // not C(total, 2) as it would without the bound.
    let bounded_edges = cap * (cap - 1) / 2;
    assert_eq!(report.edges_written, bounded_edges);
    // Postings are never capped: every record keeps its full anchor set.
    assert_eq!(report.anchors_written, total * 2);

    let incremental_verify = verify_anchor_links(&incremental).expect("verify incremental");
    let rebuilt_verify = verify_anchor_links(&rebuilt).expect("verify rebuilt");
    assert!(incremental_verify.ok, "{:?}", incremental_verify.problems);
    assert!(rebuilt_verify.ok, "{:?}", rebuilt_verify.problems);
    assert_eq!(incremental_verify.edge_count, bounded_edges);
    assert_eq!(incremental_verify.posting_count, total * 2);

    // Records outside the participant window carry no links; participants
    // link only within the window, over the single shared anchor.
    for (id, _) in rows.iter().skip(cap) {
        assert!(
            links(&incremental, id).is_empty(),
            "{id} must be outside the participant window"
        );
    }
    let first_links = links(&incremental, "rec-000");
    assert_eq!(first_links.len(), cap - 1);
    assert!(first_links.iter().all(|(_, shared)| *shared == 1));
}

#[test]
fn construction_order_outside_the_bound_diverges_loudly_until_rebuild_reconciles() {
    let cap = rhizoma_graph::ANCHOR_FANOUT_CAP;
    let total = cap + 2;
    let rows: Vec<(String, String)> = (0..total)
        .map(|index| (format!("rec-{index:03}"), format!("rust unique{index}")))
        .collect();

    let conn = open_records();
    ensure_anchor_link_schema(&conn).expect("ensure schema");
    for (id, content) in &rows {
        insert_record(&conn, id, content, &[]);
    }
    // Reverse order: a record linked early sees a smaller posting set and
    // participates in the frequent anchor even though the final window (the
    // cap smallest ids) excludes it. Under the bound, parity requires sorted
    // construction order; any other order must leave a divergence that
    // verify reports loudly.
    for (id, content) in rows.iter().rev() {
        link_record(&conn, id, content, &[]).expect("link");
    }

    let verify = verify_anchor_links(&conn).expect("verify");
    assert!(!verify.ok);
    assert!(
        verify
            .problems
            .iter()
            .any(|problem| problem.kind == AnchorLinkProblemKind::ExtraEdge)
    );
    assert!(
        verify.edge_count > cap * (cap - 1) / 2,
        "the divergent construction must exceed the bound"
    );

    // The reconciler restores parity regardless of construction order.
    rebuild_anchor_links(&conn).expect("rebuild");
    let verify = verify_anchor_links(&conn).expect("verify after rebuild");
    assert!(verify.ok, "{:?}", verify.problems);
    assert_eq!(verify.edge_count, cap * (cap - 1) / 2);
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

// ---------------------------------------------------------------------------
// Knob non-effect pin (T9, advisory R3-anchor-knob-unconsumed): the knob
// resolves through the public config chain, but nothing consumes it — the
// derived layer stays invocation-only until a named composition wiring
// lands. This is a coverage pin of the existing non-effect, not a behavior
// change; it pins the boundary a future wiring must flip.
// ---------------------------------------------------------------------------

/// Minimal environment double carrying only the anchor-link knob, resolved
/// through the same public chain (`resolve_settings`) every consumer reads.
struct KnobEnv(BTreeMap<String, String>);

impl Env for KnobEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
}

/// Minimal filesystem double with no settings files and no home: every
/// settings layer is absent, so the environment knob decides.
struct NoSettingsFs;

impl Fs for NoSettingsFs {
    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no such file: {}", path.display()),
        ))
    }

    fn exists(&self, _path: &Path) -> bool {
        false
    }

    fn home_dir(&self) -> Option<PathBuf> {
        None
    }
}

#[test]
fn resolved_knob_stays_inert_until_construction_is_invoked() {
    // The knob resolves ON through the public config chain (the literal-`1`
    // rule): resolution works and stays pinned by the domain tests.
    let env = KnobEnv(BTreeMap::from([(
        ANCHOR_LINKS_ENV.to_string(),
        "1".to_string(),
    )]));
    let fs = NoSettingsFs;
    let settings =
        resolve_settings(&env, &fs, Path::new("/repo")).expect("resolve settings with the knob");
    assert!(
        settings.anchor_links,
        "the knob must resolve ON through the public chain"
    );

    // A canonical fixture connection holding canonical records exposes NO
    // anchor-link state while nothing invokes construction: with the knob
    // resolved on, the derived layer is inert until a named composition
    // wiring lands (the missing seam: `Store` exposes no accessor for its
    // private writer connection, so the wiring must be a public
    // serialized-writer job seam on `Store` or an owning graph-maintenance
    // path in the composition layer).
    let conn = open_records();
    insert_record(&conn, "rec-a", "the rust compiler is fast", &[]);
    insert_record(&conn, "rec-b", "a tool written in rust", &[]);

    let before = verify_anchor_links(&conn).expect("verify before construction");
    assert!(
        !before.ok,
        "a resolved knob must not expose derived state: {before:?}"
    );
    assert_eq!(
        (before.posting_count, before.edge_count),
        (0, 0),
        "no derived state may exist before construction"
    );
    assert_eq!(
        before.problems.len(),
        3,
        "exactly the three derived tables are missing: {:?}",
        before.problems
    );
    assert!(
        before
            .problems
            .iter()
            .all(|problem| problem.kind == AnchorLinkProblemKind::MissingSchema),
        "the only gap before construction is the missing schema: {:?}",
        before.problems
    );

    // The read surfaces refuse on the missing schema instead of serving
    // empty state as if it were constructed.
    assert!(matches!(
        anchors_of(&conn, "rec-a"),
        Err(GraphError::MissingSchema)
    ));
    assert!(matches!(
        anchor_links_of(&conn, "rec-a"),
        Err(GraphError::MissingSchema)
    ));

    // Even the incremental surface refuses before the schema exists: no
    // call creates state implicitly, and a refused call leaves nothing
    // behind.
    assert!(matches!(
        link_record(&conn, "rec-a", "the rust compiler is fast", &[]),
        Err(GraphError::MissingSchema)
    ));
    let still = verify_anchor_links(&conn).expect("verify after the refused link");
    assert!(!still.ok);
    assert_eq!((still.posting_count, still.edge_count), (0, 0));

    // The boundary a future wiring must flip: the state appears exactly when
    // construction is explicitly invoked — here through the rebuild
    // reconciler, which creates the derived schema itself.
    let rebuilt = rebuild_anchor_links(&conn).expect("rebuild after the boundary");
    assert_eq!(rebuilt.records_scanned, 2);
    assert!(rebuilt.anchors_written > 0);
    assert!(rebuilt.edges_written > 0, "rec-a and rec-b share rust");

    let after = verify_anchor_links(&conn).expect("verify after construction");
    assert!(after.ok, "{:?}", after.problems);
    assert!(
        anchors_of(&conn, "rec-a")
            .expect("anchors after construction")
            .contains(&"rust".to_string())
    );
}
