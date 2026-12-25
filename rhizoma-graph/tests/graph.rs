//! Derived edge tables on an injected `&rusqlite::Connection`: schema, edge
//! writes, bounded traversal, adjacency projection, rebuild and verification.

mod common;

use common::{
    edge_rows, insert_record, open_bare, open_canonical, relation_json, relational_body,
    semantic_body, source_json,
};
use rhizoma_domain::{RelationKind, SourceRef};
use rhizoma_graph::{
    DEFAULT_MIN_WEIGHT, GraphEdge, GraphError, GraphProblemKind, MAX_TRAVERSAL_DEPTH, NodeKind,
    NodeRef, TraversalBounds, adjacency_projection, delete_edge, ensure_graph_schema, neighbors,
    rebuild_from_records, upsert_edge, verify_graph,
};
use rusqlite::Connection;

fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("valid source")
}

fn record_node(raw: &str) -> NodeRef {
    NodeRef::record_key(raw).expect("valid record key")
}

fn entity_node(raw: &str) -> NodeRef {
    NodeRef::entity(raw).expect("valid entity key")
}

fn edge(from: &NodeRef, to: &NodeRef, kind: RelationKind, weight: f64) -> GraphEdge {
    GraphEdge::new(from.clone(), to.clone(), kind, weight, source()).expect("valid edge")
}

fn ready_canonical() -> Connection {
    let conn = open_canonical();
    ensure_graph_schema(&conn).expect("ensure graph schema");
    conn
}

#[test]
fn ensure_graph_schema_is_idempotent_and_records_the_index_version() {
    let conn = open_bare();
    ensure_graph_schema(&conn).expect("first ensure");
    ensure_graph_schema(&conn).expect("second ensure is a no-op");
    let version: String = conn
        .query_row(
            "SELECT value FROM graph_meta WHERE key = 'index_version'",
            [],
            |row| row.get(0),
        )
        .expect("index_version row");
    assert_eq!(version, rhizoma_graph::GRAPH_INDEX_VERSION.to_string());
}

#[test]
fn ensure_graph_schema_refuses_an_unknown_index_version() {
    let conn = open_bare();
    ensure_graph_schema(&conn).expect("first ensure");
    conn.execute(
        "UPDATE graph_meta SET value = '999' WHERE key = 'index_version'",
        [],
    )
    .expect("corrupt index_version");
    let error = ensure_graph_schema(&conn).expect_err("unknown version must be refused");
    assert!(
        matches!(
            error,
            GraphError::IndexVersionMismatch {
                found: 999,
                expected: 1
            }
        ),
        "got {error}"
    );
    assert_eq!(
        error.to_string(),
        "unknown graph index version 999 (expected 1)"
    );
}

#[test]
fn upsert_and_delete_edge_round_trip() {
    let conn = ready_canonical();
    let from = record_node("rec-1");
    let to = record_node("rec-2");
    let relation = edge(&from, &to, RelationKind::Mentions, 0.75);

    upsert_edge(&conn, &relation).expect("insert edge");
    let projection = adjacency_projection(&conn).expect("project adjacency");
    assert_eq!(projection.edge_count(), 1);
    assert_eq!(projection.edges(), std::slice::from_ref(&relation));

    // Upserting the same identity replaces weight and provenance, never duplicates.
    let heavier = edge(&from, &to, RelationKind::Mentions, 0.9);
    upsert_edge(&conn, &heavier).expect("upsert edge");
    let projection = adjacency_projection(&conn).expect("project adjacency");
    assert_eq!(projection.edge_count(), 1);
    assert_eq!(projection.edges(), std::slice::from_ref(&heavier));

    assert!(delete_edge(&conn, &heavier).expect("delete edge"));
    assert!(!delete_edge(&conn, &heavier).expect("delete missing edge"));
    assert_eq!(
        adjacency_projection(&conn).expect("project").edge_count(),
        0
    );
}

#[test]
fn edge_validation_refuses_invalid_weights_and_blank_keys() {
    let conn = ready_canonical();
    for bad in [f64::NAN, f64::INFINITY, -0.1, 1.5] {
        let error = GraphEdge::new(
            record_node("rec-1"),
            record_node("rec-2"),
            RelationKind::Mentions,
            bad,
            source(),
        )
        .expect_err("invalid weight must be refused");
        assert!(
            matches!(error, GraphError::InvalidWeight { .. }),
            "got {error}"
        );
    }
    let error = NodeRef::entity("   ").expect_err("blank entity key must be refused");
    assert!(matches!(error, GraphError::BlankKey), "got {error}");
    let error = NodeRef::record_key("  ").expect_err("blank record key must be refused");
    assert!(
        matches!(error, GraphError::InvalidKey { .. }),
        "got {error}"
    );
    assert_eq!(
        adjacency_projection(&conn).expect("project").edge_count(),
        0
    );
}

#[test]
fn entity_node_keys_are_canonicalized_on_construction() {
    let node = NodeRef::new(NodeKind::Entity, "  Person: Ada  Lovelace ").expect("valid node");
    assert_eq!(node.kind, NodeKind::Entity);
    assert_eq!(node.key, "person: ada lovelace");
    assert_eq!(NodeKind::Entity.as_str(), "entity");
    assert_eq!(NodeKind::Record.as_str(), "record");
    // Record identifiers are stable identities: never casefolded.
    let record = NodeRef::new(NodeKind::Record, "Rec-1_AbC").expect("valid record node");
    assert_eq!(record.key, "Rec-1_AbC");
}

#[test]
fn neighbors_respect_the_depth_bound() {
    let conn = ready_canonical();
    let nodes: Vec<NodeRef> = ["n-1", "n-2", "n-3", "n-4"]
        .iter()
        .map(|raw| record_node(raw))
        .collect();
    for pair in nodes.windows(2) {
        upsert_edge(
            &conn,
            &edge(&pair[0], &pair[1], RelationKind::Precedes, 1.0),
        )
        .expect("insert chain edge");
    }

    let depth_one = neighbors(
        &conn,
        &nodes[0],
        &TraversalBounds::new(1, 0.0).expect("bounds"),
    )
    .expect("traverse");
    assert_eq!(depth_one.len(), 1);
    assert_eq!(depth_one[0].node, nodes[1]);
    assert_eq!(depth_one[0].depth, 1);
    assert_eq!(depth_one[0].weight, 1.0);

    let depth_two = neighbors(
        &conn,
        &nodes[0],
        &TraversalBounds::new(2, 0.0).expect("bounds"),
    )
    .expect("traverse");
    assert_eq!(
        depth_two.iter().map(|n| n.node.clone()).collect::<Vec<_>>(),
        vec![nodes[1].clone(), nodes[2].clone()]
    );

    let depth_three = neighbors(
        &conn,
        &nodes[0],
        &TraversalBounds::new(3, 0.0).expect("bounds"),
    )
    .expect("traverse");
    assert_eq!(depth_three.len(), 3);

    let depth_zero = neighbors(
        &conn,
        &nodes[0],
        &TraversalBounds::new(0, 0.0).expect("bounds"),
    )
    .expect("traverse");
    assert!(depth_zero.is_empty());
}

#[test]
fn neighbors_respect_the_weight_threshold_and_track_bottleneck_weight() {
    let conn = ready_canonical();
    let root = record_node("n-root");
    let strong = record_node("n-strong");
    let weak = record_node("n-weak");
    let deeper = record_node("n-deeper");
    upsert_edge(&conn, &edge(&root, &strong, RelationKind::Mentions, 0.9))
        .expect("insert strong edge");
    upsert_edge(&conn, &edge(&root, &weak, RelationKind::Mentions, 0.2)).expect("insert weak edge");
    upsert_edge(&conn, &edge(&strong, &deeper, RelationKind::Mentions, 0.6))
        .expect("insert deeper edge");

    let default_bounds = TraversalBounds::default();
    assert_eq!(default_bounds.min_weight, DEFAULT_MIN_WEIGHT);

    let reached =
        neighbors(&conn, &root, &TraversalBounds::new(2, 0.5).expect("bounds")).expect("traverse");
    assert_eq!(
        reached.iter().map(|n| n.node.clone()).collect::<Vec<_>>(),
        vec![strong.clone(), deeper.clone()]
    );
    // The bottleneck weight of the 2-hop path is min(0.9, 0.6).
    assert_eq!(reached[1].depth, 2);
    assert!((reached[1].weight - 0.6).abs() < 1e-12);
    assert_eq!(reached[1].kind, RelationKind::Mentions);
    assert_eq!(reached[1].from, strong);

    // Threshold is inclusive: an edge with weight == min_weight is traversed.
    let inclusive =
        neighbors(&conn, &root, &TraversalBounds::new(1, 0.9).expect("bounds")).expect("traverse");
    assert_eq!(
        inclusive.iter().map(|n| n.node.clone()).collect::<Vec<_>>(),
        vec![strong.clone()]
    );

    // A higher threshold excludes the strong edge too.
    let excluded = neighbors(
        &conn,
        &root,
        &TraversalBounds::new(2, 0.95).expect("bounds"),
    )
    .expect("traverse");
    assert!(excluded.is_empty());
    assert!(!reached.iter().any(|n| n.node == weak));
}

#[test]
fn neighbors_terminate_on_cycles_and_never_return_the_seed() {
    let conn = ready_canonical();
    let a = record_node("n-a");
    let b = record_node("n-b");
    upsert_edge(&conn, &edge(&a, &b, RelationKind::Contradicts, 1.0)).expect("a -> b");
    upsert_edge(&conn, &edge(&b, &a, RelationKind::Contradicts, 1.0)).expect("b -> a");

    let reached =
        neighbors(&conn, &a, &TraversalBounds::new(3, 0.0).expect("bounds")).expect("traverse");
    assert_eq!(reached.len(), 1);
    assert_eq!(reached[0].node, b);
    assert_eq!(reached[0].depth, 1);
}

#[test]
fn traversal_bounds_refuse_values_outside_the_contract() {
    let error = TraversalBounds::new(MAX_TRAVERSAL_DEPTH + 1, 0.0)
        .expect_err("depth beyond the hard bound must be refused");
    assert!(matches!(error, GraphError::InvalidBounds(_)), "got {error}");

    for bad in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        let error = TraversalBounds::new(1, bad).expect_err("invalid weight must be refused");
        assert!(matches!(error, GraphError::InvalidBounds(_)), "got {error}");
    }
    assert!(TraversalBounds::new(MAX_TRAVERSAL_DEPTH, 1.0).is_ok());
}

#[test]
fn adjacency_projection_indexes_outgoing_edges_deterministically() {
    let conn = ready_canonical();
    let a = record_node("n-a");
    let b = record_node("n-b");
    let c = record_node("n-c");
    upsert_edge(&conn, &edge(&a, &b, RelationKind::Mentions, 0.4)).expect("a -> b");
    upsert_edge(&conn, &edge(&a, &c, RelationKind::Precedes, 0.9)).expect("a -> c");
    upsert_edge(&conn, &edge(&b, &c, RelationKind::Mentions, 0.5)).expect("b -> c");
    upsert_edge(
        &conn,
        &edge(&a, &entity_node("Person:Ada"), RelationKind::Mentions, 1.0),
    )
    .expect("a -> entity");

    let projection = adjacency_projection(&conn).expect("project");
    assert_eq!(projection.edge_count(), 4);
    // a, b, c and the canonical entity node.
    assert_eq!(projection.node_count(), 4);
    assert!(projection.contains_node(&entity_node("  Person:Ada  ")));
    let outgoing: Vec<_> = projection.outgoing(&a).into_iter().cloned().collect();
    assert_eq!(outgoing.len(), 3);
    // Deterministic order: kind name, then target kind/key.
    assert_eq!(outgoing[0].kind, RelationKind::Mentions);
    assert_eq!(outgoing[0].to, entity_node("person:ada"));
    assert_eq!(outgoing[1].to, b);
    assert_eq!(outgoing[2].to, c);
    assert!(projection.outgoing(&c).is_empty());
}

#[test]
fn neighbors_require_the_derived_schema() {
    let conn = open_bare();
    let error = neighbors(
        &conn,
        &record_node("rec-1"),
        &TraversalBounds::new(1, 0.0).expect("bounds"),
    )
    .expect_err("missing schema must be refused");
    assert!(matches!(error, GraphError::MissingSchema), "got {error}");
    assert_eq!(
        error.to_string(),
        "graph schema is missing; call ensure_graph_schema or rebuild_from_records"
    );
}

#[test]
fn rebuild_from_records_equals_a_fresh_build() {
    let conn = open_canonical();
    insert_record(
        &conn,
        "rec-1",
        &["Person:Ada", "Project:Rhizoma"],
        serde_json::json!([relation_json("rec-1", "rec-2", "mentions", 0.8)]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-2",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-3",
        &[],
        serde_json::json!([]),
        "relational",
        relational_body("Person:Ada", "Project:Rhizoma", "in_project"),
    );

    let report = rebuild_from_records(&conn).expect("rebuild");
    assert_eq!(report.records_scanned, 3);
    assert_eq!(report.edges_written, 4);
    assert_eq!(report.edges_cleared, 0);

    // Fresh build: the same canonical records plus the same edges inserted
    // directly with upsert_edge.
    let fresh = open_canonical();
    insert_record(
        &fresh,
        "rec-1",
        &["Person:Ada", "Project:Rhizoma"],
        serde_json::json!([relation_json("rec-1", "rec-2", "mentions", 0.8)]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &fresh,
        "rec-2",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &fresh,
        "rec-3",
        &[],
        serde_json::json!([]),
        "relational",
        relational_body("Person:Ada", "Project:Rhizoma", "in_project"),
    );
    ensure_graph_schema(&fresh).expect("ensure schema");
    let rec1 = record_node("rec-1");
    let rec2 = record_node("rec-2");
    let ada = entity_node("Person:Ada");
    let rhizoma = entity_node("Project:Rhizoma");
    upsert_edge(&fresh, &edge(&rec1, &rec2, RelationKind::Mentions, 0.8)).expect("relation edge");
    upsert_edge(&fresh, &edge(&rec1, &ada, RelationKind::Mentions, 1.0)).expect("entity edge");
    upsert_edge(&fresh, &edge(&rec1, &rhizoma, RelationKind::Mentions, 1.0)).expect("entity edge");
    upsert_edge(&fresh, &edge(&ada, &rhizoma, RelationKind::InProject, 1.0))
        .expect("relational body edge");

    assert_eq!(edge_rows(&conn), edge_rows(&fresh));
    let rebuilt_report = verify_graph(&conn).expect("verify rebuilt");
    let fresh_report = verify_graph(&fresh).expect("verify fresh");
    assert!(
        rebuilt_report.ok,
        "rebuilt problems: {:?}",
        rebuilt_report.problems
    );
    assert!(
        fresh_report.ok,
        "fresh problems: {:?}",
        fresh_report.problems
    );
    assert_eq!(rebuilt_report.edge_count, fresh_report.edge_count);
    assert_eq!(rebuilt_report.node_count, fresh_report.node_count);
}

#[test]
fn rebuild_is_idempotent_and_replaces_stale_edges() {
    let conn = open_canonical();
    insert_record(
        &conn,
        "rec-1",
        &["Person:Ada"],
        serde_json::json!([relation_json("rec-1", "rec-2", "precedes", 0.7)]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-2",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    ensure_graph_schema(&conn).expect("ensure schema");
    // A stale edge that no canonical record supports any more.
    upsert_edge(
        &conn,
        &edge(
            &record_node("rec-2"),
            &record_node("rec-1"),
            RelationKind::Contradicts,
            0.3,
        ),
    )
    .expect("stale edge");
    assert_eq!(edge_rows(&conn).len(), 1);

    let first = rebuild_from_records(&conn).expect("first rebuild");
    assert_eq!(first.edges_cleared, 1);
    assert_eq!(first.edges_written, 2);
    let rows_after_first = edge_rows(&conn);
    assert_eq!(rows_after_first.len(), 2);
    assert!(
        !rows_after_first
            .iter()
            .any(|row| row.contains("contradicts"))
    );

    let second = rebuild_from_records(&conn).expect("second rebuild");
    assert_eq!(second.edges_cleared, 2);
    assert_eq!(second.edges_written, 2);
    assert_eq!(edge_rows(&conn), rows_after_first);
    assert!(verify_graph(&conn).expect("verify").ok);
}

#[test]
fn rebuild_refuses_a_missing_canonical_records_table() {
    let conn = open_bare();
    let error = rebuild_from_records(&conn).expect_err("missing canonical table must be refused");
    assert!(
        matches!(error, GraphError::MissingCanonicalTable("records")),
        "got {error}"
    );
    assert_eq!(error.to_string(), "canonical table \"records\" is missing");
    // The derived crate never creates the canonical schema.
    let records_tables: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'records'",
            [],
            |row| row.get(0),
        )
        .expect("count canonical tables");
    assert_eq!(records_tables, 0);
}

#[test]
fn rebuild_refuses_corrupt_canonical_json() {
    let conn = open_canonical();
    conn.execute(
        "INSERT INTO records (id, entities, relations, kind, body, source) \
         VALUES ('rec-1', 'not-json', '[]', 'semantic', '{}', ?1)",
        [source_json()],
    )
    .expect("insert corrupt canonical row");
    let error = rebuild_from_records(&conn).expect_err("corrupt canonical row must be refused");
    assert!(
        matches!(error, GraphError::CorruptCanonical(_)),
        "got {error}"
    );
    // Failure is atomic: the rebuild left no partial edges behind.
    ensure_graph_schema(&conn).expect("ensure schema");
    assert_eq!(edge_rows(&conn).len(), 0);
}

#[test]
fn verify_graph_reports_a_clean_rebuilt_store() {
    let conn = open_canonical();
    insert_record(
        &conn,
        "rec-1",
        &["Person:Ada"],
        serde_json::json!([relation_json("rec-1", "rec-2", "mentions", 0.8)]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-2",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    rebuild_from_records(&conn).expect("rebuild");

    let report = verify_graph(&conn).expect("verify");
    assert!(report.ok, "problems: {:?}", report.problems);
    assert!(report.problems.is_empty());
    assert_eq!(report.edge_count, 2);
    // rec-1, rec-2 and person:ada.
    assert_eq!(report.node_count, 3);
}

#[test]
fn verify_graph_reports_structured_problems_on_a_corrupted_store() {
    let conn = open_canonical();
    insert_record(
        &conn,
        "rec-1",
        &[],
        serde_json::json!([relation_json("rec-1", "rec-2", "mentions", 0.8)]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-2",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-3",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    rebuild_from_records(&conn).expect("rebuild");

    // Corrupt: out-of-range weight, delete an expected edge, add an extra one
    // and point an edge at a record that does not exist.
    conn.execute("UPDATE graph_edges SET weight = 1.5", [])
        .expect("corrupt weight");
    conn.execute(
        "INSERT INTO graph_edges (from_kind, from_key, to_kind, to_key, kind, weight, provenance) \
         VALUES ('record', 'rec-3', 'record', 'rec-1', 'bogus_kind', 1.0, ?1)",
        [source_json()],
    )
    .expect("insert corrupt edge");
    // A valid row that no canonical record implies: an extra edge.
    conn.execute(
        "INSERT INTO graph_edges (from_kind, from_key, to_kind, to_key, kind, weight, provenance) \
         VALUES ('record', 'rec-3', 'record', 'rec-2', 'mentions', 0.4, ?1)",
        [source_json()],
    )
    .expect("insert extra edge");

    let report = verify_graph(&conn).expect("verify");
    assert!(!report.ok);
    assert_eq!(report.edge_count, 3);
    assert!(report.node_count >= 2);
    let kinds: Vec<_> = report.problems.iter().map(|problem| problem.kind).collect();
    assert!(
        kinds.contains(&GraphProblemKind::InvalidWeight),
        "{kinds:?}"
    );
    assert!(
        kinds.contains(&GraphProblemKind::UnknownEdgeKind),
        "{kinds:?}"
    );
    assert!(kinds.contains(&GraphProblemKind::ExtraEdge), "{kinds:?}");
    assert!(
        report
            .problems
            .iter()
            .all(|problem| !problem.detail.is_empty()),
        "every problem carries a detail"
    );
}

#[test]
fn verify_graph_reports_missing_edge_and_dangling_endpoint() {
    let conn = open_canonical();
    insert_record(
        &conn,
        "rec-1",
        &[],
        serde_json::json!([relation_json("rec-1", "rec-2", "mentions", 0.8)]),
        "semantic",
        semantic_body(),
    );
    insert_record(
        &conn,
        "rec-2",
        &[],
        serde_json::json!([]),
        "semantic",
        semantic_body(),
    );
    rebuild_from_records(&conn).expect("rebuild");

    // Remove the canonical edge and add an edge to a record absent from `records`.
    conn.execute("DELETE FROM graph_edges", [])
        .expect("delete derived edges");
    conn.execute(
        "INSERT INTO graph_edges (from_kind, from_key, to_kind, to_key, kind, weight, provenance) \
         VALUES ('record', 'rec-1', 'record', 'rec-9', 'mentions', 0.5, ?1)",
        [source_json()],
    )
    .expect("insert dangling edge");

    let report = verify_graph(&conn).expect("verify");
    assert!(!report.ok);
    let kinds: Vec<_> = report.problems.iter().map(|problem| problem.kind).collect();
    assert!(kinds.contains(&GraphProblemKind::MissingEdge), "{kinds:?}");
    assert!(
        kinds.contains(&GraphProblemKind::DanglingRecordEndpoint),
        "{kinds:?}"
    );
    assert!(kinds.contains(&GraphProblemKind::ExtraEdge), "{kinds:?}");
}

#[test]
fn verify_graph_reports_missing_schema_and_version_mismatch() {
    let bare = open_bare();
    let report = verify_graph(&bare).expect("verify bare");
    assert!(!report.ok);
    assert_eq!(report.edge_count, 0);
    assert_eq!(report.node_count, 0);
    assert_eq!(report.problems.len(), 1);
    assert_eq!(report.problems[0].kind, GraphProblemKind::MissingSchema);

    let conn = open_canonical();
    ensure_graph_schema(&conn).expect("ensure schema");
    conn.execute(
        "UPDATE graph_meta SET value = '42' WHERE key = 'index_version'",
        [],
    )
    .expect("corrupt version");
    let report = verify_graph(&conn).expect("verify version mismatch");
    assert!(!report.ok);
    let kinds: Vec<_> = report.problems.iter().map(|problem| problem.kind).collect();
    assert!(
        kinds.contains(&GraphProblemKind::IndexVersionMismatch),
        "{kinds:?}"
    );
}

#[test]
fn verify_graph_reports_a_missing_canonical_records_table() {
    let conn = open_bare();
    ensure_graph_schema(&conn).expect("ensure schema");
    let report = verify_graph(&conn).expect("verify without canonical table");
    assert!(!report.ok);
    let kinds: Vec<_> = report.problems.iter().map(|problem| problem.kind).collect();
    assert!(
        kinds.contains(&GraphProblemKind::MissingCanonicalTable),
        "{kinds:?}"
    );
}
