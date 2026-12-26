//! Independent verifier probes (T3/P1): cases the writer's parity suite does
//! not cover — duplicate relation ids, negative/string valence, Merged state,
//! edges owned by superseded records.

mod common;

use common::{AGENT, CREATED_MS, Harness, agent, episodic, mem_id, source, ts};
use rhizoma_domain::{MemoryStatus, Relation, RelationKind, Scope};
use rhizoma_server::studio::validate_view_document;
use serde_json::json;

fn relation(from_raw: &str, to_raw: &str, kind: RelationKind, weight: f64) -> Relation {
    Relation::new(mem_id(from_raw), mem_id(to_raw), kind, weight, source()).expect("valid relation")
}

fn node<'a>(document: &'a serde_json::Value, id_raw: &str) -> &'a serde_json::Value {
    document["nodes"]
        .as_array()
        .expect("nodes array")
        .iter()
        .find(|node| node["id"] == id_raw)
        .unwrap_or_else(|| panic!("node {id_raw} missing from export"))
}

#[test]
fn probe_duplicate_relations_get_unique_edge_ids() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "first",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "rec-b",
        "second",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    let mut linked = episodic(
        "rec-c",
        "duplicates",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    );
    linked
        .relations
        .push(relation("rec-c", "rec-a", RelationKind::Mentions, 0.5));
    linked
        .relations
        .push(relation("rec-c", "rec-a", RelationKind::Mentions, 0.5));
    harness.seed(&linked);

    let document = harness.get("/api/export/view").json();
    assert_eq!(validate_view_document(&document), Ok(()));
    let edges = document["edges"].as_array().expect("edges array");
    assert_eq!(edges.len(), 2, "both duplicate relations export");
    let ids: Vec<&str> = edges.iter().filter_map(|e| e["id"].as_str()).collect();
    assert_ne!(ids[0], ids[1], "duplicate edge ids would fail the viewer");
    assert!(
        ids[1].ends_with("#1"),
        "the duplicate carries the #1 suffix, got {ids:?}"
    );
}

#[test]
fn probe_valence_clamps_negative_and_ignores_non_numeric() {
    let harness = Harness::read_only();
    let mut neg = episodic("rec-n", "negative", AGENT, Scope::Global, CREATED_MS);
    neg.metadata.insert("valence".to_string(), json!(-2.0));
    harness.seed(&neg);
    let mut strv = episodic(
        "rec-s",
        "string valence",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    );
    strv.metadata.insert("valence".to_string(), json!("hot"));
    harness.seed(&strv);

    let document = harness.get("/api/export/view").json();
    assert_eq!(validate_view_document(&document), Ok(()));
    assert_eq!(
        node(&document, "rec-n")["valence"],
        json!(-1.0),
        "negative clamp"
    );
    assert_eq!(
        node(&document, "rec-s")["valence"],
        json!(0.0),
        "non-numeric falls back to 0.0"
    );
}

#[test]
fn probe_merged_status_exports_as_superseded() {
    let harness = Harness::read_only();
    let mut merged = episodic("rec-m", "merged away", AGENT, Scope::Global, CREATED_MS);
    merged.status = MemoryStatus::Merged;
    harness.seed(&merged);

    let document = harness.get("/api/export/view").json();
    assert_eq!(node(&document, "rec-m")["state"], "superseded");
}

#[test]
fn probe_edges_of_superseded_records_still_export() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "rec-b",
        "checklist",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    harness
        .state
        .engine()
        .invalidate(
            &agent(AGENT),
            &mem_id("rec-a"),
            ts(CREATED_MS + 1_000_000_000_000),
        )
        .expect("invalidate succeeds");
    let mut linked = episodic(
        "rec-c",
        "links to superseded",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    );
    linked
        .relations
        .push(relation("rec-c", "rec-a", RelationKind::Mentions, 0.6));
    harness.seed(&linked);

    let document = harness.get("/api/export/view").json();
    assert_eq!(node(&document, "rec-a")["state"], "superseded");
    let edges = document["edges"].as_array().expect("edges array");
    assert_eq!(
        edges.len(),
        1,
        "an edge into a superseded (still exported) node survives"
    );
    assert_eq!(edges[0]["to"], "rec-a");
}
