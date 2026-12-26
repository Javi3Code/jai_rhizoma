//! Exporter↔viewer parity (T3, P1): `export_view()` must emit real edges,
//! real layers, real valence, the `flagged` state and exported `superseded`
//! records, and its node sort must match its documented order (layer, kind,
//! salience desc, id asc) — the additive `rhizoma-view/1` contract the GPUI
//! viewer consumes.

mod common;

use common::{AGENT, CREATED_MS, Harness, agent, episodic, mem_id, source, ts};
use rhizoma_domain::{
    KindBody, MemoryKind, MemoryRecord, MemoryStatus, ProceduralBody, Relation, RelationKind,
    Scope, SemanticBody, WorkingBody,
};
use rhizoma_server::studio::validate_view_document;
use serde_json::json;

fn semantic(id_raw: &str, content: &str, created_ms: i64) -> MemoryRecord {
    MemoryRecord::new(
        mem_id(id_raw),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(SemanticBody::new("concept", "definition", None).expect("valid body")),
        Scope::Global,
        agent(AGENT),
        source(),
        ts(created_ms),
    )
    .expect("valid record")
}

fn procedural(id_raw: &str, content: &str, created_ms: i64) -> MemoryRecord {
    MemoryRecord::new(
        mem_id(id_raw),
        content,
        MemoryKind::Procedural,
        KindBody::Procedural(
            ProceduralBody::new(vec!["step".to_string()], Vec::new(), None).expect("valid body"),
        ),
        Scope::Global,
        agent(AGENT),
        source(),
        ts(created_ms),
    )
    .expect("valid record")
}

fn working(id_raw: &str, content: &str, created_ms: i64) -> MemoryRecord {
    MemoryRecord::new(
        mem_id(id_raw),
        content,
        MemoryKind::Working,
        KindBody::Working(WorkingBody::new("session-1", 60_000, 1_000).expect("valid body")),
        Scope::Global,
        agent(AGENT),
        source(),
        ts(created_ms),
    )
    .expect("valid record")
}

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
fn export_view_emits_real_edges_between_exported_nodes() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "rec-b",
        "rollback checklist",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    let mut linked = episodic(
        "rec-c",
        "mentions the runbook",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    );
    linked
        .relations
        .push(relation("rec-c", "rec-a", RelationKind::Mentions, 0.7));
    harness.seed(&linked);

    let document = harness.get("/api/export/view").json();
    assert_eq!(validate_view_document(&document), Ok(()));
    let edges = document["edges"].as_array().expect("edges array");
    assert_eq!(edges.len(), 1, "the stored relation exports as one edge");
    let edge = &edges[0];
    assert_eq!(edge["from"], "rec-c");
    assert_eq!(edge["to"], "rec-a");
    assert_eq!(edge["rel"], "mentions");
    assert_eq!(edge["weight"], json!(0.7));
    assert!(
        edge["id"].as_str().is_some_and(|id| !id.is_empty()),
        "every edge carries a non-empty id"
    );
    assert_eq!(
        edge["valid_from"], "2020-09-13T12:26:42.000Z",
        "the edge window opens at the owning record's creation"
    );
}

#[test]
fn export_view_drops_edges_whose_endpoints_are_not_exported() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    let purged = episodic(
        "rec-p",
        "purged target",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    );
    harness.seed(&purged);
    let mut linked = episodic(
        "rec-c",
        "links outward",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    );
    // An endpoint that is never stored, a self-loop and a purged endpoint:
    // none of them may reach the viewer, which rejects unknown endpoints and
    // self-loops outright.
    linked
        .relations
        .push(relation("rec-c", "rec-ghost", RelationKind::Mentions, 0.5));
    linked
        .relations
        .push(relation("rec-c", "rec-c", RelationKind::Mentions, 0.5));
    linked
        .relations
        .push(relation("rec-c", "rec-p", RelationKind::AboutPerson, 0.5));
    harness.seed(&linked);
    harness
        .state
        .engine()
        .delete(
            &agent(AGENT),
            &mem_id("rec-p"),
            ts(CREATED_MS + 1_000_000_000_000),
        )
        .expect("purge succeeds");

    let document = harness.get("/api/export/view").json();
    let exported: Vec<&str> = document["nodes"]
        .as_array()
        .expect("nodes array")
        .iter()
        .map(|node| node["id"].as_str().expect("node id"))
        .collect();
    assert_eq!(
        exported,
        vec!["rec-a", "rec-c"],
        "the purged record is not exported"
    );
    assert_eq!(
        document["edges"],
        json!([]),
        "edges with missing or self endpoints are dropped"
    );
}

#[test]
fn export_view_emits_flagged_state_for_quarantined_records() {
    let harness = Harness::read_only();
    let mut quarantined = episodic(
        "rec-q",
        "parked for review",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );
    quarantined.status = MemoryStatus::Quarantined;
    harness.seed(&quarantined);
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));

    let document = harness.get("/api/export/view").json();
    assert_eq!(
        node(&document, "rec-q")["state"],
        "flagged",
        "a quarantined record renders as the viewer's flagged state"
    );
    assert_eq!(node(&document, "rec-a")["state"], "current");
}

#[test]
fn export_view_emits_layer_derived_from_record_kind() {
    let harness = Harness::read_only();
    harness.seed(&working("rec-w", "session context", CREATED_MS));
    harness.seed(&semantic("rec-s", "a concept", CREATED_MS + 1_000));
    harness.seed(&episodic(
        "rec-e",
        "an episode",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    ));
    harness.seed(&procedural("rec-p", "a procedure", CREATED_MS + 3_000));

    let document = harness.get("/api/export/view").json();
    assert_eq!(node(&document, "rec-w")["layer"], "L0");
    assert_eq!(node(&document, "rec-s")["layer"], "L3");
    assert_eq!(node(&document, "rec-e")["layer"], "L4");
    assert_eq!(
        node(&document, "rec-p")["layer"],
        "L2",
        "kinds without layer semantics keep the documented default"
    );
}

#[test]
fn export_view_emits_valence_from_record_metadata() {
    let harness = Harness::read_only();
    let mut with_valence = episodic("rec-v", "a valued memory", AGENT, Scope::Global, CREATED_MS);
    with_valence
        .metadata
        .insert("valence".to_string(), json!(0.42));
    harness.seed(&with_valence);
    let mut out_of_range = episodic(
        "rec-x",
        "an out-of-range valence",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    );
    out_of_range
        .metadata
        .insert("valence".to_string(), json!(2.0));
    harness.seed(&out_of_range);
    harness.seed(&episodic(
        "rec-b",
        "a plain memory",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    ));

    let document = harness.get("/api/export/view").json();
    assert_eq!(node(&document, "rec-v")["valence"], json!(0.42));
    assert_eq!(
        node(&document, "rec-x")["valence"],
        json!(1.0),
        "the valence stays inside the viewer's [-1, 1] contract"
    );
    assert_eq!(
        node(&document, "rec-b")["valence"],
        json!(0.0),
        "records without a valence source export 0.0"
    );
}

#[test]
fn export_view_exports_superseded_records_with_superseded_state() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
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

    let document = harness.get("/api/export/view").json();
    let rec_a = node(&document, "rec-a");
    assert_eq!(
        rec_a["state"], "superseded",
        "a superseded record is exported with the superseded state"
    );
    assert!(
        rec_a["invalid_at"]
            .as_str()
            .is_some_and(|stamp| stamp.ends_with('Z')),
        "the closing instant is exported"
    );
}

#[test]
fn export_view_sorts_nodes_by_layer_then_kind_then_salience_then_id() {
    let harness = Harness::read_only();
    // Layer beats kind: procedural (L2) precedes semantic (L3) even though
    // the kind order alone would put semantic first.
    harness.seed(&semantic("rec-sem", "a concept", CREATED_MS));
    harness.seed(&procedural("rec-proc", "a procedure", CREATED_MS + 1_000));
    // Within a layer and kind, salience desc then id asc.
    harness.seed(&episodic(
        "rec-low",
        "low salience",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    ));
    let mut high = episodic(
        "rec-high",
        "high salience",
        AGENT,
        Scope::Global,
        CREATED_MS + 3_000,
    );
    high.importance = 0.9;
    harness.seed(&high);
    let mut tied = episodic(
        "rec-mid",
        "tied salience, later id",
        AGENT,
        Scope::Global,
        CREATED_MS + 4_000,
    );
    tied.importance = 0.9;
    harness.seed(&tied);

    let document = harness.get("/api/export/view").json();
    let ids: Vec<&str> = document["nodes"]
        .as_array()
        .expect("nodes array")
        .iter()
        .map(|node| node["id"].as_str().expect("node id"))
        .collect();
    assert_eq!(
        ids,
        vec!["rec-proc", "rec-sem", "rec-high", "rec-mid", "rec-low"],
        "layer asc, kind order, salience desc, id asc"
    );
}
