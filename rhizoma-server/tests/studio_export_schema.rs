//! Export schema reader compatibility (FASE 8, G8): Studio emits
//! `rhizoma-view/1` and the view reader accepts both `rhizoma-view/1` and the
//! legacy `jai-memory-view/1` schema id.

mod common;

use common::{AGENT, CREATED_MS, Harness, episodic};
use rhizoma_domain::Scope;
use rhizoma_server::studio::{
    LEGACY_VIEW_SCHEMA_ID, VIEW_SCHEMA_ID, accepted_view_schema, validate_view_document,
};

#[test]
fn export_schema_ids_accept_canonical_and_legacy_only() {
    assert_eq!(VIEW_SCHEMA_ID, "rhizoma-view/1");
    assert_eq!(LEGACY_VIEW_SCHEMA_ID, "jai-memory-view/1");
    assert!(accepted_view_schema(VIEW_SCHEMA_ID));
    assert!(accepted_view_schema(LEGACY_VIEW_SCHEMA_ID));
    assert!(!accepted_view_schema("jai-memory-view/2"));
    assert!(!accepted_view_schema(""));
}

#[test]
fn exported_document_reads_under_canonical_and_legacy_schema_ids() {
    let harness = Harness::read_only();
    let mut record = episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );
    record.tags.insert("ops".to_string());
    harness.seed(&record);

    let document = harness.get("/api/export/view").json();
    assert_eq!(
        document["schema"], VIEW_SCHEMA_ID,
        "Studio emits rhizoma-view/1"
    );
    assert_eq!(validate_view_document(&document), Ok(()));

    let mut legacy = document.clone();
    legacy["schema"] = serde_json::json!(LEGACY_VIEW_SCHEMA_ID);
    assert_eq!(
        validate_view_document(&legacy),
        Ok(()),
        "a legacy jai-memory-view/1 document stays readable"
    );
}

#[test]
fn view_reader_refuses_unknown_schema_and_incomplete_nodes() {
    let document = serde_json::json!({
        "schema": "jai-memory-view/99",
        "nodes": [],
        "edges": [],
    });
    assert_eq!(
        validate_view_document(&document),
        Err(
            "unsupported view schema 'jai-memory-view/99': accepted schemas are rhizoma-view/1 and legacy jai-memory-view/1"
                .to_string()
        )
    );

    let missing_schema = serde_json::json!({ "nodes": [], "edges": [] });
    assert_eq!(
        validate_view_document(&missing_schema),
        Err("view document must declare a schema id".to_string())
    );

    let missing_edges = serde_json::json!({ "schema": VIEW_SCHEMA_ID, "nodes": [] });
    assert_eq!(
        validate_view_document(&missing_edges),
        Err("view document must carry an edges array".to_string())
    );

    let incomplete_node = serde_json::json!({
        "schema": VIEW_SCHEMA_ID,
        "edges": [],
        "nodes": [{
            "id": "rec-a",
            "kind": "episodic",
            "layer": "L2",
            "state": "current",
            "title": "deployment runbook",
            "content": "deployment runbook",
            "salience": 0.4,
            "valence": 0.0,
            "confidence": 0.8,
            "valid_from": "2020-09-13T12:26:40.000Z",
            "created": "2020-09-13T12:26:40.000Z",
        }],
    });
    assert_eq!(
        validate_view_document(&incomplete_node),
        Err("view node is missing required key 'tags'".to_string())
    );
}
