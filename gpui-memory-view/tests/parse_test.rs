//! Behavior tests for the feature-independent view-document parser
//! (`rhizoma_view::parse_view_document`), the parse half of the Studio
//! live bridge. No network, no window: pure validation through the
//! public API, with the model's existing schema and validation
//! semantics (`rhizoma-view/1`, legacy `jai-memory-view/1` accepted).

use rhizoma_view::{
    LEGACY_SCHEMA_ID, LoadError, MemoryGraphModel, SCHEMA_ID, parse_view_document,
};

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

/// The seeded fixture parses to exactly the model `from_json_str`
/// produces — the live path and the `--fixture` path agree.
#[test]
fn parses_seeded_fixture_identically_to_direct_model_parse() {
    let parsed = parse_view_document(FIXTURE).expect("the seeded fixture validates");
    let direct = MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates");
    assert_eq!(parsed, direct);
    assert_eq!(parsed.status_counts(), direct.status_counts());
    assert_eq!(parsed.nodes().len(), 16);
    assert_eq!(parsed.edges().len(), 15);
}

/// The legacy schema id keeps loading (unchanged acceptance).
#[test]
fn legacy_schema_id_still_loads() {
    let doc = FIXTURE.replacen(SCHEMA_ID, LEGACY_SCHEMA_ID, 1);
    let model = parse_view_document(&doc).expect("legacy jai-memory-view/1 still loads");
    assert_eq!(model.nodes().len(), 16);
}

/// Any other schema id is rejected with the model's existing message.
#[test]
fn unknown_schema_id_is_rejected() {
    let doc = FIXTURE.replacen(SCHEMA_ID, "other-view/1", 1);
    let err = parse_view_document(&doc).expect_err("unknown schema rejected");
    assert!(
        err.message.contains("unsupported schema"),
        "unexpected message: {err}"
    );
}

/// Malformed JSON is an honest error carrying the model's message.
#[test]
fn malformed_json_is_rejected() {
    let err = parse_view_document("{ not json").expect_err("malformed JSON rejected");
    assert!(
        err.message.contains("invalid memory graph"),
        "unexpected message: {err}"
    );
}

/// Validation failures keep the model's existing messages and reject the
/// document (no partial model escapes).
#[test]
fn validation_errors_are_the_models_existing_ones() {
    let node = |id: &str, salience: f32| {
        format!(
            r#"{{"id":"{id}","kind":"semantic","layer":"L0","state":"current",
                "title":"t","content":"c","salience":{salience},"valence":0.0,
                "confidence":0.5,"valid_from":"2026-01-01","created":"2026-01-01"}}"#
        )
    };

    // Duplicate node id.
    let doc = format!(
        r#"{{"schema":"{SCHEMA_ID}","nodes":[{a},{b}],"edges":[]}}"#,
        a = node("a", 0.5),
        b = node("a", 0.5)
    );
    let err = parse_view_document(&doc).expect_err("duplicate node id rejected");
    assert!(
        err.message.contains("duplicate node id a"),
        "unexpected message: {err}"
    );

    // Salience out of range.
    let doc = format!(
        r#"{{"schema":"{SCHEMA_ID}","nodes":[{}],"edges":[]}}"#,
        node("a", 1.5)
    );
    let err = parse_view_document(&doc).expect_err("salience out of range rejected");
    assert!(
        err.message.contains("salience 1.5 out of range"),
        "unexpected message: {err}"
    );

    // Unknown edge endpoint.
    let doc = format!(
        r#"{{"schema":"{SCHEMA_ID}","nodes":[{}],"edges":[{{"id":"e","from":"a","to":"ghost","rel":"r","weight":0.5,"valid_from":"2026-01-01"}}]}}"#,
        node("a", 0.5)
    );
    let err = parse_view_document(&doc).expect_err("unknown endpoint rejected");
    assert!(
        err.message.contains("unknown endpoint ghost"),
        "unexpected message: {err}"
    );
}

/// `LoadError` renders the reason (what the demo shows).
#[test]
fn load_error_displays_the_reason() {
    let err = LoadError::from(MemoryGraphModel::from_json_str("{").unwrap_err());
    assert!(err.to_string().contains("invalid memory graph"));
}