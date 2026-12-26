//! Behavior tests for the feature-independent view-document parser
//! (`rhizoma_view::parse_view_document`), the parse half of the Studio
//! live bridge. No network, no window: pure validation through the
//! public API, with the model's existing schema and validation
//! semantics (`rhizoma-view/1`, legacy `jai-memory-view/1` accepted).

use rhizoma_view::{
    LEGACY_SCHEMA_ID, LoadError, MemoryGraphModel, SCHEMA_ID, is_loopback_url, parse_view_document,
    validate_source_flags,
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

/// `--url` and `--fixture` are mutually exclusive (the demo's usage error,
/// exit 2 — never a silent precedence); either alone, or neither, is fine.
#[test]
fn validate_source_flags_rejects_url_and_fixture_together() {
    let err = validate_source_flags(
        Some("http://127.0.0.1:1/api/export/view"),
        Some("graph.json"),
    )
    .expect_err("both sources named is a usage error");
    assert!(
        err.message.contains("mutually exclusive"),
        "unexpected message: {err}"
    );
    assert!(validate_source_flags(Some("http://127.0.0.1:1/x"), None).is_ok());
    assert!(validate_source_flags(None, Some("graph.json")).is_ok());
    assert!(validate_source_flags(None, None).is_ok());
}

/// Loopback detection for the plain-HTTP warning: `localhost`, `127.0.0.0/8`
/// and `::1` are loopback; a remote host, another scheme, or an
/// unparseable authority is not.
#[test]
fn is_loopback_url_pins_the_documented_endpoints() {
    for url in [
        "http://127.0.0.1:8080/api/export/view",
        "http://127.1.2.3/x",
        "http://localhost/x",
        "http://LOCALHOST:80/x",
        "http://[::1]:80/x",
    ] {
        assert!(is_loopback_url(url), "expected loopback: {url}");
    }
    for url in [
        "http://10.0.0.5/x",
        "http://example.com",
        "http://128.0.0.1/x",
        "https://127.0.0.1/x",
        "ftp://127.0.0.1/x",
        "http:///x",
        "not a url",
        "",
    ] {
        assert!(!is_loopback_url(url), "expected non-loopback: {url}");
    }
}
/// P8: strict loopback parse — a hostname that merely starts with `127.`
/// (a lookalike such as `127.0.0.1.evil.com`) is not loopback.
#[test]
fn is_loopback_url_rejects_hostname_lookalikes() {
    for url in [
        "http://127.0.0.1.evil.com/x",
        "http://127.0.0.1.evil.com:8080/api/export/view",
        "http://127.11.0.1.example.org/",
        "http://user:pass@127.0.0.1.evil.com/",
    ] {
        assert!(!is_loopback_url(url), "expected non-loopback: {url}");
    }
}

/// P8 preserve: the strict parse keeps every documented loopback form
/// (`localhost` case-insensitive, IPv4 127.0.0.0/8, IPv6 `::1`) and the
/// authority parsing rules (userinfo, port, bracketed literals).
#[test]
fn is_loopback_url_strict_parse_keeps_documented_loopback_forms() {
    for url in [
        "http://127.0.0.1:8080/x",
        "http://127.255.255.255/x",
        "http://127.1.2.3/x",
        "http://localhost/x",
        "http://LOCALHOST:80/x",
        "http://[::1]:80/x",
        "http://[0:0:0:0:0:0:0:1]/x",
        "http://user:pass@127.0.0.1/x",
    ] {
        assert!(is_loopback_url(url), "expected loopback: {url}");
    }
    for url in [
        "http://127.0.0.1.evil.com/x",
        "http://0.0.0.0/x",
        "http://[::ffff:127.0.0.1]/x",
        "http://127.0.0.1./x",
    ] {
        assert!(!is_loopback_url(url), "expected non-loopback: {url}");
    }
}
