//! Security guards of the loopback server: Host/Origin gate, read-only default,
//! per-session admin token, allowlist, bounded bodies, the honest FASE 4 Gaia
//! refusals, token secrecy and redacting observability.

mod common;

use std::net::TcpStream;

use common::{ADMIN_TOKEN, AGENT, CREATED_MS, Harness, episodic};
use rhizoma_domain::{RecordQuery, Scope};
use rhizoma_server::{
    ADMIN_TOKEN_HEADER, GAIA_UNAVAILABLE_ADMIN_ERROR, LOOPBACK_CLIENT_ERROR, MAX_ADMIN_BODY_BYTES,
    READ_ONLY_REFUSAL_MESSAGE, Server, ServerConfig, ServerError, validate_host,
};

fn stored_rows(harness: &Harness) -> usize {
    harness
        .state
        .store()
        .list(&RecordQuery::default())
        .expect("store lists")
        .len()
}

#[test]
fn loopback_host_and_origin_gate_refuses_non_loopback_requests() {
    let harness = Harness::read_only();

    let response = harness.request_full("GET", "/api/stats", &[("Host", "evil.example.com")], "");
    assert_eq!(response.status, 403);
    assert_eq!(response.error(), LOOPBACK_CLIENT_ERROR);

    let response = harness.request_full(
        "GET",
        "/api/stats",
        &[("Origin", "http://evil.example.com")],
        "",
    );
    assert_eq!(response.status, 403);
    assert_eq!(response.error(), LOOPBACK_CLIENT_ERROR);

    let response = harness.request_full("GET", "/api/stats", &[("Host", "127.0.0.2")], "");
    assert_eq!(
        response.status, 403,
        "127.0.0.2 is outside the closed loopback list"
    );

    // A request without any Host header is refused too (DNS-rebinding defence).
    let response = harness.send_raw("GET /api/stats HTTP/1.1\r\nConnection: close\r\n\r\n");
    assert_eq!(response.status, 403);
    assert_eq!(response.error(), LOOPBACK_CLIENT_ERROR);
}

#[test]
fn loopback_host_with_port_and_loopback_origin_are_accepted() {
    let harness = Harness::read_only();

    for host in ["localhost:8765", "127.0.0.1:1", "[::1]:9999", "localhost"] {
        let response = harness.request_full("GET", "/api/stats", &[("Host", host)], "");
        assert_eq!(response.status, 200, "host {host}");
    }
    for origin in [
        "http://127.0.0.1:8765",
        "https://localhost",
        "http://[::1]:1",
    ] {
        let response = harness.request_full(
            "GET",
            "/api/stats",
            &[("Host", "127.0.0.1"), ("Origin", origin)],
            "",
        );
        assert_eq!(response.status, 200, "origin {origin}");
    }
    let response = harness.request_full(
        "GET",
        "/api/stats",
        &[("Host", "localhost:8765"), ("Origin", "ftp://localhost")],
        "",
    );
    assert_eq!(response.status, 403, "only http/https origins are accepted");
}

#[test]
fn read_only_default_refuses_every_write_method_before_routing() {
    let harness = Harness::read_only();
    let record = serde_json::json!({
        "id": "ep-1",
        "content": "deployment notes",
    })
    .to_string();

    // POST is refused everywhere, even with the admin token header present.
    for path in [
        "/api/records",
        "/api/context",
        "/api/admin/gaia/apply",
        "/api/admin/gaia/restore",
        "/api/episodes",
        "/api/stats",
        "/api/nope",
        "/",
    ] {
        let response = harness.request_full("POST", path, &[], &record);
        assert_eq!(response.status, 405, "POST {path}");
        assert_eq!(response.error(), READ_ONLY_REFUSAL_MESSAGE);
        assert_eq!(response.header("allow"), Some("GET"));
    }

    for method in ["PUT", "DELETE", "PATCH", "OPTIONS"] {
        for path in ["/", "/api/stats", "/api/records", "/api/nope"] {
            let response = harness.request_full(method, path, &[], "");
            assert_eq!(response.status, 405, "{method} {path}");
            assert_eq!(response.error(), READ_ONLY_REFUSAL_MESSAGE);
        }
    }

    assert_eq!(
        stored_rows(&harness),
        0,
        "no refused write reached the store"
    );
}

#[test]
fn admin_mode_requires_the_per_session_token() {
    let harness = Harness::admin();
    assert_eq!(harness.token(), ADMIN_TOKEN);

    let body = serde_json::json!({ "id": "ep-1" }).to_string();

    // Missing token: refused with the audited message.
    let response = harness.request_full("POST", "/api/records", &[], &body);
    assert_eq!(response.status, 403);
    assert_eq!(
        response.error(),
        format!("admin mode requires the per-session token in the {ADMIN_TOKEN_HEADER} header")
    );

    // Wrong token: refused the same way.
    let response = harness.request_full(
        "POST",
        "/api/records",
        &[(ADMIN_TOKEN_HEADER, "wrong-token")],
        &body,
    );
    assert_eq!(response.status, 403);
    assert!(response.error().contains(ADMIN_TOKEN_HEADER));

    assert_eq!(
        stored_rows(&harness),
        0,
        "refused writes never touch the store"
    );
}

#[test]
fn admin_mode_allowlist_refuses_other_routes_and_other_methods() {
    let harness = Harness::admin();
    let headers = [(ADMIN_TOKEN_HEADER, harness.token())];

    // A valid token on a route outside the allowlist is refused, allowlist named.
    let response = harness.request_full("POST", "/api/episodes", &headers, "{}");
    assert_eq!(response.status, 403);
    assert!(
        response
            .error()
            .contains("not an allowlisted admin mutation")
    );
    assert!(response.error().contains("/api/admin/gaia/apply"));
    assert!(response.error().contains("/api/admin/gaia/restore"));

    // PUT, DELETE and PATCH stay refused even with a valid token.
    for method in ["PUT", "DELETE", "PATCH"] {
        let response = harness.request_full(method, "/api/records", &headers, "");
        assert_eq!(response.status, 405, "{method} with valid token");
        assert_eq!(response.error(), READ_ONLY_REFUSAL_MESSAGE);
    }
}

#[test]
fn admin_gaia_mutations_report_unavailable_in_fase4() {
    let harness = Harness::admin();
    let before = stored_rows(&harness);

    for (path, body) in [
        ("/api/admin/gaia/apply", r#"{"op":"cure"}"#),
        ("/api/admin/gaia/restore", r#"{"keys":["ep-1"]}"#),
    ] {
        let response = harness.admin_post(path, body);
        assert_eq!(response.status, 503, "{path}");
        assert_eq!(response.error(), GAIA_UNAVAILABLE_ADMIN_ERROR);
    }

    assert_eq!(stored_rows(&harness), before, "the store is unchanged");
}

#[test]
fn admin_gaia_preview_validates_op_and_reports_unavailable() {
    let harness = Harness::read_only();

    let response = harness.get("/api/admin/gaia/preview");
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "op must be one of cure, reorder, purge, got ''"
    );

    let response = harness.get("/api/admin/gaia/preview?op=nope");
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "op must be one of cure, reorder, purge, got 'nope'"
    );

    let response = harness.get("/api/admin/gaia/preview?op=cure");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["available"], false);
    assert_eq!(payload["op"], "cure");
    assert_eq!(payload["preview"], true);
    assert_eq!(payload["store_mutated"], false);
    assert!(
        payload["reason"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty())
    );
}

#[test]
fn bounded_request_body_is_refused_before_handling() {
    let harness = Harness::admin();
    let host = harness.addr();
    let token = harness.token();

    // An over-cap Content-Length is refused without reading any body.
    let header = format!(
        "POST /api/records HTTP/1.1\r\nHost: {host}\r\n{ADMIN_TOKEN_HEADER}: {token}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        MAX_ADMIN_BODY_BYTES + 1
    );
    let response = harness.send_head_only(&header);
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        format!(
            "admin request body must be within 0..{MAX_ADMIN_BODY_BYTES} bytes, got {}",
            MAX_ADMIN_BODY_BYTES + 1
        )
    );

    // A non-integer Content-Length is refused too.
    let header = format!(
        "POST /api/records HTTP/1.1\r\nHost: {host}\r\n{ADMIN_TOKEN_HEADER}: {token}\r\nContent-Length: lots\r\nConnection: close\r\n\r\n"
    );
    let response = harness.send_head_only(&header);
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "admin request Content-Length must be an integer"
    );

    // Invalid JSON body.
    let response = harness.admin_post("/api/records", "not json");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "admin request body must be valid JSON");

    // A JSON value that is not an object.
    let response = harness.admin_post("/api/records", "[1, 2]");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "admin request body must be a JSON object");

    // An oversized header block is refused with a bounded 400.
    let padding = "a".repeat(48 * 1024);
    let raw = format!("GET /api/stats HTTP/1.1\r\nHost: {host}\r\nX-Pad: {padding}\r\n\r\n");
    let response = harness.send_raw(&raw);
    assert_eq!(response.status, 400);
    assert!(!response.error().is_empty());

    assert_eq!(stored_rows(&harness), 0);
}

#[test]
fn unknown_route_and_bad_query_params_are_json_errors() {
    let harness = Harness::read_only();

    let response = harness.get("/api/nope");
    assert_eq!(response.status, 404);
    assert_eq!(response.error(), "no route: /api/nope");

    let response = harness.get("/api/context");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "missing query");

    let response = harness.get("/api/episodes?limit=abc");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "limit must be an integer, got 'abc'");

    let response = harness.get("/api/episodes?limit=0");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "limit must be within 1..500, got 0");

    let response = harness.get("/api/episodes?offset=1000001");
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "offset must be within 0..1000000, got 1000001"
    );

    let over_long = "q".repeat(257);
    let response = harness.get(&format!("/api/episodes?q={over_long}"));
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "q is limited to 256 characters");

    let response = harness.get("/api/gaia/trace?limit=0");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "limit must be within 1..200, got 0");

    let response = harness.get("/api/gaia/comparison");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "missing key");

    let over_long_key = "k".repeat(257);
    let response = harness.get(&format!("/api/gaia/comparison?key={over_long_key}"));
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "key is limited to 256 characters");
}

#[test]
fn admin_token_never_leaks_in_get_responses() {
    let harness = Harness::admin();
    let token = harness.token().to_string();

    for path in [
        "/",
        "/api/system",
        "/api/config",
        "/api/stats",
        "/api/graph",
        "/api/episodes",
        "/api/timeline",
        "/api/contradictions",
        "/api/backups",
        "/api/agent-network",
        "/api/gaia/status",
        "/api/gaia/review",
        "/api/gaia/quarantine",
        "/api/gaia/trace",
        "/api/gaia/decisions",
        "/api/gaia/comparison?key=ep-1",
        "/api/retrieval-explain?query=deployment",
        "/api/export/view",
        "/api/admin/gaia/preview?op=cure",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        assert!(
            !response.body.contains(&token),
            "the admin token leaked through {path}"
        );
        assert!(
            !response.body.contains("RHIZOMA_"),
            "env names leaked through {path}"
        );
    }

    let system = harness.get("/api/system").json();
    assert_eq!(system["admin"]["enabled"], true);
    assert_eq!(system["admin"]["token_header"], ADMIN_TOKEN_HEADER);
    assert!(
        system["admin"]["mutation_routes"]
            .as_array()
            .is_some_and(|routes| routes.iter().any(|route| route == "/api/admin/gaia/apply"))
    );
    assert_eq!(system["server"]["read_only"], false);
    assert_eq!(
        system["server"]["methods"],
        serde_json::json!(["GET", "POST"])
    );

    let config = harness.get("/api/config").json();
    assert_eq!(config["admin"]["enabled"], true);
    assert!(!config.to_string().contains(&token));
}

#[test]
fn observability_events_are_redacted_by_construction() {
    let harness = Harness::admin();
    let secret = "sk-testsecretvalue123456";

    // A secret-shaped path segment is redacted in the recorded event.
    let response = harness.get(&format!("/api/provenance/{secret}"));
    assert_eq!(response.status, 200);

    // A query string is never recorded at all.
    let response = harness.get("/api/provenance/ep-1?api_key=SUPERSECRETQUERYVALUE");
    assert_eq!(response.status, 200);

    // An admin request carries the token in a header; the token is never recorded.
    let response = harness.admin_post("/api/records", r#"{"bad": true}"#);
    assert_eq!(response.status, 400);

    let events = harness.sink.events();
    assert!(
        !events.is_empty(),
        "requests are recorded through the observer"
    );

    let token = harness.token().to_string();
    let mut saw_redacted_path = false;
    for event in &events {
        let rendered = serde_json::to_string(event).expect("event serializes");
        assert!(
            !rendered.contains(secret),
            "secret leaked into an event: {rendered}"
        );
        assert!(
            !rendered.contains("SUPERSECRETQUERYVALUE"),
            "query string leaked into an event: {rendered}"
        );
        assert!(
            !rendered.contains(&token),
            "admin token leaked into an event"
        );
        let path = event.fields().get("path").map(String::as_str).unwrap_or("");
        if path.contains("[REDACTED]") {
            saw_redacted_path = true;
        }
        assert!(!path.contains("api_key"), "query strings are not recorded");
        assert!(event.fields().contains_key("method"));
        assert!(event.fields().contains_key("status"));
    }
    assert!(
        saw_redacted_path,
        "the secret-shaped path was redacted, not dropped"
    );
}

#[test]
fn non_loopback_bind_is_refused_before_any_socket() {
    assert!(validate_host("127.0.0.1").is_ok());
    assert!(validate_host("localhost").is_ok());
    assert!(validate_host("::1").is_ok());

    let error = validate_host("0.0.0.0").expect_err("0.0.0.0 is not loopback");
    assert!(matches!(error, ServerError::NonLoopbackHost { .. }));
    assert!(error.to_string().contains("loopback"));

    let dir = tempfile::tempdir().expect("temp dir");
    let config = ServerConfig::new(dir.path().join("store.sqlite3"))
        .with_host("0.0.0.0")
        .with_port(0);
    let state = rhizoma_server::AppState::open(&config).expect("state opens");
    let result = Server::bind(config, state);
    assert!(matches!(result, Err(ServerError::NonLoopbackHost { .. })));
}

#[test]
fn server_shuts_down_cleanly() {
    let mut harness = Harness::read_only();
    let addr = harness.addr();
    let response = harness.get("/api/stats");
    assert_eq!(response.status, 200);

    harness.server.shutdown();
    assert!(
        TcpStream::connect(addr).is_err(),
        "the listener is closed after shutdown"
    );
}

#[test]
fn admin_token_generation_produces_distinct_url_safe_tokens() {
    let first = rhizoma_server::new_admin_token();
    let second = rhizoma_server::new_admin_token();
    assert!(!first.is_empty());
    assert_ne!(first, second, "each session gets a fresh token");
    assert!(
        first
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_'),
        "token is URL-safe"
    );
    assert!(first.len() >= 32, "token carries 256 bits of entropy");
}
#[test]
fn read_only_default_refuses_writes_on_new_observability_and_v1_routes() {
    let harness = Harness::read_only();

    for path in [
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace",
        "/v1/export/view",
    ] {
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            let response = harness.request_full(method, path, &[], "{}");
            assert_eq!(response.status, 405, "{method} {path}");
            assert_eq!(response.error(), READ_ONLY_REFUSAL_MESSAGE);
            assert_eq!(response.header("allow"), Some("GET"));
        }
    }
    assert_eq!(
        stored_rows(&harness),
        0,
        "no refused write reached the store"
    );
}

#[test]
fn non_loopback_host_and_origin_are_refused_on_new_observability_routes() {
    let harness = Harness::read_only();

    for path in [
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace?query=deployment",
        "/v1/export/view",
    ] {
        let response = harness.request_full("GET", path, &[("Host", "evil.example.com")], "");
        assert_eq!(response.status, 403, "Host refusal for {path}");
        assert_eq!(response.error(), LOOPBACK_CLIENT_ERROR);

        let response = harness.request_full(
            "GET",
            path,
            &[("Host", "127.0.0.1"), ("Origin", "http://evil.example.com")],
            "",
        );
        assert_eq!(response.status, 403, "Origin refusal for {path}");
        assert_eq!(response.error(), LOOPBACK_CLIENT_ERROR);
    }
}

#[test]
fn admin_token_never_leaks_through_new_observability_routes() {
    let harness = Harness::admin();
    let token = harness.token().to_string();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    for path in [
        "/",
        "/api/system",
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace?query=deployment",
        "/v1/export/view",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        assert!(
            !response.body.contains(&token),
            "the admin token leaked through {path}"
        );
        assert!(
            !response.body.contains("RHIZOMA_"),
            "env names leaked through {path}"
        );
    }
}

#[test]
fn admin_mode_refuses_a_bad_token_on_new_routes_before_the_allowlist() {
    let harness = Harness::admin();
    let before = stored_rows(&harness);

    for path in ["/api/metrics", "/api/doctor", "/api/retrieval-trace"] {
        let response = harness.request_full("POST", path, &[], "{}");
        assert_eq!(response.status, 403, "POST {path} without token");
        assert_eq!(
            response.error(),
            format!("admin mode requires the per-session token in the {ADMIN_TOKEN_HEADER} header")
        );

        let response =
            harness.request_full("POST", path, &[(ADMIN_TOKEN_HEADER, "wrong-token")], "{}");
        assert_eq!(response.status, 403, "POST {path} with a bad token");
        assert_eq!(
            response.error(),
            format!("admin mode requires the per-session token in the {ADMIN_TOKEN_HEADER} header")
        );
    }
    assert_eq!(
        stored_rows(&harness),
        before,
        "refused writes never touch the store"
    );
}

#[test]
fn admin_allowlist_refuses_new_observability_routes_even_with_a_valid_token() {
    let harness = Harness::admin();
    let headers = [(ADMIN_TOKEN_HEADER, harness.token())];

    for path in [
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace",
        "/v1/export/view",
    ] {
        let response = harness.request_full("POST", path, &headers, "{}");
        assert_eq!(response.status, 403, "POST {path}");
        let error = response.error();
        assert!(
            error.contains("not an allowlisted admin mutation"),
            "{path}: {error}"
        );
        assert!(error.contains("/api/admin/gaia/apply"));
        assert!(error.contains("/api/admin/gaia/restore"));
    }

    for method in ["PUT", "DELETE", "PATCH"] {
        for path in ["/api/metrics", "/api/doctor", "/v1/export/view"] {
            let response = harness.request_full(method, path, &headers, "");
            assert_eq!(response.status, 405, "{method} {path}");
            assert_eq!(response.error(), READ_ONLY_REFUSAL_MESSAGE);
        }
    }
}

#[test]
fn new_observability_routes_are_recorded_redacted_without_query_or_content() {
    let harness = Harness::read_only();
    let content = "sk-live-SECRETRECORDCONTENT1234567890";
    harness.seed(&episodic(
        "rec-secret",
        content,
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    for path in [
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace?query=SUPERSECRETQUERYVALUE",
        "/v1/export/view",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
    }

    let events = harness.sink.events();
    assert!(
        !events.is_empty(),
        "requests are recorded through the observer"
    );
    let mut saw_paths: Vec<String> = Vec::new();
    for event in &events {
        let rendered = serde_json::to_string(event).expect("event serializes");
        assert!(
            !rendered.contains("SUPERSECRETQUERYVALUE"),
            "query leaked: {rendered}"
        );
        assert!(
            !rendered.contains(content),
            "record content leaked: {rendered}"
        );
        assert!(
            !rendered.contains("SECRETRECORDCONTENT"),
            "content fragment leaked: {rendered}"
        );
        let path = event.fields().get("path").map(String::as_str).unwrap_or("");
        assert!(
            !path.contains('?'),
            "query strings are never recorded: {path}"
        );
        saw_paths.push(path.to_string());
        assert!(event.fields().contains_key("method"));
        assert!(event.fields().contains_key("status"));
    }
    for path in [
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace",
        "/v1/export/view",
    ] {
        assert!(
            saw_paths.iter().any(|seen| seen == path),
            "the request to {path} is recorded: {saw_paths:?}"
        );
    }
}

#[test]
fn metrics_and_doctor_exports_never_record_the_request_query_or_content() {
    let harness = Harness::admin();
    harness.seed(&episodic(
        "rec-a",
        "ADMIN-CONTENT-NEVER-IN-DIAGNOSTICS-1234567890",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    let token = harness.token().to_string();

    let explain = harness.get("/api/retrieval-explain?query=SECRETOPERATORQUERY");
    assert_eq!(explain.status, 200);
    let trace = harness.get("/api/retrieval-trace?query=SECRETOPERATORQUERY");
    assert_eq!(trace.status, 200);
    let metrics = harness.get("/api/metrics");
    assert_eq!(metrics.status, 200);
    let doctor = harness.get("/api/doctor");
    assert_eq!(doctor.status, 200);

    for body in [&metrics.body, &doctor.body] {
        assert!(!body.contains("ADMIN-CONTENT-NEVER-IN-DIAGNOSTICS-1234567890"));
        assert!(!body.contains("SECRETOPERATORQUERY"));
        assert!(!body.contains(&token));
    }
    let trace_body = &trace.body;
    assert!(!trace_body.contains("ADMIN-CONTENT-NEVER-IN-DIAGNOSTICS-1234567890"));
    assert!(!trace_body.contains("SECRETOPERATORQUERY"));
    assert!(!trace_body.contains(&token));
}
