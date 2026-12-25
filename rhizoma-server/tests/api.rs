//! REST API behaviour over a temp store: memory write/read roundtrip, search,
//! context assembly, config, stats and system readouts.

mod common;

use common::{AGENT, CREATED_MS, Harness, episodic};
use rhizoma_domain::Scope;

#[test]
fn record_crud_roundtrip_appends_versions_and_reports_provenance() {
    let harness = Harness::admin();
    let record = episodic(
        "rec-1",
        "deployment runbook: blue-green rollback steps",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );

    let response = harness.admin_post("/api/records", &serde_json::to_string(&record).unwrap());
    assert_eq!(response.status, 201);
    let stored = response.json();
    assert_eq!(stored["id"], "rec-1");
    assert_eq!(
        stored["content"],
        "deployment runbook: blue-green rollback steps"
    );
    assert_eq!(
        stored["provenance"]["contributions"]
            .as_array()
            .map(Vec::len),
        Some(1),
        "a create appends the Create contribution"
    );
    assert_eq!(
        stored["provenance"]["contributions"][0]["operation"],
        "create"
    );

    let response = harness.get("/api/records/rec-1");
    assert_eq!(response.status, 200);
    assert_eq!(
        response.json()["content"],
        "deployment runbook: blue-green rollback steps"
    );

    let response = harness.get("/api/records/unknown-id");
    assert_eq!(response.status, 404);
    assert_eq!(response.error(), "unknown record: unknown-id");

    let mut updated = record.clone();
    updated.content = "deployment runbook v2: rollback verified".to_string();
    let response = harness.admin_post("/api/records", &serde_json::to_string(&updated).unwrap());
    assert_eq!(response.status, 200, "an existing id appends a new version");
    let stored = response.json();
    assert_eq!(
        stored["content"],
        "deployment runbook v2: rollback verified"
    );
    assert_eq!(
        stored["provenance"]["contributions"]
            .as_array()
            .map(Vec::len),
        Some(2)
    );
    assert_eq!(
        stored["provenance"]["contributions"][1]["operation"],
        "update"
    );

    let response = harness.get("/api/records/rec-1");
    assert_eq!(
        response.json()["content"],
        "deployment runbook v2: rollback verified"
    );
}

#[test]
fn record_write_validates_the_record_and_the_scope() {
    let harness = Harness::admin();

    // An empty content violates the canonical record invariant.
    let mut empty = episodic("rec-empty", "placeholder", AGENT, Scope::Global, CREATED_MS);
    empty.content = "   ".to_string();
    let response = harness.admin_post("/api/records", &serde_json::to_string(&empty).unwrap());
    assert_eq!(response.status, 400);
    assert!(!response.error().is_empty());

    // A private scope owned by another agent is denied to the local server agent.
    let foreign = episodic(
        "rec-foreign",
        "another agent's private memory",
        "intruder",
        Scope::Private(common::agent("intruder")),
        CREATED_MS,
    );
    let response = harness.admin_post("/api/records", &serde_json::to_string(&foreign).unwrap());
    assert_eq!(response.status, 403);
    assert!(response.error().contains("scope denied"));

    // A body that is not a canonical record is a 400.
    let response = harness.admin_post("/api/records", r#"{"id":"rec-2"}"#);
    assert_eq!(response.status, 400);
    assert!(response.error().contains("canonical memory record"));

    // Nothing was written by the refused requests.
    let response = harness.get("/api/records/rec-empty");
    assert_eq!(response.status, 404);
}

#[test]
fn search_returns_the_frozen_result_contract_in_hybrid_score_order() {
    let harness = Harness::admin();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook: blue-green rollback steps",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "rec-b",
        "deployment checklist and rollback rehearsal",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    harness.seed(&episodic(
        "rec-c",
        "gardening notes about tomatoes",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    ));

    let response = harness.get("/api/search?query=deployment&top_k=5");
    assert_eq!(response.status, 200);
    let payload = response.json();
    let results = payload["results"].as_array().expect("results array");
    assert!(
        !results.is_empty(),
        "the keyword floor finds the matching rows"
    );
    assert!(results.len() <= 5);
    assert!(results.iter().all(|hit| hit["id"] != "rec-c"));

    let frozen_keys = [
        "id",
        "title",
        "content",
        "keyword_score",
        "semantic_score",
        "rerank_score",
        "fusion_score",
        "hybrid_score",
        "provider",
        "tier",
    ];
    for hit in results {
        for key in frozen_keys {
            assert!(
                hit.get(key).is_some(),
                "frozen result key `{key}` missing: {hit}"
            );
        }
    }
    let scores: Vec<f64> = results
        .iter()
        .map(|hit| {
            hit["hybrid_score"]
                .as_f64()
                .expect("hybrid_score is a number")
        })
        .collect();
    assert!(
        scores.windows(2).all(|pair| pair[0] >= pair[1]),
        "hybrid_score is the only ordering key: {scores:?}"
    );

    assert!(payload["plan_trace"]["plan_id"].is_string());
    assert!(payload["plan_trace"]["rule_id"].is_string());
    assert!(payload["degraded_reasons"].is_array());
    assert_eq!(
        payload["explanations"].as_array().map(Vec::len),
        Some(results.len())
    );

    let response = harness.get("/api/search");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "missing query");

    let response = harness.get("/api/search?query=deployment&top_k=0");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "top_k must be within 1..100, got 0");

    let response = harness.get("/api/search?query=deployment&top_k=abc");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "top_k must be an integer, got 'abc'");
}

#[test]
fn context_post_assembles_a_budgeted_packet_from_the_retrieval_engine() {
    let harness = Harness::admin();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook: blue-green rollback steps",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.admin_post("/api/context", r#"{"query":"deployment","max_tokens":100}"#);
    assert_eq!(response.status, 200);
    let bundle = response.json();
    assert_eq!(bundle["query"], "deployment");
    assert_eq!(bundle["path"], "retrieval");
    assert_eq!(bundle["max_tokens"], 100);
    assert!(
        bundle["tokens_used"]
            .as_u64()
            .is_some_and(|used| used <= 100)
    );
    assert!(
        bundle["text"]
            .as_str()
            .is_some_and(|text| text.contains("deployment"))
    );
    let items = bundle["items"].as_array().expect("items array");
    assert!(!items.is_empty());
    let mut share_sum = 0_u64;
    for item in items {
        let tokens = item["tokens"]
            .as_u64()
            .expect("each item carries its token share");
        share_sum += tokens;
    }
    assert_eq!(
        share_sum,
        bundle["tokens_used"].as_u64().expect("tokens_used")
    );
    assert!(bundle["dropped"].is_array());
    assert!(
        bundle["disclosure"]
            .as_str()
            .is_some_and(|text| !text.is_empty())
    );

    let response = harness.admin_post("/api/context", r#"{"max_tokens":100}"#);
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "missing query");

    let response = harness.admin_post(
        "/api/context",
        r#"{"query":"deployment","max_tokens":"abc"}"#,
    );
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "max_tokens must be an integer, got 'abc'");

    let response = harness.admin_post(
        "/api/context",
        r#"{"query":"deployment","max_tokens":200001}"#,
    );
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "max_tokens must be within 0..200000, got 200001"
    );

    // A zero budget packs nothing and charges nothing.
    let response = harness.admin_post("/api/context", r#"{"query":"deployment","max_tokens":0}"#);
    assert_eq!(response.status, 200);
    let bundle = response.json();
    assert_eq!(bundle["items"].as_array().map(Vec::len), Some(0));
    assert_eq!(bundle["tokens_used"], 0);
}

#[test]
fn config_and_system_readouts_disclose_configuration_without_secrets() {
    let harness = Harness::admin();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let config = harness.get("/api/config");
    assert_eq!(config.status, 200);
    let payload = config.json();
    assert_eq!(payload["settings"]["local_only"], true);
    assert!(
        payload["settings"]["local_store_path"]
            .as_str()
            .is_some_and(|path| path.ends_with("store.sqlite3"))
    );
    for tool in [
        "smart_search",
        "find_related",
        "build_context",
        "prospective_due",
        "transactive_who_knows",
        "schema_derive",
    ] {
        assert!(
            payload["settings"]["tool_switches"].get(tool).is_some(),
            "tool switch `{tool}` is disclosed"
        );
    }
    assert_eq!(payload["admin"]["enabled"], true);
    assert_eq!(
        payload["admin"]["api_write_routes"],
        serde_json::json!(["/api/records", "/api/context"])
    );
    assert_eq!(payload["server"]["bind"], "loopback only");
    assert_eq!(payload["server"]["network"], "none");
    assert!(
        payload["credentials"]
            .as_str()
            .is_some_and(|text| text.contains("never printed"))
    );
    assert!(!payload.to_string().contains(harness.token()));

    let system = harness.get("/api/system");
    assert_eq!(system.status, 200);
    let payload = system.json();
    assert_eq!(payload["store"]["rows"], 1);
    assert_eq!(payload["tables"]["available"], false);
    assert!(
        payload["tables"]["reason"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty())
    );
    assert_eq!(payload["recovery"]["bundles"], 0);
    assert_eq!(payload["server"]["read_only"], false);
    assert_eq!(payload["admin"]["enabled"], true);
    assert!(
        payload["admin"]["mutation_routes"]
            .as_array()
            .is_some_and(|routes| routes.len() == 2)
    );
}

#[test]
fn stats_reports_the_real_store_shape_and_redacting_observability() {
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

    let response = harness.get("/api/stats");
    assert_eq!(response.status, 200);
    let stats = response.json();
    assert_eq!(stats["present"], true);
    assert_eq!(stats["schema_version"], 1);
    assert_eq!(stats["rows"], 2);
    assert_eq!(stats["vector_rows"], 0);
    assert_eq!(stats["kinds"]["episodic"], 2);
    assert_eq!(stats["status"]["active"], 2);
    assert!(stats["size_bytes"].as_u64().is_some_and(|bytes| bytes > 0));
    assert!(
        stats["path"]
            .as_str()
            .is_some_and(|path| path.ends_with("store.sqlite3"))
    );
    assert!(
        stats["content_fingerprint"]
            .as_u64()
            .is_some_and(|value| value > 0)
    );
    assert_eq!(stats["observability"]["local_only"], true);
    assert_eq!(stats["observability"]["export_enabled"], false);
    assert!(stats["journal_mode"].is_string());

    // The read-only default system readout advertises the GET-only surface.
    let system = harness.get("/api/system").json();
    assert_eq!(system["server"]["read_only"], true);
    assert_eq!(system["server"]["methods"], serde_json::json!(["GET"]));
    assert_eq!(system["admin"]["enabled"], false);
}
