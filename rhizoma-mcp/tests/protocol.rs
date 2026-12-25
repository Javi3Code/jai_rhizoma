//! Transport contract tests: the MCP initialize handshake, the frozen
//! tools/list (six names and their exact schemas), the capability switches,
//! the JSON-RPC error codes, the bounded line reader and the stdout hygiene.

mod common;

use std::io::Cursor;

use common::{Harness, MapEnv, MemoryFs, default_settings};
use rhizoma_domain::config::{ConfigError, resolve_settings};
use rhizoma_mcp::{MAX_LINE_BYTES, TOOL_ORDER};
use serde_json::{Value, json};

/// The audited six descriptors, frozen head for head from the Python
/// `tools/mcp/rhizoma_mcp.py` `TOOLS` table (declaration order, exact
/// descriptions, exact `inputSchema` objects).
const FROZEN_TOOLS_JSON: &str = r##"[{"name":"smart_search","description":"Re-rank memory results by meaning (embeddings, rerank, calibrated fusion). Use it after mem_search on a broad or ambiguous topic, or when mem_search returned too many plausible hits and you need the best few. Its first stage is keyword LIKE over terms of 3+ chars, max 8 terms, no stemming or synonyms: pass 3-8 distinctive terms, not a sentence. Omit keyword_results to let it read Engram's candidate pool read-only, unless that is disabled in settings.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"top_k":{"type":"integer","default":10},"keyword_results":{"type":"array","items":{"type":"object"}},"scope":{"type":"object"}},"required":["query"]}},{"name":"find_related","description":"Find memories semantically related to one observation. With a semantic provider available, give it obs_id and it resolves the observation and its candidate pool from Engram itself; pass content or corpus to supply your own instead. It returns an empty list when it has nothing to compare against — no semantic provider, an unknown observation, no candidates, or a failed Engram read or provider call — so an empty result is not proof that nothing related exists.","inputSchema":{"type":"object","properties":{"obs_id":{"type":"integer"},"content":{"type":"string"},"corpus":{"type":"array","items":{"type":"object"}},"top_k":{"type":"integer","default":5},"scope":{"type":"object"}},"required":["obs_id"]}},{"name":"build_context","description":"Assemble the definitive token-budgeted context for one prompt from ranked memories. It runs the same retrieval as smart_search — embeddings, rerank, calibrated fusion, optional scope filter — and packs the results into a strict max_tokens budget, ordered by relevance, trust and recency, deduplicated by id and content. It returns the bundle text, the included items, the dropped ones and the token counts. Use it when a prompt needs one packed context instead of a ranked list.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"max_tokens":{"type":"integer"},"top_k":{"type":"integer"},"scope":{"type":"object"}},"required":["query","max_tokens"]}},{"name":"prospective_due","description":"Read-only query over prospective intentions, the memory-OS time and event surfaces. Pass intentions as JSON objects in the shipped Intention shape (id, content, trigger_kind 'at' or 'event', due_at for 'at' triggers, event for 'event' triggers, optional status, scope, created_at, completed_at) and now as a timezone-aware ISO-8601 instant: the clock is injected, never read from the system. It returns the ids due at now (inclusive boundary), the ids triggered by event when one is given, and the pending and upcoming sets, in the module's documented total order. Pure and deterministic: no writes, no network, no environment; a validation problem comes back as an error field, never a crash.","inputSchema":{"type":"object","properties":{"intentions":{"type":"array","items":{"type":"object"}},"now":{"type":"string"},"event":{"type":"string"}},"required":["intentions","now"]}},{"name":"transactive_who_knows","description":"Read-only who-knows-what query over memory records the caller already curated. Pass records in the shipped KnowsRecord shape (id, owner, scope_kind 'agent', 'project' or 'user', topics, tags, title, content, optional salience) and a query; it builds the transactive index and ranks owners by the documented evidence — topic exact match, tag exact match, overlapping keyword tokens — with an optional scope_kind narrow and limit. The index is a function of the data, never of the insertion order: pure, deterministic, stdlib-only. It never authorises anything across scopes — authorisation stays the caller's own scope filter.","inputSchema":{"type":"object","properties":{"records":{"type":"array","items":{"type":"object"}},"query":{"type":"string"},"scope_kind":{"type":"string","enum":["agent","project","user"]},"limit":{"type":"integer"}},"required":["records","query"]}},{"name":"schema_derive","description":"Deterministic episode-to-schema gist extraction from the memory-OS schema surface. Pass episodes as JSON objects with id, title, content and optional tags; episodes are grouped by tag slug, groups below min_support (default 2) are skipped, and each surviving group yields one gist record (id, topic, gist, source_ids, tags, token_count, gist_coverage). Pure curation over explicit structured fields — no model, no network, no writes — and the result order is a documented total order, so two runs cannot disagree.","inputSchema":{"type":"object","properties":{"episodes":{"type":"array","items":{"type":"object"}},"min_support":{"type":"integer"},"max_gist_tokens":{"type":"integer"}},"required":["episodes"]}}]"##;

fn frozen_tools() -> Value {
    serde_json::from_str(FROZEN_TOOLS_JSON).expect("the frozen table is JSON")
}

fn listed_names(response: &Value) -> Vec<String> {
    response["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .map(|tool| {
            tool["name"]
                .as_str()
                .expect("every tool has a name")
                .to_string()
        })
        .collect()
}

// --- initialize ----------------------------------------------------------------

#[test]
fn initialize_handshake_negotiates_the_requested_protocol_version() {
    let harness = Harness::plain();
    let response = harness
        .request(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }))
        .expect("initialize answers");
    assert_eq!(response["jsonrpc"], "2.0");
    assert_eq!(response["id"], 1);
    assert_eq!(response["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(response["result"]["capabilities"], json!({"tools": {}}));
    assert_eq!(
        response["result"]["serverInfo"],
        json!({"name": "rhizoma-mcp", "version": "1.0.0"})
    );

    // Without a requested version the shipped default is echoed.
    let bare = harness
        .request(json!({"jsonrpc": "2.0", "id": 2, "method": "initialize"}))
        .expect("initialize answers");
    assert_eq!(bare["result"]["protocolVersion"], "2025-06-18");
}

#[test]
fn the_initialized_notification_produces_no_response() {
    let harness = Harness::plain();
    harness.initialize();
    assert!(
        harness
            .request(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .is_none()
    );
    // Blank input lines answer nothing either.
    assert!(harness.raw("").is_none());
    assert!(harness.raw("   ").is_none());
}

// --- tools/list: the six frozen names and exact schemas ------------------------

#[test]
fn tools_list_publishes_the_six_frozen_tools_first_and_the_additive_multi_agent_tools_after() {
    let harness = Harness::plain();
    harness.initialize();
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
        .expect("tools/list answers");
    let names = listed_names(&response);
    assert_eq!(
        &names[..6],
        &[
            "smart_search",
            "find_related",
            "build_context",
            "prospective_due",
            "transactive_who_knows",
            "schema_derive",
        ],
        "the six frozen tools stay exactly first, in order"
    );
    assert_eq!(TOOL_ORDER.len(), 6);
    assert_eq!(&names[..6], &TOOL_ORDER, "the six frozen tools stay first");
    assert_eq!(
        &names[6..],
        &[
            "agent_memory_list",
            "agent_memory_read",
            "agent_share_grant"
        ],
        "the additive multi-agent tools follow the frozen six"
    );
}

#[test]
fn the_published_descriptors_match_the_frozen_schemas_exactly() {
    let harness = Harness::plain();
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}))
        .expect("tools/list answers");
    let published = response["result"]["tools"].as_array().expect("array");
    assert_eq!(
        &published[..6],
        frozen_tools().as_array().expect("frozen array").as_slice(),
        "the six frozen descriptors stay byte-identical and first"
    );
    assert_eq!(
        &published[6..],
        rhizoma_mcp::multi_agent_descriptors(),
        "the additive multi-agent descriptors are appended verbatim"
    );
    // The freeze covers the required lists too, spelled out here so a schema
    // drift cannot hide behind an identical table.
    let tools = &published[..6];
    let required: Vec<&str> = tools
        .iter()
        .map(|tool| {
            tool["inputSchema"]["required"]
                .as_array()
                .expect("required array")
                .first()
                .and_then(Value::as_str)
                .expect("first required")
        })
        .collect();
    assert_eq!(
        required,
        [
            "query",
            "obs_id",
            "query",
            "intentions",
            "records",
            "episodes"
        ]
    );
}

// --- capability switches --------------------------------------------------------

#[test]
fn a_disabled_tool_is_neither_listed_nor_callable() {
    let harness = Harness::with_workspace_file(
        &MapEnv::new(),
        r#"{"enableSmartSearch": false, "enableProspectiveDue": false}"#,
    );
    harness.initialize();
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 5, "method": "tools/list"}))
        .expect("tools/list answers");
    assert_eq!(
        listed_names(&response),
        [
            "find_related",
            "build_context",
            "transactive_who_knows",
            "schema_derive",
            "agent_memory_list",
            "agent_memory_read",
            "agent_share_grant"
        ]
    );

    let refused = harness.call(6, "smart_search", json!({"query": "deploy"}));
    let (code, message) = harness.rpc_error(&refused);
    assert_eq!(code, -32603);
    assert_eq!(
        message,
        "Tool 'smart_search' is disabled. Set RHIZOMA_ENABLE_SMART_SEARCH=true in the \
environment, or \"enableSmartSearch\": true in the plugin settings file, to load it."
    );

    let refused = harness.call(
        7,
        "prospective_due",
        json!({"intentions": [], "now": "2026-01-15T12:00:00+00:00"}),
    );
    let (code, message) = harness.rpc_error(&refused);
    assert_eq!(code, -32603);
    assert_eq!(
        message,
        "Tool 'prospective_due' is disabled. Set RHIZOMA_ENABLE_PROSPECTIVE_DUE=true in the \
environment, or \"enableProspectiveDue\": true in the plugin settings file, to load it."
    );
}

#[test]
fn the_rhizoma_switch_is_the_head_and_the_legacy_spelling_still_works() {
    let file = r#"{"enableSmartSearch": false, "enableFindRelated": false}"#;
    // The Rhizoma head restores smart_search; the legacy spelling restores
    // find_related; neither restores the other.
    let harness = Harness::with_workspace_file(
        &MapEnv::new()
            .set("RHIZOMA_ENABLE_SMART_SEARCH", "1")
            .set("JAI_CTX_ENABLE_FIND_RELATED", "1"),
        file,
    );
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 8, "method": "tools/list"}))
        .expect("tools/list answers");
    assert_eq!(
        listed_names(&response),
        TOOL_ORDER
            .into_iter()
            .chain([
                "agent_memory_list",
                "agent_memory_read",
                "agent_share_grant"
            ])
            .collect::<Vec<_>>()
    );
    let called = harness.call(9, "smart_search", json!({"query": "deploy", "top_k": 1}));
    assert!(
        called.get("result").is_some(),
        "smart_search is callable: {called}"
    );

    // Only the legacy spelling set: smart_search stays hidden.
    let harness =
        Harness::with_workspace_file(&MapEnv::new().set("JAI_CTX_ENABLE_FIND_RELATED", "1"), file);
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}))
        .expect("tools/list answers");
    let names = listed_names(&response);
    assert!(names.contains(&"find_related".to_string()));
    assert!(!names.contains(&"smart_search".to_string()));
}

#[test]
fn a_typo_in_a_switch_is_a_loud_configuration_error_not_a_hidden_tool() {
    let env = MapEnv::new().set("RHIZOMA_ENABLE_BUILD_CONTEXT", "true");
    let error = resolve_settings(&env, &MemoryFs::new(), std::path::Path::new("/repo"))
        .expect_err("a non-literal switch value is refused");
    assert_eq!(
        error,
        ConfigError::InvalidLiteral {
            key: "RHIZOMA_ENABLE_BUILD_CONTEXT".to_string(),
            value: "true".to_string(),
        }
    );
}

#[test]
fn a_settings_snapshot_without_a_tool_key_publishes_the_tool() {
    let mut settings = default_settings();
    settings.tool_switches.clear();
    let dir = tempfile::tempdir().expect("temp dir");
    let server = rhizoma_mcp::McpServer::open(
        &rhizoma_server::ServerConfig::new(dir.path().join("store.sqlite3")),
        settings,
    )
    .expect("opens");
    let response: Value = serde_json::from_str(
        &server
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .expect("answers"),
    )
    .expect("JSON");
    assert_eq!(
        response["result"]["tools"].as_array().map(Vec::len),
        Some(9),
        "six frozen tools plus the three additive multi-agent tools"
    );
}

// --- JSON-RPC error codes -------------------------------------------------------

#[test]
fn malformed_json_answers_the_parse_error_with_a_null_id() {
    let harness = Harness::plain();
    let response = harness.raw("{not json").expect("parse errors answer");
    assert_eq!(
        response,
        json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {"code": -32700, "message": "Parse error"},
        })
    );
}

#[test]
fn an_unknown_method_is_refused_and_unknown_notifications_are_ignored() {
    let harness = Harness::plain();
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 11, "method": "tools/frobnicate"}))
        .expect("answers");
    assert_eq!(
        harness.rpc_error(&response),
        (-32601, "Method 'tools/frobnicate' not found".to_string())
    );
    assert!(
        harness
            .request(json!({"jsonrpc": "2.0", "method": "notifications/whatever"}))
            .is_none()
    );
}

#[test]
fn an_invalid_request_shape_is_refused_with_invalid_request() {
    let harness = Harness::plain();
    let array = harness.raw("[1, 2, 3]").expect("answers");
    assert_eq!(harness.rpc_error(&array).0, -32600);
    let no_method = harness
        .request(json!({"jsonrpc": "2.0", "id": 12}))
        .expect("answers");
    assert_eq!(harness.rpc_error(&no_method).0, -32600);
    let bad_params = harness
        .request(json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/list",
            "params": [1, 2],
        }))
        .expect("answers");
    assert_eq!(harness.rpc_error(&bad_params).0, -32602);
}

#[test]
fn a_missing_or_unknown_tool_name_is_refused_with_the_audited_text() {
    let harness = Harness::plain();
    let missing = harness
        .request(json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {"arguments": {}},
        }))
        .expect("answers");
    assert_eq!(
        harness.rpc_error(&missing),
        (-32603, "Tool 'None' not found".to_string())
    );
    let unknown = harness.call(15, "frobnicate", json!({}));
    assert_eq!(
        harness.rpc_error(&unknown),
        (-32603, "Tool 'frobnicate' not found".to_string())
    );
}

// --- bounded framing and stdout hygiene -----------------------------------------

#[test]
fn an_over_long_line_is_refused_and_the_stream_keeps_serving() {
    let harness = Harness::plain();
    let mut input = String::new();
    input.push_str(&"x".repeat(MAX_LINE_BYTES + 10));
    input.push('\n');
    input.push_str(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#);
    input.push('\n');
    let mut out: Vec<u8> = Vec::new();
    harness
        .server
        .serve(Cursor::new(input), &mut out)
        .expect("the loop drains the stream");
    let text = String::from_utf8(out).expect("stdout is UTF-8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "one refusal and one answer: {text:?}");
    let refused: Value = serde_json::from_str(lines[0]).expect("JSON");
    assert_eq!(refused["error"]["code"], -32600);
    assert!(
        refused["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("line")),
        "the refusal names the bound: {refused}"
    );
    let answered: Value = serde_json::from_str(lines[1]).expect("JSON");
    assert_eq!(answered["result"]["protocolVersion"], "2025-06-18");
}

#[test]
fn stdout_carries_only_json_rpc_documents() {
    let harness = Harness::with_workspace_file(&MapEnv::new(), r#"{"enableSmartSearch": false}"#);
    let mut input = String::new();
    input.push_str(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#);
    input.push('\n');
    input.push_str("{broken\n");
    input.push('\n');
    input.push_str(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
    input.push('\n');
    input.push_str(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"smart_search","arguments":{"query":"x"}}}"#);
    input.push('\n');
    input.push_str(r#"{"jsonrpc":"2.0","method":"notifications/unknown"}"#);
    input.push('\n');
    input.push_str(r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#);
    input.push('\n');
    let mut out: Vec<u8> = Vec::new();
    harness
        .server
        .serve(Cursor::new(input), &mut out)
        .expect("the loop drains the stream");
    let text = String::from_utf8(out).expect("stdout is UTF-8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines.len(),
        4,
        "initialize, parse error, disabled-tool refusal, tools/list — nothing else: {text:?}"
    );
    for line in &lines {
        let value: Value = serde_json::from_str(line)
            .unwrap_or_else(|error| panic!("stdout line is not JSON ({error}): {line:?}"));
        assert_eq!(value["jsonrpc"], "2.0");
        assert!(value.get("id").is_some(), "every document carries an id");
    }
    let codes: Vec<i64> = lines
        .iter()
        .map(|line| {
            let value: Value = serde_json::from_str(line).expect("JSON");
            value["error"]["code"].as_i64().unwrap_or(0)
        })
        .collect();
    assert_eq!(codes, vec![0, -32700, -32603, 0]);
}
