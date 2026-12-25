//! MCP multi-agent tests (FASE 7 T3, ADR-011): the six frozen tools stay
//! published first, the additive isolated multi-agent tools enforce the
//! storage-layer isolation with explicit denial responses, and the frozen
//! tool calls are unchanged.

mod common;

use common::{Harness, agent, episodic};
use rhizoma_domain::Scope;
use rhizoma_mcp::TOOL_ORDER;
use rhizoma_storage::SharePermission;
use serde_json::{Value, json};

const MULTI_AGENT_TOOLS: [&str; 3] = [
    "agent_memory_list",
    "agent_memory_read",
    "agent_share_grant",
];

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

/// Registers alice, bob and carol and seeds one private record owned by alice.
fn seed_private(harness: &Harness) {
    let service = harness.server.state().multi_agent();
    service
        .register_agent(&agent("agent:alice"))
        .expect("alice");
    service.register_agent(&agent("agent:bob")).expect("bob");
    service
        .register_agent(&agent("agent:carol"))
        .expect("carol");
    let record = episodic("rec-alice", "alice private note");
    let private = rhizoma_domain::MemoryRecord {
        scope: Scope::Private(agent("agent:alice")),
        owner: agent("agent:alice"),
        ..record
    };
    service
        .write_record(&agent("agent:alice"), private, None)
        .expect("alice writes");
}

#[test]
fn tools_list_keeps_the_six_frozen_tools_first_and_appends_the_multi_agent_tools() {
    let harness = Harness::plain();
    harness.initialize();
    let response = harness
        .request(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
        .expect("tools/list answers");
    let names = listed_names(&response);
    assert_eq!(TOOL_ORDER.len(), 6);
    assert_eq!(&names[..6], &TOOL_ORDER, "the six frozen tools stay first");
    assert_eq!(&names[6..], &MULTI_AGENT_TOOLS, "the additive tools follow");
    let tools = response["result"]["tools"].as_array().expect("array");
    for tool in &tools[6..] {
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
        assert!(
            tool["description"]
                .as_str()
                .is_some_and(|text| !text.is_empty()),
            "every additive tool is described: {tool}"
        );
    }
}

#[test]
fn a_frozen_tool_still_behaves_exactly_as_before() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");
    let response = harness.call(
        1,
        "smart_search",
        json!({"query": "deployment runbook", "top_k": 1}),
    );
    let hits = harness.payload(&response);
    let hits = hits.as_array().expect("ranked array");
    assert_eq!(hits[0]["id"], "rec-deploy");
}

#[test]
fn agent_memory_read_returns_the_record_for_its_agent_and_denies_another_agent() {
    let harness = Harness::plain();
    seed_private(&harness);

    let own = harness.call(
        1,
        "agent_memory_read",
        json!({"agent": "agent:alice", "record_id": "rec-alice"}),
    );
    let payload = harness.payload(&own);
    assert_eq!(payload["id"], "rec-alice");
    assert_eq!(payload["content"], "alice private note");
    assert_eq!(
        payload["provenance"]["contributions"][0]["actor"],
        "agent:alice"
    );

    // Another agent gets an explicit denial response, never the content.
    let denied = harness.call(
        2,
        "agent_memory_read",
        json!({"agent": "agent:bob", "record_id": "rec-alice"}),
    );
    let payload = harness.payload(&denied);
    assert_eq!(
        payload["error"],
        "scope denied: agent agent:bob may not read"
    );
    assert!(!denied.to_string().contains("alice private note"));

    // An absent record is refused loudly and distinctly.
    let missing = harness.call(
        3,
        "agent_memory_read",
        json!({"agent": "agent:bob", "record_id": "rec-missing"}),
    );
    let payload = harness.payload(&missing);
    assert_eq!(payload["error"], "unknown record: rec-missing");

    // An invalid agent id is a structured error too, never a crash.
    let bad = harness.call(
        4,
        "agent_memory_read",
        json!({"agent": " ", "record_id": "rec-alice"}),
    );
    let error = harness.structured_error(&bad);
    assert!(error.contains("agent"), "{error}");
}

#[test]
fn agent_memory_list_is_isolated_per_agent() {
    let harness = Harness::plain();
    seed_private(&harness);

    let alice = harness.call(1, "agent_memory_list", json!({"agent": "agent:alice"}));
    let payload = harness.payload(&alice);
    assert_eq!(payload["count"], 1);
    assert_eq!(payload["records"][0]["id"], "rec-alice");

    let bob = harness.call(2, "agent_memory_list", json!({"agent": "agent:bob"}));
    let payload = harness.payload(&bob);
    assert_eq!(payload["count"], 0);
    assert_eq!(payload["records"], json!([]));

    // A global record is visible to every agent.
    let service = harness.server.state().multi_agent();
    let global = rhizoma_domain::MemoryRecord {
        scope: Scope::Global,
        owner: agent("agent:alice"),
        ..episodic("rec-global", "public note")
    };
    service
        .write_record(&agent("agent:alice"), global, None)
        .expect("global record");
    let bob = harness.call(3, "agent_memory_list", json!({"agent": "agent:bob"}));
    let payload = harness.payload(&bob);
    assert_eq!(payload["count"], 1);
    assert_eq!(payload["records"][0]["id"], "rec-global");
}

#[test]
fn agent_share_grant_grants_explicitly_and_denies_strangers() {
    let harness = Harness::plain();
    seed_private(&harness);

    // A stranger may not share alice's private record.
    let denied = harness.call(
        1,
        "agent_share_grant",
        json!({
            "actor": "agent:carol",
            "record_id": "rec-alice",
            "grantee": "agent:carol",
            "permission": "read",
        }),
    );
    let payload = harness.payload(&denied);
    assert_eq!(
        payload["error"],
        "scope denied: agent agent:carol may not share"
    );

    // The owner grants read to bob: the response attributes the share.
    let granted = harness.call(
        2,
        "agent_share_grant",
        json!({
            "actor": "agent:alice",
            "record_id": "rec-alice",
            "grantee": "agent:bob",
            "permission": "read",
        }),
    );
    let payload = harness.payload(&granted);
    assert_eq!(payload["granted"], true);
    assert_eq!(payload["share"]["grantee"], "agent:bob");
    assert_eq!(payload["share"]["permission"], "read");
    let contributions = payload["record"]["provenance"]["contributions"]
        .as_array()
        .expect("contributions");
    assert_eq!(contributions.len(), 2);
    assert_eq!(contributions[1]["operation"], "share");
    assert_eq!(contributions[1]["actor"], "agent:alice");

    // Bob can now read through the isolated tool.
    let read = harness.call(
        3,
        "agent_memory_read",
        json!({"agent": "agent:bob", "record_id": "rec-alice"}),
    );
    assert_eq!(harness.payload(&read)["id"], "rec-alice");

    // The permission is a closed vocabulary.
    let bad = harness.call(
        4,
        "agent_share_grant",
        json!({
            "actor": "agent:alice",
            "record_id": "rec-alice",
            "grantee": "agent:bob",
            "permission": "owner",
        }),
    );
    let error = harness.structured_error(&bad);
    assert!(error.contains("permission"), "{error}");

    // A read grant does not authorize sharing.
    let denied = harness.call(
        5,
        "agent_share_grant",
        json!({
            "actor": "agent:bob",
            "record_id": "rec-alice",
            "grantee": "agent:carol",
            "permission": "read",
        }),
    );
    assert_eq!(
        harness.payload(&denied)["error"],
        "scope denied: agent agent:bob may not share"
    );

    // The storage-level lattice agrees with the tool responses.
    let service = harness.server.state().multi_agent();
    assert!(
        service
            .list_shares(Some("rec-alice"))
            .expect("shares")
            .iter()
            .any(|row| row.grantee == "agent:bob"
                && row.permission == SharePermission::Read.as_str())
    );
}
