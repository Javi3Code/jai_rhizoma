//! Tool contract tests: `tools/call` for all six frozen tools with the frozen
//! result keys, the argument validation paths, and the read-only guarantee of
//! the three curation tools.

mod common;

use common::Harness;
use rhizoma_domain::{
    AgentId, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use serde_json::{Value, json};

/// The ten mandatory result keys of the audited search contract, sorted.
const FROZEN_SEARCH_KEYS: [&str; 10] = [
    "content",
    "fusion_score",
    "hybrid_score",
    "id",
    "keyword_score",
    "provider",
    "rerank_score",
    "semantic_score",
    "tier",
    "title",
];

fn sorted_keys(value: &Value) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .unwrap_or_else(|| panic!("expected an object, got {value}"))
        .keys()
        .cloned()
        .collect();
    keys.sort_unstable();
    keys
}

// --- smart_search ---------------------------------------------------------------

#[test]
fn smart_search_returns_the_frozen_keys_ordered_by_hybrid_score() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");
    harness.seed("rec-backup", "backup restore procedure");
    harness.seed("rec-mixed", "weekly budget review notes");

    let response = harness.call(
        1,
        "smart_search",
        json!({"query": "deployment runbook", "top_k": 3}),
    );
    let payload = harness.payload(&response);
    let hits = payload
        .as_array()
        .unwrap_or_else(|| panic!("smart_search returns the ranked array: {payload}"));
    assert!(!hits.is_empty());
    assert_eq!(hits[0]["id"], "rec-deploy");
    for hit in hits {
        let mut keys = sorted_keys(hit);
        keys.retain(|key| key != "degraded_reason");
        assert_eq!(keys, FROZEN_SEARCH_KEYS, "hit keys: {hit}");
        if let Some(reason) = hit.get("degraded_reason") {
            assert!(
                reason.as_str().is_some_and(|text| !text.is_empty()),
                "a degraded row names its closed reason: {hit}"
            );
        }
        assert!(
            hit["provider"]
                .as_str()
                .is_some_and(|provider| !provider.is_empty()),
            "every row names its provider: {hit}"
        );
        assert!(hit["tier"].is_string(), "every row carries a tier: {hit}");
        for key in [
            "keyword_score",
            "semantic_score",
            "rerank_score",
            "fusion_score",
            "hybrid_score",
        ] {
            assert!(hit[key].is_number(), "{key} is numeric: {hit}");
        }
    }
    // hybrid_score is the only ordering key.
    let scores: Vec<f64> = hits
        .iter()
        .map(|hit| hit["hybrid_score"].as_f64().expect("numeric hybrid_score"))
        .collect();
    assert!(
        scores.windows(2).all(|pair| pair[0] >= pair[1]),
        "hybrid_score descending: {scores:?}"
    );
}

fn scoped_record(id: &str, content: &str, owner: &str, scope: Scope) -> MemoryRecord {
    let owner_id = AgentId::new(owner).expect("valid agent id");
    MemoryRecord::new(
        MemoryId::new(id).expect("valid memory id"),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![owner_id.clone()],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        scope,
        owner_id,
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        Timestamp::from_millis(common::CREATED_MS).expect("valid timestamp"),
    )
    .expect("valid record")
}

fn seeded_scoped(harness: &Harness, id: &str, content: &str, owner: &str, scope: Scope) {
    let record = scoped_record(id, content, owner, scope);
    if owner == common::AGENT {
        harness
            .server
            .state()
            .write_record(record)
            .expect("seed write succeeds");
    } else {
        harness
            .server
            .state()
            .engine()
            .write(&common::agent(owner), record)
            .expect("seed write succeeds");
    }
}

#[test]
fn smart_search_refuses_a_missing_query_and_invalid_caller_pools() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook");

    let missing = harness.call(1, "smart_search", json!({}));
    assert_eq!(
        harness.rpc_error(&missing),
        (-32603, "Missing required parameter: query".to_string())
    );
    let blank = harness.call(2, "smart_search", json!({"query": "   "}));
    assert_eq!(
        harness.rpc_error(&blank),
        (-32603, "Missing required parameter: query".to_string())
    );

    // A non-array pool is refused loudly naming the argument.
    let not_array = harness.call(
        3,
        "smart_search",
        json!({"query": "deployment", "keyword_results": "not-a-list"}),
    );
    let (code, message) = harness.rpc_error(&not_array);
    assert_eq!(code, -32603);
    assert!(message.contains("keyword_results"), "{message}");

    // A non-empty pool with an invalid row is refused loudly, never answered
    // with store rows.
    for (index, row) in [
        json!({"content": "deployment runbook"}),
        json!({"id": "", "content": "deployment runbook"}),
        json!({"id": "c1", "content": 5}),
        json!({"id": true, "content": "x"}),
    ]
    .into_iter()
    .enumerate()
    {
        let refused = harness.call(
            index as i64 + 10,
            "smart_search",
            json!({"query": "deployment", "keyword_results": [row]}),
        );
        let (code, message) = harness.rpc_error(&refused);
        assert_eq!(code, -32603);
        assert!(message.contains("keyword_results"), "{message}");
    }

    // An empty pool argument is no pool: the canonical store answers.
    let empty_pool = harness.call(
        4,
        "smart_search",
        json!({"query": "deployment", "keyword_results": []}),
    );
    assert!(empty_pool.get("result").is_some(), "{empty_pool}");

    // An invalid scope filter is refused loudly rather than silently widened.
    for (index, scope) in [
        json!({"kind": "agent"}),
        json!({"scope": "banana"}),
        json!({"scope": {"private": ""}}),
        json!("local"),
    ]
    .into_iter()
    .enumerate()
    {
        let refused = harness.call(
            20 + index as i64,
            "smart_search",
            json!({"query": "deployment", "scope": scope}),
        );
        let (code, message) = harness.rpc_error(&refused);
        assert_eq!(code, -32603);
        assert!(message.contains("scope"), "{message}");
    }
}

#[test]
fn smart_search_uses_a_caller_supplied_pool_and_matches_the_store_pool() {
    let harness = Harness::plain();
    harness.seed("p-a", "deployment runbook guard rails");
    harness.seed("p-b", "deployment backup steps");
    harness.seed("p-c", "weekly budget review notes");

    let direct = harness.payload(&harness.call(
        1,
        "smart_search",
        json!({"query": "deployment runbook", "top_k": 5}),
    ));
    let direct_ids: Vec<&str> = direct
        .as_array()
        .expect("ranked array")
        .iter()
        .map(|hit| hit["id"].as_str().expect("id"))
        .collect();
    assert_eq!(direct_ids.len(), 2, "{direct}");
    assert!(direct_ids.contains(&"p-a") && direct_ids.contains(&"p-b"));

    // The same rows supplied by the caller rank exactly like the store pool.
    let pool = json!([
        {"id": "p-a", "title": "deployment runbook guard rails",
         "content": "deployment runbook guard rails"},
        {"id": "p-b", "title": "deployment backup steps",
         "content": "deployment backup steps"},
        {"id": "p-c", "title": "weekly budget review notes",
         "content": "weekly budget review notes"},
    ]);
    let pooled = harness.payload(&harness.call(
        2,
        "smart_search",
        json!({"query": "deployment runbook", "top_k": 5, "keyword_results": pool}),
    ));
    assert_eq!(pooled, direct);

    // A supplied pool replaces the store pool: rows absent from the store are
    // served, rows only in the store are not.
    let replacement = harness.payload(&harness.call(
        3,
        "smart_search",
        json!({
            "query": "deployment runbook",
            "keyword_results": [
                {"id": "caller-x", "title": "caller x",
                 "content": "deployment runbook caller copy"},
            ],
        }),
    ));
    let hits = replacement.as_array().expect("ranked array");
    assert_eq!(hits.len(), 1, "{replacement}");
    assert_eq!(hits[0]["id"], "caller-x");
    assert_eq!(hits[0]["title"], "caller x");
    let mut keys = sorted_keys(&hits[0]);
    keys.retain(|key| key != "degraded_reason");
    assert_eq!(keys, FROZEN_SEARCH_KEYS, "hit keys: {}", hits[0]);

    // An empty pool argument keeps the store path byte for byte.
    let empty_pool = harness.payload(&harness.call(
        4,
        "smart_search",
        json!({"query": "deployment runbook", "top_k": 5, "keyword_results": []}),
    ));
    assert_eq!(empty_pool, direct);
}

#[test]
fn smart_search_scope_filter_narrows_and_never_widens_across_agents() {
    let harness = Harness::plain();
    seeded_scoped(
        &harness,
        "rec-global",
        "deployment runbook global",
        common::AGENT,
        Scope::Global,
    );
    seeded_scoped(
        &harness,
        "rec-private",
        "deployment runbook private",
        common::AGENT,
        Scope::Private(common::agent(common::AGENT)),
    );
    seeded_scoped(
        &harness,
        "rec-foreign",
        "deployment runbook foreign",
        "intruder",
        Scope::Private(common::agent("intruder")),
    );

    let ids_of = |response: &Value| -> Vec<String> {
        harness
            .payload(response)
            .as_array()
            .expect("ranked array")
            .iter()
            .map(|hit| hit["id"].as_str().expect("id").to_string())
            .collect()
    };

    let global = harness.call(
        1,
        "smart_search",
        json!({"query": "deployment runbook", "scope": {"scope": "global"}}),
    );
    assert_eq!(ids_of(&global), vec!["rec-global"]);

    let own_private = harness.call(
        2,
        "smart_search",
        json!({"query": "deployment runbook", "scope": {"scope": {"private": "local"}}}),
    );
    assert_eq!(ids_of(&own_private), vec!["rec-private"]);

    let readable = harness.call(
        3,
        "smart_search",
        json!({"query": "deployment runbook", "scope": {"agent": "local"}}),
    );
    let mut readable_ids = ids_of(&readable);
    readable_ids.sort();
    assert_eq!(readable_ids, vec!["rec-global", "rec-private"]);

    // Requesting another agent's private scope or identity is refused, never
    // silently widened or silently emptied.
    let foreign_scope = harness.call(
        4,
        "smart_search",
        json!({"query": "deployment runbook", "scope": {"scope": {"private": "intruder"}}}),
    );
    let (code, message) = harness.rpc_error(&foreign_scope);
    assert_eq!(code, -32603);
    assert!(message.contains("scope denied"), "{message}");

    let foreign_agent = harness.call(
        5,
        "smart_search",
        json!({"query": "deployment runbook", "scope": {"agent": "intruder"}}),
    );
    let (code, message) = harness.rpc_error(&foreign_agent);
    assert_eq!(code, -32603);
    assert!(message.contains("scope denied"), "{message}");

    // An empty scope object is no filter: the current behaviour stays.
    let unfiltered = harness.call(
        6,
        "smart_search",
        json!({"query": "deployment runbook", "scope": {}}),
    );
    assert!(unfiltered.get("result").is_some(), "{unfiltered}");
}

// --- find_related ---------------------------------------------------------------

#[test]
fn find_related_returns_ranked_neighbourhood_rows_with_frozen_keys() {
    let harness = Harness::plain();
    harness.seed("1", "git worktree isolation notes");
    harness.seed("2", "worktree dataset isolation");
    harness.seed("3", "worktree unrelated jargon");

    let response = harness.call(2, "find_related", json!({"obs_id": 1}));
    let rows = harness.payload(&response);
    let rows = rows
        .as_array()
        .unwrap_or_else(|| panic!("find_related returns the neighbourhood array: {rows}"));
    let ids: Vec<&str> = rows
        .iter()
        .map(|row| row["id"].as_str().expect("row id"))
        .collect();
    assert_eq!(
        ids,
        vec!["2", "3"],
        "self is excluded and rows are ranked: {rows:?}"
    );
    for row in rows {
        assert_eq!(
            sorted_keys(row),
            ["content", "id", "similarity", "title"],
            "row keys: {row}"
        );
        assert!(
            row["similarity"].as_f64().is_some_and(|score| score > 0.0),
            "{row}"
        );
    }
    let first = rows[0]["similarity"].as_f64().expect("similarity");
    let second = rows[1]["similarity"].as_f64().expect("similarity");
    assert!(first > second, "similarity descending: {first} vs {second}");
    assert_eq!(rows[0]["title"], "worktree dataset isolation");
    assert_eq!(rows[1]["title"], "worktree unrelated jargon");

    // Deterministic ordering: the same call and a reversed corpus agree.
    let again = harness.payload(&harness.call(3, "find_related", json!({"obs_id": 1})));
    assert_eq!(again, Value::Array(rows.clone()));
    let corpus = json!([
        {"id": "3", "title": "jargon row", "content": "worktree unrelated jargon"},
        {"id": "2", "title": "dataset row", "content": "worktree dataset isolation"},
        {"id": "1", "title": "self row", "content": "git worktree isolation notes"},
    ]);
    let explicit = harness.payload(&harness.call(
        4,
        "find_related",
        json!({"obs_id": 1, "content": "git worktree isolation notes", "corpus": corpus}),
    ));
    let explicit_ids: Vec<&str> = explicit
        .as_array()
        .expect("array")
        .iter()
        .map(|row| row["id"].as_str().expect("id"))
        .collect();
    assert_eq!(explicit_ids, vec!["2", "3"]);
    assert_eq!(
        explicit.as_array().expect("array")[0]["title"],
        "dataset row"
    );
}

#[test]
fn find_related_returns_ranked_rows_with_similarity_desc() {
    let harness = Harness::plain();
    harness.seed("1", "git worktree isolation notes");
    harness.seed("2", "worktree dataset isolation");
    harness.seed("3", "worktree unrelated jargon");

    let response = harness.call(1, "find_related", json!({"obs_id": 1}));
    let rows = harness.payload(&response);
    let rows = rows
        .as_array()
        .unwrap_or_else(|| panic!("find_related returns the ranked array: {rows}"));
    assert!(!rows.is_empty(), "ranked rows are returned: {rows:?}");
    for row in rows {
        assert_eq!(
            sorted_keys(row),
            ["content", "id", "similarity", "title"],
            "row keys: {row}"
        );
        assert!(row["id"].is_string(), "{row}");
        assert!(row["title"].is_string(), "{row}");
        assert!(row["content"].is_string(), "{row}");
        assert!(row["similarity"].as_f64().is_some(), "{row}");
    }
    let scores: Vec<f64> = rows
        .iter()
        .map(|row| row["similarity"].as_f64().expect("numeric similarity"))
        .collect();
    assert!(
        scores.windows(2).all(|pair| pair[0] >= pair[1]),
        "similarity descending: {scores:?}"
    );
}

#[test]
fn find_related_degrades_to_the_empty_list_and_never_fabricates_rows() {
    let harness = Harness::plain();
    harness.seed("1", "git worktree isolation notes");
    for (index, arguments) in [
        // Unknown observation: nothing resolves.
        json!({"obs_id": 999}),
        // A caller-requested zero width is an explainable empty.
        json!({"obs_id": 1, "top_k": 0}),
        // Every candidate is the observation itself.
        json!({"obs_id": 1, "corpus": [
            {"id": "1", "title": "self", "content": "git worktree isolation notes"}
        ]}),
        // The corpus carries no content at all.
        json!({"obs_id": 1, "content": "git worktree isolation notes",
               "corpus": [{"id": "2", "title": "empty", "content": ""}]}),
        // Empty target embedding.
        json!({"obs_id": 1, "content": "",
               "corpus": [{"id": "2", "title": "row", "content": "worktree isolation"}]}),
        // Empty corpus embedding (no token to embed).
        json!({"obs_id": 1, "content": "git worktree isolation notes",
               "corpus": [{"id": "2", "title": "blank", "content": "   "}]}),
        // No candidates at all in an empty store.
        json!({"obs_id": 1, "content": "git worktree isolation notes"}),
    ]
    .into_iter()
    .enumerate()
    {
        let response = harness.call(index as i64 + 1, "find_related", arguments.clone());
        assert_eq!(
            harness.payload(&response),
            json!([]),
            "case {index}: {arguments}"
        );
    }
}

#[test]
fn find_related_refuses_a_missing_obs_id_and_invalid_scope_or_corpus() {
    let harness = Harness::plain();
    harness.seed("1", "git worktree isolation notes");
    let missing = harness.call(1, "find_related", json!({}));
    assert_eq!(
        harness.rpc_error(&missing),
        (-32603, "Missing required parameter: obs_id".to_string())
    );
    let not_integer = harness.call(2, "find_related", json!({"obs_id": "seven"}));
    let (code, message) = harness.rpc_error(&not_integer);
    assert_eq!(code, -32603);
    assert!(message.contains("obs_id"), "{message}");

    let bad_scope = harness.call(
        3,
        "find_related",
        json!({"obs_id": 1, "scope": {"kind": "agent"}}),
    );
    let (code, message) = harness.rpc_error(&bad_scope);
    assert_eq!(code, -32603);
    assert!(message.contains("scope"), "{message}");

    let foreign_scope = harness.call(
        4,
        "find_related",
        json!({"obs_id": 1, "scope": {"scope": {"private": "intruder"}}}),
    );
    let (code, message) = harness.rpc_error(&foreign_scope);
    assert_eq!(code, -32603);
    assert!(message.contains("scope denied"), "{message}");

    for (index, corpus) in [
        json!([{"content": "no id"}]),
        json!(["not-an-object"]),
        json!([{"id": "2", "content": 5}]),
    ]
    .into_iter()
    .enumerate()
    {
        let refused = harness.call(
            10 + index as i64,
            "find_related",
            json!({"obs_id": 1, "corpus": corpus}),
        );
        let (code, message) = harness.rpc_error(&refused);
        assert_eq!(code, -32603);
        assert!(message.contains("corpus"), "{message}");
    }
}

// --- build_context --------------------------------------------------------------

#[test]
fn build_context_returns_the_five_frozen_keys() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");

    let response = harness.call(
        1,
        "build_context",
        json!({"query": "deployment runbook", "max_tokens": 200}),
    );
    let payload = harness.payload(&response);
    assert_eq!(
        sorted_keys(&payload),
        ["dropped", "items", "max_tokens", "text", "tokens_used"]
    );
    assert_eq!(payload["max_tokens"], 200);
    assert!(
        payload["tokens_used"]
            .as_u64()
            .is_some_and(|used| used <= 200),
        "the budget is respected: {payload}"
    );
    assert!(payload["items"].is_array());
    assert!(payload["dropped"].is_array());
    let text = payload["text"].as_str().expect("bundle text");
    assert!(text.contains("deployment runbook"), "{text:?}");
}

#[test]
fn build_context_validates_query_and_max_tokens() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook");

    let missing_query = harness.call(1, "build_context", json!({"max_tokens": 100}));
    assert_eq!(
        harness.rpc_error(&missing_query),
        (-32603, "Missing required parameter: query".to_string())
    );
    let missing_budget = harness.call(2, "build_context", json!({"query": "deployment"}));
    assert_eq!(
        harness.rpc_error(&missing_budget),
        (
            -32603,
            "Parameter max_tokens must be a positive integer, got None".to_string()
        )
    );
    let zero = harness.call(
        3,
        "build_context",
        json!({"query": "deployment", "max_tokens": 0}),
    );
    assert_eq!(
        harness.rpc_error(&zero),
        (
            -32603,
            "Parameter max_tokens must be a positive integer, got 0".to_string()
        )
    );
    let boolean = harness.call(
        4,
        "build_context",
        json!({"query": "deployment", "max_tokens": true}),
    );
    assert_eq!(
        harness.rpc_error(&boolean),
        (
            -32603,
            "Parameter max_tokens must be a positive integer, got True".to_string()
        )
    );
}

// --- prospective_due ------------------------------------------------------------

const PROSPECTIVE_NOW: &str = "2026-01-15T12:00:00+00:00";

fn prospective_seed() -> Value {
    json!([
        {"id": "i-past", "content": "call mom", "trigger_kind": "at",
         "due_at": "2026-01-15T10:00:00+00:00"},
        {"id": "i-edge", "content": "edge case", "trigger_kind": "at",
         "due_at": PROSPECTIVE_NOW},
        {"id": "i-future", "content": "later", "trigger_kind": "at",
         "due_at": "2026-01-16T00:00:00+00:00"},
        {"id": "i-done", "content": "finished", "trigger_kind": "at",
         "due_at": "2026-01-14T00:00:00+00:00", "status": "done",
         "completed_at": "2026-01-14T01:00:00+00:00"},
        {"id": "i-cancelled", "content": "retired", "trigger_kind": "at",
         "due_at": "2026-01-14T00:00:00+00:00", "status": "cancelled"},
        {"id": "i-evt-match", "content": "on start", "trigger_kind": "event",
         "event": "session_start"},
        {"id": "i-evt-other", "content": "on end", "trigger_kind": "event",
         "event": "session_end"},
        {"id": "i-evt-done", "content": "finished event", "trigger_kind": "event",
         "event": "session_start", "status": "done",
         "completed_at": "2026-01-14T02:00:00+00:00"},
    ])
}

fn reversed(value: &Value) -> Value {
    let mut items = value.as_array().cloned().expect("array");
    items.reverse();
    Value::Array(items)
}

#[test]
fn prospective_due_returns_the_exact_shape_from_seeded_intentions() {
    let harness = Harness::plain();
    let response = harness.call(
        2,
        "prospective_due",
        json!({
            "intentions": prospective_seed(),
            "now": PROSPECTIVE_NOW,
            "event": "session_start",
        }),
    );
    assert_eq!(
        harness.payload(&response),
        json!({
            "due": ["i-past", "i-edge"],
            "triggered": ["i-evt-match"],
            "pending": [
                "i-past",
                "i-edge",
                "i-future",
                "i-evt-match",
                "i-evt-other",
            ],
            "upcoming": ["i-future"],
        })
    );
}

#[test]
fn prospective_due_omits_triggered_without_an_event_and_is_deterministic() {
    let harness = Harness::plain();
    let first = harness.call(
        2,
        "prospective_due",
        json!({"intentions": prospective_seed(), "now": PROSPECTIVE_NOW}),
    );
    let second = harness.call(
        3,
        "prospective_due",
        json!({
            "intentions": reversed(&prospective_seed()),
            "now": PROSPECTIVE_NOW,
        }),
    );
    assert_eq!(harness.payload(&first), harness.payload(&second));
    let payload = harness.payload(&first);
    assert_eq!(sorted_keys(&payload), ["due", "pending", "upcoming"]);
    assert_eq!(payload["due"], json!(["i-past", "i-edge"]));
}

#[test]
fn prospective_due_validation_errors_come_back_as_structured_results() {
    let harness = Harness::plain();
    let cases: Vec<(Value, &str)> = vec![
        (json!({"now": PROSPECTIVE_NOW}), "intentions"),
        (json!({"intentions": []}), "now"),
        (
            json!({"intentions": [], "now": "2026-01-15T12:00:00"}),
            "now",
        ),
        (
            json!({"intentions": "nope", "now": PROSPECTIVE_NOW}),
            "array",
        ),
        (
            json!({"intentions": [5], "now": PROSPECTIVE_NOW}),
            "position 0",
        ),
        (
            json!({"intentions": [{"id": "x", "content": "c", "trigger_kind": "banana"}],
                   "now": PROSPECTIVE_NOW}),
            "trigger_kind",
        ),
        (
            json!({"intentions": [{"id": "x", "content": "c", "trigger_kind": "at"}],
                   "now": PROSPECTIVE_NOW}),
            "due_at",
        ),
        (
            json!({"intentions": [{"id": "x", "content": "c", "trigger_kind": "at",
                                   "due_at": PROSPECTIVE_NOW, "bogus": 1}],
                   "now": PROSPECTIVE_NOW}),
            "unknown field",
        ),
    ];
    for (index, (arguments, needle)) in cases.into_iter().enumerate() {
        let response = harness.call(index as i64 + 2, "prospective_due", arguments.clone());
        let message = harness.structured_error(&response);
        assert!(
            message.contains(needle),
            "expected {needle:?} in {message:?} for {arguments}"
        );
    }
    // The server stays healthy after every malformed call.
    let healthy = harness.call(
        99,
        "prospective_due",
        json!({"intentions": prospective_seed(), "now": PROSPECTIVE_NOW}),
    );
    assert_eq!(harness.payload(&healthy)["upcoming"], json!(["i-future"]));
}

// --- transactive_who_knows ------------------------------------------------------

fn transactive_seed() -> Value {
    json!([
        {"id": "r1", "owner": "alice", "scope_kind": "agent",
         "topics": ["Deploy Ops"]},
        {"id": "r2", "owner": "bob", "scope_kind": "project",
         "tags": ["deploy-ops"]},
        {"id": "r3", "owner": "carol", "scope_kind": "user",
         "title": "Deploy Ops guide", "content": "deploy ops pipeline"},
        {"id": "r4", "owner": "dave", "scope_kind": "agent",
         "content": "unrelated kitchen notes"},
    ])
}

#[test]
fn transactive_who_knows_ranks_owners_by_the_documented_evidence() {
    let harness = Harness::plain();
    let response = harness.call(
        2,
        "transactive_who_knows",
        json!({"records": transactive_seed(), "query": "deploy ops"}),
    );
    assert_eq!(
        harness.payload(&response),
        json!({
            "matches": [
                {"owner": "alice", "score": 0.5},
                {"owner": "carol", "score": 0.5},
                {"owner": "bob", "score": 0.25},
            ],
            "count": 3,
        })
    );
}

#[test]
fn transactive_who_knows_honours_scope_kind_limit_and_empty_query() {
    let harness = Harness::plain();
    let scoped = harness.call(
        2,
        "transactive_who_knows",
        json!({
            "records": transactive_seed(),
            "query": "deploy ops",
            "scope_kind": "agent",
        }),
    );
    assert_eq!(
        harness.payload(&scoped),
        json!({"matches": [{"owner": "alice", "score": 0.5}], "count": 1})
    );
    let limited = harness.call(
        3,
        "transactive_who_knows",
        json!({
            "records": reversed(&transactive_seed()),
            "query": "deploy ops",
            "limit": 2,
        }),
    );
    assert_eq!(
        harness.payload(&limited),
        json!({
            "matches": [
                {"owner": "alice", "score": 0.5},
                {"owner": "carol", "score": 0.5},
            ],
            "count": 2,
        })
    );
    let empty = harness.call(
        4,
        "transactive_who_knows",
        json!({"records": transactive_seed(), "query": "   "}),
    );
    assert_eq!(harness.payload(&empty), json!({"matches": [], "count": 0}));
}

#[test]
fn transactive_who_knows_validation_errors_come_back_as_structured_results() {
    let harness = Harness::plain();
    let mut duplicated = transactive_seed();
    duplicated
        .as_array_mut()
        .expect("array")
        .push(json!({"id": "r1", "owner": "erin", "scope_kind": "user"}));
    let cases: Vec<(Value, &str)> = vec![
        (json!({"records": transactive_seed()}), "query"),
        (json!({"query": "deploy ops"}), "records"),
        (json!({"records": transactive_seed(), "query": 5}), "string"),
        (
            json!({"records": transactive_seed(), "query": "deploy ops", "scope_kind": "banana"}),
            "scope_kind",
        ),
        (
            json!({"records": transactive_seed(), "query": "deploy ops", "limit": 0}),
            "limit",
        ),
        (
            json!({"records": duplicated, "query": "deploy ops"}),
            "duplicate",
        ),
        (
            json!({"records": [{"id": "r9", "owner": "zed", "scope_kind": "user",
                                "topics": [5]}],
                   "query": "x"}),
            "topics",
        ),
    ];
    for (index, (arguments, needle)) in cases.into_iter().enumerate() {
        let response = harness.call(index as i64 + 2, "transactive_who_knows", arguments.clone());
        let message = harness.structured_error(&response);
        assert!(
            message.contains(needle),
            "expected {needle:?} in {message:?} for {arguments}"
        );
    }
}

// --- schema_derive --------------------------------------------------------------

fn schema_seed() -> Value {
    json!([
        {"id": "e1", "title": "Deploy log", "tags": ["Deploy Ops"],
         "content": "deploy ops pipeline deploy"},
        {"id": "e2", "title": "Ops log", "tags": ["deploy-ops"],
         "content": "ops pipeline runs deploy ops"},
        {"id": "e3", "title": "Kitchen", "tags": ["kitchen"],
         "content": "unrelated"},
        {"id": "e4", "title": "Solo", "tags": ["lonely"],
         "content": "lonely item"},
    ])
}

#[test]
fn schema_derive_returns_the_exact_shape_from_seeded_episodes() {
    let harness = Harness::plain();
    let response = harness.call(2, "schema_derive", json!({"episodes": schema_seed()}));
    assert_eq!(
        harness.payload(&response),
        json!({
            "schemas": [{
                "id": "schema:deploy-ops",
                "topic": "Deploy Ops",
                "gist": "deploy ops pipeline runs",
                "source_ids": ["e1", "e2"],
                "tags": ["Deploy Ops", "deploy-ops"],
                "token_count": 4,
                "gist_coverage": 1.0,
            }],
            "count": 1,
        })
    );
}

#[test]
fn schema_derive_honours_min_support_max_gist_tokens_and_is_deterministic() {
    let harness = Harness::plain();
    let cut = harness.call(
        2,
        "schema_derive",
        json!({"episodes": schema_seed(), "max_gist_tokens": 2}),
    );
    let cut_payload = harness.payload(&cut);
    assert_eq!(cut_payload["count"], 1);
    let schema = &cut_payload["schemas"][0];
    assert_eq!(schema["gist"], "deploy ops");
    assert_eq!(schema["token_count"], 2);
    let coverage = schema["gist_coverage"].as_f64().expect("coverage");
    assert!((coverage - 6.0 / 9.0).abs() < 1e-9, "coverage {coverage}");

    let starved = harness.call(
        3,
        "schema_derive",
        json!({"episodes": schema_seed(), "min_support": 3}),
    );
    assert_eq!(
        harness.payload(&starved),
        json!({"schemas": [], "count": 0})
    );

    let reversed_order = harness.call(
        4,
        "schema_derive",
        json!({"episodes": reversed(&schema_seed())}),
    );
    let default_again = harness.call(5, "schema_derive", json!({"episodes": schema_seed()}));
    assert_eq!(
        harness.payload(&reversed_order),
        harness.payload(&default_again)
    );
}

#[test]
fn schema_derive_validation_errors_come_back_as_structured_results() {
    let harness = Harness::plain();
    let mut duplicated = schema_seed();
    duplicated
        .as_array_mut()
        .expect("array")
        .push(json!({"id": "e1", "title": "dup", "content": "y"}));
    let cases: Vec<(Value, &str)> = vec![
        (json!({}), "episodes"),
        (json!({"episodes": "abc"}), "array"),
        (
            json!({"episodes": [{"id": "e1", "content": "x", "tags": []}]}),
            "title",
        ),
        (
            json!({"episodes": schema_seed(), "min_support": -1}),
            "min_support",
        ),
        (
            json!({"episodes": schema_seed(), "max_gist_tokens": 0}),
            "max_gist_tokens",
        ),
        (json!({"episodes": duplicated}), "duplicate"),
    ];
    for (index, (arguments, needle)) in cases.into_iter().enumerate() {
        let response = harness.call(index as i64 + 2, "schema_derive", arguments.clone());
        let message = harness.structured_error(&response);
        assert!(
            message.contains(needle),
            "expected {needle:?} in {message:?} for {arguments}"
        );
    }
}

// --- the curation tools are read-only -------------------------------------------

#[test]
fn the_curation_tools_write_nothing() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook");
    let before = harness.server.state().stats().expect("stats");
    let before_fingerprint = before["content_fingerprint"].clone();
    let before_rows = before["rows"].clone();

    for (name, arguments) in [
        (
            "prospective_due",
            json!({"intentions": prospective_seed(), "now": PROSPECTIVE_NOW}),
        ),
        (
            "transactive_who_knows",
            json!({"records": transactive_seed(), "query": "deploy ops"}),
        ),
        ("schema_derive", json!({"episodes": schema_seed()})),
    ] {
        let response = harness.call(1, name, arguments);
        assert!(response.get("result").is_some(), "{name}: {response}");
    }

    let after = harness.server.state().stats().expect("stats");
    assert_eq!(after["content_fingerprint"], before_fingerprint);
    assert_eq!(after["rows"], before_rows);
}
