//! The active-read boundary over the canonical store: the append-only closing
//! version that `rhiz remember --undo` writes (status `Purged`) never surfaces
//! in an active read path (`/api/search`, `search_with`, `find_related`,
//! `build_context`, episode list, graph, stats, export view), while the
//! bi-temporal history keeps it for the timeline, provenance, contradictions
//! and as-of readbacks.

mod common;

use common::{AGENT, CREATED_MS, Harness, agent, episodic, mem_id, ts};
use rhizoma_domain::Scope;
use rhizoma_server::service::{CandidateRow, FindRelatedRequest, ScopeFilter};
use serde_json::{Value, json};

/// The purge instant, after every seeded write.
const PURGED_AT_MS: i64 = 1_800_000_000_000;

/// One active record and one purged record, both matching `deployment`.
fn seeded_harness() -> Harness {
    let harness = Harness::admin();
    harness.seed(&episodic(
        "keep-active",
        "deployment runbook active notes",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "goes-purged",
        "deployment runbook purged notes",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    let deleted = harness
        .state
        .engine()
        .delete(&agent(AGENT), &mem_id("goes-purged"), ts(PURGED_AT_MS))
        .expect("purge succeeds");
    assert!(deleted, "the purge appended its closing version");
    harness
}

fn strings(values: impl Iterator<Item = String>) -> Vec<String> {
    values.collect()
}

fn result_ids(payload: &Value) -> Vec<String> {
    strings(
        payload["results"]
            .as_array()
            .expect("results array")
            .iter()
            .map(|hit| hit["id"].as_str().expect("hit id").to_string()),
    )
}

fn item_ids(payload: &Value) -> Vec<String> {
    strings(
        payload["items"]
            .as_array()
            .expect("items array")
            .iter()
            .map(|item| item["id"].as_str().expect("item id").to_string()),
    )
}

#[test]
fn a_purged_record_never_surfaces_in_an_active_read_path() {
    let harness = seeded_harness();

    // GET /api/search (the service `search`).
    let response = harness.get("/api/search?query=deployment&top_k=10");
    assert_eq!(response.status, 200);
    assert_eq!(
        result_ids(&response.json()),
        vec!["keep-active".to_string()],
        "a purged record is absent from /api/search: {}",
        response.body
    );

    // POST /api/context (the service `build_context`).
    let response = harness.admin_post(
        "/api/context",
        r#"{"query":"deployment","max_tokens":400,"top_k":10}"#,
    );
    assert_eq!(response.status, 200);
    let bundle = response.json();
    assert!(
        !bundle["text"]
            .as_str()
            .expect("bundle text")
            .contains("purged notes"),
        "a purged record is absent from build_context: {}",
        response.body
    );
    let bundle_item_ids: Vec<String> = bundle["items"]
        .as_array()
        .expect("items array")
        .iter()
        .map(|item| item["id"].as_str().expect("item id").to_string())
        .collect();
    assert!(bundle_item_ids.iter().all(|id| id != "goes-purged"));
    assert!(bundle_item_ids.iter().any(|id| id == "keep-active"));

    // GET /api/context (the Studio keyword context preview).
    let response = harness.get("/api/context?query=deployment&max_tokens=400");
    assert_eq!(response.status, 200);
    assert_eq!(
        item_ids(&response.json()),
        vec!["keep-active".to_string()],
        "a purged record is absent from the context preview: {}",
        response.body
    );

    // The `find_related` service call: the canonical corpus excludes it.
    let request = FindRelatedRequest {
        obs_id: "probe".to_string(),
        content: Some("deployment runbook active notes".to_string()),
        corpus: None,
        top_k: 10,
        scope: None,
    };
    let related = harness
        .state
        .find_related(&request)
        .expect("find_related answers");
    let related_ids: Vec<String> = strings(
        related
            .rows
            .iter()
            .map(|row| row.id.as_str().to_string()),
    );
    assert_eq!(
        related_ids,
        vec!["keep-active".to_string()],
        "a purged record is absent from find_related"
    );

    // A purged observation no longer resolves as the target either.
    let request = FindRelatedRequest {
        obs_id: "goes-purged".to_string(),
        content: None,
        corpus: None,
        top_k: 10,
        scope: None,
    };
    let related = harness
        .state
        .find_related(&request)
        .expect("find_related answers");
    assert!(related.rows.is_empty());
    assert_eq!(
        related.degraded_reason,
        Some(rhizoma_server::service::RelatedDegradedReason::ContentUnresolved)
    );

    // The scope-filtered `search_with` path and its caller pool.
    let scope = ScopeFilter::parse("smart_search", &agent(AGENT), Some(&json!({"scope": "global"})))
        .expect("valid filter");
    let result = harness
        .state
        .search_with("deployment", 10, None, scope.as_ref())
        .expect("scope search answers");
    let scoped_ids: Vec<String> = strings(
        result
            .results
            .iter()
            .map(|hit| hit.id.as_str().to_string()),
    );
    assert_eq!(
        scoped_ids,
        vec!["keep-active".to_string()],
        "a purged record is absent from the scope-filtered search_with path"
    );
    let pool = vec![
        CandidateRow {
            id: mem_id("goes-purged"),
            title: "purged".to_string(),
            content: "deployment runbook purged notes".to_string(),
        },
        CandidateRow {
            id: mem_id("keep-active"),
            title: "active".to_string(),
            content: "deployment runbook active notes".to_string(),
        },
    ];
    let result = harness
        .state
        .search_with("deployment", 10, Some(&pool), scope.as_ref())
        .expect("pool search answers");
    let pool_ids: Vec<String> = strings(
        result
            .results
            .iter()
            .map(|hit| hit.id.as_str().to_string()),
    );
    assert_eq!(
        pool_ids,
        vec!["keep-active".to_string()],
        "a purged canonical row in a caller pool is absent from search_with"
    );

    // /api/episodes lists active records only.
    let rows = harness.get("/api/episodes").json();
    let episode_ids: Vec<&str> = rows
        .as_array()
        .expect("episode rows")
        .iter()
        .map(|row| row["id"].as_str().expect("episode id"))
        .collect();
    assert_eq!(episode_ids, vec!["keep-active"]);

    // /api/graph nodes come from active records only.
    let graph = harness.get("/api/graph").json();
    let node_ids: Vec<&str> = graph["nodes"]
        .as_array()
        .expect("graph nodes")
        .iter()
        .map(|node| node["id"].as_str().expect("node id"))
        .collect();
    assert_eq!(node_ids, vec!["keep-active"]);

    // /api/stats counts active rows only.
    let stats = harness.get("/api/stats").json();
    assert_eq!(stats["rows"], 1);
    assert_eq!(stats["kinds"]["episodic"], 1);
    assert_eq!(stats["status"], json!({"active": 1}));

    // /api/export/view exports the active record only.
    let document = harness.get("/api/export/view").json();
    let exported_ids: Vec<&str> = document["nodes"]
        .as_array()
        .expect("export nodes")
        .iter()
        .map(|node| node["id"].as_str().expect("node id"))
        .collect();
    assert_eq!(exported_ids, vec!["keep-active"]);

    // /api/retrieval-explain ranks active records only.
    let explain = harness.get("/api/retrieval-explain?query=deployment").json();
    assert_eq!(item_ids(&explain), vec!["keep-active".to_string()]);

    // /api/agent-network derives its distributions from active records only.
    let network = harness.get("/api/agent-network").json();
    assert_eq!(network["rows"], 1);
}

#[test]
fn the_purged_record_stays_in_the_timeline_provenance_and_as_of_history() {
    let harness = seeded_harness();

    // Timeline: the temporal readback still lists the purged record.
    let timeline = harness.get("/api/timeline").json();
    let timeline_ids: Vec<&str> = timeline
        .as_array()
        .expect("timeline rows")
        .iter()
        .map(|row| row["id"].as_str().expect("timeline id"))
        .collect();
    assert_eq!(timeline_ids, vec!["keep-active", "goes-purged"]);

    // Provenance: the attributed chain keeps the purge contribution.
    let payload = harness.get("/api/provenance/goes-purged").json();
    assert_eq!(payload["id"], "goes-purged");
    let entries = payload["entries"].as_array().expect("provenance entries");
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["operation"], "create");
    assert_eq!(entries[1]["operation"], "purge");
    assert_eq!(payload["memory"]["status"], "purged");

    // Contradictions: the history readback reports the closed record.
    let rows = harness.get("/api/contradictions").json();
    let row = rows
        .as_array()
        .expect("contradiction rows")
        .iter()
        .find(|row| row["id"] == "goes-purged")
        .expect("the purged record from the bi-temporal history");
    assert_eq!(row["status"], "purged");
    assert_eq!(row["invalidated_at"], json!(PURGED_AT_MS));

    // The single-episode readback keeps returning the closed record.
    let response = harness.get("/api/episodes/goes-purged");
    assert_eq!(response.status, 200);
    assert_eq!(response.json()["status"], "purged");

    // As-of history: the version known before the purge is still readable.
    let historical = harness
        .state
        .store()
        .get(&mem_id("goes-purged"), Some(PURGED_AT_MS - 1))
        .expect("as-of read succeeds")
        .expect("the record existed at that instant");
    assert_eq!(historical.status, rhizoma_domain::MemoryStatus::Active);
    assert_eq!(historical.content, "deployment runbook purged notes");
}
