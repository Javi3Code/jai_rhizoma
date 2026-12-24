//! Studio read route checklist over real store data: page, episodes, graph,
//! timeline, contradictions, provenance, backups, agent network, context
//! preview, retrieval explanation, export view and the honest Gaia
//! unavailability.

mod common;

use common::{AGENT, CREATED_MS, Harness, agent, episodic, mem_id, source, ts};
use rhizoma_domain::{Relation, RelationKind, Scope};

#[test]
fn studio_page_is_self_contained_html() {
    let harness = Harness::read_only();
    let response = harness.get("/");
    assert_eq!(response.status, 200);
    assert!(
        response
            .header("content-type")
            .is_some_and(|value| value.starts_with("text/html")),
        "the page is served as HTML"
    );
    assert!(response.body.to_ascii_lowercase().contains("<html"));
    assert!(!response.body.contains("http://"), "no external http assets");
    assert!(!response.body.contains("https://"), "no external https assets");
    assert!(response.body.contains("/api/"), "the page reads the local API");
}

#[test]
fn episodes_are_listed_without_content_and_support_paging_and_filters() {
    let harness = Harness::read_only();
    let mut first = episodic(
        "ep-1",
        "deployment notes for the release",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );
    first.tags.insert("ops".to_string());
    harness.seed(&first);
    let mut second = episodic(
        "ep-2",
        "gardening notes about tomatoes",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    );
    second.tags.insert("garden".to_string());
    harness.seed(&second);
    harness.seed(&episodic(
        "ep-3",
        "deployment checklist follow-up",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    ));

    let response = harness.get("/api/episodes");
    assert_eq!(response.status, 200);
    let rows = response.json();
    let rows = rows.as_array().expect("episode list");
    let ids: Vec<&str> = rows.iter().map(|row| row["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["ep-1", "ep-2", "ep-3"], "chronological by created_at then id");
    for row in rows {
        assert!(row.get("content").is_none(), "the list never carries stored content");
        assert!(row.get("kind").is_some());
        assert!(row.get("created_at").is_some());
    }

    let rows = harness.get("/api/episodes?q=deployment").json();
    let ids: Vec<&str> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["ep-1", "ep-3"], "q is a literal substring filter");

    let rows = harness.get("/api/episodes?tag=ops").json();
    let ids: Vec<&str> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["ep-1"], "tag is an exact tag filter");

    let rows = harness.get("/api/episodes?limit=2&offset=1").json();
    let ids: Vec<&str> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["ep-2", "ep-3"], "limit and offset page the filtered rows");
}

#[test]
fn episode_detail_returns_the_full_record_or_a_404() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "ep-1",
        "deployment notes",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/episodes/ep-1");
    assert_eq!(response.status, 200);
    assert_eq!(response.json()["content"], "deployment notes");

    let response = harness.get("/api/episodes/nope");
    assert_eq!(response.status, 404);
    assert_eq!(response.error(), "unknown episode: nope");

    let response = harness.get("/api/episodes/");
    assert_eq!(response.status, 404);
    assert_eq!(response.error(), "missing episode id");
}

#[test]
fn graph_nodes_come_from_records_and_edges_from_their_relations() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "ep-1",
        "deployment notes",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    let mut related = episodic(
        "ep-2",
        "rollback checklist",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    );
    related.relations.push(
        Relation::new(
            mem_id("ep-2"),
            mem_id("ep-1"),
            RelationKind::Mentions,
            0.75,
            source(),
        )
        .expect("valid relation"),
    );
    harness.seed(&related);

    let response = harness.get("/api/graph");
    assert_eq!(response.status, 200);
    let graph = response.json();
    let nodes = graph["nodes"].as_array().expect("nodes");
    assert_eq!(nodes.len(), 2);
    assert!(nodes.iter().all(|node| node["id"].is_string()));
    let edges = graph["edges"].as_array().expect("edges");
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0]["src"], "ep-2");
    assert_eq!(edges[0]["dst"], "ep-1");
    assert_eq!(edges[0]["kind"], "mentions");
    assert_eq!(edges[0]["weight"], 0.75);
}

#[test]
fn timeline_is_chronological_with_the_dated_fields() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "ep-2",
        "later memory",
        AGENT,
        Scope::Global,
        CREATED_MS + 5_000,
    ));
    harness.seed(&episodic(
        "ep-1",
        "earlier memory",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/timeline");
    assert_eq!(response.status, 200);
    let rows = response.json();
    let rows = rows.as_array().expect("timeline rows");
    let ids: Vec<&str> = rows.iter().map(|row| row["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["ep-1", "ep-2"]);
    assert_eq!(rows[0]["created_at"], CREATED_MS);
    for row in rows {
        for key in ["id", "created_at", "updated_at", "valid_from"] {
            assert!(row.get(key).is_some(), "timeline key `{key}` missing: {row}");
        }
    }
}

#[test]
fn contradictions_report_invalidated_records_from_the_bi_temporal_history() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "ep-1",
        "deployment notes",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/contradictions");
    assert_eq!(response.status, 200);
    assert_eq!(response.json(), serde_json::json!([]));

    let invalidated = harness
        .state
        .engine()
        .invalidate(&agent(AGENT), &mem_id("ep-1"), ts(1_800_000_000_000))
        .expect("invalidation succeeds");
    assert!(invalidated);

    let response = harness.get("/api/contradictions");
    assert_eq!(response.status, 200);
    let rows = response.json();
    let rows = rows.as_array().expect("contradiction rows");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "ep-1");
    assert_eq!(rows[0]["status"], "superseded");
    assert_eq!(rows[0]["invalidated_at"], serde_json::json!(1_800_000_000_000_i64));
}

#[test]
fn provenance_filters_the_attributed_chain_by_id() {
    let harness = Harness::admin();
    let record = episodic(
        "rec-1",
        "deployment notes",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );
    harness.admin_post("/api/records", &serde_json::to_string(&record).unwrap());
    let mut updated = record.clone();
    updated.content = "deployment notes v2".to_string();
    harness.admin_post("/api/records", &serde_json::to_string(&updated).unwrap());

    let response = harness.get("/api/provenance/rec-1");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["id"], "rec-1");
    let entries = payload["entries"].as_array().expect("entries");
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["operation"], "create");
    assert_eq!(entries[1]["operation"], "update");
    assert_eq!(entries[0]["actor"], AGENT);
    assert_eq!(payload["source"]["system"], "rhizoma");
    assert_eq!(payload["memory"]["content"], "deployment notes v2");

    let response = harness.get("/api/provenance/nope");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["id"], "nope");
    assert_eq!(payload["entries"], serde_json::json!([]));
    assert!(payload["memory"].is_null());
}

#[test]
fn backups_list_the_bundles_in_the_backups_directory() {
    let harness = Harness::read_only();
    let backups = harness.dir.path().join("backups");
    std::fs::create_dir_all(&backups).expect("create backups dir");
    std::fs::write(backups.join("bundle.zip"), b"zipbytes").expect("write bundle");

    let response = harness.get("/api/backups");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert!(payload["backups_dir"]
        .as_str()
        .is_some_and(|dir| dir.ends_with("backups")));
    let bundles = payload["bundles"].as_array().expect("bundles");
    assert_eq!(bundles.len(), 1);
    assert_eq!(bundles[0]["name"], "bundle.zip");
    assert_eq!(bundles[0]["size_bytes"], 8);
    assert!(bundles[0]["modified_at"]
        .as_str()
        .is_some_and(|stamp| stamp.ends_with('Z')));
    assert_eq!(payload["known_kinds"], serde_json::json!([]));

    let empty = Harness::read_only();
    let payload = empty.get("/api/backups").json();
    assert_eq!(payload["bundles"], serde_json::json!([]));
}

#[test]
fn agent_network_derives_scope_distributions_from_the_stored_records() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "ep-1",
        "deployment notes",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    let mut private = episodic(
        "ep-2",
        "private notes for atlas",
        "atlas",
        Scope::Private(agent("atlas")),
        CREATED_MS + 1_000,
    );
    private.tags.insert("atlas-topic".to_string());
    harness.seed_as("atlas", &private);

    let response = harness.get("/api/agent-network");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["available"], true);
    assert!(payload["reason"].is_null());
    assert_eq!(payload["rows"], 2);
    assert_eq!(payload["agents"]["local"], 1);
    assert_eq!(payload["agents"]["atlas"], 1);
    assert_eq!(payload["visibility"]["global"], 1);
    assert_eq!(payload["visibility"]["private"], 1);
    let owners = payload["transactive"]["owners"].as_array().expect("owners");
    assert_eq!(owners.len(), 2);
    let atlas = owners
        .iter()
        .find(|owner| owner["owner"] == "atlas")
        .expect("atlas owner entry");
    assert_eq!(atlas["memories"], 1);
    assert_eq!(atlas["topics"], serde_json::json!(["atlas-topic"]));

    let empty = Harness::read_only();
    let payload = empty.get("/api/agent-network").json();
    assert_eq!(payload["available"], false);
    assert!(payload["reason"].as_str().is_some_and(|reason| !reason.is_empty()));
}

#[test]
fn context_preview_is_the_keyword_ranked_packing_and_discloses_it() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook: blue-green rollback steps",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/context?query=deployment&max_tokens=100");
    assert_eq!(response.status, 200);
    let bundle = response.json();
    assert_eq!(bundle["query"], "deployment");
    assert_eq!(bundle["path"], "keyword-only");
    assert!(bundle["disclosure"]
        .as_str()
        .is_some_and(|text| text.to_lowercase().contains("keyword")));
    assert_eq!(bundle["max_tokens"], 100);
    assert!(bundle["tokens_used"].as_u64().is_some_and(|used| used <= 100));
    let items = bundle["items"].as_array().expect("items");
    assert!(!items.is_empty());
    for item in items {
        assert!(item["tokens"].as_u64().is_some(), "each item carries its token share");
    }
    assert!(bundle["text"].as_str().is_some_and(|text| text.contains("deployment")));

    let response = harness.get("/api/context?query=deployment&max_tokens=0");
    assert_eq!(response.status, 200);
    let bundle = response.json();
    assert_eq!(bundle["items"].as_array().map(Vec::len), Some(0));
    assert_eq!(bundle["tokens_used"], 0);

    let response = harness.get("/api/context?query=deployment&max_tokens=lots");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "max_tokens must be an integer, got 'lots'");
}

#[test]
fn gaia_read_views_report_unavailable_honestly_without_inventing_data() {
    let harness = Harness::read_only();
    for path in [
        "/api/gaia/status",
        "/api/gaia/review",
        "/api/gaia/quarantine",
        "/api/gaia/trace",
        "/api/gaia/decisions",
        "/api/gaia/comparison?key=ep-1",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        let payload = response.json();
        assert_eq!(payload["available"], false, "{path}");
        assert!(
            payload["reason"].as_str().is_some_and(|reason| !reason.is_empty()),
            "{path} names the reason"
        );
    }
}

#[test]
fn retrieval_explain_ranks_by_keyword_evidence_and_discloses_the_keyword_path() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook: blue-green rollback steps",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "rec-b",
        "gardening notes about tomatoes",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));

    let response = harness.get("/api/retrieval-explain?query=deployment&max_items=5");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["query"], "deployment");
    assert_eq!(payload["path"], "keyword-only");
    assert!(payload["disclosure"]
        .as_str()
        .is_some_and(|text| text.contains("smart_search")));
    assert_eq!(payload["terms"], serde_json::json!(["deployment"]));
    assert_eq!(payload["has_vectors"], false);
    assert!(payload["vector_disclosure"]
        .as_str()
        .is_some_and(|text| text.contains("keyword-only")));
    assert_eq!(payload["matched"], 1);
    assert_eq!(payload["returned"], 1);
    assert_eq!(payload["capped"], false);

    let items = payload["items"].as_array().expect("items");
    assert_eq!(items.len(), 1);
    let item = &items[0];
    assert_eq!(item["id"], "rec-a");
    assert!(item["score"].as_f64().is_some_and(|score| score > 0.0));
    assert_eq!(item["score_bar"], 1.0);
    assert_eq!(item["rank"], 1);
    assert_eq!(item["score"], 2.0, "one point per matched column");
    assert_eq!(item["matched_terms"][0]["term"], "deployment");
    assert_eq!(item["matched_terms"][0]["in_title"], true);
    assert_eq!(item["matched_terms"][0]["in_content"], true);
    assert_eq!(item["evidence"][0]["term"], "deployment");
    assert_eq!(item["evidence"][0]["score"], 2);
    assert!(item["timing_ms"]["scoring"].is_number());

    assert!(payload["plan_id"].is_string());
    assert!(payload["plan_trace"]["rule_id"].is_string());
    assert!(payload["degraded_reasons"].is_array());

    let response = harness.get("/api/retrieval-explain");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "missing query");

    let response = harness.get("/api/retrieval-explain?query=deployment&max_items=0");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "max_items must be within 1..100, got 0");

    let response = harness.get("/api/retrieval-explain?query=deployment&max_items=many");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "max_items must be an integer, got 'many'");
}

#[test]
fn export_view_builds_a_valid_rhizoma_view_document_from_the_records() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-b",
        "deployment runbook\nsecond line",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    let mut first = episodic(
        "rec-a",
        "rollback checklist",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );
    first.tags.insert("ops".to_string());
    harness.seed(&first);

    let response = harness.get("/api/export/view");
    assert_eq!(response.status, 200);
    let document = response.json();
    assert_eq!(document["schema"], "rhizoma-view/1");
    assert_eq!(document["edges"], serde_json::json!([]));
    let nodes = document["nodes"].as_array().expect("nodes");
    assert_eq!(nodes.len(), 2);
    let ids: Vec<&str> = nodes.iter().map(|node| node["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["rec-a", "rec-b"], "canonical node order");

    let closed_kinds = ["semantic", "episodic", "procedural", "relational"];
    for node in nodes {
        assert!(node["kind"].as_str().is_some_and(|kind| closed_kinds.contains(&kind)));
        assert!(node["layer"].is_string());
        assert!(node["state"].is_string());
        assert!(node["title"].is_string());
        assert!(node["content"].is_string());
        assert!(node["salience"].as_f64().is_some_and(|value| (0.0..=1.0).contains(&value)));
        assert!(node["valence"].as_f64().is_some_and(|value| (-1.0..=1.0).contains(&value)));
        assert!(node["confidence"].as_f64().is_some_and(|value| (0.0..=1.0).contains(&value)));
        assert!(node["valid_from"].as_str().is_some_and(|stamp| stamp.ends_with('Z')));
        assert!(node["created"].as_str().is_some_and(|stamp| stamp.ends_with('Z')));
        assert!(node["tags"].is_array());
    }
    let rec_b = nodes
        .iter()
        .find(|node| node["id"] == "rec-b")
        .expect("rec-b node");
    assert_eq!(rec_b["title"], "deployment runbook");
    assert_eq!(rec_b["content"], "deployment runbook\nsecond line");
    assert_eq!(rec_b["kind"], "episodic");
    assert_eq!(rec_b["state"], "current");
    let rec_a = nodes
        .iter()
        .find(|node| node["id"] == "rec-a")
        .expect("rec-a node");
    assert_eq!(rec_a["tags"], serde_json::json!(["ops"]));
}
