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
    assert!(
        !response.body.contains("http://"),
        "no external http assets"
    );
    assert!(
        !response.body.contains("https://"),
        "no external https assets"
    );
    assert!(
        response.body.contains("/api/"),
        "the page reads the local API"
    );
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
    assert_eq!(
        ids,
        vec!["ep-1", "ep-2", "ep-3"],
        "chronological by created_at then id"
    );
    for row in rows {
        assert!(
            row.get("content").is_none(),
            "the list never carries stored content"
        );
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
    assert_eq!(
        ids,
        vec!["ep-2", "ep-3"],
        "limit and offset page the filtered rows"
    );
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
            assert!(
                row.get(key).is_some(),
                "timeline key `{key}` missing: {row}"
            );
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
    assert_eq!(
        rows[0]["invalidated_at"],
        serde_json::json!(1_800_000_000_000_i64)
    );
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
    assert!(
        payload["backups_dir"]
            .as_str()
            .is_some_and(|dir| dir.ends_with("backups"))
    );
    let bundles = payload["bundles"].as_array().expect("bundles");
    assert_eq!(bundles.len(), 1);
    assert_eq!(bundles[0]["name"], "bundle.zip");
    assert_eq!(bundles[0]["size_bytes"], 8);
    assert!(
        bundles[0]["modified_at"]
            .as_str()
            .is_some_and(|stamp| stamp.ends_with('Z'))
    );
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
    assert!(
        payload["reason"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty())
    );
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
    assert!(
        bundle["disclosure"]
            .as_str()
            .is_some_and(|text| text.to_lowercase().contains("keyword"))
    );
    assert_eq!(bundle["max_tokens"], 100);
    assert!(
        bundle["tokens_used"]
            .as_u64()
            .is_some_and(|used| used <= 100)
    );
    let items = bundle["items"].as_array().expect("items");
    assert!(!items.is_empty());
    for item in items {
        assert!(
            item["tokens"].as_u64().is_some(),
            "each item carries its token share"
        );
    }
    assert!(
        bundle["text"]
            .as_str()
            .is_some_and(|text| text.contains("deployment"))
    );

    let response = harness.get("/api/context?query=deployment&max_tokens=0");
    assert_eq!(response.status, 200);
    let bundle = response.json();
    assert_eq!(bundle["items"].as_array().map(Vec::len), Some(0));
    assert_eq!(bundle["tokens_used"], 0);

    let response = harness.get("/api/context?query=deployment&max_tokens=lots");
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "max_tokens must be an integer, got 'lots'"
    );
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
            payload["reason"]
                .as_str()
                .is_some_and(|reason| !reason.is_empty()),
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
    assert!(
        payload["disclosure"]
            .as_str()
            .is_some_and(|text| text.contains("smart_search"))
    );
    assert_eq!(payload["terms"], serde_json::json!(["deployment"]));
    assert_eq!(payload["has_vectors"], false);
    assert!(
        payload["vector_disclosure"]
            .as_str()
            .is_some_and(|text| text.contains("keyword-only"))
    );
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
    let ids: Vec<&str> = nodes
        .iter()
        .map(|node| node["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["rec-a", "rec-b"], "canonical node order");

    let closed_kinds = ["semantic", "episodic", "procedural", "relational"];
    for node in nodes {
        assert!(
            node["kind"]
                .as_str()
                .is_some_and(|kind| closed_kinds.contains(&kind))
        );
        assert!(node["layer"].is_string());
        assert!(node["state"].is_string());
        assert!(node["title"].is_string());
        assert!(node["content"].is_string());
        assert!(
            node["salience"]
                .as_f64()
                .is_some_and(|value| (0.0..=1.0).contains(&value))
        );
        assert!(
            node["valence"]
                .as_f64()
                .is_some_and(|value| (-1.0..=1.0).contains(&value))
        );
        assert!(
            node["confidence"]
                .as_f64()
                .is_some_and(|value| (0.0..=1.0).contains(&value))
        );
        assert!(
            node["valid_from"]
                .as_str()
                .is_some_and(|stamp| stamp.ends_with('Z'))
        );
        assert!(
            node["created"]
                .as_str()
                .is_some_and(|stamp| stamp.ends_with('Z'))
        );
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

#[test]
fn all_fifteen_studio_views_answer_over_a_populated_store() {
    let harness = Harness::read_only();
    let mut first = episodic(
        "ep-1",
        "deployment runbook: blue-green rollback steps",
        AGENT,
        Scope::Global,
        CREATED_MS,
    );
    first.tags.insert("ops".to_string());
    harness.seed(&first);
    let mut related = episodic(
        "ep-2",
        "gardening notes about tomatoes",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    );
    related.tags.insert("garden".to_string());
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
    harness
        .state
        .engine()
        .invalidate(&agent(AGENT), &mem_id("ep-2"), ts(1_800_000_000_000))
        .expect("invalidation succeeds");

    let views: [(&str, &[&str]); 15] = [
        (
            "dashboard",
            &[
                "/api/stats",
                "/api/system",
                "/api/config",
                "/api/episodes?limit=5",
            ],
        ),
        ("episodes", &["/api/episodes", "/api/episodes/ep-1"]),
        ("graph", &["/api/graph"]),
        ("timeline", &["/api/timeline"]),
        ("search", &["/api/search?query=deployment&top_k=10"]),
        (
            "why-retrieved",
            &["/api/retrieval-explain?query=deployment&max_items=5"],
        ),
        ("provenance", &["/api/provenance/ep-1"]),
        ("contradictions", &["/api/contradictions"]),
        ("config", &["/api/config"]),
        ("stats", &["/api/stats"]),
        ("system", &["/api/system"]),
        (
            "gaia",
            &[
                "/api/gaia/status",
                "/api/gaia/review",
                "/api/gaia/quarantine",
                "/api/gaia/trace",
                "/api/gaia/decisions",
                "/api/gaia/comparison?key=ep-1",
            ],
        ),
        ("backups", &["/api/backups"]),
        ("agent-network", &["/api/agent-network"]),
        ("context", &["/api/context?query=deployment&max_tokens=200"]),
    ];
    assert_eq!(views.len(), 15, "the studio publishes fifteen views");

    for (view, routes) in views {
        for route in routes {
            let response = harness.get(route);
            assert_eq!(response.status, 200, "view {view} route {route}");
            assert!(
                response
                    .header("content-type")
                    .is_some_and(|value| value.starts_with("application/json")),
                "view {view} route {route} answers JSON"
            );
            let payload = response.json();
            assert!(
                payload.is_object() || payload.is_array(),
                "view {view} route {route} returns structured data"
            );
            assert!(
                !payload.to_string().contains("no route:"),
                "view {view} route {route} is routable"
            );
        }
    }

    let graph = harness.get("/api/graph").json();
    assert_eq!(graph["nodes"].as_array().map(Vec::len), Some(2));
    assert_eq!(graph["edges"].as_array().map(Vec::len), Some(1));
    let contradictions = harness.get("/api/contradictions").json();
    assert_eq!(contradictions.as_array().map(Vec::len), Some(1));
    let agent_network = harness.get("/api/agent-network").json();
    assert_eq!(agent_network["available"], true);
    let gaia = harness.get("/api/gaia/status").json();
    assert_eq!(gaia["available"], false);
}

#[test]
fn episode_paging_filters_and_search_cover_the_explorer_over_a_populated_store() {
    let harness = Harness::read_only();
    for (index, (id, content, tag)) in [
        ("ep-1", "deployment runbook", "ops"),
        ("ep-2", "deployment checklist", "ops"),
        ("ep-3", "gardening notes", "garden"),
        ("ep-4", "deployment garden hybrid", "garden"),
        ("ep-5", "unrelated ledger", ""),
    ]
    .into_iter()
    .enumerate()
    {
        let mut record = episodic(
            id,
            content,
            AGENT,
            Scope::Global,
            CREATED_MS + (index as i64 * 1_000),
        );
        if !tag.is_empty() {
            record.tags.insert(tag.to_string());
        }
        harness.seed(&record);
    }

    let rows = harness.get("/api/episodes?limit=2&offset=2").json();
    let ids: Vec<&str> = rows
        .as_array()
        .expect("page rows")
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["ep-3", "ep-4"]);
    assert!(
        rows.as_array()
            .unwrap()
            .iter()
            .all(|row| row.get("content").is_none())
    );

    let rows = harness.get("/api/episodes?q=deployment&tag=ops").json();
    let ids: Vec<&str> = rows
        .as_array()
        .expect("filtered rows")
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["ep-1", "ep-2"]);

    let rows = harness.get("/api/episodes?offset=10").json();
    assert_eq!(rows, serde_json::json!([]));

    let search = harness.get("/api/search?query=deployment&top_k=10").json();
    let results = search["results"].as_array().expect("search results");
    assert_eq!(results.len(), 3);
    assert!(results.iter().all(|hit| hit["id"] != "ep-3"));
    let scores: Vec<f64> = results
        .iter()
        .map(|hit| hit["hybrid_score"].as_f64().expect("hybrid score"))
        .collect();
    assert!(
        scores.windows(2).all(|pair| pair[0] >= pair[1]),
        "hybrid_score is the only ordering key: {scores:?}"
    );
}

#[test]
fn why_retrieved_answers_the_operator_question_and_carries_a_redacted_trace() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-title",
        "Deployment runbook alpha",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    harness.seed(&episodic(
        "rec-body",
        "first line\nsecond line mentions deployment",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    harness.seed(&episodic(
        "rec-other",
        "gardening notes about tomatoes",
        AGENT,
        Scope::Global,
        CREATED_MS + 2_000,
    ));

    let response = harness.get("/api/retrieval-explain?query=deployment&max_items=10");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["path"], "keyword-only");
    assert!(
        payload["disclosure"]
            .as_str()
            .is_some_and(|text| text.contains("keyword") && text.contains("smart_search"))
    );
    assert_eq!(payload["has_vectors"], false);
    assert_eq!(payload["matched"], 2);
    assert_eq!(payload["returned"], 2);
    assert_eq!(payload["capped"], false);
    assert!(payload["timing_ms"]["candidates"].is_number());
    assert!(payload["timing_ms"]["scoring"].is_number());
    assert!(payload["timing_ms"]["ranking"].is_number());
    assert!(payload["plan_trace"]["rule_id"].is_string());
    assert!(payload["plan_trace"]["strategies"].is_array());

    let items = payload["items"].as_array().expect("items");
    assert_eq!(items.len(), 2);
    let title_item = items
        .iter()
        .find(|item| item["id"] == "rec-title")
        .expect("title match");
    assert_eq!(title_item["rank"], 1);
    assert_eq!(title_item["score"], 2.0);
    assert_eq!(title_item["evidence"][0]["term"], "deployment");
    assert_eq!(title_item["evidence"][0]["in_title"], true);
    assert_eq!(title_item["evidence"][0]["in_content"], true);
    let body_item = items
        .iter()
        .find(|item| item["id"] == "rec-body")
        .expect("content match");
    assert_eq!(body_item["rank"], 2);
    assert_eq!(body_item["score"], 1.0);
    assert_eq!(body_item["evidence"][0]["in_title"], false);
    assert_eq!(body_item["evidence"][0]["in_content"], true);
    assert_eq!(body_item["score_bar"], 0.5);

    let trace = &payload["retrieval_trace"];
    assert_eq!(trace["schema"], "rhizoma-trace/1");
    assert!(
        trace["disclosure"]
            .as_str()
            .is_some_and(|text| text.contains("keyword-only"))
    );
    assert_eq!(trace["has_vectors"], false);
    let stages = trace["stages"].as_array().expect("trace stages");
    let names: Vec<&str> = stages
        .iter()
        .map(|stage| stage["stage"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["candidates", "scoring", "ranking"]);
    for stage in stages {
        assert!(stage["latency_ms"].as_f64().is_some_and(|ms| ms >= 0.0));
        assert!(stage["count"].as_u64().is_some());
        assert!(stage["scores"].is_array());
    }
    let scoring = stages
        .iter()
        .find(|stage| stage["stage"] == "scoring")
        .expect("scoring stage");
    assert!(
        scoring["scores"]
            .as_array()
            .unwrap()
            .iter()
            .any(|score| score["id"] == "rec-body")
    );
    assert_eq!(trace["counts"]["matched"], 2);
    assert_eq!(trace["counts"]["returned"], 2);
    assert_eq!(trace["counts"]["capped"], 0);
    assert_eq!(
        trace["query_digest"].as_str().map(str::len),
        Some(16),
        "the query is stored as a hex digest"
    );

    let rendered = trace.to_string();
    for forbidden in [
        "Deployment runbook alpha",
        "first line",
        "second line",
        "gardening notes",
        "tomatoes",
        "deployment",
    ] {
        assert!(
            !rendered.contains(forbidden),
            "the trace artifact leaked content {forbidden:?}: {rendered}"
        );
    }
    assert!(trace.get("title").is_none());
    assert!(trace.get("content").is_none());
}

#[test]
fn retrieval_trace_route_returns_only_the_redacted_artifact_and_validates_bounds() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook: blue-green rollback",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/retrieval-trace?query=deployment&max_items=5");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["schema"], "rhizoma-trace/1");
    assert!(payload["query_digest"].as_str().is_some_and(|digest| {
        digest.len() == 16 && digest.chars().all(|ch| ch.is_ascii_hexdigit())
    }));
    assert_eq!(payload["has_vectors"], false);
    assert!(
        payload["disclosure"]
            .as_str()
            .is_some_and(|text| text.contains("keyword-only"))
    );
    assert_eq!(payload["counts"]["matched"], 1);
    assert_eq!(payload["counts"]["returned"], 1);
    assert!(
        payload["stages"]
            .as_array()
            .is_some_and(|stages| stages.len() == 3)
    );
    assert!(payload.get("items").is_none());
    assert!(payload.get("title").is_none());
    assert!(payload.get("content").is_none());
    let rendered = payload.to_string();
    assert!(!rendered.contains("deployment runbook"));
    assert!(!rendered.contains("blue-green"));

    let missing = harness.get("/api/retrieval-trace");
    assert_eq!(missing.status, 400);
    assert_eq!(missing.error(), "missing query");

    let zero = harness.get("/api/retrieval-trace?query=deployment&max_items=0");
    assert_eq!(zero.status, 400);
    assert_eq!(zero.error(), "max_items must be within 1..100, got 0");

    let too_many = harness.get("/api/retrieval-trace?query=deployment&max_items=101");
    assert_eq!(too_many.status, 400);
    assert_eq!(too_many.error(), "max_items must be within 1..100, got 101");
}

#[test]
fn retrieval_explain_caps_results_and_the_trace_records_the_capped_count() {
    let harness = Harness::read_only();
    for (index, id) in ["rec-a", "rec-b", "rec-c"].into_iter().enumerate() {
        harness.seed(&episodic(
            id,
            "deployment runbook notes",
            AGENT,
            Scope::Global,
            CREATED_MS + (index as i64 * 1_000),
        ));
    }

    let payload = harness
        .get("/api/retrieval-explain?query=deployment&max_items=1")
        .json();
    assert_eq!(payload["matched"], 3);
    assert_eq!(payload["returned"], 1);
    assert_eq!(payload["capped"], true);
    assert_eq!(payload["items"].as_array().map(Vec::len), Some(1));
    let trace = &payload["retrieval_trace"];
    assert_eq!(trace["counts"]["matched"], 3);
    assert_eq!(trace["counts"]["returned"], 1);
    assert_eq!(trace["counts"]["capped"], 1);
    let scoring = trace["stages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|stage| stage["stage"] == "scoring")
        .expect("scoring stage");
    assert_eq!(scoring["count"], 3);
    let ranking = trace["stages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|stage| stage["stage"] == "ranking")
        .expect("ranking stage");
    assert_eq!(ranking["count"], 1);
}

#[test]
fn metrics_route_exports_bounded_counts_and_digests_without_content() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-secret",
        "TOP-SECRET-RECORD-CONTENT-1234567890",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let first = harness.get("/api/stats");
    assert_eq!(first.status, 200);
    let query_response = harness.get("/api/retrieval-explain?query=SECRETQUERYVALUE-abcdef123456");
    assert_eq!(query_response.status, 200);

    let response = harness.get("/api/metrics");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["schema"], "rhizoma-metrics/1");
    assert_eq!(payload["local_only"], true);
    assert_eq!(payload["export_enabled"], false);
    assert_eq!(payload["capacity"], 64);
    assert!(
        payload["entries"]
            .as_u64()
            .is_some_and(|entries| entries <= 64)
    );
    assert!(
        payload["counts"]["http_requests_total"]
            .as_u64()
            .is_some_and(|count| count >= 2)
    );
    assert!(
        payload["counts"]["observability_events_total"]
            .as_u64()
            .is_some_and(|count| count >= 2)
    );
    assert!(
        payload["digests"]["last_http_path"]
            .as_str()
            .is_some_and(|digest| digest.len() == 16)
    );
    assert!(
        payload["digests"]["last_retrieval_query"]
            .as_str()
            .is_some_and(|digest| digest.len() == 16)
    );

    let rendered = response.body;
    for forbidden in [
        "TOP-SECRET-RECORD-CONTENT-1234567890",
        "SECRETQUERYVALUE-abcdef123456",
    ] {
        assert!(
            !rendered.contains(forbidden),
            "the metrics export leaked {forbidden:?}"
        );
    }
}

#[test]
fn doctor_route_reports_local_only_redacted_diagnostics_and_store_counts() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "DOCTOR-FORBIDDEN-CONTENT-0987654321",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/doctor");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["schema"], "rhizoma-doctor/1");
    assert_eq!(payload["ok"], true);
    let observability = &payload["observability"];
    assert_eq!(observability["local_only"], true);
    assert_eq!(observability["export_enabled"], false);
    assert_eq!(observability["redaction"], "by-construction");
    assert_eq!(observability["exporter"], "none");
    assert_eq!(observability["network"], "none");
    assert_eq!(observability["max_field_bytes"], 512);
    assert_eq!(observability["max_message_bytes"], 2048);

    let checks = payload["checks"].as_array().expect("doctor checks");
    let names: Vec<&str> = checks
        .iter()
        .map(|check| check["name"].as_str().unwrap())
        .collect();
    for required in [
        "local_only",
        "export_disabled",
        "field_bound",
        "message_bound",
        "redaction",
        "exporter",
        "network",
        "store_present",
        "admin_gate",
        "metrics_registry",
        "retrieval_trace",
    ] {
        assert!(
            names.contains(&required),
            "doctor check {required} is present: {names:?}"
        );
    }
    assert!(checks.iter().all(|check| check["ok"] == true));
    assert_eq!(payload["store"]["rows"], 1);
    assert_eq!(payload["store"]["schema_version"], 1);
    assert_eq!(payload["store"]["present"], true);
    assert_eq!(payload["routes"]["metrics"], "/api/metrics");
    assert_eq!(payload["routes"]["doctor"], "/api/doctor");
    assert_eq!(payload["routes"]["retrieval_trace"], "/api/retrieval-trace");

    let rendered = response.body;
    assert!(
        !rendered.contains("DOCTOR-FORBIDDEN-CONTENT-0987654321"),
        "doctor diagnostics leaked record content"
    );
}

#[test]
fn doctor_route_over_admin_session_discloses_admin_without_the_token() {
    let harness = Harness::admin();
    let token = harness.token().to_string();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let response = harness.get("/api/doctor");
    assert_eq!(response.status, 200);
    let payload = response.json();
    assert_eq!(payload["ok"], true);
    assert_eq!(payload["server"]["read_only"], false);
    assert_eq!(
        payload["server"]["methods"],
        serde_json::json!(["GET", "POST"])
    );
    assert!(
        !response.body.contains(&token),
        "the admin token leaked through /api/doctor"
    );
    assert!(!response.body.contains("RHIZOMA_"));
}

#[test]
fn export_view_emits_canonical_schema_and_v1_alias_matches_the_audited_route() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    let audited = harness.get("/api/export/view");
    assert_eq!(audited.status, 200);
    let alias = harness.get("/v1/export/view");
    assert_eq!(
        alias.status, 200,
        "the additive /v1/export/view alias is served"
    );
    let document = audited.json();
    assert_eq!(document["schema"], "rhizoma-view/1");
    assert_eq!(
        alias.json(),
        document,
        "both export routes return the same document"
    );

    let system = harness.get("/api/system").json();
    let export = &system["export"];
    assert_eq!(export["route"], "/api/export/view");
    assert_eq!(export["alias"], "/v1/export/view");
    assert_eq!(export["schema"], "rhizoma-view/1");
    assert_eq!(export["legacy_schema_accepted"], "jai-memory-view/1");
    let note = export["note"].as_str().expect("export compat note");
    assert!(note.contains("/api/export/view"));
    assert!(note.contains("/v1/export/view"));
    assert!(note.contains("jai-memory-view/1"));
    assert!(note.contains("rhizoma-view/1"));
    assert!(note.contains("no audited /api/* route is removed"));
}

/// The export memo pin (T5, S1/S2): repeated exports with no write are O(1)
/// memo hits — byte-identical to the fresh computation and without a
/// recompute — and any store write invalidates the memo so the next export
/// recomputes and still carries the frozen document shape (schema id, top
/// level keys, node keys, canonical order).
#[test]
fn export_view_memoizes_by_the_write_counter_with_byte_identical_hits() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));

    // The first export is a miss: the full computation runs once.
    let first = harness.get("/api/export/view");
    assert_eq!(first.status, 200);
    let metrics = harness.get("/api/metrics").json();
    assert_eq!(
        metrics["counts"]["export_view_cache_misses_total"], 1,
        "the first export computes the document"
    );
    assert_eq!(
        metrics["counts"]["export_view_cache_hits_total"]
            .as_u64()
            .unwrap_or(0),
        0,
        "a counter that never fired is absent from the bounded registry"
    );

    // Repeated exports with no write: O(1) hits, byte-identical bodies and
    // no recompute (the miss counter stays at 1).
    for hits in 1..=3 {
        let again = harness.get("/api/export/view");
        assert_eq!(again.status, 200);
        assert_eq!(
            again.body, first.body,
            "a memo hit is byte-identical to the fresh computation"
        );
        let metrics = harness.get("/api/metrics").json();
        assert_eq!(
            metrics["counts"]["export_view_cache_hits_total"], hits,
            "hit {hits} is served from the memo"
        );
        assert_eq!(
            metrics["counts"]["export_view_cache_misses_total"], 1,
            "a hit never recomputes"
        );
    }

    // A write invalidates the memo: the next export recomputes (a miss) and
    // still carries the frozen document shape with the new record.
    harness.seed(&episodic(
        "rec-b",
        "rollback checklist",
        AGENT,
        Scope::Global,
        CREATED_MS + 1_000,
    ));
    let after_write = harness.get("/api/export/view");
    assert_eq!(after_write.status, 200);
    let document = after_write.json();
    assert_eq!(
        document["schema"], "rhizoma-view/1",
        "the export schema id is a pin"
    );
    let object = document.as_object().expect("document object");
    for key in ["schema", "nodes", "edges", "gaia"] {
        assert!(
            object.contains_key(key),
            "the frozen top-level key '{key}' survives the recompute"
        );
    }
    let nodes = document["nodes"].as_array().expect("nodes");
    let ids: Vec<&str> = nodes
        .iter()
        .map(|node| node["id"].as_str().expect("node id"))
        .collect();
    assert_eq!(
        ids,
        vec!["rec-a", "rec-b"],
        "the recompute carries the new record in canonical order"
    );
    for node in nodes {
        for key in [
            "id",
            "kind",
            "layer",
            "state",
            "title",
            "content",
            "salience",
            "valence",
            "confidence",
            "valid_from",
            "created",
            "tags",
        ] {
            assert!(
                node.get(key).is_some(),
                "the frozen node key '{key}' survives the recompute"
            );
        }
    }
    let metrics = harness.get("/api/metrics").json();
    assert_eq!(
        metrics["counts"]["export_view_cache_misses_total"], 2,
        "the write forced a recompute"
    );
    assert_eq!(metrics["counts"]["export_view_cache_hits_total"], 3);
}

#[test]
fn studio_views_over_an_empty_store_remain_honest() {
    let harness = Harness::read_only();

    for (path, expectation) in [
        ("/api/episodes", serde_json::json!([])),
        ("/api/timeline", serde_json::json!([])),
        ("/api/contradictions", serde_json::json!([])),
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        assert_eq!(response.json(), expectation, "{path}");
    }
    let graph = harness.get("/api/graph").json();
    assert_eq!(graph["nodes"], serde_json::json!([]));
    assert_eq!(graph["edges"], serde_json::json!([]));
    let network = harness.get("/api/agent-network").json();
    assert_eq!(network["available"], false);
    assert!(
        network["reason"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty())
    );
    let provenance = harness.get("/api/provenance/absent").json();
    assert_eq!(provenance["entries"], serde_json::json!([]));
    assert!(provenance["memory"].is_null());
    let export = harness.get("/api/export/view").json();
    assert_eq!(export["schema"], "rhizoma-view/1");
    assert_eq!(export["nodes"], serde_json::json!([]));
    let explain = harness
        .get("/api/retrieval-explain?query=deployment")
        .json();
    assert_eq!(explain["matched"], 0);
    assert_eq!(explain["returned"], 0);
    assert_eq!(explain["items"], serde_json::json!([]));
    assert_eq!(
        explain["retrieval_trace"]["stages"]
            .as_array()
            .map(Vec::len),
        Some(3)
    );
    let doctor = harness.get("/api/doctor").json();
    assert_eq!(doctor["ok"], true);
    assert_eq!(doctor["store"]["rows"], 0);
}

#[test]
fn new_observability_routes_answer_read_only_json() {
    let harness = Harness::read_only();
    harness.seed(&episodic(
        "rec-a",
        "deployment runbook",
        AGENT,
        Scope::Global,
        CREATED_MS,
    ));
    for path in [
        "/api/metrics",
        "/api/doctor",
        "/api/retrieval-trace?query=deployment",
        "/v1/export/view",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        assert_eq!(
            response.header("content-type"),
            Some("application/json; charset=utf-8"),
            "{path}"
        );
        assert!(response.header("cache-control") == Some("no-store"));
    }
}

#[test]
fn metrics_counts_are_deterministic_across_identical_request_sequences() {
    let first = Harness::read_only();
    let second = Harness::read_only();
    for harness in [&first, &second] {
        assert_eq!(harness.get("/api/stats").status, 200);
        assert_eq!(harness.get("/api/export/view").status, 200);
    }
    let first_metrics = first.get("/api/metrics").json();
    let second_metrics = second.get("/api/metrics").json();
    assert_eq!(first_metrics, second_metrics);
    assert_eq!(first_metrics["counts"]["http_requests_total"], 2);
}
