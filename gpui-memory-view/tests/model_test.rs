//! Behavior tests for the memory graph model: loading, validation,
//! deterministic ordering, filters, selection/hover state and counts.
//! All assertions go through the public API on a realistic seeded fixture.

use rhizoma_view::model::*;

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates")
}

fn count_nodes(m: &MemoryGraphModel, f: impl Fn(&Node) -> bool) -> usize {
    m.nodes().iter().filter(|n| f(n)).count()
}

/// The seeded corpus of `design/memory-view/GPUI-NOTES.md` §8.
#[test]
fn fixture_loads_with_design_corpus_shape() {
    let m = model();
    assert_eq!(m.nodes().len(), 16, "16 nodes");
    assert_eq!(m.edges().len(), 15, "15 edges");

    assert_eq!(count_nodes(&m, |n| n.kind == Kind::Semantic), 7);
    assert_eq!(count_nodes(&m, |n| n.kind == Kind::Episodic), 3);
    assert_eq!(count_nodes(&m, |n| n.kind == Kind::Procedural), 4);
    assert_eq!(count_nodes(&m, |n| n.kind == Kind::Relational), 2);

    assert_eq!(count_nodes(&m, |n| n.layer == Layer::L0), 1);
    assert_eq!(count_nodes(&m, |n| n.layer == Layer::L1), 2);
    assert_eq!(count_nodes(&m, |n| n.layer == Layer::L2), 7);
    assert_eq!(count_nodes(&m, |n| n.layer == Layer::L3), 2);
    assert_eq!(count_nodes(&m, |n| n.layer == Layer::L4), 2);
    assert_eq!(count_nodes(&m, |n| n.layer == Layer::L5), 2);

    assert_eq!(count_nodes(&m, |n| n.state == State::Superseded), 1);
    assert_eq!(count_nodes(&m, |n| n.state == State::Flagged), 1);
    assert_eq!(count_nodes(&m, |n| n.state == State::Current), 14);
    assert_eq!(
        m.nodes()
            .iter()
            .find(|n| n.state == State::Superseded)
            .map(|n| n.id.as_str()),
        Some("mem_0296")
    );
    assert_eq!(
        m.nodes()
            .iter()
            .find(|n| n.state == State::Flagged)
            .map(|n| n.id.as_str()),
        Some("mem_0445")
    );

    // One closed edge and one conflict, exactly as the design corpus.
    assert_eq!(
        m.edges()
            .iter()
            .filter(|e| e.invalid_at.is_some())
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>(),
        vec!["e03"]
    );
    assert_eq!(
        m.edges()
            .iter()
            .filter(|e| e.verdict.is_some())
            .map(|e| (
                e.id.as_str(),
                e.verdict.as_deref(),
                e.from.as_str(),
                e.to.as_str()
            ))
            .collect::<Vec<_>>(),
        vec![("e03", Some("temporal_change"), "mem_0417", "mem_0296")]
    );
}

#[test]
fn deterministic_ordering() {
    let m = model();

    // Nodes: (layer, kind order, salience desc, id asc).
    let expected_nodes: Vec<&str> = {
        let mut v: Vec<&Node> = m.nodes().iter().collect();
        v.sort_by(|a, b| {
            a.layer
                .index()
                .cmp(&b.layer.index())
                .then(a.kind.order().cmp(&b.kind.order()))
                .then(
                    b.salience
                        .partial_cmp(&a.salience)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
                .then(a.id.cmp(&b.id))
        });
        v.iter().map(|n| n.id.as_str()).collect()
    };
    let actual_nodes: Vec<&str> = m.nodes().iter().map(|n| n.id.as_str()).collect();
    assert_eq!(actual_nodes, expected_nodes);

    // Edges: (from, to, rel, id).
    let keyed: Vec<(&str, &str, &str, &str)> = m
        .edges()
        .iter()
        .map(|e| {
            (
                e.from.as_str(),
                e.to.as_str(),
                e.rel.as_str(),
                e.id.as_str(),
            )
        })
        .collect();
    let mut keyed_sorted = keyed.clone();
    keyed_sorted.sort();
    assert_eq!(keyed, keyed_sorted, "edges sorted by (from, to, rel, id)");

    // Re-parsing the same JSON yields the same ordering.
    let m2 = model();
    assert_eq!(
        m2.nodes().iter().map(|n| &n.id).collect::<Vec<_>>(),
        m.nodes().iter().map(|n| &n.id).collect::<Vec<_>>()
    );

    // Shuffling the input array order does not change the sorted output.
    let mut shuffled = serde_json::from_str::<serde_json::Value>(FIXTURE).unwrap();
    let nodes = shuffled["nodes"].as_array_mut().unwrap();
    // Deterministic shuffle: reverse.
    let mut rev: Vec<serde_json::Value> = nodes.clone();
    rev.reverse();
    *nodes = rev;
    let m3 = MemoryGraphModel::from_json_str(&shuffled.to_string()).unwrap();
    assert_eq!(
        m3.nodes().iter().map(|n| &n.id).collect::<Vec<_>>(),
        m.nodes().iter().map(|n| &n.id).collect::<Vec<_>>()
    );
}

fn invalid(json: &str) -> bool {
    MemoryGraphModel::from_json_str(json).is_err()
}

/// Schema-id contract (rhizoma-rebrand T4): the parser accepts the
/// canonical `rhizoma-view/1` and the legacy `jai-memory-view/1` so an old
/// exported view still loads, and rejects any other id. A document without
/// the optional `schema` key keeps loading.
#[test]
fn schema_id_accepts_canonical_and_legacy_and_rejects_unknown() {
    let node = r#"{"id":"mem_1","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}"#;
    let graph = |schema: &str| format!(r#"{{"schema":"{schema}","nodes":[{node}],"edges":[]}}"#);

    assert!(
        MemoryGraphModel::from_json_str(&graph("rhizoma-view/1")).is_ok(),
        "the canonical schema id must load"
    );
    assert!(
        MemoryGraphModel::from_json_str(&graph("jai-memory-view/1")).is_ok(),
        "the legacy schema id must keep loading"
    );
    assert!(
        MemoryGraphModel::from_json_str(&graph("other-view/1")).is_err(),
        "an unknown schema id must be rejected"
    );
    assert!(
        MemoryGraphModel::from_json_str(&format!(r#"{{"nodes":[{node}],"edges":[]}}"#)).is_ok(),
        "a document without a schema key must keep loading"
    );
}

#[test]
fn validation_rejects_bad_graphs() {
    let node = |id: &str, salience: f64| {
        format!(
            r#"{{"id":"{id}","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":{salience},"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}}"#
        )
    };
    let graph = |nodes: &str, edges: &str| format!(r#"{{"nodes":[{nodes}],"edges":[{edges}]}}"#);

    let ok = node("mem_1", 0.5);
    let two_nodes = format!("{},{}", ok, node("mem_2", 0.6));
    assert!(!invalid(&graph(&ok, "")), "a valid single-node graph loads");

    // Duplicate node ids.
    assert!(invalid(&graph(&format!("{},{}", ok, ok), "")));
    // Duplicate edge ids.
    assert!(invalid(&graph(
        &two_nodes,
        r#"{"id":"e1","from":"mem_1","to":"mem_2","rel":"r","weight":0.5,"valid_from":"2026-01-01"},{"id":"e1","from":"mem_2","to":"mem_1","rel":"r","weight":0.5,"valid_from":"2026-01-01"}"#
    )));
    // Unknown edge endpoint.
    assert!(invalid(&graph(
        &ok,
        r#"{"id":"e1","from":"mem_1","to":"mem_9","rel":"r","weight":0.5,"valid_from":"2026-01-01"}"#
    )));
    // Self-loop.
    assert!(invalid(&graph(
        &ok,
        r#"{"id":"e1","from":"mem_1","to":"mem_1","rel":"r","weight":0.5,"valid_from":"2026-01-01"}"#
    )));
    // Out-of-range metrics.
    assert!(invalid(&graph(&node("mem_1", 1.2), "")), "salience > 1");
    assert!(invalid(&graph(&node("mem_1", -0.1), "")), "salience < 0");
    assert!(invalid(&graph(
        r#"{"id":"mem_1","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":-1.5,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}"#,
        ""
    ),));
    assert!(invalid(&graph(
        r#"{"id":"mem_1","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":1.4,"valid_from":"2026-01-01","created":"2026-01-01"}"#,
        ""
    ),));
    assert!(invalid(&graph(
        r#"{"id":"mem_1","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"trust":2.0,"valid_from":"2026-01-01","created":"2026-01-01"}"#,
        ""
    ),));
    // Edge weight out of range.
    assert!(invalid(&graph(
        &two_nodes,
        r#"{"id":"e1","from":"mem_1","to":"mem_2","rel":"r","weight":1.2,"valid_from":"2026-01-01"}"#
    )));
    // Empty id.
    assert!(invalid(&graph(
        r#"{"id":"","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}"#,
        ""
    )));
    // Unknown vocabulary (serde level).
    assert!(invalid(&graph(
        r#"{"id":"mem_1","kind":"mythical","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}"#,
        ""
    )));
    // Edge `kind` is accepted as an alias of `rel`.
    let alias_graph = graph(
        &two_nodes,
        r#"{"id":"e1","from":"mem_1","to":"mem_2","kind":"relates_to","weight":0.5,"valid_from":"2026-01-01"}"#,
    );
    let alias_res = MemoryGraphModel::from_json_str(&alias_graph);
    assert!(
        alias_res.is_ok(),
        "alias failed: {:?}\ngraph: {alias_graph}",
        alias_res.err()
    );
}

#[test]
fn filter_by_layer_kind_state_and_salience() {
    let m = model();

    let f = Filter {
        layers: [Layer::L2].into_iter().collect(),
        kinds: [Kind::Semantic].into_iter().collect(),
        states: [State::Current].into_iter().collect(),
        min_salience: Some(0.8),
        ..Default::default()
    };
    let ids: Vec<&str> = f.visible_nodes(&m).iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["mem_0417"]);

    // Empty filter sets mean "all".
    let all = Filter::default();
    assert_eq!(all.visible_nodes(&m).len(), 16);
    assert_eq!(all.visible_edges(&m).len(), 15);

    // Layer filter hides nodes and their incident edges.
    let l2 = Filter {
        layers: [Layer::L2].into_iter().collect(),
        ..Default::default()
    };
    assert_eq!(l2.visible_nodes(&m).len(), 7);
    let edge_ids: Vec<&str> = l2.visible_edges(&m).iter().map(|e| e.id.as_str()).collect();
    assert_eq!(edge_ids, vec!["e05", "e03", "e09"]);

    // Salience minimum.
    let sal = Filter {
        min_salience: Some(0.85),
        ..Default::default()
    };
    let ids: Vec<&str> = sal
        .visible_nodes(&m)
        .iter()
        .map(|n| n.id.as_str())
        .collect();
    assert_eq!(ids, vec!["mem_0417", "mem_0303", "mem_0309"]);
}

#[test]
fn search_matches_id_title_content_and_tags() {
    let m = model();

    // Content substring, case-insensitive.
    let q = Filter {
        query: Some("ENDPOINT".into()),
        ..Default::default()
    };
    let mut ids: Vec<&str> = q.visible_nodes(&m).iter().map(|n| n.id.as_str()).collect();
    ids.sort();
    assert_eq!(ids, vec!["mem_0296", "mem_0417"]);

    // Id substring (mem_0445 appears in no other node's id/title/content/tags).
    let q = Filter {
        query: Some("mem_0445".into()),
        ..Default::default()
    };
    assert_eq!(
        q.visible_nodes(&m)
            .iter()
            .map(|n| n.id.as_str())
            .collect::<Vec<_>>(),
        vec!["mem_0445"]
    );

    // Tag substring.
    let q = Filter {
        query: Some("reproducibilidad".into()),
        ..Default::default()
    };
    assert_eq!(
        q.visible_nodes(&m)
            .iter()
            .map(|n| n.id.as_str())
            .collect::<Vec<_>>(),
        vec!["mem_0301"]
    );

    // Zero matches.
    let q = Filter {
        query: Some("no-existe-nunca".into()),
        ..Default::default()
    };
    assert!(q.visible_nodes(&m).is_empty());
    assert!(q.visible_edges(&m).is_empty());
}

#[test]
fn scope_filter_matches_exactly_on_given_keys() {
    let m = model();

    let f = Filter {
        scope: Some(Scope {
            project: Some("ai_suite".into()),
            ..Default::default()
        }),
        ..Default::default()
    };
    let ids: Vec<&str> = f.visible_nodes(&m).iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["mem_0304"]);

    let f = Filter {
        scope: Some(Scope {
            project: Some("nope".into()),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(f.visible_nodes(&m).is_empty());

    // No scope filter: everything stays visible, including scope-less nodes.
    assert_eq!(Filter::default().visible_nodes(&m).len(), 16);
}

#[test]
fn selection_and_hover_state() {
    let mut ix = Interaction::default();
    assert_eq!(ix.selected, None);
    assert_eq!(ix.hovered, None);

    assert!(ix.select(Some("mem_0417".into())));
    assert_eq!(ix.selected.as_deref(), Some("mem_0417"));
    assert!(
        !ix.select(Some("mem_0417".into())),
        "same selection is not a change"
    );

    assert!(ix.hover(Some("mem_0296".into())));
    assert_eq!(ix.hovered.as_deref(), Some("mem_0296"));
    assert!(!ix.hover(Some("mem_0296".into())));

    ix.clear();
    assert_eq!(ix.selected, None);
    assert_eq!(ix.hovered, None);
}

#[test]
fn status_counts_for_the_status_bar() {
    let c = model().status_counts();
    assert_eq!(
        c,
        StatusCounts {
            nodes: 16,
            edges: 15,
            superseded: 1,
            flagged: 1,
            invalidated_edges: 1,
            conflict_edges: 1,
        }
    );
}
#[test]
fn filter_toggle_helpers_report_changes() {
    let m = model();
    let mut f = Filter::default();
    assert!(!f.is_active());

    // First toggle activates only that item (an empty set means "all").
    assert!(f.toggle_layer(Layer::L2));
    assert_eq!(f.visible_nodes(&m).len(), 7);

    // The same toggle removes it again; an empty set means all visible.
    assert!(f.toggle_layer(Layer::L2));
    assert!(f.layers.is_empty());
    assert!(!f.is_active());
    assert_eq!(f.visible_nodes(&m).len(), 16);

    // Kind ∧ state: semantic ∧ current = 6 (mem_0296 is the superseded semantic).
    assert!(f.toggle_kind(Kind::Semantic));
    assert!(f.toggle_state(State::Current));
    assert_eq!(f.visible_nodes(&m).len(), 6);

    // Salience minimum narrows to the single 0.92 semantic.
    assert!(f.set_min_salience(Some(0.9)));
    let ids: Vec<&str> = f.visible_nodes(&m).iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["mem_0417"]);

    // Query: case-insensitive substring; unchanged query reports false.
    assert!(f.set_query(Some("MEM_0417".into())));
    assert!(f.is_active());
    assert_eq!(f.visible_nodes(&m).len(), 1);
    assert!(
        !f.set_query(Some("mem_0417".into())),
        "case-folded query is unchanged"
    );
    f.set_query(None);
    assert!(f.query.is_none());

    // Clear resets every criterion.
    f.toggle_kind(Kind::Episodic);
    f.set_min_salience(Some(0.5));
    f.set_query(Some("x".into()));
    f.clear();
    assert!(!f.is_active());
    assert!(f.layers.is_empty() && f.kinds.is_empty() && f.states.is_empty());
    assert_eq!(f.min_salience, None);
    assert_eq!(f.query, None);
    assert_eq!(f.visible_nodes(&m).len(), 16);
}

#[test]
fn visible_counts_track_the_filter() {
    let m = model();

    let all = Filter::default();
    let c = all.visible_counts(&m);
    assert_eq!(c.nodes, 16);
    assert_eq!(c.edges, 15);
    assert_eq!(c.total_nodes, 16);
    assert_eq!(c.total_edges, 15);

    let l2 = Filter {
        layers: [Layer::L2].into_iter().collect(),
        ..Default::default()
    };
    let c = l2.visible_counts(&m);
    assert_eq!(c.nodes, 7);
    assert_eq!(c.edges, 3); // e05, e03, e09
    assert_eq!(c.total_nodes, 16);
    assert_eq!(c.total_edges, 15);
}
