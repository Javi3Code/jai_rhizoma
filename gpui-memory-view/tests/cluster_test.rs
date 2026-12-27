//! G4 behavior tests: the no-relations aggregation. When the store carries
//! no edges the graph is a point cloud; clusters (kind × layer, with
//! counts and the day range) replace it, deterministically. Pure — no
//! window needed.

use rhizoma_view::cluster::{cluster_radius, clusters, clusters_by_day};
use rhizoma_view::model::{Kind, Layer, MemoryGraphModel, Node};

fn node(id: &str, kind: Kind, layer: Layer, created: &str) -> Node {
    Node {
        id: id.into(),
        kind,
        layer,
        state: rhizoma_view::model::State::Current,
        title: "t".into(),
        content: "c".into(),
        salience: 0.5,
        valence: 0.0,
        confidence: 0.9,
        trust: None,
        scope: None,
        valid_from: created.into(),
        invalid_at: None,
        created: created.into(),
        source_path: None,
        hash: None,
        ingested_at: None,
        recorded_via: None,
        history: vec![],
        tags: vec![],
    }
}

fn nodes(list: &[Node]) -> Vec<&Node> {
    list.iter().collect()
}

/// The homogeneous migrated store: 935 semantic L3 records, one day, no
/// relations — one cluster carrying the whole count.
#[test]
fn homogeneous_corpus_is_one_cluster() {
    let list: Vec<Node> = (0..935)
        .map(|i| {
            node(
                &format!("n{i}"),
                Kind::Semantic,
                Layer::L3,
                "1970-01-01T00:00:00.000Z",
            )
        })
        .collect();
    let cs = clusters(&nodes(&list));
    assert_eq!(cs.len(), 1, "one kind × layer cluster");
    assert_eq!(cs[0].kind, Kind::Semantic);
    assert_eq!(cs[0].layer, Layer::L3);
    assert_eq!(cs[0].count, 935);
    assert_eq!(cs[0].label, "semantic · L3");
    assert_eq!(cs[0].first_day.as_deref(), Some("1970-01-01"));
    assert_eq!(cs[0].last_day.as_deref(), Some("1970-01-01"));
}

/// A diverse corpus aggregates into one cluster per (kind, layer), in the
/// design order (kind, then layer), each with its count and day range.
#[test]
fn diverse_corpus_clusters_by_kind_and_layer() {
    let list = vec![
        node("a", Kind::Semantic, Layer::L2, "2025-12-01T00:00:00Z"),
        node("b", Kind::Semantic, Layer::L2, "2026-06-15T00:00:00Z"),
        node("c", Kind::Semantic, Layer::L3, "2026-01-10T00:00:00Z"),
        node("d", Kind::Episodic, Layer::L2, "2026-03-03T00:00:00Z"),
    ];
    let cs = clusters(&nodes(&list));
    assert_eq!(cs.len(), 3);
    // Design order: semantic L2, semantic L3, episodic L2.
    assert_eq!(
        cs.iter().map(|c| c.label.as_str()).collect::<Vec<_>>(),
        vec!["semantic · L2", "semantic · L3", "episodic · L2"]
    );
    assert_eq!(cs[0].count, 2);
    assert_eq!(cs[0].first_day.as_deref(), Some("2025-12-01"));
    assert_eq!(cs[0].last_day.as_deref(), Some("2026-06-15"));
    assert_eq!(cs[1].count, 1);
    assert_eq!(cs[2].count, 1);
}

/// The day grouping: one entry per calendar day, ordered by day.
#[test]
fn day_grouping_is_ordered_and_counted() {
    let list = vec![
        node("a", Kind::Semantic, Layer::L2, "2025-12-01T00:00:00Z"),
        node("b", Kind::Episodic, Layer::L2, "2025-12-01T12:00:00Z"),
        node("c", Kind::Semantic, Layer::L3, "2026-01-05T00:00:00Z"),
    ];
    let days = clusters_by_day(&nodes(&list));
    assert_eq!(days.len(), 2);
    assert_eq!(days[0].day, "2025-12-01");
    assert_eq!(days[0].count, 2);
    assert_eq!(days[1].day, "2026-01-05");
    assert_eq!(days[1].count, 1);
}

/// Unparseable instants contribute to the count but not to the day range.
#[test]
fn unparseable_instants_stay_counted() {
    let list = vec![
        node("a", Kind::Semantic, Layer::L2, "2025-12-01T00:00:00Z"),
        node("b", Kind::Semantic, Layer::L2, "garbage"),
    ];
    let cs = clusters(&nodes(&list));
    assert_eq!(cs.len(), 1);
    assert_eq!(cs[0].count, 2);
    assert_eq!(cs[0].first_day.as_deref(), Some("2025-12-01"));
    assert_eq!(cs[0].last_day.as_deref(), Some("2025-12-01"));
}

/// The bubble radius scales with the count (sqrt) and stays readable:
/// small clusters are small bubbles, huge ones clamp.
#[test]
fn cluster_radius_scales_and_clamps() {
    assert!(cluster_radius(1) < cluster_radius(100));
    assert!(cluster_radius(100) < cluster_radius(935));
    assert!(cluster_radius(935) <= 44.0);
    assert!(cluster_radius(10_000) <= 44.0, "clamped at 10k");
    assert!(cluster_radius(1) >= 8.0);
}

/// The model-level helper: the real export shape (0 edges) aggregates.
#[test]
fn model_without_edges_aggregates() {
    let m = MemoryGraphModel::from_json_str(
        r#"{"nodes":[
            {"id":"a","kind":"semantic","layer":"L3","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2025-12-01","created":"2025-12-01"},
            {"id":"b","kind":"semantic","layer":"L3","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}
        ],"edges":[]}"#,
    )
    .expect("graph");
    assert!(m.edges().is_empty(), "the no-relations precondition");
    let visible: Vec<&Node> = m.nodes().iter().collect();
    let cs = clusters(&visible);
    assert_eq!(cs.len(), 1);
    assert_eq!(cs[0].count, 2);
}
