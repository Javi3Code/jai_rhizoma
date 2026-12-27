//! G3 behavior tests: the swimlane layout places nodes by their real
//! time — the axis spans the corpus's real domain (lanes gridded by
//! month), a single-day corpus spreads instead of piling at the origin,
//! epoch-millisecond instants place by their real day, and label
//! collision handling keeps the ids legible. Pure — no window needed.

use rhizoma_view::layout::{
    LabelPlacer, SWIMLANE_X_ORIGIN, SWIMLANE_X_SPAN, SwimlaneDomain, layout_design,
    swimlane_domain, swimlane_gridlines, swimlane_x,
};
use rhizoma_view::model::{Kind, Layer, MemoryGraphModel, Node, State};
use rhizoma_view::time::parse_instant_ms;

fn node(id: &str, kind: Kind, layer: Layer, created: &str) -> Node {
    Node {
        id: id.into(),
        kind,
        layer,
        state: State::Current,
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

fn model_of(list: Vec<Node>) -> MemoryGraphModel {
    let json_nodes: Vec<String> = list
        .iter()
        .map(|n| {
            format!(
                r#"{{"id":"{}","kind":"{}","layer":"{}","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"{}","created":"{}"}}"#,
                n.id,
                n.kind,
                n.layer,
                n.valid_from,
                n.created
            )
        })
        .collect();
    MemoryGraphModel::from_json_str(&format!(
        r#"{{"nodes":[{}],"edges":[]}}"#,
        json_nodes.join(",")
    ))
    .expect("graph")
}

/// The axis spans the corpus's real domain: a 370-day corpus places the
/// midpoint at ~50% of the axis, not clamped at the 110-day end.
#[test]
fn axis_spans_the_real_domain() {
    let m = model_of(vec![
        node("first", Kind::Semantic, Layer::L2, "2025-12-01T00:00:00Z"),
        node("mid", Kind::Semantic, Layer::L2, "2026-06-11T00:00:00Z"), // 192 days later
        node("last", Kind::Semantic, Layer::L2, "2026-12-20T00:00:00Z"), // 384 days later
    ]);
    let domain = swimlane_domain(&m).expect("domain");
    assert_eq!(domain.span_days, 384, "2025-12-01 → 2026-12-20");
    let pos = layout_design(&m, rhizoma_view::layout::LayoutMode::SwimlaneTime);
    // The corpus minimum sits at the origin ...
    assert!((pos["first"].x - SWIMLANE_X_ORIGIN).abs() < 1e-3);
    // ... the maximum at the axis end ...
    assert!((pos["last"].x - (SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN)).abs() < 1e-3);
    // ... and the midpoint (192 of 384 days) at the middle of the axis,
    // NOT clamped to the end (the old 110-day clamp piled it there).
    let expected_mid = SWIMLANE_X_ORIGIN + 192.0 / 384.0 * SWIMLANE_X_SPAN;
    assert!(
        (pos["mid"].x - expected_mid).abs() < 2.0,
        "midpoint at 50% of the axis: got {:?}, expected ≈ {expected_mid}",
        pos["mid"]
    );
}

/// A single-day corpus (the migrated store's shape) spreads its nodes
/// along the axis instead of piling them all at the origin.
#[test]
fn single_day_corpus_spreads_instead_of_piling() {
    let m = model_of(vec![
        node("a", Kind::Semantic, Layer::L3, "2025-12-01T00:00:00Z"),
        node("b", Kind::Semantic, Layer::L3, "2025-12-01T08:00:00Z"),
        node("c", Kind::Semantic, Layer::L3, "2025-12-01T16:00:00Z"),
    ]);
    let domain = swimlane_domain(&m).expect("domain");
    assert_eq!(domain.span_days, 0, "one civil day");
    let pos = layout_design(&m, rhizoma_view::layout::LayoutMode::SwimlaneTime);
    // Three distinct x positions across the axis, ordered by (created, id).
    assert!(pos["a"].x < pos["b"].x && pos["b"].x < pos["c"].x);
    assert!(
        (pos["a"].x - SWIMLANE_X_ORIGIN).abs() < 1e-3,
        "first at origin"
    );
    assert!(
        (pos["c"].x - (SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN)).abs() < 1e-3,
        "last at the axis end"
    );
}

/// Epoch-millisecond instants place by their real day (G1 × G3): the
/// corpus minimum at the origin, the maximum at the end, the middle
/// proportional — never all at the origin.
#[test]
fn epoch_ms_instants_place_by_real_day() {
    let m = model_of(vec![
        node("e1", Kind::Semantic, Layer::L2, "1764547200000"), // 2025-12-01
        node("e2", Kind::Semantic, Layer::L2, "1773532800000"), // 2026-03-15 (104 days)
        node("e3", Kind::Semantic, Layer::L2, "1797724800000"), // 2026-12-20 (384 days)
    ]);
    let pos = layout_design(&m, rhizoma_view::layout::LayoutMode::SwimlaneTime);
    assert!((pos["e1"].x - SWIMLANE_X_ORIGIN).abs() < 1e-3);
    assert!((pos["e3"].x - (SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN)).abs() < 1e-3);
    let expected = SWIMLANE_X_ORIGIN + 104.0 / 384.0 * SWIMLANE_X_SPAN;
    assert!(
        (pos["e2"].x - expected).abs() < 1.0,
        "104/384 of the axis: got {:?}, expected ≈ {expected}",
        pos["e2"]
    );
}

/// The gridlines carry the real month labels of the domain (not the fixed
/// sep/oct/nov/dic of the old 110-day window), thinned for long spans.
#[test]
fn gridlines_carry_real_month_labels() {
    let m = model_of(vec![
        node("a", Kind::Semantic, Layer::L2, "2025-12-01T00:00:00Z"),
        node("b", Kind::Semantic, Layer::L2, "2026-06-15T00:00:00Z"),
    ]);
    let domain = swimlane_domain(&m).expect("domain");
    let grid = swimlane_gridlines(Some(&domain));
    // Dec 2025 – Jun 2026: month starts jan..jun 2026 inside the domain.
    let labels: Vec<&str> = grid.iter().map(|(_, l)| l.as_str()).collect();
    assert!(labels.contains(&"ene 26"), "got {labels:?}");
    assert!(labels.contains(&"jun 26"), "got {labels:?}");
    assert!(!labels.contains(&"sep"), "no fixed old labels: {labels:?}");
    // Every gridline x sits inside the axis.
    for (x, _) in &grid {
        assert!(
            *x >= SWIMLANE_X_ORIGIN - 1e-3 && *x <= SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN + 1e-3,
            "gridline x {x} outside the axis"
        );
    }
    // A degenerate (single-day) domain still labels the origin.
    let one_day = SwimlaneDomain {
        anchor_ms: parse_instant_ms("2025-12-01").unwrap(),
        span_days: 0,
    };
    let grid = swimlane_gridlines(Some(&one_day));
    assert_eq!(grid.len(), 1);
    assert_eq!(grid[0].0, SWIMLANE_X_ORIGIN);
    assert_eq!(grid[0].1, "dic 25");
}

/// `swimlane_x` maps a day onto the axis relative to the domain span;
/// unparseable instants and a missing domain sit at the origin.
#[test]
fn swimlane_x_is_relative_to_the_domain() {
    let domain = SwimlaneDomain {
        anchor_ms: parse_instant_ms("2025-12-01").unwrap(),
        span_days: 384,
    };
    // The anchor itself → origin.
    assert!((swimlane_x("2025-12-01T00:00:00Z", Some(&domain)) - SWIMLANE_X_ORIGIN).abs() < 1e-3);
    // Half the span → mid-axis.
    let mid = swimlane_x("2026-06-01T00:00:00Z", Some(&domain));
    assert!(mid > SWIMLANE_X_ORIGIN && mid < SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN);
    // Unparseable → origin.
    assert!((swimlane_x("garbage", Some(&domain)) - SWIMLANE_X_ORIGIN).abs() < 1e-3);
    // No domain → origin.
    assert!((swimlane_x("2025-12-01", None) - SWIMLANE_X_ORIGIN).abs() < 1e-3);
}

/// G3 label collision handling: overlapping label rects are skipped,
/// disjoint ones placed, deterministically in insertion order.
#[test]
fn label_placer_skips_collisions() {
    let mut placer = LabelPlacer::new();
    assert!(placer.try_place(0.0, 0.0, 40.0, 12.0), "first placed");
    assert!(placer.try_place(100.0, 0.0, 140.0, 12.0), "disjoint placed");
    assert!(
        !placer.try_place(20.0, 5.0, 60.0, 17.0),
        "overlapping the first is skipped"
    );
    assert!(
        !placer.try_place(120.0, 2.0, 150.0, 14.0),
        "overlapping the second is skipped"
    );
    assert!(
        placer.try_place(200.0, 0.0, 240.0, 12.0),
        "later disjoint placed"
    );
    assert_eq!(placer.len(), 3);
}
