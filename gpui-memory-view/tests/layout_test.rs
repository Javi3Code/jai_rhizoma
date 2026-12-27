//! Behavior tests for the deterministic layouts: design-space geometry,
//! tie-breakers, viewport fitting, determinism, radii and edge controls.
//! Pure functions — no window needed.

use std::collections::HashMap;

use rhizoma_view::layout::*;
use rhizoma_view::model::{Kind, Layer, MemoryGraphModel, Node};
use rhizoma_view::time::parse_instant_ms;

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates")
}

fn model_from(json: &str) -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(json).expect("inline graph validates")
}

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn layer_columns_design_geometry() {
    let m = model();
    let pos = layout_design(&m, LayoutMode::LayerColumns);

    // L0 holds a single node: its column centre, y = 300.
    let p = pos["mem_0101"];
    assert!(
        approx(p.x, 104.0) && approx(p.y, 300.0),
        "L0 single node: got {p:?}"
    );

    // L1 holds two nodes sorted by salience desc, id asc:
    // mem_0103 (0.62) on top at y = 96, mem_0102 (0.48) at y = 506.
    let a = pos["mem_0103"];
    let b = pos["mem_0102"];
    assert!(
        approx(a.x, 232.0) && approx(a.y, 96.0),
        "mem_0103: got {a:?}"
    );
    assert!(
        approx(b.x, 232.0) && approx(b.y, 506.0),
        "mem_0102: got {b:?}"
    );
    assert!(a.y < b.y, "higher salience sits above");

    // Every column x matches the design constants.
    for (layer, x) in [
        (Layer::L0, 104.0),
        (Layer::L1, 232.0),
        (Layer::L2, 360.0),
        (Layer::L3, 488.0),
        (Layer::L4, 616.0),
        (Layer::L5, 744.0),
    ] {
        for node in m.nodes().iter().filter(|n| n.layer == layer) {
            assert!(
                approx(pos[&node.id].x, x),
                "{} sits on column {layer}",
                node.id
            );
        }
    }
}

#[test]
fn layer_columns_tie_break_is_id_ascending() {
    let m = model_from(
        r#"{"nodes":[
            {"id":"b","kind":"semantic","layer":"L2","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"},
            {"id":"a","kind":"semantic","layer":"L2","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}
        ],"edges":[]}"#,
    );
    let pos = layout_design(&m, LayoutMode::LayerColumns);
    assert!(
        pos["a"].y < pos["b"].y,
        "same salience: id 'a' above 'b' (got {:?} vs {:?})",
        pos["a"],
        pos["b"]
    );
    // Two nodes span the full band: i=0 → 96, i=1 → 506.
    assert!(approx(pos["a"].y, 96.0) && approx(pos["b"].y, 506.0));
}

#[test]
fn radial_design_geometry() {
    let m = model();
    let pos = layout_design(&m, LayoutMode::RadialRings);

    // L0 holds one node: angle = -90° + 0*17° + 0 = -90°,
    // r = 58 + (0.5 - 0.55) * 6 = 57.7 → (412, 352 - 57.7).
    let p = pos["mem_0101"];
    assert!(approx(p.x, 412.0), "on the centre vertical: got {p:?}");
    assert!(
        approx(p.y, 352.0 - 57.7),
        "ring 58 minus salience jitter: got {p:?}"
    );

    // L1: kind order first (semantic mem_0103 before episodic mem_0102),
    // then id. i=0 → angle = -90° + 1*17° = -73°, r = 100 + (0.5-0.62)*6 = 99.28.
    let a = pos["mem_0103"];
    let rad = (-73.0_f32).to_radians();
    assert!(
        approx(a.x, 412.0 + 99.28 * rad.cos()),
        "mem_0103 x: got {a:?}"
    );
    assert!(
        approx(a.y, 352.0 + 99.28 * rad.sin()),
        "mem_0103 y: got {a:?}"
    );

    // i=1 → angle = -73° + 180°.
    let b = pos["mem_0102"];
    let rad2 = (-73.0_f32 + 180.0).to_radians();
    let r2 = 100.0 + (0.5 - 0.48) * 6.0;
    assert!(
        approx(b.x, 412.0 + r2 * rad2.cos()),
        "mem_0102 x: got {b:?}"
    );
    assert!(
        approx(b.y, 352.0 + r2 * rad2.sin()),
        "mem_0102 y: got {b:?}"
    );
}

#[test]
fn radial_tie_break_is_kind_then_id_ascending() {
    let m = model_from(
        r#"{"nodes":[
            {"id":"z","kind":"relational","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"},
            {"id":"a","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"},
            {"id":"m","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2026-01-01","created":"2026-01-01"}
        ],"edges":[]}"#,
    );
    let pos = layout_design(&m, LayoutMode::RadialRings);
    // Kind order: semantic (a, m) before relational (z); within kind, id asc.
    let angle_of = |id: &str| {
        let p = pos[id];
        let dx = p.x - 412.0;
        let dy = p.y - 352.0;
        dy.atan2(dx).to_degrees()
    };
    assert!(angle_of("a") < angle_of("m"), "id tie-break within kind");
    assert!(angle_of("m") < angle_of("z"), "kind order beats id");
}

#[test]
fn layouts_are_deterministic() {
    let m = model();
    let a = compute_layout(
        &m,
        LayoutMode::LayerColumns,
        Viewport {
            width: 1200.0,
            height: 800.0,
        },
    );
    let b = compute_layout(
        &m,
        LayoutMode::LayerColumns,
        Viewport {
            width: 1200.0,
            height: 800.0,
        },
    );
    assert_eq!(a, b, "same model + mode + viewport → identical positions");

    let r1 = layout_design(&m, LayoutMode::RadialRings);
    let r2 = layout_design(&m, LayoutMode::RadialRings);
    assert_eq!(r1, r2);

    // Shuffling the input order does not move a node.
    let mut shuffled = serde_json::from_str::<serde_json::Value>(FIXTURE).unwrap();
    let mut rev: Vec<serde_json::Value> = shuffled["nodes"].as_array().unwrap().clone();
    rev.reverse();
    shuffled["nodes"] = serde_json::Value::Array(rev);
    let m2 = model_from(&shuffled.to_string());
    let c = compute_layout(
        &m2,
        LayoutMode::LayerColumns,
        Viewport {
            width: 1200.0,
            height: 800.0,
        },
    );
    assert_eq!(a, c);
}

#[test]
fn positions_fit_the_viewport() {
    let m = model();
    let vp = Viewport {
        width: 1200.0,
        height: 800.0,
    };
    let pos = compute_layout(&m, LayoutMode::LayerColumns, vp);
    assert_eq!(pos.len(), 16);
    for (id, p) in &pos {
        assert!(
            p.x >= -0.01 && p.x <= vp.width + 0.01,
            "{id} x out of viewport: {p:?}"
        );
        assert!(
            p.y >= -0.01 && p.y <= vp.height + 0.01,
            "{id} y out of viewport: {p:?}"
        );
    }

    // The fit is the uniform min-scale centred in the viewport.
    let t = fit_transform(LayoutMode::LayerColumns, vp);
    let scale = (1200.0f32 / 860.0).min(800.0 / 604.0);
    assert!(
        approx(t.scale, scale),
        "scale = min(vw/W, vh/H): got {:?}",
        t.scale
    );
    let design = layout_design(&m, LayoutMode::LayerColumns);
    for (id, dp) in &design {
        let tp = t.apply(*dp);
        let actual = pos[id];
        assert!(
            approx(tp.x, actual.x) && approx(tp.y, actual.y),
            "fit mismatch for {id}"
        );
    }

    // Degenerate viewport yields no positions.
    assert!(
        compute_layout(
            &m,
            LayoutMode::LayerColumns,
            Viewport {
                width: 0.0,
                height: 800.0
            }
        )
        .is_empty()
    );
    assert!(
        compute_layout(
            &m,
            LayoutMode::RadialRings,
            Viewport {
                width: 800.0,
                height: 0.0
            }
        )
        .is_empty()
    );
}

#[test]
fn node_radii_follow_the_encodings() {
    assert_eq!(node_radius(LayoutMode::LayerColumns, 0.0), 8.0);
    assert_eq!(node_radius(LayoutMode::LayerColumns, 1.0), 19.0);
    assert!(approx(node_radius(LayoutMode::LayerColumns, 0.5), 13.5));
    assert_eq!(node_radius(LayoutMode::RadialRings, 0.0), 6.5);
    assert_eq!(node_radius(LayoutMode::RadialRings, 1.0), 15.5);
}

#[test]
fn edge_controls_follow_the_design_rules() {
    // Forward (dx ≥ 14): control above the midpoint.
    let c = edge_control(
        LayoutMode::LayerColumns,
        Point { x: 0.0, y: 0.0 },
        Point { x: 100.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(
        approx(c.x, 50.0) && approx(c.y, -16.0),
        "forward: got {c:?}"
    );

    // Backward (dx ≤ -14): control below the midpoint.
    let c = edge_control(
        LayoutMode::LayerColumns,
        Point { x: 100.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(
        approx(c.x, 50.0) && approx(c.y, 60.0),
        "backward: got {c:?}"
    );

    // Same column: control to the right of the midpoint.
    let c = edge_control(
        LayoutMode::LayerColumns,
        Point { x: 50.0, y: 0.0 },
        Point { x: 50.0, y: 100.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(
        approx(c.x, 104.0) && approx(c.y, 50.0),
        "same column: got {c:?}"
    );

    // Radial: control pulled 36% toward the centre.
    let centre = Point { x: 412.0, y: 352.0 };
    let c = edge_control(
        LayoutMode::RadialRings,
        Point { x: 0.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
        centre,
    );
    assert!(
        approx(c.x, 412.0 * 0.36) && approx(c.y, 352.0 * 0.36),
        "radial: got {c:?}"
    );
}

#[test]
fn empty_model_and_layer_bands() {
    let empty = model_from(r#"{"nodes":[],"edges":[]}"#);
    assert!(layout_design(&empty, LayoutMode::LayerColumns).is_empty());
    assert!(layout_design(&empty, LayoutMode::RadialRings).is_empty());
    assert!(
        compute_layout(
            &empty,
            LayoutMode::LayerColumns,
            Viewport {
                width: 100.0,
                height: 100.0
            }
        )
        .is_empty()
    );

    // Layer band for the columns layout: x - 58, y 34, 116 × 540, rx 10.
    let band = layer_band(LayoutMode::LayerColumns, Layer::L2).expect("columns have bands");
    assert!(approx(band.x, 302.0) && approx(band.y, 34.0));
    assert!(approx(band.w, 116.0) && approx(band.h, 540.0) && approx(band.radius, 10.0));
    assert!(layer_band(LayoutMode::RadialRings, Layer::L2).is_none());

    // Ring radii per layer.
    assert_eq!(ring_radius(Layer::L0), 58.0);
    assert_eq!(ring_radius(Layer::L5), 282.0);
}

#[test]
fn compute_layout_covers_every_node_exactly_once() {
    let m = model();
    let pos: HashMap<String, Point> = compute_layout(
        &m,
        LayoutMode::RadialRings,
        Viewport {
            width: 900.0,
            height: 700.0,
        },
    );
    let mut ids: Vec<&str> = pos.keys().map(|s| s.as_str()).collect();
    ids.sort();
    let mut expected: Vec<&str> = m.nodes().iter().map(|n| n.id.as_str()).collect();
    expected.sort();
    assert_eq!(ids, expected);
}
#[test]
fn swimlane_design_geometry() {
    let m = model();
    let pos = layout_design(&m, LayoutMode::SwimlaneTime);
    assert_eq!(pos.len(), 16);

    // Row centres per kind (GPUI-NOTES §4, 03): semantic 140, episodic 290,
    // procedural 440, relational 590; vertical slot (i mod 3 − 1) × 34.
    let row_of = |k: Kind| match k {
        Kind::Semantic => 140.0,
        Kind::Episodic => 290.0,
        Kind::Procedural => 440.0,
        Kind::Relational => 590.0,
    };
    // The axis spans the corpus's real domain (G3): 2026-09-14 → 2026-12-12.
    let domain = swimlane_domain(&m).expect("fixture dates parse");
    assert_eq!(domain.span_days, 89);

    for kind in Kind::ALL {
        let mut group: Vec<&Node> = m.nodes().iter().filter(|n| n.kind == kind).collect();
        group.sort_by(|a, b| {
            parse_instant_ms(&a.created)
                .cmp(&parse_instant_ms(&b.created))
                .then(a.created.cmp(&b.created))
                .then(a.id.cmp(&b.id))
        });
        for (i, n) in group.iter().enumerate() {
            let p = pos[&n.id];
            let expected_y = row_of(kind) + ((i as i32 % 3) - 1) as f32 * 34.0;
            assert!(
                approx(p.y, expected_y),
                "{} ({} slot {i}): y {:?} != {expected_y}",
                n.id,
                kind,
                p
            );
            let expected_x = swimlane_x(&n.created, Some(&domain));
            assert!(
                approx(p.x, expected_x),
                "{}: x {:?} != {expected_x}",
                n.id,
                p
            );
        }
    }

    // mem_0101: the first semantic and the corpus minimum (created
    // 2026-09-14 = the anchor), day 0 → x = 64; slot 0 → y = 140 − 34.
    let p = pos["mem_0101"];
    assert!(approx(p.x, SWIMLANE_X_ORIGIN), "mem_0101 x: {p:?}");
    assert!(approx(p.y, 106.0), "mem_0101 y: {p:?}");
}

#[test]
fn swimlane_constants_and_helpers() {
    assert_eq!(SWIMLANE_VIEWBOX, (664.0, 758.0));
    assert_eq!(SWIMLANE_ROW_Y, [140.0, 290.0, 440.0, 590.0]);

    // Gridlines carry the real month labels of the corpus domain (G3).
    let domain = swimlane_domain(&model()).expect("fixture dates parse");
    let grid = swimlane_gridlines(Some(&domain));
    let labels: Vec<&str> = grid.iter().map(|(_, l)| l.as_str()).collect();
    assert!(
        labels.contains(&"oct 26") && labels.contains(&"nov 26") && labels.contains(&"dic 26"),
        "real month labels: {labels:?}"
    );
    // gridline_x maps a day offset relative to the domain span.
    assert!(approx(gridline_x(0.0, 89.0), 64.0) && approx(gridline_x(89.0, 89.0), 620.0));

    // Days since an explicit anchor (2026-09-01); ISO and epoch-ms parse.
    assert_eq!(
        days_since_anchor("2026-09-14T10:02:00Z", "2026-09-01"),
        Some(13)
    );
    assert_eq!(days_since_anchor("2026-12-12", "2026-09-01"), Some(102));
    assert_eq!(days_since_anchor("2026-08-31", "2026-09-01"), Some(-1));
    assert_eq!(days_since_anchor("nonsense", "2026-09-01"), None);
    assert_eq!(days_since_anchor("", "2026-09-01"), None);

    // x mapping is relative to the domain span; unparseable dates and a
    // missing domain sit at the origin.
    let d = SwimlaneDomain {
        anchor_ms: parse_instant_ms("2026-09-01").unwrap(),
        span_days: 100,
    };
    assert!(approx(
        swimlane_x("2026-09-14T10:02:00Z", Some(&d)),
        64.0 + 13.0 / 100.0 * 556.0
    ));
    assert!(approx(swimlane_x("2030-01-01", Some(&d)), 620.0));
    assert!(approx(swimlane_x("2026-01-01", Some(&d)), 64.0));
    assert!(approx(swimlane_x("garbage", Some(&d)), 64.0));
    assert!(approx(swimlane_x("2026-09-14", None), 64.0));

    // The derived domain anchors at the corpus minimum `created`.
    let dom = swimlane_domain(&model()).expect("fixture domain");
    assert_eq!(
        dom.anchor_ms,
        parse_instant_ms("2026-09-14T10:02:00Z").unwrap()
    );

    // Kind bands: y = row − 62, x 8, 648 × 124, rx 7; other modes: none.
    let band = kind_band(LayoutMode::SwimlaneTime, Kind::Episodic).expect("swimlanes have bands");
    assert!(approx(band.x, 8.0) && approx(band.y, 290.0 - 62.0));
    assert!(approx(band.w, 648.0) && approx(band.h, 124.0) && approx(band.radius, 7.0));
    assert!(kind_band(LayoutMode::LayerColumns, Kind::Semantic).is_none());
    assert!(kind_band(LayoutMode::RadialRings, Kind::Semantic).is_none());
    assert!(layer_band(LayoutMode::SwimlaneTime, Layer::L2).is_none());

    // Radii: 6.5 + salience × 9.5 (GPUI-NOTES §3, 03).
    assert_eq!(node_radius(LayoutMode::SwimlaneTime, 0.0), 6.5);
    assert_eq!(node_radius(LayoutMode::SwimlaneTime, 1.0), 16.0);
    assert!(approx(node_radius(LayoutMode::SwimlaneTime, 0.5), 11.25));

    // Fit: 1:1 at the artboard size, centred otherwise.
    let t = fit_transform(
        LayoutMode::SwimlaneTime,
        Viewport {
            width: 664.0,
            height: 758.0,
        },
    );
    assert!(approx(t.scale, 1.0) && approx(t.offset_x, 0.0) && approx(t.offset_y, 0.0));
}

#[test]
fn swimlane_edge_controls() {
    // bend = sign(dy) × (22 + |dy| × 0.16); dy = 0 → 30; ctrl = (mid_x, mid_y − bend).
    let c = edge_control(
        LayoutMode::SwimlaneTime,
        Point { x: 100.0, y: 100.0 },
        Point { x: 300.0, y: 200.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(
        approx(c.x, 200.0) && approx(c.y, 150.0 - 38.0),
        "dy>0: got {c:?}"
    );

    let c = edge_control(
        LayoutMode::SwimlaneTime,
        Point { x: 300.0, y: 200.0 },
        Point { x: 100.0, y: 100.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(
        approx(c.x, 200.0) && approx(c.y, 150.0 + 38.0),
        "dy<0: got {c:?}"
    );

    let c = edge_control(
        LayoutMode::SwimlaneTime,
        Point { x: 100.0, y: 100.0 },
        Point { x: 300.0, y: 100.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(
        approx(c.x, 200.0) && approx(c.y, 100.0 - 30.0),
        "dy=0: got {c:?}"
    );
}

#[test]
fn swimlane_layout_is_deterministic_and_fits() {
    let m = model();
    let vp = Viewport {
        width: 1140.0,
        height: 700.0,
    };
    let a = compute_layout(&m, LayoutMode::SwimlaneTime, vp);
    let b = compute_layout(&m, LayoutMode::SwimlaneTime, vp);
    assert_eq!(a, b, "same model + mode + viewport → identical positions");
    assert_eq!(a.len(), 16);
    for (id, p) in &a {
        assert!(
            p.x >= -0.01 && p.x <= vp.width + 0.01,
            "{id} x out of viewport: {p:?}"
        );
        assert!(
            p.y >= -0.01 && p.y <= vp.height + 0.01,
            "{id} y out of viewport: {p:?}"
        );
    }

    // Shuffling the input order does not move a node.
    let mut shuffled = serde_json::from_str::<serde_json::Value>(FIXTURE).unwrap();
    let mut rev: Vec<serde_json::Value> = shuffled["nodes"].as_array().unwrap().clone();
    rev.reverse();
    shuffled["nodes"] = serde_json::Value::Array(rev);
    let m2 = model_from(&shuffled.to_string());
    let c = compute_layout(&m2, LayoutMode::SwimlaneTime, vp);
    assert_eq!(a, c);

    // Degenerate viewport yields no positions.
    assert!(
        compute_layout(
            &m,
            LayoutMode::SwimlaneTime,
            Viewport {
                width: 0.0,
                height: 100.0
            }
        )
        .is_empty()
    );
}

// --- P4/G3: the swimlane time axis spans the corpus's real domain ---

/// The domain anchors at the corpus minimum `created` and spans to the
/// maximum: a corpus from 2024 spreads across the axis (55 of 56 days
/// mid-axis) instead of clamping into one corner.
#[test]
fn swimlane_domain_tracks_the_corpus_min_created() {
    let m = model_from(
        r#"{"nodes":[
            {"id":"late","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2024-03-01","created":"2024-03-01T00:00:00Z"},
            {"id":"min","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2024-01-05","created":"2024-01-05T08:00:00Z"},
            {"id":"mid","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2024-02-29","created":"2024-02-29T00:00:00Z"}
        ],"edges":[]}"#,
    );
    let dom = swimlane_domain(&m).expect("domain");
    assert_eq!(
        dom.anchor_ms,
        parse_instant_ms("2024-01-05T08:00:00Z").unwrap()
    );
    assert_eq!(dom.span_days, 56, "2024-01-05 → 2024-03-01 (leap year)");
    let pos = layout_design(&m, LayoutMode::SwimlaneTime);
    // The corpus minimum (2024-01-05) sits at the axis origin (day 0) ...
    assert!(
        approx(pos["min"].x, SWIMLANE_X_ORIGIN),
        "corpus min sits at day 0: got {:?}",
        pos["min"]
    );
    // ... 55 days later (2024-02-29, leap year) sits at 55/56 of the axis ...
    let expected_mid = SWIMLANE_X_ORIGIN + 55.0 / 56.0 * SWIMLANE_X_SPAN;
    assert!(
        approx(pos["mid"].x, expected_mid),
        "2024-02-29 is 55 of 56 days: got {:?}",
        pos["mid"]
    );
    // ... and 56 days later (2024-03-01) sits at the axis end.
    let expected_late = SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN;
    assert!(
        approx(pos["late"].x, expected_late),
        "2024-03-01 is the corpus max: got {:?}",
        pos["late"]
    );
}

/// The clamp and the unparseable-date rule stay relative to the derived
/// domain: the corpus maximum sits at the axis end; an unparseable
/// `created` sits at the origin.
#[test]
fn swimlane_clamp_and_unparseable_stay_relative_to_derived_domain() {
    let m = model_from(
        r#"{"nodes":[
            {"id":"min","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2024-01-05","created":"2024-01-05T00:00:00Z"},
            {"id":"far","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2024-06-01","created":"2024-06-01T00:00:00Z"},
            {"id":"garb","kind":"semantic","layer":"L1","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"2024-01-05","created":"garbage"}
        ],"edges":[]}"#,
    );
    let pos = layout_design(&m, LayoutMode::SwimlaneTime);
    let dom = swimlane_domain(&m).expect("domain");
    assert_eq!(dom.span_days, 148, "2024-01-05 → 2024-06-01");
    // The corpus maximum sits at the axis end.
    assert!(
        approx(pos["far"].x, SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN),
        "corpus max at the axis end: got {:?}",
        pos["far"]
    );
    // The corpus minimum sits at the axis origin.
    assert!(
        approx(pos["min"].x, SWIMLANE_X_ORIGIN),
        "corpus min sits at day 0: got {:?}",
        pos["min"]
    );
    // An unparseable `created` sits at the axis origin.
    assert!(
        approx(pos["garb"].x, SWIMLANE_X_ORIGIN),
        "unparseable created sits at the origin: got {:?}",
        pos["garb"]
    );
}
