//! Behavior tests for the deterministic layouts: design-space geometry,
//! tie-breakers, viewport fitting, determinism, radii and edge controls.
//! Pure functions — no window needed.

use std::collections::HashMap;

use jai_memory_view::layout::*;
use jai_memory_view::model::{Layer, MemoryGraphModel};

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
    assert!(approx(p.x, 104.0) && approx(p.y, 300.0), "L0 single node: got {p:?}");

    // L1 holds two nodes sorted by salience desc, id asc:
    // mem_0103 (0.62) on top at y = 96, mem_0102 (0.48) at y = 506.
    let a = pos["mem_0103"];
    let b = pos["mem_0102"];
    assert!(approx(a.x, 232.0) && approx(a.y, 96.0), "mem_0103: got {a:?}");
    assert!(approx(b.x, 232.0) && approx(b.y, 506.0), "mem_0102: got {b:?}");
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
    assert!(approx(p.y, 352.0 - 57.7), "ring 58 minus salience jitter: got {p:?}");

    // L1: kind order first (semantic mem_0103 before episodic mem_0102),
    // then id. i=0 → angle = -90° + 1*17° = -73°, r = 100 + (0.5-0.62)*6 = 99.28.
    let a = pos["mem_0103"];
    let rad = (-73.0_f32).to_radians();
    assert!(approx(a.x, 412.0 + 99.28 * rad.cos()), "mem_0103 x: got {a:?}");
    assert!(approx(a.y, 352.0 + 99.28 * rad.sin()), "mem_0103 y: got {a:?}");

    // i=1 → angle = -73° + 180°.
    let b = pos["mem_0102"];
    let rad2 = (-73.0_f32 + 180.0).to_radians();
    let r2 = 100.0 + (0.5 - 0.48) * 6.0;
    assert!(approx(b.x, 412.0 + r2 * rad2.cos()), "mem_0102 x: got {b:?}");
    assert!(approx(b.y, 352.0 + r2 * rad2.sin()), "mem_0102 y: got {b:?}");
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
    let a = compute_layout(&m, LayoutMode::LayerColumns, Viewport { width: 1200.0, height: 800.0 });
    let b = compute_layout(&m, LayoutMode::LayerColumns, Viewport { width: 1200.0, height: 800.0 });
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
    let c = compute_layout(&m2, LayoutMode::LayerColumns, Viewport { width: 1200.0, height: 800.0 });
    assert_eq!(a, c);
}

#[test]
fn positions_fit_the_viewport() {
    let m = model();
    let vp = Viewport { width: 1200.0, height: 800.0 };
    let pos = compute_layout(&m, LayoutMode::LayerColumns, vp);
    assert_eq!(pos.len(), 16);
    for (id, p) in &pos {
        assert!(p.x >= -0.01 && p.x <= vp.width + 0.01, "{id} x out of viewport: {p:?}");
        assert!(p.y >= -0.01 && p.y <= vp.height + 0.01, "{id} y out of viewport: {p:?}");
    }

    // The fit is the uniform min-scale centred in the viewport.
    let t = fit_transform(LayoutMode::LayerColumns, vp);
    let scale = (1200.0f32 / 860.0).min(800.0 / 604.0);
    assert!(approx(t.scale, scale), "scale = min(vw/W, vh/H): got {:?}", t.scale);
    let design = layout_design(&m, LayoutMode::LayerColumns);
    for (id, dp) in &design {
        let tp = t.apply(*dp);
        let actual = pos[id];
        assert!(approx(tp.x, actual.x) && approx(tp.y, actual.y), "fit mismatch for {id}");
    }

    // Degenerate viewport yields no positions.
    assert!(compute_layout(&m, LayoutMode::LayerColumns, Viewport { width: 0.0, height: 800.0 }).is_empty());
    assert!(compute_layout(&m, LayoutMode::RadialRings, Viewport { width: 800.0, height: 0.0 }).is_empty());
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
    assert!(approx(c.x, 50.0) && approx(c.y, -16.0), "forward: got {c:?}");

    // Backward (dx ≤ -14): control below the midpoint.
    let c = edge_control(
        LayoutMode::LayerColumns,
        Point { x: 100.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(approx(c.x, 50.0) && approx(c.y, 60.0), "backward: got {c:?}");

    // Same column: control to the right of the midpoint.
    let c = edge_control(
        LayoutMode::LayerColumns,
        Point { x: 50.0, y: 0.0 },
        Point { x: 50.0, y: 100.0 },
        Point { x: 0.0, y: 0.0 },
    );
    assert!(approx(c.x, 104.0) && approx(c.y, 50.0), "same column: got {c:?}");

    // Radial: control pulled 36% toward the centre.
    let centre = Point { x: 412.0, y: 352.0 };
    let c = edge_control(
        LayoutMode::RadialRings,
        Point { x: 0.0, y: 0.0 },
        Point { x: 0.0, y: 0.0 },
        centre,
    );
    assert!(approx(c.x, 412.0 * 0.36) && approx(c.y, 352.0 * 0.36), "radial: got {c:?}");
}

#[test]
fn empty_model_and_layer_bands() {
    let empty = model_from(r#"{"nodes":[],"edges":[]}"#);
    assert!(layout_design(&empty, LayoutMode::LayerColumns).is_empty());
    assert!(layout_design(&empty, LayoutMode::RadialRings).is_empty());
    assert!(compute_layout(
        &empty,
        LayoutMode::LayerColumns,
        Viewport { width: 100.0, height: 100.0 }
    )
    .is_empty());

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
    let pos: HashMap<String, Point> =
        compute_layout(&m, LayoutMode::RadialRings, Viewport { width: 900.0, height: 700.0 });
    let mut ids: Vec<&str> = pos.keys().map(|s| s.as_str()).collect();
    ids.sort();
    let mut expected: Vec<&str> = m.nodes().iter().map(|n| n.id.as_str()).collect();
    expected.sort();
    assert_eq!(ids, expected);
}