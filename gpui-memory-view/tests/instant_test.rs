//! G1 behavior tests: record instants arrive as epoch milliseconds (the
//! store's native unit) or as ISO-8601 strings, and every date rendering —
//! the timeline strip, the swimlane axis, the inspector — must show the
//! real domain (here: Dec 2025 – Dec 2026), never epoch 0.
//! Pure — no window needed.

use rhizoma_view::layout::{LayoutMode, SWIMLANE_X_ORIGIN, SWIMLANE_X_SPAN, layout_design};
use rhizoma_view::model::MemoryGraphModel;
use rhizoma_view::state::ViewSession;
use rhizoma_view::time::parse_instant_ms;

/// A corpus whose instants span the owner's real domain (Dec 2025 –
/// Dec 2026), written in all three accepted forms: epoch milliseconds as a
/// JSON number, epoch milliseconds as a string, and an ISO-8601 string.
const EPOCH_DOMAIN: &str = r#"{
  "schema": "rhizoma-view/1",
  "nodes": [
    {"id":"n1","kind":"semantic","layer":"L2","state":"current","title":"primera","content":"dic 2025","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":1764547200000,"created":1764547200000,"tags":[]},
    {"id":"n2","kind":"episodic","layer":"L3","state":"current","title":"media","content":"mar 2026","salience":0.6,"valence":0.0,"confidence":0.9,"valid_from":"1773532800000","created":"1773532800000","tags":[]},
    {"id":"n3","kind":"procedural","layer":"L4","state":"current","title":"ultima","content":"dic 2026","salience":0.7,"valence":0.0,"confidence":0.9,"valid_from":"2026-12-20T00:00:00Z","created":"2026-12-20T00:00:00Z","invalid_at":"1797724800000","tags":[]}
  ],
  "edges": [
    {"id":"e1","from":"n1","to":"n2","rel":"r","weight":0.5,"valid_from":1764547200000},
    {"id":"e2","from":"n2","to":"n3","rel":"r","weight":0.5,"valid_from":"2026-03-15"}
  ]
}"#;

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(EPOCH_DOMAIN).expect("epoch-ms document validates")
}

/// G1 core: numeric epoch-millisecond instants parse (the old reader
/// rejected the document outright) and keep their value.
#[test]
fn numeric_epoch_millisecond_instants_parse() {
    let m = model();
    let n1 = m.node("n1").expect("n1");
    assert_eq!(n1.created, "1764547200000");
    assert_eq!(n1.valid_from, "1764547200000");
    let n2 = m.node("n2").expect("n2");
    assert_eq!(n2.created, "1773532800000");
    // The edge's numeric valid_from also parses.
    assert_eq!(m.edges()[0].valid_from, "1764547200000");
}

/// G1 core: the timeline strip shows the real domain — dic 25 first,
/// dic 26 last — instead of ene 1970.
#[test]
fn timeline_shows_the_real_domain_not_epoch_zero() {
    let s = ViewSession::new(model());
    let t = s.timeline();
    // The corpus spans 13 months (dic 2025 – dic 2026): the strip covers
    // the whole real domain, not a truncated 12-cell window.
    assert_eq!(t.months.len(), 13);
    // First cell: December 2025 (the corpus minimum), not January 1970.
    assert_eq!(t.months[0].year, 2025);
    assert_eq!(t.months[0].month, 12);
    assert_eq!(t.months[0].label, "dic 2025");
    assert_eq!(t.months[0].count, 1);
    // March 2026 carries n2.
    let mar = t
        .months
        .iter()
        .find(|c| c.year == 2026 && c.month == 3)
        .expect("mar 26 cell");
    assert_eq!(mar.count, 1);
    // December 2026 carries n3 and its closed window (invalid_at in dec 26).
    let dic = t
        .months
        .iter()
        .find(|c| c.year == 2026 && c.month == 12)
        .expect("dic 26 cell");
    assert_eq!(dic.count, 1);
    assert!(dic.closed, "numeric invalid_at closes its month");
    // No cell anywhere claims 1970.
    assert!(!t.months.iter().any(|c| c.year == 1970));
}

/// G1: the swimlane axis places epoch-millisecond instants by their real
/// day — the corpus minimum at the origin, the maximum at the axis end —
/// instead of piling everything at the origin.
#[test]
fn swimlane_places_epoch_millisecond_instants_by_real_day() {
    let m = model();
    let pos = layout_design(&m, LayoutMode::SwimlaneTime);
    // n1 (2025-12-01) is the corpus minimum → axis origin.
    let p1 = pos["n1"];
    assert!(
        (p1.x - SWIMLANE_X_ORIGIN).abs() < 1e-3,
        "corpus min at the origin: got {p1:?}"
    );
    // n3 (2026-12-20) is the corpus maximum → axis end (384 days later).
    let p3 = pos["n3"];
    assert!(
        (p3.x - (SWIMLANE_X_ORIGIN + SWIMLANE_X_SPAN)).abs() < 1e-3,
        "corpus max at the axis end: got {p3:?}"
    );
    // n2 (2026-03-15, 104 days after the minimum) sits mid-axis, not at
    // the origin and not clamped to the end.
    let p2 = pos["n2"];
    let expected = SWIMLANE_X_ORIGIN + 104.0 / 384.0 * SWIMLANE_X_SPAN;
    assert!(
        (p2.x - expected).abs() < 1.0,
        "104 of 384 days mid-axis: got {:?}, expected x ≈ {expected}",
        p2
    );
    // The three nodes are not piled on one x.
    assert!(p1.x < p2.x && p2.x < p3.x, "ordered by real time");
}

/// G1 preserve: ISO-8601 documents keep parsing and rendering exactly as
/// before (the seeded fixture's timeline still starts at sep 26).
#[test]
fn iso_documents_keep_their_existing_rendering() {
    let m = MemoryGraphModel::from_json_str(include_str!("../fixtures/sample-graph.json"))
        .expect("seeded fixture");
    let s = ViewSession::new(m);
    let t = s.timeline();
    assert_eq!(t.months[0].year, 2026);
    assert_eq!(t.months[0].month, 9);
    assert_eq!(t.months[0].label, "sep 2026");
}

/// G1: the epoch-zero instants of the migrated store still render as what
/// they are (1970) — honest, not fabricated — and parse as instants.
#[test]
fn epoch_zero_instants_render_as_1970() {
    let m = MemoryGraphModel::from_json_str(
        r#"{"nodes":[{"id":"z","kind":"semantic","layer":"L0","state":"current","title":"t","content":"c","salience":0.5,"valence":0.0,"confidence":0.9,"valid_from":"1970-01-01T00:00:00.000Z","created":"1970-01-01T00:00:00.000Z","tags":[]}],"edges":[]}"#,
    )
    .expect("epoch-zero document");
    let s = ViewSession::new(m);
    let t = s.timeline();
    assert_eq!(t.months[0].year, 1970);
    assert_eq!(t.months[0].month, 1);
    assert_eq!(parse_instant_ms("1970-01-01T00:00:00.000Z"), Some(0));
}
