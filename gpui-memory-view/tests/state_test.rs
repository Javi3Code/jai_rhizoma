//! Behavior tests for the pure interaction session (`state.rs`): display
//! states, filter actions, selection/hover, inspector data and the
//! timeline. No window needed — the view (`ui` feature) consumes the same
//! session through its public API.

use rhizoma_view::layout::LayoutMode;
use rhizoma_view::model::{Kind, Layer, MemoryGraphModel, State};
use rhizoma_view::state::{DisplayState, EdgeDirection, ViewSession};

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

fn model() -> MemoryGraphModel {
    MemoryGraphModel::from_json_str(FIXTURE).expect("the seeded fixture validates")
}

fn session() -> ViewSession {
    ViewSession::new(model())
}

#[test]
fn display_states_are_data_driven_and_overrideable() {
    let mut s = session();
    assert_eq!(s.display_state(), DisplayState::Populated);

    // No match: the query is preserved, criteria are never erased.
    s.set_query(Some("zzz-no-match".into()));
    assert_eq!(s.display_state(), DisplayState::NoMatch);
    assert_eq!(s.filter().query.as_deref(), Some("zzz-no-match"));
    assert!(s.visible_nodes().is_empty());
    assert!(s.filter().is_active());

    // Clearing the criteria returns to populated.
    s.clear_filters();
    assert!(!s.filter().is_active());
    assert_eq!(s.display_state(), DisplayState::Populated);

    // Manual override (the loading state) wins over the data-driven state.
    s.set_state_override(Some(DisplayState::Loading));
    assert_eq!(s.display_state(), DisplayState::Loading);
    s.set_state_override(None);
    assert_eq!(s.display_state(), DisplayState::Populated);

    // Empty corpus is its own state, distinct from no-match.
    let empty = ViewSession::new(
        MemoryGraphModel::from_json_str(r#"{"nodes":[],"edges":[]}"#).expect("empty graph"),
    );
    assert_eq!(empty.display_state(), DisplayState::Empty);
    let mut forced = empty;
    forced.set_state_override(Some(DisplayState::NoMatch));
    assert_eq!(forced.display_state(), DisplayState::NoMatch);
}

#[test]
fn filter_actions_route_through_the_session() {
    let mut s = session();

    // Toggling a layer activates only that layer (empty set means "all").
    assert!(s.toggle_layer(Layer::L2));
    assert_eq!(s.visible_nodes().len(), 7);
    let counts = s.visible_counts();
    assert_eq!(counts.nodes, 7);
    assert_eq!(counts.edges, 3); // e05, e03, e09
    assert_eq!(counts.total_nodes, 16);
    assert_eq!(counts.total_edges, 15);

    // Same toggle removes it again; empty set → all visible.
    assert!(s.toggle_layer(Layer::L2));
    assert_eq!(s.visible_nodes().len(), 16);

    // Kind ∧ state: semantic ∧ current = 6 (mem_0296 is the superseded semantic).
    assert!(s.toggle_kind(Kind::Semantic));
    assert!(s.toggle_state(State::Current));
    assert_eq!(s.visible_nodes().len(), 6);

    // Salience minimum narrows to the single 0.92 semantic.
    assert!(s.set_min_salience(Some(0.9)));
    let ids: Vec<&str> = s.visible_nodes().iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["mem_0417"]);

    // A query that matches nothing flips the state without erasing criteria.
    assert!(s.set_query(Some("zzz".into())));
    assert_eq!(s.display_state(), DisplayState::NoMatch);
    assert_eq!(s.filter().query.as_deref(), Some("zzz"));

    // Clear resets every criterion.
    s.clear_filters();
    assert!(!s.filter().is_active());
    assert_eq!(s.filter().query, None);
    assert_eq!(s.visible_nodes().len(), 16);
    assert_eq!(s.display_state(), DisplayState::Populated);
}

#[test]
fn selection_and_hover_report_changes() {
    let mut s = session();
    assert!(s.interaction().selected.is_none());
    assert!(s.select(Some("mem_0417".into())));
    assert!(!s.select(Some("mem_0417".into())), "unchanged selection");
    assert_eq!(s.interaction().selected.as_deref(), Some("mem_0417"));
    assert!(s.select(None));
    assert!(!s.select(None));

    assert!(s.hover(Some("mem_0101".into())));
    assert!(!s.hover(Some("mem_0101".into())));
    assert!(s.hover(None));
}

#[test]
fn inspector_follows_selection_and_keeps_hidden_selection() {
    let mut s = session();
    assert!(s.inspector().is_none());

    s.select(Some("mem_0417".into()));
    let insp = s.inspector().expect("selection shows in the inspector");
    assert_eq!(insp.node.id, "mem_0417");
    // mem_0417 has exactly one incident edge: e03 out to mem_0296.
    assert_eq!(insp.related.len(), 1);
    let r = &insp.related[0];
    assert_eq!(r.edge.id, "e03");
    assert!(matches!(r.direction, EdgeDirection::Outgoing));
    assert_eq!(r.other.id, "mem_0296");

    // mem_0296 has one incoming (e03) and one outgoing (e05) edge.
    s.select(Some("mem_0296".into()));
    let insp = s.inspector().expect("selection shows");
    assert_eq!(insp.related.len(), 2);
    let directions: Vec<EdgeDirection> = insp.related.iter().map(|r| r.direction).collect();
    assert!(directions.contains(&EdgeDirection::Incoming));
    assert!(directions.contains(&EdgeDirection::Outgoing));

    // A hidden selection stays in the inspector (GPUI-NOTES §5).
    s.set_query(Some("zzz".into()));
    assert!(s.visible_nodes().is_empty());
    let insp = s.inspector().expect("hidden selection stays");
    assert_eq!(insp.node.id, "mem_0296");

    s.select(None);
    assert!(s.inspector().is_none());
}

#[test]
fn layout_mode_switch_reports_changes() {
    let mut s = session();
    assert_eq!(s.layout_mode(), LayoutMode::LayerColumns);
    assert!(s.set_layout_mode(LayoutMode::SwimlaneTime));
    assert_eq!(s.layout_mode(), LayoutMode::SwimlaneTime);
    assert!(!s.set_layout_mode(LayoutMode::SwimlaneTime));
    assert!(s.set_layout_mode(LayoutMode::RadialRings));
    assert_eq!(s.layout_mode(), LayoutMode::RadialRings);
}

#[test]
fn timeline_is_deterministic_and_data_driven() {
    let s = session();
    let t = s.timeline();
    // 12 cells starting at the earliest created month (sept 2026).
    assert_eq!(t.months.len(), 12);
    assert_eq!(t.months[0].year, 2026);
    assert_eq!(t.months[0].month, 9);
    assert_eq!(t.months[0].count, 1); // sep: mem_0101
    let total: usize = t.months.iter().map(|c| c.count).sum();
    assert_eq!(total, 16);
    assert!(!t.months.iter().any(|c| c.label.is_empty()));

    let nov = t
        .months
        .iter()
        .find(|c| c.year == 2026 && c.month == 11)
        .unwrap();
    assert_eq!(nov.count, 9);
    assert!(!nov.closed);
    let dic = t
        .months
        .iter()
        .find(|c| c.year == 2026 && c.month == 12)
        .unwrap();
    assert_eq!(dic.count, 6);
    // dic 2026 holds the closed windows (invalid_at 2026-12-02).
    assert!(dic.closed);

    // Determinism: same corpus → same timeline.
    let s2 = session();
    assert_eq!(s.timeline().months, s2.timeline().months);

    // Empty corpus: no cells (zeros are real zeros, never fabricated).
    let empty = ViewSession::new(
        MemoryGraphModel::from_json_str(r#"{"nodes":[],"edges":[]}"#).expect("empty graph"),
    );
    assert!(empty.timeline().months.is_empty());
}
