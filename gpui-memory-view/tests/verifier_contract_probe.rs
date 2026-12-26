//! Independent verifier probe: the exact document shape `export_view()` emits
//! (schema rhizoma-view/1, additive layer/valence/state/edges) must parse and
//! validate in the real viewer model, including the `flagged` state and an
//! edge shaped `{id, from, to, rel, weight, valid_from}`.

use rhizoma_view::model::*;

const EXPORTED_SHAPE: &str = r#"{
  "schema": "rhizoma-view/1",
  "nodes": [
    {"id":"rec-w","kind":"semantic","layer":"L0","state":"current","title":"session context","content":"session context","salience":0.4,"valence":0.0,"confidence":0.8,"valid_from":"2020-09-13T12:26:40.000Z","created":"2020-09-13T12:26:40.000Z","tags":[],"source_path":"rhizoma"},
    {"id":"rec-q","kind":"episodic","layer":"L4","state":"flagged","title":"parked","content":"parked","salience":0.4,"valence":0.0,"confidence":0.8,"valid_from":"2020-09-13T12:26:40.000Z","created":"2020-09-13T12:26:40.000Z","tags":[],"source_path":"rhizoma"},
    {"id":"rec-s","kind":"semantic","layer":"L3","state":"superseded","title":"concept","content":"concept","salience":0.4,"valence":0.0,"confidence":0.8,"valid_from":"2020-09-13T12:26:40.000Z","created":"2020-09-13T12:26:40.000Z","invalid_at":"2021-09-13T12:26:40.000Z","tags":[],"source_path":"rhizoma"},
    {"id":"rec-r","kind":"relational","layer":"L5","state":"current","title":"relation","content":"relation","salience":0.4,"valence":0.0,"confidence":0.8,"valid_from":"2020-09-13T12:26:40.000Z","created":"2020-09-13T12:26:40.000Z","tags":[],"source_path":"rhizoma"}
  ],
  "edges": [
    {"id":"rec-q->rec-s:mentions","from":"rec-q","to":"rec-s","rel":"mentions","weight":0.7,"valid_from":"2020-09-13T12:26:40.000Z"}
  ]
}"#;

#[test]
fn probe_exported_document_shape_parses_in_viewer_model() {
    let m = MemoryGraphModel::from_json_str(EXPORTED_SHAPE)
        .expect("the exporter's emitted shape parses and validates in the viewer");
    let counts = m.status_counts();
    assert_eq!(counts.nodes, 4);
    assert_eq!(counts.edges, 1);
    assert_eq!(counts.flagged, 1, "flagged state renders");
    assert_eq!(counts.superseded, 1, "superseded state renders");
    let edge = &m.edges()[0];
    assert_eq!(edge.rel, "mentions");
    assert!((edge.weight - 0.7).abs() < f32::EPSILON);
}
