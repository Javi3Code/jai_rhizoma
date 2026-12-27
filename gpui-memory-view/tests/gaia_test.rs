//! G8 behavior tests: the optional top-level `gaia` block parses
//! defensively (every field optional, unknown keys ignored, old documents
//! without the block parse unchanged) and the per-session grouping is
//! deterministic. Pure — no window needed.

use rhizoma_view::gaia::{GaiaValue, format_action_ts};
use rhizoma_view::model::MemoryGraphModel;

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

/// A complete gaia block, shaped like the server's read-only seam.
const FULL_GAIA: &str = r#"{
  "available": true,
  "last_run": {
    "run_id": "run-000001",
    "started_at": "2026-12-25T18:58:33.931Z",
    "finished_at": "2026-12-25T18:58:34.100Z",
    "window_count": 12,
    "actions": 3,
    "ops": {"review": {"contradictions": 0}, "cure": {"actions": 1}}
  },
  "counters": {"runs": 4, "ops": 9, "cure_actions": 2, "quarantined": 1, "purged": 1},
  "audit": {"duplicates_removed": 2, "contradictions_detected": 1, "false_positives": 0},
  "quarantine": {"records": 3, "expired": 1, "bytes": 2048},
  "timeline": [
    {"ts": 1798225113884, "run_id": "provision", "op": "provision", "target": null, "outcome": "approved", "detail": {"created": true}},
    {"ts": 1798225113931, "run_id": "run-000001", "op": "review", "target": null, "outcome": "reviewed", "detail": {"contradictions": 0}},
    {"ts": 1798225113999, "run_id": "run-000001", "op": "cure", "target": "rec-7", "outcome": "applied", "detail": {}}
  ]
}"#;

fn model_with_gaia(gaia_json: &str) -> MemoryGraphModel {
    let doc = format!(r#"{{"schema":"rhizoma-view/1","nodes":[],"edges":[] ,"gaia":{gaia_json}}}"#);
    MemoryGraphModel::from_json_str(&doc).expect("document with a gaia block validates")
}

/// A complete block parses into every field.
#[test]
fn parses_a_complete_gaia_block() {
    let m = model_with_gaia(FULL_GAIA);
    let g = m.gaia().expect("the gaia block is present");
    assert_eq!(g.available, Some(true));
    assert!(g.is_available());

    let last = g.last_run.as_ref().expect("last_run");
    assert_eq!(last.run_id.as_deref(), Some("run-000001"));
    assert_eq!(last.window_count, Some(12));
    assert_eq!(last.actions, Some(3));
    assert!(last.ops.as_ref().is_some_and(|o| o.contains_key("review")));

    let counters = g.counters.as_ref().expect("counters");
    assert_eq!(counters.runs, Some(4));
    assert_eq!(counters.cure_actions, Some(2));
    assert_eq!(counters.quarantined, Some(1));

    let audit = g.audit.as_ref().expect("audit");
    assert_eq!(audit.duplicates_removed, Some(2));
    assert_eq!(audit.contradictions_detected, Some(1));

    let quarantine = g.quarantine.as_ref().expect("quarantine");
    assert_eq!(quarantine.records, Some(3));
    assert_eq!(quarantine.bytes, Some(2048));

    let timeline = g.timeline.as_ref().expect("timeline");
    assert_eq!(timeline.len(), 3);
    assert_eq!(timeline[0].run_id.as_deref(), Some("provision"));
    assert_eq!(timeline[2].target.as_deref(), Some("rec-7"));
}

/// An absent block, an empty block and `available: false` all parse —
/// the reader never breaks on the gaia key.
#[test]
fn absent_empty_and_unavailable_blocks_parse() {
    // No gaia key at all (the seeded fixture): gaia() is None.
    let m = MemoryGraphModel::from_json_str(FIXTURE).expect("seeded fixture");
    assert!(m.gaia().is_none(), "old documents carry no gaia block");

    // An empty block: present, all fields default.
    let m = model_with_gaia("{}");
    let g = m.gaia().expect("empty gaia block");
    assert!(!g.is_available());
    assert!(g.last_run.is_none());
    assert!(g.timeline.is_none());

    // available: false with a reason: the honest unconfigured state.
    let m = model_with_gaia(r#"{"available": false, "reason": "gaia not configured"}"#);
    let g = m.gaia().expect("gaia block");
    assert!(!g.is_available());
    assert_eq!(g.reason.as_deref(), Some("gaia not configured"));
}

/// Unknown keys inside the block are ignored (additive contract).
#[test]
fn unknown_gaia_keys_are_ignored() {
    let m = model_with_gaia(
        r#"{"available": true, "some_future_field": {"x": 1}, "counters": {"runs": 2, "new_counter": 5}}"#,
    );
    let g = m.gaia().expect("gaia block");
    assert!(g.is_available());
    assert_eq!(g.counters.as_ref().and_then(|c| c.runs), Some(2));
}

/// The per-session grouping: the timeline grouped by run_id, in
/// first-appearance order, each group keeping its action order.
#[test]
fn timeline_groups_by_run_in_first_appearance_order() {
    let m = model_with_gaia(FULL_GAIA);
    let g = m.gaia().expect("gaia block");
    let groups = g.runs_grouped();
    assert_eq!(groups.len(), 2);
    // "provision" appears first in the timeline, then "run-000001".
    assert_eq!(groups[0].run_id, "provision");
    assert_eq!(groups[0].actions.len(), 1);
    assert_eq!(groups[1].run_id, "run-000001");
    assert_eq!(groups[1].actions.len(), 2);
    assert_eq!(groups[1].actions[0].op.as_deref(), Some("review"));
    assert_eq!(groups[1].actions[1].op.as_deref(), Some("cure"));
}

/// Action timestamps render as readable UTC instants (epoch milliseconds
/// in, "YYYY-MM-DD HH:MM" out — never epoch 0, never "as if seconds").
#[test]
fn action_timestamps_render_readably() {
    assert_eq!(format_action_ts(1798225113884), "2026-12-25 18:58");
    assert_eq!(format_action_ts(0), "1970-01-01 00:00");
}

/// A timeline entry missing optional fields still parses.
#[test]
fn sparse_timeline_entries_parse() {
    let m = model_with_gaia(r#"{"available": true, "timeline": [{"ts": 1798225113884}]}"#);
    let g = m.gaia().expect("gaia block");
    let timeline = g.timeline.as_ref().expect("timeline");
    assert_eq!(timeline.len(), 1);
    assert_eq!(timeline[0].ts, 1798225113884);
    assert!(timeline[0].run_id.is_none());
    assert!(timeline[0].op.is_none());
}

/// The default GaiaValue is the honest "no data" state.
#[test]
fn default_gaia_value_is_unavailable() {
    let g = GaiaValue::default();
    assert!(!g.is_available());
    assert!(g.runs_grouped().is_empty());
}

/// The REAL G7 gaia block shape (from the live `rhiz export-view`):
/// `timeline` is a MAP `{count, entries, total_recorded}`, `last_run`
/// carries usize `actions`/`window_count` plus a per-op `ops` map and
/// unknown keys, `quarantine`/`counters`/`audit` are maps, action
/// entries carry unknown `backup`/`undo_seq` keys, and the block carries
/// unknown top-level keys (`cursor`, `footprint`, `note`). The reader
/// must accept all of it and populate the panel.
const REAL_GAIA_SHAPE: &str = r#"{
  "available": true,
  "note": "read-only gaia snapshot",
  "cursor": {"last_key": null},
  "footprint": {"by_area": {"state": 1213, "trace": 726}, "total_bytes": 1939},
  "counters": {"runs": 1, "ops": 0, "cure_actions": 0, "backups": 0, "backups_pruned": 0, "expired": 0, "purged": 0, "quarantined": 0, "reorder_entries": 0, "restored": 0, "undo_dropped": 0},
  "audit": {"contradictions_detected": 0, "duplicates_removed": 0, "false_positives": 0, "important_info_lost": 0, "obsolete_retired": 0, "restores_needed": 0},
  "last_run": {
    "run_id": "run-000001",
    "started_at": "2026-12-25T18:58:33.931Z",
    "finished_at": "2026-12-25T18:58:33.931Z",
    "window_count": 0,
    "actions": 0,
    "capped": false,
    "cursor_after": null,
    "cursor_before": null,
    "footprint_bytes": 1190,
    "ops": {"cure": {"actions": 0}, "purge": {"quarantined": 0, "refused": 0}, "reorder": {"applied": 0, "planner": "deterministic"}, "review": {"contradictions": 0, "duplicates": 0, "low_retention": 0, "metadata_gaps": 0}}
  },
  "quarantine": {"bytes": 0, "expired": 0, "records": 0},
  "timeline": {
    "count": 4,
    "total_recorded": 4,
    "entries": [
      {"ts": 1798225113884, "run_id": "provision", "op": "provision", "target": null, "outcome": "approved", "detail": {"created": true}, "backup": null, "undo_seq": null},
      {"ts": 1798225113931, "run_id": "run-000001", "op": "review", "target": null, "outcome": "reviewed", "detail": {"contradictions": 0, "count": 0, "duplicates": 0, "low_retention": 0, "metadata_gaps": 0}, "backup": null, "undo_seq": null},
      {"ts": 1798225113931, "run_id": "run-000001", "op": "reorder", "target": null, "outcome": "planned", "detail": {"applied": 0, "ledger_lines": 0, "planner": "deterministic"}, "backup": null, "undo_seq": null},
      {"ts": 1798225113931, "run_id": "run-000001", "op": "run", "target": null, "outcome": "completed", "detail": {"actions": 0, "capped": false, "window_count": 0}, "backup": null, "undo_seq": null}
    ]
  }
}"#;

/// The real G7 shape parses and the panel data is populated.
#[test]
fn parses_the_real_gaia_block_shape() {
    let m = model_with_gaia(REAL_GAIA_SHAPE);
    let g = m.gaia().expect("the real gaia block is present");
    assert!(g.is_available());

    // timeline is a MAP {count, entries} — the entries are recovered.
    let timeline = g.timeline.as_ref().expect("timeline entries");
    assert_eq!(timeline.len(), 4, "all 4 entries recovered from the map");
    assert_eq!(timeline[0].run_id.as_deref(), Some("provision"));
    assert_eq!(timeline[0].op.as_deref(), Some("provision"));
    assert_eq!(timeline[3].op.as_deref(), Some("run"));
    // unknown action keys (backup, undo_seq) ignored; detail is a map.
    assert!(
        timeline[0]
            .detail
            .as_ref()
            .is_some_and(|d| d.contains_key("created"))
    );

    // last_run: usize actions + window_count, ops is a per-op map,
    // unknown keys (capped, cursor_after, footprint_bytes) ignored.
    let last = g.last_run.as_ref().expect("last_run");
    assert_eq!(last.run_id.as_deref(), Some("run-000001"));
    assert_eq!(last.actions, Some(0));
    assert_eq!(last.window_count, Some(0));
    assert!(
        last.ops
            .as_ref()
            .is_some_and(|o| o.contains_key("review") && o.contains_key("cure"))
    );

    // quarantine + counters + audit are maps.
    assert_eq!(g.quarantine.as_ref().and_then(|q| q.records), Some(0));
    assert_eq!(g.counters.as_ref().and_then(|c| c.runs), Some(1));
    assert!(
        g.audit
            .as_ref()
            .is_some_and(|a| a.duplicates_removed == Some(0))
    );

    // panel data is populated: runs grouped by run_id, first-appearance
    // order (provision first, then run-000001 with its 3 actions).
    let groups = g.runs_grouped();
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].run_id, "provision");
    assert_eq!(groups[0].actions.len(), 1);
    assert_eq!(groups[1].run_id, "run-000001");
    assert_eq!(groups[1].actions.len(), 3);
}

/// PRESERVE: a bare-sequence timeline (the earlier shape) still parses.
#[test]
fn bare_sequence_timeline_still_parses() {
    let m = model_with_gaia(
        r#"{"available": true, "timeline": [{"ts": 1, "run_id": "r", "op": "review", "outcome": "ok"}]}"#,
    );
    let g = m.gaia().expect("gaia block");
    let timeline = g.timeline.as_ref().expect("timeline");
    assert_eq!(timeline.len(), 1);
    assert_eq!(timeline[0].op.as_deref(), Some("review"));
}

/// Defensive: `last_run.actions` as a per-op MAP does not break the
/// parse — the top-level integer tallies sum to the total.
#[test]
fn map_actions_do_not_break_the_parse() {
    let m = model_with_gaia(
        r#"{"available": true, "last_run": {"run_id": "r", "actions": {"cure": 2, "review": 3}}}"#,
    );
    let g = m.gaia().expect("gaia block");
    let last = g.last_run.as_ref().expect("last_run");
    assert_eq!(last.actions, Some(5), "per-op tallies sum to the total");
}
