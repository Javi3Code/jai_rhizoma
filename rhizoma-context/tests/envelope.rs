//! A2A portable memory envelope: export, parse, inspect, merge with provenance
//! preservation and refusal on scope crossing.

mod common;

use common::*;
use rhizoma_context::*;
use rhizoma_domain::{Contribution, OpKind, Provenance, RelationKind, Scope};

fn provenance() -> Provenance {
    Provenance::new(source()).with_contribution(Contribution::new(
        agent("agent:ada"),
        ts(1_000),
        OpKind::Create,
        None,
    ))
}

fn header(agent_raw: &str) -> EnvelopeHeader {
    EnvelopeHeader::new(agent(agent_raw), ts(1_000_000))
}

fn record(id_raw: &str, title: &str, content: &str) -> EnvelopeRecord {
    EnvelopeRecord::new(id(id_raw), title, content)
}

fn relation(from: &str, to: &str, kind: RelationKind) -> EnvelopeRelation {
    EnvelopeRelation::new(id(from), id(to), kind)
}

#[test]
fn export_orders_records_and_relations_by_id() {
    let records = vec![
        record("rec-2", "T2", "two"),
        record("rec-1", "T1", "one"),
    ];
    let relations = vec![relation("rec-1", "rec-2", RelationKind::Mentions)];
    let envelope = export_envelope(records, relations, header("agent:ada")).expect("exports");
    assert_eq!(envelope.envelope_version, ENVELOPE_VERSION);
    let ids: Vec<String> = envelope.records.iter().map(|r| r.id.to_string()).collect();
    assert_eq!(ids, vec!["rec-1", "rec-2"]);
    assert_eq!(envelope.relations.len(), 1);
    assert_eq!(envelope.relations[0].id, "rel:rec-1->rec-2:mentions");
    assert_eq!(envelope.relations[0].weight, DEFAULT_WEIGHT);
}

#[test]
fn export_fills_record_defaults_and_keeps_extra_keys() {
    let records = vec![record("rec-1", "T1", "one").with_extra("custom", "kept")];
    let envelope = export_envelope(records, Vec::new(), header("agent:ada")).expect("exports");
    let exported = &envelope.records[0];
    assert_eq!(exported.source, "");
    assert!(exported.tags.is_empty());
    assert_eq!(exported.salience, 0.0);
    assert_eq!(exported.valence, 0.0);
    assert_eq!(
        exported.extra.get("custom"),
        Some(&serde_json::Value::String("kept".to_string()))
    );
}

#[test]
fn parse_round_trips_an_exported_envelope() {
    let records = vec![record("rec-1", "T1", "one")
        .with_source("knowledge")
        .with_tags(vec!["ops".to_string()])
        .with_salience(0.5)
        .with_valence(-0.25)
        .with_scope(Scope::Global)
        .with_provenance(provenance())
        .with_validity(Some(ts(1_000)), None)];
    let relations = vec![relation("rec-1", "rec-1b", RelationKind::Mentions)];
    let records = {
        let mut all = records;
        all.push(record("rec-1b", "T1b", "one-b"));
        all
    };
    let envelope = export_envelope(records, relations, header("agent:ada")).expect("exports");
    let document = serde_json::to_value(&envelope).expect("serializes");
    let parsed = parse_envelope(&document).expect("parses");
    assert_eq!(parsed, envelope);
}

#[test]
fn parse_accepts_iso_instants_for_the_header_and_validity() {
    let document = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [{
            "id": "rec-1",
            "title": "T1",
            "content": "one",
            "valid_from": "2026-01-02T03:04:05Z",
            "invalid_at": "2026-01-03T00:00:00Z"
        }],
        "relations": []
    });
    let envelope = parse_envelope(&document).expect("parses");
    assert_eq!(envelope.created_at, ts(1_767_323_045_000));
    assert_eq!(envelope.records[0].valid_from, Some(ts(1_767_323_045_000)));
    assert_eq!(
        envelope.records[0].invalid_at,
        Some(ts(1_767_398_400_000))
    );
}

#[test]
fn an_unsupported_or_missing_version_is_refused() {
    let mut document = serde_json::json!({
        "envelope_version": 2,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [],
        "relations": []
    });
    let error = parse_envelope(&document).expect_err("refuses");
    assert!(error.to_string().contains("envelope_version"));
    assert!(error.to_string().contains("unsupported"));

    let object = document.as_object_mut().expect("object");
    object.remove("envelope_version");
    let error = parse_envelope(&document).expect_err("refuses");
    assert!(error.to_string().contains("envelope_version missing"));
}

#[test]
fn the_header_requires_an_agent_a_created_at_and_a_valid_scope() {
    let missing_created = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "records": [],
        "relations": []
    });
    let error = parse_envelope(&missing_created).expect_err("refuses");
    assert!(error.to_string().contains("created_at is required"));

    let empty_agent = serde_json::json!({
        "envelope_version": 1,
        "agent": "  ",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [],
        "relations": []
    });
    let error = parse_envelope(&empty_agent).expect_err("refuses");
    assert!(error.to_string().contains("agent must not be empty"));

    let bad_kind = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "scope": {"kind": "bogus"},
        "records": [],
        "relations": []
    });
    let error = parse_envelope(&bad_kind).expect_err("refuses");
    assert!(error.to_string().contains("unknown scope kind"));

    let bad_visibility = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "scope": {"visibility": "bogus"},
        "records": [],
        "relations": []
    });
    let error = parse_envelope(&bad_visibility).expect_err("refuses");
    assert!(error.to_string().contains("unknown scope visibility"));
}

#[test]
fn duplicate_record_and_relation_ids_are_refused() {
    let duplicate_records = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [
            {"id": "rec-1", "title": "T", "content": "a"},
            {"id": "rec-1", "title": "T", "content": "b"}
        ],
        "relations": []
    });
    let error = parse_envelope(&duplicate_records).expect_err("refuses");
    assert!(error.to_string().contains("duplicate record id rec-1"));

    let duplicate_relations = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [
            {"id": "rec-1", "title": "T", "content": "a"},
            {"id": "rec-2", "title": "T", "content": "b"}
        ],
        "relations": [
            {"from": "rec-1", "to": "rec-2", "kind": "mentions"},
            {"from": "rec-1", "to": "rec-2", "kind": "mentions"}
        ]
    });
    let error = parse_envelope(&duplicate_relations).expect_err("refuses");
    assert!(error.to_string().contains("duplicate relation id"));
}

#[test]
fn a_relation_needs_exported_endpoints_and_no_self_loop() {
    let unknown_endpoint = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [{"id": "rec-1", "title": "T", "content": "a"}],
        "relations": [{"from": "rec-1", "to": "missing", "kind": "mentions"}]
    });
    let error = parse_envelope(&unknown_endpoint).expect_err("refuses");
    assert!(error.to_string().contains("unknown endpoint missing"));

    let self_loop = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [{"id": "rec-1", "title": "T", "content": "a"}],
        "relations": [{"from": "rec-1", "to": "rec-1", "kind": "mentions"}]
    });
    let error = parse_envelope(&self_loop).expect_err("refuses");
    assert!(error.to_string().contains("self-loop"));
}

#[test]
fn an_unknown_relation_kind_is_refused() {
    let document = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [
            {"id": "rec-1", "title": "T", "content": "a"},
            {"id": "rec-2", "title": "T", "content": "b"}
        ],
        "relations": [{"from": "rec-1", "to": "rec-2", "kind": "bogus"}]
    });
    let error = parse_envelope(&document).expect_err("refuses");
    assert!(error.to_string().contains("unknown relation kind"));
}

#[test]
fn numeric_ranges_and_provenance_shapes_are_validated() {
    let mut envelope = export_envelope(
        vec![record("rec-1", "T1", "one")],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");
    envelope.records[0].salience = 1.5;
    let error = parse_envelope(&serde_json::to_value(&envelope).expect("json")).expect_err("refuses");
    assert!(error.to_string().contains("salience"));
    assert!(error.to_string().contains("out of range"));

    let bad_provenance = serde_json::json!({
        "envelope_version": 1,
        "agent": "agent:ada",
        "created_at": "2026-01-02T03:04:05Z",
        "records": [{
            "id": "rec-1",
            "title": "T1",
            "content": "one",
            "provenance": "not a mapping"
        }],
        "relations": []
    });
    let error = parse_envelope(&bad_provenance).expect_err("refuses");
    assert!(error.to_string().contains("provenance must be a mapping"));
}

#[test]
fn merge_adds_new_records_and_keeps_already_present_ones() {
    let local = export_envelope(
        vec![
            record("rec-1", "T1", "one"),
            record("rec-2", "T2", "two"),
        ],
        vec![relation("rec-1", "rec-2", RelationKind::Mentions)],
        header("agent:ada"),
    )
    .expect("exports");
    let incoming = export_envelope(
        vec![
            record("rec-1", "T1", "one"),
            record("rec-2", "T2", "two"),
            record("rec-3", "T3", "three").with_provenance(provenance()),
        ],
        vec![
            relation("rec-1", "rec-2", RelationKind::Mentions),
            relation("rec-1", "rec-3", RelationKind::Mentions),
        ],
        header("agent:bob"),
    )
    .expect("exports");
    let guard = ScopeGuard::new(agent("agent:ada"));
    let report = merge_envelopes(&local, &incoming, &guard).expect("merges");
    assert_eq!(report.added_records, 1);
    assert_eq!(report.already_present_records, 2);
    assert_eq!(report.conflicting_records, 0);
    assert_eq!(report.added_relations, 1);
    assert_eq!(report.already_present_relations, 1);
    assert_eq!(report.conflicting_relations, 0);
    assert!(report.conflicts.is_empty());
    let ids: Vec<String> = report.records.iter().map(|r| r.id.to_string()).collect();
    assert_eq!(ids, vec!["rec-1", "rec-2", "rec-3"]);
    let added = report
        .records
        .iter()
        .find(|r| r.id == id("rec-3"))
        .expect("rec-3");
    assert_eq!(added.provenance, Some(provenance()));
}

#[test]
fn a_same_id_conflict_keeps_the_local_record_and_preserves_the_incoming_one() {
    let local = export_envelope(
        vec![record("rec-1", "T1", "local content")],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");
    let incoming = export_envelope(
        vec![record("rec-1", "T1", "incoming content").with_provenance(provenance())],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");
    let guard = ScopeGuard::new(agent("agent:ada"));
    let report = merge_envelopes(&local, &incoming, &guard).expect("merges");
    assert_eq!(report.conflicting_records, 1);
    assert_eq!(report.added_records, 0);
    assert_eq!(report.records.len(), 1);
    assert_eq!(report.records[0].content, "local content");
    assert_eq!(report.conflicts.len(), 1);
    let conflict = &report.conflicts[0];
    assert_eq!(conflict.kind, ConflictKind::Record);
    assert_eq!(conflict.id, "rec-1");
    assert_eq!(
        conflict.incoming.get("content"),
        Some(&serde_json::Value::String("incoming content".to_string()))
    );
    assert!(conflict.incoming.get("provenance").is_some());
}

#[test]
fn a_relation_conflict_keeps_the_local_edge() {
    let local = export_envelope(
        vec![record("rec-1", "T1", "one"), record("rec-2", "T2", "two")],
        vec![relation("rec-1", "rec-2", RelationKind::Mentions).with_weight(0.5)],
        header("agent:ada"),
    )
    .expect("exports");
    let incoming = export_envelope(
        vec![record("rec-1", "T1", "one"), record("rec-2", "T2", "two")],
        vec![relation("rec-1", "rec-2", RelationKind::Mentions).with_weight(0.9)],
        header("agent:ada"),
    )
    .expect("exports");
    let guard = ScopeGuard::new(agent("agent:ada"));
    let report = merge_envelopes(&local, &incoming, &guard).expect("merges");
    assert_eq!(report.conflicting_relations, 1);
    assert_eq!(report.relations.len(), 1);
    assert_eq!(report.relations[0].weight, 0.5);
    assert_eq!(report.conflicts[0].kind, ConflictKind::Relation);
}

#[test]
fn merging_an_envelope_with_itself_is_idempotent() {
    let envelope = export_envelope(
        vec![
            record("rec-1", "T1", "one"),
            record("rec-2", "T2", "two"),
        ],
        vec![relation("rec-1", "rec-2", RelationKind::Mentions)],
        header("agent:ada"),
    )
    .expect("exports");
    let guard = ScopeGuard::new(agent("agent:ada"));
    let report = merge_envelopes(&envelope, &envelope, &guard).expect("merges");
    assert_eq!(report.added_records, 0);
    assert_eq!(report.already_present_records, 2);
    assert_eq!(report.added_relations, 0);
    assert_eq!(report.already_present_relations, 1);
    assert!(report.conflicts.is_empty());
    assert_eq!(report.records.len(), 2);
}

#[test]
fn a_dangling_relation_endpoint_refuses_the_merge() {
    let local = export_envelope(
        vec![record("rec-1", "T1", "one")],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");
    let mut incoming = export_envelope(
        vec![
            record("rec-1", "T1", "one"),
            record("rec-2", "T2", "two"),
        ],
        vec![relation("rec-1", "rec-2", RelationKind::Mentions)],
        header("agent:ada"),
    )
    .expect("exports");
    // Drop the endpoint record from the incoming envelope after export.
    incoming.records.retain(|r| r.id != id("rec-2"));
    let guard = ScopeGuard::new(agent("agent:ada"));
    let error = merge_envelopes(&local, &incoming, &guard).expect_err("refuses");
    assert!(error.to_string().contains("unknown endpoint rec-2"));
}

#[test]
fn a_scope_crossing_record_refuses_the_whole_merge() {
    let local = export_envelope(
        vec![record("rec-1", "T1", "one")],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");
    let incoming = export_envelope(
        vec![
            record("rec-2", "T2", "shared").with_scope(Scope::Global),
            record("rec-3", "T3", "bob's private record")
                .with_scope(Scope::Private(agent("agent:bob"))),
        ],
        Vec::new(),
        header("agent:bob"),
    )
    .expect("exports");
    let guard = ScopeGuard::new(agent("agent:ada"));
    let error = merge_envelopes(&local, &incoming, &guard).expect_err("refuses");
    match &error {
        ContextError::ScopeViolation {
            agent,
            action,
            subject,
        } => {
            assert_eq!(agent, "agent:ada");
            assert_eq!(*action, "write");
            assert_eq!(subject, "record rec-3");
        }
        other => panic!("unexpected error: {other:?}"),
    }

    // The owner itself may ingest its own private record.
    let bob = ScopeGuard::new(agent("agent:bob"));
    let report = merge_envelopes(&local, &incoming, &bob).expect("merges");
    assert_eq!(report.added_records, 2);
}

#[test]
fn a_private_envelope_header_from_another_agent_is_a_scope_crossing() {
    let local = export_envelope(Vec::new(), Vec::new(), header("agent:ada")).expect("exports");
    let scope = EnvelopeScope::default()
        .with_kind("project")
        .with_visibility("private");
    let incoming = export_envelope(
        vec![record("rec-1", "T1", "one").with_scope(Scope::Private(agent("agent:bob")))],
        Vec::new(),
        EnvelopeHeader::new(agent("agent:bob"), ts(1_000_000)).with_scope(scope.clone()),
    )
    .expect("exports");
    let ada = ScopeGuard::new(agent("agent:ada"));
    let error = merge_envelopes(&local, &incoming, &ada).expect_err("refuses");
    assert!(matches!(error, ContextError::ScopeViolation { .. }));

    // A shared header scope is not a crossing, and a record shared with the
    // receiver is writable by it.
    let shared = EnvelopeScope::default().with_visibility("shared");
    let header = EnvelopeHeader::new(agent("agent:bob"), ts(1_000_000)).with_scope(shared);
    let shared_record = record("rec-1", "T1", "one")
        .with_scope(Scope::shared(vec![agent("agent:ada"), agent("agent:bob")]).expect("shared"));
    let incoming_shared = export_envelope(vec![shared_record], Vec::new(), header).expect("exports");
    let report = merge_envelopes(&local, &incoming_shared, &ada).expect("merges");
    assert_eq!(report.added_records, 1);
}

#[test]
fn envelope_json_is_deterministic_and_newline_terminated() {
    let envelope = export_envelope(
        vec![record("rec-1", "T1", "one").with_extra("zeta", 1).with_extra("alpha", 2)],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");
    let first = envelope_to_json(&envelope).expect("json");
    let second = envelope_to_json(&envelope).expect("json");
    assert_eq!(first, second);
    assert!(first.ends_with("\n"));
    // The document round-trips through the parser unchanged.
    let document: serde_json::Value = serde_json::from_str(&first).expect("valid json");
    assert_eq!(parse_envelope(&document).expect("parses"), envelope);
    // Pass-through keys serialize deterministically (sorted map order).
    let alpha = first.find("\"alpha\"").expect("alpha key");
    let zeta = first.find("\"zeta\"").expect("zeta key");
    assert!(alpha < zeta, "extra keys must serialize sorted");
}

#[test]
fn write_envelope_validates_before_creating_anything() {
    let dir = tempfile::tempdir().expect("temp dir");
    let envelope = export_envelope(
        vec![record("rec-1", "T1", "one")],
        Vec::new(),
        header("agent:ada"),
    )
    .expect("exports");

    let path = dir.path().join("nested").join("envelope.json");
    write_envelope(&path, &envelope).expect("writes");
    let written = std::fs::read_to_string(&path).expect("readable");
    assert_eq!(written, envelope_to_json(&envelope).expect("json"));
    assert!(!path.with_extension("json.tmp").exists());

    let mut invalid = envelope.clone();
    invalid.records[0].valence = 5.0;
    let rejected = dir.path().join("rejected.json");
    let error = write_envelope(&rejected, &invalid).expect_err("refuses");
    assert!(error.to_string().contains("valence"));
    assert!(!rejected.exists());
}

#[test]
fn inspect_summarizes_the_envelope() {
    let scope = EnvelopeScope::default().with_visibility("shared");
    let envelope = export_envelope(
        vec![
            record("rec-1", "T1", "one")
                .with_scope(Scope::Global)
                .with_provenance(provenance()),
            record("rec-2", "T2", "two"),
        ],
        vec![relation("rec-1", "rec-2", RelationKind::Mentions)],
        EnvelopeHeader::new(agent("agent:ada"), ts(1_000_000)).with_scope(scope.clone()),
    )
    .expect("exports");
    let inspection = inspect_envelope(&envelope).expect("inspects");
    assert_eq!(inspection.envelope_version, ENVELOPE_VERSION);
    assert_eq!(inspection.agent, agent("agent:ada"));
    assert_eq!(inspection.created_at, ts(1_000_000));
    assert_eq!(inspection.scope, Some(scope));
    assert_eq!(inspection.record_count, 2);
    assert_eq!(inspection.relation_count, 1);
    assert_eq!(inspection.records_with_provenance, 1);
    assert_eq!(inspection.scopes.get("global"), Some(&1));
    assert_eq!(inspection.scopes.get("unscoped"), Some(&1));
}
