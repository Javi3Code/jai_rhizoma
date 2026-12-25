//! Contract tests for the transactive-memory surface (`transactive_who_knows`),
//! ported head for head from the audited `tests/test_memory_transactive.py` and
//! driven through the public interface only.

use rhizoma_memory::transactive::{
    KnowsRecord, OVERLAP_POINT_PER_TOKEN, SCOPE_KINDS, SCORE_CAP_POINTS, ScopeKind,
    ScopeSummaryRow, TAG_EXACT_POINTS, TOPIC_EXACT_POINTS, build_index, owners_for_scope_kind,
    scope_summary, topic_holders, who_knows,
};
use rhizoma_memory::{MemoryError, MemoryResult};

/// Asserts the call refused with exactly `expected` as its configuration message.
fn exact_error<T: std::fmt::Debug>(result: MemoryResult<T>, expected: &str) {
    match result {
        Err(MemoryError::Configuration(message)) => assert_eq!(message, expected),
        other => panic!("expected the exact refusal {expected:?}, got {other:?}"),
    }
}

fn rec(id: &str, owner: &str, scope_kind: &str) -> KnowsRecord {
    KnowsRecord::new(
        id,
        owner,
        ScopeKind::parse(scope_kind).expect("valid scope kind"),
    )
    .expect("valid record")
}

fn deployed(id: &str, owner: &str, topic: &str) -> KnowsRecord {
    rec(id, owner, "agent")
        .with_topics(vec![topic.to_string()])
        .expect("valid topics")
}

fn ranked(rows: &[(String, f64)]) -> Vec<(&str, f64)> {
    rows.iter()
        .map(|(owner, score)| (owner.as_str(), *score))
        .collect()
}

// --- KnowsRecord: construction and validation ------------------------------------

#[test]
fn scope_kind_vocabulary_matches_the_repo_scopes() {
    assert_eq!(SCOPE_KINDS, ["agent", "project", "user"]);
    assert_eq!(ScopeKind::Agent.as_str(), "agent");
    assert_eq!(ScopeKind::Project.as_str(), "project");
    assert_eq!(ScopeKind::User.as_str(), "user");
    assert_eq!(
        ScopeKind::parse("project").expect("parses"),
        ScopeKind::Project
    );
    assert_eq!(ScopeKind::ALL.len(), 3);
}

#[test]
fn record_defaults_are_empty_text_and_no_salience() {
    let record = KnowsRecord::new("r1", "atlas", ScopeKind::Agent).expect("valid");
    assert!(record.topics().is_empty());
    assert!(record.tags().is_empty());
    assert_eq!(record.title(), "");
    assert_eq!(record.content(), "");
    assert_eq!(record.salience(), None);
    assert_eq!(record.id(), "r1");
    assert_eq!(record.owner(), "atlas");
    assert_eq!(record.scope_kind(), ScopeKind::Agent);
}

#[test]
fn record_validation_messages_are_exact() {
    exact_error(
        KnowsRecord::new("", "atlas", ScopeKind::Agent),
        "KnowsRecord id must be a non-empty string, got \"\"",
    );
    exact_error(
        KnowsRecord::new("   ", "atlas", ScopeKind::Agent),
        "KnowsRecord id must be a non-empty string, got \"   \"",
    );
    exact_error(
        KnowsRecord::new("r1", "", ScopeKind::Agent),
        "KnowsRecord owner must be a non-empty string, got \"\"",
    );
    exact_error(
        ScopeKind::parse("team"),
        "KnowsRecord scope_kind must be one of 'agent', 'project', 'user', got \"team\"",
    );
    exact_error(
        ScopeKind::parse("personal"),
        "KnowsRecord scope_kind must be one of 'agent', 'project', 'user', got \"personal\"",
    );
    let record = rec("r1", "atlas", "agent");
    exact_error(
        record
            .clone()
            .with_topics(vec!["deploy".to_string(), String::new()]),
        "KnowsRecord topics must be a tuple of non-empty strings, got [\"deploy\", \"\"]",
    );
    exact_error(
        record.clone().with_tags(vec!["   ".to_string()]),
        "KnowsRecord tags must be a tuple of non-empty strings, got [\"   \"]",
    );
    exact_error(
        record.clone().with_salience(f64::NAN),
        "KnowsRecord salience must be a finite number or None, got NaN",
    );
    exact_error(
        record.clone().with_salience(1.5),
        "KnowsRecord salience must be within [0.0, 1.0], got 1.5",
    );
    exact_error(
        record.with_salience(-0.1),
        "KnowsRecord salience must be within [0.0, 1.0], got -0.1",
    );
}

#[test]
fn record_accepts_boundary_values() {
    let record = rec("r1", "atlas", "user")
        .with_topics(vec!["deploy".to_string()])
        .expect("valid topics")
        .with_tags(vec!["ops".to_string()])
        .expect("valid tags")
        .with_text("", "")
        .with_salience(0.0)
        .expect("valid salience");
    assert_eq!(record.salience(), Some(0.0));
    assert_eq!(
        rec("r2", "a", "agent")
            .with_salience(1.0)
            .expect("valid salience")
            .salience(),
        Some(1.0)
    );
    assert_eq!(record.topics(), ["deploy"]);
    assert_eq!(record.tags(), ["ops"]);
}

// --- build_index: validation and determinism --------------------------------------

#[test]
fn build_index_refuses_duplicate_record_ids() {
    exact_error(
        build_index(&[rec("r1", "atlas", "agent"), rec("r1", "other", "agent")]),
        "build_index: duplicate record id \"r1\"; record ids must be unique",
    );
}

#[test]
fn build_index_is_deterministic_across_insertion_orders() {
    let records = vec![
        rec("r3", "cobalt", "project")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid"),
        deployed("r1", "atlas", "Deploy Ops"),
        rec("r2", "beacon", "agent")
            .with_tags(vec!["monitoring".to_string()])
            .expect("valid"),
    ];
    let first = build_index(&records).expect("unique ids");
    let mut reversed = records.clone();
    reversed.reverse();
    let second = build_index(&reversed).expect("unique ids");
    assert_eq!(first, second);
    // One documented total order: records sorted by (owner, id).
    let ids: Vec<&str> = first.records().iter().map(KnowsRecord::id).collect();
    assert_eq!(ids, ["r1", "r2", "r3"]);
}

#[test]
fn build_index_never_mutates_its_input() {
    let records = vec![
        deployed("r1", "atlas", "deploy"),
        rec("r2", "beacon", "agent")
            .with_tags(vec!["monitoring".to_string()])
            .expect("valid"),
    ];
    let before = records.clone();
    let _index = build_index(&records).expect("unique ids");
    assert_eq!(records, before);
}

#[test]
fn the_index_of_no_records_is_the_empty_index() {
    let index = build_index(&[]).expect("empty is fine");
    assert!(index.records().is_empty());
    assert!(index.topic_owners().is_empty());
    assert!(index.tag_owners().is_empty());
    assert!(
        who_knows(&index, "deploy", None, None)
            .expect("valid")
            .is_empty()
    );
    assert!(topic_holders(&index, "deploy").is_empty());
    assert_eq!(
        scope_summary(&index),
        vec![
            ScopeSummaryRow::new(ScopeKind::Agent, Vec::new(), Vec::new()),
            ScopeSummaryRow::new(ScopeKind::Project, Vec::new(), Vec::new()),
            ScopeSummaryRow::new(ScopeKind::User, Vec::new(), Vec::new()),
        ]
    );
}

#[test]
fn topic_and_tag_normalisation_shares_one_slug() {
    let records = [
        deployed("r1", "atlas", "Deploy Ops"),
        deployed("r2", "beacon", "deploy ops"),
        deployed("r3", "cobalt", "deploy-ops"),
    ];
    let index = build_index(&records).expect("unique ids");
    let holders = index.topic_owners().get("deploy-ops").expect("one slug");
    assert_eq!(holders, &["atlas", "beacon", "cobalt"]);
    assert_eq!(
        topic_holders(&index, "DEPLOY  OPS"),
        ["atlas", "beacon", "cobalt"]
    );
}

#[test]
fn unsluggable_topics_are_no_topics() {
    exact_error(
        rec("r1", "atlas", "agent").with_topics(vec!["   ".to_string()]),
        "KnowsRecord topics must be a tuple of non-empty strings, got [\"   \"]",
    );
    let index = build_index(&[deployed("r1", "atlas", "---")]).expect("unique ids");
    assert!(index.topic_owners().is_empty());
    assert!(topic_holders(&index, "---").is_empty());
}

// --- who_knows: ranking, tie-breaks, filters --------------------------------------

#[test]
fn who_knows_ranks_exact_matches_above_keyword_overlap() {
    let records = [
        deployed("r1", "zeta", "deploy"),
        rec("r2", "alpha", "agent")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid"),
        rec("r3", "mid", "agent").with_text("deploy guide", "deploy guide"),
    ];
    let index = build_index(&records).expect("unique ids");
    let rows = who_knows(&index, "deploy", None, None).expect("valid");
    assert_eq!(
        ranked(&rows),
        vec![
            (
                "zeta",
                f64::from(TOPIC_EXACT_POINTS) / f64::from(SCORE_CAP_POINTS)
            ),
            (
                "alpha",
                f64::from(TAG_EXACT_POINTS) / f64::from(SCORE_CAP_POINTS)
            ),
            (
                "mid",
                f64::from(OVERLAP_POINT_PER_TOKEN) / f64::from(SCORE_CAP_POINTS)
            ),
        ]
    );
}

#[test]
fn who_knows_scores_are_exact_and_capped_at_one() {
    let records = [
        rec("r1", "top", "agent")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid")
            .with_text("", "deploy deploy"),
        rec("r2", "over", "agent")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid")
            .with_text("", "deploy runbook guide extra"),
    ];
    let index = build_index(&records).expect("unique ids");
    let rows = who_knows(&index, "deploy", None, None).expect("valid");
    let scores = ranked(&rows);
    assert_eq!(
        scores.iter().find(|(o, _)| *o == "top").map(|(_, s)| *s),
        Some(1.0)
    );
    assert_eq!(
        scores.iter().find(|(o, _)| *o == "over").map(|(_, s)| *s),
        Some(1.0)
    );
    for (_, score) in &scores {
        assert!((0.0..=1.0).contains(score), "score {score} within [0, 1]");
    }
}

#[test]
fn who_knows_ties_break_by_owner_ascending() {
    let records = [
        deployed("r1", "zulu", "deploy"),
        deployed("r2", "alpha", "deploy"),
        rec("r3", "mike", "agent")
            .with_tags(vec!["deploy".to_string()])
            .expect("valid")
            .with_text("", "deploy"),
    ];
    let index = build_index(&records).expect("unique ids");
    let rows = who_knows(&index, "deploy", None, None).expect("valid");
    assert_eq!(
        ranked(&rows),
        vec![("alpha", 0.5), ("mike", 0.5), ("zulu", 0.5)]
    );
}

#[test]
fn who_knows_scope_kind_filter_never_leaks_across_kinds() {
    let records = [
        rec("r1", "atlas", "agent")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid"),
        rec("r2", "cobalt", "project")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid"),
        rec("r3", "dana", "user")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid"),
    ];
    let index = build_index(&records).expect("unique ids");
    let project = who_knows(&index, "deploy", Some(ScopeKind::Project), None).expect("valid");
    assert_eq!(ranked(&project), vec![("cobalt", 0.5)]);
    let user = who_knows(&index, "deploy", Some(ScopeKind::User), None).expect("valid");
    assert_eq!(ranked(&user), vec![("dana", 0.5)]);
    let agent = who_knows(&index, "deploy", Some(ScopeKind::Agent), None).expect("valid");
    assert_eq!(ranked(&agent), vec![("atlas", 0.5)]);
    // An unknown kind is refused, not silently treated as "no filter".
    exact_error(
        ScopeKind::parse_optional_arg("who_knows", "team"),
        "who_knows scope_kind must be one of 'agent', 'project', 'user' or None, got \"team\"",
    );
}

#[test]
fn who_knows_limit_cuts_the_ranked_order() {
    let records = [
        deployed("r1", "a", "deploy"),
        deployed("r2", "b", "deploy"),
        deployed("r3", "c", "deploy"),
    ];
    let index = build_index(&records).expect("unique ids");
    let cut = who_knows(&index, "deploy", None, Some(2)).expect("valid");
    assert_eq!(ranked(&cut), vec![("a", 0.5), ("b", 0.5)]);
    let full = who_knows(&index, "deploy", None, Some(10)).expect("valid");
    assert_eq!(ranked(&full), vec![("a", 0.5), ("b", 0.5), ("c", 0.5)]);
}

#[test]
fn who_knows_empty_query_is_the_empty_result() {
    let index = build_index(&[deployed("r1", "atlas", "deploy")]).expect("unique ids");
    assert!(who_knows(&index, "", None, None).expect("valid").is_empty());
    assert!(
        who_knows(&index, "   ", None, None)
            .expect("valid")
            .is_empty()
    );
}

#[test]
fn who_knows_no_match_is_the_empty_result() {
    let index = build_index(&[deployed("r1", "atlas", "deploy").with_text("", "runbooks")])
        .expect("unique ids");
    assert!(
        who_knows(&index, "quarterly budget totals", None, None)
            .expect("valid")
            .is_empty()
    );
}

#[test]
fn who_knows_limit_validation_is_exact() {
    let index = build_index(&[deployed("r1", "atlas", "deploy")]).expect("unique ids");
    exact_error(
        who_knows(&index, "deploy", None, Some(0)),
        "who_knows limit must be a positive integer or None, got 0",
    );
}

#[test]
fn salience_is_carried_and_never_read_by_the_scoring() {
    let records = [
        deployed("r1", "atlas", "deploy")
            .with_salience(1.0)
            .expect("valid salience"),
        deployed("r2", "beacon", "deploy")
            .with_salience(0.0)
            .expect("valid salience"),
    ];
    let index = build_index(&records).expect("unique ids");
    let rows = who_knows(&index, "deploy", None, None).expect("valid");
    assert_eq!(ranked(&rows), vec![("atlas", 0.5), ("beacon", 0.5)]);
}

// --- topic_holders, scope_summary, owners_for_scope_kind ---------------------------

#[test]
fn topic_holders_gives_the_sorted_owners_of_one_exact_topic() {
    let records = [
        deployed("r3", "cobalt", "deploy"),
        deployed("r1", "atlas", "Deploy Ops"),
        deployed("r2", "beacon", "unrelated"),
    ];
    let index = build_index(&records).expect("unique ids");
    assert_eq!(topic_holders(&index, "deploy ops"), ["atlas"]);
    assert_eq!(topic_holders(&index, "DEPLOY-OPS"), ["atlas"]);
    assert_eq!(topic_holders(&index, "unrelated"), ["beacon"]);
    assert!(topic_holders(&index, "missing").is_empty());
}

#[test]
fn scope_summary_is_one_deterministic_row_per_scope_kind() {
    let records = [
        rec("r2", "cobalt", "project")
            .with_topics(vec!["deploy".to_string(), "ops".to_string()])
            .expect("valid"),
        rec("r1", "atlas", "agent")
            .with_topics(vec!["deploy".to_string()])
            .expect("valid"),
        rec("r3", "beacon", "agent")
            .with_topics(vec!["monitoring".to_string()])
            .expect("valid"),
    ];
    let index = build_index(&records).expect("unique ids");
    assert_eq!(
        scope_summary(&index),
        vec![
            ScopeSummaryRow::new(
                ScopeKind::Agent,
                vec!["atlas".to_string(), "beacon".to_string()],
                vec!["deploy".to_string(), "monitoring".to_string()],
            ),
            ScopeSummaryRow::new(
                ScopeKind::Project,
                vec!["cobalt".to_string()],
                vec!["deploy".to_string(), "ops".to_string()],
            ),
            ScopeSummaryRow::new(ScopeKind::User, Vec::new(), Vec::new()),
        ]
    );
    let mut reversed = records.clone();
    reversed.reverse();
    let other = build_index(&reversed).expect("unique ids");
    assert_eq!(scope_summary(&other), scope_summary(&index));
}

#[test]
fn owners_for_scope_kind_gives_the_sorted_owners() {
    let records = [
        rec("r2", "cobalt", "project"),
        rec("r1", "atlas", "project"),
        rec("r3", "beacon", "agent"),
    ];
    let index = build_index(&records).expect("unique ids");
    assert_eq!(
        owners_for_scope_kind(&index, ScopeKind::Project),
        ["atlas", "cobalt"]
    );
    assert_eq!(owners_for_scope_kind(&index, ScopeKind::Agent), ["beacon"]);
    assert!(owners_for_scope_kind(&index, ScopeKind::User).is_empty());
    exact_error(
        ScopeKind::parse_arg("owners_for_scope_kind", "team"),
        "owners_for_scope_kind scope_kind must be one of 'agent', 'project', 'user', got \"team\"",
    );
}
