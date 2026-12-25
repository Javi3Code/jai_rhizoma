//! Repeated-pattern extraction and structured summaries (6.1).

mod common;

use common::*;
use rhizoma_consolidation::{
    ConsolidationPolicy, PatternKind, extract_patterns, summarize, summarize_with,
};

fn pattern_records() -> Vec<rhizoma_domain::MemoryRecord> {
    vec![
        with_entities(
            with_tags(
                semantic_record("rec-a", "deploy notes one", "agent:ada", 1_000),
                &["deploy"],
            ),
            &["person:ada"],
        ),
        with_entities(
            with_tags(
                semantic_record("rec-b", "deploy notes two", "agent:ada", 2_000),
                &["deploy"],
            ),
            &["person:ada"],
        ),
        with_entities(
            with_tags(
                semantic_record("rec-c", "other notes three", "agent:ada", 3_000),
                &["other"],
            ),
            &["person:ada"],
        ),
    ]
}

#[test]
fn a_repeated_entity_and_a_repeated_tag_become_patterns() {
    let patterns = extract_patterns(&pattern_records(), &enabled_policy()).expect("patterns");
    assert_eq!(patterns.len(), 2);
    let entity = &patterns[0];
    assert_eq!(entity.evidence.kind, PatternKind::Entity);
    assert_eq!(entity.topic, "person:ada");
    assert_eq!(entity.count, 3);
    assert_eq!(entity.support, vec![id("rec-a"), id("rec-b"), id("rec-c")]);
    assert_eq!(entity.claim, "entity person:ada recurs across 3 records");

    let tag = &patterns[1];
    assert_eq!(tag.evidence.kind, PatternKind::Tag);
    assert_eq!(tag.topic, "deploy");
    assert_eq!(tag.count, 2);
    assert_eq!(tag.support, vec![id("rec-a"), id("rec-b")]);
    assert_eq!(tag.claim, "topic deploy recurs across 2 records");
}

#[test]
fn a_raised_support_threshold_filters_weak_patterns() {
    let policy = ConsolidationPolicy {
        min_pattern_support: 3,
        ..enabled_policy()
    };
    let patterns = extract_patterns(&pattern_records(), &policy).expect("patterns");
    assert_eq!(patterns.len(), 1);
    assert_eq!(patterns[0].evidence.kind, PatternKind::Entity);
}

#[test]
fn patterns_ignore_inactive_records_and_are_permutation_stable() {
    let mut records = pattern_records();
    records.push(closed_at(
        with_tags(
            semantic_record("rec-closed", "deploy notes old", "agent:ada", 500),
            &["deploy"],
        ),
        900,
    ));
    let forward = extract_patterns(&records, &enabled_policy()).expect("patterns");
    let mut reversed = records;
    reversed.reverse();
    let backward = extract_patterns(&reversed, &enabled_policy()).expect("patterns");
    assert_eq!(forward, backward);
    assert_eq!(forward[1].count, 2);
    assert!(!forward[1].support.contains(&id("rec-closed")));
}

#[test]
fn a_structured_summary_names_every_source_explicitly() {
    let records = vec![
        with_tags(
            semantic_record("rec-a", "deploy notes", "agent:ada", 1_000),
            &["deploy"],
        ),
        episodic_record("rec-b", "deploy event", "agent:ada", 2_000, &["deploy"]),
        semantic_record("rec-c", "untagged note", "agent:ada", 3_000),
    ];
    let scope = private_scope("agent:ada");
    let summary = summarize(&records, &scope, &enabled_policy(), ts(9_000)).expect("summary");
    assert_eq!(summary.record_count, 3);
    assert_eq!(summary.sources, vec![id("rec-a"), id("rec-b"), id("rec-c")]);
    assert_eq!(summary.provider, "deterministic");
    assert_eq!(summary.entries.len(), 3);
    assert_eq!(
        summary.entries[0].kind,
        rhizoma_domain::MemoryKind::Episodic
    );
    assert_eq!(summary.entries[0].topic, "deploy");
    assert_eq!(summary.entries[0].record_ids, vec![id("rec-b")]);
    assert_eq!(
        summary.entries[1].kind,
        rhizoma_domain::MemoryKind::Semantic
    );
    assert_eq!(summary.entries[1].topic, "deploy");
    assert_eq!(summary.entries[1].record_ids, vec![id("rec-a")]);
    assert_eq!(summary.entries[2].topic, "untagged");
    assert_eq!(summary.entries[2].record_ids, vec![id("rec-c")]);
    assert_eq!(
        summary.text,
        "summary: 3 records in 3 groups\n- [episodic] deploy: rec-b\n- [semantic] deploy: rec-a\n- [semantic] untagged: rec-c"
    );
    let mut reversed = records;
    reversed.reverse();
    let again = summarize(&reversed, &scope, &enabled_policy(), ts(9_000)).expect("summary");
    assert_eq!(summary, again);
}

#[test]
fn the_injected_completer_phrases_the_summary_and_falls_back_deterministically() {
    let records = vec![with_tags(
        semantic_record("rec-a", "deploy notes", "agent:ada", 1_000),
        &["deploy"],
    )];
    let scope = private_scope("agent:ada");

    let reply = FakeCompleter::Reply("custom ai summary".to_string());
    let with_ai = summarize_with(&records, &scope, &enabled_policy(), ts(9_000), Some(&reply))
        .expect("summary");
    assert_eq!(with_ai.text, "custom ai summary");
    assert_eq!(with_ai.provider, "ai:test-completer");

    for completer in [
        FakeCompleter::Fail,
        FakeCompleter::Blank,
        FakeCompleter::Unavailable,
    ] {
        let fallback = summarize_with(
            &records,
            &scope,
            &enabled_policy(),
            ts(9_000),
            Some(&completer),
        )
        .expect("summary");
        assert_eq!(fallback.provider, "deterministic");
        assert!(fallback.text.starts_with("summary: 1 records in 1 groups"));
    }
}
