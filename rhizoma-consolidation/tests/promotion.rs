//! Episode -> gist / semantic promotion with preserved source references (6.1).

mod common;

use common::*;
use rhizoma_consolidation::{DERIVES_FROM_KEY, derive_gists, derive_gists_with, slug, tokenize};
use rhizoma_domain::{KindBody, MemoryKind, RelationKind};

#[test]
fn tokenize_is_lowercase_alphanumeric_minus_stopwords() {
    assert_eq!(
        tokenize("The Deploy-Ops runs now"),
        vec!["deploy", "ops", "runs", "now"]
    );
    assert_eq!(tokenize("de la el y o que"), Vec::<String>::new());
    assert_eq!(tokenize("a_b c1"), vec!["a_b", "c1"]);
}

#[test]
fn slug_collapses_non_alphanumerics_and_trims() {
    assert_eq!(slug("Deploy Ops"), "deploy-ops");
    assert_eq!(slug("  deploy-ops!! "), "deploy-ops");
    assert_eq!(slug("///"), "");
}

#[test]
fn episodes_in_one_tag_group_promote_to_one_semantic_gist() {
    let episodes = vec![
        episodic_record(
            "ep-1",
            "alpha alpha beta",
            "agent:ada",
            1_000,
            &["Deploy Ops"],
        ),
        episodic_record(
            "ep-2",
            "alpha beta gamma",
            "agent:ada",
            2_000,
            &["deploy-ops"],
        ),
    ];
    let proposals = derive_gists(&episodes, &enabled_policy()).expect("proposals");
    assert_eq!(proposals.len(), 1);
    let proposal = &proposals[0];
    assert_eq!(proposal.topic, "Deploy Ops");
    assert_eq!(proposal.gist, "alpha beta gamma");
    assert_eq!(proposal.sources, vec![id("ep-1"), id("ep-2")]);
    assert_eq!(proposal.evidence.support, 2);
    assert_eq!(proposal.evidence.min_support, 2);
    assert_eq!(
        proposal.evidence.token_frequencies,
        vec![
            ("alpha".to_string(), 3),
            ("beta".to_string(), 2),
            ("gamma".to_string(), 1)
        ]
    );

    let record = &proposal.record;
    assert_eq!(record.id, id("schema:deploy-ops"));
    assert_eq!(record.kind, MemoryKind::Semantic);
    assert_eq!(record.content, "alpha beta gamma");
    assert!(record.references.contains(&id("ep-1")));
    assert!(record.references.contains(&id("ep-2")));
    assert!(record.relations.iter().any(|relation| {
        relation.from == id("ep-1")
            && relation.to == id("schema:deploy-ops")
            && relation.kind == RelationKind::ConsolidatedInto
    }));
    assert!(record.relations.iter().any(|relation| {
        relation.from == id("ep-2")
            && relation.to == id("schema:deploy-ops")
            && relation.kind == RelationKind::ConsolidatedInto
    }));
    let derives_from = record
        .metadata
        .get(DERIVES_FROM_KEY)
        .expect("derives_from metadata");
    let sources: Vec<&str> = derives_from
        .as_array()
        .expect("array")
        .iter()
        .map(|value| value.as_str().expect("string"))
        .collect();
    assert_eq!(sources, vec!["ep-1", "ep-2"]);
    // Provenance of the derived record names every contributing source.
    let merged_sources: Vec<Option<&rhizoma_domain::SourceRef>> = record
        .provenance
        .contributions
        .iter()
        .map(|contribution| contribution.source.as_ref())
        .collect();
    assert!(
        merged_sources
            .iter()
            .filter(|source| source.is_some())
            .count()
            >= 2
    );
    match &record.body {
        KindBody::Semantic(body) => {
            assert_eq!(body.concept, "Deploy Ops");
            assert_eq!(body.definition, "alpha beta gamma");
            assert_eq!(body.domain.as_deref(), Some("consolidated"));
        }
        other => panic!("expected semantic body, got {other:?}"),
    }
}

#[test]
fn the_gist_is_cut_at_max_gist_tokens() {
    let episodes = vec![
        episodic_record("ep-1", "one two three four", "agent:ada", 1_000, &["ops"]),
        episodic_record("ep-2", "one two three four", "agent:ada", 2_000, &["ops"]),
    ];
    let proposals = derive_gists_with(&episodes, 2, 2).expect("proposals");
    assert_eq!(proposals[0].gist, "one two");
}

#[test]
fn a_group_below_min_support_is_skipped() {
    let episodes = vec![episodic_record(
        "ep-1",
        "alpha beta",
        "agent:ada",
        1_000,
        &["solo"],
    )];
    let proposals = derive_gists(&episodes, &enabled_policy()).expect("proposals");
    assert!(proposals.is_empty());
}

#[test]
fn an_untagged_episode_is_skipped() {
    let episodes = vec![
        episodic_record("ep-1", "alpha beta", "agent:ada", 1_000, &[]),
        episodic_record("ep-2", "alpha beta", "agent:ada", 2_000, &[]),
    ];
    let proposals = derive_gists(&episodes, &enabled_policy()).expect("proposals");
    assert!(proposals.is_empty());
}

#[test]
fn non_episodic_records_never_promote() {
    let records = vec![
        with_tags(
            semantic_record("rec-a", "alpha beta", "agent:ada", 1_000),
            &["ops"],
        ),
        with_tags(
            semantic_record("rec-b", "alpha beta", "agent:ada", 2_000),
            &["ops"],
        ),
    ];
    let proposals = derive_gists(&records, &enabled_policy()).expect("proposals");
    assert!(proposals.is_empty());
}

#[test]
fn empty_episode_content_is_filtered_not_an_error() {
    let mut blank = episodic_record("ep-blank", "placeholder", "agent:ada", 1_500, &["ops"]);
    blank.content = "   ".to_string();
    let episodes = vec![
        episodic_record("ep-1", "alpha beta", "agent:ada", 1_000, &["ops"]),
        blank,
        episodic_record("ep-2", "alpha beta", "agent:ada", 2_000, &["ops"]),
    ];
    let proposals = derive_gists(&episodes, &enabled_policy()).expect("proposals");
    assert_eq!(proposals.len(), 1);
    assert_eq!(proposals[0].sources, vec![id("ep-1"), id("ep-2")]);
}

#[test]
fn promotions_are_ordered_by_topic_and_deterministic_under_permutation() {
    let episodes = vec![
        episodic_record("ep-1", "beta beta", "agent:ada", 1_000, &["zebra"]),
        episodic_record("ep-2", "beta beta", "agent:ada", 2_000, &["zebra"]),
        episodic_record("ep-3", "alpha alpha", "agent:ada", 3_000, &["Alpha"]),
        episodic_record("ep-4", "alpha alpha", "agent:ada", 4_000, &["Alpha"]),
    ];
    let forward = derive_gists(&episodes, &enabled_policy()).expect("proposals");
    let topics: Vec<&str> = forward
        .iter()
        .map(|proposal| proposal.topic.as_str())
        .collect();
    assert_eq!(topics, vec!["Alpha", "zebra"]);
    let mut reversed = episodes;
    reversed.reverse();
    let backward = derive_gists(&reversed, &enabled_policy()).expect("proposals");
    assert_eq!(forward, backward);
}

#[test]
fn a_zero_max_gist_tokens_is_refused() {
    let episodes = vec![episodic_record(
        "ep-1",
        "one two",
        "agent:ada",
        1_000,
        &["ops"],
    )];
    let error = derive_gists_with(&episodes, 2, 0).expect_err("refuses");
    assert!(error.to_string().contains("max_gist_tokens"));
}
