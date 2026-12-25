//! Duplicate fusion proposals and provenance preservation (6.1).

mod common;

use common::*;
use rhizoma_consolidation::{
    CONSOLIDATED_TAG, DERIVES_FROM_KEY, MergeEvidence, MergeProposal, RelatedSignalKind,
    fuse_records, propose_merges,
};
use rhizoma_domain::{OpKind, RelationKind};

#[test]
fn near_duplicates_produce_a_merge_proposal_with_evidence() {
    let lower = with_importance(
        semantic_record(
            "rec-a",
            "deploy pipeline uses python builds artifacts",
            "agent:ada",
            1_000,
        ),
        0.4,
    );
    let higher = with_importance(
        semantic_record(
            "rec-b",
            "deploy pipeline uses python builds artifacts nightly",
            "agent:ada",
            2_000,
        ),
        0.9,
    );
    let proposals = propose_merges(&[lower, higher], &enabled_policy()).expect("proposals");
    assert_eq!(proposals.len(), 1);
    let proposal = &proposals[0];
    assert_eq!(proposal.keep, id("rec-b"));
    assert_eq!(proposal.absorbed, vec![id("rec-a")]);
    assert_eq!(proposal.sources, vec![id("rec-a"), id("rec-b")]);
    assert!((proposal.evidence.similarity - 0.8).abs() < 1e-9);
    assert!((proposal.evidence.threshold - 0.8).abs() < 1e-9);
    assert_eq!(proposal.evidence.shingle_size, 3);
    assert_eq!(proposal.evidence.signals, vec![RelatedSignalKind::Lexical]);
    let lines: Vec<&str> = proposal.fused_content.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines.contains(&"deploy pipeline uses python builds artifacts"));
    assert!(lines.contains(&"deploy pipeline uses python builds artifacts nightly"));
}

#[test]
fn identical_content_ties_break_on_the_smaller_id() {
    let first = semantic_record(
        "rec-a",
        "the cache warms on boot at noon",
        "agent:ada",
        1_000,
    );
    let second = semantic_record(
        "rec-b",
        "the cache warms on boot at noon",
        "agent:ada",
        2_000,
    );
    let proposals = propose_merges(&[second, first], &enabled_policy()).expect("proposals");
    assert_eq!(proposals.len(), 1);
    assert_eq!(proposals[0].keep, id("rec-a"));
    assert_eq!(proposals[0].absorbed, vec![id("rec-b")]);
}

#[test]
fn a_threshold_above_the_similarity_produces_no_proposal() {
    let lower = semantic_record(
        "rec-a",
        "deploy pipeline uses python builds artifacts",
        "agent:ada",
        1_000,
    );
    let higher = semantic_record(
        "rec-b",
        "deploy pipeline uses python builds artifacts nightly",
        "agent:ada",
        2_000,
    );
    let policy = rhizoma_consolidation::ConsolidationPolicy {
        similarity_threshold: 0.95,
        ..enabled_policy()
    };
    let proposals = propose_merges(&[lower, higher], &policy).expect("proposals");
    assert!(proposals.is_empty());
}

#[test]
fn merge_proposals_are_deterministic_under_input_permutation() {
    let records = vec![
        semantic_record("rec-c", "unique one entirely different", "agent:ada", 3_000),
        semantic_record(
            "rec-a",
            "deploy pipeline uses python builds artifacts",
            "agent:ada",
            1_000,
        ),
        semantic_record(
            "rec-b",
            "deploy pipeline uses python builds artifacts nightly",
            "agent:ada",
            2_000,
        ),
    ];
    let forward = propose_merges(&records, &enabled_policy()).expect("proposals");
    let mut reversed = records;
    reversed.reverse();
    let backward = propose_merges(&reversed, &enabled_policy()).expect("proposals");
    assert_eq!(forward, backward);
}

#[test]
fn fusing_preserves_every_source_content_and_provenance() {
    let keep = with_entities(
        with_tags(
            semantic_record(
                "rec-b",
                "deploy pipeline uses python builds artifacts nightly",
                "agent:ada",
                2_000,
            ),
            &["deploy"],
        ),
        &["person:ada"],
    );
    let absorbed = with_entities(
        semantic_record(
            "rec-a",
            "deploy pipeline uses python builds artifacts",
            "agent:ada",
            1_000,
        ),
        &["project:rhizoma"],
    );
    let evidence = MergeEvidence {
        similarity: 0.8,
        threshold: 0.8,
        shingle_size: 3,
        signals: vec![RelatedSignalKind::Lexical],
    };
    let actor = agent("agent:ada");
    let fused = fuse_records(&keep, &[&absorbed], &evidence, &actor, ts(5_000)).expect("fused");

    assert_eq!(
        fused.content,
        "deploy pipeline uses python builds artifacts\ndeploy pipeline uses python builds artifacts nightly"
    );
    assert!(fused.tags.contains(CONSOLIDATED_TAG));
    assert!(fused.tags.contains("deploy"));
    assert!(fused.entities.contains(&entity("person:ada")));
    assert!(fused.entities.contains(&entity("project:rhizoma")));
    assert!(fused.references.contains(&id("rec-a")));
    assert!(
        fused
            .provenance
            .contributions
            .iter()
            .any(|contribution| contribution.operation == OpKind::Merge
                && contribution.actor == actor
                && contribution.at == ts(5_000)
                && contribution.source.as_ref() == Some(&absorbed.provenance.source))
    );
    assert!(fused.relations.iter().any(|relation| {
        relation.from == id("rec-a")
            && relation.to == id("rec-b")
            && relation.kind == RelationKind::ConsolidatedInto
            && (relation.weight - 0.8).abs() < 1e-9
    }));
    let derives_from = fused
        .metadata
        .get(DERIVES_FROM_KEY)
        .expect("derives_from metadata");
    let sources: Vec<&str> = derives_from
        .as_array()
        .expect("array")
        .iter()
        .map(|value| value.as_str().expect("string"))
        .collect();
    assert_eq!(sources, vec!["rec-a", "rec-b"]);
    assert_eq!(fused.bi_temporal.record_time, ts(5_000));
    assert_eq!(fused.updated_at, ts(5_000));
}

#[test]
fn merging_records_from_different_scopes_keeps_each_contribution_source() {
    let keep = semantic_record("rec-b", "same sentence here now", "agent:ada", 2_000);
    let mut absorbed = semantic_record("rec-a", "same sentence here", "agent:ada", 1_000);
    absorbed.provenance.source =
        rhizoma_domain::SourceRef::new("engram", Some("store".to_string()), Some("k1".to_string()))
            .expect("valid source");
    let evidence = MergeEvidence {
        similarity: 0.9,
        threshold: 0.8,
        shingle_size: 3,
        signals: vec![RelatedSignalKind::Lexical],
    };
    let fused = fuse_records(
        &keep,
        &[&absorbed],
        &evidence,
        &agent("agent:ada"),
        ts(9_000),
    )
    .expect("fused");
    assert!(fused.provenance.contributions.iter().any(|contribution| {
        contribution
            .source
            .as_ref()
            .map(|source| source.system.as_str())
            == Some("engram")
    }));
}

#[test]
fn a_manual_proposal_serializes_and_round_trips() {
    let proposal = MergeProposal {
        keep: id("rec-b"),
        absorbed: vec![id("rec-a")],
        sources: vec![id("rec-a"), id("rec-b")],
        fused_content: "a\nb".to_string(),
        evidence: MergeEvidence {
            similarity: 1.0,
            threshold: 0.8,
            shingle_size: 3,
            signals: vec![RelatedSignalKind::Lexical],
        },
    };
    let json = serde_json::to_string(&proposal).expect("serializes");
    let parsed: MergeProposal = serde_json::from_str(&json).expect("parses");
    assert_eq!(parsed, proposal);
}
