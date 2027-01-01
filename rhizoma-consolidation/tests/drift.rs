//! Structural-Fidelity-style drift metric (M1, absorption-promotion-2027-01 T1):
//! pure, deterministic, additive — the metric never feeds back into the default
//! `propose`/`apply`/`revert`, journal or store behavior, which these tests also
//! pin as unchanged beside it.

mod common;

use common::*;
use rhizoma_consolidation::{
    ConsolidationPlan, ConsolidationPolicy, Consolidator, MergeEvidence, MergeProposal,
    PromotionEvidence, PromotionProposal, Proposal, RelatedSignalKind, SupersedeProposal,
    TemporalClass, score_plan_drift,
};
use rhizoma_domain::MemoryRecord;

/// Four records forming two lexical clusters: `{rec-a, rec-b}` and `{rec-c, rec-d}`.
fn cluster_records() -> Vec<MemoryRecord> {
    vec![
        semantic_record("rec-a", "alpha beta gamma delta", "agent:ada", 1_000),
        semantic_record("rec-b", "alpha beta gamma delta", "agent:ada", 2_000),
        semantic_record("rec-c", "epsilon zeta eta theta", "agent:ada", 3_000),
        semantic_record("rec-d", "epsilon zeta eta theta", "agent:ada", 4_000),
    ]
}

fn empty_plan(policy: &ConsolidationPolicy) -> ConsolidationPlan {
    ConsolidationPlan::new(
        private_scope("agent:ada"),
        ts(10_000),
        policy.clone(),
        Vec::new(),
        0,
    )
    .expect("empty plan")
}

fn plan_with(proposals: Vec<Proposal>, policy: &ConsolidationPolicy) -> ConsolidationPlan {
    ConsolidationPlan::new(
        private_scope("agent:ada"),
        ts(10_000),
        policy.clone(),
        proposals,
        0,
    )
    .expect("plan")
}

fn merge_proposal(keep: &str, absorbed: &[&str]) -> Proposal {
    let mut sources: Vec<String> = std::iter::once(keep)
        .chain(absorbed.iter().copied())
        .map(str::to_string)
        .collect();
    sources.sort();
    Proposal::Merge(MergeProposal {
        keep: id(keep),
        absorbed: absorbed.iter().map(|raw| id(raw)).collect(),
        sources: sources.into_iter().map(|raw| id(&raw)).collect(),
        fused_content: String::new(),
        evidence: MergeEvidence {
            similarity: 0.9,
            threshold: 0.8,
            shingle_size: 3,
            signals: vec![RelatedSignalKind::Lexical],
        },
    })
}

fn promotion_proposal(derived: &str, sources: &[&str]) -> Proposal {
    Proposal::Promote(PromotionProposal {
        record: semantic_record(derived, "alpha beta gamma delta", "agent:ada", 5_000),
        sources: sources.iter().map(|raw| id(raw)).collect(),
        topic: "alpha".to_string(),
        gist: "alpha beta gamma delta".to_string(),
        evidence: PromotionEvidence {
            support: sources.len(),
            min_support: 2,
            topic: "alpha".to_string(),
            token_frequencies: vec![("alpha".to_string(), 1)],
        },
    })
}

fn supersede_proposal(earlier: &str, later: &str) -> Proposal {
    Proposal::Supersede(SupersedeProposal {
        earlier: id(earlier),
        later: id(later),
        confidence: 1.0,
        rule_id: rhizoma_intelligence::RuleId::C2,
        temporal_class: TemporalClass::Succession,
        justification: "test supersession".to_string(),
    })
}

#[test]
fn identical_mapping_is_zero_drift_and_full_fidelity() {
    let policy = enabled_policy();
    let records = cluster_records();
    let report = score_plan_drift(&records, &empty_plan(&policy), &policy).expect("score");
    assert_eq!(report.drift, 0.0);
    assert_eq!(report.fidelity, 1.0);
    assert_eq!(report.input_clusters, 2);
    assert_eq!(report.transitioned_clusters, 0);
    assert_eq!(report.merged_groups, 0);
    assert_eq!(report.promoted_groups, 0);
    assert_eq!(report.removed_records, 0);
    assert_eq!(report.introduced_records, 0);
    assert_eq!(report.compared_pairs, 6);
    assert_eq!(report.pair_disagreements, 0);
}

#[test]
fn merging_clusters_across_the_structure_moves_the_drift_score() {
    let policy = enabled_policy();
    let records = cluster_records();
    let plan = plan_with(vec![merge_proposal("rec-a", &["rec-c"])], &policy);
    let report = score_plan_drift(&records, &plan, &policy).expect("score");
    // Pairs (a,b), (a,c) and (c,d) change their co-membership: 3 of 6.
    // (b,d) stays a cross-cluster pair in both partitions.)
    assert_eq!(report.pair_disagreements, 3);
    assert_eq!(report.compared_pairs, 6);
    assert_eq!(report.drift, 0.5);
    assert!(report.fidelity < 1.0);
    assert_eq!(report.merged_groups, 1);
    assert_eq!(report.transitioned_clusters, 2);
}

#[test]
fn splitting_a_cluster_moves_the_drift_score() {
    let policy = enabled_policy();
    // One cluster of four identical records; promoting two of them into a new
    // derived gist splits the input cluster.
    let records = vec![
        semantic_record("rec-a", "alpha beta gamma delta", "agent:ada", 1_000),
        semantic_record("rec-b", "alpha beta gamma delta", "agent:ada", 2_000),
        semantic_record("rec-c", "alpha beta gamma delta", "agent:ada", 3_000),
        semantic_record("rec-d", "alpha beta gamma delta", "agent:ada", 4_000),
    ];
    let plan = plan_with(
        vec![promotion_proposal("schema:alpha", &["rec-a", "rec-b"])],
        &policy,
    );
    let report = score_plan_drift(&records, &plan, &policy).expect("score");
    // Universe is 5 records (10 pairs): the 6 cross pairs plus the 2 derived
    // record/source pairs change their co-membership.
    assert_eq!(report.compared_pairs, 10);
    assert_eq!(report.pair_disagreements, 6);
    assert_eq!(report.drift, 0.6);
    assert_eq!(report.fidelity, 0.4);
    assert_eq!(report.promoted_groups, 1);
    assert_eq!(report.introduced_records, 1);
    assert_eq!(report.transitioned_clusters, 1);
}

/// R2-drift-order-doc pin: introduced (derived) records are not partition
/// members while proposals are processed — they enter the structure in a
/// separate pass after every proposal, always as one group under their
/// promotion. Canonical order processes merges (rank 0) before promotions
/// (rank 1), so a merge proposal naming an introduced derived record cannot
/// absorb it; the derived record keeps its promotion group. This mirrors the
/// apply path, where such a merge is refused as a missing record (the
/// promotion has not created it yet). The skip is intentional and
/// deterministic.
#[test]
fn a_merge_cannot_absorb_a_derived_record_the_plan_introduces() {
    let policy = enabled_policy();
    let records = vec![
        semantic_record("rec-a", "alpha beta gamma delta", "agent:ada", 1_000),
        semantic_record("rec-b", "alpha beta gamma delta", "agent:ada", 2_000),
        semantic_record("rec-c", "epsilon zeta eta theta", "agent:ada", 3_000),
    ];
    let plan = plan_with(
        vec![
            promotion_proposal("schema:alpha", &["rec-a", "rec-b"]),
            merge_proposal("rec-c", &["schema:alpha"]),
        ],
        &policy,
    );
    let report = score_plan_drift(&records, &plan, &policy).expect("score");
    // The merge relabels its survivor `rec-c` only; the introduced derived
    // record `schema:alpha` is skipped and lands in its promotion group with
    // `rec-a`/`rec-b`. Universe: 4 records, 6 pairs. Input co-membership:
    // only (a,b); output co-membership adds (a,schema:alpha) and
    // (b,schema:alpha) — 2 disagreements. Had the merge absorbed the derived
    // record instead, the disagreement would be on (rec-c, schema:alpha)
    // alone (1), so this pins the skip.
    assert_eq!(report.compared_pairs, 6);
    assert_eq!(report.pair_disagreements, 2);
    assert_eq!(report.drift, 2.0 / 6.0);
    assert_eq!(report.merged_groups, 1);
    assert_eq!(report.promoted_groups, 1);
    assert_eq!(report.introduced_records, 1);
    assert_eq!(report.removed_records, 0);
    assert_eq!(report.input_clusters, 1);
    assert_eq!(report.transitioned_clusters, 1);

    // Deterministic: the opposite supplied order canonicalizes to the same
    // plan and the identical report.
    let flipped = plan_with(
        vec![
            merge_proposal("rec-c", &["schema:alpha"]),
            promotion_proposal("schema:alpha", &["rec-a", "rec-b"]),
        ],
        &policy,
    );
    assert_eq!(plan.plan_id, flipped.plan_id);
    assert_eq!(
        score_plan_drift(&records, &flipped, &policy).expect("score"),
        report
    );
}

#[test]
fn supersession_removes_records_without_reassignment_drift() {
    let policy = enabled_policy();
    let records = cluster_records();
    let plan = plan_with(vec![supersede_proposal("rec-a", "rec-c")], &policy);
    let report = score_plan_drift(&records, &plan, &policy).expect("score");
    // The superseded record leaves the structure; the remaining pairs keep
    // their co-membership relation, so the drift itself stays zero.
    assert_eq!(report.removed_records, 1);
    assert_eq!(report.compared_pairs, 3);
    assert_eq!(report.drift, 0.0);
    assert_eq!(report.fidelity, 1.0);
    assert_eq!(report.transitioned_clusters, 1);
}

#[test]
fn the_metric_is_deterministic_and_order_independent() {
    let policy = enabled_policy();
    let records = cluster_records();
    let proposals = vec![
        merge_proposal("rec-a", &["rec-c"]),
        promotion_proposal("schema:x", &["rec-b", "rec-d"]),
    ];
    let plan = plan_with(proposals.clone(), &policy);
    let first = score_plan_drift(&records, &plan, &policy).expect("score");

    // Same call twice: identical bytes of result.
    let second = score_plan_drift(&records, &plan, &policy).expect("score");
    assert_eq!(first, second);

    // Reversed record order: identical result.
    let mut reversed = records.clone();
    reversed.reverse();
    let third = score_plan_drift(&reversed, &plan, &policy).expect("score");
    assert_eq!(first, third);

    // Proposals inserted in the opposite order canonicalize to the same plan
    // and the same report.
    let mut flipped = proposals;
    flipped.reverse();
    let other_plan = plan_with(flipped, &policy);
    assert_eq!(plan.plan_id, other_plan.plan_id);
    let fourth = score_plan_drift(&records, &other_plan, &policy).expect("score");
    assert_eq!(first, fourth);
}

#[test]
fn boundary_cases_report_zero_drift_and_are_refused_on_invalid_policy() {
    let policy = enabled_policy();

    // Empty input, empty plan.
    let report = score_plan_drift(&[], &empty_plan(&policy), &policy).expect("score");
    assert_eq!(report.drift, 0.0);
    assert_eq!(report.fidelity, 1.0);
    assert_eq!(report.input_clusters, 0);
    assert_eq!(report.compared_pairs, 0);
    assert_eq!(report.pair_disagreements, 0);

    // Single record, empty plan: no pairs exist to compare.
    let single = vec![semantic_record(
        "rec-a",
        "alpha beta gamma delta",
        "agent:ada",
        1_000,
    )];
    let report = score_plan_drift(&single, &empty_plan(&policy), &policy).expect("score");
    assert_eq!(report.drift, 0.0);
    assert_eq!(report.fidelity, 1.0);
    assert_eq!(report.input_clusters, 0);
    assert_eq!(report.compared_pairs, 0);

    // Records that never cluster, empty plan: singletons, no drift.
    let dissimilar = vec![
        semantic_record("rec-a", "alpha beta gamma delta", "agent:ada", 1_000),
        semantic_record("rec-b", "epsilon zeta eta theta", "agent:ada", 2_000),
    ];
    let report = score_plan_drift(&dissimilar, &empty_plan(&policy), &policy).expect("score");
    assert_eq!(report.drift, 0.0);
    assert_eq!(report.input_clusters, 0);
    assert_eq!(report.compared_pairs, 1);

    // A malformed policy is refused loudly, never silently scored.
    let mut invalid = enabled_policy();
    invalid.shingle_size = 0;
    let error = score_plan_drift(&cluster_records(), &empty_plan(&invalid), &invalid)
        .expect_err("invalid policy");
    assert!(error.to_string().contains("shingle_size"));
}

/// Preservation differential: the drift metric is reporting-only — proposing,
/// scoring, applying and journaling behave exactly as they do without it.
#[test]
fn the_default_consolidation_lifecycle_is_unchanged_beside_the_metric() {
    let records = vec![
        with_importance(
            semantic_record(
                "rec-a",
                "deploy pipeline uses python builds artifacts",
                "agent:ada",
                1_000,
            ),
            0.4,
        ),
        with_importance(
            semantic_record(
                "rec-b",
                "deploy pipeline uses python builds artifacts nightly",
                "agent:ada",
                2_000,
            ),
            0.9,
        ),
    ];
    let repository = TestRepository::seeded(&records);
    let clock = StepClock::new(10_000);
    let policy = enabled_policy();
    let consolidator = Consolidator::new(&repository, &clock, policy.clone()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let plan = consolidator.propose(&scope, &principal).expect("plan");
    let json_before = plan.to_json().expect("json");
    let journal_before = consolidator.journal();
    let store_before = repository.snapshot();
    let puts_before = repository.put_count();

    // Scoring is pure: plan bytes, journal and store are untouched.
    let report = score_plan_drift(&records, &plan, &policy).expect("score");
    assert!((0.0..=1.0).contains(&report.drift));
    assert!((0.0..=1.0).contains(&report.fidelity));
    assert_eq!(plan.to_json().expect("json"), json_before);
    assert_eq!(consolidator.journal(), journal_before);
    assert_eq!(repository.snapshot(), store_before);
    assert_eq!(repository.put_count(), puts_before);

    // The default apply/journal contract still holds beside the metric.
    let applied = consolidator.apply(&plan, &principal).expect("apply");
    assert!(!applied.partial);
    assert!(applied.failure.is_none());
    assert_eq!(applied.updated, vec![id("rec-b")]);
    assert_eq!(applied.superseded, vec![id("rec-a")]);
    let journal = consolidator.journal();
    let entry = journal.get(&plan.plan_id).expect("journal entry");
    assert_eq!(entry.snapshots.len(), 2);
}
