//! Proposal/apply/revert lifecycle: determinism, journal, single-flight lock,
//! refusal with no data loss, and the append-only canonical store round trip.

mod common;

use std::sync::Arc;

use common::*;
use rhizoma_consolidation::{
    CONSOLIDATED_TAG, ConsolidationPlan, ConsolidationPolicy, Consolidator, ContradictionPolicy,
    MergeEvidence, MergeProposal, PlanId, Proposal, RelatedSignalKind, SupersedeProposal, Verdict,
    classify_records,
};
use rhizoma_domain::{
    MemoryRecord, MemoryRepository, MemoryStatus, OpKind, RelationKind, RhizomaSettings,
};
use rhizoma_memory::MemoryEngine;
use tempfile::TempDir;

fn deployment_records() -> Vec<MemoryRecord> {
    vec![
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
    ]
}

#[test]
fn the_default_policy_is_disabled_and_propose_refuses_it() {
    assert!(!ConsolidationPolicy::default().enabled);
    assert!(ConsolidationPolicy::default().contradiction.rules_enabled);
    let repository = TestRepository::seeded(&deployment_records());
    let clock = StepClock::new(10_000);
    let consolidator =
        Consolidator::new(&repository, &clock, ConsolidationPolicy::default()).expect("valid");
    let error = consolidator
        .propose(&private_scope("agent:ada"), &principal("agent:ada"))
        .expect_err("disabled policy refuses");
    assert!(error.to_string().contains("disabled"));
    assert_eq!(repository.put_count(), 2);
}

#[test]
fn the_plan_is_byte_identical_for_the_same_input() {
    let repository = TestRepository::seeded(&deployment_records());
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");
    let first = consolidator.propose(&scope, &principal).expect("plan");
    let second = consolidator.propose(&scope, &principal).expect("plan");
    assert_eq!(first.plan_id, second.plan_id);
    assert_eq!(
        first.to_json().expect("json"),
        second.to_json().expect("json")
    );
    // A repository listing the same records in a different insertion order
    // produces the same bytes.
    let mut reversed = deployment_records();
    reversed.reverse();
    let other_repository = TestRepository::seeded(&reversed);
    let other = Consolidator::new(&other_repository, &clock, enabled_policy()).expect("valid");
    let third = other.propose(&scope, &principal).expect("plan");
    assert_eq!(
        first.to_json().expect("json"),
        third.to_json().expect("json")
    );
}

#[test]
fn applying_a_merge_plan_fuses_records_preserves_provenance_and_revert_restores_them() {
    let records = deployment_records();
    let repository = TestRepository::seeded(&records);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let plan = consolidator.propose(&scope, &principal).expect("plan");
    let merges = plan
        .proposals
        .iter()
        .filter(|proposal| matches!(proposal, Proposal::Merge(_)))
        .count();
    assert_eq!(merges, 1);
    assert_eq!(plan.writes(), 1);
    let report = consolidator.apply(&plan, &principal).expect("apply");

    assert!(!report.partial);
    assert!(report.failure.is_none());
    assert_eq!(report.updated, vec![id("rec-b")]);
    assert_eq!(report.superseded, vec![id("rec-a")]);
    assert_eq!(report.important_info_lost, 0);

    let keep = repository.get(&id("rec-b")).expect("get").expect("exists");
    assert!(
        keep.content
            .contains("deploy pipeline uses python builds artifacts")
    );
    assert!(keep.content.contains("artifact"));
    assert!(keep.tags.contains(CONSOLIDATED_TAG));
    assert!(keep.references.contains(&id("rec-a")));
    assert!(keep.provenance.contributions.iter().any(|contribution| {
        contribution.operation == OpKind::Merge
            && contribution.actor == agent("agent:ada")
            && contribution.at == ts(10_000)
    }));
    assert!(keep.relations.iter().any(|relation| {
        relation.from == id("rec-a")
            && relation.to == id("rec-b")
            && relation.kind == RelationKind::ConsolidatedInto
    }));

    let absorbed = repository.get(&id("rec-a")).expect("get").expect("exists");
    assert_eq!(absorbed.status, MemoryStatus::Superseded);
    assert_eq!(absorbed.bi_temporal.invalidated_at, Some(ts(10_000)));
    assert_eq!(absorbed.content, records[0].content);

    // The journal recorded the exact previous versions.
    let journal = consolidator.journal();
    let entry = journal.get(&plan.plan_id).expect("journal entry");
    assert_eq!(entry.snapshots.len(), 2);
    assert_eq!(entry.reverted_at, None);

    // Revert restores both previous versions exactly.
    clock.advance(5_000);
    let revert = consolidator
        .revert(&plan.plan_id, &principal)
        .expect("revert");
    assert!(revert.reverted);
    let restored_keep = repository.get(&id("rec-b")).expect("get").expect("exists");
    assert!(restored_matches(&restored_keep, &records[1]));
    let restored_absorbed = repository.get(&id("rec-a")).expect("get").expect("exists");
    assert!(restored_matches(&restored_absorbed, &records[0]));
    assert_eq!(restored_absorbed.status, MemoryStatus::Active);
    assert_eq!(restored_absorbed.bi_temporal.invalidated_at, None);

    // A second revert is refused and an unknown plan is refused loudly.
    let second = consolidator
        .revert(&plan.plan_id, &principal)
        .expect_err("already reverted");
    assert!(second.to_string().contains("already reverted"));
    let unknown = PlanId::new("plan-0000000000000000").expect("plan id");
    let missing = consolidator
        .revert(&unknown, &principal)
        .expect_err("missing");
    assert!(missing.to_string().contains("not found"));
}

#[test]
fn episode_gists_promote_on_apply_and_are_closed_never_deleted_on_revert() {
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
    let repository = TestRepository::seeded(&episodes);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let plan = consolidator.propose(&scope, &principal).expect("plan");
    let promote = plan
        .proposals
        .iter()
        .find_map(|proposal| match proposal {
            Proposal::Promote(promotion) => Some(promotion),
            _ => None,
        })
        .expect("promotion proposal");
    assert_eq!(promote.record.id, id("schema:deploy-ops"));

    let report = consolidator.apply(&plan, &principal).expect("apply");
    assert!(report.created.contains(&id("schema:deploy-ops")));
    let derived = repository
        .get(&id("schema:deploy-ops"))
        .expect("get")
        .expect("created");
    assert_eq!(derived.content, "alpha beta gamma");
    assert!(derived.references.contains(&id("ep-1")));
    assert!(derived.references.contains(&id("ep-2")));

    clock.advance(5_000);
    let revert = consolidator
        .revert(&plan.plan_id, &principal)
        .expect("revert");
    assert!(revert.reverted);
    let withdrawn = repository
        .get(&id("schema:deploy-ops"))
        .expect("get")
        .expect("still present");
    assert_eq!(withdrawn.status, MemoryStatus::Superseded);
    assert_eq!(withdrawn.bi_temporal.invalidated_at, Some(ts(15_000)));
    // The episodes were never modified.
    assert_eq!(
        repository
            .get(&id("ep-1"))
            .expect("get")
            .expect("exists")
            .status,
        MemoryStatus::Active
    );
}

#[test]
fn a_merge_below_the_evidence_threshold_is_refused_leaving_every_record_untouched() {
    let records = deployment_records();
    let repository = TestRepository::seeded(&records);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let weak = MergeProposal {
        keep: id("rec-b"),
        absorbed: vec![id("rec-a")],
        sources: vec![id("rec-a"), id("rec-b")],
        fused_content: "deploy pipeline uses python builds artifacts".to_string(),
        evidence: MergeEvidence {
            similarity: 0.4,
            threshold: 0.8,
            shingle_size: 3,
            signals: vec![RelatedSignalKind::Lexical],
        },
    };
    let plan = ConsolidationPlan::new(
        scope,
        ts(10_000),
        enabled_policy(),
        vec![Proposal::Merge(weak)],
        0,
    )
    .expect("plan");
    let report = consolidator.apply(&plan, &principal).expect("apply");
    assert_eq!(report.refused.len(), 1);
    assert_eq!(report.refused[0].reason, "below_threshold");
    assert!(report.updated.is_empty());
    assert!(report.superseded.is_empty());
    assert_eq!(report.important_info_lost, 0);
    assert_eq!(repository.put_count(), 2);
    let keep = repository.get(&id("rec-b")).expect("get").expect("exists");
    assert!(restored_matches(&keep, &records[1]));
    let absorbed = repository.get(&id("rec-a")).expect("get").expect("exists");
    assert!(restored_matches(&absorbed, &records[0]));
}

#[test]
fn a_proposal_without_evidence_is_refused_when_evidence_is_required() {
    let records = deployment_records();
    let repository = TestRepository::seeded(&records);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");
    let evidence_free = MergeProposal {
        keep: id("rec-b"),
        absorbed: vec![id("rec-a")],
        sources: vec![id("rec-a"), id("rec-b")],
        fused_content: "deploy pipeline uses python builds artifacts".to_string(),
        evidence: MergeEvidence {
            similarity: 1.0,
            threshold: 0.8,
            shingle_size: 3,
            signals: Vec::new(),
        },
    };
    let plan = ConsolidationPlan::new(
        scope,
        ts(10_000),
        enabled_policy(),
        vec![Proposal::Merge(evidence_free)],
        0,
    )
    .expect("plan");
    let report = consolidator.apply(&plan, &principal).expect("apply");
    assert_eq!(report.refused.len(), 1);
    assert_eq!(report.refused[0].reason, "missing_evidence");
    assert_eq!(repository.put_count(), 2);
}

#[test]
fn a_supersede_without_justification_is_refused_and_a_justified_one_keeps_both_sources() {
    let earlier = semantic_record("rec-a", "el servicio usa python", "agent:ada", 1_000);
    let later = with_record_time(
        semantic_record("rec-b", "el servicio ha migrado a rust", "agent:ada", 2_000),
        2_000,
    );
    let closure = classify_records(&earlier, &later, ts(9_000)).expect("classifies");
    assert_eq!(closure.verdict, Verdict::Succession);
    assert!(closure.confidence >= 0.5);

    let repository = TestRepository::seeded(&[earlier.clone(), later.clone()]);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let unjustified = ConsolidationPlan::new(
        scope.clone(),
        ts(10_000),
        enabled_policy(),
        vec![Proposal::Supersede(SupersedeProposal {
            earlier: id("rec-a"),
            later: id("rec-b"),
            confidence: 1.0,
            rule_id: rhizoma_intelligence::RuleId::C2,
            temporal_class: rhizoma_consolidation::TemporalClass::Succession,
            justification: String::new(),
        })],
        0,
    )
    .expect("plan");
    let refused = consolidator.apply(&unjustified, &principal).expect("apply");
    assert_eq!(refused.refused.len(), 1);
    assert_eq!(refused.refused[0].reason, "missing_justification");
    assert_eq!(repository.put_count(), 2);

    let justified = ConsolidationPlan::new(
        scope,
        ts(10_000),
        enabled_policy(),
        vec![Proposal::Supersede(SupersedeProposal {
            earlier: id("rec-a"),
            later: id("rec-b"),
            confidence: closure.confidence,
            rule_id: closure.rule_id,
            temporal_class: closure.temporal_class,
            justification: closure.justification.clone(),
        })],
        0,
    )
    .expect("plan");
    let report = consolidator.apply(&justified, &principal).expect("apply");
    assert_eq!(report.superseded, vec![id("rec-a")]);
    assert_eq!(repository.put_count(), 3);
    let closed = repository.get(&id("rec-a")).expect("get").expect("exists");
    assert_eq!(closed.status, MemoryStatus::Superseded);
    assert_eq!(closed.content, "el servicio usa python");
    let active = repository.get(&id("rec-b")).expect("get").expect("exists");
    assert_eq!(active.status, MemoryStatus::Active);
}

#[test]
fn contradictions_are_recorded_without_superseding_either_source() {
    let earlier = semantic_record("rec-a", "el servicio usa python", "agent:ada", 1_000);
    let later = semantic_record("rec-b", "el servicio solo usa rust", "agent:ada", 2_000);
    let repository = TestRepository::seeded(&[earlier.clone(), later.clone()]);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let cases = consolidator
        .detect_contradictions(&scope, &principal)
        .expect("cases");
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].record.verdict, Verdict::Contradiction);
    assert_eq!(cases[0].record.confidence, 1.0);

    let plan = consolidator.propose(&scope, &principal).expect("plan");
    let contradiction = plan
        .proposals
        .iter()
        .find_map(|proposal| match proposal {
            Proposal::Contradiction(record) => Some(record),
            _ => None,
        })
        .expect("contradiction proposal");
    assert_eq!(contradiction.case_id, cases[0].record.case_id);
    let report = consolidator.apply(&plan, &principal).expect("apply");
    assert_eq!(report.contradictions, vec![contradiction.case_id.clone()]);
    assert_eq!(repository.put_count(), 2);
    assert_eq!(
        repository
            .get(&id("rec-a"))
            .expect("get")
            .expect("exists")
            .status,
        MemoryStatus::Active
    );
    assert_eq!(
        repository
            .get(&id("rec-b"))
            .expect("get")
            .expect("exists")
            .status,
        MemoryStatus::Active
    );
    let journal = consolidator.journal();
    let entry = journal.get(&plan.plan_id).expect("journal entry");
    assert_eq!(entry.contradictions.len(), 1);
    assert_eq!(entry.contradictions[0].earlier.id, id("rec-a"));
    assert_eq!(entry.contradictions[0].later.id, id("rec-b"));
}

#[test]
fn a_single_flight_lock_refuses_a_concurrent_run_per_scope() {
    let repository = TestRepository::seeded(&deployment_records());
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");
    {
        let guard = consolidator
            .lock_scope(&scope)
            .expect("acquires the scope lock");
        let error = consolidator
            .propose(&scope, &principal)
            .expect_err("locked scope refuses the run");
        assert!(error.to_string().contains("locked"));
        drop(guard);
    }
    let plan = consolidator.propose(&scope, &principal).expect("plan");
    assert!(!plan.proposals.is_empty());
}

#[test]
fn a_principal_outside_the_scope_is_denied_read_and_write() {
    let repository = TestRepository::seeded(&deployment_records());
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let intruder = principal("agent:mallory");
    let read = consolidator
        .propose(&scope, &intruder)
        .expect_err("read denied");
    assert!(read.to_string().contains("scope denied"));

    let plan = ConsolidationPlan::new(
        scope,
        ts(10_000),
        enabled_policy(),
        vec![Proposal::Summary(
            rhizoma_consolidation::summarize(
                &deployment_records(),
                &private_scope("agent:ada"),
                &enabled_policy(),
                ts(10_000),
            )
            .expect("summary"),
        )],
        0,
    )
    .expect("plan");
    let write = consolidator
        .apply(&plan, &intruder)
        .expect_err("write denied");
    assert!(write.to_string().contains("scope denied"));
}

#[test]
fn a_tampered_plan_is_refused_as_malformed() {
    let repository = TestRepository::seeded(&deployment_records());
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");
    let mut plan = consolidator.propose(&scope, &principal).expect("plan");
    plan.proposals.clear();
    let error = consolidator.apply(&plan, &principal).expect_err("tampered");
    assert!(error.to_string().contains("malformed plan"));
    assert_eq!(repository.put_count(), 2);
}

#[test]
fn a_partially_applied_plan_is_reported_never_hidden() {
    let records = vec![
        semantic_record("a-1", "the cache warms on boot at noon", "agent:ada", 1_000),
        semantic_record("a-2", "the cache warms on boot at noon", "agent:ada", 2_000),
        semantic_record(
            "b-1",
            "the queue drains every minute now",
            "agent:ada",
            3_000,
        ),
        semantic_record(
            "b-2",
            "the queue drains every minute now",
            "agent:ada",
            4_000,
        ),
    ];
    let repository = TestRepository::seeded(&records);
    let failing_put = repository.put_count() + 2;
    repository.fail_put_at(failing_put);
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");
    let plan = consolidator.propose(&scope, &principal).expect("plan");
    assert_eq!(consolidator.journal().len(), 0);
    let report = consolidator
        .apply(&plan, &principal)
        .expect("apply reports partial");
    assert!(report.partial);
    assert!(
        report
            .failure
            .as_deref()
            .unwrap_or("")
            .contains("injected put failure")
    );
    assert_eq!(report.updated.len(), 1);
    let entry = consolidator
        .journal()
        .get(&plan.plan_id)
        .cloned()
        .expect("journal entry");
    assert!(entry.partial);
    assert!(entry.failure.is_some());
}

#[test]
fn the_canonical_store_round_trip_merges_and_reverts() {
    let directory = TempDir::new().expect("tempdir");
    let clock = Arc::new(StepClock::new(10_000));
    let settings = RhizomaSettings {
        local_store_path: Some(
            directory
                .path()
                .join("memory.db")
                .to_string_lossy()
                .to_string(),
        ),
        ..RhizomaSettings::default()
    };
    let engine = MemoryEngine::open(settings, clock.clone()).expect("engine opens");
    let repository = engine.repository();
    let records = deployment_records();
    for record in &records {
        repository.put(record).expect("seeds the canonical store");
    }
    let consolidator =
        Consolidator::new(&repository, clock.as_ref(), enabled_policy()).expect("valid");
    let scope = private_scope("agent:ada");
    let principal = principal("agent:ada");

    let plan = consolidator.propose(&scope, &principal).expect("plan");
    let report = consolidator.apply(&plan, &principal).expect("apply");
    assert_eq!(report.updated, vec![id("rec-b")]);
    let keep = repository.get(&id("rec-b")).expect("get").expect("exists");
    assert!(keep.content.contains("artifact"));
    assert_eq!(
        repository
            .get(&id("rec-a"))
            .expect("get")
            .expect("exists")
            .status,
        MemoryStatus::Superseded
    );

    clock.advance(5_000);
    let revert = consolidator
        .revert(&plan.plan_id, &principal)
        .expect("revert");
    assert!(revert.reverted);
    let restored = repository.get(&id("rec-b")).expect("get").expect("exists");
    assert!(restored_matches(&restored, &records[1]));
    let restored_absorbed = repository.get(&id("rec-a")).expect("get").expect("exists");
    assert!(restored_matches(&restored_absorbed, &records[0]));
}

#[test]
fn a_contradiction_policy_with_an_invalid_floor_is_refused() {
    let repository = TestRepository::new();
    let clock = StepClock::new(1_000);
    let policy = ConsolidationPolicy {
        contradiction: ContradictionPolicy {
            confidence_floor: 1.5,
            ..Default::default()
        },
        ..enabled_policy()
    };
    let error = Consolidator::new(&repository, &clock, policy).expect_err("invalid policy");
    assert!(error.to_string().contains("confidence_floor"));
}

#[test]
fn the_policy_snapshot_travels_with_the_plan() {
    let repository = TestRepository::seeded(&deployment_records());
    let clock = StepClock::new(10_000);
    let consolidator = Consolidator::new(&repository, &clock, enabled_policy()).expect("valid");
    let plan = consolidator
        .propose(&private_scope("agent:ada"), &principal("agent:ada"))
        .expect("plan");
    assert_eq!(plan.policy, enabled_policy());
    assert_eq!(plan.scope, private_scope("agent:ada"));
    assert_eq!(plan.created_at, ts(10_000));
    assert_eq!(plan.omitted, 0);
}

#[test]
fn writes_beyond_max_writes_per_run_are_omitted_deterministically() {
    let records = vec![
        semantic_record("a-1", "the cache warms on boot at noon", "agent:ada", 1_000),
        semantic_record("a-2", "the cache warms on boot at noon", "agent:ada", 2_000),
        semantic_record(
            "b-1",
            "the queue drains every minute now",
            "agent:ada",
            3_000,
        ),
        semantic_record(
            "b-2",
            "the queue drains every minute now",
            "agent:ada",
            4_000,
        ),
    ];
    let repository = TestRepository::seeded(&records);
    let clock = StepClock::new(10_000);
    let policy = ConsolidationPolicy {
        max_writes_per_run: 1,
        ..enabled_policy()
    };
    let consolidator = Consolidator::new(&repository, &clock, policy).expect("valid");
    let plan = consolidator
        .propose(&private_scope("agent:ada"), &principal("agent:ada"))
        .expect("plan");
    assert_eq!(plan.writes(), 1);
    assert_eq!(plan.omitted, 1);
    let again = consolidator
        .propose(&private_scope("agent:ada"), &principal("agent:ada"))
        .expect("plan");
    assert_eq!(
        plan.to_json().expect("json"),
        again.to_json().expect("json")
    );
}
