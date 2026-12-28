//! Behaviour tests for the opt-in memory→plan preview (T4): a gated, pure,
//! deterministic dependency-first preview of a caller-authorized, single-scope
//! pending slice. Every refusal is typed and fails closed; the preview never
//! executes, stores, fetches or infers authority from scope.

use std::collections::BTreeMap;

use rhizoma_domain::time::{Granularity, TimeRange, Timestamp};
use rhizoma_domain::vocab::RelationKind;
use rhizoma_intelligence::feedback::FeedbackModel;
use rhizoma_intelligence::importance::ImportanceScorer;
use rhizoma_memory::prospective::{Intention, IntentionDraft};
use rhizoma_planning::bridge::{MemorySurface, OrderingEdge, build_problem};
use rhizoma_planning::config::PlanningConfig;
use rhizoma_planning::error::PlanningError;
use rhizoma_planning::preview::{PreviewError, PreviewRequest, preview_plan};
use rhizoma_planning::solver::{DegradationReason, GreedyFloor, Solver};

/// Injected reference instant (data, never a clock): 2025-06-15T13:26:40Z.
const NOW_MILLIS: i64 = 1_749_994_000_000;

fn timestamp(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("timestamp within the documented range")
}

fn window() -> TimeRange {
    TimeRange::new(None, None, Granularity::Instant).expect("valid window")
}

fn pending(id: &str, scope: &str) -> Intention {
    Intention::from_draft(IntentionDraft {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: Some("event".into()),
        event: Some("ready".into()),
        scope: Some(scope.into()),
        ..Default::default()
    })
    .expect("valid pending event intention")
}

fn done(id: &str, scope: &str) -> Intention {
    Intention::from_draft(IntentionDraft {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: Some("event".into()),
        event: Some("ready".into()),
        status: Some("done".into()),
        scope: Some(scope.into()),
        completed_at: Some("2025-06-15T13:26:40+00:00".into()),
        ..Default::default()
    })
    .expect("valid done event intention")
}

fn precedes(from: &str, to: &str) -> OrderingEdge {
    OrderingEdge {
        kind: RelationKind::Precedes,
        from: from.into(),
        to: to.into(),
    }
}

fn request<'a>(
    intentions: &'a [Intention],
    ordering: &'a [OrderingEdge],
    budget: f64,
) -> PreviewRequest<'a> {
    PreviewRequest {
        now: timestamp(NOW_MILLIS),
        window: window(),
        intentions,
        ordering,
        budget,
    }
}

#[test]
fn disabled_refuses_even_on_invalid_input() {
    let disabled = PlanningConfig::default();
    // Invalid cross-scope input: the gate refuses before any inspection.
    let cross = vec![pending("a", "ops"), pending("b", "other")];
    let err = preview_plan(&disabled, &request(&cross, &[], 2.0)).unwrap_err();
    assert_eq!(err, PreviewError::Planning(PlanningError::Disabled));
    // Even an empty, otherwise valid slice is refused while disabled.
    let err = preview_plan(&disabled, &request(&[], &[], 2.0)).unwrap_err();
    assert_eq!(err, PreviewError::Planning(PlanningError::Disabled));
}

#[test]
fn dependency_order_beats_id_order_and_is_deterministic() {
    let enabled = PlanningConfig::enabled_default();
    let intentions = vec![pending("a", "ops"), pending("b", "ops")];
    // `b` precedes `a`: id order would put `a` first, dependency order must not.
    let ordering = vec![precedes("b", "a")];
    let preview = preview_plan(&enabled, &request(&intentions, &ordering, 2.0)).unwrap();
    assert_eq!(preview.steps, vec!["b".to_string(), "a".to_string()]);
    assert_eq!(preview.omitted, 0);
    assert_eq!(preview.degradation, None);
    // The stored plan sorts by (priority desc, id asc), NOT by dependency:
    // the preview's separate ordered list is what respects `Precedes`.
    let problem = build_problem(&MemorySurface {
        intentions: &intentions,
        window: window(),
        ordering: &ordering,
        now: timestamp(NOW_MILLIS),
        scorer: &ImportanceScorer::neutral(),
        feedback: &FeedbackModel::neutral(),
        signals: &BTreeMap::new(),
    })
    .expect("valid problem");
    let (plan, _) = GreedyFloor::new(2.0)
        .expect("valid budget")
        .solve(&problem, "preview");
    assert_eq!(
        plan.steps.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        vec!["a", "b"]
    );
    // Deterministic: the same input yields the same preview.
    assert_eq!(
        preview_plan(&enabled, &request(&intentions, &ordering, 2.0)).unwrap(),
        preview
    );
}

#[test]
fn budget_drops_tasks_and_reports_omission_honestly() {
    let enabled = PlanningConfig::enabled_default();
    let intentions = vec![
        pending("a", "ops"),
        pending("b", "ops"),
        pending("c", "ops"),
    ];
    let preview = preview_plan(&enabled, &request(&intentions, &[], 2.0)).unwrap();
    assert_eq!(preview.steps, vec!["a".to_string(), "b".to_string()]);
    assert_eq!(preview.omitted, 1);
    assert_eq!(preview.degradation, Some(DegradationReason::BudgetExceeded));
    // Zero budget: everything is dropped and reported, never silent.
    let preview = preview_plan(&enabled, &request(&intentions, &[], 0.0)).unwrap();
    assert_eq!(preview.steps, Vec::<String>::new());
    assert_eq!(preview.omitted, 3);
    assert_eq!(preview.degradation, Some(DegradationReason::BudgetExceeded));
}

#[test]
fn cross_scope_slice_is_refused() {
    let enabled = PlanningConfig::enabled_default();
    let intentions = vec![pending("a", "ops"), pending("b", "other")];
    let err = preview_plan(&enabled, &request(&intentions, &[], 2.0)).unwrap_err();
    assert_eq!(err, PreviewError::ScopeMismatch { task: "b".into() });
    // Scope equality is not authorization: a differing scope fails closed.
    let intentions = vec![
        pending("a", "ops"),
        pending("b", "ops "),
        pending("c", "ops"),
    ];
    let err = preview_plan(&enabled, &request(&intentions, &[], 2.0)).unwrap_err();
    assert_eq!(err, PreviewError::ScopeMismatch { task: "b".into() });
}

#[test]
fn missing_and_history_prerequisites_are_refused() {
    let enabled = PlanningConfig::enabled_default();
    // Unknown prerequisite: fail closed rather than planning around it.
    let intentions = vec![pending("a", "ops")];
    let ordering = vec![precedes("ghost", "a")];
    let err = preview_plan(&enabled, &request(&intentions, &ordering, 2.0)).unwrap_err();
    assert_eq!(
        err,
        PreviewError::UnknownPrerequisite {
            task: "a".into(),
            prerequisite: "ghost".into(),
        }
    );
    // A done intention is history, not a candidate: refused, never skipped.
    let intentions = vec![pending("a", "ops"), done("b", "ops")];
    let err = preview_plan(&enabled, &request(&intentions, &[], 2.0)).unwrap_err();
    assert_eq!(err, PreviewError::NotPending { task: "b".into() });
}

#[test]
fn cycle_is_refused_before_the_budget_is_applied() {
    let enabled = PlanningConfig::enabled_default();
    let intentions = vec![
        pending("a", "ops"),
        pending("b", "ops"),
        pending("c", "ops"),
    ];
    let ordering = vec![precedes("a", "b"), precedes("b", "c"), precedes("c", "a")];
    // Budget 0 would drop everything if the cycle were planned around;
    // validation runs first and refuses.
    let err = preview_plan(&enabled, &request(&intentions, &ordering, 0.0)).unwrap_err();
    assert!(matches!(
        err,
        PreviewError::Planning(PlanningError::OrderingDependencyCycle { .. })
    ));
}

#[test]
fn empty_slice_previews_empty() {
    let enabled = PlanningConfig::enabled_default();
    let preview = preview_plan(&enabled, &request(&[], &[], 2.0)).unwrap();
    assert_eq!(preview.steps, Vec::<String>::new());
    assert_eq!(preview.omitted, 0);
    assert_eq!(preview.degradation, None);
}

#[test]
fn non_precedes_edges_carry_no_ordering_authority() {
    let enabled = PlanningConfig::enabled_default();
    let intentions = vec![pending("a", "ops"), pending("b", "ops")];
    // A Mentions edge is not a prerequisite: even an endpoint outside the
    // slice carries no ordering and is ignored, never refused.
    let ordering = vec![OrderingEdge {
        kind: RelationKind::Mentions,
        from: "ghost".into(),
        to: "a".into(),
    }];
    let preview = preview_plan(&enabled, &request(&intentions, &ordering, 2.0)).unwrap();
    assert_eq!(preview.steps, vec!["a".to_string(), "b".to_string()]);
}
