//! Behaviour tests for the solver seam (T4, specs S6/S8): the `Solver` trait
//! and the deterministic greedy floor that always answers.

use std::collections::BTreeMap;

use rhizoma_domain::time::{Granularity, TimeRange, Timestamp};
use rhizoma_intelligence::feedback::FeedbackModel;
use rhizoma_intelligence::importance::{ImportanceInputs, ImportanceScorer};
use rhizoma_memory::prospective::{Intention, IntentionDraft};
use rhizoma_planning::bridge::{MemorySurface, OrderingEdge, build_problem};
use rhizoma_planning::solver::{GreedyFloor, Solver};

/// Injected reference instant (data, never a clock): 2025-06-15T12:26:40Z.
const NOW_MILLIS: i64 = 1_749_994_000_000;

fn timestamp(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("timestamp within the documented range")
}

fn window(start: Option<i64>, end: Option<i64>) -> TimeRange {
    TimeRange::new(
        start.map(timestamp),
        end.map(timestamp),
        Granularity::Instant,
    )
    .expect("valid window")
}

fn pending_at(id: &str, due_at: &str) -> Intention {
    Intention::from_draft(IntentionDraft {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: Some("at".into()),
        due_at: Some(due_at.into()),
        event: None,
        status: None,
        scope: Some("ops".into()),
        created_at: None,
        completed_at: None,
    })
    .expect("valid pending 'at' intention")
}

fn surface<'a>(
    intentions: &'a [Intention],
    window: TimeRange,
    ordering: &'a [OrderingEdge],
    scorer: &'a ImportanceScorer,
    feedback: &'a FeedbackModel,
    signals: &'a BTreeMap<String, ImportanceInputs>,
) -> MemorySurface<'a> {
    MemorySurface {
        intentions,
        window,
        ordering,
        now: timestamp(NOW_MILLIS),
        scorer,
        feedback,
        signals,
    }
}

fn precedes(from: &str, to: &str) -> OrderingEdge {
    OrderingEdge {
        kind: rhizoma_domain::vocab::RelationKind::Precedes,
        from: from.into(),
        to: to.into(),
    }
}

// ---------------------------------------------------------------------------
// Dependencies respected
// ---------------------------------------------------------------------------

#[test]
fn dependencies_are_respected() {
    // Task B depends on task A: A must come before B in the plan.
    let intentions = [
        pending_at("a", "2025-07-01T00:00:00Z"),
        pending_at("b", "2025-07-02T00:00:00Z"),
    ];
    let ordering = [precedes("a", "b")];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &ordering,
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_none(), "no degradation expected");

    // Find the positions of A and B in the plan
    let pos_a = plan
        .steps
        .iter()
        .position(|s| s.id == "a")
        .expect("a present");
    let pos_b = plan
        .steps
        .iter()
        .position(|s| s.id == "b")
        .expect("b present");

    assert!(
        pos_a < pos_b,
        "a must come before b (dependencies respected)"
    );
}

// ---------------------------------------------------------------------------
// Higher priority first among ready tasks
// ---------------------------------------------------------------------------

#[test]
fn higher_priority_first_among_ready_tasks() {
    // Two independent tasks: the one with higher weight (priority) comes first.
    let intentions = [
        pending_at("low", "2025-07-01T00:00:00Z"),
        pending_at("high", "2025-07-02T00:00:00Z"),
    ];

    // Give "high" a higher weight via a supplied signal.
    let mut signals = BTreeMap::new();
    signals.insert(
        "high".to_string(),
        ImportanceInputs {
            base: Some(1.0),
            age_ms: Some(0),
            half_life_ms: rhizoma_intelligence::importance::DEFAULT_RECENCY_HALF_LIFE_MS,
            confidence: Some(1.0),
            relation_degree: Some(1),
            feedback_boost: Some(0.0),
        },
    );

    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_none(), "no degradation expected");

    // "high" should come before "low" (higher priority first)
    let pos_high = plan
        .steps
        .iter()
        .position(|s| s.id == "high")
        .expect("high present");
    let pos_low = plan
        .steps
        .iter()
        .position(|s| s.id == "low")
        .expect("low present");

    assert!(
        pos_high < pos_low,
        "high priority task must come before low priority task"
    );
}

// ---------------------------------------------------------------------------
// Budget respected or degraded and reported
// ---------------------------------------------------------------------------

#[test]
fn budget_respected_when_sufficient() {
    // Budget is large enough: all tasks fit, no degradation.
    let intentions = [
        pending_at("a", "2025-07-01T00:00:00Z"),
        pending_at("b", "2025-07-02T00:00:00Z"),
    ];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(
        degradation.is_none(),
        "no degradation expected when budget is sufficient"
    );
    assert_eq!(plan.steps.len(), 2, "all tasks should be included");
    assert!(
        plan.total_cost() <= plan.budget,
        "total cost must not exceed budget"
    );
}

#[test]
fn budget_exceeded_reports_degradation() {
    // Budget is too small: tasks are dropped and degradation is reported.
    let intentions = [
        pending_at("a", "2025-07-01T00:00:00Z"),
        pending_at("b", "2025-07-02T00:00:00Z"),
        pending_at("c", "2025-07-03T00:00:00Z"),
    ];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    // Budget of 1.5: only 1 task can fit (each costs 1.0)
    let solver = GreedyFloor::new(1.5);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(
        degradation.is_some(),
        "degradation must be reported when budget is exceeded"
    );
    let deg = degradation.expect("degradation present");
    assert_eq!(deg.reason, "budget_exceeded");
    assert!(
        deg.detail.contains("dropped"),
        "detail must mention dropped tasks"
    );

    assert!(
        plan.total_cost() <= plan.budget,
        "total cost must not exceed budget"
    );
    assert!(plan.steps.len() < 3, "some tasks should be dropped");
}

// ---------------------------------------------------------------------------
// Same problem yields the same plan (determinism)
// ---------------------------------------------------------------------------

#[test]
fn same_problem_yields_same_plan() {
    let intentions = [
        pending_at("a", "2025-07-01T00:00:00Z"),
        pending_at("b", "2025-07-02T00:00:00Z"),
    ];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(100.0);

    // Solve twice with the same seed
    let (plan1, _) = solver.solve(&problem, "seed-1");
    let (plan2, _) = solver.solve(&problem, "seed-1");

    // The plans must be identical
    assert_eq!(
        plan1, plan2,
        "same problem and seed must yield the same plan"
    );
    assert_eq!(plan1.plan_id, plan2.plan_id, "plan ids must match");
}

// ---------------------------------------------------------------------------
// Valid problem never returns an error
// ---------------------------------------------------------------------------

#[test]
fn valid_problem_never_returns_an_error() {
    // The solver always answers: it never errors and never panics.
    let intentions = [
        pending_at("a", "2025-07-01T00:00:00Z"),
        pending_at("b", "2025-07-02T00:00:00Z"),
    ];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(100.0);

    // The solve method returns a tuple, not a Result: it never errors.
    let (plan, _degradation) = solver.solve(&problem, "seed-1");

    // The plan is valid
    assert!(plan.validate().is_ok(), "the returned plan must be valid");
    assert!(plan.verify_id(), "the plan id must verify");
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

#[test]
fn empty_problem_yields_empty_plan() {
    let intentions: [Intention; 0] = [];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_none(), "no degradation for empty problem");
    assert_eq!(plan.steps.len(), 0, "empty problem yields empty plan");
    assert!(plan.validate().is_ok(), "empty plan is valid");
}

#[test]
fn zero_budget_drops_all_tasks() {
    let intentions = [pending_at("a", "2025-07-01T00:00:00Z")];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid problem");

    let solver = GreedyFloor::new(0.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_some(), "zero budget must report degradation");
    assert_eq!(plan.steps.len(), 0, "all tasks dropped with zero budget");
    assert!(plan.validate().is_ok(), "empty plan is valid");
}
