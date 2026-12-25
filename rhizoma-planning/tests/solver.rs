//! Behaviour tests for the solver seam (T4, specs S6/S8): the `Solver` trait
//! and the deterministic greedy floor that always answers.

use std::collections::BTreeMap;

use rhizoma_domain::time::{Granularity, TimeRange, Timestamp};
use rhizoma_intelligence::feedback::FeedbackModel;
use rhizoma_intelligence::importance::{ImportanceInputs, ImportanceScorer};
use rhizoma_memory::prospective::{Intention, IntentionDraft, IntentionStatus, TriggerKind};
use rhizoma_planning::PlanningError;
use rhizoma_planning::bridge::{
    MemorySurface, OrderingEdge, PlanningProblem, PlanningTask, build_problem,
};
use rhizoma_planning::solver::{DegradationReason, GreedyFloor, Solver};

/// Injected reference instant (data, never a clock): 2025-06-15T13:26:40Z.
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

/// Builds a floor over a valid budget: the constructor refuses NaN,
/// non-finite and negative budgets (pinned separately below).
fn floor(budget: f64) -> GreedyFloor {
    GreedyFloor::new(budget).expect("valid budget")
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

    let solver = floor(100.0);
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
    // Two independent tasks: the one with higher weight (priority) comes
    // first. The ids are chosen so the winning task does NOT sort first by
    // id: "zebra" (high priority) sorts AFTER "aardvark" (low priority), so
    // an id tie-break alone would order them the other way round and this
    // test would pass for the wrong reason (R2-005). The assertion below
    // therefore proves the selection is priority-driven.
    let intentions = [
        pending_at("aardvark", "2025-07-01T00:00:00Z"),
        pending_at("zebra", "2025-07-02T00:00:00Z"),
    ];

    // Give "zebra" a higher weight via a supplied signal.
    let mut signals = BTreeMap::new();
    signals.insert(
        "zebra".to_string(),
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

    let solver = floor(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_none(), "no degradation expected");

    // Sanity: the id tie-break alone would put "aardvark" first, so the
    // order below can only come from the priority comparison.
    assert!("aardvark" < "zebra", "the loser id must sort first");

    let step_zebra = plan
        .steps
        .iter()
        .find(|s| s.id == "zebra")
        .expect("zebra present");
    let step_aardvark = plan
        .steps
        .iter()
        .find(|s| s.id == "aardvark")
        .expect("aardvark present");

    assert!(
        step_zebra.priority > step_aardvark.priority,
        "the winning task must carry the strictly higher priority"
    );

    let pos_zebra = plan
        .steps
        .iter()
        .position(|s| s.id == "zebra")
        .expect("zebra present");
    let pos_aardvark = plan
        .steps
        .iter()
        .position(|s| s.id == "aardvark")
        .expect("aardvark present");

    assert!(
        pos_zebra < pos_aardvark,
        "high priority task must come before the low priority task even \
         though its id sorts later"
    );
}

#[test]
fn tied_priority_selects_smallest_id_first() {
    // R2-001/R3-001: ties select the highest priority first, then the smallest id.
    let problem = direct_problem(vec![
        direct_task("zebra", 0.9, &[]),
        direct_task("beta", 0.5, &[]),
        direct_task("alpha", 0.5, &[]),
    ]);
    let (plan, _degradation) = floor(2.0).solve(&problem, "seed-1");
    let kept: Vec<&str> = plan.steps.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(kept, ["zebra", "alpha"], "ties keep the smallest ids first");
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

    let solver = floor(100.0);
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
    let solver = floor(1.5);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(
        degradation.is_some(),
        "degradation must be reported when budget is exceeded"
    );
    let deg = degradation.expect("degradation present");
    assert_eq!(deg.reason, DegradationReason::BudgetExceeded);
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

    let solver = floor(100.0);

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

    let solver = floor(100.0);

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

    let solver = floor(100.0);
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

    let solver = floor(0.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_some(), "zero budget must report degradation");
    assert_eq!(plan.steps.len(), 0, "all tasks dropped with zero budget");
    assert!(plan.validate().is_ok(), "empty plan is valid");
}

// ---------------------------------------------------------------------------
// Direct problems (T4b): the floor must never silently drop work
// ---------------------------------------------------------------------------

/// A candidate task built directly, bypassing the bridge: the bridge refuses
/// cycles and ignores dangling edges, so only a directly built problem can
/// carry them into the solver.
fn direct_task(id: &str, weight: f64, depends_on: &[&str]) -> PlanningTask {
    PlanningTask {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: TriggerKind::At,
        due_at: Some("2025-07-01T00:00:00Z".into()),
        event: None,
        status: IntentionStatus::Pending,
        scope: Some("ops".into()),
        weight,
        depends_on: depends_on.iter().map(|dep| (*dep).to_string()).collect(),
    }
}

/// A problem built directly, bypassing the bridge validation.
fn direct_problem(tasks: Vec<PlanningTask>) -> PlanningProblem {
    PlanningProblem {
        now: timestamp(NOW_MILLIS),
        window: window(None, None),
        tasks,
        feedback: FeedbackModel::neutral().params,
    }
}

#[test]
fn dependency_cycle_degrades_and_reports_instead_of_dropping_silently() {
    // "a" and "b" form a dependency cycle; "c" is independent. The bridge
    // would refuse this problem, but the floor must still answer — and must
    // never silently omit the cyclic work (R3-001).
    let problem = direct_problem(vec![
        direct_task("a", 0.9, &["b"]),
        direct_task("b", 0.8, &["a"]),
        direct_task("c", 0.5, &[]),
    ]);

    let solver = floor(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    // The orderable task is planned; the plan stays valid.
    assert_eq!(
        plan.steps.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        vec!["c"],
        "only the orderable task is planned"
    );
    assert!(plan.validate().is_ok(), "the returned plan must be valid");

    // The cyclic work is reported, never silently dropped.
    let deg = degradation.expect("cyclic tasks must be reported, not dropped");
    assert_eq!(
        deg.reason,
        DegradationReason::UnorderableTasks,
        "the reason is the closed typed vocabulary"
    );
    assert!(
        deg.detail.contains('a') && deg.detail.contains('b'),
        "the report must name the omitted cyclic tasks, got: {}",
        deg.detail
    );
    assert!(
        deg.detail.contains("cycle"),
        "the report must name the cycle cause, got: {}",
        deg.detail
    );
}

#[test]
fn dangling_dependency_degrades_and_reports_instead_of_dropping_silently() {
    // "x" depends on "ghost", which is absent from the problem; "y"
    // depends on "x" (transitively unorderable); "z" is independent. The
    // floor must report every omission with its cause (R3-001).
    let problem = direct_problem(vec![
        direct_task("x", 0.9, &["ghost"]),
        direct_task("y", 0.8, &["x"]),
        direct_task("z", 0.5, &[]),
    ]);

    let solver = floor(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert_eq!(
        plan.steps.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        vec!["z"],
        "only the orderable task is planned"
    );
    assert!(plan.validate().is_ok(), "the returned plan must be valid");

    let deg = degradation.expect("dangling dependencies must be reported");
    assert_eq!(
        deg.reason,
        DegradationReason::UnorderableTasks,
        "the reason is the closed typed vocabulary"
    );
    assert!(
        deg.detail.contains('x') && deg.detail.contains('y'),
        "the report must name both omitted tasks, got: {}",
        deg.detail
    );
    assert!(
        deg.detail.contains("ghost"),
        "the report must name the absent dependency, got: {}",
        deg.detail
    );
}

#[test]
fn duplicate_task_ids_degrade_and_report_instead_of_dropping_silently() {
    // Two tasks share the id "dup": the bridge would refuse this problem,
    // but the floor must still answer, keep the first occurrence and report
    // the dropped duplicate (R3-001: never silently drop work).
    let problem = direct_problem(vec![
        direct_task("dup", 0.9, &[]),
        direct_task("other", 0.5, &[]),
        direct_task("dup", 0.2, &[]),
    ]);

    let solver = floor(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    let dup_steps: Vec<_> = plan.steps.iter().filter(|s| s.id == "dup").collect();
    assert_eq!(
        dup_steps.len(),
        1,
        "the id appears exactly once in the plan"
    );
    assert_eq!(
        dup_steps[0].priority, 900,
        "the FIRST occurrence (weight 0.9) is the one planned"
    );
    assert_eq!(plan.steps.len(), 2, "the other task is still planned");
    assert!(plan.validate().is_ok(), "the returned plan must be valid");

    let deg = degradation.expect("the duplicate must be reported");
    assert_eq!(
        deg.reason,
        DegradationReason::DuplicateTaskId,
        "the reason is the closed typed vocabulary"
    );
    assert!(
        deg.detail.contains("dup"),
        "the report must name the dropped duplicate, got: {}",
        deg.detail
    );
}

// ---------------------------------------------------------------------------
// Constructor validation (T4b, R3-002)
// ---------------------------------------------------------------------------

#[test]
fn constructor_refuses_non_finite_budgets_with_exact_errors() {
    // A NaN budget silently skips the enforcement (`total_cost > NaN` is
    // false) and an infinite budget overruns every plan: both are refused
    // at construction with the typed refusal and the exact message, before
    // any plan exists (R3-002, pinned against the pre-fix `expect` panic).
    for (budget, message) in [
        (
            f64::NAN,
            "plan budget NaN is not finite: budgets must be finite",
        ),
        (
            f64::INFINITY,
            "plan budget inf is not finite: budgets must be finite",
        ),
        (
            f64::NEG_INFINITY,
            "plan budget -inf is not finite: budgets must be finite",
        ),
    ] {
        let err = GreedyFloor::new(budget).expect_err("non-finite budget must be refused");
        assert!(
            matches!(err, PlanningError::NonFiniteBudget { .. }),
            "the typed refusal must be NonFiniteBudget, got: {err}"
        );
        assert_eq!(
            err.to_string(),
            message,
            "the refusal message must be exact"
        );
    }
}

#[test]
fn constructor_refuses_negative_budget_with_exact_error() {
    // A negative budget overruns every plan: refused at construction with
    // the typed refusal and the exact message (R3-002).
    let err = GreedyFloor::new(-1.0).expect_err("negative budget must be refused");
    assert_eq!(err, PlanningError::NegativeBudget { budget: -1.0 });
    assert_eq!(
        err.to_string(),
        "plan budget -1 is negative: budgets must not be negative"
    );

    // Zero is valid: it drops every task and reports the budget degradation
    // (pinned by zero_budget_drops_all_tasks).
    assert!(GreedyFloor::new(0.0).is_ok(), "a zero budget is valid");
}

// ---------------------------------------------------------------------------
// T4b pins: seed independence, the weight→priority scale, the unit cost
// ---------------------------------------------------------------------------

#[test]
fn floor_is_seed_independent() {
    // The deterministic floor does not read the seed (R2-001): the same
    // problem yields the same plan — byte-identical, ids included — for
    // every seed, including the empty one.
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

    let solver = floor(100.0);
    let (plan_a, _) = solver.solve(&problem, "seed-a");
    let (plan_b, _) = solver.solve(&problem, "seed-b");
    let (plan_empty, _) = solver.solve(&problem, "");

    assert_eq!(plan_a, plan_b, "the seed must not change the plan");
    assert_eq!(plan_a, plan_empty, "not even the empty seed changes it");
    assert_eq!(plan_a.plan_id, plan_b.plan_id, "the ids must match");
}

#[test]
fn weight_maps_to_priority_on_the_named_scale() {
    // R2-002: the weight→priority mapping is the named scale
    // `weight * WEIGHT_TO_PRIORITY_SCALE`, truncated to u32. With the
    // neutral scorer the unsignalled task scores weight 0.3
    // (recency 0.2 * 1.0 + confidence 0.2 * 0.5) → priority 300, and the
    // fully signalled task scores 0.85 (base 0.4 + recency 0.2 +
    // confidence 0.2 + relation degree 0.1 * 0.5) → priority 850.
    let intentions = [
        pending_at("low", "2025-07-01T00:00:00Z"),
        pending_at("high", "2025-07-02T00:00:00Z"),
    ];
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

    let solver = floor(100.0);
    let (plan, degradation) = solver.solve(&problem, "seed-1");
    assert!(degradation.is_none(), "no degradation expected");

    let low_weight = problem
        .tasks
        .iter()
        .find(|t| t.id == "low")
        .expect("low task present")
        .weight;
    let high_weight = problem
        .tasks
        .iter()
        .find(|t| t.id == "high")
        .expect("high task present")
        .weight;
    assert!(high_weight > low_weight, "the signal must raise the weight");

    let priority_of = |id: &str| {
        plan.steps
            .iter()
            .find(|s| s.id == id)
            .expect("step present")
            .priority
    };
    assert_eq!(
        priority_of("low"),
        300,
        "weight 0.3 on the 1000 scale truncates to priority 300"
    );
    assert_eq!(
        priority_of("high"),
        850,
        "weight 0.85 on the 1000 scale truncates to priority 850"
    );

    // The scale itself is the named, exported contract.
    assert_eq!(
        (low_weight * rhizoma_planning::solver::WEIGHT_TO_PRIORITY_SCALE) as u32,
        priority_of("low")
    );
    assert_eq!(
        (high_weight * rhizoma_planning::solver::WEIGHT_TO_PRIORITY_SCALE) as u32,
        priority_of("high")
    );
}

#[test]
fn every_step_carries_the_fixed_unit_cost() {
    // R2-002: the floor assigns the fixed unit cost STEP_COST to every
    // step, so the budget is counted in steps: a budget of 2.5 fits 2 of
    // the 3 tasks and reports the excess.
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

    let solver = floor(2.5);
    let (plan, degradation) = solver.solve(&problem, "seed-1");

    assert!(degradation.is_some(), "the excess must be reported");
    assert_eq!(
        plan.steps.len(),
        2,
        "a budget of 2.5 fits exactly 2 unit-cost steps"
    );
    for step in &plan.steps {
        assert_eq!(
            step.cost,
            rhizoma_planning::solver::STEP_COST,
            "every step carries the fixed unit cost"
        );
    }
    assert_eq!(plan.total_cost(), 2.0, "the budget accounts in unit costs");
    assert!(plan.validate().is_ok(), "the returned plan must be valid");
}
