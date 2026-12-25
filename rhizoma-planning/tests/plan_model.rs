//! Behaviour-first tests for the T2 typed planning model (S2, S7, S9).
//!
//! Every refusal asserts the exact [`PlanningError`] value and its exact
//! message, and a refused validation changes no state: the plan value is
//! compared before and after, and the refusal is idempotent. Pure value
//! construction and pure validation are not gated; only the engine's action
//! entry point is (pinned in `inertness.rs`).

use rhizoma_planning::plan::PLAN_VERSION;
use rhizoma_planning::{Plan, PlanId, PlanOutcome, PlanStep, PlanningError};

/// The injected instant: time is data, never a clock read (crate purity).
const CREATED_AT: &str = "2026-01-01T00:00:00Z";

fn step(id: &str, priority: u32, cost: f64, depends_on: Vec<&str>) -> PlanStep {
    PlanStep {
        id: id.to_string(),
        description: format!("task {id}"),
        priority,
        cost,
        depends_on: depends_on.into_iter().map(str::to_string).collect(),
    }
}

/// Builds a plan value directly (public fields), bypassing `Plan::new`, so a
/// refused validation can be observed on a value that already exists.
fn direct_plan(budget: f64, steps: Vec<PlanStep>) -> Plan {
    Plan {
        version: PLAN_VERSION,
        plan_id: PlanId::new("plan-0000000000000000").expect("valid raw plan id"),
        created_at: CREATED_AT.to_string(),
        budget,
        steps,
    }
}

/// Asserts the exact refusal, the exact message, and that nothing changed.
fn assert_refused(plan: &Plan, expected: PlanningError, message: &str) {
    let before = plan.clone();
    let err = plan.validate().expect_err("validation must refuse");
    assert_eq!(err, expected);
    assert_eq!(err.to_string(), message);
    assert_eq!(*plan, before, "a refused validation must change no state");
    // A refusal is idempotent: no hidden transition, no partial effect.
    assert_eq!(plan.validate().expect_err("still refused"), err);
}

#[test]
fn duplicate_step_id_is_refused() {
    let plan = direct_plan(
        10.0,
        vec![step("alpha", 1, 2.0, vec![]), step("alpha", 2, 3.0, vec![])],
    );
    assert_refused(
        &plan,
        PlanningError::DuplicateStepId {
            step: "alpha".to_string(),
        },
        "duplicate plan step id 'alpha': step ids must be unique",
    );
}

#[test]
fn negative_cost_is_refused() {
    let plan = direct_plan(10.0, vec![step("beta", 1, -0.5, vec![])]);
    assert_refused(
        &plan,
        PlanningError::NegativeCost {
            step: "beta".to_string(),
            cost: -0.5,
        },
        "plan step 'beta' carries negative cost -0.5: costs must not be negative",
    );
}

#[test]
fn unknown_dependency_is_refused() {
    let plan = direct_plan(10.0, vec![step("gamma", 1, 1.0, vec!["delta"])]);
    assert_refused(
        &plan,
        PlanningError::UnknownDependency {
            step: "gamma".to_string(),
            dependency: "delta".to_string(),
        },
        "plan step 'gamma' depends on unknown step 'delta'",
    );
}

#[test]
fn dependency_cycle_is_refused() {
    let plan = direct_plan(
        10.0,
        vec![step("a", 1, 1.0, vec!["b"]), step("b", 1, 1.0, vec!["a"])],
    );
    assert_refused(
        &plan,
        PlanningError::DependencyCycle {
            cycle: "a -> b -> a".to_string(),
        },
        "plan step dependency cycle: a -> b -> a",
    );
}

#[test]
fn self_dependency_is_a_cycle() {
    let plan = direct_plan(10.0, vec![step("solo", 1, 1.0, vec!["solo"])]);
    assert_refused(
        &plan,
        PlanningError::DependencyCycle {
            cycle: "solo -> solo".to_string(),
        },
        "plan step dependency cycle: solo -> solo",
    );
}

#[test]
fn budget_overrun_is_refused() {
    let plan = direct_plan(
        10.0,
        vec![step("a", 1, 6.0, vec![]), step("b", 1, 6.0, vec![])],
    );
    assert_refused(
        &plan,
        PlanningError::BudgetExceeded {
            total_cost: 12.0,
            budget: 10.0,
        },
        "plan cost 12 exceeds budget 10",
    );
}

#[test]
fn refused_construction_returns_no_plan() {
    // Acceptance runs validation first: a refused plan never exists.
    let err = Plan::new(CREATED_AT, 1.0, vec![step("a", 1, 5.0, vec![])]).unwrap_err();
    assert_eq!(
        err,
        PlanningError::BudgetExceeded {
            total_cost: 5.0,
            budget: 1.0,
        }
    );
    assert_eq!(err.to_string(), "plan cost 5 exceeds budget 1");
}

#[test]
fn accepted_boundaries_hold() {
    // Total cost exactly equal to the budget is accepted.
    let plan = Plan::new(
        CREATED_AT,
        10.0,
        vec![step("a", 2, 5.0, vec![]), step("b", 1, 5.0, vec!["a"])],
    )
    .expect("a plan at exactly its budget must be accepted");
    assert!(plan.validate().is_ok());
    assert!(plan.verify_id());
    assert_eq!(plan.total_cost(), 10.0);

    // Zero costs are accepted.
    let zero =
        Plan::new(CREATED_AT, 0.0, vec![step("z", 1, 0.0, vec![])]).expect("zero cost is valid");
    assert!(zero.validate().is_ok());
    assert!(zero.verify_id());

    // An empty plan is accepted.
    let empty = Plan::new(CREATED_AT, 0.0, vec![]).expect("an empty plan is valid");
    assert!(empty.validate().is_ok());
    assert_eq!(empty.total_cost(), 0.0);
    assert!(empty.verify_id());
}

#[test]
fn plan_id_is_stable_across_independently_built_equal_plans() {
    // The same steps, built in different insertion orders, with a duplicated
    // and differently ordered dependency list: canonicalization must make the
    // content-addressed ids identical.
    let left = Plan::new(
        CREATED_AT,
        10.0,
        vec![step("b", 1, 2.0, vec!["a", "a"]), step("a", 2, 3.0, vec![])],
    )
    .expect("valid plan");
    let right = Plan::new(
        CREATED_AT,
        10.0,
        vec![step("a", 2, 3.0, vec![]), step("b", 1, 2.0, vec!["a"])],
    )
    .expect("valid plan");

    assert_eq!(left.plan_id, right.plan_id, "equal plans must share one id");
    assert_eq!(
        left, right,
        "canonical construction must produce equal plans"
    );
    assert!(left.verify_id());
    assert!(right.verify_id());

    // Canonical order: higher priority first; dependency lists sorted and deduped.
    assert_eq!(left.steps[0].id, "a");
    assert_eq!(left.steps[1].id, "b");
    assert_eq!(left.steps[1].depends_on, vec!["a".to_string()]);
}

#[test]
fn tampered_plan_fails_verify_id() {
    let plan = Plan::new(CREATED_AT, 10.0, vec![step("a", 1, 2.0, vec![])]).expect("valid plan");
    assert!(plan.verify_id());

    // A changed cost is tampering.
    let mut cost_tampered = plan.clone();
    cost_tampered.steps[0].cost = 2.5;
    assert!(
        !cost_tampered.verify_id(),
        "a changed cost must fail verify_id"
    );

    // The plan is an ordered set of steps: a reordering is a content change.
    let two_steps = Plan::new(
        CREATED_AT,
        10.0,
        vec![step("hi", 2, 1.0, vec![]), step("lo", 1, 1.0, vec![])],
    )
    .expect("valid plan");
    assert!(two_steps.verify_id());
    let mut reordered = two_steps.clone();
    reordered.steps.reverse();
    assert!(
        !reordered.verify_id(),
        "a reordered plan must fail verify_id"
    );
}

#[test]
fn plan_id_rejects_invalid_raw() {
    let blank = PlanningError::InvalidPlanId {
        raw: "  ".to_string(),
    };
    let err = PlanId::new("  ").unwrap_err();
    assert_eq!(err, blank);
    assert_eq!(
        err.to_string(),
        "invalid plan id '  ': ids must be non-blank, at most 256 characters, \
         and free of control characters"
    );

    let control = PlanningError::InvalidPlanId {
        raw: "plan-1\u{0}".to_string(),
    };
    assert_eq!(PlanId::new("plan-1\u{0}").unwrap_err(), control);

    let long = PlanningError::InvalidPlanId {
        raw: "x".repeat(257),
    };
    assert_eq!(PlanId::new("x".repeat(257)).unwrap_err(), long);

    // The content-addressed form itself is valid.
    assert!(PlanId::new("plan-0000000000000000").is_ok());
}

#[test]
fn plan_outcome_is_a_typed_record() {
    let plan = Plan::new(CREATED_AT, 10.0, vec![step("a", 1, 2.0, vec![])]).expect("valid plan");
    let outcome = PlanOutcome {
        plan_id: plan.plan_id.clone(),
        succeeded: true,
        observed_cost: 2.5,
        observed_at: "2026-01-02T00:00:00Z".to_string(),
    };

    // Which plan, what happened, the observed cost, and the injected instant.
    assert_eq!(outcome.plan_id, plan.plan_id);
    assert!(outcome.succeeded);
    assert_eq!(outcome.observed_cost, 2.5);
    assert_eq!(outcome.observed_at, "2026-01-02T00:00:00Z");

    // The record survives a pure serialization cycle with no storage and no I/O.
    let json = serde_json::to_string(&outcome).expect("serialize outcome");
    let back: PlanOutcome = serde_json::from_str(&json).expect("deserialize outcome");
    assert_eq!(back, outcome);
}
