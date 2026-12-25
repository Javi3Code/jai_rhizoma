//! Behaviour tests for the plan ledger port and the experience loop (T5,
//! specs S6/S9): recording and reading `Plan`/`PlanOutcome` through the
//! memory boundary, every typed refusal with its exact message and no state
//! change, and the end-to-end loop — a recorded outcome changes the next
//! problem's weights over the same memory surface.

use std::collections::BTreeMap;

use rhizoma_domain::time::{Granularity, TimeRange, Timestamp};
use rhizoma_domain::vocab::RelationKind;
use rhizoma_intelligence::feedback::FeedbackModel;
use rhizoma_intelligence::importance::{ImportanceInputs, ImportanceScorer};
use rhizoma_memory::prospective::{Intention, IntentionDraft};
use rhizoma_planning::bridge::{MemorySurface, OrderingEdge, build_problem};
use rhizoma_planning::error::{PlanningError, PlanningResult};
use rhizoma_planning::plan::{Plan, PlanId, PlanOutcome, PlanStep};
use rhizoma_planning::solver::GreedyFloor;
use rhizoma_planning::{
    InMemoryLedger, LedgerEntry, OUTCOME_ADJUSTMENT, PlanLedger, Solver, experience_signals,
};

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

fn precedes(from: &str, to: &str) -> OrderingEdge {
    OrderingEdge {
        kind: RelationKind::Precedes,
        from: from.into(),
        to: to.into(),
    }
}

fn step(id: &str, priority: u32) -> PlanStep {
    PlanStep {
        id: id.into(),
        description: format!("step {id}"),
        priority,
        cost: 1.0,
        depends_on: Vec::new(),
    }
}

fn plan() -> Plan {
    Plan::new(
        "2025-06-15T12:26:40Z",
        2.0,
        vec![step("task-a", 5), step("task-b", 3)],
    )
    .expect("valid plan")
}

fn outcome(plan: &Plan, succeeded: bool, observed_cost: f64) -> PlanOutcome {
    PlanOutcome {
        plan_id: plan.plan_id.clone(),
        succeeded,
        observed_cost,
        observed_at: "2025-06-16T00:00:00Z".into(),
    }
}

// ---------------------------------------------------------------------------
// Record and read: the happy path through the port.
// ---------------------------------------------------------------------------

#[test]
fn record_plan_then_get_plan_returns_it() {
    let ledger = InMemoryLedger::default();
    let plan = plan();

    ledger.record_plan(&plan).expect("valid plan records");

    let stored = ledger
        .get_plan(&plan.plan_id)
        .expect("read does not refuse")
        .expect("the recorded plan is present");
    assert_eq!(stored, plan);
    assert!(
        ledger.get_outcome(&plan.plan_id).expect("read").is_none(),
        "a recorded plan starts without an outcome"
    );
}

#[test]
fn record_outcome_then_get_outcome_returns_it() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");

    let recorded = outcome(&plan, true, 1.5);
    ledger
        .record_outcome(&recorded)
        .expect("valid outcome records");

    assert_eq!(
        ledger.get_outcome(&plan.plan_id).expect("read"),
        Some(recorded)
    );
    assert_eq!(
        ledger.entries().expect("in-memory reads never fail").len(),
        1
    );
}

#[test]
fn entries_are_ordered_by_plan_id() {
    let ledger = InMemoryLedger::default();
    let first = plan();
    let second = Plan::new(
        "2025-06-15T12:26:40Z",
        2.0,
        vec![step("task-c", 1), step("task-d", 2)],
    )
    .expect("valid plan");

    ledger.record_plan(&second).expect("valid plan records");
    ledger.record_plan(&first).expect("valid plan records");

    let ids: Vec<String> = ledger
        .entries()
        .expect("in-memory reads never fail")
        .iter()
        .map(|entry| entry.plan_id.as_str().to_string())
        .collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted, "entries are deterministic: plan id ascending");
}

#[test]
fn recording_a_plan_again_restarts_its_cycle() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");
    ledger
        .record_outcome(&outcome(&plan, true, 1.0))
        .expect("valid outcome records");

    // Re-recording the same plan starts a fresh cycle: the old outcome
    // belonged to the previous execution and is dropped.
    ledger.record_plan(&plan).expect("valid plan records");
    assert!(
        ledger.get_outcome(&plan.plan_id).expect("read").is_none(),
        "a re-recorded plan carries no stale outcome"
    );
    assert_eq!(ledger.get_plan(&plan.plan_id).expect("read"), Some(plan));
}

// ---------------------------------------------------------------------------
// Refusals: exact typed errors, no state change.
// ---------------------------------------------------------------------------

#[test]
fn outcome_for_unknown_plan_refuses_with_exact_error() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    let unknown = outcome(&plan, true, 1.0);

    let err = ledger.record_outcome(&unknown).unwrap_err();
    assert_eq!(
        err,
        PlanningError::UnknownPlanId {
            plan: plan.plan_id.as_str().to_string(),
        }
    );
    assert_eq!(
        err.to_string(),
        format!(
            "plan '{}' is not recorded in the ledger: record the plan before its outcome",
            plan.plan_id
        )
    );

    // A refusal changes no state: nothing was recorded, nothing was read
    // back as an outcome.
    assert!(
        ledger
            .entries()
            .expect("in-memory reads never fail")
            .is_empty()
    );
    assert!(ledger.get_outcome(&plan.plan_id).expect("read").is_none());
}

#[test]
fn outcome_with_non_finite_cost_refuses_with_exact_error() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");

    for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = ledger
            .record_outcome(&outcome(&plan, true, cost))
            .unwrap_err();
        // NaN never equals itself under `PartialEq`, so the variant is
        // matched and the exact message is asserted instead.
        assert!(matches!(err, PlanningError::InvalidOutcome { .. }));
        assert_eq!(
            err.to_string(),
            format!(
                "plan outcome carries invalid observed cost {cost}: observed costs \
                 must be finite and not negative"
            )
        );
    }

    // A refusal changes no state: the plan stays recorded without an
    // outcome, and the entry count is unchanged.
    assert_eq!(
        ledger.entries().expect("in-memory reads never fail").len(),
        1
    );
    assert!(ledger.get_outcome(&plan.plan_id).expect("read").is_none());
}

#[test]
fn outcome_with_negative_cost_refuses_with_exact_error() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");

    let err = ledger
        .record_outcome(&outcome(&plan, false, -0.5))
        .unwrap_err();
    assert_eq!(
        err,
        PlanningError::InvalidOutcome {
            observed_cost: -0.5
        }
    );

    assert_eq!(
        ledger.entries().expect("in-memory reads never fail").len(),
        1
    );
    assert!(ledger.get_outcome(&plan.plan_id).expect("read").is_none());
}

#[test]
fn recording_an_invalid_plan_refuses_before_any_write() {
    let ledger = InMemoryLedger::default();

    // A plan that fails validation never exists in the ledger.
    let mut broken = plan();
    broken.steps.push(step("task-a", 9)); // duplicate step id

    let err = ledger.record_plan(&broken).unwrap_err();
    assert_eq!(
        err,
        PlanningError::DuplicateStepId {
            step: "task-a".into()
        }
    );
    assert!(
        ledger
            .entries()
            .expect("in-memory reads never fail")
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// The experience loop: a recorded outcome changes the next problem.
// ---------------------------------------------------------------------------

#[test]
fn failed_outcome_lowers_the_next_problem_weights() {
    let intentions = vec![
        pending_at("task-a", "2025-07-01T00:00:00Z"),
        pending_at("task-b", "2025-07-02T00:00:00Z"),
    ];
    let ordering = vec![precedes("task-a", "task-b")];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let empty_signals = BTreeMap::new();

    let surface = MemorySurface {
        intentions: &intentions,
        window: window(Some(NOW_MILLIS), Some(NOW_MILLIS + 86_400_000)),
        ordering: &ordering,
        now: timestamp(NOW_MILLIS),
        scorer: &scorer,
        feedback: &feedback,
        signals: &empty_signals,
    };
    let before = build_problem(&surface).expect("valid problem");

    // Solve, record the plan and its real (failed) outcome.
    let ledger = InMemoryLedger::default();
    let (solved, _degradation) = GreedyFloor::new(2.0)
        .expect("valid budget")
        .solve(&before, "seed-1");
    ledger.record_plan(&solved).expect("valid plan records");
    ledger
        .record_outcome(&outcome(&solved, false, 3.0))
        .expect("valid outcome records");

    // The loop: derive the weight adjustments from the recorded history and
    // carry them into the next problem through the bridge's weight inputs.
    let adjustments = experience_signals(&ledger).expect("in-memory reads never fail");
    assert_eq!(adjustments.get("task-a"), Some(&-OUTCOME_ADJUSTMENT));
    assert_eq!(adjustments.get("task-b"), Some(&-OUTCOME_ADJUSTMENT));

    let signals: BTreeMap<String, ImportanceInputs> = adjustments
        .iter()
        .map(|(id, adjustment)| {
            (
                id.clone(),
                ImportanceInputs::new(0.0).with_feedback_boost(*adjustment),
            )
        })
        .collect();

    // The SAME memory surface — same intentions, edges, window, now — yields
    // different weights once the outcome is recorded.
    let after_surface = MemorySurface {
        intentions: &intentions,
        window: window(Some(NOW_MILLIS), Some(NOW_MILLIS + 86_400_000)),
        ordering: &ordering,
        now: timestamp(NOW_MILLIS),
        scorer: &scorer,
        feedback: &feedback,
        signals: &signals,
    };
    let after = build_problem(&after_surface).expect("valid problem");

    assert_eq!(after.now, before.now, "the window and now stay the data");
    assert_eq!(after.window, before.window);
    for (first, second) in before.tasks.iter().zip(&after.tasks) {
        assert_ne!(
            first.weight, second.weight,
            "a recorded failed outcome must change the task weight"
        );
        assert!(
            second.weight < first.weight,
            "a failed outcome lowers the weight of the tasks it exercised"
        );
        assert_eq!(
            second.weight,
            scorer
                .score(&ImportanceInputs::new(0.0).with_feedback_boost(-OUTCOME_ADJUSTMENT))
                .total,
            "the weight is exactly the scored importance of the adjusted inputs"
        );
    }
    assert_eq!(
        after.tasks[1].depends_on,
        vec!["task-a".to_string()],
        "the ordering constraints survive the loop unchanged"
    );
}

#[test]
fn succeeded_outcome_raises_the_next_problem_weights() {
    let intentions = vec![pending_at("task-a", "2025-07-01T00:00:00Z")];
    let ordering: Vec<OrderingEdge> = Vec::new();
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let empty_signals = BTreeMap::new();

    let surface = MemorySurface {
        intentions: &intentions,
        window: window(Some(NOW_MILLIS), Some(NOW_MILLIS + 86_400_000)),
        ordering: &ordering,
        now: timestamp(NOW_MILLIS),
        scorer: &scorer,
        feedback: &feedback,
        signals: &empty_signals,
    };
    let before = build_problem(&surface).expect("valid problem");

    let ledger = InMemoryLedger::default();
    let (solved, _degradation) = GreedyFloor::new(1.0)
        .expect("valid budget")
        .solve(&before, "seed-1");
    ledger.record_plan(&solved).expect("valid plan records");
    ledger
        .record_outcome(&outcome(&solved, true, 0.5))
        .expect("valid outcome records");

    let adjustments = experience_signals(&ledger).expect("in-memory reads never fail");
    assert_eq!(adjustments.get("task-a"), Some(&OUTCOME_ADJUSTMENT));

    let signals: BTreeMap<String, ImportanceInputs> = adjustments
        .iter()
        .map(|(id, adjustment)| {
            (
                id.clone(),
                ImportanceInputs::new(0.0).with_feedback_boost(*adjustment),
            )
        })
        .collect();

    let after_surface = MemorySurface {
        intentions: &intentions,
        window: window(Some(NOW_MILLIS), Some(NOW_MILLIS + 86_400_000)),
        ordering: &ordering,
        now: timestamp(NOW_MILLIS),
        scorer: &scorer,
        feedback: &feedback,
        signals: &signals,
    };
    let after = build_problem(&after_surface).expect("valid problem");

    assert_ne!(before.tasks[0].weight, after.tasks[0].weight);
    assert!(
        after.tasks[0].weight > before.tasks[0].weight,
        "a succeeded outcome raises the weight of the tasks it exercised"
    );
}

#[test]
fn a_ledger_without_outcomes_yields_no_adjustments() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");

    assert!(
        experience_signals(&ledger)
            .expect("in-memory reads never fail")
            .is_empty(),
        "a recorded plan without an outcome carries no experience yet"
    );
}

#[test]
fn ledger_entries_expose_plan_and_outcome_together() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");
    let recorded = outcome(&plan, true, 1.0);
    ledger
        .record_outcome(&recorded)
        .expect("valid outcome records");

    let entries: Vec<LedgerEntry> = ledger.entries().expect("in-memory reads never fail");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].plan, plan);
    assert_eq!(entries[0].outcome, Some(recorded));
}

// ---------------------------------------------------------------------------
// T5b: the fallible history read and the multi-plan experience loop.
// ---------------------------------------------------------------------------

/// A ledger adapter whose history read fails (T5b, R3-001): a real storage
/// adapter can hit a transient failure, and the port must let it propagate
/// instead of the loop silently omitting weight adjustments.
struct FailingLedger;

impl PlanLedger for FailingLedger {
    fn record_plan(&self, _plan: &Plan) -> PlanningResult<()> {
        Ok(())
    }

    fn record_outcome(&self, _outcome: &PlanOutcome) -> PlanningResult<()> {
        Ok(())
    }

    fn get_plan(&self, _plan_id: &PlanId) -> PlanningResult<Option<Plan>> {
        Ok(None)
    }

    fn get_outcome(&self, _plan_id: &PlanId) -> PlanningResult<Option<PlanOutcome>> {
        Ok(None)
    }

    fn entries(&self) -> PlanningResult<Vec<LedgerEntry>> {
        Err(PlanningError::StorageFailure {
            reason: "storage unavailable".into(),
        })
    }
}

#[test]
fn a_failing_history_read_propagates_instead_of_omitting_adjustments() {
    // The port lets a storage failure surface: the loop never silently
    // omits weight adjustments (T5b, R3-001).
    let err = experience_signals(&FailingLedger).unwrap_err();
    assert_eq!(
        err,
        PlanningError::StorageFailure {
            reason: "storage unavailable".into()
        }
    );
    assert_eq!(
        err.to_string(),
        "ledger storage failed while reading recorded history: storage unavailable"
    );

    // The same failure surfaces through the direct history read.
    assert!(matches!(
        FailingLedger.entries(),
        Err(PlanningError::StorageFailure { .. })
    ));
}

#[test]
fn the_latest_outcome_wins_for_a_plan() {
    let ledger = InMemoryLedger::default();
    let plan = plan();
    ledger.record_plan(&plan).expect("valid plan records");
    ledger
        .record_outcome(&outcome(&plan, false, 3.0))
        .expect("valid outcome records");

    // A second, real outcome replaces the earlier one: the latest real
    // result wins (T5b, R3-002).
    let latest = outcome(&plan, true, 0.5);
    ledger
        .record_outcome(&latest)
        .expect("valid outcome records");

    assert_eq!(
        ledger.get_outcome(&plan.plan_id).expect("read"),
        Some(latest),
        "the latest recorded outcome is the current one"
    );

    let adjustments = experience_signals(&ledger).expect("in-memory reads never fail");
    assert_eq!(
        adjustments.get("task-a"),
        Some(&OUTCOME_ADJUSTMENT),
        "the failed first outcome leaves no trace: the latest wins, not the sum"
    );
    assert_eq!(
        adjustments.get("task-b"),
        Some(&OUTCOME_ADJUSTMENT),
        "the latest wins for every step the plan exercised"
    );
    assert_eq!(
        adjustments.len(),
        2,
        "exactly one adjustment per step the plan exercised"
    );
}

#[test]
fn outcomes_accumulate_across_plans_sharing_a_step_id() {
    let ledger = InMemoryLedger::default();
    let first = plan(); // steps task-a and task-b
    let second = Plan::new(
        "2025-06-15T13:26:40Z",
        2.0,
        vec![step("task-a", 1), step("task-c", 2)],
    )
    .expect("valid plan");

    ledger.record_plan(&first).expect("valid plan records");
    ledger.record_plan(&second).expect("valid plan records");
    ledger
        .record_outcome(&outcome(&first, false, 3.0))
        .expect("valid outcome records");
    ledger
        .record_outcome(&outcome(&second, false, 2.5))
        .expect("valid outcome records");

    // Two recorded plans share step id "task-a": its adjustment accumulates
    // across both outcomes (T5b, R3-002).
    let adjustments = experience_signals(&ledger).expect("in-memory reads never fail");
    assert_eq!(
        adjustments.get("task-a"),
        Some(&(-2.0 * OUTCOME_ADJUSTMENT)),
        "a step id exercised by two failed plans accumulates both adjustments"
    );
    assert_eq!(
        adjustments.get("task-b"),
        Some(&-OUTCOME_ADJUSTMENT),
        "a step id exercised by one plan takes that plan's adjustment"
    );
    assert_eq!(adjustments.get("task-c"), Some(&-OUTCOME_ADJUSTMENT));
    assert_eq!(
        adjustments.len(),
        3,
        "one entry per distinct step id, not per plan"
    );
}
