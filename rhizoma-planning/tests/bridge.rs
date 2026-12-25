//! Behaviour tests for the memory→problem bridge (T3, specs S6/S7/S9):
//! the mapping from Rhizoma memory surfaces to a validated `PlanningProblem`,
//! and every typed refusal with its exact message and no state change.

use std::collections::BTreeMap;

use rhizoma_domain::time::{Granularity, TimeRange, Timestamp};
use rhizoma_domain::vocab::RelationKind;
use rhizoma_intelligence::feedback::{
    FeedbackConfig, FeedbackEvent, FeedbackModel, FeedbackParams,
};
use rhizoma_intelligence::importance::{ImportanceInputs, ImportanceScorer, ImportanceWeights};
use rhizoma_intelligence::rank_score::RankSignal;
use rhizoma_memory::prospective::{Intention, IntentionDraft, IntentionStatus, TriggerKind};
use rhizoma_planning::bridge::{MemorySurface, OrderingEdge, build_problem};
use rhizoma_planning::error::PlanningError;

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

fn pending_event(id: &str, event: &str) -> Intention {
    Intention::from_draft(IntentionDraft {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: Some("event".into()),
        due_at: None,
        event: Some(event.into()),
        status: None,
        scope: None,
        created_at: None,
        completed_at: None,
    })
    .expect("valid pending 'event' intention")
}

fn done(id: &str) -> Intention {
    Intention::from_draft(IntentionDraft {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: Some("at".into()),
        due_at: Some("2025-01-01T00:00:00Z".into()),
        event: None,
        status: Some("done".into()),
        scope: None,
        created_at: None,
        completed_at: Some("2025-02-01T00:00:00Z".into()),
    })
    .expect("valid done intention")
}

fn cancelled(id: &str) -> Intention {
    Intention::from_draft(IntentionDraft {
        id: id.into(),
        content: format!("task {id}"),
        trigger_kind: Some("at".into()),
        due_at: Some("2025-01-01T00:00:00Z".into()),
        event: None,
        status: Some("cancelled".into()),
        scope: None,
        created_at: None,
        completed_at: None,
    })
    .expect("valid cancelled intention")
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
        kind: RelationKind::Precedes,
        from: from.into(),
        to: to.into(),
    }
}

// ---------------------------------------------------------------------------
// Mapping: an intention becomes a task with its fields.
// ---------------------------------------------------------------------------

#[test]
fn pending_at_intention_becomes_task_with_all_its_fields() {
    let intention = Intention::from_draft(IntentionDraft {
        id: "task-a".into(),
        content: "Summarise the corpus".into(),
        trigger_kind: Some("at".into()),
        due_at: Some("2025-07-01T00:00:00Z".into()),
        event: None,
        status: None,
        scope: Some("ops".into()),
        created_at: None,
        completed_at: None,
    })
    .expect("valid intention");

    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();
    let win = window(Some(0), Some(NOW_MILLIS));

    let problem = build_problem(&surface(
        &[intention],
        win,
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("valid surface builds a problem");

    assert_eq!(problem.tasks.len(), 1);
    let task = &problem.tasks[0];
    assert_eq!(task.id, "task-a");
    assert_eq!(task.content, "Summarise the corpus");
    assert_eq!(task.trigger_kind, TriggerKind::At);
    assert_eq!(task.due_at.as_deref(), Some("2025-07-01T00:00:00Z"));
    assert_eq!(task.event, None);
    assert_eq!(task.status, IntentionStatus::Pending);
    assert_eq!(task.scope.as_deref(), Some("ops"));
    assert!(task.depends_on.is_empty());

    // No supplied signal: the neutral scorer's neutral total
    // (0.4*0.0 + 0.2*1.0 + 0.2*0.5 + 0.1*0.0 + 0.1*0.0 = 0.3).
    assert!(
        (task.weight - 0.3).abs() < 1e-9,
        "weight was {}",
        task.weight
    );

    // The injected data travels into the problem untouched.
    assert_eq!(problem.now, timestamp(NOW_MILLIS));
    assert_eq!(problem.window, win);
    assert_eq!(problem.feedback, FeedbackParams::NEUTRAL);
}

#[test]
fn event_trigger_task_carries_the_event_name_and_no_due_at() {
    let intentions = [pending_event("task-e", "deploy-finished")];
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
    .expect("valid surface builds a problem");

    assert_eq!(problem.tasks.len(), 1);
    let task = &problem.tasks[0];
    assert_eq!(task.trigger_kind, TriggerKind::Event);
    assert_eq!(task.event.as_deref(), Some("deploy-finished"));
    assert_eq!(task.due_at, None);
}

#[test]
fn only_pending_intentions_become_candidate_tasks() {
    let intentions = [
        pending_at("keep", "2025-07-01T00:00:00Z"),
        done("past"),
        cancelled("retired"),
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
    .expect("valid surface builds a problem");

    assert_eq!(problem.tasks.len(), 1);
    assert_eq!(problem.tasks[0].id, "keep");
}

#[test]
fn weight_comes_from_the_injected_scorer_and_supplied_signal() {
    let intentions = [pending_at("task-a", "2025-07-01T00:00:00Z")];
    let feedback = FeedbackModel::neutral();

    // A supplied signal: base 1.0, age 0 (fresh), confidence 1.0,
    // relation degree 1 (→ 1/(1+1) = 0.5), feedback boost 0.0 →
    // 0.4*1 + 0.2*1 + 0.2*1 + 0.1*0.5 + 0.1*0 = 0.85.
    let signals = BTreeMap::from([(
        "task-a".to_string(),
        ImportanceInputs {
            base: Some(1.0),
            age_ms: Some(0),
            half_life_ms: rhizoma_intelligence::importance::DEFAULT_RECENCY_HALF_LIFE_MS,
            confidence: Some(1.0),
            relation_degree: Some(1),
            feedback_boost: Some(0.0),
        },
    )]);

    let neutral = ImportanceScorer::neutral();
    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &neutral,
        &feedback,
        &signals,
    ))
    .expect("valid surface builds a problem");
    assert!(
        (problem.tasks[0].weight - 0.85).abs() < 1e-9,
        "weight was {}",
        problem.tasks[0].weight
    );

    // The scorer is injected, not hardcoded: a base-only scorer reports the
    // base component alone.
    let base_only = ImportanceScorer::new(ImportanceWeights {
        base: 1.0,
        recency: 0.0,
        confidence: 0.0,
        relation_degree: 0.0,
        feedback: 0.0,
    })
    .expect("valid weights");
    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &base_only,
        &feedback,
        &signals,
    ))
    .expect("valid surface builds a problem");
    assert!(
        (problem.tasks[0].weight - 1.0).abs() < 1e-9,
        "weight was {}",
        problem.tasks[0].weight
    );
}

#[test]
fn feedback_model_parameters_carry_into_the_problem() {
    let event = FeedbackEvent {
        query: "q".into(),
        plan_id: "p".into(),
        record_id: "r".into(),
        component: RankSignal::Lexical,
        score_before: 0.5,
        usefulness: 1.0,
        actor: None,
        at_ms: NOW_MILLIS,
    };
    let adjusted = FeedbackModel::neutral()
        .apply(&event, &FeedbackConfig::default())
        .expect("valid feedback application");
    assert!(!adjusted.is_neutral());

    let intentions = [pending_at("task-a", "2025-07-01T00:00:00Z")];
    let scorer = ImportanceScorer::neutral();
    let signals = BTreeMap::new();

    let problem = build_problem(&surface(
        &intentions,
        window(None, None),
        &[],
        &scorer,
        &adjusted,
        &signals,
    ))
    .expect("valid surface builds a problem");

    assert_eq!(problem.feedback, adjusted.params);
}

#[test]
fn precedes_edges_become_sorted_deduplicated_dependencies_and_other_kinds_are_ignored() {
    let intentions = [
        pending_at("a", "2025-07-01T00:00:00Z"),
        pending_at("b", "2025-07-02T00:00:00Z"),
        pending_at("c", "2025-07-03T00:00:00Z"),
    ];
    let ordering = [
        precedes("a", "b"),
        precedes("c", "b"),
        precedes("a", "b"), // duplicate edge: collapses
        OrderingEdge {
            kind: RelationKind::Mentions,
            from: "b".into(),
            to: "a".into(),
        }, // not an ordering kind: ignored
    ];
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
    .expect("valid surface builds a problem");

    let by_id = |id: &str| {
        problem
            .tasks
            .iter()
            .find(|task| task.id == id)
            .expect("task present")
    };
    assert_eq!(
        by_id("b").depends_on,
        vec!["a".to_string(), "c".to_string()]
    );
    assert!(by_id("a").depends_on.is_empty());
    assert!(by_id("c").depends_on.is_empty());
}

#[test]
fn point_and_unbounded_windows_are_valid() {
    let intentions = [pending_at("task-a", "2025-07-01T00:00:00Z")];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let point = window(Some(NOW_MILLIS), Some(NOW_MILLIS));
    let problem = build_problem(&surface(
        &intentions,
        point,
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("point window is valid");
    assert_eq!(problem.window, point);

    let unbounded = window(None, None);
    let problem = build_problem(&surface(
        &intentions,
        unbounded,
        &[],
        &scorer,
        &feedback,
        &signals,
    ))
    .expect("unbounded window is valid");
    assert_eq!(problem.window, unbounded);
}

// ---------------------------------------------------------------------------
// Refusals: exact error value and message, no state change.
// ---------------------------------------------------------------------------

#[test]
fn duplicate_task_id_is_refused_without_state_change() {
    let intentions = [
        pending_at("dup", "2025-07-01T00:00:00Z"),
        pending_at("dup", "2025-07-02T00:00:00Z"),
    ];
    let before = intentions.clone();
    let ordering = [precedes("dup", "dup")];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let error = build_problem(&surface(
        &intentions,
        window(None, None),
        &ordering,
        &scorer,
        &feedback,
        &signals,
    ))
    .expect_err("duplicate task ids are refused");

    assert_eq!(error, PlanningError::DuplicateTaskId { task: "dup".into() });
    assert_eq!(
        error.to_string(),
        "duplicate task id 'dup': task ids must be unique"
    );

    // Refusal changes no state: the surfaces are untouched.
    assert_eq!(intentions, before);
    assert_eq!(ordering.len(), 1);
}

#[test]
fn ordering_edge_naming_unknown_task_is_refused_without_state_change() {
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    // The successor names a task that is not in the problem.
    let intentions = [pending_at("a", "2025-07-01T00:00:00Z")];
    let before = intentions.clone();
    let ordering = [precedes("a", "ghost")];
    let error = build_problem(&surface(
        &intentions,
        window(None, None),
        &ordering,
        &scorer,
        &feedback,
        &signals,
    ))
    .expect_err("unknown successor is refused");
    assert_eq!(
        error,
        PlanningError::UnknownOrderingTask {
            task: "ghost".into()
        }
    );
    assert_eq!(
        error.to_string(),
        "ordering edge names unknown task 'ghost'"
    );
    assert_eq!(intentions, before);

    // The predecessor names a task that is not in the problem.
    let ordering = [precedes("phantom", "a")];
    let error = build_problem(&surface(
        &intentions,
        window(None, None),
        &ordering,
        &scorer,
        &feedback,
        &signals,
    ))
    .expect_err("unknown predecessor is refused");
    assert_eq!(
        error,
        PlanningError::UnknownOrderingTask {
            task: "phantom".into()
        }
    );
    assert_eq!(
        error.to_string(),
        "ordering edge names unknown task 'phantom'"
    );

    // A done intention is not a candidate task, so an edge naming it is unknown.
    let intentions = [pending_at("a", "2025-07-01T00:00:00Z"), done("past")];
    let ordering = [precedes("past", "a")];
    let error = build_problem(&surface(
        &intentions,
        window(None, None),
        &ordering,
        &scorer,
        &feedback,
        &signals,
    ))
    .expect_err("an edge naming a non-candidate is refused");
    assert_eq!(
        error,
        PlanningError::UnknownOrderingTask {
            task: "past".into()
        }
    );
    assert_eq!(error.to_string(), "ordering edge names unknown task 'past'");
}

#[test]
fn inverted_time_window_is_refused_without_state_change() {
    let intentions = [pending_at("a", "2025-07-01T00:00:00Z")];
    let before = intentions.clone();
    // A struct-literal window with start after end: the malformed case the
    // validated constructor would have refused.
    let inverted = TimeRange {
        start: Some(timestamp(1_000)),
        end: Some(timestamp(500)),
        granularity: Granularity::Instant,
    };
    let ordering: [OrderingEdge; 0] = [];
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();

    let error = build_problem(&surface(
        &intentions,
        inverted,
        &ordering,
        &scorer,
        &feedback,
        &signals,
    ))
    .expect_err("an inverted window is refused");

    assert_eq!(
        error,
        PlanningError::InvalidTimeWindow {
            start: 1_000,
            end: 500,
        }
    );
    assert_eq!(
        error.to_string(),
        "time window is malformed: start 1000 is after end 500"
    );

    // Refusal changes no state.
    assert_eq!(intentions, before);
    assert_eq!(inverted.start.map(Timestamp::millis), Some(1_000));
}
