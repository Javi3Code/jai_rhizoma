//! The memory→problem bridge (T3, specs S6/S7/S9): turn Rhizoma memory
//! surfaces into a validated [`PlanningProblem`] and nothing more.
//!
//! The bridge reads the existing memory surfaces as **data**: prospective
//! [`Intention`]s (`rhizoma-memory/src/prospective.rs`), the event-time
//! [`TimeRange`] window (`rhizoma-domain/src/time.rs`), the ordering
//! constraints carried by `RelationKind::Precedes` edges
//! (`rhizoma-domain/src/vocab.rs`) and the weight signals of
//! `rhizoma-intelligence` ([`ImportanceScorer`] and [`FeedbackModel`]).
//! `Intention` and `RelationKind` are read, never edited (S2).
//!
//! **Purity.** [`build_problem`] is a pure function: `now` and every
//! timestamp arrive as data, there is no system clock, no randomness and no
//! I/O. Converting a problem to a `Plan` is a later task (T4); this module
//! produces the problem only.
//!
//! **Candidate rule.** Only `pending` intentions become candidate tasks:
//! `done` and `cancelled` intentions are history, not future work. Every
//! task keeps its intention fields (id, content, trigger kind, due/event,
//! status, scope) plus the weight its importance signal scored to and the
//! dependencies its `Precedes` edges impose.
//!
//! **Refusals are typed and validated before the problem exists**: a
//! duplicate task id ([`PlanningError::DuplicateTaskId`]), an ordering edge
//! naming an unknown task ([`PlanningError::UnknownOrderingTask`]) and a
//! malformed/inverted time window ([`PlanningError::InvalidTimeWindow`]).
//! A refusal changes no state: the function is pure and returns no problem.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::time::{TimeRange, Timestamp};
use rhizoma_domain::vocab::RelationKind;
use rhizoma_intelligence::feedback::{FeedbackModel, FeedbackParams};
use rhizoma_intelligence::importance::{ImportanceInputs, ImportanceScorer};
use rhizoma_memory::prospective::{Intention, IntentionStatus, TriggerKind};

use crate::error::{PlanningError, PlanningResult};

/// One ordering constraint carried by a relation edge of the memory graph.
///
/// The edge kind travels with the endpoints so the bridge can select the
/// ordering kind (`RelationKind::Precedes`) without editing the vocabulary
/// (S2); edges of any other kind are ignored, not refused.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderingEdge {
    /// The relation kind of the edge in the memory graph.
    pub kind: RelationKind,
    /// The record that comes first.
    pub from: String,
    /// The record that comes second.
    pub to: String,
}

/// The Rhizoma memory surfaces a planning problem is built from.
///
/// Every surface arrives as data: the intentions and edges are borrowed
/// slices, the reference instant `now` is an injected [`Timestamp`], and the
/// weight signals are the injected [`ImportanceScorer`] and [`FeedbackModel`]
/// plus per-task [`ImportanceInputs`] keyed by task id. A task without a
/// supplied signal is scored with a neutral base and every other component
/// missing, which the scorer reports as neutral terms.
#[derive(Debug, Clone)]
pub struct MemorySurface<'a> {
    /// The prospective intentions of the memory store.
    pub intentions: &'a [Intention],
    /// The event-time window the plan is scheduled in.
    pub window: TimeRange,
    /// The ordering edges of the memory graph.
    pub ordering: &'a [OrderingEdge],
    /// The injected reference instant; never read from a clock.
    pub now: Timestamp,
    /// The injected importance scorer.
    pub scorer: &'a ImportanceScorer,
    /// The injected feedback model; its parameters carry into the problem.
    pub feedback: &'a FeedbackModel,
    /// Per-task importance inputs, keyed by task id; absent means neutral.
    pub signals: &'a BTreeMap<String, ImportanceInputs>,
}

/// One candidate task derived from a pending intention (S7: agent-task
/// planning carries dependencies and priorities inside this crate; no
/// resource, cost or budget field is added to `rhizoma-domain`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlanningTask {
    /// The intention id.
    pub id: String,
    /// The intention content.
    pub content: String,
    /// The intention trigger kind (`at` or `event`).
    pub trigger_kind: TriggerKind,
    /// The due instant of an `at` trigger, carried as data.
    pub due_at: Option<String>,
    /// The event name of an `event` trigger.
    pub event: Option<String>,
    /// The intention status; every task here is `pending`.
    pub status: IntentionStatus,
    /// The optional intention scope.
    pub scope: Option<String>,
    /// The importance weight in `[0.0, 1.0]`, scored by the injected scorer.
    pub weight: f64,
    /// The ids of the tasks this task depends on, sorted and deduplicated.
    pub depends_on: Vec<String>,
}

/// The validated planning problem: the input of the solver (T4).
#[derive(Debug, Clone, PartialEq)]
pub struct PlanningProblem {
    /// The injected reference instant the problem was built at.
    pub now: Timestamp,
    /// The validated event-time window.
    pub window: TimeRange,
    /// The candidate tasks, in intention order.
    pub tasks: Vec<PlanningTask>,
    /// The feedback parameters of the injected model, carried as preferences.
    pub feedback: FeedbackParams,
}

/// Builds the validated planning problem from the memory surfaces.
///
/// Pure and deterministic: no clock, no randomness, no I/O. Validation runs
/// before the problem is returned, in this order: the time window must not be
/// inverted, task ids must be unique, and every `Precedes` edge must name two
/// candidate tasks. A refusal returns the typed error and changes no state.
///
/// # Errors
///
/// Returns [`PlanningError::InvalidTimeWindow`] for a window whose start is
/// after its end, [`PlanningError::DuplicateTaskId`] for repeated task ids
/// and [`PlanningError::UnknownOrderingTask`] for an ordering edge naming a
/// task that is not part of the problem.
#[must_use = "a built problem is the point of the bridge; do not drop it"]
pub fn build_problem(surface: &MemorySurface<'_>) -> PlanningResult<PlanningProblem> {
    // 1. The window must be well-formed: a struct-literal range can carry an
    // inverted window even though the validated constructor refuses it.
    if let (Some(start), Some(end)) = (surface.window.start, surface.window.end) {
        if start.millis() > end.millis() {
            return Err(PlanningError::InvalidTimeWindow {
                start: start.millis(),
                end: end.millis(),
            });
        }
    }

    // 2. Candidate tasks: pending intentions only, with unique ids.
    let mut seen_ids = BTreeSet::new();
    let mut tasks = Vec::new();
    for intention in surface.intentions {
        if !intention.status().is_pending() {
            continue;
        }
        let id = intention.id();
        if !seen_ids.insert(id) {
            return Err(PlanningError::DuplicateTaskId {
                task: id.to_string(),
            });
        }
        let inputs = surface
            .signals
            .get(id)
            .cloned()
            .unwrap_or_else(|| ImportanceInputs::new(0.0));
        tasks.push(PlanningTask {
            id: id.to_string(),
            content: intention.content().to_string(),
            trigger_kind: intention.trigger_kind(),
            due_at: intention.due_at().map(str::to_string),
            event: intention.event().map(str::to_string),
            status: intention.status(),
            scope: intention.scope().map(str::to_string),
            weight: surface.scorer.score(&inputs).total,
            depends_on: Vec::new(),
        });
    }

    // 3. Ordering constraints: only `Precedes` edges impose dependencies;
    // every other kind is ignored. Both endpoints must be candidate tasks.
    let task_ids: BTreeSet<&str> = tasks.iter().map(|task| task.id.as_str()).collect();
    for edge in surface.ordering {
        if edge.kind != RelationKind::Precedes {
            continue;
        }
        if !task_ids.contains(edge.from.as_str()) {
            return Err(PlanningError::UnknownOrderingTask {
                task: edge.from.clone(),
            });
        }
        if !task_ids.contains(edge.to.as_str()) {
            return Err(PlanningError::UnknownOrderingTask {
                task: edge.to.clone(),
            });
        }
    }
    for edge in surface.ordering {
        if edge.kind != RelationKind::Precedes {
            continue;
        }
        // `from` precedes `to`: `to` depends on `from`.
        if let Some(task) = tasks.iter_mut().find(|task| task.id == edge.to) {
            task.depends_on.push(edge.from.clone());
        }
    }
    for task in &mut tasks {
        task.depends_on.sort();
        task.depends_on.dedup();
    }

    Ok(PlanningProblem {
        now: surface.now,
        window: surface.window,
        tasks,
        feedback: surface.feedback.params,
    })
}
