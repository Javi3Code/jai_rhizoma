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
//! **Historical edges are ignored.** A real memory graph carries ordering
//! edges touching done or cancelled intentions and records the problem
//! never saw; an edge whose endpoints are not both candidate tasks is
//! ignored, not refused (S9: experience arrives as history, and history
//! never blocks the next plan).
//!
//! **Refusals are typed and validated before the problem exists**: a
//! duplicate task id ([`PlanningError::DuplicateTaskId`]), a self-edge among
//! candidate tasks ([`PlanningError::OrderingSelfEdge`]) and a dependency
//! cycle among them ([`PlanningError::OrderingDependencyCycle`]), plus a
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
/// ordering kind without editing the vocabulary (S2). The contract is
/// explicit: **only [`RelationKind::Precedes`] imposes a dependency** — see
/// [`OrderingEdge::is_ordering`]. Edges of any other kind (`Mentions`,
/// `Supersedes`, `Contradicts`, …) carry no planning ordering and are
/// ignored, never refused; a maintainer must not let them reach the
/// dependency graph.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderingEdge {
    /// The relation kind of the edge in the memory graph.
    pub kind: RelationKind,
    /// The record that comes first.
    pub from: String,
    /// The record that comes second.
    pub to: String,
}

impl OrderingEdge {
    /// Whether this edge kind carries a planning ordering constraint.
    ///
    /// Only [`RelationKind::Precedes`] expresses "this record comes before
    /// that record" and therefore imposes a dependency; every other kind in
    /// the closed vocabulary describes a different relation (a mention, a
    /// version chain, a contradiction, a consolidation) and is ignored by
    /// the bridge. This is the single filter both validation and
    /// population consult, so the two can never drift apart.
    #[must_use]
    pub fn is_ordering(&self) -> bool {
        self.kind == RelationKind::Precedes
    }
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
/// inverted, task ids must be unique, and the candidate-task ordering graph
/// must be well-formed — a `Precedes` edge between a task and itself is
/// refused, and the dependency graph must be acyclic. `Precedes` edges whose
/// endpoints are not both candidate tasks (history: done/cancelled
/// intentions, or records the problem never saw) are ignored, not refused.
/// A refusal returns the typed error and changes no state.
///
/// # Errors
///
/// Returns [`PlanningError::InvalidTimeWindow`] for a window whose start is
/// after its end, [`PlanningError::DuplicateTaskId`] for repeated task ids,
/// [`PlanningError::OrderingSelfEdge`] for a `Precedes` edge that makes a
/// candidate task precede itself and
/// [`PlanningError::OrderingDependencyCycle`] for a cycle among the
/// candidate tasks' dependencies.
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

    // 3. Ordering constraints, in one pass: only `Precedes` edges impose
    // dependencies (`OrderingEdge::is_ordering`); an edge whose endpoints
    // are not both candidate tasks is history and is ignored (S9); a
    // candidate self-edge is refused; the surviving edges are collected as
    // `(from, to)` pairs where `to` depends on `from`. Validation and
    // population share this single filter, so they cannot drift apart.
    let task_ids: BTreeSet<&str> = tasks.iter().map(|task| task.id.as_str()).collect();
    let mut dependencies: Vec<(String, String)> = Vec::new();
    for edge in surface.ordering {
        if !edge.is_ordering() {
            continue;
        }
        if !task_ids.contains(edge.from.as_str()) || !task_ids.contains(edge.to.as_str()) {
            continue;
        }
        if edge.from == edge.to {
            return Err(PlanningError::OrderingSelfEdge {
                task: edge.from.clone(),
            });
        }
        dependencies.push((edge.from.clone(), edge.to.clone()));
    }

    // 4. The dependency graph must be acyclic: a task may not depend, in a
    // chain, on itself.
    if let Some(cycle) = find_dependency_cycle(&task_ids, &dependencies) {
        return Err(PlanningError::OrderingDependencyCycle { cycle });
    }

    // 5. Population from the same collected edges: `from` precedes `to`, so
    // `to` depends on `from`.
    for (from, to) in &dependencies {
        if let Some(task) = tasks.iter_mut().find(|task| task.id == *to) {
            task.depends_on.push(from.clone());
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

/// Finds a dependency cycle among the candidate tasks, or `None` when the
/// graph is acyclic.
///
/// `dependencies` carries `(from, to)` pairs where `to` depends on `from`;
/// a cycle is reported following the precedence direction, formatted as
/// `a -> b -> a`. The traversal is deterministic: start nodes are visited in
/// sorted task-id order and each successor list is sorted and deduplicated,
/// so the same input always reports the same cycle path (purity: no
/// randomness, no iteration over an unordered collection).
fn find_dependency_cycle(
    task_ids: &BTreeSet<&str>,
    dependencies: &[(String, String)],
) -> Option<String> {
    let mut successors: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (from, to) in dependencies {
        successors
            .entry(from.as_str())
            .or_default()
            .push(to.as_str());
    }
    for edges in successors.values_mut() {
        edges.sort();
        edges.dedup();
    }

    const WHITE: u8 = 0; // unvisited
    const GRAY: u8 = 1; // on the current path
    const BLACK: u8 = 2; // fully explored

    let mut state: BTreeMap<&str, u8> = task_ids.iter().map(|id| (*id, WHITE)).collect();
    let mut path: Vec<&str> = Vec::new();

    fn visit<'a>(
        node: &'a str,
        successors: &BTreeMap<&'a str, Vec<&'a str>>,
        state: &mut BTreeMap<&'a str, u8>,
        path: &mut Vec<&'a str>,
    ) -> Option<String> {
        match state.get(node).copied() {
            Some(BLACK) => return None,
            Some(GRAY) => {
                // The node is already on the path: the path from the first
                // occurrence of the node, closed by the node itself, is the
                // cycle.
                let start = path.iter().position(|n| *n == node)?;
                let mut cycle = path[start..].to_vec();
                cycle.push(node);
                return Some(cycle.join(" -> "));
            }
            _ => {}
        }
        state.insert(node, GRAY);
        path.push(node);
        if let Some(nexts) = successors.get(node) {
            for next in nexts {
                if let Some(cycle) = visit(next, successors, state, path) {
                    return Some(cycle);
                }
            }
        }
        path.pop();
        state.insert(node, BLACK);
        None
    }

    for id in task_ids {
        if state.get(id) == Some(&WHITE) {
            if let Some(cycle) = visit(id, &successors, &mut state, &mut path) {
                return Some(cycle);
            }
        }
    }
    None
}
