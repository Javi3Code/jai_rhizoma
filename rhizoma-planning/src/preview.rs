//! The opt-in memory→plan preview (T4): a gated, pure, deterministic preview
//! of a caller-authorized, single-scope pending slice.
//!
//! [`preview_plan`] builds a [`crate::PlanningProblem`] through [`build_problem`],
//! solves it with the [`GreedyFloor`] and presents a dependency-first ordered
//! list of step ids — no execution, no store, no clock. A stored [`crate::Plan`]
//! sorts by `(priority desc, id asc)`, NOT by dependency, so the preview
//! derives its own order with the floor's ready-set invariant (among ready
//! steps the highest priority wins, ties break by the smallest id) in
//! `O((n + e) log n)`.
//!
//! **The contract.** The caller authorizes the slice; scope equality is NOT
//! authorization. Validation fails closed — a non-pending task, a task
//! outside the slice's single non-blank scope and a `Precedes` prerequisite
//! that is unknown, missing or out of the authorized set are all refused,
//! never planned around — and runs before the budget is applied, so a cycle
//! is refused even when the budget would have dropped the cyclic tasks.
//! Omissions and the closed [`DegradationReason`] are reported honestly;
//! intention content never leaks (ids and counts only).

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::time::{TimeRange, Timestamp};
use rhizoma_intelligence::feedback::FeedbackModel;
use rhizoma_intelligence::importance::ImportanceScorer;
use rhizoma_memory::prospective::Intention;
use thiserror::Error;

use crate::bridge::{MemorySurface, OrderingEdge, build_problem};
use crate::config::PlanningConfig;
use crate::error::PlanningError;
use crate::plan::PlanStep;
use crate::solver::{DegradationReason, GreedyFloor, Solver};

/// One preview request: the injected time surfaces, the caller-authorized
/// pending slice, its `Precedes` ordering edges and the budget.
#[derive(Debug, Clone)]
pub struct PreviewRequest<'a> {
    /// The injected reference instant; never read from a clock.
    pub now: Timestamp,
    /// The event-time window the plan is scheduled in.
    pub window: TimeRange,
    /// The caller-authorized pending intentions (a single non-blank scope).
    pub intentions: &'a [Intention],
    /// The ordering edges; only `Precedes` imposes a dependency.
    pub ordering: &'a [OrderingEdge],
    /// The budget the total step cost must not exceed.
    pub budget: f64,
}

/// The preview result: a dependency-first ordered list of step ids, the
/// omitted count and the closed degradation reason. Content never leaks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanPreview {
    /// Step ids in dependency-first order (ready-set priority, id tie-break).
    pub steps: Vec<String>,
    /// Tasks the floor left out of the plan, honestly counted.
    pub omitted: usize,
    /// The closed reason the floor reported, when it could not honour
    /// everything; `None` when the whole slice fit.
    pub degradation: Option<DegradationReason>,
}

/// The typed refusals of the preview entry point.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PreviewError {
    /// A planning-layer refusal: the opt-in gate, bridge validation or budget.
    #[error(transparent)]
    Planning(#[from] PlanningError),

    /// A task in the slice is not pending: history is never planned around.
    #[error("preview requires a pending slice: task '{task}' is not pending")]
    NotPending {
        /// The offending task id.
        task: String,
    },

    /// A task does not carry the slice's single non-blank scope.
    #[error(
        "preview requires a single scope: task '{task}' does not carry the \
         slice's non-blank scope"
    )]
    ScopeMismatch {
        /// The offending task id.
        task: String,
    },

    /// A `Precedes` prerequisite is not an authorized candidate task.
    #[error(
        "task '{task}' has prerequisite '{prerequisite}' outside the \
         authorized pending slice"
    )]
    UnknownPrerequisite {
        /// The task the edge names as coming second.
        task: String,
        /// The prerequisite the edge names as coming first.
        prerequisite: String,
    },
}

/// Previews a caller-authorized, single-scope pending slice.
///
/// The opt-in gate runs FIRST — [`PlanningConfig::require_enabled`] refuses
/// before any input inspection, so a disabled engine refuses even invalid
/// input. Validation then fails closed before the budget is applied, and the
/// floor reports omissions and degradation honestly.
///
/// # Errors
///
/// [`PreviewError::Planning`] for the gate ([`PlanningError::Disabled`]),
/// bridge validation (cycles, self-edges, duplicate ids, malformed window)
/// and budget refusals; [`PreviewError::NotPending`],
/// [`PreviewError::ScopeMismatch`] and [`PreviewError::UnknownPrerequisite`]
/// for the slice contract.
pub fn preview_plan(
    config: &PlanningConfig,
    request: &PreviewRequest<'_>,
) -> Result<PlanPreview, PreviewError> {
    // 1. The gate first, before any input inspection.
    config.require_enabled()?;

    // 2. The slice contract: every task pending, one non-blank scope.
    let mut scope: Option<&str> = None;
    let mut ids: BTreeSet<&str> = BTreeSet::new();
    for intention in request.intentions {
        if !intention.status().is_pending() {
            return Err(PreviewError::NotPending {
                task: intention.id().to_string(),
            });
        }
        ids.insert(intention.id());
        let scope_ok = match (scope, intention.scope()) {
            (None, Some(s)) if !s.trim().is_empty() => {
                scope = Some(s);
                true
            }
            (Some(expected), Some(s)) if s == expected => true,
            _ => false,
        };
        if !scope_ok {
            return Err(PreviewError::ScopeMismatch {
                task: intention.id().to_string(),
            });
        }
    }

    // 3. `Precedes` prerequisites must be authorized candidates: fail closed
    // on unknown, missing and out-of-scope endpoints, never plan around them.
    for edge in request.ordering {
        if !edge.is_ordering() {
            continue;
        }
        if !ids.contains(edge.from.as_str()) || !ids.contains(edge.to.as_str()) {
            return Err(PreviewError::UnknownPrerequisite {
                task: edge.to.clone(),
                prerequisite: edge.from.clone(),
            });
        }
    }

    // 4. Build the validated problem (cycles, self-edges, duplicates, window)
    // with neutral weight signals: the preview adds no scoring of its own.
    let scorer = ImportanceScorer::neutral();
    let feedback = FeedbackModel::neutral();
    let signals = BTreeMap::new();
    let problem = build_problem(&MemorySurface {
        intentions: request.intentions,
        window: request.window,
        ordering: request.ordering,
        now: request.now,
        scorer: &scorer,
        feedback: &feedback,
        signals: &signals,
    })?;

    // 5. The budget is validated only after the slice and the ordering are
    // sound: a cycle is refused even when the budget would hide it.
    let floor = GreedyFloor::new(request.budget)?;
    let (plan, degradation) = floor.solve(&problem, "preview");

    // 6. A stored plan sorts by priority, not dependency: derive the separate
    // dependency-first order and report omissions and degradation honestly.
    let steps = dependency_first_order(&plan.steps)?;
    let omitted = problem.tasks.len().saturating_sub(steps.len());
    Ok(PlanPreview {
        steps,
        omitted,
        degradation: degradation.map(|d| d.reason),
    })
}

/// Kahn's algorithm over a validated plan. Plan::new already sorted steps by
/// descending priority then ascending id, so the first ready index wins.
fn dependency_first_order(steps: &[PlanStep]) -> Result<Vec<String>, PreviewError> {
    let mut remaining = Vec::with_capacity(steps.len());
    let mut dependents: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut ready = BTreeSet::new();
    for (index, step) in steps.iter().enumerate() {
        remaining.push(step.depends_on.len());
        if step.depends_on.is_empty() {
            ready.insert(index);
        }
        for dependency in &step.depends_on {
            dependents.entry(dependency).or_default().push(index);
        }
    }

    let mut order = Vec::with_capacity(steps.len());
    while let Some(index) = ready.pop_first() {
        let id = &steps[index].id;
        order.push(id.clone());
        for &next in dependents.get(id.as_str()).into_iter().flatten() {
            remaining[next] -= 1;
            if remaining[next] == 0 {
                ready.insert(next);
            }
        }
    }
    if order.len() != steps.len() {
        let blocked: Vec<_> = steps
            .iter()
            .zip(remaining)
            .filter(|(_, count)| *count != 0)
            .map(|(step, _)| step.id.as_str())
            .collect();
        return Err(PlanningError::DependencyCycle {
            cycle: blocked.join(" -> "),
        }
        .into());
    }
    Ok(order)
}
