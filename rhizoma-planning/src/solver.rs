//! The solver seam (T4, specs S6/S8): a `Solver` trait and a deterministic
//! greedy floor that always answers.
//!
//! The solver turns a [`PlanningProblem`] into a [`Plan`]. The seed is passed
//! as data, never read from a system source. The solver always answers: it
//! never errors and never panics on a valid problem. When it cannot honour
//! every preference, it returns its best plan plus a degradation report,
//! mirroring the `Degradation` pattern in `rhizoma-ai` (a floor answer plus
//! what was degraded, never an error).
//!
//! **Purity.** No clock, no randomness, no I/O. The greedy order is fully
//! deterministic: no HashMap iteration order, no system randomness. The seed
//! is data passed through the [`Solver`] trait for solvers that use it; the
//! deterministic floor never reads it and is **seed-independent**: the same
//! problem always yields the same plan, whatever the seed (pinned by tests).
//!
//! **Never silently drop work (T4b, R3-001).** Every task the floor leaves
//! out of the plan is reported: tasks in a dependency cycle, tasks depending
//! on a task id absent from the problem and duplicate task occurrences are
//! named in the degradation report with their cause, never omitted quietly.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use crate::bridge::PlanningProblem;
use crate::error::{PlanningError, PlanningResult};
use crate::plan::{Plan, PlanStep};

/// The weight→priority scale of the greedy floor (T4b, R2-002).
///
/// The bridge scores every task's importance weight into `[0.0, 1.0]`; the
/// floor turns that weight into the step priority with
/// `weight * WEIGHT_TO_PRIORITY_SCALE`, truncated to `u32`. A fully
/// important task (weight 1.0) therefore reaches priority 1000, and the
/// priority ordering of ready tasks — which task the floor selects first —
/// is driven by the weights the memory signals scored. The scale is a fixed,
/// named contract: changing it changes every plan the floor produces.
pub const WEIGHT_TO_PRIORITY_SCALE: f64 = 1000.0;

/// The fixed cost the greedy floor assigns to every step (T4b, R2-002).
///
/// The floor does not model per-task costs: each planned step costs
/// `STEP_COST`, so the budget is counted in steps — a budget of `B` fits
/// `floor(B / STEP_COST)` steps and everything past that is dropped and
/// reported as a budget degradation.
pub const STEP_COST: f64 = 1.0;

/// The closed reason vocabulary of a reported degradation (T4b, R2-003).
///
/// A degradation always names one of these closed reasons — the free-text
/// `detail` carries the specifics (which tasks, what cost). Mirrors the
/// closed [`rhizoma_domain::DegradedReason`] vocabulary the `rhizoma-ai`
/// floor reports, so a degradation reason is a typed value, never an
/// unconstrained string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DegradationReason {
    /// The total step cost exceeded the budget: tasks were dropped to fit.
    BudgetExceeded,
    /// Tasks could not be ordered — a dependency cycle or a dependency id
    /// absent from the problem — and were omitted from the plan.
    UnorderableTasks,
    /// A task id repeated in the problem: only the first occurrence is
    /// planned, and the duplicate is reported.
    DuplicateTaskId,
    /// The floor's own plan construction was refused. Defensive: excluded
    /// for problems the bridge validated by the constructor's budget check,
    /// the mapping's id deduplication and the topological ordering.
    PlanRefused,
}

/// One reported degradation: what the solver could not honour and why.
///
/// Mirrors the `Degradation` pattern in `rhizoma-ai`: a floor answer plus
/// what was degraded, never an error. The solver always returns a plan; the
/// degradation report explains what preferences were not honoured. The
/// `reason` is a closed [`DegradationReason`] (T4b, R2-003) and the
/// `detail` joins every cause the floor found, so no omission is ever
/// silent even when several causes coexist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Degradation {
    /// The closed reason the degradation names.
    pub reason: DegradationReason,
    /// Human-readable detail.
    pub detail: String,
}

/// The solver capability: turns a planning problem into a plan.
///
/// The seed is passed as data, never read from a system source; solvers that
/// do not use it (like the deterministic floor, which is seed-independent)
/// simply ignore it. The solver always answers: it never errors and never
/// panics on a valid problem. When it cannot honour every preference, it
/// returns its best plan plus a degradation report.
pub trait Solver: Send + Sync {
    /// Solves the problem, returning a plan and an optional degradation report.
    fn solve(&self, problem: &PlanningProblem, seed: &str) -> (Plan, Option<Degradation>);
}

/// A deterministic greedy floor solver that always answers.
///
/// Maps tasks to steps on the named scale ([`WEIGHT_TO_PRIORITY_SCALE`],
/// [`STEP_COST`]), orders them by priority (respecting dependencies), and
/// respects the budget. If the budget is exceeded, it drops tasks and
/// reports degradation. Tasks it could not order — a dependency cycle or a
/// dependency on an absent task id — and duplicate task occurrences are
/// reported too: the floor never silently drops work. The greedy order is
/// fully deterministic: among ready tasks, the highest-priority one is
/// selected first, with id as tie-breaker (the explicit `ReadyTask` selection
/// invariant).
///
/// **Seed-independent.** The floor never reads the seed: the same problem
/// always yields the same plan, whatever the seed passed to [`Solver::solve`].
/// The seed exists for future stochastic solver arms outside this floor.
#[derive(Debug)]
pub struct GreedyFloor {
    budget: f64,
}

impl GreedyFloor {
    /// Creates a new greedy floor solver over the given budget.
    ///
    /// # Errors
    ///
    /// Refuses a non-finite budget (NaN, +inf or -inf) with
    /// [`PlanningError::NonFiniteBudget`] and a negative budget with
    /// [`PlanningError::NegativeBudget`], before any plan exists: a NaN
    /// budget silently skips the enforcement (`total_cost > NaN` is false)
    /// and a negative budget overruns every plan, so both would otherwise
    /// reach the plan construction as a refusal (T4b, R3-002). A zero
    /// budget is valid: it drops every task and reports
    /// [`DegradationReason::BudgetExceeded`].
    pub fn new(budget: f64) -> PlanningResult<Self> {
        if !budget.is_finite() {
            return Err(PlanningError::NonFiniteBudget { budget });
        }
        if budget < 0.0 {
            return Err(PlanningError::NegativeBudget { budget });
        }
        Ok(Self { budget })
    }
}

impl Solver for GreedyFloor {
    fn solve(&self, problem: &PlanningProblem, _seed: &str) -> (Plan, Option<Degradation>) {
        // Map tasks to steps on the named scale: the task's importance weight
        // becomes its priority (`WEIGHT_TO_PRIORITY_SCALE`) and every step
        // carries the fixed unit cost (`STEP_COST`). Task ids are unique by
        // the bridge's contract; a directly built problem can repeat one, so
        // the mapping keeps the first occurrence and reports every dropped
        // duplicate instead of silently dropping work (T4b, R3-001).
        let mut seen_ids = BTreeSet::new();
        let mut duplicates: Vec<String> = Vec::new();
        let mut steps: Vec<PlanStep> = Vec::new();
        for task in &problem.tasks {
            if !seen_ids.insert(task.id.clone()) {
                duplicates.push(task.id.clone());
                continue;
            }
            steps.push(PlanStep {
                id: task.id.clone(),
                description: task.content.clone(),
                priority: (task.weight * WEIGHT_TO_PRIORITY_SCALE).max(0.0) as u32,
                cost: STEP_COST,
                depends_on: task.depends_on.clone(),
            });
        }

        // Order steps: topological selection with the explicit ready-set
        // invariant, reporting every task that could not be ordered (T4b,
        // R3-001): a task in a dependency cycle or depending on an absent
        // task id is never silently dropped.
        let (ordered, unorderable) = order_steps(&steps);

        // Budget accounting in unit costs: drop tasks until the kept prefix
        // fits, preserving order (the dropped tail is reported below).
        let mut segments: Vec<(DegradationReason, String)> = Vec::new();
        let mut final_steps = ordered;

        if !unorderable.is_empty() {
            let listed: Vec<String> = unorderable
                .iter()
                .map(|task| match &task.cause {
                    UnorderableCause::AbsentDependency(dep) => {
                        format!("{} (depends on absent '{}')", task.id, dep)
                    }
                    UnorderableCause::DependencyCycle => {
                        format!("{} (dependency cycle)", task.id)
                    }
                    UnorderableCause::UnorderableDependency(dep) => {
                        format!("{} (depends on unorderable '{}')", task.id, dep)
                    }
                })
                .collect();
            segments.push((
                DegradationReason::UnorderableTasks,
                format!(
                    "omitted {} task(s) that could not be ordered: {}",
                    listed.len(),
                    listed.join(", ")
                ),
            ));
        }

        if !duplicates.is_empty() {
            segments.push((
                DegradationReason::DuplicateTaskId,
                format!(
                    "omitted {} duplicate task occurrence(s): {}",
                    duplicates.len(),
                    duplicates.join(", ")
                ),
            ));
        }

        let total_cost: f64 = final_steps.iter().map(|s| s.cost).sum();
        if total_cost > self.budget {
            // Drop tasks until within budget, preserving order.
            let mut dropped = Vec::new();
            let mut kept = Vec::new();
            let mut current_cost = 0.0;
            for step in final_steps {
                let cost = step.cost;
                if current_cost + cost <= self.budget {
                    kept.push(step);
                    current_cost += cost;
                } else {
                    dropped.push(step.id);
                }
            }
            final_steps = kept;
            segments.push((
                DegradationReason::BudgetExceeded,
                format!(
                    "dropped {} task(s) to fit within budget {:.2}: {}",
                    dropped.len(),
                    self.budget,
                    dropped.join(", ")
                ),
            ));
        }

        // One reported degradation: the first segment in fixed order —
        // structural defects first, budget last — carries the reason; the
        // detail joins every segment so no omission is ever silent (T4b,
        // R3-001).
        let mut degradation = segments.first().map(|(reason, _)| Degradation {
            reason: *reason,
            detail: segments
                .iter()
                .map(|(_, detail)| detail.as_str())
                .collect::<Vec<_>>()
                .join("; "),
        });

        // Build plan: created_at from the problem's now timestamp (data, not
        // clock). Construction cannot be refused for a problem the bridge
        // validated — the budget is finite and non-negative, task ids are
        // unique after the deduplication above, kept steps depend only on
        // kept steps (topological order, and the kept budget prefix contains
        // every dependency of its members) and the kept prefix fits the
        // budget — so the refusal branch below is a defensive floor response,
        // never a panic path (T4b, R3-002).
        let created_at = format_timestamp(problem.now);
        let plan = match Plan::new(created_at.as_str(), self.budget, final_steps) {
            Ok(plan) => plan,
            Err(error) => {
                let refusal = format!("plan construction refused: {error}");
                degradation = match degradation {
                    Some(mut reported) => {
                        reported.detail.push_str("; ");
                        reported.detail.push_str(&refusal);
                        Some(reported)
                    }
                    None => Some(Degradation {
                        reason: DegradationReason::PlanRefused,
                        detail: refusal,
                    }),
                };
                Plan::fallback_empty(&created_at, self.budget)
            }
        };

        (plan, degradation)
    }
}

/// A task in the ready-set selection heap.
///
/// **Selection invariant (explicit, T4b R2-007).** Among the ready tasks —
/// every dependency already ordered — the floor always selects the one with
/// the highest priority; ties break by the smallest id. The heap maintains
/// that invariant at O(log n) per push and pop, so the ready set never needs
/// a repeated full sort and the selection sequence is identical to sorting
/// the ready set at every step.
struct ReadyTask {
    /// The task id.
    id: String,
    /// The step priority the task maps to.
    priority: u32,
}

// The heap order implements the selection invariant: "greater" means
// "selected first" — higher priority first, then the smaller id.
impl Ord for ReadyTask {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for ReadyTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ReadyTask {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.id == other.id
    }
}

impl Eq for ReadyTask {}

/// A task that could not be ordered, with the cause found for it.
struct Unorderable {
    /// The task id.
    id: String,
    /// Why the task could not be ordered.
    cause: UnorderableCause,
}

/// The closed set of causes that keep a task out of the ordered plan.
enum UnorderableCause {
    /// A dependency id is absent from the problem.
    AbsentDependency(String),
    /// The task can reach itself through present dependencies: a cycle.
    DependencyCycle,
    /// A present dependency could not be ordered either (the chain leads
    /// into a cycle or an absent id further down; every task of the chain is
    /// reported, so the whole omission is visible).
    UnorderableDependency(String),
}

/// Orders steps by priority (desc), respecting dependencies, and reports
/// every task that could not be ordered (T4b, R3-001).
///
/// Deterministic: among ready tasks (all dependencies satisfied), the
/// highest-priority one is selected first, with id as tie-breaker — the
/// [`ReadyTask`] heap invariant. Tasks the selection never reaches (a cycle,
/// a dependency on an absent id) are reported in input order with their
/// cause, never silently dropped.
fn order_steps(steps: &[PlanStep]) -> (Vec<PlanStep>, Vec<Unorderable>) {
    if steps.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Build dependency graph: in-degree and dependents.
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut step_map: BTreeMap<String, PlanStep> = BTreeMap::new();

    for step in steps {
        step_map.insert(step.id.clone(), step.clone());
        in_degree.insert(step.id.clone(), step.depends_on.len());
        for dep in &step.depends_on {
            dependents
                .entry(dep.clone())
                .or_default()
                .push(step.id.clone());
        }
    }

    // Ready set as a selection heap: the heap top is always the task the
    // invariant selects (highest priority, smallest id on ties).
    let mut ready: BinaryHeap<ReadyTask> = BinaryHeap::new();
    for (id, degree) in &in_degree {
        if *degree == 0 {
            let priority = step_map.get(id).map(|s| s.priority).unwrap_or(0);
            ready.push(ReadyTask {
                id: id.clone(),
                priority,
            });
        }
    }

    let mut result = Vec::new();
    let mut processed = BTreeSet::new();

    while let Some(task) = ready.pop() {
        // A directly built problem can repeat a dependency id, pushing a task
        // more than once; the guard keeps the selection sequence identical to
        // the sorted ready-set loop this heap replaces (R2-007).
        if !processed.insert(task.id.clone()) {
            continue;
        }

        // Add to result.
        if let Some(step) = step_map.get(&task.id) {
            result.push(step.clone());
        }

        // Update dependents' in-degrees.
        if let Some(deps) = dependents.get(&task.id) {
            for dep_id in deps {
                if let Some(deg) = in_degree.get_mut(dep_id) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        let priority = step_map.get(dep_id).map(|s| s.priority).unwrap_or(0);
                        ready.push(ReadyTask {
                            id: dep_id.clone(),
                            priority,
                        });
                    }
                }
            }
        }
    }

    // Tasks the selection never reached: in a cycle or behind one, or
    // depending on an absent id. Reported in input order, never silently
    // dropped (T4b, R3-001).
    let unorderable: Vec<Unorderable> = steps
        .iter()
        .filter(|step| !processed.contains(&step.id))
        .map(|step| Unorderable {
            id: step.id.clone(),
            cause: classify_unorderable(step, &step_map, &processed),
        })
        .collect();

    (result, unorderable)
}

/// Finds the cause that keeps a task out of the ordered plan,
/// deterministically: dependency ids are examined sorted and deduplicated.
fn classify_unorderable(
    step: &PlanStep,
    step_map: &BTreeMap<String, PlanStep>,
    processed: &BTreeSet<String>,
) -> UnorderableCause {
    let deps = sorted_deps(step);

    // 1. A dependency id absent from the problem.
    for dep in &deps {
        if !step_map.contains_key(*dep) {
            return UnorderableCause::AbsentDependency((*dep).to_string());
        }
    }

    // 2. The task can reach itself through present dependencies: a cycle.
    for dep in &deps {
        if reaches(dep, step.id.as_str(), step_map, &mut BTreeSet::new()) {
            return UnorderableCause::DependencyCycle;
        }
    }

    // 3. A present dependency could not be ordered either: the chain leads
    //    into a cycle or an absent id further down; name the first such
    //    dependency so the whole chain stays visible in the report.
    for dep in &deps {
        if !processed.contains(*dep) {
            return UnorderableCause::UnorderableDependency((*dep).to_string());
        }
    }

    // Unreachable: an unorderable task always has an absent or unorderable
    // dependency. Reported as a cycle to keep the classifier total.
    UnorderableCause::DependencyCycle
}

/// The dependency ids of a step, sorted and deduplicated: the deterministic
/// examination order shared by the classifiers.
fn sorted_deps(step: &PlanStep) -> Vec<&str> {
    let mut deps: Vec<&str> = step.depends_on.iter().map(String::as_str).collect();
    deps.sort();
    deps.dedup();
    deps
}

/// Whether `node` can reach `target` through present dependency edges
/// (depth-first; each dependency list is examined sorted and deduplicated,
/// so the answer is deterministic).
fn reaches<'a>(
    node: &'a str,
    target: &str,
    step_map: &'a BTreeMap<String, PlanStep>,
    visited: &mut BTreeSet<&'a str>,
) -> bool {
    if node == target {
        return true;
    }
    if !visited.insert(node) {
        return false;
    }
    if let Some(step) = step_map.get(node) {
        let mut deps: Vec<&str> = step.depends_on.iter().map(String::as_str).collect();
        deps.sort();
        deps.dedup();
        for dep in deps {
            if step_map.contains_key(dep) && reaches(dep, target, step_map, visited) {
                return true;
            }
        }
    }
    false
}

/// Formats a timestamp as a string for the plan's created_at field.
fn format_timestamp(ts: rhizoma_domain::time::Timestamp) -> String {
    format!("{}ms", ts.millis())
}
