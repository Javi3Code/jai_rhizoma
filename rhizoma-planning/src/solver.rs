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
//! is data, passed through but not used by the deterministic floor.

use std::collections::{BTreeMap, BTreeSet};

use crate::bridge::PlanningProblem;
use crate::plan::{Plan, PlanStep};

/// One reported degradation: what the solver could not honour and why.
///
/// Mirrors the `Degradation` pattern in `rhizoma-ai`: a floor answer plus
/// what was degraded, never an error. The solver always returns a plan; the
/// degradation report explains what preferences were not honoured.
#[derive(Debug, Clone, PartialEq)]
pub struct Degradation {
    /// Why the degradation happened (closed reason string).
    pub reason: String,
    /// Human-readable detail.
    pub detail: String,
}

/// The solver capability: turns a planning problem into a plan.
///
/// The seed is passed as data, never read from a system source. The solver
/// always answers: it never errors and never panics on a valid problem.
/// When it cannot honour every preference, it returns its best plan plus a
/// degradation report.
pub trait Solver: Send + Sync {
    /// Solves the problem, returning a plan and an optional degradation report.
    fn solve(&self, problem: &PlanningProblem, seed: &str) -> (Plan, Option<Degradation>);
}

/// A deterministic greedy floor solver that always answers.
///
/// Maps tasks to steps, orders them by priority (respecting dependencies),
/// and respects the budget. If the budget is exceeded, it drops tasks and
/// reports degradation. The greedy order is fully deterministic: among ready
/// tasks, the highest-priority one is selected first, with id as tie-breaker.
pub struct GreedyFloor {
    budget: f64,
}

impl GreedyFloor {
    /// Creates a new greedy floor solver with the given budget.
    #[must_use]
    pub fn new(budget: f64) -> Self {
        Self { budget }
    }
}

impl Solver for GreedyFloor {
    fn solve(&self, problem: &PlanningProblem, _seed: &str) -> (Plan, Option<Degradation>) {
        // Map tasks to steps: weight becomes priority, default cost 1.0.
        let steps: Vec<PlanStep> = problem
            .tasks
            .iter()
            .map(|task| PlanStep {
                id: task.id.clone(),
                description: task.content.clone(),
                priority: (task.weight * 1000.0).max(0.0) as u32,
                cost: 1.0,
                depends_on: task.depends_on.clone(),
            })
            .collect();

        // Order steps: topological sort with priority-based selection.
        let ordered = order_steps(&steps);

        // Compute total cost and check budget.
        let total_cost: f64 = ordered.iter().map(|s| s.cost).sum();
        let mut degradation = None;
        let mut final_steps = ordered;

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
            degradation = Some(Degradation {
                reason: "budget_exceeded".to_string(),
                detail: format!(
                    "dropped {} task(s) to fit within budget {:.2}: {}",
                    dropped.len(),
                    self.budget,
                    dropped.join(", ")
                ),
            });
        }

        // Build plan: created_at from the problem's now timestamp (data, not clock).
        let created_at = format_timestamp(problem.now);
        let plan = Plan::new(created_at, self.budget, final_steps).expect(
            "greedy floor always produces a valid plan: unique ids, no cycles, budget = total cost",
        );

        (plan, degradation)
    }
}

/// Orders steps by priority (desc), respecting dependencies.
///
/// Deterministic: among ready tasks (all dependencies satisfied), the
/// highest-priority one is selected first, with id as tie-breaker. Uses
/// Kahn's algorithm with priority-based selection.
fn order_steps(steps: &[PlanStep]) -> Vec<PlanStep> {
    if steps.is_empty() {
        return Vec::new();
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

    // Find ready set (in-degree = 0).
    let mut ready: Vec<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(id, _)| id.clone())
        .collect();

    // Sort ready set by priority (desc), then by id (asc).
    sort_by_priority(&mut ready, &step_map);

    let mut result = Vec::new();
    let mut processed = BTreeSet::new();

    while !ready.is_empty() {
        // Pick the highest priority task.
        let task_id = ready.remove(0);

        if processed.contains(&task_id) {
            continue;
        }
        processed.insert(task_id.clone());

        // Add to result.
        if let Some(step) = step_map.get(&task_id) {
            result.push(step.clone());
        }

        // Update dependents' in-degrees.
        if let Some(deps) = dependents.get(&task_id) {
            for dep_id in deps {
                if let Some(deg) = in_degree.get_mut(dep_id) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.push(dep_id.clone());
                        sort_by_priority(&mut ready, &step_map);
                    }
                }
            }
        }
    }

    result
}

/// Sorts a vector of task ids by priority (desc), then by id (asc).
fn sort_by_priority(ids: &mut [String], step_map: &BTreeMap<String, PlanStep>) {
    ids.sort_by(|a, b| {
        let pa = step_map.get(a).map(|s| s.priority).unwrap_or(0);
        let pb = step_map.get(b).map(|s| s.priority).unwrap_or(0);
        pb.cmp(&pa).then_with(|| a.cmp(b))
    });
}

/// Formats a timestamp as a string for the plan's created_at field.
fn format_timestamp(ts: rhizoma_domain::time::Timestamp) -> String {
    format!("{}ms", ts.millis())
}
