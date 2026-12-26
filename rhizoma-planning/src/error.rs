//! Typed errors and the closed refusal vocabulary of the planning engine.
//!
//! Every refusal carries an exact, reportable message (ADR-015: `thiserror`,
//! no panics on library paths, no error carries record content).

use thiserror::Error;

/// Errors returned by the planning engine.
///
/// `PartialEq` but not `Eq`: refusals carrying `f64` costs compare by the
/// float equality `PartialEq` provides.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PlanningError {
    /// The engine is opt-in: an explicit `enabled` approval is required.
    #[error(
        "planning is not enabled: the planning engine is opt-in and inert by \
         default; approve the opt-in with PlanningConfig::enabled_default() \
         or PlanningConfig::with_enabled(true)"
    )]
    Disabled,

    /// Two plan steps share the same id: step ids must be unique.
    #[error("duplicate plan step id '{step}': step ids must be unique")]
    DuplicateStepId {
        /// The repeated step id.
        step: String,
    },

    /// A plan step carries a non-finite cost (NaN, +inf or -inf): the
    /// ordering comparisons cannot refuse these, so they are refused here.
    #[error("plan step '{step}' carries non-finite cost {cost}: costs must be finite")]
    NonFiniteCost {
        /// The offending step id.
        step: String,
        /// The non-finite cost observed.
        cost: f64,
    },

    /// A plan step carries a negative cost.
    #[error("plan step '{step}' carries negative cost {cost}: costs must not be negative")]
    NegativeCost {
        /// The offending step id.
        step: String,
        /// The negative cost observed.
        cost: f64,
    },

    /// A plan step depends on a step that does not exist in the plan.
    #[error("plan step '{step}' depends on unknown step '{dependency}'")]
    UnknownDependency {
        /// The dependent step id.
        step: String,
        /// The missing dependency id.
        dependency: String,
    },

    /// The plan dependency graph contains a cycle.
    #[error("plan step dependency cycle: {cycle}")]
    DependencyCycle {
        /// The cycle path, formatted as `a -> b -> a`.
        cycle: String,
    },

    /// The plan budget is non-finite (NaN, +inf or -inf): the ordering
    /// comparison `total_cost > budget` cannot refuse these.
    #[error("plan budget {budget} is not finite: budgets must be finite")]
    NonFiniteBudget {
        /// The non-finite budget observed.
        budget: f64,
    },

    /// The budget is negative: every plan would overrun it, so it is
    /// refused at construction (the solver floor validates its budget in
    /// [`crate::solver::GreedyFloor::new`]) instead of reaching the plan
    /// validation as a refusal.
    #[error("plan budget {budget} is negative: budgets must not be negative")]
    NegativeBudget {
        /// The negative budget observed.
        budget: f64,
    },

    /// The total step cost exceeds the plan budget.
    #[error("plan cost {total_cost} exceeds budget {budget}")]
    BudgetExceeded {
        /// The summed step cost.
        total_cost: f64,
        /// The plan budget.
        budget: f64,
    },

    /// A plan id raw string is invalid.
    #[error(
        "invalid plan id '{raw}': ids must be non-blank, at most 256 characters, \
         and free of control characters"
    )]
    InvalidPlanId {
        /// The rejected raw id.
        raw: String,
    },

    /// The plan carries a version other than the supported [`crate::PLAN_VERSION`].
    #[error("unsupported plan version {version}: expected {expected}")]
    UnsupportedVersion {
        /// The version found on the plan.
        version: u32,
        /// The supported version.
        expected: u32,
    },

    /// The stored plan id does not match the id recomputed from the content.
    #[error("plan id mismatch: stored '{stored}' but content recomputes to '{recomputed}'")]
    PlanIdMismatch {
        /// The id stored on the plan.
        stored: String,
        /// The id recomputed from the content.
        recomputed: String,
    },

    /// Two candidate tasks share the same id: task ids must be unique.
    #[error("duplicate task id '{task}': task ids must be unique")]
    DuplicateTaskId {
        /// The repeated task id.
        task: String,
    },

    /// An ordering edge makes a candidate task precede itself: a task
    /// cannot depend on itself.
    #[error(
        "ordering edge makes task '{task}' precede itself: a task cannot \
         depend on itself"
    )]
    OrderingSelfEdge {
        /// The task the edge names as both of its endpoints.
        task: String,
    },

    /// The candidate-task dependency graph contains a cycle: following the
    /// `Precedes` edges returns to a task already on the path.
    #[error("ordering dependency cycle: {cycle}")]
    OrderingDependencyCycle {
        /// The cycle path, formatted as `a -> b -> a`.
        cycle: String,
    },

    /// The planning time window is malformed: its start is after its end.
    #[error("time window is malformed: start {start} is after end {end}")]
    InvalidTimeWindow {
        /// The window start in Unix milliseconds.
        start: i64,
        /// The window end in Unix milliseconds.
        end: i64,
    },

    /// The plan could not be serialized to canonical JSON.
    #[error("malformed plan: {0}")]
    MalformedPlan(String),

    /// An outcome references a plan the ledger has never recorded: a plan
    /// must be recorded before its outcome (T5 ledger refusals).
    #[error(
        "plan '{plan}' is not recorded in the ledger: record the plan before \
         its outcome"
    )]
    UnknownPlanId {
        /// The plan id the outcome references.
        plan: String,
    },

    /// A plan outcome carries an invalid observed cost: observed costs must
    /// be finite and not negative, mirroring the plan cost rules.
    #[error(
        "plan outcome carries invalid observed cost {observed_cost}: observed \
         costs must be finite and not negative"
    )]
    InvalidOutcome {
        /// The invalid observed cost.
        observed_cost: f64,
    },

    /// The ledger's storage failed while reading recorded history (T5b):
    /// a host adapter over real storage propagates the failure through the
    /// port instead of the experience loop silently omitting records.
    #[error("ledger storage failed while reading recorded history: {reason}")]
    StorageFailure {
        /// The storage failure reported by the adapter.
        reason: String,
    },
}

/// Convenience result alias used across the crate.
pub type PlanningResult<T> = Result<T, PlanningError>;
