//! The typed planning model (T2): `Plan`, `PlanStep`, the content-addressed
//! `PlanId` and the `PlanOutcome` record (S7, S9).
//!
//! A plan is an ordered set of agent-task steps carrying what S7 names —
//! dependencies between steps, priorities, costs and a budget. The dependency
//! edge lives **inside this crate** (S2): `PlanStep::depends_on` refers to step
//! ids within the same plan; `RelationKind` and `Intention` stay untouched.
//!
//! **Purity.** Timestamps are injected as data (`created_at` / `observed_at`
//! strings taken as arguments), never read from a system clock. No randomness,
//! no filesystem, no network: same input → same canonical bytes → same id.
//!
//! **Canonicalization (explicit, deterministic).** [`Plan::new`] orders the
//! steps by `(priority desc, id asc)` — higher priority first — and sorts and
//! deduplicates each step's `depends_on` list. No hash-order dependence exists
//! anywhere in the hashed form: the content digest is FNV-1a over the
//! canonical JSON of `(version, created_at, budget, steps)`, mirroring
//! `ConsolidationPlan`/`PlanId` in `rhizoma-consolidation`. Two independently
//! built equal plans therefore share one [`PlanId`], and any change to the
//! stored form (including a step reordering, since a plan is an ordered set)
//! fails [`Plan::verify_id`].
//!
//! **Validation runs before any write or acceptance** and is pure: it takes
//! the plan by reference, refuses with typed [`PlanningError`] values carrying
//! exact messages, and leaves nothing changed. The refusal order is fixed:
//! duplicate step id → non-finite cost → negative cost → unknown dependency →
//! dependency cycle → non-finite budget → budget overrun → unsupported
//! version → plan id mismatch. The last two apply to [`Plan::validate`] on a
//! directly built value: the version must be [`PLAN_VERSION`] and the stored
//! id must equal the recomputed content id.
//!
//! **Gate boundary.** Value construction ([`Plan::new`], [`PlanOutcome`]) and
//! pure validation are NOT gated; only the engine's action entry point
//! ([`crate::engine::PlanningEngine::run`]) refuses while the opt-in is off.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize};

use crate::error::{PlanningError, PlanningResult};

/// Schema version of [`Plan`].
pub const PLAN_VERSION: u32 = 1;

/// Deterministic identifier of a plan, derived from its content (S9).
///
/// Mirrors `PlanId` in `rhizoma-consolidation`: a 64-bit FNV-1a digest over
/// the canonical JSON of the plan content, formatted as `plan-<16 hex>`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct PlanId(String);

impl PlanId {
    /// Builds a validated plan id (non-blank, bounded, no control characters).
    pub fn new(raw: impl Into<String>) -> PlanningResult<Self> {
        let raw = raw.into();
        if raw.trim().is_empty() || raw.len() > 256 || raw.chars().any(char::is_control) {
            return Err(PlanningError::InvalidPlanId { raw });
        }
        Ok(Self(raw))
    }

    /// The raw id string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The fixed placeholder id of the floor's total fallback plan (T4b,
/// R3-002). It satisfies every [`PlanId`] rule (non-blank, at most 256
/// characters, no control characters), so it can never be refused and the
/// fallback constructor below stays total.
const FALLBACK_PLAN_ID: &str = "plan-0000000000000000";

impl PlanId {
    /// The fixed fallback id, constructed directly: the literal satisfies
    /// every [`PlanId::new`] rule, so this is total and never panics.
    fn fallback() -> Self {
        Self(FALLBACK_PLAN_ID.to_string())
    }
}

/// Deserialization enforces the same invariants as [`PlanId::new`]: a
/// serialized plan or outcome can never smuggle a blank, control-character or
/// overlong id past the constructor. The refusal is the typed
/// [`PlanningError::InvalidPlanId`] message, surfaced through serde.
impl<'de> Deserialize<'de> for PlanId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

impl std::fmt::Display for PlanId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// One agent-task step of a plan (S7): the work, its priority, its cost and
/// the in-plan dependency edge (S2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanStep {
    /// Unique step id within the plan.
    pub id: String,
    /// What the step does.
    pub description: String,
    /// Priority: a higher number means a more important step.
    pub priority: u32,
    /// The cost of the step; negative costs are refused.
    pub cost: f64,
    /// Ids of the steps this step depends on; the edge lives inside this
    /// crate only (S2) and refers to steps of the same plan.
    pub depends_on: Vec<String>,
}

/// A deterministic plan: an ordered set of steps plus a budget and a
/// content-derived identifier (S7, S9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Plan schema version ([`PLAN_VERSION`]).
    pub version: u32,
    /// Deterministic identifier derived from the content below.
    pub plan_id: PlanId,
    /// Injected instant the plan was proposed at: time is data, never a clock
    /// read.
    pub created_at: String,
    /// The budget the total step cost must not exceed.
    pub budget: f64,
    /// Ordered steps, canonically ordered by `(priority desc, id asc)`.
    pub steps: Vec<PlanStep>,
}

impl Plan {
    /// Builds a plan: canonicalizes the steps, validates, then computes the
    /// content-addressed id. A refused plan never exists — nothing is returned
    /// and nothing is changed.
    pub fn new(
        created_at: impl Into<String>,
        budget: f64,
        mut steps: Vec<PlanStep>,
    ) -> PlanningResult<Self> {
        canonicalize_steps(&mut steps);
        // Signed zero is canonicalized to one form before hashing, so
        // numerically equal plans (`-0.0` vs `0.0`) share one id.
        let budget = canonicalize_zero(budget);
        for step in &mut steps {
            step.cost = canonicalize_zero(step.cost);
        }
        let created_at = created_at.into();
        // Validation runs before acceptance.
        validate_content(&steps, budget)?;
        let plan_id = content_id(PLAN_VERSION, &created_at, budget, &steps)?;
        Ok(Self {
            version: PLAN_VERSION,
            plan_id,
            created_at,
            budget,
            steps,
        })
    }

    /// Pure validation: refuses before any write or acceptance and leaves
    /// nothing changed. The refusal order is fixed — duplicate step id,
    /// non-finite cost, negative cost, unknown dependency, dependency cycle,
    /// non-finite budget, budget overrun, unsupported version, plan id
    /// mismatch. On a directly built value the version must be
    /// [`PLAN_VERSION`] and the stored id must equal the id recomputed from
    /// the content.
    ///
    /// The returned `Result` is already `#[must_use]`; no separate attribute
    /// (clippy `double_must_use`).
    pub fn validate(&self) -> Result<(), PlanningError> {
        validate_content(&self.steps, self.budget)?;
        if self.version != PLAN_VERSION {
            return Err(PlanningError::UnsupportedVersion {
                version: self.version,
                expected: PLAN_VERSION,
            });
        }
        let recomputed = content_id(self.version, &self.created_at, self.budget, &self.steps)?;
        if recomputed != self.plan_id {
            return Err(PlanningError::PlanIdMismatch {
                stored: self.plan_id.as_str().to_string(),
                recomputed: recomputed.as_str().to_string(),
            });
        }
        Ok(())
    }

    /// Recomputes the content digest and compares it with `plan_id`.
    #[must_use]
    pub fn verify_id(&self) -> bool {
        content_id(self.version, &self.created_at, self.budget, &self.steps)
            .is_ok_and(|id| id == self.plan_id)
    }

    /// The summed step cost, in canonical (stored) order.
    #[must_use]
    pub fn total_cost(&self) -> f64 {
        self.steps.iter().map(|step| step.cost).sum()
    }

    /// The floor's total fallback plan (T4b, R3-002): the empty plan over a
    /// budget the caller has validated finite and non-negative.
    ///
    /// Total and never panicking: an empty step list passes every content
    /// check, and the content digest of empty content is a fixed, always
    /// valid [`PlanId`], so this constructor cannot be refused and cannot
    /// panic. It exists so the solver floor can answer totaly even if its
    /// own construction is ever refused; for a problem the bridge validated
    /// it is not a reachable state. The plan verifies against its own content
    /// whenever the content digest is computable (always, in practice).
    pub(crate) fn fallback_empty(created_at: &str, budget: f64) -> Self {
        let steps: Vec<PlanStep> = Vec::new();
        let plan_id = content_id(PLAN_VERSION, created_at, budget, &steps)
            .unwrap_or_else(|_| PlanId::fallback());
        Self {
            version: PLAN_VERSION,
            plan_id,
            created_at: created_at.to_string(),
            budget,
            steps,
        }
    }
}

/// The record of a real result for a plan (S9): which plan, what happened,
/// the observed cost, and the injected instant it was observed at. This is a
/// typed value only — no storage, no I/O; persistence is T5.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanOutcome {
    /// The plan this outcome records.
    pub plan_id: PlanId,
    /// What happened: `true` when the plan succeeded.
    pub succeeded: bool,
    /// The cost observed in the real execution.
    pub observed_cost: f64,
    /// The injected instant the outcome was observed at: time is data, never
    /// a clock read.
    pub observed_at: String,
}

/// Canonicalizes signed zero to the single form `0.0`: `-0.0 + 0.0` is `0.0`
/// in IEEE 754 and every other value is unchanged, so the hashed canonical
/// JSON never distinguishes `-0.0` from `0.0`.
fn canonicalize_zero(value: f64) -> f64 {
    value + 0.0
}

/// Orders the steps canonically — `(priority desc, id asc)` — and sorts and
/// deduplicates each step's dependency list, so the hashed form never depends
/// on input order.
fn canonicalize_steps(steps: &mut [PlanStep]) {
    steps.sort_by(|left, right| {
        right
            .priority
            .cmp(&left.priority)
            .then_with(|| left.id.cmp(&right.id))
    });
    for step in steps {
        step.depends_on.sort();
        step.depends_on.dedup();
    }
}

/// The pure validation body shared by [`Plan::validate`] and [`Plan::new`].
fn validate_content(steps: &[PlanStep], budget: f64) -> Result<(), PlanningError> {
    // 1. Duplicate step ids.
    let mut seen = BTreeSet::new();
    for step in steps {
        if !seen.insert(step.id.clone()) {
            return Err(PlanningError::DuplicateStepId {
                step: step.id.clone(),
            });
        }
    }

    // 2. Non-finite costs, then negative costs: NaN and ±inf slip past the
    // ordering comparison, so they are refused explicitly and first.
    for step in steps {
        if !step.cost.is_finite() {
            return Err(PlanningError::NonFiniteCost {
                step: step.id.clone(),
                cost: step.cost,
            });
        }
        if step.cost < 0.0 {
            return Err(PlanningError::NegativeCost {
                step: step.id.clone(),
                cost: step.cost,
            });
        }
    }

    // 3. Unknown step dependencies.
    let known: BTreeSet<&str> = steps.iter().map(|step| step.id.as_str()).collect();
    for step in steps {
        for dependency in &step.depends_on {
            if !known.contains(dependency.as_str()) {
                return Err(PlanningError::UnknownDependency {
                    step: step.id.clone(),
                    dependency: dependency.clone(),
                });
            }
        }
    }

    // 4. Dependency cycles (deterministic: visited in sorted id order).
    if let Some(cycle) = find_cycle(steps) {
        return Err(PlanningError::DependencyCycle { cycle });
    }

    // 5. Non-finite budget, then budget overrun: NaN and ±inf slip past the
    // ordering comparison, so they are refused explicitly and first.
    if !budget.is_finite() {
        return Err(PlanningError::NonFiniteBudget { budget });
    }
    let total_cost: f64 = steps.iter().map(|step| step.cost).sum();
    if total_cost > budget {
        return Err(PlanningError::BudgetExceeded { total_cost, budget });
    }

    Ok(())
}

/// Finds a dependency cycle deterministically: steps are visited in sorted id
/// order and each dependency list is sorted, so the reported cycle path is
/// the same for equal plans. The path is formatted as `a -> b -> a`.
fn find_cycle(steps: &[PlanStep]) -> Option<String> {
    let mut deps: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for step in steps {
        let mut children: Vec<&str> = step.depends_on.iter().map(String::as_str).collect();
        children.sort();
        deps.insert(step.id.as_str(), children);
    }

    let mut start_ids: Vec<&str> = deps.keys().copied().collect();
    start_ids.sort();

    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut on_path: BTreeSet<&str> = BTreeSet::new();
    let mut path: Vec<&str> = Vec::new();
    for start in start_ids {
        if let Some(cycle) = walk(start, &deps, &mut visited, &mut on_path, &mut path) {
            return Some(cycle);
        }
    }
    None
}

/// Depth-first walk over the dependency graph; returns the cycle path when a
/// back edge closes one.
fn walk<'a>(
    node: &'a str,
    deps: &BTreeMap<&'a str, Vec<&'a str>>,
    visited: &mut BTreeSet<&'a str>,
    on_path: &mut BTreeSet<&'a str>,
    path: &mut Vec<&'a str>,
) -> Option<String> {
    if on_path.contains(node) {
        let start = path.iter().position(|entry| *entry == node)?;
        let mut cycle: Vec<&str> = path[start..].to_vec();
        cycle.push(node);
        return Some(cycle.join(" -> "));
    }
    if !visited.insert(node) {
        return None;
    }
    on_path.insert(node);
    path.push(node);
    if let Some(children) = deps.get(node) {
        for child in children {
            if let Some(cycle) = walk(child, deps, visited, on_path, path) {
                return Some(cycle);
            }
        }
    }
    path.pop();
    on_path.remove(node);
    None
}

/// FNV-1a 64-bit digest: stable across processes and releases.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// The content digest: FNV-1a over the canonical JSON of the plan content
/// (the id itself is never part of the hashed form).
fn content_id(
    version: u32,
    created_at: &str,
    budget: f64,
    steps: &[PlanStep],
) -> PlanningResult<PlanId> {
    let canonical = serde_json::to_string(&(version, created_at, budget, steps))
        .map_err(|error| PlanningError::MalformedPlan(error.to_string()))?;
    PlanId::new(format!("plan-{:016x}", fnv1a64(canonical.as_bytes())))
}
