//! The plan ledger port (T5, specs S6/S9): the memory boundary through which
//! a host records and reads [`Plan`] and [`PlanOutcome`] records.
//!
//! The port mirrors the `MemoryRepository` pattern (`rhizoma-domain` defines
//! the trait, an adapter implements it): [`PlanLedger`] is where a host plugs
//! storage. **This crate performs no file or network I/O** — the trait is the
//! seam, and [`InMemoryLedger`] is the deterministic in-memory adapter for
//! tests. Purity holds: no clock, no randomness, no I/O; every timestamp in a
//! recorded value arrives as data.
//!
//! **Validation runs before any write**, exactly like the plan model: a
//! refused plan or outcome never exists in the ledger and nothing changes.
//! The refusals are typed:
//! - [`PlanningError::DuplicateStepId`] (and the rest of the plan model's
//!   refusals) when [`PlanLedger::record_plan`] is handed an invalid plan;
//! - [`PlanningError::UnknownPlanId`] when an outcome references a plan the
//!   ledger has never recorded;
//! - [`PlanningError::InvalidOutcome`] when an outcome carries a non-finite
//!   or negative observed cost.
//!
//! **Reads are fallible** (T5b): every port method returns
//! [`PlanningResult`](crate::error::PlanningResult), so a host adapter over
//! real storage can propagate a transient storage failure
//! ([`PlanningError::StorageFailure`]) through the port instead of the
//! experience loop silently omitting weight adjustments.
//!
//! **One outcome per plan.** [`PlanLedger::record_outcome`] replaces any
//! earlier outcome for the same plan: the latest real result wins, and
//! re-recording a plan restarts its cycle (the old outcome belonged to the
//! previous execution).

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::error::{PlanningError, PlanningResult};
use crate::plan::{Plan, PlanId, PlanOutcome};

/// One recorded ledger entry: a plan and its optional real outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerEntry {
    /// The content-addressed id of the recorded plan.
    pub plan_id: PlanId,
    /// The recorded plan.
    pub plan: Plan,
    /// The recorded outcome, when the plan was executed and observed.
    pub outcome: Option<PlanOutcome>,
}

/// The plan ledger port: record and read `Plan` and `PlanOutcome` records
/// through the memory boundary.
///
/// The host implements this trait over its storage (a database, a file, a
/// remote service); the crate itself never performs the I/O. Every method
/// returns [`PlanningResult`](crate::error::PlanningResult): a read returns
/// `Option` — an absent record is not an error — but a storage failure is,
/// and the adapter propagates it as [`PlanningError::StorageFailure`]
/// instead of the caller silently missing records. Writes refuse loudly
/// with typed errors and change nothing when they refuse.
pub trait PlanLedger: Send + Sync {
    /// Records a plan. The plan is validated first (the full plan-model
    /// validation, so a directly built invalid plan is refused too); a
    /// refused plan never exists in the ledger.
    ///
    /// Re-recording a plan id restarts its cycle: any earlier outcome for
    /// that id is dropped, because it belonged to the previous execution.
    ///
    /// # Errors
    ///
    /// Returns the plan model's typed refusals ([`PlanningError::DuplicateStepId`],
    /// [`PlanningError::NonFiniteCost`], …) when the plan is invalid.
    fn record_plan(&self, plan: &Plan) -> PlanningResult<()>;

    /// Records the real outcome of a recorded plan. The outcome is validated
    /// first: its observed cost must be finite and not negative, and the plan
    /// must already be recorded.
    ///
    /// # Errors
    ///
    /// Returns [`PlanningError::UnknownPlanId`] when the plan was never
    /// recorded and [`PlanningError::InvalidOutcome`] when the observed cost
    /// is non-finite or negative. A refusal changes no state.
    fn record_outcome(&self, outcome: &PlanOutcome) -> PlanningResult<()>;

    /// Loads the current plan for `plan_id`, or `None` when absent.
    fn get_plan(&self, plan_id: &PlanId) -> PlanningResult<Option<Plan>>;

    /// Loads the current outcome for `plan_id`, or `None` when the plan has
    /// no recorded outcome (or is absent).
    fn get_outcome(&self, plan_id: &PlanId) -> PlanningResult<Option<PlanOutcome>>;

    /// Every recorded entry, deterministically ordered by plan id ascending.
    /// An empty history is not an error — it is an empty `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`PlanningError::StorageFailure`] when the adapter's storage
    /// fails (T5b): the failure propagates through the port instead of the
    /// caller silently omitting records from the experience loop.
    fn entries(&self) -> PlanningResult<Vec<LedgerEntry>>;
}

/// The deterministic in-memory ledger adapter for tests (T5).
///
/// A `BTreeMap` keyed by [`PlanId`] (which orders deterministically) behind a
/// mutex: no clock, no randomness, no I/O, and a stable iteration order for
/// [`PlanLedger::entries`].
#[derive(Debug, Default)]
pub struct InMemoryLedger {
    entries: Mutex<BTreeMap<PlanId, LedgerEntry>>,
}

impl InMemoryLedger {
    /// Builds an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Locks the backing map, recovering deterministically from a poisoned
    /// lock (the data is plain values; a panic in one test cannot corrupt
    /// another's view of the ledger).
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<PlanId, LedgerEntry>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl PlanLedger for InMemoryLedger {
    fn record_plan(&self, plan: &Plan) -> PlanningResult<()> {
        // Validation runs before any write, exactly like the plan model.
        plan.validate()?;
        let entry = LedgerEntry {
            plan_id: plan.plan_id.clone(),
            plan: plan.clone(),
            // Re-recording a plan restarts its cycle: the previous outcome,
            // if any, belonged to the previous execution.
            outcome: None,
        };
        self.lock().insert(entry.plan_id.clone(), entry);
        Ok(())
    }

    fn record_outcome(&self, outcome: &PlanOutcome) -> PlanningResult<()> {
        // The observed cost must be finite and not negative, mirroring the
        // plan cost rules: NaN and ±inf slip past ordering comparisons.
        if !outcome.observed_cost.is_finite() || outcome.observed_cost < 0.0 {
            return Err(PlanningError::InvalidOutcome {
                observed_cost: outcome.observed_cost,
            });
        }
        let mut entries = self.lock();
        let entry =
            entries
                .get_mut(&outcome.plan_id)
                .ok_or_else(|| PlanningError::UnknownPlanId {
                    plan: outcome.plan_id.as_str().to_string(),
                })?;
        entry.outcome = Some(outcome.clone());
        Ok(())
    }

    fn get_plan(&self, plan_id: &PlanId) -> PlanningResult<Option<Plan>> {
        Ok(self.lock().get(plan_id).map(|entry| entry.plan.clone()))
    }

    fn get_outcome(&self, plan_id: &PlanId) -> PlanningResult<Option<PlanOutcome>> {
        Ok(self
            .lock()
            .get(plan_id)
            .and_then(|entry| entry.outcome.clone()))
    }

    fn entries(&self) -> PlanningResult<Vec<LedgerEntry>> {
        Ok(self.lock().values().cloned().collect())
    }
}
