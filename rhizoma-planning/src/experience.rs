//! The experience loop (T5, specs S6/S9): derive the signal that changes the
//! NEXT problem's constraints from the recorded history.
//!
//! S9's cycle is `… BEST SOLUTION / EXECUTION / REAL OUTCOME / RHIZOMA /
//! NUEVA EXPERIENCIA`: once a [`PlanOutcome`] is recorded through the
//! [`PlanLedger`](crate::ledger::PlanLedger) boundary, the memory surface
//! yields different weights the next time [`build_problem`](crate::bridge::build_problem)
//! runs over it. The solver never learns from its errors by magic — the
//! ledger supplies the memory that carries the experience into the next
//! problem.
//!
//! **The derivation is deterministic and pure.** [`experience_signals`] walks
//! the ledger's entries in plan-id order and produces one weight adjustment
//! per plan step id:
//!
//! - a **succeeded** outcome adds [`OUTCOME_ADJUSTMENT`] to every step the
//!   plan exercised — success raises the weight of the tasks it exercised;
//! - a **failed** outcome subtracts [`OUTCOME_ADJUSTMENT`] — failure lowers
//!   the weight of the tasks it exercised.
//!
//! The history read is fallible (T5b): a storage failure propagates as
//! [`PlanningError::StorageFailure`](crate::error::PlanningError::StorageFailure)
//! instead of the loop silently omitting weight adjustments — a host never
//! believes it has no experience when the ledger is merely unreadable.
//!
//! The adjustments are carried into the next problem through the bridge's
//! weight inputs: a host feeds them as
//! [`ImportanceInputs::with_feedback_boost`](rhizoma_intelligence::importance::ImportanceInputs::with_feedback_boost)
//! per task, and `build_problem` scores them with the injected
//! `ImportanceScorer` (the boost is clamped to `[-1, 1]` by the scorer). No
//! clock, no randomness, no I/O: the same ledger always yields the same
//! adjustments.

use std::collections::BTreeMap;

use crate::error::PlanningResult;
use crate::ledger::PlanLedger;

/// The weight adjustment one recorded outcome applies to each plan step:
/// `+0.25` when the plan succeeded, `-0.25` when it failed.
pub const OUTCOME_ADJUSTMENT: f64 = 0.25;

/// Derives the per-task weight adjustments from every recorded outcome.
///
/// Deterministic: the ledger's entries are walked in plan-id order and the
/// result is a `BTreeMap`, so the same ledger always yields the same map. A
/// step id exercised by several recorded plans accumulates the adjustments
/// (each clamped to `[-1, 1]` later, by the importance scorer). Plans without
/// a recorded outcome contribute nothing — experience only arrives once the
/// real result is recorded.
///
/// # Errors
///
/// Returns [`PlanningError::StorageFailure`](crate::error::PlanningError::StorageFailure)
/// when the ledger's history read fails (T5b): the storage failure
/// propagates through the port instead of the loop silently omitting weight
/// adjustments.
#[must_use = "the adjustments are the point of the loop; do not drop them"]
pub fn experience_signals(ledger: &dyn PlanLedger) -> PlanningResult<BTreeMap<String, f64>> {
    let mut adjustments: BTreeMap<String, f64> = BTreeMap::new();
    for entry in ledger.entries()? {
        let Some(outcome) = entry.outcome else {
            continue;
        };
        let delta = if outcome.succeeded {
            OUTCOME_ADJUSTMENT
        } else {
            -OUTCOME_ADJUSTMENT
        };
        for step in &entry.plan.steps {
            *adjustments.entry(step.id.clone()).or_insert(0.0) += delta;
        }
    }
    Ok(adjustments)
}
