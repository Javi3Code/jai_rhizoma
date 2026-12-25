//! The deterministic plan journal behind `apply` and `revert(plan_id)`.
//!
//! Every applied plan is journaled by its content-derived [`PlanId`]. The entry
//! records the created ids, the modified ids, the exact previous version of every
//! modified record ([`SupersededSnapshot`]) and the contradiction rows written —
//! so `revert` restores the previous versions instead of guessing, and a
//! partially applied plan is journaled as partial, never hidden.

use std::collections::BTreeMap;

use rhizoma_domain::{MemoryId, MemoryRecord, Scope, Timestamp};
use serde::{Deserialize, Serialize};

use crate::contradiction::ContradictionRecord;
use crate::error::{ConsolidationError, ConsolidationResult};
use crate::plan::PlanId;

/// What the plan did to a snapshotted record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalAction {
    /// The record absorbed another record (merge survivor).
    Merged,
    /// The record's validity window was closed (absorbed or superseded).
    Superseded,
}

/// The exact previous version of one modified record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupersededSnapshot {
    /// Record id.
    pub id: MemoryId,
    /// The exact version before the plan was applied.
    pub previous: MemoryRecord,
    /// What the plan did to it.
    pub action: JournalAction,
}

/// One journaled plan application.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppliedPlan {
    /// Content-derived plan id.
    pub plan_id: PlanId,
    /// Scope the plan ran on.
    pub scope: Scope,
    /// Injected instant the plan was applied at.
    pub applied_at: Timestamp,
    /// Records created by the plan.
    pub created: Vec<MemoryId>,
    /// Records updated in place by the plan (merge survivors).
    pub updated: Vec<MemoryId>,
    /// Records whose validity window was closed by the plan.
    pub superseded: Vec<MemoryId>,
    /// The exact previous version of every modified record, in write order.
    pub snapshots: Vec<SupersededSnapshot>,
    /// Contradiction rows recorded by the plan (both sources kept).
    pub contradictions: Vec<ContradictionRecord>,
    /// Whether the plan stopped part-way through.
    pub partial: bool,
    /// The failure that stopped a partial application, when it happened.
    pub failure: Option<String>,
    /// Injected instant the plan was reverted at, when it was.
    pub reverted_at: Option<Timestamp>,
}

/// In-memory plan journal keyed by [`PlanId`], ordered deterministically.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlanJournal {
    entries: BTreeMap<PlanId, AppliedPlan>,
}

impl PlanJournal {
    /// An empty journal.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Journals an applied plan; a duplicate plan id is refused loudly.
    pub fn record(&mut self, entry: AppliedPlan) -> ConsolidationResult<()> {
        if self.entries.contains_key(&entry.plan_id) {
            return Err(ConsolidationError::MalformedPlan(format!(
                "plan {} is already in the journal",
                entry.plan_id
            )));
        }
        self.entries.insert(entry.plan_id.clone(), entry);
        Ok(())
    }

    /// Looks up one plan by id.
    #[must_use]
    pub fn get(&self, plan_id: &PlanId) -> Option<&AppliedPlan> {
        self.entries.get(plan_id)
    }

    /// Overview of journaled plan ids in ascending order.
    pub fn plan_ids(&self) -> impl Iterator<Item = &PlanId> {
        self.entries.keys()
    }

    /// Number of journaled plans.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the journal is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Marks one plan reverted at `at`; a second revert is refused.
    pub fn mark_reverted(
        &mut self,
        plan_id: &PlanId,
        at: Timestamp,
    ) -> ConsolidationResult<()> {
        let entry = self.entries.get_mut(plan_id).ok_or_else(|| {
            ConsolidationError::PlanNotFound(plan_id.as_str().to_string())
        })?;
        if entry.reverted_at.is_some() {
            return Err(ConsolidationError::PlanAlreadyReverted(
                plan_id.as_str().to_string(),
            ));
        }
        entry.reverted_at = Some(at);
        Ok(())
    }
}
