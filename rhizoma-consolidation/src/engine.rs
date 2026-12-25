//! The write-side consolidation orchestrator (ADR §2.12).
//!
//! [`Consolidator`] composes the injected repository, the injected clock, the
//! policy and an optional injected AI completer over the pure algorithms of this
//! crate:
//!
//! * [`Consolidator::propose`] reads the scope's active records and builds a
//!   deterministic [`ConsolidationPlan`]: duplicate merges, episode→semantic
//!   promotions, contradiction rows, successions, patterns and structured
//!   summaries, capped by `max_writes_per_run`.
//! * [`Consolidator::apply`] checks every proposal before writing it, records
//!   every write in the plan journal with the exact previous version, keeps
//!   contradictions non-destructive (invalidate, never delete) and reports a
//!   partial application instead of hiding it.
//! * [`Consolidator::revert`] restores every modified record to its exact
//!   previous version from the journal and closes created records (never
//!   deleting them).
//! * [`Consolidator::detect_contradictions`] runs the contradiction workflow
//!   read-only.
//!
//! **Single flight per scope.** One run at a time per scope is enforced by an
//! explicit in-process lock ([`Consolidator::lock_scope`]); a second concurrent
//! run on the same scope is refused with [`ConsolidationError::ScopeLocked`].
//! **Determinism.** No randomness, no wall-clock reads: every instant comes from
//! the injected [`Clock`] and identical input yields a byte-identical plan.
//! **Observability.** An optional injected [`Observer`] receives counts and ids
//! only — never record content.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use rhizoma_ai::Completer;
use rhizoma_domain::{
    AgentId, Clock, MemoryId, MemoryRecord, MemoryRepository, MemoryStatus, RecordQuery, Scope,
    ScopeAction, Timestamp,
};
use rhizoma_observability::{Event, Level, Observer};
use serde::{Deserialize, Serialize};

use crate::contradiction::{ContradictionCase, Verdict, detect_claims};
use crate::error::{
    ConsolidationError, ConsolidationResult, REASON_BELOW_CONFIDENCE_FLOOR, REASON_BELOW_SUPPORT,
    REASON_BELOW_THRESHOLD, REASON_MISSING_EVIDENCE, REASON_MISSING_JUSTIFICATION,
    REASON_MISSING_RECORD, REASON_RECORD_ALREADY_TOUCHED, REASON_RECORD_CLOSED,
    REASON_RECORD_EXISTS, REASON_SELF_SUPERSEDE,
};
use crate::journal::{AppliedPlan, JournalAction, PlanJournal, SupersededSnapshot};
use crate::merge::{fuse_records, propose_merges};
use crate::patterns::{PatternProposal, extract_patterns};
use crate::plan::{
    ConsolidationPlan, PLAN_VERSION, PlanId, Proposal, SupersedeProposal, cap_writes,
};
use crate::policy::ConsolidationPolicy;
use crate::promotion::derive_gists;
use crate::relation::cluster_related;
use crate::summary::{StructuredSummary, summarize_with};

/// The acting principal of a consolidation operation.
pub trait Principal {
    /// The agent identity the operation is attributed to.
    fn agent(&self) -> &AgentId;
}

/// A plain [`AgentId`]-carrying principal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentPrincipal {
    agent: AgentId,
}

impl AgentPrincipal {
    /// Wraps an agent identity.
    #[must_use]
    pub fn new(agent: AgentId) -> Self {
        Self { agent }
    }
}

impl Principal for AgentPrincipal {
    fn agent(&self) -> &AgentId {
        &self.agent
    }
}

/// One refused proposal: the subject (a plan-internal key) and the closed reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposalRefusal {
    /// Subject of the refusal (record id, case id or plan key — never content).
    pub subject: String,
    /// Closed refusal reason.
    pub reason: String,
}

/// Counts of one [`ConsolidationReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ConsolidationCounts {
    /// Records created (`promote`).
    pub created: usize,
    /// Records updated in place (`merge` survivor).
    pub updated: usize,
    /// Records whose validity window was closed.
    pub superseded: usize,
    /// Contradiction rows recorded.
    pub contradictions: usize,
    /// Patterns recorded.
    pub patterns: usize,
    /// Structured summaries recorded.
    pub summaries: usize,
    /// Proposals refused.
    pub refused: usize,
}

/// What one `apply` (or `revert`) call decided, with counts and references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationReport {
    /// Plan the report belongs to.
    pub plan_id: PlanId,
    /// Scope the plan ran on.
    pub scope: Scope,
    /// Injected instant of the run.
    pub applied_at: Timestamp,
    /// Records created by the plan.
    pub created: Vec<MemoryId>,
    /// Records updated in place by the plan.
    pub updated: Vec<MemoryId>,
    /// Records whose validity window was closed.
    pub superseded: Vec<MemoryId>,
    /// Case ids of the contradiction rows recorded.
    pub contradictions: Vec<String>,
    /// Patterns recorded.
    pub patterns: Vec<PatternProposal>,
    /// Structured summaries recorded.
    pub summaries: Vec<StructuredSummary>,
    /// Proposals refused with their closed reason.
    pub refused: Vec<ProposalRefusal>,
    /// Sources whose content was not preserved by a merge (must stay `0`).
    pub important_info_lost: usize,
    /// Whether the plan stopped part-way through.
    pub partial: bool,
    /// The failure that stopped a partial application.
    pub failure: Option<String>,
    /// Whether this report describes a revert.
    pub reverted: bool,
}

impl ConsolidationReport {
    /// Counts of every category in this report.
    #[must_use]
    pub fn counts(&self) -> ConsolidationCounts {
        ConsolidationCounts {
            created: self.created.len(),
            updated: self.updated.len(),
            superseded: self.superseded.len(),
            contradictions: self.contradictions.len(),
            patterns: self.patterns.len(),
            summaries: self.summaries.len(),
            refused: self.refused.len(),
        }
    }
}

fn scope_key(scope: &Scope) -> String {
    format!("{scope:?}")
}

/// Per-scope single-flight lock: one run at a time per scope.
#[derive(Debug, Default)]
struct ScopeLocks {
    held: Mutex<BTreeSet<String>>,
}

impl ScopeLocks {
    fn try_acquire(&self, scope: &Scope) -> ConsolidationResult<ScopeGuard<'_>> {
        let key = scope_key(scope);
        let mut held = self
            .held
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if held.contains(&key) {
            return Err(ConsolidationError::ScopeLocked(key));
        }
        held.insert(key.clone());
        Ok(ScopeGuard { locks: self, key })
    }
}

/// RAII guard of the per-scope single-flight lock.
pub struct ScopeGuard<'a> {
    locks: &'a ScopeLocks,
    key: String,
}

impl Drop for ScopeGuard<'_> {
    fn drop(&mut self) {
        let mut held = self
            .locks
            .held
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        held.remove(&self.key);
    }
}

/// The write-side consolidation orchestrator.
pub struct Consolidator<'a> {
    repository: &'a dyn MemoryRepository,
    clock: &'a dyn Clock,
    policy: ConsolidationPolicy,
    completer: Option<&'a dyn Completer>,
    observer: Option<&'a dyn Observer>,
    journal: Mutex<PlanJournal>,
    locks: ScopeLocks,
}

enum Step {
    Applied,
    Refused(&'static str),
}

impl std::fmt::Debug for Consolidator<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Consolidator")
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl<'a> Consolidator<'a> {
    /// Composes the orchestrator over the injected repository, clock and policy.
    /// The policy is validated here; a malformed policy is refused loudly.
    pub fn new(
        repository: &'a dyn MemoryRepository,
        clock: &'a dyn Clock,
        policy: ConsolidationPolicy,
    ) -> ConsolidationResult<Self> {
        policy.validate()?;
        Ok(Self {
            repository,
            clock,
            policy,
            completer: None,
            observer: None,
            journal: Mutex::new(PlanJournal::new()),
            locks: ScopeLocks::default(),
        })
    }

    /// Installs an optional injected completer for summary phrasing (off by
    /// default; disabled unless the caller injects one).
    #[must_use]
    pub fn with_completer(mut self, completer: &'a dyn Completer) -> Self {
        self.completer = Some(completer);
        self
    }

    /// Installs an optional injected observer receiving counts and ids only.
    #[must_use]
    pub fn with_observer(mut self, observer: &'a dyn Observer) -> Self {
        self.observer = Some(observer);
        self
    }

    /// The policy this orchestrator runs under.
    #[must_use]
    pub fn policy(&self) -> &ConsolidationPolicy {
        &self.policy
    }

    /// A snapshot of the plan journal.
    #[must_use]
    pub fn journal(&self) -> PlanJournal {
        self.journal
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    /// Acquires the per-scope single-flight lock explicitly; the lock is released
    /// when the returned guard drops.
    pub fn lock_scope(&self, scope: &Scope) -> ConsolidationResult<ScopeGuard<'_>> {
        self.locks.try_acquire(scope)
    }

    fn authorize(scope: &Scope, agent: &AgentId, action: ScopeAction) -> ConsolidationResult<()> {
        scope
            .authorize(agent, action)
            .map_err(|_| ConsolidationError::ScopeDenied {
                agent: agent.to_string(),
                action: action.as_str(),
            })
    }

    fn scope_records(
        &self,
        scope: &Scope,
        agent: &AgentId,
    ) -> ConsolidationResult<Vec<MemoryRecord>> {
        let query = RecordQuery {
            agent: Some(agent.clone()),
            ..RecordQuery::default()
        };
        let listed = self
            .repository
            .list(&query)
            .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
        let mut records: Vec<MemoryRecord> = listed
            .into_iter()
            .filter(|record| record.status == MemoryStatus::Active && record.scope == *scope)
            .collect();
        records.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));
        Ok(records)
    }

    fn observe(&self, now: Timestamp, message: &str, fields: BTreeMap<String, String>) {
        if let Some(observer) = self.observer {
            let event = Event::new(
                Level::Info,
                "rhizoma_consolidation",
                message,
                fields,
                u64::try_from(now.millis()).unwrap_or(0),
            );
            observer.record(&event);
        }
    }

    /// Proposes a deterministic plan for `scope`: related clusters, duplicate
    /// merges, episode→semantic promotions, contradiction rows, successions,
    /// patterns and structured summaries with explicit source links.
    pub fn propose(
        &self,
        scope: &Scope,
        principal: &dyn Principal,
    ) -> ConsolidationResult<ConsolidationPlan> {
        if !self.policy.enabled {
            return Err(ConsolidationError::Disabled);
        }
        self.policy.validate()?;
        let agent = principal.agent();
        Self::authorize(scope, agent, ScopeAction::Read)?;
        let _guard = self.locks.try_acquire(scope)?;
        let now = self.clock.now();
        let records = self.scope_records(scope, agent)?;

        let mut proposals: Vec<Proposal> = Vec::new();
        for merge in propose_merges(&records, &self.policy)? {
            proposals.push(Proposal::Merge(merge));
        }
        for promotion in derive_gists(&records, &self.policy)? {
            proposals.push(Proposal::Promote(promotion));
        }
        for case in detect_claims(&records, &self.policy, now)? {
            if !case.binding {
                continue;
            }
            match case.record.verdict {
                Verdict::Contradiction => proposals.push(Proposal::Contradiction(case.record)),
                Verdict::Succession => {
                    let record = &case.record;
                    proposals.push(Proposal::Supersede(SupersedeProposal {
                        earlier: record.earlier.id.clone(),
                        later: record.later.id.clone(),
                        confidence: record.confidence,
                        rule_id: record.rule_id,
                        temporal_class: record.temporal_class,
                        justification: record.justification.clone(),
                    }));
                }
                Verdict::Consistent | Verdict::Unknown => {}
            }
        }
        for pattern in extract_patterns(&records, &self.policy)? {
            proposals.push(Proposal::Pattern(pattern));
        }
        for cluster in cluster_related(&records, &self.policy)? {
            let members: Vec<MemoryRecord> = records
                .iter()
                .filter(|record| cluster.members.contains(&record.id))
                .cloned()
                .collect();
            let summary = summarize_with(&members, scope, &self.policy, now, self.completer)?;
            proposals.push(Proposal::Summary(summary));
        }

        let (kept, omitted) = cap_writes(proposals, self.policy.max_writes_per_run);
        let plan = ConsolidationPlan::new(scope.clone(), now, self.policy.clone(), kept, omitted)?;

        let mut fields = BTreeMap::new();
        fields.insert("plan_id".to_string(), plan.plan_id.to_string());
        fields.insert("proposals".to_string(), plan.proposals.len().to_string());
        fields.insert("omitted".to_string(), plan.omitted.to_string());
        self.observe(now, "consolidation plan proposed", fields);
        Ok(plan)
    }

    /// Applies a plan under the principal's scope: every proposal is validated
    /// before it writes, refusals are recorded without touching the store, and a
    /// write failure stops with a partial report instead of hiding it.
    pub fn apply(
        &self,
        plan: &ConsolidationPlan,
        principal: &dyn Principal,
    ) -> ConsolidationResult<ConsolidationReport> {
        if plan.version != PLAN_VERSION {
            return Err(ConsolidationError::MalformedPlan(format!(
                "unsupported plan version {}, expected {PLAN_VERSION}",
                plan.version
            )));
        }
        if !plan.verify_id() {
            return Err(ConsolidationError::MalformedPlan(
                "plan id does not match its content".to_string(),
            ));
        }
        if !plan.policy.enabled {
            return Err(ConsolidationError::Disabled);
        }
        plan.policy.validate()?;
        let agent = principal.agent();
        Self::authorize(&plan.scope, agent, ScopeAction::Write)?;
        let _guard = self.locks.try_acquire(&plan.scope)?;
        let now = self.clock.now();

        let mut report = ConsolidationReport {
            plan_id: plan.plan_id.clone(),
            scope: plan.scope.clone(),
            applied_at: now,
            created: Vec::new(),
            updated: Vec::new(),
            superseded: Vec::new(),
            contradictions: Vec::new(),
            patterns: Vec::new(),
            summaries: Vec::new(),
            refused: Vec::new(),
            important_info_lost: 0,
            partial: false,
            failure: None,
            reverted: false,
        };
        let mut entry = AppliedPlan {
            plan_id: plan.plan_id.clone(),
            scope: plan.scope.clone(),
            applied_at: now,
            created: Vec::new(),
            updated: Vec::new(),
            superseded: Vec::new(),
            snapshots: Vec::new(),
            contradictions: Vec::new(),
            partial: false,
            failure: None,
            reverted_at: None,
        };
        let mut touched: BTreeSet<MemoryId> = BTreeSet::new();

        for proposal in &plan.proposals {
            let subject = proposal_subject(proposal);
            match self.apply_one(
                proposal,
                plan,
                agent,
                now,
                &mut report,
                &mut entry,
                &mut touched,
            ) {
                Ok(Step::Applied) => {}
                Ok(Step::Refused(reason)) => report.refused.push(ProposalRefusal {
                    subject,
                    reason: reason.to_string(),
                }),
                Err(error) => {
                    report.partial = true;
                    report.failure = Some(error.to_string());
                    break;
                }
            }
        }

        entry.partial = report.partial;
        entry.failure = report.failure.clone();
        self.journal
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .record(entry)?;

        let mut fields = BTreeMap::new();
        fields.insert("plan_id".to_string(), report.plan_id.to_string());
        fields.insert("created".to_string(), report.created.len().to_string());
        fields.insert("updated".to_string(), report.updated.len().to_string());
        fields.insert(
            "superseded".to_string(),
            report.superseded.len().to_string(),
        );
        fields.insert("refused".to_string(), report.refused.len().to_string());
        fields.insert("partial".to_string(), report.partial.to_string());
        self.observe(now, "consolidation plan applied", fields);
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_one(
        &self,
        proposal: &Proposal,
        plan: &ConsolidationPlan,
        agent: &AgentId,
        now: Timestamp,
        report: &mut ConsolidationReport,
        entry: &mut AppliedPlan,
        touched: &mut BTreeSet<MemoryId>,
    ) -> ConsolidationResult<Step> {
        let require_evidence = plan.policy.require_evidence;
        match proposal {
            Proposal::Pattern(pattern) => {
                report.patterns.push(pattern.clone());
                Ok(Step::Applied)
            }
            Proposal::Summary(summary) => {
                report.summaries.push(summary.clone());
                Ok(Step::Applied)
            }
            Proposal::Contradiction(record) => {
                if record.confidence < plan.policy.contradiction.confidence_floor {
                    return Ok(Step::Refused(REASON_BELOW_CONFIDENCE_FLOOR));
                }
                if require_evidence && record.justification.trim().is_empty() {
                    return Ok(Step::Refused(REASON_MISSING_JUSTIFICATION));
                }
                for side in [&record.earlier.id, &record.later.id] {
                    let existing = self
                        .repository
                        .get(side)
                        .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                    if existing.is_none() {
                        return Ok(Step::Refused(REASON_MISSING_RECORD));
                    }
                }
                report.contradictions.push(record.case_id.clone());
                entry.contradictions.push(record.clone());
                Ok(Step::Applied)
            }
            Proposal::Merge(merge) => {
                if require_evidence
                    && (merge.absorbed.is_empty() || merge.evidence.signals.is_empty())
                {
                    return Ok(Step::Refused(REASON_MISSING_EVIDENCE));
                }
                if !merge.evidence.similarity.is_finite()
                    || merge.evidence.similarity < merge.evidence.threshold
                    || merge.evidence.similarity < plan.policy.similarity_threshold
                {
                    return Ok(Step::Refused(REASON_BELOW_THRESHOLD));
                }
                if touched.contains(&merge.keep)
                    || merge.absorbed.iter().any(|id| touched.contains(id))
                {
                    return Ok(Step::Refused(REASON_RECORD_ALREADY_TOUCHED));
                }
                let Some(keep) = self.load_record(&merge.keep)? else {
                    return Ok(Step::Refused(REASON_MISSING_RECORD));
                };
                if keep.status != MemoryStatus::Active {
                    return Ok(Step::Refused(REASON_RECORD_CLOSED));
                }
                let mut absorbed_records = Vec::with_capacity(merge.absorbed.len());
                for absorbed_id in &merge.absorbed {
                    let Some(record) = self.load_record(absorbed_id)? else {
                        return Ok(Step::Refused(REASON_MISSING_RECORD));
                    };
                    if record.status != MemoryStatus::Active {
                        return Ok(Step::Refused(REASON_RECORD_CLOSED));
                    }
                    absorbed_records.push(record);
                }
                let absorbed_refs: Vec<&MemoryRecord> = absorbed_records.iter().collect();
                let mut fused = fuse_records(&keep, &absorbed_refs, &merge.evidence, agent, now)?;
                fused.updated_at = now;
                fused.bi_temporal.record_time = now;
                fused.validate()?;
                for record in &absorbed_records {
                    if !fused.content.contains(record.content.trim()) {
                        report.important_info_lost += 1;
                    }
                }
                self.repository
                    .put(&fused)
                    .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                entry.snapshots.push(SupersededSnapshot {
                    id: keep.id.clone(),
                    previous: keep.clone(),
                    action: JournalAction::Merged,
                });
                entry.updated.push(keep.id.clone());
                report.updated.push(keep.id.clone());
                touched.insert(keep.id.clone());
                for record in absorbed_records {
                    let closing = self.close_record(&record, now)?;
                    self.repository
                        .put(&closing)
                        .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                    entry.snapshots.push(SupersededSnapshot {
                        id: record.id.clone(),
                        previous: record.clone(),
                        action: JournalAction::Merged,
                    });
                    entry.superseded.push(record.id.clone());
                    touched.insert(record.id.clone());
                    report.superseded.push(record.id);
                }
                Ok(Step::Applied)
            }
            Proposal::Promote(promotion) => {
                if require_evidence && promotion.sources.is_empty() {
                    return Ok(Step::Refused(REASON_MISSING_EVIDENCE));
                }
                if require_evidence && promotion.evidence.support < plan.policy.min_cluster {
                    return Ok(Step::Refused(REASON_BELOW_SUPPORT));
                }
                if touched.contains(&promotion.record.id) {
                    return Ok(Step::Refused(REASON_RECORD_ALREADY_TOUCHED));
                }
                let existing = self
                    .repository
                    .get(&promotion.record.id)
                    .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                if existing.is_some() {
                    return Ok(Step::Refused(REASON_RECORD_EXISTS));
                }
                let mut record = promotion.record.clone();
                record.updated_at = now.max(record.updated_at);
                record.bi_temporal.record_time = now;
                record.validate()?;
                self.repository
                    .put(&record)
                    .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                entry.created.push(record.id.clone());
                report.created.push(record.id.clone());
                touched.insert(record.id);
                Ok(Step::Applied)
            }
            Proposal::Supersede(supersede) => {
                if supersede.justification.trim().is_empty() {
                    return Ok(Step::Refused(REASON_MISSING_JUSTIFICATION));
                }
                if !supersede.confidence.is_finite()
                    || supersede.confidence < plan.policy.contradiction.confidence_floor
                {
                    return Ok(Step::Refused(REASON_BELOW_CONFIDENCE_FLOOR));
                }
                if supersede.earlier == supersede.later {
                    return Ok(Step::Refused(REASON_SELF_SUPERSEDE));
                }
                if touched.contains(&supersede.earlier) {
                    return Ok(Step::Refused(REASON_RECORD_ALREADY_TOUCHED));
                }
                let Some(earlier) = self.load_record(&supersede.earlier)? else {
                    return Ok(Step::Refused(REASON_MISSING_RECORD));
                };
                if earlier.status != MemoryStatus::Active {
                    return Ok(Step::Refused(REASON_RECORD_CLOSED));
                }
                let later = self
                    .repository
                    .get(&supersede.later)
                    .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                if later.is_none() {
                    return Ok(Step::Refused(REASON_MISSING_RECORD));
                }
                let closing = self.close_record(&earlier, now)?;
                self.repository
                    .put(&closing)
                    .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
                entry.snapshots.push(SupersededSnapshot {
                    id: earlier.id.clone(),
                    previous: earlier.clone(),
                    action: JournalAction::Superseded,
                });
                entry.superseded.push(earlier.id.clone());
                report.superseded.push(earlier.id.clone());
                touched.insert(earlier.id);
                Ok(Step::Applied)
            }
        }
    }

    fn load_record(&self, id: &MemoryId) -> ConsolidationResult<Option<MemoryRecord>> {
        self.repository
            .get(id)
            .map_err(|error| ConsolidationError::Repository(error.to_string()))
    }

    fn close_record(
        &self,
        record: &MemoryRecord,
        at: Timestamp,
    ) -> ConsolidationResult<MemoryRecord> {
        let mut closing = record.with_invalidation(at)?;
        closing.bi_temporal.record_time = at;
        if at > closing.updated_at {
            closing.updated_at = at;
        }
        closing.validate()?;
        Ok(closing)
    }

    /// Reverts a journaled plan: restores every modified record to its exact
    /// previous version and closes the records the plan created (never deleting
    /// anything).
    pub fn revert(
        &self,
        plan_id: &PlanId,
        principal: &dyn Principal,
    ) -> ConsolidationResult<ConsolidationReport> {
        let entry = {
            let journal = self
                .journal
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            journal
                .get(plan_id)
                .cloned()
                .ok_or_else(|| ConsolidationError::PlanNotFound(plan_id.as_str().to_string()))?
        };
        if entry.reverted_at.is_some() {
            return Err(ConsolidationError::PlanAlreadyReverted(
                plan_id.as_str().to_string(),
            ));
        }
        let agent = principal.agent();
        Self::authorize(&entry.scope, agent, ScopeAction::Write)?;
        let _guard = self.locks.try_acquire(&entry.scope)?;
        let now = self.clock.now();

        let mut report = ConsolidationReport {
            plan_id: plan_id.clone(),
            scope: entry.scope.clone(),
            applied_at: now,
            created: Vec::new(),
            updated: Vec::new(),
            superseded: Vec::new(),
            contradictions: Vec::new(),
            patterns: Vec::new(),
            summaries: Vec::new(),
            refused: Vec::new(),
            important_info_lost: 0,
            partial: false,
            failure: None,
            reverted: true,
        };

        for created_id in &entry.created {
            let Some(current) = self
                .repository
                .get(created_id)
                .map_err(|error| ConsolidationError::Repository(error.to_string()))?
            else {
                continue;
            };
            if current.status != MemoryStatus::Active {
                continue;
            }
            let closing = self.close_record(&current, now)?;
            self.repository
                .put(&closing)
                .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
            report.superseded.push(created_id.clone());
        }
        for snapshot in entry.snapshots.iter().rev() {
            let mut restored = snapshot.previous.clone();
            restored.bi_temporal.record_time = now;
            if now > restored.updated_at {
                restored.updated_at = now;
            }
            restored.validate()?;
            self.repository
                .put(&restored)
                .map_err(|error| ConsolidationError::Repository(error.to_string()))?;
            report.updated.push(snapshot.id.clone());
        }
        self.journal
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .mark_reverted(plan_id, now)?;

        let mut fields = BTreeMap::new();
        fields.insert("plan_id".to_string(), plan_id.to_string());
        fields.insert("restored".to_string(), report.updated.len().to_string());
        fields.insert("withdrawn".to_string(), report.superseded.len().to_string());
        self.observe(now, "consolidation plan reverted", fields);
        Ok(report)
    }

    /// Runs the contradiction workflow read-only over the scope's active records.
    pub fn detect_contradictions(
        &self,
        scope: &Scope,
        principal: &dyn Principal,
    ) -> ConsolidationResult<Vec<ContradictionCase>> {
        self.policy.validate()?;
        let agent = principal.agent();
        Self::authorize(scope, agent, ScopeAction::Read)?;
        let _guard = self.locks.try_acquire(scope)?;
        let now = self.clock.now();
        let records = self.scope_records(scope, agent)?;
        detect_claims(&records, &self.policy, now)
    }
}

fn proposal_subject(proposal: &Proposal) -> String {
    match proposal {
        Proposal::Merge(merge) => merge.keep.to_string(),
        Proposal::Promote(promotion) => promotion.record.id.to_string(),
        Proposal::Contradiction(record) => record.case_id.clone(),
        Proposal::Supersede(supersede) => {
            format!("{}->{}", supersede.earlier, supersede.later)
        }
        Proposal::Pattern(pattern) => pattern.topic.clone(),
        Proposal::Summary(summary) => summary
            .sources
            .first()
            .map(|id| id.to_string())
            .unwrap_or_else(|| "summary".to_string()),
    }
}
