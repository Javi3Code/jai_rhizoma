//! The deterministic consolidation plan and its content-derived identifier.
//!
//! A plan carries the scope, the injected clock instant, the policy snapshot and
//! the ordered proposals. The plan id is a 64-bit FNV-1a digest over the canonical
//! JSON serialization of the plan content: same input → same bytes → same id, so
//! re-proposing over unchanged data produces a byte-identical plan and a tampered
//! plan fails `verify_id`. No randomness and no clock are read here.

use rhizoma_domain::{MemoryId, Scope, Timestamp};
use rhizoma_intelligence::RuleId;
use serde::{Deserialize, Serialize};

use crate::contradiction::{ContradictionRecord, TemporalClass};
use crate::error::{ConsolidationError, ConsolidationResult};
use crate::merge::MergeProposal;
use crate::patterns::PatternProposal;
use crate::policy::ConsolidationPolicy;
use crate::promotion::PromotionProposal;
use crate::summary::StructuredSummary;

/// Schema version of [`ConsolidationPlan`].
pub const PLAN_VERSION: u32 = 1;

/// Deterministic identifier of a consolidation plan.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlanId(String);

impl PlanId {
    /// Builds a validated plan id (non-blank, bounded, no control characters).
    pub fn new(raw: impl Into<String>) -> ConsolidationResult<Self> {
        let raw = raw.into();
        if raw.trim().is_empty() || raw.len() > 256 || raw.chars().any(char::is_control) {
            return Err(ConsolidationError::MalformedPlan(format!(
                "invalid plan id {raw:?}"
            )));
        }
        Ok(Self(raw))
    }

    /// Borrows the raw identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for PlanId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// One supersession proposal coming from the contradiction workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupersedeProposal {
    /// Record whose validity closes.
    pub earlier: MemoryId,
    /// Record that supersedes it.
    pub later: MemoryId,
    /// Recorded confidence in `[0, 1]`.
    pub confidence: f64,
    /// Lexical rule that fired.
    pub rule_id: RuleId,
    /// Bi-temporal reading that was composed with it.
    pub temporal_class: TemporalClass,
    /// Justification; required, never empty.
    pub justification: String,
}

/// One proposal of a consolidation plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Proposal {
    /// Fuse duplicate records into the survivor.
    Merge(MergeProposal),
    /// Derive one semantic record from a group of episodes.
    Promote(PromotionProposal),
    /// Record a contradiction row keeping both sources.
    Contradiction(ContradictionRecord),
    /// Close the earlier record's window (succession/correction).
    Supersede(SupersedeProposal),
    /// Record an extracted repeated pattern.
    Pattern(PatternProposal),
    /// Record a structured summary with explicit source links.
    Summary(StructuredSummary),
}

impl Proposal {
    /// Canonical category rank of the proposal.
    #[must_use]
    pub const fn rank(&self) -> u8 {
        match self {
            Self::Merge(_) => 0,
            Self::Promote(_) => 1,
            Self::Contradiction(_) => 2,
            Self::Supersede(_) => 3,
            Self::Pattern(_) => 4,
            Self::Summary(_) => 5,
        }
    }

    /// Whether applying the proposal writes to the repository.
    #[must_use]
    pub const fn is_write(&self) -> bool {
        matches!(self, Self::Merge(_) | Self::Promote(_) | Self::Supersede(_))
    }

    /// Deterministic total-order key within a category.
    #[must_use]
    pub fn key(&self) -> (String, String) {
        match self {
            Self::Merge(merge) => (merge.keep.to_string(), String::new()),
            Self::Promote(promotion) => (promotion.record.id.to_string(), String::new()),
            Self::Contradiction(record) => (record.case_id.clone(), String::new()),
            Self::Supersede(supersede) => {
                (supersede.earlier.to_string(), supersede.later.to_string())
            }
            Self::Pattern(pattern) => (pattern.topic.clone(), pattern.claim.clone()),
            Self::Summary(summary) => (summary.text.clone(), String::new()),
        }
    }
}

fn sort_proposals(proposals: &mut [Proposal]) {
    proposals.sort_by(|left, right| {
        left.rank()
            .cmp(&right.rank())
            .then_with(|| left.key().cmp(&right.key()))
    });
}

/// A deterministic consolidation plan: ordered proposals plus a content digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationPlan {
    /// Plan schema version ([`PLAN_VERSION`]).
    pub version: u32,
    /// Deterministic identifier derived from the content below.
    pub plan_id: PlanId,
    /// Scope the plan reads from and writes to.
    pub scope: Scope,
    /// Injected instant the plan was proposed at.
    pub created_at: Timestamp,
    /// Policy snapshot the plan was proposed under.
    pub policy: ConsolidationPolicy,
    /// Ordered proposals.
    pub proposals: Vec<Proposal>,
    /// Write proposals omitted by `max_writes_per_run`.
    pub omitted: usize,
}

impl ConsolidationPlan {
    /// Builds a plan, orders its proposals canonically and computes its id.
    pub fn new(
        scope: Scope,
        created_at: Timestamp,
        policy: ConsolidationPolicy,
        mut proposals: Vec<Proposal>,
        omitted: usize,
    ) -> ConsolidationResult<Self> {
        sort_proposals(&mut proposals);
        let plan_id = content_id(&scope, created_at, &policy, &proposals, omitted)?;
        Ok(Self {
            version: PLAN_VERSION,
            plan_id,
            scope,
            created_at,
            policy,
            proposals,
            omitted,
        })
    }

    /// Recomputes the content digest and compares it with `plan_id`.
    pub fn verify_id(&self) -> bool {
        content_id(
            &self.scope,
            self.created_at,
            &self.policy,
            &self.proposals,
            self.omitted,
        )
        .is_ok_and(|id| id == self.plan_id)
    }

    /// Number of write proposals (`merge`, `promote`, `supersede`).
    #[must_use]
    pub fn writes(&self) -> usize {
        self.proposals
            .iter()
            .filter(|proposal| proposal.is_write())
            .count()
    }

    /// The canonical JSON serialization of the plan (deterministic bytes).
    pub fn to_json(&self) -> ConsolidationResult<String> {
        serde_json::to_string(self)
            .map_err(|error| ConsolidationError::MalformedPlan(error.to_string()))
    }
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

fn content_id(
    scope: &Scope,
    created_at: Timestamp,
    policy: &ConsolidationPolicy,
    proposals: &[Proposal],
    omitted: usize,
) -> ConsolidationResult<PlanId> {
    let canonical = serde_json::to_string(&(
        PLAN_VERSION,
        scope,
        created_at,
        policy,
        proposals,
        omitted,
    ))
    .map_err(|error| ConsolidationError::MalformedPlan(error.to_string()))?;
    PlanId::new(format!("plan-{:016x}", fnv1a64(canonical.as_bytes())))
}

/// Truncates the write proposals of `proposals` to `max_writes` in canonical
/// order, returning the kept proposals and the number omitted.
#[must_use]
pub(crate) fn cap_writes(
    mut proposals: Vec<Proposal>,
    max_writes: usize,
) -> (Vec<Proposal>, usize) {
    sort_proposals(&mut proposals);
    let mut kept = Vec::new();
    let mut omitted = 0usize;
    let mut writes = 0usize;
    for proposal in proposals {
        if proposal.is_write() {
            if writes >= max_writes {
                omitted += 1;
                continue;
            }
            writes += 1;
        }
        kept.push(proposal);
    }
    (kept, omitted)
}
