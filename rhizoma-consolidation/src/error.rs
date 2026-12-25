//! Typed errors of the consolidation crate (ADR-015: `thiserror`, no panics on
//! library paths, no error carries record content).

use rhizoma_domain::DomainError;
use thiserror::Error;

/// Closed refusal reasons carried by [`ConsolidationError::ProposalRefused`] and
/// by [`crate::ProposalRefusal::reason`].
pub const REASON_BELOW_THRESHOLD: &str = "below_threshold";
/// The proposal carried no evidence while the policy requires evidence.
pub const REASON_MISSING_EVIDENCE: &str = "missing_evidence";
/// A referenced record does not exist in the repository.
pub const REASON_MISSING_RECORD: &str = "missing_record";
/// A referenced record is already closed (`Superseded`/`Purged`).
pub const REASON_RECORD_CLOSED: &str = "record_closed";
/// A derived record id already exists.
pub const REASON_RECORD_EXISTS: &str = "record_exists";
/// A second proposal of the same plan touches a record already touched.
pub const REASON_RECORD_ALREADY_TOUCHED: &str = "record_already_touched";
/// A supersession proposal carried no justification.
pub const REASON_MISSING_JUSTIFICATION: &str = "missing_justification";
/// The recorded confidence is below the configured `confidence_floor`.
pub const REASON_BELOW_CONFIDENCE_FLOOR: &str = "below_confidence_floor";
/// A promotion reached the apply step below the required support.
pub const REASON_BELOW_SUPPORT: &str = "below_support";
/// A supersession proposal named the same record as both sides.
pub const REASON_SELF_SUPERSEDE: &str = "self_supersede";

/// Errors returned by proposal, apply, revert, detection and the pure
/// consolidation algorithms.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ConsolidationError {
    /// A policy knob was malformed or outside its documented range.
    #[error("invalid consolidation policy: {0}")]
    InvalidPolicy(String),
    /// Consolidation is disabled: an explicit policy must enable it.
    #[error("consolidation is disabled: enable it explicitly with an explicit policy")]
    Disabled,
    /// The principal is not permitted to perform the action on the scope.
    #[error("scope denied: agent {agent} may not {action}")]
    ScopeDenied {
        /// The refused agent.
        agent: String,
        /// The refused action (`read` or `write`).
        action: &'static str,
    },
    /// One proposal was refused; the rejection names only the closed reason.
    #[error("proposal refused: {reason}")]
    ProposalRefused {
        /// The closed refusal reason.
        reason: String,
    },
    /// The plan id is unknown to the journal.
    #[error("plan {0} was not found in the journal")]
    PlanNotFound(String),
    /// The plan was already reverted.
    #[error("plan {0} was already reverted")]
    PlanAlreadyReverted(String),
    /// Another consolidation run holds the per-scope single-flight lock.
    #[error("scope {0} is locked by another consolidation run")]
    ScopeLocked(String),
    /// The plan failed its structural or content-digest validation.
    #[error("malformed plan: {0}")]
    MalformedPlan(String),
    /// The repository refused a read or write.
    #[error("repository error: {0}")]
    Repository(String),
    /// A domain invariant was violated.
    #[error(transparent)]
    Domain(#[from] DomainError),
}

impl ConsolidationError {
    /// Builds a closed-reason refusal.
    pub fn refused(reason: impl Into<String>) -> Self {
        Self::ProposalRefused {
            reason: reason.into(),
        }
    }
}

/// Convenience result alias used across the crate.
pub type ConsolidationResult<T> = Result<T, ConsolidationError>;
