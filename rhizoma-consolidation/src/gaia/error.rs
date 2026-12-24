//! Typed errors and closed vocabulary of the Gaia caretaker.
//!
//! Every refusal carries an exact, reportable message (ADR-015: `thiserror`,
//! no panics on library paths, no error carries record content).

use rhizoma_domain::DomainError;
use thiserror::Error;

use crate::error::ConsolidationError;

/// The optional model hook raised: the deterministic planner decides.
pub const FALLBACK_PROVIDER_ERROR: &str = "provider_error";
/// The optional model hook returned text that is not a JSON plan.
pub const FALLBACK_UNPARSEABLE_OUTPUT: &str = "unparseable_output";
/// The optional model hook returned a plan that failed the placement contract.
pub const FALLBACK_INVALID_PLAN: &str = "invalid_plan";
/// The optional model hook was refused under `localOnly` (non-loopback tier).
pub const FALLBACK_LOCAL_ONLY: &str = "local_only_refusal";

/// Tag marking a record whose validity another record superseded (never a
/// content rewrite, never a delete).
pub const SUPERSEDED_TAG: &str = "superseded";
/// Tag prefix naming the winner of a supersession (`superseded-by:<id>`).
pub const SUPERSEDED_BY_TAG_PREFIX: &str = "superseded-by:";
/// Tag marking a record the caretaker archived (placement `evict`).
pub const ARCHIVED_TAG: &str = "archived";
/// Tag marking a record the caretaker promoted (placement `promote`).
pub const PROMOTED_TAG: &str = "promoted";
/// Tag prefix naming the merge target (`merged-into:<id>`).
pub const MERGED_INTO_TAG_PREFIX: &str = "merged-into:";
/// Metadata key of the quarantine reason on a quarantined store row.
pub const QUARANTINE_REASON_METADATA: &str = "quarantine_reason";
/// Metadata key naming the caretaker run that quarantined a row.
pub const QUARANTINE_RUN_METADATA: &str = "quarantine_run_id";

/// Errors returned by the Gaia caretaker.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum GaiaError {
    /// A configuration knob was malformed or outside its documented range.
    #[error("invalid gaia config: {0}")]
    InvalidConfig(String),
    /// The caretaker is opt-in: an explicit `gaia_enabled` approval is required.
    #[error(
        "gaia is not enabled: run 'rhiz gaia provision' to approve the opt-in \
         (or set RHIZOMA_GAIA_ENABLED=1 for this invocation)"
    )]
    Disabled,
    /// The single-flight refusal: a live run already holds the state lock.
    #[error("{0}")]
    Lock(String),
    /// The disk-budget refusal: a write would grow past a configured cap.
    #[error("{0}")]
    Budget(String),
    /// The checkpoint document was corrupt or carries an unknown schema version.
    #[error("{0}")]
    StateCorrupt(String),
    /// A caller-supplied argument was rejected loudly.
    #[error("{0}")]
    InvalidArgument(String),
    /// A filesystem operation of the caretaker state dir failed.
    #[error("gaia state I/O error at {path}: {detail}")]
    Io {
        /// Path the caretaker was operating on.
        path: String,
        /// Observed failure.
        detail: String,
    },
    /// The consolidation orchestrator refused the plan or its scope.
    #[error(transparent)]
    Consolidation(#[from] ConsolidationError),
    /// A domain invariant was violated.
    #[error(transparent)]
    Domain(#[from] DomainError),
}

impl GaiaError {
    /// Builds the single-flight refusal message.
    #[must_use]
    pub fn lock(message: impl Into<String>) -> Self {
        Self::Lock(message.into())
    }

    /// Builds the disk-budget refusal message.
    #[must_use]
    pub fn budget(message: impl Into<String>) -> Self {
        Self::Budget(message.into())
    }

    /// Builds a corrupt-checkpoint refusal.
    #[must_use]
    pub fn corrupt(message: impl Into<String>) -> Self {
        Self::StateCorrupt(message.into())
    }

    /// Builds an invalid-argument refusal.
    #[must_use]
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    /// Builds a state I/O error naming the path.
    pub fn io(path: &std::path::Path, error: &std::io::Error) -> Self {
        Self::Io {
            path: path.display().to_string(),
            detail: error.to_string(),
        }
    }
}

/// Convenience result alias used across the Gaia module.
pub type GaiaResult<T> = Result<T, GaiaError>;
