//! Typed errors of the memory engine (ADR-015: `thiserror`, no panics on library
//! paths, no error ever carries record content).

use rhizoma_domain::DomainError;
use rhizoma_storage::StorageError;
use thiserror::Error;

/// Errors returned by the unified memory engine and its adapters.
///
/// Scope denials are surfaced as [`MemoryError::ScopeDenied`] regardless of the
/// layer that refused (domain scope check, owner check or storage query), so a
/// caller never has to pattern-match two different denial shapes.
#[derive(Debug, Error)]
pub enum MemoryError {
    /// The acting agent is not permitted to perform the requested action.
    #[error("scope denied: agent {agent} may not {action}")]
    ScopeDenied {
        /// The agent that was denied.
        agent: String,
        /// The denied action.
        action: &'static str,
    },
    /// An append-only version contract was violated (duplicate id/version,
    /// record-time regression, owner or kind change on a version append).
    #[error("conflict: {0}")]
    Conflict(String),
    /// An integrity check failed on the canonical store.
    #[error("integrity failure: {0}")]
    Integrity(String),
    /// The engine configuration is missing something it needs.
    #[error("invalid configuration: {0}")]
    Configuration(String),
    /// The requested record does not exist.
    #[error("record not found: {0}")]
    NotFound(String),
    /// A derived-index rebuild hook failed.
    #[error("derived index rebuild failed for `{index}`: {reason}")]
    IndexRebuild {
        /// Name of the index whose hook failed.
        index: String,
        /// What the hook reported.
        reason: String,
    },
    /// A domain invariant was violated.
    #[error(transparent)]
    Domain(DomainError),
    /// Any other storage failure.
    #[error("storage error: {0}")]
    Storage(StorageError),
}

impl From<StorageError> for MemoryError {
    fn from(error: StorageError) -> Self {
        match error {
            StorageError::Conflict(message) => Self::Conflict(message),
            StorageError::Integrity(message) => Self::Integrity(message),
            other => Self::Storage(other),
        }
    }
}

impl From<DomainError> for MemoryError {
    fn from(error: DomainError) -> Self {
        match error {
            DomainError::ScopeDenied { agent, action } => Self::ScopeDenied { agent, action },
            other => Self::Domain(other),
        }
    }
}

/// Convenience result alias used across the crate.
pub type MemoryResult<T> = Result<T, MemoryError>;
