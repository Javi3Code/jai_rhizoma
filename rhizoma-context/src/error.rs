//! Typed errors of the context crate (ADR-015: `thiserror`, no panics on
//! library paths, no error carries record content).

use rhizoma_domain::DomainError;
use thiserror::Error;

/// Errors returned by context assembly, compaction, working views, the scope
/// guard, the envelope codec and the predictive warm-up.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ContextError {
    /// An explicit file write failed (only [`crate::write_envelope`] does I/O).
    #[error("context i/o error on {path}: {reason}")]
    Io {
        /// The path the operation named.
        path: String,
        /// What the filesystem reported.
        reason: String,
    },
    /// A compaction or derivation configuration was malformed.
    #[error("invalid context configuration: {0}")]
    InvalidConfiguration(String),
    /// The scope guard refused an operation: the acting agent is not permitted
    /// to perform `action` on `subject`.
    #[error("scope violation: agent {agent} may not {action} on {subject}")]
    ScopeViolation {
        /// The agent that was refused.
        agent: String,
        /// The refused action (`read` or `write`).
        action: &'static str,
        /// The record, relation or envelope the refusal names.
        subject: String,
    },
    /// An A2A envelope document failed validation.
    #[error("invalid envelope: {0}")]
    InvalidEnvelope(String),
    /// A working-memory view request was invalid.
    #[error("invalid working view: {0}")]
    InvalidWorkingView(String),
    /// A domain invariant was violated.
    #[error(transparent)]
    Domain(DomainError),
}

impl From<DomainError> for ContextError {
    fn from(error: DomainError) -> Self {
        Self::Domain(error)
    }
}

/// Convenience result alias used across the crate.
pub type ContextResult<T> = Result<T, ContextError>;
