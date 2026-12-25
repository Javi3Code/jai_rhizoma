//! Typed domain errors (ADR-015: `thiserror` in every library crate, no panics on
//! library paths, no error carries record content).

use thiserror::Error;

/// Errors returned by `rhizoma-domain` constructors and invariant checks.
///
/// Every error names the broken invariant; none of them carries record content
/// (only field names, identifiers and numeric bounds).
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DomainError {
    /// An identifier-like field failed validation (blank, too long, control characters).
    #[error("invalid {kind} identifier: {reason}")]
    InvalidId {
        /// The identifier field that failed validation.
        kind: &'static str,
        /// Why the value was rejected.
        reason: String,
    },
    /// Record content must not be empty — the one refusal preserved verbatim from
    /// the audited Python migration adapter (ADR-004).
    #[error("content must not be empty")]
    EmptyContent,
    /// A bounded score (confidence, importance, relation weight) was outside `[0, 1]`
    /// or not finite.
    #[error("{field} score must be finite and within [0, 1], got {value}")]
    InvalidScore {
        /// The score field that failed validation.
        field: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A timestamp or time range violated its invariants (out of range, inverted bounds).
    #[error("invalid time range: {0}")]
    InvalidTimeRange(String),
    /// An invalidation violated record-time monotonicity or repeated a closed version.
    #[error("invalid invalidation: {0}")]
    InvalidInvalidation(String),
    /// The acting agent is not permitted to perform the requested action on the scope.
    #[error("scope denied: agent {agent} may not {action}")]
    ScopeDenied {
        /// The agent that was denied.
        agent: String,
        /// The denied action, e.g. `read`, `write`.
        action: &'static str,
    },
    /// A record's `kind` does not match the variant of its typed `body` (ADR-004).
    #[error("kind {kind} does not match body variant {body}")]
    KindBodyMismatch {
        /// The record kind that was requested.
        kind: &'static str,
        /// The body variant the record actually carries.
        body: &'static str,
    },
    /// A kind-specific body invariant was violated (ADR-004).
    #[error("invalid {kind} body: {reason}")]
    InvalidKindBody {
        /// The body kind whose invariant failed.
        kind: &'static str,
        /// Why the body was rejected.
        reason: String,
    },
    /// A value could not be serialized or deserialized.
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Convenience result alias used across the crate and its ports.
pub type DomainResult<T> = Result<T, DomainError>;
