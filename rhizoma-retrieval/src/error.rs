//! Typed errors of the retrieval crate (ADR-015: `thiserror`, no panics on
//! library paths, no error carries record content).

use thiserror::Error;

/// Errors returned by the retrieval crate's constructors and pure helpers.
///
/// A retrieval *request* never fails: the engine degrades to the deterministic
/// keyword path and reports a closed [`rhizoma_domain::DegradedReason`]. These
/// errors are for malformed parameters (weights, thresholds, shingle size) and
/// for provider calls that the caller wants to observe directly.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RetrievalError {
    /// A fusion weight was non-finite, out of `[0, 1]` or the set was all-zero.
    #[error("invalid weight {name} = {value}: {reason}")]
    InvalidWeight {
        /// Name of the rejected weight.
        name: &'static str,
        /// Rejected value.
        value: f64,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// A dedup threshold outside `(0, 1]`.
    #[error("dedup threshold must be within (0, 1], got {value}")]
    InvalidThreshold {
        /// Rejected threshold.
        value: f64,
    },
    /// A shingle size below one.
    #[error("shingle size must be positive, got {value}")]
    InvalidShingleSize {
        /// Rejected shingle size.
        value: usize,
    },
    /// An adaptive-filter floor outside `[0, 1]` or not finite.
    #[error("adaptive filter floor must be within [0, 1], got {value}")]
    InvalidTauMin {
        /// Rejected floor.
        value: f64,
    },
    /// An adaptive-filter sigma multiplier that is negative or not finite.
    #[error("adaptive filter sigma multiplier must be finite and at least 0, got {value}")]
    InvalidAlpha {
        /// Rejected multiplier.
        value: f64,
    },
    /// A retrieval request carried an unusable parameter.
    #[error("invalid retrieval request: {0}")]
    InvalidRequest(String),
    /// The injected record provider failed.
    #[error("record provider failed: {0}")]
    SourceFailed(String),
    /// The injected embedding provider failed.
    #[error("embedding provider failed: {0}")]
    EmbedderFailed(String),
    /// The injected reranker failed.
    #[error("rerank provider failed: {0}")]
    RerankerFailed(String),
    /// The injected vector source failed.
    #[error("vector source failed: {0}")]
    VectorFailed(String),
    /// The injected graph provider failed.
    #[error("graph provider failed: {0}")]
    GraphFailed(String),
    /// A vector dimension did not match the query dimension.
    #[error("dimension mismatch: expected {expected}, found {found}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Found dimension.
        found: usize,
    },
}

/// Convenience result alias of the retrieval crate.
pub type RetrievalResult<T> = Result<T, RetrievalError>;
