//! Typed errors of the vector sidecar layer (ADR-015: `thiserror`, no panics on
//! library paths).

use thiserror::Error;

/// Errors returned by vector math, exact scan, quantisation, the opt-in IVF
/// index and the embedding cache formats.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum VectorError {
    /// Two vectors (or a query and a pool entry) disagree on their dimension.
    #[error("dimension mismatch: expected {expected}, found {found}")]
    DimensionMismatch {
        /// The dimension the operation required.
        expected: usize,
        /// The dimension the supplied vector carried.
        found: usize,
    },
    /// A vector with zero components is not a valid embedding.
    #[error("vector dimension must be greater than zero")]
    ZeroDimension,
    /// A component was NaN or infinite; embeddings must be finite.
    #[error("non-finite vector component at index {index}: {value}")]
    NonFinite {
        /// Position of the offending component.
        index: usize,
        /// The rejected value.
        value: f32,
    },
    /// The caller supplied an unusable configuration or malformed input.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A versioned sidecar declares a format version this build does not know;
    /// the message shape is the audited loud refusal (`unsupported <kind> version: N`).
    #[error("unsupported {kind} version: {found}")]
    UnsupportedVersion {
        /// The sidecar family, e.g. `ivf snapshot`.
        kind: &'static str,
        /// The version found in the sidecar header.
        found: u32,
    },
    /// A sidecar header, checksum, payload or structural invariant was invalid.
    #[error("corrupt {kind}: {reason}")]
    Corrupt {
        /// The sidecar family, e.g. `cache snapshot`.
        kind: &'static str,
        /// What failed validation.
        reason: String,
    },
    /// The compression engine failed while encoding a sidecar.
    #[error("compression failure: {0}")]
    Compression(String),
}

/// Convenience result alias used across the crate.
pub type VectorResult<T> = Result<T, VectorError>;
