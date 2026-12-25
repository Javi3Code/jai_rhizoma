//! Typed errors of the pure scoring layer (ADR-015).
//!
//! Only malformed *parameters* produce an error; a missing input is reported in
//! the signal's `missing` list and never fails the call (ADR §2.8).

/// Error of a scoring, calibration or feedback call.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum IntelligenceError {
    /// A weight was negative, non-finite, out of range or left the total at 0.
    #[error("invalid weight `{name}` = {value}: {reason}")]
    InvalidWeight {
        /// Name of the offending weight.
        name: &'static str,
        /// Offending value.
        value: f64,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A scalar parameter (threshold, learning rate, confidence) was invalid.
    #[error("invalid value for `{name}` = {value}: {reason}")]
    InvalidValue {
        /// Name of the offending parameter.
        name: &'static str,
        /// Offending value.
        value: f64,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A bin count was not a positive integer.
    #[error("invalid bin count {count}: {reason}")]
    InvalidBinCount {
        /// Offending bin count.
        count: usize,
        /// Why the count is rejected.
        reason: &'static str,
    },
    /// A calibration observation carried an unusable confidence.
    #[error("invalid calibration observation at index {index}: {reason}")]
    InvalidObservation {
        /// Position of the offending observation.
        index: usize,
        /// Why the observation is rejected.
        reason: &'static str,
    },
}

/// Convenience alias for [`IntelligenceError`] results.
pub type IntelligenceResult<T> = Result<T, IntelligenceError>;
