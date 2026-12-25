//! Typed errors and the closed refusal vocabulary of the planning engine.
//!
//! Every refusal carries an exact, reportable message (ADR-015: `thiserror`,
//! no panics on library paths, no error carries record content).

use thiserror::Error;

/// Errors returned by the planning engine.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PlanningError {
    /// The engine is opt-in: an explicit `enabled` approval is required.
    #[error(
        "planning is not enabled: the planning engine is opt-in and inert by \
         default; approve the opt-in with PlanningConfig::enabled_default() \
         or PlanningConfig::with_enabled(true)"
    )]
    Disabled,
}

/// Convenience result alias used across the crate.
pub type PlanningResult<T> = Result<T, PlanningError>;
