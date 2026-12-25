//! The opt-in gate configuration (S8: a decoupled module, inert by default).
//!
//! The engine ships off: nothing acts on a default path. Every entry point
//! refuses loudly with [`PlanningError::Disabled`] until the opt-in is
//! approved — mirroring the `gaia_enabled` precedent in
//! `rhizoma-consolidation` (explicit defaults, off until approved).

use serde::{Deserialize, Serialize};

use crate::error::{PlanningError, PlanningResult};

/// The planning engine configuration.
///
/// The derived default carries `enabled = false`: the engine ships off.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PlanningConfig {
    /// Opt-in approval gate: the engine is off until this is `true`.
    pub enabled: bool,
}

impl PlanningConfig {
    /// The shipped default: the engine is off (`enabled = false`).
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// The documented defaults with the opt-in approved.
    #[must_use]
    pub fn enabled_default() -> Self {
        Self { enabled: true }
    }

    /// Approves (or withdraws) the opt-in.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// The opt-in gate: refuses loudly when the engine was never approved.
    pub fn require_enabled(&self) -> PlanningResult<()> {
        if self.enabled {
            Ok(())
        } else {
            Err(PlanningError::Disabled)
        }
    }
}
