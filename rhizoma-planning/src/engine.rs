//! The planning engine entry point (T1 skeleton: the gate only).
//!
//! The planning cycle itself is T2+; T1 ships the opt-in gate so the crate is
//! inert by default and refuses loudly until the engine is approved.

use crate::config::PlanningConfig;
use crate::error::PlanningResult;

/// The planning engine.
///
/// [`PlanningEngine::run`] is the single entry point: it refuses loudly with
/// [`crate::error::PlanningError::Disabled`] while the engine is disabled and
/// changes no state when it refuses.
#[derive(Debug, Clone)]
pub struct PlanningEngine {
    config: PlanningConfig,
}

impl PlanningEngine {
    /// Builds an engine over the given configuration.
    #[must_use]
    pub fn new(config: PlanningConfig) -> Self {
        Self { config }
    }

    /// The configuration the engine was built over.
    #[must_use]
    pub fn config(&self) -> &PlanningConfig {
        &self.config
    }

    /// The engine entry point: refuses loudly with
    /// [`crate::error::PlanningError::Disabled`] until the opt-in is approved.
    pub fn run(&self) -> PlanningResult<()> {
        self.config.require_enabled()?;
        // T2+ implements the planning cycle behind this gate.
        Ok(())
    }
}
