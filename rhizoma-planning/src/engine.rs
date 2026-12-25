//! The planning engine entry point (the gated action surface).
//!
//! `run` is the engine's action entry point and stays behind the opt-in gate:
//! it refuses loudly until the engine is approved. The T2 typed plan model
//! ([`crate::plan`]) is pure value construction and pure validation and is
//! deliberately **not** gated; the planning cycle itself lands behind this
//! gate in T3+.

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
        // T3+ implements the planning cycle behind this gate.
        Ok(())
    }
}
