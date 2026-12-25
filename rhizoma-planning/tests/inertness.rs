//! Pin tests: `rhizoma-planning` is inert by default (T1, S8).
//!
//! Behaviour-first: the default configuration is disabled, every entry point
//! refuses loudly with the exact [`PlanningError::Disabled`] message, and a
//! refused call changes no observable state.

use rhizoma_planning::{PlanningConfig, PlanningEngine, PlanningError};

/// The exact refusal message every disabled entry point carries.
const DISABLED_MESSAGE: &str = "planning is not enabled: the planning engine is opt-in \
and inert by default; approve the opt-in with PlanningConfig::enabled_default() \
or PlanningConfig::with_enabled(true)";

#[test]
fn default_config_is_disabled() {
    let config = PlanningConfig::default();
    assert!(
        !config.enabled,
        "the shipped default must carry enabled = false"
    );
    assert_eq!(
        PlanningConfig::disabled(),
        config,
        "PlanningConfig::disabled() must be the shipped default"
    );
}

#[test]
fn disabled_entry_points_refuse_loudly() {
    let gate_err = PlanningConfig::default().require_enabled().unwrap_err();
    assert_eq!(gate_err, PlanningError::Disabled);
    assert_eq!(gate_err.to_string(), DISABLED_MESSAGE);

    let engine = PlanningEngine::new(PlanningConfig::default());
    let run_err = engine.run().unwrap_err();
    assert_eq!(run_err, PlanningError::Disabled);
    assert_eq!(run_err.to_string(), DISABLED_MESSAGE);
}

#[test]
fn refused_call_changes_no_state() {
    let config = PlanningConfig::default();
    let engine = PlanningEngine::new(config.clone());

    // A refusal is idempotent: no hidden transition, no partial effect.
    for _ in 0..2 {
        let err = engine.run().unwrap_err();
        assert_eq!(err, PlanningError::Disabled);
    }

    assert_eq!(
        engine.config(),
        &PlanningConfig::default(),
        "a refused call must not mutate the engine configuration"
    );
    assert!(!config.enabled, "the caller's config stays disabled");
}

#[test]
fn approved_engine_passes_the_gate() {
    let config = PlanningConfig::enabled_default();
    assert!(config.enabled);
    assert_eq!(
        PlanningConfig::default().with_enabled(true),
        config,
        "with_enabled(true) must produce the approved configuration"
    );

    let engine = PlanningEngine::new(config);
    assert!(
        engine.run().is_ok(),
        "an approved engine must not be refused by the gate"
    );
}
