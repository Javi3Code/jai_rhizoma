//! The reversible feedback model (ADR §6.7): bounded multiplicative nudges,
//! neutral by default, exact undo, no training; batch learning with audited
//! knobs (`min_evidence`, old-event decay, association updates on/off),
//! interpretable per-event explanations and an exact revert path.

use proptest::prelude::*;
use rhizoma_intelligence::feedback::{LearningConfig, LearningReport};
use rhizoma_intelligence::{
    FeedbackConfig, FeedbackEvent, FeedbackModel, FeedbackParams, IntelligenceError, RankSignal,
};

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn event(component: RankSignal, usefulness: f64) -> FeedbackEvent {
    FeedbackEvent {
        query: "alpha".to_string(),
        plan_id: "plan-1".to_string(),
        record_id: "rec-1".to_string(),
        component,
        score_before: 0.5,
        usefulness,
        actor: Some("agent-a".to_string()),
        at_ms: 1_700_000_000_000,
    }
}

#[test]
fn the_neutral_model_is_identity_and_has_nothing_to_revert() {
    let model = FeedbackModel::neutral();
    assert_eq!(model.params, FeedbackParams::NEUTRAL);
    assert_eq!(model.version, 0);
    assert!(model.is_neutral());
    assert_eq!(model.history_len(), 0);
    assert_eq!(model.revert(), None);
    for signal in RankSignal::ALL {
        assert_eq!(model.scale(signal, 0.5), 0.5, "neutral scaling is identity");
    }
    assert_eq!(FeedbackModel::default(), model);
}

#[test]
fn a_positive_event_nudges_the_named_component_only() {
    let config = FeedbackConfig::default();
    assert_eq!(config.learning_rate, 0.05);
    assert_eq!(config.max_delta, 0.25);

    let model = FeedbackModel::neutral()
        .apply(&event(RankSignal::Vector, 1.0), &config)
        .expect("valid event");
    assert_eq!(model.version, 1);
    assert_eq!(model.history_len(), 1);
    assert!(!model.is_neutral());
    assert!(close(model.params.vector, 1.05), "1.0 * (1 + 0.05 * 1.0)");
    assert_eq!(model.params.lexical, 1.0);
    assert_eq!(model.params.graph, 1.0);
    assert_eq!(model.params.temporal, 1.0);
    assert!(close(model.scale(RankSignal::Vector, 0.5), 0.525));
    assert_eq!(model.scale(RankSignal::Lexical, 0.5), 0.5);
}

#[test]
fn a_negative_event_lowers_the_named_component() {
    let config = FeedbackConfig::default();
    let model = FeedbackModel::neutral()
        .apply(&event(RankSignal::Lexical, -1.0), &config)
        .expect("valid event");
    assert!(close(model.params.lexical, 0.95), "1.0 * (1 - 0.05)");
}

#[test]
fn repeated_events_stay_within_the_cumulative_bound() {
    let config = FeedbackConfig::default();
    let mut raised = FeedbackModel::neutral();
    for _ in 0..200 {
        raised = raised
            .apply(&event(RankSignal::Graph, 1.0), &config)
            .expect("valid event");
    }
    assert_eq!(
        raised.params.graph, 1.25,
        "bounded at 1 + max_delta no matter how many events"
    );
    assert_eq!(raised.version, 200, "every applied step is a new version");

    let mut lowered = FeedbackModel::neutral();
    for _ in 0..200 {
        lowered = lowered
            .apply(&event(RankSignal::Graph, -1.0), &config)
            .expect("valid event");
    }
    assert_eq!(lowered.params.graph, 0.75, "bounded at 1 - max_delta");
}

#[test]
fn usefulness_is_clamped_to_the_unit_interval() {
    let config = FeedbackConfig::default();
    let high = FeedbackModel::neutral()
        .apply(&event(RankSignal::Vector, 10.0), &config)
        .expect("clamped");
    let one = FeedbackModel::neutral()
        .apply(&event(RankSignal::Vector, 1.0), &config)
        .expect("valid");
    assert_eq!(high.params, one.params, "usefulness above 1 reads as 1");

    let low = FeedbackModel::neutral()
        .apply(&event(RankSignal::Vector, -10.0), &config)
        .expect("clamped");
    let minus_one = FeedbackModel::neutral()
        .apply(&event(RankSignal::Vector, -1.0), &config)
        .expect("valid");
    assert_eq!(
        low.params, minus_one.params,
        "usefulness below -1 reads as -1"
    );
}

#[test]
fn apply_then_revert_returns_the_previous_model_exactly() {
    let config = FeedbackConfig::default();
    let neutral = FeedbackModel::neutral();
    let first = neutral
        .apply(&event(RankSignal::Vector, 1.0), &config)
        .expect("valid");
    let second = first
        .apply(&event(RankSignal::Lexical, 0.5), &config)
        .expect("valid");

    let back_to_first = second.revert().expect("one step to undo");
    assert_eq!(back_to_first, first, "revert restores params and version");
    assert_eq!(back_to_first.version, 1);

    let back_to_neutral = back_to_first.revert().expect("second step to undo");
    assert_eq!(
        back_to_neutral, neutral,
        "apply/revert is an exact roundtrip"
    );
    assert!(back_to_neutral.is_neutral());
    assert_eq!(back_to_neutral.revert(), None, "nothing left to revert");
    assert_eq!(
        second.version, 2,
        "revert never mutates the model it undoes"
    );
}

#[test]
fn malformed_events_and_configs_are_rejected() {
    let config = FeedbackConfig::default();
    let neutral = FeedbackModel::neutral();

    assert_eq!(
        neutral
            .apply(&event(RankSignal::Vector, f64::INFINITY), &config)
            .expect_err("infinite usefulness is refused"),
        IntelligenceError::InvalidValue {
            name: "usefulness",
            value: f64::INFINITY,
            reason: "must be finite",
        }
    );
    assert!(matches!(
        neutral
            .apply(&event(RankSignal::Vector, f64::NAN), &config)
            .expect_err("NaN usefulness is refused"),
        IntelligenceError::InvalidValue {
            name: "usefulness",
            reason: "must be finite",
            ..
        }
    ));
    let mut bad_score = event(RankSignal::Vector, 1.0);
    bad_score.score_before = f64::INFINITY;
    assert!(matches!(
        neutral
            .apply(&bad_score, &config)
            .expect_err("non-finite score_before is refused"),
        IntelligenceError::InvalidValue {
            name: "score_before",
            ..
        }
    ));

    assert!(matches!(
        FeedbackConfig::new(0.0, 0.25).expect_err("zero learning rate is refused"),
        IntelligenceError::InvalidValue {
            name: "learning_rate",
            ..
        }
    ));
    assert!(matches!(
        FeedbackConfig::new(1.5, 0.25).expect_err("learning rate above 1 is refused"),
        IntelligenceError::InvalidValue {
            name: "learning_rate",
            ..
        }
    ));
    assert!(matches!(
        FeedbackConfig::new(0.05, -0.1).expect_err("negative max_delta is refused"),
        IntelligenceError::InvalidValue {
            name: "max_delta",
            ..
        }
    ));
    assert!(matches!(
        FeedbackConfig::new(0.05, 1.0).expect_err("max_delta of 1 is refused"),
        IntelligenceError::InvalidValue {
            name: "max_delta",
            ..
        }
    ));
}

#[test]
fn applying_is_deterministic_and_scale_handles_non_finite_scores() {
    let config = FeedbackConfig::default();
    let event = event(RankSignal::Temporal, 0.6);
    let a = FeedbackModel::neutral()
        .apply(&event, &config)
        .expect("valid");
    let b = FeedbackModel::neutral()
        .apply(&event, &config)
        .expect("valid");
    assert_eq!(a, b, "no randomness, no clock: same event, same model");

    assert_eq!(a.scale(RankSignal::Temporal, f64::NAN), 0.0);
    assert_eq!(a.scale(RankSignal::Temporal, f64::INFINITY), 0.0);
}

fn event_at(component: RankSignal, usefulness: f64, at_ms: i64, record_id: &str) -> FeedbackEvent {
    FeedbackEvent {
        record_id: record_id.to_string(),
        at_ms,
        ..event(component, usefulness)
    }
}

#[test]
fn learning_config_has_the_audited_knobs_and_validates_them() {
    let config = LearningConfig::default();
    assert_eq!(config.min_evidence, 1);
    assert_eq!(config.decay_of_old_events, 1.0);
    assert!(config.allow_association_updates);
    assert_eq!(config.learning_rate, 0.05);
    assert_eq!(config.max_delta, 0.25);
    assert_eq!(config.validate(), Ok(()));
    assert_eq!(
        config.feedback_config(),
        FeedbackConfig {
            learning_rate: 0.05,
            max_delta: 0.25,
        }
    );

    let tuned = LearningConfig {
        min_evidence: 4,
        decay_of_old_events: 0.5,
        allow_association_updates: false,
        learning_rate: 0.1,
        max_delta: 0.5,
    };
    assert_eq!(tuned.validate(), Ok(()));

    for bad in [
        LearningConfig {
            decay_of_old_events: 0.0,
            ..config
        },
        LearningConfig {
            decay_of_old_events: 1.5,
            ..config
        },
        LearningConfig {
            decay_of_old_events: f64::NAN,
            ..config
        },
        LearningConfig {
            learning_rate: 0.0,
            ..config
        },
        LearningConfig {
            learning_rate: 2.0,
            ..config
        },
        LearningConfig {
            max_delta: 1.0,
            ..config
        },
        LearningConfig {
            max_delta: f64::NAN,
            ..config
        },
    ] {
        assert!(
            bad.validate().is_err(),
            "learning config must be refused: {bad:?}"
        );
    }
}

#[test]
fn learning_is_gated_by_the_minimum_evidence() {
    let config = LearningConfig {
        min_evidence: 3,
        ..LearningConfig::default()
    };
    let mut model = FeedbackModel::neutral();
    let too_few = vec![
        event_at(RankSignal::Vector, 1.0, 2_000, "rec-1"),
        event_at(RankSignal::Lexical, 1.0, 1_000, "rec-2"),
    ];
    let report = model.learn(&too_few, &config);
    assert_eq!(report.applied, 0);
    assert_eq!(report.skipped, 2);
    assert!(!report.weights_updated);
    assert_eq!(report.evidence, 2);
    assert_eq!(report.version_before, 0);
    assert_eq!(report.version_after, 0);
    assert_eq!(report.params_before, FeedbackParams::NEUTRAL);
    assert_eq!(report.params_after, FeedbackParams::NEUTRAL);
    assert_eq!(report.explanations.len(), 2);
    assert!(
        report
            .explanations
            .iter()
            .all(|entry| !entry.applied && entry.reason.contains("insufficient evidence")),
        "every gated event is explained: {:?}",
        report.explanations
    );
    assert_eq!(
        model,
        FeedbackModel::neutral(),
        "a gated learn changes nothing"
    );
    assert_eq!(model.history_len(), 0);

    // Exactly at the threshold the events apply, in input order.
    let mut enough = too_few.clone();
    enough.push(event_at(RankSignal::Graph, 1.0, 3_000, "rec-3"));
    let report = model.learn(&enough, &config);
    assert_eq!(report.applied, 3);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.evidence, 3);
    assert!(report.weights_updated);
    assert_eq!(report.version_before, 0);
    assert_eq!(report.version_after, 3);
    assert!(close(model.params.vector, 1.05));
    assert!(close(model.params.lexical, 1.05));
    assert!(close(model.params.graph, 1.05));
    assert_eq!(model.params.temporal, 1.0);
}

#[test]
fn older_events_are_decayed_by_the_configured_factor() {
    let config = LearningConfig {
        min_evidence: 1,
        decay_of_old_events: 0.5,
        allow_association_updates: true,
        learning_rate: 0.1,
        max_delta: 0.5,
    };
    let old = event_at(RankSignal::Vector, 1.0, 1_000, "rec-old");
    let newest = event_at(RankSignal::Vector, 1.0, 2_000, "rec-new");
    let mut model = FeedbackModel::neutral();
    let report = model.learn(&[old.clone(), newest.clone()], &config);
    assert_eq!(report.applied, 2);
    assert_eq!(report.skipped, 0);

    // Applied in input order: the old event is one rank behind the newest, so
    // its usefulness is multiplied by `decay_of_old_events` (0.5):
    //   1.0 * (1 + 0.1 * 0.5) = 1.05, then 1.05 * (1 + 0.1 * 1.0) = 1.155.
    assert!(close(model.params.vector, 1.155));

    let old_entry = report
        .explanations
        .iter()
        .find(|entry| entry.record_id == "rec-old")
        .expect("explained old event");
    assert!(old_entry.applied);
    assert!(close(old_entry.decay_factor, 0.5));
    assert!(close(old_entry.effective_usefulness, 0.5));
    assert!(close(old_entry.weight_before, 1.0));
    assert!(close(old_entry.weight_after, 1.05));
    assert!(close(old_entry.delta, 0.05));

    let new_entry = report
        .explanations
        .iter()
        .find(|entry| entry.record_id == "rec-new")
        .expect("explained newest event");
    assert!(close(new_entry.decay_factor, 1.0));
    assert!(close(new_entry.effective_usefulness, 1.0));
    assert!(close(new_entry.weight_after, 1.155));

    // With the default factor (1.0) nothing is decayed.
    let mut undecayed = FeedbackModel::neutral();
    let report = undecayed.learn(&[old, newest], &LearningConfig::default());
    assert!(
        report
            .explanations
            .iter()
            .all(|entry| close(entry.decay_factor, 1.0)),
        "the default decay factor is neutral"
    );
    assert!(close(undecayed.params.vector, 1.05 * 1.05));
}

#[test]
fn association_updates_can_be_switched_off() {
    let config = LearningConfig {
        allow_association_updates: false,
        ..LearningConfig::default()
    };
    let mut model = FeedbackModel::neutral();
    let events = vec![
        event_at(RankSignal::Graph, 1.0, 2_000, "rec-graph"),
        event_at(RankSignal::Vector, 1.0, 1_000, "rec-vector"),
    ];
    let report = model.learn(&events, &config);
    assert_eq!(report.applied, 1);
    assert_eq!(report.skipped, 1);
    assert!(report.weights_updated);
    assert_eq!(model.params.graph, 1.0, "associations are left untouched");
    assert!(close(model.params.vector, 1.05));
    assert_eq!(model.version, 1, "a skipped event is not a new version");

    let graph_entry = report
        .explanations
        .iter()
        .find(|entry| entry.component == RankSignal::Graph)
        .expect("explained graph event");
    assert!(!graph_entry.applied);
    assert_eq!(graph_entry.weight_before, 1.0);
    assert_eq!(graph_entry.weight_after, 1.0);
    assert_eq!(graph_entry.delta, 0.0);
    assert!(
        graph_entry.reason.contains("association updates disabled"),
        "unexpected reason: {}",
        graph_entry.reason
    );

    // The default config allows association updates.
    let mut allowed = FeedbackModel::neutral();
    let report = allowed.learn(&events, &LearningConfig::default());
    assert_eq!(report.applied, 2);
    assert!(close(allowed.params.graph, 1.05));
    assert!(close(allowed.params.vector, 1.05));
}

#[test]
fn learning_keeps_an_exact_revert_path() {
    let config = LearningConfig::default();
    let start = FeedbackModel::neutral()
        .apply(&event(RankSignal::Lexical, 0.5), &FeedbackConfig::default())
        .expect("valid seed step");
    let mut model = start.clone();
    let report = model.learn(
        &[
            event_at(RankSignal::Vector, 1.0, 3_000, "rec-1"),
            event_at(RankSignal::Graph, -1.0, 2_000, "rec-2"),
            event_at(RankSignal::Temporal, 0.4, 1_000, "rec-3"),
        ],
        &config,
    );
    assert_eq!(report.applied, 3);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.version_before, 1);
    assert_eq!(report.version_after, 4);
    assert!(report.weights_updated);

    let mut reversed = model.clone();
    for step in 0..report.applied {
        reversed = reversed
            .revert()
            .unwrap_or_else(|| panic!("step {step} must be revertible"));
    }
    assert_eq!(
        reversed, start,
        "reverting every learned step restores the entry model exactly"
    );
    assert_eq!(reversed.version, start.version);
    assert_eq!(reversed.history_len(), start.history_len());

    // A skipped event adds no history and no version.
    let mut gated = FeedbackModel::neutral();
    let report = gated.learn(
        &[
            event_at(RankSignal::Vector, 1.0, 2_000, "rec-1"),
            event_at(RankSignal::Vector, 1.0, 1_000, "rec-2"),
        ],
        &LearningConfig {
            min_evidence: 5,
            ..LearningConfig::default()
        },
    );
    assert_eq!(report.applied, 0);
    assert_eq!(gated.history_len(), 0);
    assert_eq!(gated.revert(), None);
    assert_eq!(gated, FeedbackModel::neutral());

    // Reversing everything with the neutral model is a single call.
    assert_eq!(FeedbackModel::neutral().params, FeedbackParams::NEUTRAL);
}

#[test]
fn learning_stays_bounded_and_explains_every_event() {
    let config = LearningConfig {
        learning_rate: 0.2,
        max_delta: 0.25,
        ..LearningConfig::default()
    };
    let mut raised = FeedbackModel::neutral();
    for _ in 0..50 {
        let report = raised.learn(
            &[event_at(RankSignal::Temporal, 5.0, 1_000, "rec-1")],
            &config,
        );
        assert_eq!(report.applied, 1);
    }
    assert_eq!(
        raised.params.temporal, 1.25,
        "bounded at 1 + max_delta no matter how many events"
    );

    let mut lowered = FeedbackModel::neutral();
    for _ in 0..50 {
        lowered.learn(
            &[event_at(RankSignal::Temporal, -5.0, 1_000, "rec-1")],
            &config,
        );
    }
    assert_eq!(lowered.params.temporal, 0.75, "bounded at 1 - max_delta");

    // One report per input event, in input order, applied or skipped.
    let mut model = FeedbackModel::neutral();
    let nan_event = FeedbackEvent {
        usefulness: f64::NAN,
        ..event_at(RankSignal::Temporal, 0.0, 3_000, "rec-nan")
    };
    let bad_score = FeedbackEvent {
        score_before: f64::INFINITY,
        ..event_at(RankSignal::Temporal, 1.0, 2_000, "rec-bad-score")
    };
    let good = event_at(RankSignal::Temporal, 1.0, 1_000, "rec-good");
    let report: LearningReport = model.learn(&[nan_event, bad_score, good], &config);
    assert_eq!(report.applied, 1);
    assert_eq!(report.skipped, 2);
    assert_eq!(report.explanations.len(), 3);
    assert_eq!(report.explanations[0].record_id, "rec-nan");
    assert!(!report.explanations[0].applied);
    assert!(
        report.explanations[0]
            .reason
            .contains("non-finite usefulness")
    );
    assert!(!report.explanations[1].applied);
    assert!(
        report.explanations[1]
            .reason
            .contains("non-finite score_before")
    );
    assert!(report.explanations[2].applied);
    assert!(report.explanations[2].reason.contains("applied"));
    assert_eq!(model.version, 1);
}

#[test]
fn learn_with_an_invalid_config_skips_every_event() {
    let config = LearningConfig {
        learning_rate: 0.0,
        ..LearningConfig::default()
    };
    let mut model = FeedbackModel::neutral();
    let report = model.learn(
        &[event_at(RankSignal::Vector, 1.0, 1_000, "rec-1")],
        &config,
    );
    assert_eq!(report.applied, 0);
    assert_eq!(report.skipped, 1);
    assert!(!report.weights_updated);
    assert_eq!(report.version_before, 0);
    assert_eq!(report.version_after, 0);
    assert!(
        report.explanations[0].reason.contains("invalid config"),
        "unexpected reason: {}",
        report.explanations[0].reason
    );
    assert_eq!(
        model,
        FeedbackModel::neutral(),
        "no silent partial learning"
    );
}

#[test]
fn learning_is_deterministic() {
    let config = LearningConfig {
        min_evidence: 1,
        decay_of_old_events: 0.8,
        allow_association_updates: true,
        learning_rate: 0.05,
        max_delta: 0.25,
    };
    let events = vec![
        event_at(RankSignal::Vector, 0.7, 1_000, "rec-1"),
        event_at(RankSignal::Graph, -0.3, 2_000, "rec-2"),
        event_at(RankSignal::Temporal, 1.0, 3_000, "rec-3"),
    ];
    let mut first = FeedbackModel::neutral();
    let mut second = FeedbackModel::neutral();
    let report_first = first.learn(&events, &config);
    let report_second = second.learn(&events, &config);
    assert_eq!(first, second);
    assert_eq!(report_first, report_second);
}

proptest! {
    #[test]
    fn learned_weights_stay_bounded_and_revert_exactly(
        learning_rate in 0.01f64..=1.0,
        max_delta in 0.0f64..0.99,
        decay in 0.05f64..=1.0,
        usefulness in prop::collection::vec(-2.0f64..2.0, 1..8),
        signals in prop::collection::vec(prop::sample::select(RankSignal::ALL.to_vec()), 1..8),
    ) {
        let config = LearningConfig {
            min_evidence: 1,
            decay_of_old_events: decay,
            allow_association_updates: true,
            learning_rate,
            max_delta,
        };
        let events: Vec<FeedbackEvent> = usefulness
            .iter()
            .zip(signals.iter().cycle())
            .enumerate()
            .map(|(index, (value, signal))| FeedbackEvent {
                record_id: format!("rec-{index}"),
                at_ms: 1_000 + index as i64,
                ..event(*signal, *value)
            })
            .collect();
        let start = FeedbackModel::neutral();
        let mut model = start.clone();
        let report = model.learn(&events, &config);
        for signal in RankSignal::ALL {
            let value = model.params.get(signal);
            prop_assert!(value >= 1.0 - max_delta - 1e-12);
            prop_assert!(value <= 1.0 + max_delta + 1e-12);
        }
        prop_assert_eq!(report.applied + report.skipped, events.len());
        prop_assert_eq!(report.explanations.len(), events.len());
        prop_assert_eq!(report.version_after, report.version_before + report.applied as u32);
        let mut reversed = model.clone();
        for _ in 0..report.applied {
            reversed = reversed.revert().expect("every applied step is revertible");
        }
        prop_assert_eq!(reversed, start);
    }
}
