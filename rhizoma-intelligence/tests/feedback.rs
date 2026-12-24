//! The reversible feedback model (ADR §6.7): bounded multiplicative nudges,
//! neutral by default, exact undo, no training.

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
    assert_eq!(low.params, minus_one.params, "usefulness below -1 reads as -1");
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
    assert_eq!(back_to_neutral, neutral, "apply/revert is an exact roundtrip");
    assert!(back_to_neutral.is_neutral());
    assert_eq!(back_to_neutral.revert(), None, "nothing left to revert");
    assert_eq!(second.version, 2, "revert never mutates the model it undoes");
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
    let a = FeedbackModel::neutral().apply(&event, &config).expect("valid");
    let b = FeedbackModel::neutral().apply(&event, &config).expect("valid");
    assert_eq!(a, b, "no randomness, no clock: same event, same model");

    assert_eq!(a.scale(RankSignal::Temporal, f64::NAN), 0.0);
    assert_eq!(a.scale(RankSignal::Temporal, f64::INFINITY), 0.0);
}
