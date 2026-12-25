//! Property tests: bounds, determinism and roundtrips of the pure scoring layer.

use proptest::prelude::*;
use rhizoma_domain::ConflictVerdict;
use rhizoma_intelligence::{
    CalibrationObservation, FeedbackConfig, FeedbackEvent, FeedbackModel, ImportanceComponent,
    ImportanceInputs, ImportanceScorer, LexicalGate, RankSignal, RankSignals, SignalWeights,
    calibrate_confidence, classify_texts, expected_calibration_error, rank_score,
    should_use_semantics,
};

fn unit() -> impl Strategy<Value = f64> {
    0.0f64..=1.0
}

fn observation() -> impl Strategy<Value = CalibrationObservation> {
    (unit(), any::<bool>()).prop_map(|(confidence, correct)| CalibrationObservation {
        confidence,
        correct,
    })
}

fn component() -> impl Strategy<Value = RankSignal> {
    prop::sample::select(RankSignal::ALL.to_vec())
}

proptest! {
    #[test]
    fn importance_total_is_bounded_and_explained(
        base in unit(),
        age in -100_000i64..100_000_000,
        half_life in 1i64..100_000_000,
        confidence in unit(),
        degree in 0u32..100_000,
        boost in -1.0f64..=1.0,
    ) {
        let scorer = ImportanceScorer::neutral();
        let inputs = ImportanceInputs::new(base)
            .with_age_ms(age)
            .with_half_life_ms(half_life)
            .with_confidence(confidence)
            .with_relation_degree(degree)
            .with_feedback_boost(boost);
        let signal = scorer.score(&inputs);

        prop_assert!((0.0..=1.0).contains(&signal.total), "total {} left [0, 1]", signal.total);
        prop_assert_eq!(signal.terms.len(), ImportanceComponent::ALL.len());
        prop_assert!(signal.missing.is_empty(), "no input was missing");
        let again = scorer.score(&inputs);
        prop_assert_eq!(&signal, &again, "scoring is deterministic");
        let sum: f64 = signal.terms.iter().map(|term| term.contribution).sum();
        prop_assert!((signal.total - sum.clamp(0.0, 1.0)).abs() < 1e-12);
    }

    #[test]
    fn importance_never_panics_on_missing_or_odd_inputs(
        base in prop::option::of(-5.0f64..5.0),
        age in prop::option::of(-10_000i64..10_000_000),
    ) {
        let scorer = ImportanceScorer::neutral();
        let mut inputs = ImportanceInputs::new(0.0);
        inputs.base = base;
        inputs.age_ms = age;
        let signal = scorer.score(&inputs);
        prop_assert!((0.0..=1.0).contains(&signal.total));
        prop_assert_eq!(signal.terms.len(), 5);
    }

    #[test]
    fn rank_score_is_bounded_explained_and_deterministic(
        lexical in prop::option::of(-1.0f64..2.0),
        vector in prop::option::of(-1.0f64..2.0),
        graph in prop::option::of(-1.0f64..2.0),
        temporal in prop::option::of(-1.0f64..2.0),
        weights in (unit(), unit(), unit(), unit()),
    ) {
        let signals = RankSignals {
            lexical,
            vector,
            graph,
            temporal,
        };
        let weights = SignalWeights::new(weights.0, weights.1, weights.2, weights.3)
            .expect("weights in [0, 1] with a positive sum");
        let gate = LexicalGate::default();
        let breakdown = rank_score(&signals, &weights, &gate).expect("valid inputs");

        prop_assert!((0.0..=1.0).contains(&breakdown.total), "total {} left [0, 1]", breakdown.total);
        prop_assert_eq!(breakdown.terms.len(), RankSignal::ALL.len());
        let again = rank_score(&signals, &weights, &gate).expect("valid inputs");
        prop_assert_eq!(&breakdown, &again);
        let lexical_value = signals.lexical.filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0)).unwrap_or(0.0);
        prop_assert_eq!(breakdown.abstained, lexical_value < gate.min_top_score);
        prop_assert_eq!(
            breakdown.abstain_reason.is_some(),
            breakdown.abstained,
            "a reason accompanies exactly the abstentions"
        );
    }

    #[test]
    fn the_lexical_gate_is_deterministic_and_total(scores in prop::collection::vec(-2.0f64..2.0, 0..8)) {
        let first = should_use_semantics(&scores, 0.1, 0.1);
        let second = should_use_semantics(&scores, 0.1, 0.1);
        prop_assert_eq!(first, second);
        let gate = LexicalGate::default();
        prop_assert_eq!(first, gate.should_use_semantics(&scores));
        if scores.is_empty() {
            prop_assert!(first);
        }
    }

    #[test]
    fn ece_and_calibration_are_bounded_and_deterministic(
        observations in prop::collection::vec(observation(), 0..12),
        raw in unit(),
        n_bins in 1usize..12,
    ) {
        let ece = expected_calibration_error(&observations, n_bins).expect("valid observations");
        prop_assert!((0.0..=1.0).contains(&ece), "ece {ece} left [0, 1]");
        prop_assert_eq!(ece, expected_calibration_error(&observations, n_bins).expect("valid"));

        let calibrated = calibrate_confidence(raw, &observations, n_bins).expect("valid");
        prop_assert!((0.0..=1.0).contains(&calibrated));
        prop_assert_eq!(
            calibrated,
            calibrate_confidence(raw, &observations, n_bins).expect("valid")
        );
    }

    #[test]
    fn feedback_apply_stays_bounded_and_reverts_exactly(
        steps in prop::collection::vec((component(), -3.0f64..=3.0), 0..8),
        learning_rate in 0.01f64..=1.0,
        max_delta in 0.0f64..0.9,
    ) {
        let config = FeedbackConfig::new(learning_rate, max_delta).expect("valid config");
        let neutral = FeedbackModel::neutral();
        let mut model = neutral.clone();
        for (index, (signal, usefulness)) in steps.iter().enumerate() {
            let event = FeedbackEvent {
                query: "q".to_string(),
                plan_id: "p".to_string(),
                record_id: "r".to_string(),
                component: *signal,
                score_before: 0.5,
                usefulness: *usefulness,
                actor: None,
                at_ms: index as i64,
            };
            model = model.apply(&event, &config).expect("valid event");
            prop_assert_eq!(model.version as usize, index + 1);
            for parameter_signal in RankSignal::ALL {
                let parameter = model.params.get(parameter_signal);
                prop_assert!(
                    parameter >= 1.0 - config.max_delta - 1e-12
                        && parameter <= 1.0 + config.max_delta + 1e-12,
                    "parameter {parameter} left the bound"
                );
            }
        }
        let reverted = {
            let mut current = model.clone();
            while let Some(previous) = current.revert() {
                current = previous;
            }
            current
        };
        prop_assert_eq!(reverted, neutral, "reverting every step restores the neutral model");
    }

    #[test]
    fn contradiction_classification_is_total_and_deterministic(
        earlier in ".{0,40}",
        later in ".{0,40}",
    ) {
        let first = classify_texts(&earlier, &later);
        let second = classify_texts(&earlier, &later);
        prop_assert_eq!(&first, &second);
        prop_assert!(ConflictVerdict::ALL.contains(&first.verdict));
        prop_assert!(first.weight == 0.0 || first.weight == 1.0);
    }
}
