//! Importance scoring: bounded total, explainable terms, missing-input
//! neutrality, injected-age recency and validated weights (ADR §2.8).

use rhizoma_intelligence::{
    DEFAULT_RECENCY_HALF_LIFE_MS, IMPORTANCE_FORMULA_VERSION, ImportanceComponent,
    ImportanceInputs, ImportanceScorer, ImportanceWeights, IntelligenceError, recency_factor,
};

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

#[test]
fn the_score_explains_every_component_and_its_total() {
    let scorer = ImportanceScorer::neutral();
    let inputs = ImportanceInputs::new(0.8)
        .with_age_ms(0)
        .with_confidence(0.9)
        .with_relation_degree(3)
        .with_feedback_boost(0.5);
    let signal = scorer.score(&inputs);

    assert_eq!(signal.formula_version, IMPORTANCE_FORMULA_VERSION);
    assert_eq!(signal.missing, Vec::<ImportanceComponent>::new());
    assert_eq!(
        signal.terms.len(),
        5,
        "one term per component, no omissions"
    );
    let components: Vec<ImportanceComponent> =
        signal.terms.iter().map(|term| term.component).collect();
    assert_eq!(components, ImportanceComponent::ALL.to_vec());

    let values: Vec<f64> = signal.terms.iter().map(|term| term.value).collect();
    assert!(close(values[0], 0.8), "base passes through");
    assert!(close(values[1], 1.0), "age zero is undecayed");
    assert!(close(values[2], 0.9), "confidence passes through");
    assert!(
        close(values[3], 0.75),
        "relation degree saturates as d/(1+d)"
    );
    assert!(close(values[4], 0.5), "feedback boost is signed");

    let weights: Vec<f64> = signal.terms.iter().map(|term| term.weight).collect();
    assert_eq!(
        weights,
        vec![0.4, 0.2, 0.2, 0.1, 0.1],
        "default weights, in component order"
    );
    for term in &signal.terms {
        assert!(close(term.contribution, term.weight * term.value));
    }
    // 0.4*0.8 + 0.2*1.0 + 0.2*0.9 + 0.1*0.75 + 0.1*0.5
    assert!(
        close(signal.total, 0.825),
        "total is the sum of contributions"
    );
}

#[test]
fn a_missing_input_is_flagged_and_scored_with_its_neutral_value() {
    let scorer = ImportanceScorer::neutral();
    let signal = scorer.score(&ImportanceInputs::new(0.5));

    assert_eq!(
        signal.missing,
        vec![
            ImportanceComponent::Recency,
            ImportanceComponent::Confidence,
            ImportanceComponent::RelationDegree,
            ImportanceComponent::Feedback,
        ],
        "every absent input is reported, in component order"
    );
    let recency = signal
        .terms
        .iter()
        .find(|term| term.component == ImportanceComponent::Recency)
        .expect("recency term is always present");
    assert_eq!(recency.value, 1.0, "missing recency is neutral (fresh)");
    let confidence = signal
        .terms
        .iter()
        .find(|term| term.component == ImportanceComponent::Confidence)
        .expect("confidence term is always present");
    assert_eq!(confidence.value, 0.5, "missing confidence is neutral 0.5");
    // 0.4*0.5 + 0.2*1.0 + 0.2*0.5 + 0.1*0.0 + 0.1*0.0
    assert!(close(signal.total, 0.5));
}

#[test]
fn recency_decays_by_the_injected_age_and_half_life() {
    assert_eq!(recency_factor(0, DEFAULT_RECENCY_HALF_LIFE_MS), 1.0);
    assert_eq!(
        recency_factor(-5_000, DEFAULT_RECENCY_HALF_LIFE_MS),
        1.0,
        "future-dated evidence never decays"
    );
    assert!(
        close(
            recency_factor(DEFAULT_RECENCY_HALF_LIFE_MS, DEFAULT_RECENCY_HALF_LIFE_MS),
            0.5
        ),
        "one half-life is worth half"
    );
    assert_eq!(
        recency_factor(1_000, 0),
        0.0,
        "a non-positive half-life forgets any positive age"
    );
    assert!(close(
        recency_factor(
            2 * DEFAULT_RECENCY_HALF_LIFE_MS,
            DEFAULT_RECENCY_HALF_LIFE_MS
        ),
        0.25
    ));

    let scorer = ImportanceScorer::neutral();
    let fresh = scorer.score(&ImportanceInputs::new(0.0).with_age_ms(0));
    let old = scorer.score(
        &ImportanceInputs::new(0.0)
            .with_age_ms(DEFAULT_RECENCY_HALF_LIFE_MS)
            .with_half_life_ms(DEFAULT_RECENCY_HALF_LIFE_MS),
    );
    assert!(
        old.total < fresh.total,
        "an older record never scores above a fresh one"
    );
}

#[test]
fn the_total_is_clamped_to_the_unit_interval() {
    let scorer = ImportanceScorer::new(ImportanceWeights::new(1.0, 1.0, 1.0, 1.0, 1.0).unwrap())
        .expect("valid weights");
    let high = scorer.score(
        &ImportanceInputs::new(1.0)
            .with_age_ms(0)
            .with_confidence(1.0)
            .with_relation_degree(u32::MAX)
            .with_feedback_boost(1.0),
    );
    assert_eq!(high.total, 1.0, "the total cannot exceed 1");

    let low = scorer.score(
        &ImportanceInputs::new(0.0)
            .with_age_ms(1_000_000)
            .with_half_life_ms(1)
            .with_confidence(0.0)
            .with_relation_degree(0)
            .with_feedback_boost(-1.0),
    );
    assert_eq!(low.total, 0.0, "the total cannot fall below 0");
}

#[test]
fn non_finite_inputs_are_missing_not_errors() {
    let scorer = ImportanceScorer::neutral();
    let signal = scorer.score(
        &ImportanceInputs::new(f64::NAN)
            .with_confidence(f64::INFINITY)
            .with_feedback_boost(f64::NEG_INFINITY),
    );
    assert_eq!(
        signal.missing,
        vec![
            ImportanceComponent::Base,
            ImportanceComponent::Recency,
            ImportanceComponent::Confidence,
            ImportanceComponent::RelationDegree,
            ImportanceComponent::Feedback,
        ],
        "non-finite inputs are reported as missing, like absent ones"
    );
    assert!((0.0..=1.0).contains(&signal.total));
}

#[test]
fn malformed_weights_are_rejected_with_the_offending_name() {
    let negative =
        ImportanceWeights::new(-0.1, 0.2, 0.2, 0.1, 0.1).expect_err("negative weight is refused");
    assert!(matches!(
        negative,
        IntelligenceError::InvalidWeight {
            name: "base",
            reason: "weight must be within [0, 1]",
            ..
        }
    ));
    let nan = ImportanceWeights {
        base: f64::NAN,
        ..ImportanceWeights::default()
    };
    assert!(matches!(
        nan.validate().expect_err("NaN weight is refused"),
        IntelligenceError::InvalidWeight {
            name: "base",
            reason: "weight must be finite",
            ..
        }
    ));
    let zero = ImportanceWeights::new(0.0, 0.0, 0.0, 0.0, 0.0).expect_err("all-zero weights");
    assert!(matches!(
        zero,
        IntelligenceError::InvalidWeight {
            name: "total",
            reason: "weights must not all be zero",
            ..
        }
    ));
    assert!(matches!(
        ImportanceScorer::new(ImportanceWeights {
            base: -1.0,
            ..ImportanceWeights::default()
        })
        .expect_err("scorer validates its weights"),
        IntelligenceError::InvalidWeight { name: "base", .. }
    ));
}

#[test]
fn scoring_is_deterministic_and_neutral_matches_the_default_weights() {
    let scorer = ImportanceScorer::neutral();
    assert_eq!(*scorer.weights(), ImportanceWeights::default());
    let inputs = ImportanceInputs::new(0.42)
        .with_age_ms(123_456)
        .with_confidence(0.77)
        .with_relation_degree(5)
        .with_feedback_boost(-0.25);
    let first = scorer.score(&inputs);
    let second = scorer.score(&inputs);
    assert_eq!(first, second, "same inputs, same signal, no clock");
}
