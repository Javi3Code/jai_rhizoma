//! Composite rank scoring, explainable breakdown, abstention and the audited
//! lexical gate port (`gating.should_use_semantics`).

use rhizoma_intelligence::{
    AbstainReason, IntelligenceError, LexicalGate, RANK_FORMULA_VERSION, RankSignal, RankSignals,
    ScoreBreakdown, SignalWeights, rank_score, should_use_semantics,
};

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn balanced() -> SignalWeights {
    SignalWeights::new(0.25, 0.25, 0.25, 0.25).expect("valid weights")
}

#[test]
fn the_breakdown_explains_every_signal_and_its_weighted_total() {
    let signals = RankSignals::new()
        .with_lexical(0.8)
        .with_vector(0.6)
        .with_graph(0.4)
        .with_temporal(0.2);
    let gate = LexicalGate::default();
    let breakdown = rank_score(&signals, &balanced(), &gate).expect("valid inputs");

    assert_eq!(breakdown.formula_version, RANK_FORMULA_VERSION);
    assert!(
        !breakdown.abstained,
        "a strong lexical signal does not abstain"
    );
    assert_eq!(breakdown.abstain_reason, None);
    assert_eq!(breakdown.missing, Vec::<RankSignal>::new());
    let order: Vec<RankSignal> = breakdown.terms.iter().map(|t| t.signal).collect();
    assert_eq!(
        order,
        RankSignal::ALL.to_vec(),
        "terms follow the fixed order"
    );

    let contributions: Vec<f64> = breakdown.terms.iter().map(|t| t.contribution).collect();
    assert_eq!(contributions, vec![0.2, 0.15, 0.1, 0.05]);
    assert!(close(breakdown.total, 0.5));
    for term in &breakdown.terms {
        assert!(close(term.contribution, term.weight * term.value));
    }
}

#[test]
fn the_default_weights_reproduce_the_audited_split() {
    let weights = SignalWeights::default();
    assert_eq!(
        (
            weights.lexical,
            weights.vector,
            weights.graph,
            weights.temporal
        ),
        (0.2, 0.5, 0.3, 0.0),
        "keyword 0.2 / semantic 0.5 / third signal 0.3, temporal opt-in"
    );
    weights.validate().expect("defaults are valid");

    let signals = RankSignals::new()
        .with_lexical(0.5)
        .with_vector(0.4)
        .with_graph(0.6);
    let breakdown = rank_score(&signals, &weights, &LexicalGate::default()).expect("valid");
    // 0.2*0.5 + 0.5*0.4 + 0.3*0.6 + 0.0
    assert!(close(breakdown.total, 0.48));
    let temporal = breakdown
        .terms
        .iter()
        .find(|t| t.signal == RankSignal::Temporal)
        .expect("every signal has a term");
    assert_eq!(temporal.value, 0.0);
    assert_eq!(temporal.weight, 0.0);
}

#[test]
fn missing_signals_are_listed_and_contribute_zero() {
    let signals = RankSignals::new().with_vector(0.5);
    let breakdown =
        rank_score(&signals, &SignalWeights::default(), &LexicalGate::default()).expect("valid");
    assert_eq!(
        breakdown.missing,
        vec![RankSignal::Lexical, RankSignal::Graph, RankSignal::Temporal],
        "every absent signal is reported, in fixed order"
    );
    assert!(close(breakdown.total, 0.25), "0.5 * 0.5");
    assert_eq!(breakdown.terms.len(), 4, "each signal keeps a term");
    for term in &breakdown.terms {
        if breakdown.missing.contains(&term.signal) {
            assert_eq!(term.value, 0.0);
            assert_eq!(term.contribution, 0.0);
        }
    }
}

#[test]
fn a_non_finite_signal_is_treated_as_missing() {
    let signals = RankSignals::new().with_lexical(f64::NAN).with_vector(0.5);
    let breakdown = rank_score(&signals, &SignalWeights::default(), &LexicalGate::default())
        .expect("a malformed signal is not an error");
    assert!(breakdown.missing.contains(&RankSignal::Lexical));
    assert!((0.0..=1.0).contains(&breakdown.total));
}

#[test]
fn abstention_triggers_below_the_minimum_lexical_top_score() {
    let gate = LexicalGate::default();
    let weights = SignalWeights::default();

    let weak =
        rank_score(&RankSignals::new().with_lexical(0.05), &weights, &gate).expect("valid inputs");
    assert!(weak.abstained);
    assert_eq!(weak.abstain_reason, Some(AbstainReason::LowLexicalSignal));
    assert!(
        weak.total > 0.0,
        "abstention is a flag and never zeroes the score"
    );

    let boundary =
        rank_score(&RankSignals::new().with_lexical(0.1), &weights, &gate).expect("valid inputs");
    assert!(
        !boundary.abstained,
        "a top score exactly at the threshold is not low"
    );

    let absent = rank_score(&RankSignals::new(), &weights, &gate).expect("valid inputs");
    assert!(absent.abstained, "no lexical signal at all abstains");
}

#[test]
fn malformed_weights_and_gates_are_rejected() {
    let gate = LexicalGate::default();
    let signals = RankSignals::new().with_lexical(0.5);

    assert!(matches!(
        rank_score(
            &signals,
            &SignalWeights {
                lexical: -0.1,
                ..SignalWeights::default()
            },
            &gate
        )
        .expect_err("negative weight is refused"),
        IntelligenceError::InvalidWeight {
            name: "lexical",
            reason: "weight must be within [0, 1]",
            ..
        }
    ));
    assert!(matches!(
        rank_score(
            &signals,
            &SignalWeights {
                vector: f64::NAN,
                ..SignalWeights::default()
            },
            &gate
        )
        .expect_err("NaN weight is refused"),
        IntelligenceError::InvalidWeight {
            name: "vector",
            reason: "weight must be finite",
            ..
        }
    ));
    assert!(matches!(
        SignalWeights::new(0.0, 0.0, 0.0, 0.0).expect_err("all-zero weights are refused"),
        IntelligenceError::InvalidWeight {
            name: "total",
            reason: "weights must not all be zero",
            ..
        }
    ));
    assert!(matches!(
        LexicalGate::new(-0.1, 0.1).expect_err("negative margin is refused"),
        IntelligenceError::InvalidValue {
            name: "min_margin",
            ..
        }
    ));
    assert!(matches!(
        LexicalGate::new(0.1, f64::NAN).expect_err("NaN threshold is refused"),
        IntelligenceError::InvalidValue {
            name: "min_top_score",
            ..
        }
    ));
    assert!(matches!(
        rank_score(
            &signals,
            &SignalWeights::default(),
            &LexicalGate {
                min_margin: 0.1,
                min_top_score: 2.0
            }
        )
        .expect_err("an out-of-range gate is refused"),
        IntelligenceError::InvalidValue {
            name: "min_top_score",
            ..
        }
    ));
}

#[test]
fn the_total_is_clamped_to_the_unit_interval() {
    let weights = SignalWeights::new(1.0, 1.0, 1.0, 1.0).expect("valid weights");
    let signals = RankSignals::new()
        .with_lexical(1.0)
        .with_vector(1.0)
        .with_graph(1.0)
        .with_temporal(1.0);
    let breakdown = rank_score(&signals, &weights, &LexicalGate::default()).expect("valid inputs");
    assert_eq!(breakdown.total, 1.0, "the weighted sum is clamped to 1");
}

#[test]
fn the_lexical_gate_is_the_audited_should_use_semantics() {
    // Audited `gating.should_use_semantics` semantics, case by case.
    assert!(
        should_use_semantics(&[], 0.1, 0.1),
        "an empty pool needs semantics"
    );
    assert!(
        should_use_semantics(&[0.0], 0.1, 0.1),
        "a non-positive top score needs semantics"
    );
    assert!(
        should_use_semantics(&[0.0, 0.0], 0.1, 0.1),
        "an all-zero pool needs semantics"
    );
    assert!(
        !should_use_semantics(&[0.5], 0.1, 0.1),
        "a single positive candidate is confident"
    );
    assert!(
        should_use_semantics(&[0.09, 0.0], 0.1, 0.1),
        "a top score below min_top_score is not confident"
    );
    assert!(
        !should_use_semantics(&[0.12, 0.0], 0.1, 0.1),
        "a clear winner above both thresholds is confident"
    );
    assert!(
        should_use_semantics(&[0.12, 0.1], 0.1, 0.1),
        "a margin below min_margin is not confident"
    );
    assert!(
        !should_use_semantics(&[1.0, 0.9, 0.9], 0.1, 0.1),
        "a margin exactly at min_margin is confident (>=)"
    );
    assert!(
        !should_use_semantics(&[0.5, 0.3, 0.3], 0.1, 0.1),
        "the margin is measured against the mean of the others"
    );
    assert!(
        should_use_semantics(&[0.5, 0.4], 0.2, 0.1),
        "a custom min_margin is honoured"
    );
    assert!(
        should_use_semantics(&[0.5, 0.4], 0.1, 0.1),
        "the audited float arithmetic is kept: 0.5 - 0.4 is just below 0.1"
    );
    assert!(
        !should_use_semantics(&[0.6, 0.4], 0.1, 0.1),
        "a clear margin passes the default threshold"
    );
}

#[test]
fn the_gate_type_exposes_the_same_decision_and_the_abstention() {
    let gate = LexicalGate::default();
    assert_eq!(gate.min_margin, 0.1);
    assert_eq!(gate.min_top_score, 0.1);
    assert!(!gate.should_use_semantics(&[0.12, 0.0]));
    assert!(gate.should_use_semantics(&[0.12, 0.1]));
    assert!(gate.abstains(&[]), "no lexical signal abstains");
    assert!(gate.abstains(&[0.09]), "below min_top_score abstains");
    assert!(!gate.abstains(&[0.1]), "exactly at the threshold does not");
    let breakdown: ScoreBreakdown = rank_score(
        &RankSignals::new().with_lexical(0.4),
        &SignalWeights::default(),
        &gate,
    )
    .expect("valid inputs");
    assert!(!breakdown.abstained);
    assert_eq!(breakdown.formula_version, RANK_FORMULA_VERSION);
}
