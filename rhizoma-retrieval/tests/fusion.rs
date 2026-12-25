//! Fusion parity with the audited `src/rhizoma/core/fusion.py` and gating
//! semantics from `rhizoma-intelligence`.

use rhizoma_retrieval::{
    DEFAULT_W_KEYWORD, DEFAULT_W_RERANK, DEFAULT_W_SEMANTIC, FusionMode, NEUTRAL_SCORE, RRFFusion,
    RetrievalError, WeightedFusion, fuse, fuse_convex, fuse_gated, fuse_logodds,
    lexical_gate_opens, normalize_convex, normalize_logodds,
};

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn assert_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "score count");
    for (index, (left, right)) in actual.iter().zip(expected).enumerate() {
        assert!(
            close(*left, *right),
            "score[{index}] = {left}, expected {right}"
        );
    }
}

fn assert_scores_tol(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "score count");
    for (index, (left, right)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (left - right).abs() < tolerance,
            "score[{index}] = {left}, expected {right} (+-{tolerance})"
        );
    }
}

#[test]
fn the_default_weights_are_the_audited_split() {
    assert_eq!(
        (DEFAULT_W_KEYWORD, DEFAULT_W_SEMANTIC, DEFAULT_W_RERANK),
        (0.2, 0.5, 0.3)
    );
    let fusion = WeightedFusion::default();
    assert_eq!(fusion.w_keyword, 0.2);
    assert_eq!(fusion.w_semantic, 0.5);
    assert_eq!(fusion.w_rerank, 0.3);
    assert_eq!(fusion.name(), "Weighted(k=0.2, s=0.5, r=0.3)");
}

#[test]
fn weighted_fusion_matches_the_audited_example() {
    // Audited WeightedFusion().fuse([1.0,0.5,0.0],[0.5,1.0,0.2],[0.0,0.0,1.0])
    let fused =
        WeightedFusion::default().fuse(&[1.0, 0.5, 0.0], &[0.5, 1.0, 0.2], &[0.0, 0.0, 1.0]);
    assert_scores(&fused, &[0.45, 0.6, 0.4]);
}

#[test]
fn reciprocal_rank_fusion_matches_the_audited_examples() {
    let rrf = RRFFusion::default();
    assert_eq!(rrf.k, 60);
    assert_eq!(rrf.name(), "RRF(k=60)");
    // Audited RRFFusion().fuse([0.9,0.5,0.1],[0.2,0.8,0.4],[0.1,0.1,0.9])
    assert_scores(
        &rrf.fuse(&[0.9, 0.5, 0.1], &[0.2, 0.8, 0.4], &[0.1, 0.1, 0.9]),
        &[
            0.04839549075403121,
            0.04839549075403121,
            0.04839549075403121,
        ],
    );
    assert!(rrf.fuse(&[], &[], &[]).is_empty());
    // Missing signals carry no rank at all.
    assert_scores(
        &rrf.fuse(&[0.9, 0.5], &[], &[]),
        &[0.01639344262295082, 0.016129032258064516],
    );
}

#[test]
fn normalizers_match_the_audited_examples() {
    assert_scores(&normalize_convex(&[]), &[]);
    assert_scores(
        &normalize_convex(&[1.0, 1.0]),
        &[NEUTRAL_SCORE, NEUTRAL_SCORE],
    );
    assert_scores(&normalize_convex(&[10.0, 20.0, 30.0]), &[0.0, 0.5, 1.0]);

    assert_scores(&normalize_logodds(&[], 1.0).expect("valid k"), &[]);
    assert_scores(
        &normalize_logodds(&[2.0, 2.0], 1.0).expect("valid k"),
        &[NEUTRAL_SCORE, NEUTRAL_SCORE],
    );
    assert_scores_tol(
        &normalize_logodds(&[1.0, 2.0, 3.0], 1.0).expect("valid k"),
        &[0.227103, 0.5, 0.772897],
        1e-6,
    );
    // k <= 0 would reverse or flatten the order: rejected, never silent.
    assert!(matches!(
        normalize_logodds(&[1.0, 2.0], 0.0),
        Err(RetrievalError::InvalidWeight {
            name: "logodds.k",
            ..
        })
    ));
    assert!(matches!(
        normalize_logodds(&[1.0, 2.0], -1.0),
        Err(RetrievalError::InvalidWeight { .. })
    ));
}

#[test]
fn normalizing_and_gated_fusions_match_the_audited_examples() {
    let weights = WeightedFusion::default();
    let keyword = [10.0, 20.0, 30.0];
    let semantic = [0.1, 0.9, 0.5];
    let rerank = [0.0, 0.0, 1.0];

    assert_scores(
        &fuse_convex(&weights, &keyword, &semantic, &rerank),
        &[0.0, 0.6, 0.75],
    );
    assert_scores(
        &fuse_logodds(&weights, &keyword, &semantic, &rerank).expect("valid"),
        &[0.25804329880698185, 0.5855202754841609, 0.6459084008649503],
    );

    // Gated fusion: a confident lexical winner keeps the keyword order; a flat
    // lexical distribution opens the gate to the base fusion.
    let confident = [0.9, 0.1, 0.1];
    let flat = [0.5, 0.5, 0.5];
    let semantic = [0.1, 0.2, 0.3];
    let rerank = [0.0, 0.0, 0.0];
    assert_scores(
        &fuse_gated(
            FusionMode::ReciprocalRank,
            &weights,
            &confident,
            &semantic,
            &rerank,
        )
        .expect("valid"),
        &confident,
    );
    assert_scores(
        &fuse_gated(
            FusionMode::ReciprocalRank,
            &weights,
            &flat,
            &semantic,
            &rerank,
        )
        .expect("valid"),
        &RRFFusion::default().fuse(&flat, &semantic, &rerank),
    );
}

#[test]
fn the_lexical_gate_reports_the_audited_abstention() {
    // The audited `should_use_semantics` thresholds: 0.1 / 0.1.
    assert!(lexical_gate_opens(&[]), "an empty pool needs semantics");
    assert!(
        lexical_gate_opens(&[0.0, 0.0]),
        "a zero top score needs semantics"
    );
    assert!(
        !lexical_gate_opens(&[0.5]),
        "one positive candidate is confident"
    );
    assert!(
        !lexical_gate_opens(&[0.9, 0.1, 0.1]),
        "a clear winner is confident"
    );
    assert!(
        lexical_gate_opens(&[0.5, 0.5, 0.5]),
        "a flat pool is inconclusive"
    );
    assert!(
        lexical_gate_opens(&[0.05, 0.01]),
        "below min_top_score abstains"
    );
}

#[test]
fn fuse_dispatches_every_mode_deterministically() {
    let weights = WeightedFusion::default();
    let keyword = [0.4, 0.8, 0.2];
    let semantic = [0.9, 0.1, 0.5];
    let rerank = [0.3, 0.3, 0.6];
    for mode in [
        FusionMode::Weighted,
        FusionMode::ReciprocalRank,
        FusionMode::KeywordOnly,
        FusionMode::Gated,
        FusionMode::Convex,
        FusionMode::LogOdds,
    ] {
        let first = fuse(mode, &weights, &keyword, &semantic, &rerank).expect("valid");
        let second = fuse(mode, &weights, &keyword, &semantic, &rerank).expect("valid");
        assert_eq!(first, second, "{} is deterministic", mode.as_str());
        assert_eq!(
            first.len(),
            keyword.len(),
            "{} keeps the pool length",
            mode.as_str()
        );
    }
    assert_scores(
        &fuse(
            FusionMode::KeywordOnly,
            &weights,
            &keyword,
            &semantic,
            &rerank,
        )
        .expect("valid"),
        &keyword,
    );
    assert_eq!(FusionMode::Weighted.name(), "Weighted(k=0.2, s=0.5, r=0.3)");
    assert_eq!(FusionMode::ReciprocalRank.name(), "RRF(k=60)");
    assert_eq!(FusionMode::KeywordOnly.name(), "Keyword-Only");
}

#[test]
fn invalid_weighted_weights_are_rejected() {
    assert!(matches!(
        WeightedFusion::new(f64::NAN, 0.5, 0.3),
        Err(RetrievalError::InvalidWeight {
            name: "w_keyword",
            ..
        })
    ));
    assert!(matches!(
        WeightedFusion::new(0.2, 1.5, 0.3),
        Err(RetrievalError::InvalidWeight {
            name: "w_semantic",
            ..
        })
    ));
}
