//! The adaptive filtering stage (M3, absorption-promotion-2027-01 T3):
//! formula exactness of `τ(q) = max(τ_min, μ_s − α·σ_s)`, the inclusive
//! boundary, validation, the engine wiring (default-off byte identity, loud
//! rejection of a bypassed invalid config, determinism, empty and
//! single-candidate pools) and the cascade into the audited dedup rule, over
//! the remapped survivor pool when the adaptive stage actually drops.
//!
//! The formula is the source paper's (arxiv 2612.39410, handoff M:406); the
//! paper's figures stay paper claims and are never local measurements here.

mod common;

use rhizoma_domain::{DegradedReason, FixedClock, MemoryId, MemoryKind, Timestamp};
use rhizoma_retrieval::adaptive;
use rhizoma_retrieval::{
    AdaptiveFilterConfig, Capabilities, DEFAULT_ALPHA, DEFAULT_TAU_MIN, DedupCandidate,
    DedupConfig, RecordSet, RetrievalError, Retriever, RulePlanSelector, SearchHit, SearchRequest,
    adaptive_threshold, find_duplicates, keep_indices,
};

use common::{BagEmbedder, OrderReranker, SteppingClock, TableVectors, candidate, id};

fn cfg(tau_min: f64, alpha: f64) -> AdaptiveFilterConfig {
    AdaptiveFilterConfig::new(tau_min, alpha).expect("valid parameters")
}

fn dedup_candidate(raw_id: &str, content: &str, hybrid_score: f64) -> DedupCandidate {
    DedupCandidate {
        id: MemoryId::new(raw_id).expect("valid memory id"),
        content: content.to_string(),
        hybrid_score,
    }
}

#[test]
fn the_threshold_is_the_documented_formula() {
    // A pool whose mean and population std are exact: μ = 0.5, σ = 0.5.
    let scores = [0.0_f64, 1.0];
    // μ branch: τ = max(0.0, 0.5 − 0.5·0.5) = 0.25.
    assert_eq!(
        adaptive_threshold(&scores, &cfg(0.0, 0.5)).expect("valid"),
        0.25
    );
    // τ_min branch: τ = max(0.1, 0.5 − 1.0·0.5) = max(0.1, 0.0) = 0.1.
    assert_eq!(
        adaptive_threshold(&scores, &cfg(DEFAULT_TAU_MIN, 1.0)).expect("valid"),
        0.1
    );
    // The floor wins over a negative offset: τ = max(0.3, 0.5 − 2.0·0.5) = 0.3.
    assert_eq!(
        adaptive_threshold(&scores, &cfg(0.3, 2.0)).expect("valid"),
        0.3
    );
    // A three-score pool: μ = 0.5, population variance = 1/6 (the audited
    // tiering estimator: squared deviations over n, never n−1).
    let three = [0.0_f64, 0.5, 1.0];
    let expected = 0.5 - (1.0_f64 / 6.0).sqrt();
    let got = adaptive_threshold(&three, &cfg(0.0, 1.0)).expect("valid");
    assert!(
        (got - expected).abs() < 1e-12,
        "τ = {got}, expected μ − σ = {expected}"
    );
    // The documented defaults: the audited abstention floor and one sigma.
    assert_eq!(DEFAULT_TAU_MIN, 0.1);
    assert_eq!(DEFAULT_ALPHA, 1.0);
    let default = AdaptiveFilterConfig::default();
    assert_eq!(default.tau_min, DEFAULT_TAU_MIN);
    assert_eq!(default.alpha, DEFAULT_ALPHA);
}

#[test]
fn validation_rejects_unusable_parameters() {
    assert!(matches!(
        AdaptiveFilterConfig::new(f64::NAN, 1.0),
        Err(RetrievalError::InvalidTauMin { .. })
    ));
    assert!(matches!(
        AdaptiveFilterConfig::new(-0.1, 1.0),
        Err(RetrievalError::InvalidTauMin { value }) if value == -0.1
    ));
    assert!(matches!(
        AdaptiveFilterConfig::new(1.5, 1.0),
        Err(RetrievalError::InvalidTauMin { value }) if value == 1.5
    ));
    assert!(matches!(
        AdaptiveFilterConfig::new(0.1, f64::NAN),
        Err(RetrievalError::InvalidAlpha { .. })
    ));
    assert!(matches!(
        AdaptiveFilterConfig::new(0.1, -1.0),
        Err(RetrievalError::InvalidAlpha { value }) if value == -1.0
    ));
    // The documented bounds are accepted: floor in [0, 1], multiplier ≥ 0.
    assert!(AdaptiveFilterConfig::new(0.0, 0.0).is_ok());
    assert!(AdaptiveFilterConfig::new(1.0, 3.0).is_ok());
    // A config that bypassed the constructor is refused at the threshold too.
    let bypassed = AdaptiveFilterConfig {
        tau_min: f64::NAN,
        alpha: 1.0,
    };
    assert!(adaptive_threshold(&[0.5], &bypassed).is_err());
}

#[test]
fn the_boundary_is_inclusive_and_below_threshold_drops() {
    // Exact binary pool: μ = 0.5 ((0.25 + 0.5 + 0.75) / 3).
    let scores = [0.25_f64, 0.5, 0.75];
    // α = 0 → τ = max(τ_min, μ): the floor at 0 drops only the below-mean
    // score; the mean itself survives the inclusive boundary.
    assert_eq!(
        adaptive::keep_indices(&scores, &cfg(0.0, 0.0)).expect("valid"),
        vec![1, 2]
    );
    // At-threshold survives (inclusive boundary): τ_min = μ = 0.5.
    assert_eq!(
        adaptive::keep_indices(&scores, &cfg(0.5, 0.0)).expect("valid"),
        vec![1, 2]
    );
    // Just above the at-threshold score drops it too.
    assert_eq!(
        adaptive::keep_indices(&scores, &cfg(0.51, 0.0)).expect("valid"),
        vec![2]
    );
    // An empty pool has no distribution: the floor is the threshold and
    // nothing can drop.
    assert_eq!(adaptive_threshold(&[], &cfg(0.5, 1.0)).expect("valid"), 0.5);
    assert_eq!(
        adaptive::keep_indices(&[], &cfg(0.5, 1.0)).expect("valid"),
        Vec::<usize>::new()
    );
    // A single candidate: σ = 0, so τ = max(τ_min, μ) = max(τ_min, score):
    // it survives at or above the floor and drops below it.
    assert_eq!(
        adaptive::keep_indices(&[0.3], &cfg(0.1, 1.0)).expect("valid"),
        vec![0]
    );
    assert_eq!(
        adaptive::keep_indices(&[0.05], &cfg(0.1, 1.0)).expect("valid"),
        Vec::<usize>::new()
    );
}

#[test]
fn the_stage_feeds_the_audited_dedup_rule() {
    // A/B are the same sentence with different scores; C is distinct and low.
    let pool = [
        dedup_candidate("a", "el servidor reinicia la cache automaticamente", 0.9),
        dedup_candidate("b", "el servidor reinicia la cache automaticamente", 0.85),
        dedup_candidate("c", "grafos y relaciones del proyecto", 0.3),
    ];
    let scores: Vec<f64> = pool.iter().map(|entry| entry.hybrid_score).collect();
    // α = 0, τ_min = 0 → τ = μ ≈ 0.683: C (0.3) drops, A and B stay.
    let kept = adaptive::keep_indices(&scores, &cfg(0.0, 0.0)).expect("valid");
    assert_eq!(kept, vec![0, 1]);
    let filtered: Vec<DedupCandidate> = kept.iter().map(|&index| pool[index].clone()).collect();
    // The audited dedup rule collapses the identical pair; the higher score
    // wins. No rule is duplicated or weakened here — the stage feeds the
    // existing audited rule.
    let groups = find_duplicates(&filtered, &DedupConfig::default()).expect("valid config");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].winner_id, id("a"));
    assert_eq!(groups[0].suppressed_ids, vec![id("b")]);
    assert_eq!(
        keep_indices(&filtered, &DedupConfig::default()).expect("valid"),
        vec![0]
    );
}

#[test]
fn the_engine_stage_is_off_by_default_and_filters_when_enabled() {
    let records = RecordSet::new(vec![
        candidate("r1", "el servidor reinicia la cache", MemoryKind::Semantic).with_title("cache"),
        candidate(
            "r2",
            "el servidor reinicia la cache lentamente",
            MemoryKind::Semantic,
        ),
    ]);
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = TableVectors::new(vec![
        (id("r1"), vec![1.5, 1.0, 0.0]),
        (id("r2"), vec![1.5, 1.0, 0.0]),
    ]);
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: Some(&reranker),
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };

    // Default: no adaptive stage in the trace at all; both hits answer.
    let without = retriever.search(&SearchRequest::new("servidor cache"));
    assert_eq!(without.results.len(), 2);
    assert!(
        without
            .plan_trace
            .stages
            .iter()
            .all(|stage| stage.stage != "adaptive"),
        "the default trace carries no adaptive stage"
    );

    // α = 0, τ_min = 0 → τ = μ = (1.0 + 0.97) / 2: the 0.97 candidate drops
    // and the top candidate survives (the audited fixture scores).
    let with =
        retriever.search(&SearchRequest::new("servidor cache").with_adaptive_filter(cfg(0.0, 0.0)));
    assert_eq!(with.results.len(), 1);
    assert_eq!(with.results[0].id, id("r1"));
    let stage = with
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "adaptive")
        .expect("the adaptive stage ran");
    assert!(stage.ran);
    assert_eq!(stage.candidates_in, 2);
    assert_eq!(stage.candidates_out, 1);
}

#[test]
fn a_bypassed_invalid_config_is_rejected_loudly_and_keeps_the_default_pool() {
    let records = RecordSet::new(vec![
        candidate("r1", "el servidor reinicia la cache", MemoryKind::Semantic),
        candidate(
            "r2",
            "el servidor reinicia la cache lentamente",
            MemoryKind::Semantic,
        ),
    ]);
    let clock = FixedClock::new(Timestamp::from_millis(1_000).expect("valid timestamp"));
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };

    // The default search: no adaptive stage in the trace, both hits answer,
    // and fusion is not degraded.
    let default = retriever.search(&SearchRequest::new("servidor cache"));
    assert_eq!(default.results.len(), 2);
    assert!(
        default
            .plan_trace
            .stages
            .iter()
            .all(|stage| stage.stage != "adaptive"),
        "the default trace carries no adaptive stage"
    );
    assert!(
        !default
            .plan_trace
            .degraded_reasons
            .contains(&DegradedReason::DegradedFusion),
        "the default search does not degrade fusion"
    );

    // A config that bypassed the validated constructor (a NAN floor) is
    // refused at the engine: the pool stays exactly the default pool and the
    // rejection is reported loudly — a traced adaptive stage that did not
    // run, a note naming the rejection, and the fusion degraded reason. The
    // per-hit degradation stamp is reporting, not pool content: the default
    // rows carry the keyword-floor reason, the rejected rows the fusion
    // rejection — the loud report also reaches the hits themselves.
    let bypassed = AdaptiveFilterConfig {
        tau_min: f64::NAN,
        alpha: 1.0,
    };
    let rejected =
        retriever.search(&SearchRequest::new("servidor cache").with_adaptive_filter(bypassed));
    let pool = |hits: &[SearchHit]| {
        hits.iter()
            .map(|hit| {
                (
                    hit.id.clone(),
                    hit.title.clone(),
                    hit.content.clone(),
                    hit.keyword_score,
                    hit.semantic_score,
                    hit.rerank_score,
                    hit.fusion_score,
                    hit.hybrid_score,
                    hit.provider.clone(),
                    hit.tier,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(pool(&rejected.results), pool(&default.results));
    assert!(
        default
            .results
            .iter()
            .all(|hit| hit.degraded_reason == Some(DegradedReason::NoSemanticProvider)),
        "the default rows carry the keyword-floor reason"
    );
    assert!(
        rejected
            .results
            .iter()
            .all(|hit| hit.degraded_reason == Some(DegradedReason::DegradedFusion)),
        "the rejected rows carry the fusion rejection"
    );
    let stage = rejected
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "adaptive")
        .expect("the adaptive stage is traced even when rejected");
    assert!(!stage.ran);
    assert_eq!(stage.candidates_in, stage.candidates_out);
    assert!(
        stage
            .note
            .as_deref()
            .is_some_and(|note| note.contains("rejected")),
        "the rejection note names the rejection: {:?}",
        stage.note
    );
    assert_eq!(
        rejected.degraded_reason,
        Some(DegradedReason::DegradedFusion)
    );
    assert!(
        rejected
            .plan_trace
            .degraded_reasons
            .contains(&DegradedReason::DegradedFusion)
    );
}

#[test]
fn the_rejection_note_names_the_rejected_parameter() {
    let records = RecordSet::new(vec![
        candidate("r1", "el servidor reinicia la cache", MemoryKind::Semantic),
        candidate(
            "r2",
            "el servidor reinicia la cache lentamente",
            MemoryKind::Semantic,
        ),
    ]);
    let clock = FixedClock::new(Timestamp::from_millis(1_000).expect("valid timestamp"));
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let default = retriever.search(&SearchRequest::new("servidor cache"));
    let pool = |hits: &[SearchHit]| {
        hits.iter()
            .map(|hit| (hit.id.clone(), hit.hybrid_score))
            .collect::<Vec<_>>()
    };
    let rejected_stage = |result: &rhizoma_retrieval::SearchResult| {
        result
            .plan_trace
            .stages
            .iter()
            .find(|stage| stage.stage == "adaptive")
            .expect("the adaptive stage is traced even when rejected")
            .note
            .clone()
            .expect("the rejected stage carries a note")
    };

    // A bypassed invalid floor (tau_min = -0.1): the note names the floor
    // parameter, never the multiplier, and the loud rejection keeps every
    // other guarantee of the rejection contract.
    let bypassed_floor = AdaptiveFilterConfig {
        tau_min: -0.1,
        alpha: 1.0,
    };
    let floor_result = retriever
        .search(&SearchRequest::new("servidor cache").with_adaptive_filter(bypassed_floor));
    assert_eq!(pool(&floor_result.results), pool(&default.results));
    let floor_note = rejected_stage(&floor_result);
    assert!(
        floor_note.contains("tau_min"),
        "the rejection note names the floor parameter: {floor_note}"
    );
    assert!(
        !floor_note.contains("alpha"),
        "the floor rejection does not name the multiplier: {floor_note}"
    );
    assert_eq!(
        floor_result.degraded_reason,
        Some(DegradedReason::DegradedFusion)
    );

    // A bypassed invalid multiplier (alpha = -1): the note names the sigma
    // multiplier, never the floor parameter.
    let bypassed_alpha = AdaptiveFilterConfig {
        tau_min: 0.1,
        alpha: -1.0,
    };
    let alpha_result = retriever
        .search(&SearchRequest::new("servidor cache").with_adaptive_filter(bypassed_alpha));
    assert_eq!(pool(&alpha_result.results), pool(&default.results));
    let alpha_note = rejected_stage(&alpha_result);
    assert!(
        alpha_note.contains("alpha"),
        "the rejection note names the multiplier parameter: {alpha_note}"
    );
    assert!(
        !alpha_note.contains("tau_min"),
        "the multiplier rejection does not name the floor: {alpha_note}"
    );
    assert_eq!(
        alpha_result.degraded_reason,
        Some(DegradedReason::DegradedFusion)
    );
}

#[test]
fn the_stage_cascades_into_dedup_over_the_filtered_pool() {
    let records = RecordSet::new(vec![
        candidate(
            "dup-high",
            "el servidor reinicia la cache automaticamente",
            MemoryKind::Semantic,
        ),
        candidate(
            "dup-low",
            "el servidor reinicia la cache automaticamente",
            MemoryKind::Semantic,
        ),
        candidate(
            "other",
            "grafos y relaciones del proyecto",
            MemoryKind::Semantic,
        ),
    ]);
    // The deterministic keyword floor: no embedder, no vectors. The pool
    // keeps the two matching records (the zero-score row never enters);
    // their scores are equal, so μ = σ = the shared score and
    // τ = max(τ_min, μ) keeps both at the inclusive boundary. Dedup then
    // collapses the identical pair.
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(
        &SearchRequest::new("servidor cache")
            .with_adaptive_filter(cfg(0.0, 0.0))
            .with_dedup(DedupConfig::default()),
    );
    assert_eq!(result.results.len(), 1);
    assert_eq!(result.results[0].id, id("dup-high"));
    let adaptive_stage = result
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "adaptive")
        .expect("the adaptive stage ran");
    assert!(adaptive_stage.ran);
    assert_eq!(adaptive_stage.candidates_in, 2);
    assert_eq!(adaptive_stage.candidates_out, 2);
    let dedup_stage = result
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "dedup")
        .expect("the dedup stage ran");
    assert!(dedup_stage.ran);
    assert_eq!(dedup_stage.candidates_in, 2);
    assert_eq!(dedup_stage.candidates_out, 1);
}

#[test]
fn an_adaptive_drop_cascades_into_dedup_over_the_remapped_survivors() {
    let records = RecordSet::new(vec![
        candidate(
            "dup-high",
            "el servidor reinicia la cache automaticamente",
            MemoryKind::Semantic,
        ),
        candidate(
            "dup-low",
            "el servidor reinicia la cache automaticamente",
            MemoryKind::Semantic,
        ),
        candidate(
            "weak",
            "el servidor funciona lentamente",
            MemoryKind::Semantic,
        ),
    ]);
    // The deterministic keyword floor: no embedder, no vectors. The query
    // "servidor cache" matches both tokens in the identical pair (score 1.0)
    // and one token in the weak row (score 0.5), so μ = 5/6 and the α = 0
    // threshold drops the weak candidate; the identical pair then collapses
    // in dedup over the remapped survivors.
    let clock = FixedClock::new(Timestamp::from_millis(1_000).expect("valid timestamp"));
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(
        &SearchRequest::new("servidor cache")
            .with_adaptive_filter(cfg(0.0, 0.0))
            .with_dedup(DedupConfig::default()),
    );
    // The weak candidate never reaches the results: the adaptive stage
    // dropped it before dedup ran, and the dedup winner is the pair's higher
    // arrival (the equal-score tie goes to the earlier candidate).
    assert_eq!(result.results.len(), 1);
    assert_eq!(result.results[0].id, id("dup-high"));
    let adaptive_stage = result
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "adaptive")
        .expect("the adaptive stage ran");
    assert!(adaptive_stage.ran);
    assert_eq!(adaptive_stage.candidates_in, 3);
    assert_eq!(adaptive_stage.candidates_out, 2);
    let dedup_stage = result
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "dedup")
        .expect("the dedup stage ran");
    assert!(dedup_stage.ran);
    // The remap contract: dedup runs over exactly the adaptive survivors, so
    // its entry count is the adaptive exit count — the survivor ids the dedup
    // rule decided over are the remapped ones, not the original pool rows.
    assert_eq!(dedup_stage.candidates_in, adaptive_stage.candidates_out);
    assert_eq!(dedup_stage.candidates_in, 2);
    assert_eq!(dedup_stage.candidates_out, 1);
}

#[test]
fn an_empty_pool_stays_empty_with_the_stage_on() {
    let records = RecordSet::new(vec![]);
    let clock = FixedClock::new(Timestamp::from_millis(1_000).expect("valid timestamp"));
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result =
        retriever.search(&SearchRequest::new("servidor cache").with_adaptive_filter(cfg(0.0, 1.0)));
    assert!(result.results.is_empty());
    assert_eq!(result.degraded_reason, Some(DegradedReason::NoCandidates));
    assert!(result.abstained);
}

#[test]
fn a_single_candidate_survives_at_the_boundary_and_runs_are_deterministic() {
    let records = RecordSet::new(vec![candidate(
        "r1",
        "el servidor reinicia la cache",
        MemoryKind::Semantic,
    )]);
    let clock = FixedClock::new(Timestamp::from_millis(1_000).expect("valid timestamp"));
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    // Single-candidate pool: σ = 0, so τ = max(τ_min, μ) = max(τ_min, score);
    // with τ_min = 0 the score always survives the inclusive boundary.
    let request = SearchRequest::new("servidor cache").with_adaptive_filter(cfg(0.0, 0.0));
    let first = retriever.search(&request);
    let second = retriever.search(&request);
    assert_eq!(first.results.len(), 1);
    assert_eq!(first.results[0].id, id("r1"));
    // Determinism: the same request answers the same document, field for
    // field, including the whole serialized envelope.
    assert_eq!(first, second);
    assert_eq!(
        serde_json::to_value(&first).expect("serializes"),
        serde_json::to_value(&second).expect("serializes")
    );
}
