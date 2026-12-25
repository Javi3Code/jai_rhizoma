//! Degradation ("never fails hard") and abstention: the keyword path answers with
//! no provider, every provider failure degrades with a closed reason, an empty
//! pool is an explainable empty, and `degraded_reason` is never swallowed.

mod common;

use rhizoma_domain::{DegradedReason, MemoryKind};
use rhizoma_intelligence::AbstainReason;
use rhizoma_retrieval::{
    Capabilities, RecordProvider, RecordSet, Retriever, RulePlanSelector, SearchRequest, Strategy,
};

use common::{
    BagEmbedder, FailingRecords, OrderReranker, SteppingClock, TableVectors, candidate, id,
};

fn records() -> RecordSet {
    RecordSet::new(vec![
        candidate(
            "r1",
            "el servidor reinicia la cache del servidor",
            MemoryKind::Semantic,
        ),
        candidate(
            "r2",
            "el servidor reinicia la cache lentamente",
            MemoryKind::Semantic,
        ),
    ])
}

#[test]
fn the_keyword_only_path_answers_with_no_vector_or_embedding_provider() {
    let records = records();
    let clock = SteppingClock::new(1_000, 5);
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

    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));

    assert_eq!(result.results.len(), 2, "the keyword path answers");
    assert_eq!(
        result.degraded_reason,
        Some(DegradedReason::NoSemanticProvider)
    );
    assert_eq!(result.plan_trace.rule_id, rhizoma_retrieval::RuleId::R0);
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
    assert_eq!(result.plan_trace.strategies, vec![Strategy::LexicalOnly]);
    for hit in &result.results {
        assert_eq!(
            hit.degraded_reason,
            Some(DegradedReason::NoSemanticProvider)
        );
        assert_eq!(hit.semantic_score, 0.0);
        assert_eq!(hit.rerank_score, 0.0);
        assert_eq!(hit.provider, "lexical_only");
        assert!(
            (hit.hybrid_score - hit.keyword_score).abs() < 1e-12,
            "keyword path: hybrid_score is the keyword score"
        );
        assert!(hit.keyword_score > 0.0);
    }
    // The degradation is stated on the trace and in the stage notes too.
    assert_eq!(
        result.plan_trace.degraded_reasons,
        vec![DegradedReason::NoSemanticProvider]
    );
    assert!(
        result
            .plan_trace
            .stages
            .iter()
            .any(|stage| stage.stage == "semantic" && !stage.ran)
    );
}

#[test]
fn the_keyword_only_path_works_with_no_retriever_provider_at_all() {
    let records = records();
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
    // No network, no provider, no error: an answer and a reason.
    let result = retriever.search(&SearchRequest::new("cache").with_top_k(1));
    assert_eq!(result.results.len(), 1);
    assert_eq!(
        result.degraded_reason,
        Some(DegradedReason::NoSemanticProvider)
    );
}

#[test]
fn an_empty_pool_is_an_explainable_empty() {
    let empty = RecordSet::new(Vec::new());
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &empty,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(result.results.is_empty());
    assert_eq!(result.degraded_reason, Some(DegradedReason::NoCandidates));
    assert!(
        result
            .degraded_reasons
            .contains(&DegradedReason::NoCandidates)
    );
    assert!(
        result
            .plan_trace
            .stages
            .iter()
            .any(|s| s.stage == "candidates")
    );
}

#[test]
fn a_record_provider_error_degrades_to_an_empty_result_and_says_why() {
    let failing = FailingRecords;
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &failing,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(result.results.is_empty());
    assert_eq!(
        result.degraded_reason,
        Some(DegradedReason::MemoryUnavailable)
    );
}

#[test]
fn an_embedder_failure_degrades_to_the_keyword_floor() {
    let records = records();
    let embedder = BagEmbedder::failing();
    let vectors = TableVectors::new(vec![
        (id("r1"), vec![1.5, 1.0, 0.0]),
        (id("r2"), vec![1.5, 1.0, 0.0]),
    ]);
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: None,
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    assert_eq!(
        result.results.len(),
        2,
        "an embedder failure never empties the answer"
    );
    assert_eq!(result.degraded_reason, Some(DegradedReason::ProviderError));
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
    for hit in &result.results {
        assert_eq!(hit.semantic_score, 0.0);
        assert!((hit.hybrid_score - hit.keyword_score).abs() < 1e-12);
    }
}

#[test]
fn missing_vectors_degrade_with_no_embeddings() {
    let records = records();
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::empty();
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: None,
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    assert_eq!(result.degraded_reason, Some(DegradedReason::NoEmbeddings));
    assert_eq!(result.results.len(), 2);
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
}

#[test]
fn a_vector_source_error_degrades_and_never_fails_hard() {
    let records = records();
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::failing();
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: None,
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    assert_eq!(result.degraded_reason, Some(DegradedReason::ProviderError));
    assert_eq!(result.results.len(), 2);
}

#[test]
fn a_dimension_mismatch_degrades_with_the_closed_reason() {
    let records = records();
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::new(vec![(id("r1"), vec![1.0, 0.0]), (id("r2"), vec![0.0, 1.0])]);
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: None,
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    assert_eq!(
        result.degraded_reason,
        Some(DegradedReason::DimensionMismatch)
    );
    assert_eq!(result.results.len(), 2);
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
}

#[test]
fn a_rerank_provider_error_and_an_empty_rerank_degrade_differently() {
    for (reranker, expected) in [
        (
            OrderReranker::new(common::RerankMode::Fail),
            DegradedReason::ProviderError,
        ),
        (
            OrderReranker::new(common::RerankMode::Empty),
            DegradedReason::DegradedFusion,
        ),
        (
            OrderReranker::new(common::RerankMode::Mismatched),
            DegradedReason::ProviderError,
        ),
    ] {
        let records = records();
        let embedder = BagEmbedder::working();
        let vectors = TableVectors::new(vec![
            (id("r1"), vec![1.0, 0.0, 0.0]),
            (id("r2"), vec![0.5, 0.5, 0.0]),
        ]);
        let clock = SteppingClock::new(0, 1);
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
        let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
        assert_eq!(
            result.degraded_reason,
            Some(expected),
            "the closed reason of the rerank degradation"
        );
        assert_eq!(result.results.len(), 2, "results are still returned");
        for hit in &result.results {
            assert_eq!(hit.rerank_score, 0.0);
        }
    }
}

#[test]
fn the_lexical_gate_abstains_on_a_flat_pool_and_is_confident_on_a_winner() {
    let flat = RecordSet::new(vec![
        candidate("r1", "servidor", MemoryKind::Semantic),
        candidate("r2", "servidor", MemoryKind::Semantic),
    ]);
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &flat,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(result.abstained, "a flat lexical pool is inconclusive");
    assert_eq!(result.abstain_reason, Some(AbstainReason::LowLexicalSignal));
    assert!(result.plan_trace.abstained);

    let confident = RecordSet::new(vec![
        candidate("r1", "servidor servidor servidor", MemoryKind::Semantic),
        candidate("r2", "grafo", MemoryKind::Semantic),
        candidate("r3", "cache", MemoryKind::Semantic),
    ]);
    let retriever = Retriever {
        selector: &selector,
        records: &confident,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(!result.abstained, "a clear lexical winner does not abstain");
    assert_eq!(result.abstain_reason, None);
    assert!(!result.plan_trace.abstained);
}

#[test]
fn a_provider_failure_never_panics_and_keeps_the_result_contract() {
    let records = records();
    let embedder = BagEmbedder::failing();
    let reranker = OrderReranker::new(common::RerankMode::Fail);
    let vectors = TableVectors::failing();
    let clock = SteppingClock::new(0, 1);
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
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    assert!(!result.results.is_empty());
    assert!(result.degraded_reason.is_some());
    for hit in &result.results {
        assert!(hit.keyword_score.is_finite());
        assert!(hit.semantic_score.is_finite());
        assert!(hit.rerank_score.is_finite());
        assert!(hit.fusion_score.is_finite());
        assert!(hit.hybrid_score.is_finite());
    }
    assert_eq!(result.explanations.len(), result.results.len());
    // Keep the trait import used even when a case has no direct record provider.
    let _: &dyn RecordProvider = &records;
}
