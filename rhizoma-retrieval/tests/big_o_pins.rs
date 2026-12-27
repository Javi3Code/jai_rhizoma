//! Big-O O(1) wave (T1) contract pins: the exact output of the semantic,
//! graph and bm25 stages on fixed fixtures. The id→index scans in the engine
//! were converted from linear `position()` scans to O(1) hash lookups; these
//! pins assert the produced score lists, their order and tie order
//! (`score desc, id asc`) are byte-identical across that conversion.
//!
//! The expected values below are the exact f64 outputs observed on the
//! pre-refactor engine; every literal round-trips to the same bits, so any
//! drift in scores, ordering or tie-breaking fails the pin.

mod common;

use rhizoma_domain::MemoryKind;
use rhizoma_retrieval::{
    Capabilities, RecordSet, Retriever, RuleId, RulePlanSelector, SearchRequest, Strategy, Tier,
};

use common::{BagEmbedder, OrderReranker, SteppingClock, TableGraph, TableVectors, candidate, id};

/// The semantic stage maps vector-scan hits back onto candidates by id. The
/// fixture shuffles the vector table order against the candidate order and
/// ties two candidates (identical content and vector) so the `score desc,
/// id asc` tie order is observable: s4 precedes s2 in the candidate list but
/// must lose the tie to s2 by id.
#[test]
fn pin_semantic_stage_scores_order_and_tie_order() {
    let records = RecordSet::new(vec![
        candidate("s1", "cache servidor", MemoryKind::Semantic),
        candidate("s4", "cache", MemoryKind::Semantic),
        candidate("s2", "cache", MemoryKind::Semantic),
        candidate("s3", "servidor grafo", MemoryKind::Semantic),
    ]);
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = TableVectors::new(vec![
        (id("s3"), vec![0.0, 1.0, 1.0]),
        (id("s2"), vec![1.0, 0.0, 0.0]),
        (id("s1"), vec![1.0, 1.0, 0.0]),
        (id("s4"), vec![1.0, 0.0, 0.0]),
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

    // Depth 1: only the top prelim candidate is reranked, so s2/s4 tie all
    // the way to selection and the id tie-break decides their order.
    let result = retriever.search(&SearchRequest::new("cache servidor").with_rerank_depth(1));

    assert_eq!(result.plan_trace.rule_id, RuleId::R8);
    assert_eq!(result.plan_trace.strategies, vec![Strategy::HybridWeighted]);
    let ids: Vec<String> = result
        .results
        .iter()
        .map(|hit| hit.id.to_string())
        .collect();
    assert_eq!(ids, vec!["s1", "s2", "s4", "s3"]);

    let s1 = &result.results[0];
    assert_eq!(s1.id, id("s1"));
    assert_eq!(s1.keyword_score, 1.0);
    assert_eq!(s1.semantic_score, 0.9805806875228882);
    assert_eq!(s1.rerank_score, 1.0);
    assert_eq!(s1.fusion_score, 0.9902903437614441);
    assert_eq!(s1.hybrid_score, 0.9902903437614441);
    assert_eq!(s1.tier, Tier::Smart);

    // s2 and s4 are identical: identical scores, tie broken by id ascending.
    for (position, expected_id) in [1_usize, 2].into_iter().zip(["s2", "s4"]) {
        let hit = &result.results[position];
        assert_eq!(hit.id, id(expected_id));
        assert_eq!(hit.keyword_score, 0.5);
        assert_eq!(hit.semantic_score, 0.8320503234863281);
        assert_eq!(hit.rerank_score, 0.0);
        assert_eq!(hit.fusion_score, 0.516025161743164);
        assert_eq!(hit.hybrid_score, 0.516025161743164);
        assert_eq!(hit.tier, Tier::Weak);
    }

    let s3 = &result.results[3];
    assert_eq!(s3.id, id("s3"));
    assert_eq!(s3.keyword_score, 0.5);
    assert_eq!(s3.semantic_score, 0.3922322690486908);
    assert_eq!(s3.rerank_score, 0.0);
    assert_eq!(s3.fusion_score, 0.2961161345243454);
    assert_eq!(s3.hybrid_score, 0.2961161345243454);
    assert_eq!(s3.tier, Tier::Weak);
}

/// The graph stage maps one-hop relations back onto candidates by id. The
/// fixture shuffles the relation order against the candidate order and gives
/// each candidate a distinct weight, so a wrong id→index mapping assigns the
/// graph signal to the wrong candidate.
#[test]
fn pin_graph_stage_scores_and_order() {
    let records = RecordSet::new(vec![
        candidate(
            "p1",
            "proyectos utilizan mismo proveedor",
            MemoryKind::Relational,
        ),
        candidate(
            "p2",
            "proyectos utilizan mismo proveedor",
            MemoryKind::Relational,
        ),
        candidate(
            "p3",
            "proyectos utilizan mismo proveedor",
            MemoryKind::Relational,
        ),
    ]);
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = TableVectors::new(vec![
        (id("p1"), vec![0.5, 0.0, 0.0]),
        (id("p2"), vec![0.5, 0.0, 0.0]),
        (id("p3"), vec![0.5, 0.0, 0.0]),
    ]);
    // Relation order deliberately differs from the candidate order.
    let graph = TableGraph::new(vec![(id("p3"), 0.25), (id("p1"), 0.9), (id("p2"), 0.8)]);
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: Some(&reranker),
        vectors: Some(&vectors),
        graph: Some(&graph),
        capabilities: Capabilities::full(),
        clock: &clock,
    };

    let result = retriever.search(&SearchRequest::new(
        "¿Qué proyectos utilizan el mismo proveedor?",
    ));

    assert_eq!(result.plan_trace.rule_id, RuleId::R3);
    assert_eq!(
        result.plan_trace.strategies,
        vec![Strategy::GraphExpand, Strategy::HybridWeighted]
    );
    let ids: Vec<String> = result
        .results
        .iter()
        .map(|hit| hit.id.to_string())
        .collect();
    assert_eq!(ids, vec!["p1", "p2", "p3"]);

    let expected: [(&str, f64, f64); 3] = [
        ("p1", 0.9, 0.9033333333333333),
        ("p2", 0.8, 0.8733333333333333),
        ("p3", 0.25, 0.7083333333333333),
    ];
    for (position, (expected_id, expected_graph, expected_hybrid)) in
        expected.into_iter().enumerate()
    {
        let hit = &result.results[position];
        assert_eq!(hit.id, id(expected_id));
        assert_eq!(hit.hybrid_score, expected_hybrid);
        let explanation = result
            .explanations
            .iter()
            .find(|explanation| explanation.id == expected_id)
            .expect("explanation for the hit");
        assert_eq!(explanation.keyword, 0.6666666666666666);
        assert_eq!(explanation.semantic, 1.0);
        assert_eq!(explanation.graph, expected_graph);
        assert_eq!(explanation.rerank, 0.0);
        assert_eq!(explanation.fusion, expected_hybrid);
        assert_eq!(explanation.hybrid, expected_hybrid);
    }
}

/// The bm25 stage maps inverted-index hits back onto candidates by doc id.
/// The fixture includes two identical documents (`tie-a`, `tie-b`) whose bm25
/// scores tie exactly: the selection order must break the tie by id ascending
/// (`tie-a` before `tie-b`) even though `tie-b` precedes `tie-a` in the
/// candidate list.
#[test]
fn pin_bm25_stage_scores_order_and_tie_order() {
    let records = RecordSet::new(vec![
        candidate("dense", "cache cache cache", MemoryKind::Semantic),
        candidate(
            "sparse",
            "cache grafo memoria indice contexto servidor reinicia",
            MemoryKind::Semantic,
        ),
        candidate("tie-b", "cache servidor", MemoryKind::Semantic),
        candidate("tie-a", "cache servidor", MemoryKind::Semantic),
    ]);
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

    let result = retriever.search(&SearchRequest::new("cache").with_strategy(Strategy::Bm25));

    assert_eq!(result.plan_trace.rule_id, RuleId::Explicit);
    assert_eq!(result.plan_trace.strategies, vec![Strategy::Bm25]);
    let ids: Vec<String> = result
        .results
        .iter()
        .map(|hit| hit.id.to_string())
        .collect();
    assert_eq!(ids, vec!["dense", "tie-a", "tie-b", "sparse"]);

    let expected: [(&str, f64, Tier); 4] = [
        ("dense", 0.14587946630578788, Tier::Smart),
        ("tie-a", 0.11328651121669124, Tier::Weak),
        ("tie-b", 0.11328651121669124, Tier::Weak),
        ("sparse", 0.06957008586479216, Tier::Weak),
    ];
    for (position, (expected_id, expected_score, expected_tier)) in expected.into_iter().enumerate()
    {
        let hit = &result.results[position];
        assert_eq!(hit.id, id(expected_id));
        assert_eq!(hit.keyword_score, expected_score);
        assert_eq!(hit.hybrid_score, expected_score);
        assert_eq!(hit.tier, expected_tier);
        assert_eq!(hit.semantic_score, 0.0);
        assert_eq!(hit.rerank_score, 0.0);
    }
}
