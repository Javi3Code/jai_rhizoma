//! Engine behaviour: audited default parity (weighted fusion `0.2/0.5/0.3`,
//! rerank depth 20), ranked output stability, total-order tie-breaking, the
//! explanation trace, the adaptive plans (temporal, graph, episodic, intent,
//! semantic) and the opt-in dedup stage.

mod common;

use rhizoma_domain::{FixedClock, MemoryKind};
use rhizoma_retrieval::{
    Candidate, Capabilities, DedupConfig, RecordSet, Retriever, RuleId, RulePlanSelector,
    SearchRequest, Strategy, Tier, analyze,
};

use common::{
    BagEmbedder, OrderReranker, RecordingRecords, SteppingClock, TableGraph, TableVectors,
    candidate, id, ts,
};

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-9
}

fn pool() -> RecordSet {
    RecordSet::new(vec![
        candidate("r1", "el servidor reinicia la cache", MemoryKind::Semantic).with_title("cache"),
        candidate(
            "r2",
            "el servidor reinicia la cache lentamente",
            MemoryKind::Semantic,
        ),
    ])
}

fn vectors() -> TableVectors {
    TableVectors::new(vec![
        (id("r1"), vec![1.5, 1.0, 0.0]),
        (id("r2"), vec![1.5, 1.0, 0.0]),
    ])
}

#[test]
fn the_default_plan_reproduces_the_audited_weighted_fusion() {
    let records = pool();
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = vectors();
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

    // Two useful terms, no cue, no identifier: the catch-all hybrid floor.
    let result = retriever.search(&SearchRequest::new("servidor cache"));

    assert_eq!(result.plan_trace.rule_id, RuleId::R8);
    assert_eq!(result.plan_trace.strategies, vec![Strategy::HybridWeighted]);
    assert_eq!(
        result.plan_trace.fusion_name,
        "Weighted(k=0.2, s=0.5, r=0.3)"
    );
    assert_eq!(result.plan_trace.rerank_depth, 20);
    assert_eq!(result.results.len(), 2);

    for hit in &result.results {
        let expected = 0.2 * hit.keyword_score + 0.5 * hit.semantic_score + 0.3 * hit.rerank_score;
        assert!(
            close(hit.fusion_score, expected),
            "fusion_score {} == 0.2/0.5/0.3 weighted sum {}",
            hit.fusion_score,
            expected
        );
        assert!(
            close(hit.hybrid_score, hit.fusion_score),
            "no boost on the default path"
        );
    }
    let top = &result.results[0];
    assert_eq!(top.id, id("r1"));
    assert!(close(top.fusion_score, 1.0), "0.2*1 + 0.5*1 + 0.3*1.0");
    assert_eq!(result.results[1].id, id("r2"));
    assert!(close(result.results[1].fusion_score, 0.97));
    assert_eq!(result.results[0].tier, Tier::Smart);
    assert_eq!(result.results[1].tier, Tier::Weak);
    assert_eq!(result.results[0].provider, "hybrid_weighted");
    assert_eq!(result.results[0].degraded_reason, None);
    assert_eq!(result.degraded_reason, None);
}

#[test]
fn a_conceptual_query_takes_the_vector_primary_plan_and_keeps_the_same_combiner() {
    let records = pool();
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = vectors();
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
    let query = "el servidor reinicia la cache automaticamente";
    assert_eq!(analyze(query).n_terms, 4);
    let result = retriever.search(&SearchRequest::new(query));
    assert_eq!(result.plan_trace.rule_id, RuleId::R12);
    assert_eq!(
        result.plan_trace.strategies,
        vec![Strategy::Semantic, Strategy::LexicalOnly]
    );
    assert_eq!(
        result.plan_trace.fusion_name,
        "Weighted(k=0.2, s=0.5, r=0.3)"
    );
    for hit in &result.results {
        let expected = 0.2 * hit.keyword_score + 0.5 * hit.semantic_score + 0.3 * hit.rerank_score;
        assert!(close(hit.fusion_score, expected));
    }
}

#[test]
fn rerank_window_matches_full_order_including_ties_at_the_boundary() {
    // All documents have the same lexical score. For this fixed query the
    // cosine decreases with the last vector coordinate, so distance is an
    // independent ordering oracle. Equal distances keep the original index.
    for len in [127usize, 128, 257] {
        for shape in 0..4 {
            let distance = |i: usize| match shape {
                0 => i,
                1 => len - i,
                2 => (i * 13) % 7,
                _ => 0,
            };
            let text = |i: usize| format!("servidor cache variant {i:04}");
            let key = |i: usize| format!("r{i:04}");
            let records = RecordSet::new(
                (0..len)
                    .map(|i| candidate(&key(i), &text(i), MemoryKind::Semantic))
                    .collect(),
            );
            let vectors = TableVectors::new(
                (0..len)
                    .map(|i| (id(&key(i)), vec![1.5, 1.0, distance(i) as f32]))
                    .collect(),
            );
            let mut expected: Vec<_> = (0..len).collect();
            expected.sort_by_key(|&i| distance(i));
            let reranker = OrderReranker::descending();
            let retriever = Retriever {
                selector: &RulePlanSelector::new(),
                records: &records,
                embedder: Some(&BagEmbedder::working()),
                reranker: Some(&reranker),
                vectors: Some(&vectors),
                graph: None,
                capabilities: Capabilities::full(),
                clock: &SteppingClock::new(0, 1),
            };
            let disabled = retriever.search(
                &SearchRequest::new("servidor cache")
                    .with_top_k(len)
                    .with_rerank_depth(0),
            );
            assert!(reranker.recorded().is_empty());
            assert_eq!(disabled.results.len(), len);
            assert!(disabled.results.iter().all(|hit| hit.rerank_score == 0.0));
            let depths = [1, 20, len / 4, len / 4 + 1, len, len + 1];
            for depth in depths {
                let result = retriever.search(
                    &SearchRequest::new("servidor cache")
                        .with_top_k(len)
                        .with_rerank_depth(depth),
                );
                assert_eq!(result.results.len(), len);
                assert!(result.degraded_reasons.is_empty());
            }
            let calls = reranker.recorded();
            assert_eq!(calls.len(), depths.len());
            for (documents, depth) in calls.iter().zip(depths) {
                let wanted: Vec<_> = expected.iter().copied().take(depth).map(text).collect();
                assert_eq!(documents, &wanted, "len={len} shape={shape} depth={depth}");
            }
        }
    }
}

#[test]
fn rerank_runs_over_exactly_the_rerank_depth_window() {
    let candidates: Vec<Candidate> = (0..25)
        .map(|index| {
            candidate(
                &format!("r{index:02}"),
                &format!("servidor cache variante {index}"),
                MemoryKind::Semantic,
            )
        })
        .collect();
    let records = RecordSet::new(candidates);
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let entry_vectors: Vec<(rhizoma_domain::MemoryId, Vec<f32>)> = (0..25)
        .map(|index| (id(&format!("r{index:02}")), vec![1.5, 1.0, 0.0]))
        .collect();
    let vectors = TableVectors::new(entry_vectors);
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
    // Depth 4 with top_k 5: the pool is 5 candidates, only 4 are reranked.
    let result = retriever.search(
        &SearchRequest::new("servidor cache")
            .with_top_k(5)
            .with_rerank_depth(4),
    );
    let calls = reranker.recorded();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].len(), 4, "rerank_depth bounds the rerank window");
    assert_eq!(result.plan_trace.rerank_depth, 4);
    assert_eq!(result.results.len(), 5);
    let outside = result
        .results
        .iter()
        .filter(|hit| hit.rerank_score == 0.0)
        .count();
    assert_eq!(
        outside, 1,
        "the candidate outside the rerank window keeps 0.0"
    );

    // The audited default depth is 20 and the provider never sees more.
    let default_depth = retriever.search(&SearchRequest::new("servidor cache").with_top_k(25));
    let calls = reranker.recorded();
    assert_eq!(calls[1].len(), 20, "rerank depth 20, not the whole pool");
    assert_eq!(default_depth.plan_trace.rule_id, RuleId::R7);
}

#[test]
fn the_ranked_output_is_stable_under_input_permutation() {
    let base = pool();
    let reversed = {
        let mut records = Vec::new();
        for raw_id in ["r2", "r1"] {
            let content = if raw_id == "r1" {
                "el servidor reinicia la cache"
            } else {
                "el servidor reinicia la cache lentamente"
            };
            records.push(candidate(raw_id, content, MemoryKind::Semantic));
        }
        RecordSet::new(records)
    };
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let embedder = BagEmbedder::working();
    let vectors = vectors();
    let reranker = OrderReranker::descending();

    let planned = |records: &RecordSet| {
        let retriever = Retriever {
            selector: &selector,
            records,
            embedder: Some(&embedder),
            reranker: Some(&reranker),
            vectors: Some(&vectors),
            graph: None,
            capabilities: Capabilities::full(),
            clock: &clock,
        };
        let mut result = retriever.search(&SearchRequest::new("servidor cache"));
        result.results.sort_by(|left, right| left.id.cmp(&right.id));
        result
    };
    let first = planned(&base);
    let second = planned(&reversed);
    assert_eq!(first.results.len(), second.results.len());
    for (left, right) in first.results.iter().zip(&second.results) {
        assert_eq!(left.id, right.id);
        assert!(close(left.keyword_score, right.keyword_score));
        assert!(close(left.semantic_score, right.semantic_score));
        assert!(close(left.rerank_score, right.rerank_score));
        assert!(close(left.fusion_score, right.fusion_score));
        assert!(close(left.hybrid_score, right.hybrid_score));
        assert_eq!(left.tier, right.tier);
    }
}

#[test]
fn equal_scores_break_ties_by_recency_then_id() {
    let now = 10_000_000_i64;
    let records = RecordSet::new(vec![
        candidate("b", "servidor cache", MemoryKind::Semantic)
            .with_instants(ts(now - 500), ts(now - 500)),
        candidate("a", "servidor cache", MemoryKind::Semantic)
            .with_instants(ts(now - 100), ts(now - 100)),
        candidate("c", "servidor cache", MemoryKind::Semantic)
            .with_instants(ts(now - 100), ts(now - 100)),
    ]);
    let clock = FixedClock::new(ts(now));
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
    let result = retriever.search(&SearchRequest::new("servidor cache"));
    let order: Vec<String> = result
        .results
        .iter()
        .map(|hit| hit.id.to_string())
        .collect();
    assert_eq!(
        order,
        vec!["a", "c", "b"],
        "equal hybrid scores order by recency descending, then id ascending"
    );
    let scores: Vec<f64> = result.results.iter().map(|hit| hit.hybrid_score).collect();
    assert!(scores.windows(2).all(|pair| pair[0] >= pair[1]));
}

#[test]
fn the_explanation_trace_carries_plan_id_stage_scores_and_latency() {
    let records = pool();
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = vectors();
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
    let result = retriever.search(&SearchRequest::new("servidor cache"));

    assert_eq!(result.explanations.len(), result.results.len());
    assert_eq!(result.plan_trace.plan_id.as_str(), "plan-v1-R8");
    assert_eq!(result.plan_trace.rule_id, RuleId::R8);
    assert_eq!(result.plan_trace.top_k, 10);
    assert_eq!(result.plan_trace.pool_width, 20);
    assert!(
        result.plan_trace.total_duration_ms > 0.0,
        "injected clock latency"
    );
    for stage in &result.plan_trace.stages {
        assert!(
            stage.duration_ms > 0.0,
            "stage {} carries its latency",
            stage.stage
        );
    }
    for name in ["plan", "candidates", "keyword", "fusion", "tiers", "select"] {
        assert!(
            result
                .plan_trace
                .stages
                .iter()
                .any(|stage| stage.stage == name),
            "stage {name} is in the trace"
        );
        assert!(result.plan_trace.stage_duration_ms(name) > 0.0);
    }
    for (hit, explanation) in result.results.iter().zip(&result.explanations) {
        assert_eq!(explanation.id, hit.id.to_string());
        assert_eq!(explanation.plan_id.as_str(), "plan-v1-R8");
        assert_eq!(explanation.rule_id, RuleId::R8);
        assert_eq!(explanation.tier, hit.tier);
        assert!(close(explanation.keyword, hit.keyword_score));
        assert!(close(explanation.semantic, hit.semantic_score));
        assert!(close(explanation.rerank, hit.rerank_score));
        assert!(close(explanation.fusion, hit.fusion_score));
        assert!(close(explanation.memory_boost, 1.0));
        assert!(close(explanation.invalidation, 1.0));
        assert!(close(
            explanation.hybrid,
            explanation.fusion * explanation.memory_boost * explanation.invalidation
        ));
        // The composite breakdown uses the plan's SignalWeights and explains
        // the same number the fusion produced.
        let breakdown = explanation
            .score_breakdown
            .as_ref()
            .expect("the explanation carries the score breakdown");
        assert!(
            close(breakdown.total, hit.fusion_score),
            "breakdown total {} == fusion_score {}",
            breakdown.total,
            hit.fusion_score
        );
        assert_eq!(
            breakdown.formula_version,
            rhizoma_intelligence::RANK_FORMULA_VERSION
        );
    }
}

#[test]
fn a_temporal_plan_applies_the_recency_decay_multiplier() {
    let now = 10_000_000_i64;
    let day = 86_400_000_i64;
    let records = RecordSet::new(vec![
        candidate(
            "old",
            "cambio configuracion desde octubre",
            MemoryKind::Temporal,
        )
        .with_instants(ts(now - 365 * day), ts(now - 365 * day)),
        candidate(
            "new",
            "cambio configuracion desde octubre",
            MemoryKind::Temporal,
        )
        .with_instants(ts(now - day), ts(now - day)),
    ]);
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    // The query has no cache/servidor/grafo token: its vector is [0.5, 0, 0].
    let vectors = TableVectors::new(vec![
        (id("old"), vec![0.5, 0.0, 0.0]),
        (id("new"), vec![0.5, 0.0, 0.0]),
    ]);
    let clock = FixedClock::new(ts(now));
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
    let result = retriever.search(&SearchRequest::new(
        "¿Qué cambió en la configuración desde octubre?",
    ));
    assert_eq!(result.plan_trace.rule_id, RuleId::R2);
    assert_eq!(
        result.plan_trace.strategies,
        vec![Strategy::TemporalAsOf, Strategy::HybridWeighted]
    );
    let new_explanation = result
        .explanations
        .iter()
        .find(|explanation| explanation.id == "new")
        .expect("new is in the pool");
    let old_explanation = result
        .explanations
        .iter()
        .find(|explanation| explanation.id == "old")
        .expect("old is in the pool");
    assert!(new_explanation.memory_boost > 0.95);
    assert!(old_explanation.memory_boost < 0.01);
    assert!(close(
        new_explanation.temporal,
        new_explanation.memory_boost
    ));
    assert!(close(
        new_explanation.hybrid,
        new_explanation.fusion * new_explanation.memory_boost
    ));
    assert_eq!(result.results[0].id, id("new"));
    assert_eq!(result.results[1].id, id("old"));
}

#[test]
fn a_temporal_plan_without_dated_candidates_records_no_temporal_fields() {
    let records = RecordSet::new(vec![candidate(
        "r1",
        "cambio configuracion desde octubre",
        MemoryKind::Temporal,
    )]);
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::new(vec![(id("r1"), vec![0.5, 0.0, 0.0])]);
    let clock = FixedClock::new(ts(10_000));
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
    let result = retriever.search(&SearchRequest::new(
        "¿Qué cambió en la configuración desde octubre?",
    ));
    assert_eq!(result.plan_trace.rule_id, RuleId::R2);
    assert_eq!(
        result.degraded_reason,
        Some(rhizoma_domain::DegradedReason::NoTemporalFields)
    );
    for explanation in &result.explanations {
        assert!(
            close(explanation.memory_boost, 1.0),
            "undated boost is the identity"
        );
    }
}

#[test]
fn a_graph_plan_carries_the_graph_signal_in_the_third_fusion_slot() {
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
    ]);
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = TableVectors::new(vec![
        (id("p1"), vec![0.5, 0.0, 0.0]),
        (id("p2"), vec![0.5, 0.0, 0.0]),
    ]);
    let graph = TableGraph::new(vec![(id("p2"), 0.8)]);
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
    assert_eq!(
        result.plan_trace.fusion_name,
        "Weighted(k=0.2, s=0.5, r=0.3)"
    );
    let requests = graph.recorded();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].max_depth, 1, "bounded one-hop expansion");
    assert!(
        reranker.recorded().is_empty(),
        "the third slot carries the graph signal"
    );
    let p2 = result
        .explanations
        .iter()
        .find(|explanation| explanation.id == "p2")
        .expect("p2 is in the pool");
    assert!(close(p2.graph, 0.8));
    assert_eq!(p2.rerank, 0.0);
    assert!(
        close(p2.fusion, 0.2 * p2.keyword + 0.5 * p2.semantic + 0.3 * 0.8),
        "the graph signal occupies the 0.3 slot"
    );
    assert_eq!(result.results[0].id, id("p2"));
}

#[test]
fn a_graph_provider_failure_degrades_with_the_closed_reason() {
    let records = RecordSet::new(vec![candidate(
        "p1",
        "proyectos utilizan mismo proveedor",
        MemoryKind::Relational,
    )]);
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::new(vec![(id("p1"), vec![0.5, 0.0, 0.0])]);
    let graph = TableGraph::failing();
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: None,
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
        result.degraded_reason,
        Some(rhizoma_domain::DegradedReason::GraphProviderUnavailable)
    );
    assert_eq!(
        result.results.len(),
        1,
        "the keyword/semantic path still answers"
    );
}

#[test]
fn an_episodic_query_restricts_the_pool_to_episodic_records() {
    let records = RecordSet::new(vec![
        candidate(
            "e1",
            "hablamos de la sesion anterior cuando paso",
            MemoryKind::Episodic,
        ),
        candidate(
            "s1",
            "hablamos de la sesion anterior cuando paso",
            MemoryKind::Semantic,
        ),
    ]);
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::new(vec![
        (id("e1"), vec![0.5, 0.0, 0.0]),
        (id("s1"), vec![0.5, 0.0, 0.0]),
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
    let result = retriever.search(&SearchRequest::new("cuando hablamos de la sesion anterior"));
    assert_eq!(result.plan_trace.rule_id, RuleId::R9);
    assert_eq!(
        result.plan_trace.strategies,
        vec![Strategy::EpisodicRecall, Strategy::HybridWeighted]
    );
    let ids: Vec<String> = result
        .results
        .iter()
        .map(|hit| hit.id.to_string())
        .collect();
    assert_eq!(ids, vec!["e1"], "only the episodic record survives");
}

#[test]
fn an_intent_query_restricts_the_pool_to_prospective_records() {
    let records = RecordSet::new(vec![
        candidate(
            "p1",
            "tengo que recordar la tarea pendiente del compromiso",
            MemoryKind::Prospective,
        ),
        candidate(
            "s1",
            "tengo que recordar la tarea pendiente del compromiso",
            MemoryKind::Semantic,
        ),
    ]);
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::new(vec![
        (id("p1"), vec![0.5, 0.0, 0.0]),
        (id("s1"), vec![0.5, 0.0, 0.0]),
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
    let result = retriever.search(&SearchRequest::new(
        "tengo que recordar la tarea pendiente del compromiso",
    ));
    assert_eq!(result.plan_trace.rule_id, RuleId::R10);
    assert_eq!(
        result.plan_trace.strategies,
        vec![Strategy::IntentRecall, Strategy::HybridWeighted]
    );
    let ids: Vec<String> = result
        .results
        .iter()
        .map(|hit| hit.id.to_string())
        .collect();
    assert_eq!(ids, vec!["p1"], "only the prospective record survives");
}

#[test]
fn the_pool_width_requested_from_the_provider_is_independent_of_top_k() {
    let candidates: Vec<Candidate> = (0..30)
        .map(|index| {
            candidate(
                &format!("r{index:02}"),
                "servidor cache",
                MemoryKind::Semantic,
            )
        })
        .collect();
    let records = RecordingRecords::new(RecordSet::new(candidates));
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
    let result = retriever.search(&SearchRequest::new("servidor cache").with_top_k(3));
    let recorded = records.recorded();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0].pool_width, 20,
        "pool_width = max(top_k, rerank_depth)"
    );
    assert_eq!(result.results.len(), 3, "top_k bounds the returned rows");
    assert_eq!(result.plan_trace.pool_width, 20);
    assert_eq!(result.plan_trace.top_k, 3);
}

#[test]
fn the_dedup_stage_is_off_by_default_and_suppresses_duplicates_when_enabled() {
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
    let clock = SteppingClock::new(0, 1);
    let selector = RulePlanSelector::new();
    let embedder = BagEmbedder::working();
    let vectors = TableVectors::new(vec![
        (id("dup-high"), vec![1.5, 1.0, 0.0]),
        (id("dup-low"), vec![1.5, 1.0, 0.0]),
    ]);
    let reranker = OrderReranker::descending();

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

    let without = retriever.search(&SearchRequest::new("servidor cache"));
    assert_eq!(
        without.results.len(),
        2,
        "the pool keeps the records whose content matches the query terms"
    );
    assert!(
        without
            .plan_trace
            .stages
            .iter()
            .any(|stage| stage.stage == "dedup" && !stage.ran)
    );

    let with =
        retriever.search(&SearchRequest::new("servidor cache").with_dedup(DedupConfig::default()));
    assert_eq!(with.results.len(), 1, "the duplicate is suppressed");
    assert_eq!(with.results[0].id, id("dup-high"));
    assert!(
        with.plan_trace
            .stages
            .iter()
            .any(|stage| stage.stage == "dedup" && stage.ran)
    );
}

#[test]
fn the_bm25_override_scores_with_the_audited_bm25_formula() {
    let records = RecordSet::new(vec![
        candidate("dense", "cache cache cache", MemoryKind::Semantic),
        candidate(
            "sparse",
            "cache grafo memoria indice contexto servidor reinicia",
            MemoryKind::Semantic,
        ),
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
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
    assert_eq!(result.results.len(), 2);
    let dense = &result.results[0];
    let sparse = &result.results[1];
    assert_eq!(dense.id, id("dense"));
    assert!(
        dense.keyword_score > sparse.keyword_score,
        "term-frequency saturation favours the dense document: {} vs {}",
        dense.keyword_score,
        sparse.keyword_score
    );
    for hit in &result.results {
        assert!(hit.keyword_score > 0.0 && hit.keyword_score < 1.0);
        assert_eq!(hit.semantic_score, 0.0);
        assert_eq!(hit.rerank_score, 0.0);
        assert!(close(hit.hybrid_score, hit.keyword_score));
    }
}

#[test]
fn expanded_prefilter_only_narrows_lexical_plans_with_terms() {
    let records = pool();
    for (capabilities, query, expected) in [
        (
            Capabilities::keyword_only(),
            "servidor cache",
            Some("servidor cache"),
        ),
        (Capabilities::full(), "servidor cache", None),
        (Capabilities::keyword_only(), "", None),
    ] {
        let engine = Retriever {
            selector: &RulePlanSelector::new(),
            records: &records,
            embedder: None,
            reranker: None,
            vectors: None,
            graph: None,
            capabilities,
            clock: &SteppingClock::new(1_000, 5),
        };
        let result =
            engine.search_expanded_with_filter(&SearchRequest::new(query), |hint, accept| {
                assert_eq!(hint, expected);
                accept(candidate("partial", "servidor cache", MemoryKind::Semantic));
                Err("scan failed")
            });
        assert_eq!(result.unwrap_err(), "scan failed");
    }
}

#[test]
fn expanded_search_never_truncates_an_oversized_snapshot_or_sends_it_to_rerank() {
    let records = pool();
    let engine = Retriever {
        selector: &RulePlanSelector::new(),
        records: &records,
        embedder: Some(&BagEmbedder::working()),
        reranker: Some(&OrderReranker::descending()),
        vectors: Some(&vectors()),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &SteppingClock::new(1_000, 5),
    };
    for (count, bytes) in [(256, 1), (1, 512 * 1024)] {
        let mut rows: Vec<_> = (0..count)
            .map(|i| {
                candidate(
                    &format!("other-{i}"),
                    &"x".repeat(bytes),
                    MemoryKind::Semantic,
                )
            })
            .collect();
        rows.push(candidate("last", "car engine", MemoryKind::Semantic));
        let result =
            engine.search_expanded(&SearchRequest::new("fix my car"), &RecordSet::new(rows));
        assert_eq!(result.results.len(), 1);
        assert_eq!(result.results[0].id, id("last"));
        assert_eq!(
            result.degraded_reason,
            Some(rhizoma_domain::DegradedReason::LlmBudgetExhausted)
        );
        for stage in &result.plan_trace.stages {
            if matches!(stage.stage.as_str(), "semantic" | "rerank") {
                assert!(!stage.ran, "{} ran above budget", stage.stage);
            }
        }
    }
}
