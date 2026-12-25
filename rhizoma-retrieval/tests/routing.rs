//! Strategy routing table: one row per query type, determinism and capability
//! pruning. The audited `R0`..`R8` rows of the reference queries
//! (`docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md` §3) are pinned verbatim.

use rhizoma_domain::DegradedReason;
use rhizoma_retrieval::PlanSelector;
use rhizoma_retrieval::{
    Capabilities, DEFAULT_RERANK_DEPTH, DEFAULT_TOP_K, FusionMode, Query, RULE_TABLE, RuleId,
    RulePlanSelector, Strategy, analyze, explicit_plan,
};

fn plan_for(query: &str, top_k: usize, caps: &Capabilities) -> rhizoma_retrieval::RetrievalPlan {
    let selector = RulePlanSelector::new();
    let features = analyze(query);
    selector.select(&Query::new(query, top_k), &features, caps)
}

fn assert_plan(
    query: &str,
    top_k: usize,
    caps: &Capabilities,
    rule: RuleId,
    strategy: Strategy,
    fusion: FusionMode,
    reason: &str,
) {
    let plan = plan_for(query, top_k, caps);
    assert_eq!(plan.rule_id, rule, "rule for {query:?}");
    assert_eq!(plan.strategies[0], strategy, "strategy for {query:?}");
    assert_eq!(plan.fusion, fusion, "fusion for {query:?}");
    assert_eq!(plan.rule_reason, reason, "reason for {query:?}");
    assert_eq!(
        plan.plan_reason,
        format!(
            "rule {} ({}) selected {}",
            rule.as_str(),
            reason,
            strategy.as_str()
        ),
        "plan_reason explains the decision for {query:?}"
    );
    assert_eq!(plan.id.as_str(), format!("plan-v1-{}", rule.as_str()));
    assert_eq!(plan.top_k, top_k);
    assert_eq!(plan.rerank_depth, DEFAULT_RERANK_DEPTH);
}

#[test]
fn the_reference_queries_keep_the_audited_rule_rows() {
    // §3 row 1: definition without identifier -> HybridWeighted by R5.
    assert_plan(
        "¿Qué significa configurar la API key?",
        DEFAULT_TOP_K,
        &Capabilities::full(),
        RuleId::R5,
        Strategy::HybridWeighted,
        FusionMode::Weighted,
        "definition_intent",
    );
    // §3 row 2: has_identifier -> KeywordOnly by R1.
    assert_plan(
        "¿Dónde está definida NAN_API_KEY?",
        DEFAULT_TOP_K,
        &Capabilities::full(),
        RuleId::R1,
        Strategy::LexicalOnly,
        FusionMode::KeywordOnly,
        "identifier_lookup",
    );
    // §3 row 3: temporal cues with temporal metadata -> TemporalRerank by R2.
    assert_plan(
        "¿Qué cambió en la configuración desde octubre?",
        DEFAULT_TOP_K,
        &Capabilities::full(),
        RuleId::R2,
        Strategy::TemporalAsOf,
        FusionMode::Weighted,
        "temporal_cues",
    );
    // §3 row 4: no graph store in the audited build -> continues to R5.
    let no_graph = Capabilities {
        graph: rhizoma_domain::CapabilityState::Unavailable,
        ..Capabilities::full()
    };
    assert_plan(
        "¿Qué proyectos utilizan el mismo proveedor?",
        DEFAULT_TOP_K,
        &no_graph,
        RuleId::R5,
        Strategy::HybridWeighted,
        FusionMode::Weighted,
        "definition_intent",
    );
    let plan = plan_for(
        "¿Qué proyectos utilizan el mismo proveedor?",
        DEFAULT_TOP_K,
        &no_graph,
    );
    assert!(
        plan.pruned.contains(&rhizoma_retrieval::PrunedStrategy {
            strategy: Strategy::GraphExpand,
            reason: DegradedReason::GraphProviderUnavailable,
        }),
        "the pruned graph strategy is recorded, never swallowed"
    );
    // §3 row 5: breadth cue -> CandidateExpansion by R4 (the hybrid floor plan
    // with a widened pool; the audited build has no graph provider).
    assert_plan(
        "Encuentra todos los recuerdos relacionados con este proyecto.",
        DEFAULT_TOP_K,
        &no_graph,
        RuleId::R4,
        Strategy::HybridWeighted,
        FusionMode::Weighted,
        "candidate_expansion",
    );
    let breadth = plan_for(
        "Encuentra todos los recuerdos relacionados con este proyecto.",
        DEFAULT_TOP_K,
        &no_graph,
    );
    assert_eq!(
        breadth.pool_width,
        DEFAULT_TOP_K.max(DEFAULT_RERANK_DEPTH) * 2,
        "a breadth plan widens the pool, top_k stays put"
    );
}

#[test]
fn a_relational_query_with_a_graph_provider_takes_the_graph_plan() {
    assert_plan(
        "¿Qué proyectos utilizan el mismo proveedor?",
        DEFAULT_TOP_K,
        &Capabilities::full(),
        RuleId::R3,
        Strategy::GraphExpand,
        FusionMode::Weighted,
        "relational_cues",
    );
}

#[test]
fn the_routing_table_covers_every_query_type() {
    let caps = Capabilities::full();

    // lexical / keyword
    assert_plan(
        "¿Dónde está definida NAN_API_KEY?",
        10,
        &caps,
        RuleId::R1,
        Strategy::LexicalOnly,
        FusionMode::KeywordOnly,
        "identifier_lookup",
    );
    // quoted literal lookup
    assert_plan(
        "buscar \"servidor reinicia\"",
        10,
        &caps,
        RuleId::R1,
        Strategy::LexicalOnly,
        FusionMode::KeywordOnly,
        "identifier_lookup",
    );
    // vector / semantic: conceptual class with at least three terms
    assert_plan(
        "el servidor reinicia la cache automaticamente",
        10,
        &caps,
        RuleId::R12,
        Strategy::Semantic,
        FusionMode::Weighted,
        "conceptual_semantic",
    );
    // entity / relational with a graph provider
    assert_plan(
        "¿Qué proyectos utilizan el mismo proveedor?",
        10,
        &caps,
        RuleId::R3,
        Strategy::GraphExpand,
        FusionMode::Weighted,
        "relational_cues",
    );
    // entity lookup: identifier with a definition particle
    assert_plan(
        "¿Qué significa NAN_API_KEY?",
        10,
        &caps,
        RuleId::R11,
        Strategy::EntityLookup,
        FusionMode::Weighted,
        "entity_lookup",
    );
    // temporal with temporal fields
    assert_plan(
        "¿Qué cambió en la configuración desde octubre?",
        10,
        &caps,
        RuleId::R2,
        Strategy::TemporalAsOf,
        FusionMode::Weighted,
        "temporal_cues",
    );
    // episodic recall
    assert_plan(
        "¿cuando hablamos de la sesion anterior?",
        10,
        &caps,
        RuleId::R9,
        Strategy::EpisodicRecall,
        FusionMode::Weighted,
        "episodic_cues",
    );
    // intent recall
    assert_plan(
        "tengo que recordar la tarea pendiente del compromiso",
        10,
        &caps,
        RuleId::R10,
        Strategy::IntentRecall,
        FusionMode::Weighted,
        "intent_cues",
    );
    // hybrid floor: ambiguity guard on an empty query
    assert_plan(
        "",
        10,
        &caps,
        RuleId::R6,
        Strategy::HybridWeighted,
        FusionMode::Weighted,
        "ambiguous_query",
    );
    // hybrid floor: nothing matched
    assert_plan(
        "xyzzy",
        10,
        &caps,
        RuleId::R8,
        Strategy::HybridWeighted,
        FusionMode::Weighted,
        "default_hybrid",
    );
    // wide window: reciprocal rank fusion
    assert_plan(
        "xyzzy",
        25,
        &caps,
        RuleId::R7,
        Strategy::ReciprocalRank,
        FusionMode::ReciprocalRank,
        "wide_window",
    );
}

#[test]
fn no_semantic_provider_takes_the_keyword_floor_and_says_so() {
    let plan = plan_for(
        "¿Qué significa configurar la API key?",
        DEFAULT_TOP_K,
        &Capabilities::keyword_only(),
    );
    assert_eq!(plan.rule_id, RuleId::R0);
    assert_eq!(plan.strategies, vec![Strategy::LexicalOnly]);
    assert_eq!(plan.fusion, FusionMode::KeywordOnly);
    assert_eq!(plan.rule_reason, "no_semantic_provider");
    assert!(plan.pruned.contains(&rhizoma_retrieval::PrunedStrategy {
        strategy: Strategy::HybridWeighted,
        reason: DegradedReason::NoSemanticProvider,
    }));
}

#[test]
fn temporal_cues_without_temporal_fields_fall_to_the_hybrid_floor() {
    let caps = Capabilities {
        temporal_fields: rhizoma_domain::CapabilityState::Unavailable,
        ..Capabilities::full()
    };
    let plan = plan_for("¿Qué cambió en la configuración desde octubre?", 10, &caps);
    assert_eq!(
        plan.rule_id,
        RuleId::R8,
        "the audited R2 is inert without temporal fields"
    );
    assert_eq!(plan.strategies[0], Strategy::HybridWeighted);
    assert!(plan.pruned.contains(&rhizoma_retrieval::PrunedStrategy {
        strategy: Strategy::TemporalAsOf,
        reason: DegradedReason::NoTemporalFields,
    }));
}

#[test]
fn the_plan_is_deterministic_and_serialisable() {
    let caps = Capabilities::full();
    let query = "¿Dónde está definida NAN_API_KEY?";
    let features = analyze(query);
    let selector = RulePlanSelector::new();
    let first = selector.select(&Query::new(query, 10), &features, &caps);
    let second = selector.select(&Query::new(query, 10), &features, &caps);
    assert_eq!(first, second);
    assert_eq!(first.id.as_str(), "plan-v1-R1");

    // Two different queries produce different plans: the pipeline is not always
    // the same one.
    let lexical = plan_for("¿Dónde está definida NAN_API_KEY?", 10, &caps);
    let semantic = plan_for("el servidor reinicia la cache automaticamente", 10, &caps);
    let temporal = plan_for("¿Qué cambió en la configuración desde octubre?", 10, &caps);
    assert_ne!(lexical.strategies, semantic.strategies);
    assert_ne!(semantic.strategies, temporal.strategies);
    assert_ne!(lexical.fusion, temporal.fusion);
    assert_ne!(lexical.rule_id, temporal.rule_id);
}

#[test]
fn the_documented_rule_table_matches_the_decisions() {
    let caps = Capabilities::full();
    let cases: Vec<(&str, usize)> = vec![
        ("¿Dónde está definida NAN_API_KEY?", 10),
        ("¿Qué cambió en la configuración desde octubre?", 10),
        ("¿Qué proyectos utilizan el mismo proveedor?", 10),
        (
            "Encuentra todos los recuerdos relacionados con este proyecto.",
            10,
        ),
        ("¿Qué significa configurar la API key?", 10),
        ("", 10),
        ("xyzzy", 25),
        ("¿cuando hablamos de la sesion anterior?", 10),
        ("tengo que recordar la tarea pendiente del compromiso", 10),
        ("¿Qué significa NAN_API_KEY?", 10),
        ("el servidor reinicia la cache automaticamente", 10),
        ("xyzzy", 10),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for (query, top_k) in cases {
        let features = analyze(query);
        let (rule, reason, strategy) =
            RulePlanSelector::rule_for(&Query::new(query, top_k), &features, &caps);
        let doc = RULE_TABLE
            .iter()
            .find(|doc| doc.rule == rule)
            .expect("every rule is documented in RULE_TABLE");
        assert_eq!(doc.reason, reason);
        assert_eq!(doc.strategy, strategy);
        seen.insert(rule);
    }
    // Every rule of the table is exercised by at least one case except R0 (no
    // provider) and R3/R2 which are covered above.
    assert!(seen.contains(&RuleId::R1));
    assert!(seen.contains(&RuleId::R7));
    assert!(seen.contains(&RuleId::R8));
    assert!(RULE_TABLE.last().expect("table is not empty").rule == RuleId::R8);
}

#[test]
fn the_explicit_override_always_wins_and_degrades_loudly() {
    let caps = Capabilities::full();
    let plan = explicit_plan(Strategy::ReciprocalRank, 10, DEFAULT_RERANK_DEPTH, &caps);
    assert_eq!(plan.rule_id, RuleId::Explicit);
    assert_eq!(plan.strategies, vec![Strategy::ReciprocalRank]);
    assert_eq!(plan.fusion, FusionMode::ReciprocalRank);
    assert!(plan.plan_reason.contains("explicit"));

    // A semantic strategy without a provider degrades to the keyword floor.
    let degraded = explicit_plan(
        Strategy::Semantic,
        10,
        DEFAULT_RERANK_DEPTH,
        &Capabilities::keyword_only(),
    );
    assert_eq!(degraded.strategies, vec![Strategy::LexicalOnly]);
    assert!(
        degraded
            .pruned
            .contains(&rhizoma_retrieval::PrunedStrategy {
                strategy: Strategy::Semantic,
                reason: DegradedReason::NoSemanticProvider,
            })
    );

    // Bm25 is reachable only through the explicit override; it is lexical, so it
    // needs no embedder and keeps its own strategy and the keyword-only combiner.
    let bm25 = explicit_plan(Strategy::Bm25, 10, DEFAULT_RERANK_DEPTH, &caps);
    assert_eq!(bm25.strategies, vec![Strategy::Bm25]);
    assert_eq!(bm25.fusion, FusionMode::KeywordOnly);
    let lexical_bm25 = explicit_plan(
        Strategy::Bm25,
        10,
        DEFAULT_RERANK_DEPTH,
        &Capabilities::keyword_only(),
    );
    assert_eq!(lexical_bm25.strategies, vec![Strategy::Bm25]);
    assert!(
        lexical_bm25
            .pruned
            .iter()
            .all(|entry| entry.strategy != Strategy::Bm25)
    );

    let graph = explicit_plan(
        Strategy::GraphExpand,
        10,
        DEFAULT_RERANK_DEPTH,
        &Capabilities::keyword_only(),
    );
    assert_eq!(graph.strategies, vec![Strategy::LexicalOnly]);
    assert!(graph.pruned.contains(&rhizoma_retrieval::PrunedStrategy {
        strategy: Strategy::GraphExpand,
        reason: DegradedReason::GraphProviderUnavailable,
    }));
}

#[test]
fn pool_width_is_separate_from_top_k() {
    let caps = Capabilities::full();
    let plan = plan_for("xyzzy", 5, &caps);
    assert_eq!(plan.top_k, 5);
    assert_eq!(
        plan.pool_width, DEFAULT_RERANK_DEPTH,
        "pool_width = max(top_k, rerank_depth), independent from top_k"
    );
    let big = plan_for("xyzzy", 30, &caps);
    assert_eq!(big.top_k, 30);
    assert_eq!(big.pool_width, 30);
    assert_eq!(big.rule_id, RuleId::R7);
}

#[test]
fn capability_pruning_records_every_absent_capability_the_query_asked_for() {
    // A query carrying both temporal and relational cues on a build with no
    // provider, no graph and no temporal fields: every gap is recorded.
    let plan = plan_for(
        "desde octubre los proyectos utilizan el mismo proveedor",
        10,
        &Capabilities::keyword_only(),
    );
    assert_eq!(plan.strategies, vec![Strategy::LexicalOnly]);
    assert_eq!(plan.fusion, FusionMode::KeywordOnly);
    let reasons: Vec<DegradedReason> = plan.pruned.iter().map(|entry| entry.reason).collect();
    assert!(reasons.contains(&DegradedReason::NoSemanticProvider));
    assert!(reasons.contains(&DegradedReason::GraphProviderUnavailable));
    assert!(reasons.contains(&DegradedReason::NoTemporalFields));

    // A purely literal query asks for nothing else: only the missing embedder.
    let literal = plan_for(
        "¿Dónde está definida NAN_API_KEY?",
        10,
        &Capabilities::keyword_only(),
    );
    let reasons: Vec<DegradedReason> = literal.pruned.iter().map(|entry| entry.reason).collect();
    assert_eq!(reasons, vec![DegradedReason::NoSemanticProvider]);
}
