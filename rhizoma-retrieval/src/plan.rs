//! The deterministic `PlanSelector`: query features plus a capability snapshot
//! decide the retrieval plan, never an LLM call and never the clock.
//!
//! The audited rule table of `docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md`
//! §3 (`R0`..`R8`, first true rule wins, `R8` is the catch-all floor)
//! (`[Verificado]` in `src/rhizoma/core/gating.py`) is preserved verbatim for
//! `R0`..`R8`. Four additive rules sit between `R7` and the `R8` floor so the
//! audited rows keep their decisions while the remaining query types of the
//! ADR-008 strategy vocabulary become routable (R11 sits before R5 so an
//! identifier inside a definition question searches its entity key first; no
//! audited reference row carries an identifier with a definition particle):
//!
//! | Rule | Condition | Strategy | Note |
//! | --- | --- | --- | --- |
//! | R0 | no semantic provider available (`embedder` or `vectors` unavailable) | [`Strategy::LexicalOnly`] | the keyword floor; records `no_semantic_provider` |
//! | R1 | identifier and `paraphrase_score < 0.3`, or a quoted term | [`Strategy::LexicalOnly`] | literal lookup |
//! | R2 | at least one temporal cue and temporal fields available | [`Strategy::TemporalAsOf`] | without temporal fields records `no_temporal_fields` and continues |
//! | R3 | at least one relational cue and a graph provider available | [`Strategy::GraphExpand`] | without a graph records `graph_provider_unavailable` and continues |
//! | R4 | at least one breadth cue | [`Strategy::HybridWeighted`] | pool widened (`pool_width`), `candidate_expansion` |
//! | R11 | identifier with a definition particle (`paraphrase_score >= 0.3`) | [`Strategy::EntityLookup`] | entity keys are searched before prose |
//! | R5 | `paraphrase_score >= 0.6` | [`Strategy::HybridWeighted`] | definition intent |
//! | R6 | `ambiguity >= 0.5` | [`Strategy::HybridWeighted`] | guard for an ambiguous or empty query |
//! | R7 | `top_k >= 20` | [`Strategy::ReciprocalRank`] | wide window, `RRF(k = 60)` |
//! | R9 | at least one episodic cue | [`Strategy::EpisodicRecall`] | restricts the pool to kind A |
//! | R10 | at least one intent cue | [`Strategy::IntentRecall`] | restricts the pool to kind E |
//! | R12 | conceptual class with at least 3 terms | [`Strategy::Semantic`] | vector-primary plan |
//! | R8 | no earlier rule matched | [`Strategy::HybridWeighted`] | the measured default floor |
//!
//! Selection is deterministic and ordered (first matching rule wins), never an
//! LLM call: [`PlanSelector::select`] reads only [`QueryFeatures`] and the
//! [`Capabilities`] snapshot. Absent capabilities prune strategies and the plan
//! records the closed [`DegradedReason`] why, so a degradation is a value, never
//! a silent change of pipeline.
//!
//! `pool_width` is separated from `top_k` on purpose (ADR-008): the audited
//! local analysis records that the default MCP path requests exactly `top_k`
//! candidates so later stages cannot improve reachability `[Declarado]`. Here
//! `pool_width = max(top_k, rerank_depth)` by default and doubled on a breadth
//! plan, and `rerank_depth` stays 20 as in the audited default.

use rhizoma_domain::{CapabilityState, DegradedReason};
use rhizoma_intelligence::SignalWeights;
use serde::{Deserialize, Serialize};

use crate::fusion::FusionMode;
use crate::query::{QueryClass, QueryFeatures};

/// Version of the plan shape; bump on any change of the fields' meaning.
pub const PLAN_VERSION: u32 = 1;

/// Audited default rerank depth (`SmartRetrieval(rerank_depth=20)`).
pub const DEFAULT_RERANK_DEPTH: usize = 20;

/// Audited default result count (`SmartRetrieval(top_k=10)`).
pub const DEFAULT_TOP_K: usize = 10;

/// Threshold below which an identifier query is a literal lookup (audited `R1`).
pub const PARAPHRASE_IDENTIFIER_MAX: f64 = 0.3;

/// Threshold at which a paraphrase score counts as definition intent (audited `R5`).
pub const PARAPHRASE_DEFINITION_MIN: f64 = 0.6;

/// Threshold at which an ambiguous query takes the guarded hybrid plan (audited `R6`).
pub const AMBIGUITY_MIN: f64 = 0.5;

/// Window width at which reciprocal rank fusion is selected (audited `R7`).
pub const WIDE_WINDOW_MIN_TOP_K: usize = 20;

/// Minimum useful terms for the conceptual/semantic rule (`R12`).
pub const CONCEPTUAL_SEMANTIC_MIN_TERMS: usize = 3;

/// Factor by which a breadth plan widens the candidate pool (`R4`).
pub const POOL_EXPANSION_FACTOR: usize = 2;

/// Bounded graph expansion depth (ADR-008: one hop).
pub const GRAPH_MAX_DEPTH: u32 = 1;

/// Analytical strategies of the ADR-008 vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    /// Lexical-only floor: the keyword path with no provider and no network.
    LexicalOnly,
    /// BM25 lexical ranking over the FTS5/inverted index.
    Bm25,
    /// Vector search: cosine over the pool, requires an embedder.
    Semantic,
    /// The audited default: weighted fusion `0.2/0.5/0.3`, rerank depth 20.
    HybridWeighted,
    /// Fusion by ranks (`RRF(k = 60)`).
    ReciprocalRank,
    /// Entity-key lookup before prose scoring.
    EntityLookup,
    /// Bounded relational expansion over a graph provider.
    GraphExpand,
    /// Temporal as-of/recency plan (ADR-005).
    TemporalAsOf,
    /// Episodic recall (session/event, kind A).
    EpisodicRecall,
    /// Intent recall (prospective/commitments, kind E).
    IntentRecall,
    /// "What do I know" recall (metamemory, kind H).
    Metacognitive,
}

impl Strategy {
    /// Every strategy, in the ADR-008 declaration order.
    pub const ALL: [Strategy; 11] = [
        Strategy::LexicalOnly,
        Strategy::Bm25,
        Strategy::Semantic,
        Strategy::HybridWeighted,
        Strategy::ReciprocalRank,
        Strategy::EntityLookup,
        Strategy::GraphExpand,
        Strategy::TemporalAsOf,
        Strategy::EpisodicRecall,
        Strategy::IntentRecall,
        Strategy::Metacognitive,
    ];

    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LexicalOnly => "lexical_only",
            Self::Bm25 => "bm25",
            Self::Semantic => "semantic",
            Self::HybridWeighted => "hybrid_weighted",
            Self::ReciprocalRank => "reciprocal_rank",
            Self::EntityLookup => "entity_lookup",
            Self::GraphExpand => "graph_expand",
            Self::TemporalAsOf => "temporal_as_of",
            Self::EpisodicRecall => "episodic_recall",
            Self::IntentRecall => "intent_recall",
            Self::Metacognitive => "metacognitive",
        }
    }

    /// Whether the strategy needs the semantic capability (embedder + vectors).
    pub const fn needs_semantics(self) -> bool {
        !matches!(self, Self::LexicalOnly | Self::Bm25)
    }

    /// The memory kind this strategy restricts the pool to, when any.
    pub const fn kind_filter(self) -> Option<MemoryKindTag> {
        match self {
            Self::EpisodicRecall => Some(MemoryKindTag::Episodic),
            Self::IntentRecall => Some(MemoryKindTag::Prospective),
            Self::Metacognitive => Some(MemoryKindTag::Metamemory),
            _ => None,
        }
    }
}

/// Memory kind a plan restricts its pool to (a plain tag, mapped to
/// [`rhizoma_domain::MemoryKind`] by the engine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKindTag {
    /// Kind A.
    Episodic,
    /// Kind E.
    Prospective,
    /// Kind H.
    Metamemory,
}

/// Traceable rule identifier: the audited `R0`..`R8` plus the additive `R9`..`R12`
/// and the explicit operator override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RuleId {
    /// No semantic provider available.
    R0,
    /// Identifier/quoted literal lookup.
    R1,
    /// Temporal plan with temporal fields.
    R2,
    /// Relational plan with a graph provider.
    R3,
    /// Breadth / candidate expansion.
    R4,
    /// Definition intent.
    R5,
    /// Ambiguity guard.
    R6,
    /// Wide window (reciprocal rank).
    R7,
    /// Additive: episodic cues.
    R9,
    /// Additive: intent cues.
    R10,
    /// Additive: identifier with paraphrastic intent.
    R11,
    /// Additive: conceptual semantic plan.
    R12,
    /// Catch-all floor.
    R8,
    /// Explicit operator override (`strategy` named by the caller).
    Explicit,
}

impl RuleId {
    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R0 => "R0",
            Self::R1 => "R1",
            Self::R2 => "R2",
            Self::R3 => "R3",
            Self::R4 => "R4",
            Self::R5 => "R5",
            Self::R6 => "R6",
            Self::R7 => "R7",
            Self::R8 => "R8",
            Self::R9 => "R9",
            Self::R10 => "R10",
            Self::R11 => "R11",
            Self::R12 => "R12",
            Self::Explicit => "EXPLICIT",
        }
    }

    /// Rules in execution order (the catch-all `R8` is last).
    pub const ORDER: [RuleId; 14] = [
        RuleId::R0,
        RuleId::R1,
        RuleId::R2,
        RuleId::R3,
        RuleId::R4,
        RuleId::R11,
        RuleId::R5,
        RuleId::R6,
        RuleId::R7,
        RuleId::R9,
        RuleId::R10,
        RuleId::R12,
        RuleId::R8,
        RuleId::Explicit,
    ];
}

/// Stable identifier of one plan (`plan-v{version}-{rule}`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlanId(String);

impl PlanId {
    /// Builds the deterministic id of a rule at a plan version.
    pub fn for_rule(rule: RuleId, version: u32) -> Self {
        Self(format!("plan-v{version}-{}", rule.as_str()))
    }

    /// Borrows the id string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for PlanId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Capability snapshot the router reads (ADR-008/ADR-009).
///
/// Every field is a [`CapabilityState`]: available, unavailable, or degraded
/// with a closed reason. A capability that is not available prunes the
/// strategies that depend on it and the plan records why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Embedding provider availability.
    pub embedder: CapabilityState,
    /// Rerank provider availability.
    pub reranker: CapabilityState,
    /// Graph provider availability.
    pub graph: CapabilityState,
    /// Corpus embedding vectors availability.
    pub vectors: CapabilityState,
    /// Temporal metadata availability (`created_at`/`updated_at` on candidates).
    pub temporal_fields: CapabilityState,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self::keyword_only()
    }
}

impl Capabilities {
    /// No provider at all: the deterministic keyword floor.
    pub const fn keyword_only() -> Self {
        Self {
            embedder: CapabilityState::Unavailable,
            reranker: CapabilityState::Unavailable,
            graph: CapabilityState::Unavailable,
            vectors: CapabilityState::Unavailable,
            temporal_fields: CapabilityState::Unavailable,
        }
    }

    /// Every capability present: embedder, reranker, vectors, graph, temporal fields.
    pub const fn full() -> Self {
        Self {
            embedder: CapabilityState::Available,
            reranker: CapabilityState::Available,
            graph: CapabilityState::Available,
            vectors: CapabilityState::Available,
            temporal_fields: CapabilityState::Available,
        }
    }

    /// Whether the semantic path can run (embedder and vectors both available).
    pub fn embedded(&self) -> bool {
        self.embedder.is_available() && self.vectors.is_available()
    }
}

/// One strategy pruned by an absent capability, with the closed reason why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrunedStrategy {
    /// The strategy that could not run.
    pub strategy: Strategy,
    /// The closed degradation reason.
    pub reason: DegradedReason,
}

/// The request surface the selector reads: the query text and `top_k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    /// Query text verbatim.
    pub text: String,
    /// Requested number of results.
    pub top_k: usize,
}

impl Query {
    /// Builds a query with an explicit `top_k`.
    pub fn new(text: impl Into<String>, top_k: usize) -> Self {
        Self {
            text: text.into(),
            top_k,
        }
    }

    /// Builds a query with the audited default `top_k` (10).
    pub fn with_default_top_k(text: impl Into<String>) -> Self {
        Self::new(text, DEFAULT_TOP_K)
    }
}

/// One retrieval plan: the decision, the strategies, the bounds and the reasons.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalPlan {
    /// Stable plan identifier.
    pub id: PlanId,
    /// Traceable rule that decided the plan.
    pub rule_id: RuleId,
    /// Closed reason why this rule matched.
    pub rule_reason: &'static str,
    /// Human-readable explanation of the plan (Studio `/api/retrieval-explain`).
    pub plan_reason: String,
    /// Strategies to execute; element 0 is the primary, the rest are support.
    pub strategies: Vec<Strategy>,
    /// Fusion combiner the plan names.
    pub fusion: FusionMode,
    /// Composite rank weights (audited default `0.2/0.5/0.3/0.0`).
    pub weights: SignalWeights,
    /// Candidate pool width, separated from `top_k`.
    pub pool_width: usize,
    /// Requested number of results.
    pub top_k: usize,
    /// Rerank window depth (audited default 20).
    pub rerank_depth: usize,
    /// Whether a dedup stage is allowed (off by default in the audited path).
    pub allow_dedup: bool,
    /// Whether temporal scoring is allowed.
    pub allow_temporal: bool,
    /// Whether contradiction rules may run downstream.
    pub allow_contradiction: bool,
    /// Whether forgetting/decay policy may run downstream.
    pub allow_forgetting: bool,
    /// Expected provider calls (embed + rerank + graph).
    pub estimated_calls: u32,
    /// Version of the plan shape.
    pub plan_version: u32,
    /// Strategies pruned by absent capabilities, with their closed reasons.
    pub pruned: Vec<PrunedStrategy>,
}

impl RetrievalPlan {
    /// Whether the plan's pipeline needs the semantic capability at all.
    pub fn needs_semantics(&self) -> bool {
        self.strategies
            .iter()
            .any(|strategy| strategy.needs_semantics())
    }

    /// Whether the plan runs the rerank window.
    pub fn needs_rerank(&self) -> bool {
        self.strategies.iter().any(|strategy| {
            matches!(
                strategy,
                Strategy::HybridWeighted
                    | Strategy::TemporalAsOf
                    | Strategy::GraphExpand
                    | Strategy::Semantic
                    | Strategy::ReciprocalRank
            )
        }) && self.rerank_depth > 0
    }

    /// Whether the plan carries a graph strategy.
    pub fn has_graph(&self) -> bool {
        self.strategies.contains(&Strategy::GraphExpand)
    }

    /// Whether the plan carries a temporal strategy.
    pub fn has_temporal(&self) -> bool {
        self.strategies.contains(&Strategy::TemporalAsOf)
    }

    /// The memory-kind filter the plan imposes, when any.
    pub fn kind_filter(&self) -> Option<MemoryKindTag> {
        self.strategies
            .iter()
            .find_map(|strategy| strategy.kind_filter())
    }
}

/// Documented rule table: one entry per rule, so the router's contract is data
/// the tests can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleDoc {
    /// Rule identifier.
    pub rule: RuleId,
    /// Condition in prose (the audited table's "Condición" column).
    pub condition: &'static str,
    /// Primary strategy the rule selects when its capabilities hold.
    pub strategy: Strategy,
    /// Closed reason the rule records when it matches.
    pub reason: &'static str,
}

/// The router rule table in execution order (audited `R0`..`R8` plus additive
/// `R9`..`R12`; `R8` stays the floor and the `Explicit` override is not a rule).
pub const RULE_TABLE: [RuleDoc; 13] = [
    RuleDoc {
        rule: RuleId::R0,
        condition: "no semantic provider available",
        strategy: Strategy::LexicalOnly,
        reason: "no_semantic_provider",
    },
    RuleDoc {
        rule: RuleId::R1,
        condition: "identifier and paraphrase_score < 0.3, or a quoted term",
        strategy: Strategy::LexicalOnly,
        reason: "identifier_lookup",
    },
    RuleDoc {
        rule: RuleId::R2,
        condition: "at least one temporal cue and temporal fields",
        strategy: Strategy::TemporalAsOf,
        reason: "temporal_cues",
    },
    RuleDoc {
        rule: RuleId::R3,
        condition: "at least one relational cue and a graph provider",
        strategy: Strategy::GraphExpand,
        reason: "relational_cues",
    },
    RuleDoc {
        rule: RuleId::R4,
        condition: "at least one breadth cue",
        strategy: Strategy::HybridWeighted,
        reason: "candidate_expansion",
    },
    RuleDoc {
        rule: RuleId::R11,
        condition: "identifier with a definition particle",
        strategy: Strategy::EntityLookup,
        reason: "entity_lookup",
    },
    RuleDoc {
        rule: RuleId::R5,
        condition: "paraphrase_score >= 0.6",
        strategy: Strategy::HybridWeighted,
        reason: "definition_intent",
    },
    RuleDoc {
        rule: RuleId::R6,
        condition: "ambiguity >= 0.5",
        strategy: Strategy::HybridWeighted,
        reason: "ambiguous_query",
    },
    RuleDoc {
        rule: RuleId::R7,
        condition: "top_k >= 20",
        strategy: Strategy::ReciprocalRank,
        reason: "wide_window",
    },
    RuleDoc {
        rule: RuleId::R9,
        condition: "at least one episodic cue",
        strategy: Strategy::EpisodicRecall,
        reason: "episodic_cues",
    },
    RuleDoc {
        rule: RuleId::R10,
        condition: "at least one intent cue",
        strategy: Strategy::IntentRecall,
        reason: "intent_cues",
    },
    RuleDoc {
        rule: RuleId::R12,
        condition: "conceptual class with at least 3 terms",
        strategy: Strategy::Semantic,
        reason: "conceptual_semantic",
    },
    RuleDoc {
        rule: RuleId::R8,
        condition: "no earlier rule matched",
        strategy: Strategy::HybridWeighted,
        reason: "default_hybrid",
    },
];

/// The deterministic selector port (ADR-008).
pub trait PlanSelector: Send + Sync {
    /// Selects the plan for `query` from its features and the capability snapshot.
    fn select(&self, query: &Query, features: &QueryFeatures, caps: &Capabilities)
    -> RetrievalPlan;
}

/// The one production selector: first matching rule of [`RULE_TABLE`] wins.
#[derive(Debug, Clone, Copy, Default)]
pub struct RulePlanSelector;

impl RulePlanSelector {
    /// Builds the selector (it is stateless).
    pub fn new() -> Self {
        Self
    }

    /// The documented rule table, in execution order.
    pub fn rules() -> &'static [RuleDoc] {
        &RULE_TABLE
    }

    /// Decides the rule and its closed reason without building the plan.
    pub fn rule_for(
        query: &Query,
        features: &QueryFeatures,
        caps: &Capabilities,
    ) -> (RuleId, &'static str, Strategy) {
        if !caps.embedded() {
            return (RuleId::R0, rule_reason(RuleId::R0), Strategy::LexicalOnly);
        }
        if (features.has_identifier && features.paraphrase_score < PARAPHRASE_IDENTIFIER_MAX)
            || features.has_quoted_term
        {
            return (RuleId::R1, rule_reason(RuleId::R1), Strategy::LexicalOnly);
        }
        if !features.temporal_cues.is_empty() && caps.temporal_fields.is_available() {
            return (RuleId::R2, rule_reason(RuleId::R2), Strategy::TemporalAsOf);
        }
        if !features.relational_cues.is_empty() && caps.graph.is_available() {
            return (RuleId::R3, rule_reason(RuleId::R3), Strategy::GraphExpand);
        }
        if !features.breadth_cues.is_empty() {
            return (
                RuleId::R4,
                rule_reason(RuleId::R4),
                Strategy::HybridWeighted,
            );
        }
        if features.has_identifier && features.paraphrase_score >= PARAPHRASE_IDENTIFIER_MAX {
            return (
                RuleId::R11,
                rule_reason(RuleId::R11),
                Strategy::EntityLookup,
            );
        }
        if features.paraphrase_score >= PARAPHRASE_DEFINITION_MIN {
            return (
                RuleId::R5,
                rule_reason(RuleId::R5),
                Strategy::HybridWeighted,
            );
        }
        if features.ambiguity >= AMBIGUITY_MIN {
            return (
                RuleId::R6,
                rule_reason(RuleId::R6),
                Strategy::HybridWeighted,
            );
        }
        if query.top_k >= WIDE_WINDOW_MIN_TOP_K {
            return (
                RuleId::R7,
                rule_reason(RuleId::R7),
                Strategy::ReciprocalRank,
            );
        }
        if !features.episodic_cues.is_empty() {
            return (
                RuleId::R9,
                rule_reason(RuleId::R9),
                Strategy::EpisodicRecall,
            );
        }
        if !features.intent_cues.is_empty() {
            return (
                RuleId::R10,
                rule_reason(RuleId::R10),
                Strategy::IntentRecall,
            );
        }
        if features.query_class == QueryClass::Conceptual
            && features.n_terms >= CONCEPTUAL_SEMANTIC_MIN_TERMS
        {
            return (RuleId::R12, rule_reason(RuleId::R12), Strategy::Semantic);
        }
        (
            RuleId::R8,
            rule_reason(RuleId::R8),
            Strategy::HybridWeighted,
        )
    }
}

/// The documented closed reason of one rule.
fn rule_reason(rule: RuleId) -> &'static str {
    RULE_TABLE
        .iter()
        .find(|doc| doc.rule == rule)
        .map_or("unknown_rule", |doc| doc.reason)
}

impl PlanSelector for RulePlanSelector {
    fn select(
        &self,
        query: &Query,
        features: &QueryFeatures,
        caps: &Capabilities,
    ) -> RetrievalPlan {
        let rerank_depth = DEFAULT_RERANK_DEPTH;
        let (rule_id, rule_reason, strategy) = Self::rule_for(query, features, caps);
        build_plan(
            rule_id,
            rule_reason,
            strategy,
            query.top_k,
            rerank_depth,
            caps,
            rule_id == RuleId::R4,
            !features.temporal_cues.is_empty(),
            !features.relational_cues.is_empty(),
        )
    }
}

/// Builds the plan for an explicit operator override (`SearchRequest::strategy`).
///
/// The audited repository honours an explicit strategy over the router
/// (`NAN_STRATEGY`), and it always wins. A strategy whose capability is absent
/// degrades to the keyword floor and records the closed reason.
pub fn explicit_plan(
    strategy: Strategy,
    top_k: usize,
    rerank_depth: usize,
    caps: &Capabilities,
) -> RetrievalPlan {
    let mut pruned = Vec::new();
    let effective = if strategy == Strategy::GraphExpand && !caps.graph.is_available() {
        pruned.push(PrunedStrategy {
            strategy,
            reason: DegradedReason::GraphProviderUnavailable,
        });
        Strategy::LexicalOnly
    } else if strategy.needs_semantics() && !caps.embedded() {
        pruned.push(PrunedStrategy {
            strategy,
            reason: DegradedReason::NoSemanticProvider,
        });
        Strategy::LexicalOnly
    } else {
        strategy
    };
    let mut plan = build_plan(
        RuleId::Explicit,
        "explicit_strategy",
        effective,
        top_k,
        rerank_depth,
        caps,
        false,
        false,
        false,
    );
    plan.plan_reason = format!(
        "explicit strategy override: {} ({})",
        strategy.as_str(),
        effective.as_str()
    );
    for entry in pruned {
        if !plan.pruned.contains(&entry) {
            plan.pruned.push(entry);
        }
    }
    plan
}

#[allow(clippy::too_many_arguments)]
fn build_plan(
    rule_id: RuleId,
    rule_reason: &'static str,
    strategy: Strategy,
    top_k: usize,
    rerank_depth: usize,
    caps: &Capabilities,
    breadth: bool,
    temporal_cues: bool,
    relational_cues: bool,
) -> RetrievalPlan {
    let strategies = strategies_for(strategy);
    let fusion = fusion_for(strategy);
    let base_pool = top_k.max(rerank_depth).max(1);
    let pool_width = if breadth {
        base_pool * POOL_EXPANSION_FACTOR
    } else {
        base_pool
    };
    let mut pruned = pruned_for_capabilities(caps, temporal_cues, relational_cues);

    // A capability that the plan's own strategy needs and does not have is a
    // degradation of this plan, not a silent substitution.
    if !caps.embedded() && strategies.iter().any(|item| item.needs_semantics()) {
        pruned.push(PrunedStrategy {
            strategy: strategies[0],
            reason: DegradedReason::NoSemanticProvider,
        });
        return assemble_plan(
            rule_id,
            rule_reason,
            format!(
                "rule {} selected {} but no semantic provider is available; keyword floor",
                rule_id.as_str(),
                strategy.as_str()
            ),
            vec![Strategy::LexicalOnly],
            FusionMode::KeywordOnly,
            pool_width,
            top_k,
            rerank_depth,
            caps,
            pruned,
        );
    }
    if strategy == Strategy::GraphExpand && !caps.graph.is_available() {
        pruned.push(PrunedStrategy {
            strategy: Strategy::GraphExpand,
            reason: DegradedReason::GraphProviderUnavailable,
        });
        return assemble_plan(
            rule_id,
            rule_reason,
            format!(
                "rule {} selected graph_expand but no graph provider is available; hybrid floor",
                rule_id.as_str()
            ),
            vec![Strategy::HybridWeighted],
            FusionMode::Weighted,
            pool_width,
            top_k,
            rerank_depth,
            caps,
            pruned,
        );
    }
    assemble_plan(
        rule_id,
        rule_reason,
        format!(
            "rule {} ({}) selected {}",
            rule_id.as_str(),
            rule_reason,
            strategy.as_str()
        ),
        strategies,
        fusion,
        pool_width,
        top_k,
        rerank_depth,
        caps,
        pruned,
    )
}

/// The strategy list of one plan: primary first, supporting strategies after.
fn strategies_for(strategy: Strategy) -> Vec<Strategy> {
    match strategy {
        Strategy::LexicalOnly
        | Strategy::Bm25
        | Strategy::HybridWeighted
        | Strategy::ReciprocalRank => {
            vec![strategy]
        }
        Strategy::Semantic => vec![Strategy::Semantic, Strategy::LexicalOnly],
        Strategy::TemporalAsOf
        | Strategy::GraphExpand
        | Strategy::EpisodicRecall
        | Strategy::IntentRecall
        | Strategy::Metacognitive
        | Strategy::EntityLookup => vec![strategy, Strategy::HybridWeighted],
    }
}

/// The fusion combiner of one plan.
fn fusion_for(strategy: Strategy) -> FusionMode {
    match strategy {
        Strategy::LexicalOnly | Strategy::Bm25 => FusionMode::KeywordOnly,
        Strategy::ReciprocalRank => FusionMode::ReciprocalRank,
        _ => FusionMode::Weighted,
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_plan(
    rule_id: RuleId,
    rule_reason: &'static str,
    plan_reason: String,
    strategies: Vec<Strategy>,
    fusion: FusionMode,
    pool_width: usize,
    top_k: usize,
    rerank_depth: usize,
    caps: &Capabilities,
    pruned: Vec<PrunedStrategy>,
) -> RetrievalPlan {
    let semantic_calls = u32::from(strategies.iter().any(|strategy| strategy.needs_semantics()));
    let rerank_calls = u32::from(
        rerank_depth > 0
            && caps.reranker.is_available()
            && strategies.iter().any(|strategy| {
                matches!(
                    strategy,
                    Strategy::HybridWeighted
                        | Strategy::TemporalAsOf
                        | Strategy::GraphExpand
                        | Strategy::Semantic
                        | Strategy::ReciprocalRank
                )
            }),
    );
    let graph_calls = u32::from(strategies.contains(&Strategy::GraphExpand));
    RetrievalPlan {
        id: PlanId::for_rule(rule_id, PLAN_VERSION),
        rule_id,
        rule_reason,
        plan_reason,
        allow_dedup: false,
        allow_temporal: caps.temporal_fields.is_available(),
        allow_contradiction: false,
        allow_forgetting: false,
        estimated_calls: semantic_calls + rerank_calls + graph_calls,
        plan_version: PLAN_VERSION,
        strategies,
        fusion,
        weights: SignalWeights::default(),
        pool_width,
        top_k,
        rerank_depth,
        pruned,
    }
}

/// Prunings driven by the query's own cues: a capability that the query asked
/// for and the build does not have is recorded so the degradation is never
/// swallowed. An absent graph on a purely lexical query prunes nothing that
/// query wanted, so nothing is reported for it.
fn pruned_for_capabilities(
    caps: &Capabilities,
    temporal_cues: bool,
    relational_cues: bool,
) -> Vec<PrunedStrategy> {
    let mut pruned = Vec::new();
    if !caps.embedded() {
        pruned.push(PrunedStrategy {
            strategy: Strategy::HybridWeighted,
            reason: DegradedReason::NoSemanticProvider,
        });
    }
    if relational_cues && !caps.graph.is_available() {
        pruned.push(PrunedStrategy {
            strategy: Strategy::GraphExpand,
            reason: DegradedReason::GraphProviderUnavailable,
        });
    }
    if temporal_cues && !caps.temporal_fields.is_available() {
        pruned.push(PrunedStrategy {
            strategy: Strategy::TemporalAsOf,
            reason: DegradedReason::NoTemporalFields,
        });
    }
    pruned
}
