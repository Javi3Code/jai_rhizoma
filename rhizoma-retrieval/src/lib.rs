//! `rhizoma-retrieval` — adaptive retrieval engine (FASE 3, task T3, ADR-008).
//!
//! One request walks one adaptive pipeline: analyse the query
//! ([`query::analyze`]), select a plan with the deterministic rule router
//! ([`plan::RulePlanSelector`]), run the plan's strategies over injected data
//! providers, fuse the signals ([`fusion`]), optionally apply the
//! query-adaptive filter ([`adaptive`]) and deduplicate ([`dedup`]), tier and
//! select by the total order on `hybrid_score`
//! ([`tiering`]), and return the frozen result contract with an explanation
//! trace ([`result`], [`explain`]).
//!
//! **"No utilizar siempre el mismo pipeline".** Different queries produce
//! different plans, deterministically: the audited rule table `R0`..`R8` (first
//! true rule wins, `R8` the floor) plus the additive `R9`..`R12` routes for
//! episodic, intent, entity and conceptual queries. The full table lives in
//! [`plan::RULE_TABLE`] and every plan carries its `plan_id`, its `rule_id` and
//! a `plan_reason`.
//!
//! **Default parity.** The default plan is the audited one: weighted fusion
//! `0.2 / 0.5 / 0.3`, rerank depth `20`, `hybrid_score` as the only ordering
//! key, the ten mandatory result keys, and the closed `degraded_reason`
//! vocabulary of [`rhizoma_domain::DegradedReason`]. The keyword-only path
//! answers with no vector or embedding provider and no network.
//!
//! **Never fails hard.** A missing provider, a provider error, an empty pool, a
//! missing vector, a dimension mismatch or a corrupt sidecar degrades with a
//! closed reason; [`Retriever::search`] returns a [`SearchResult`], not a
//! `Result`.
//!
//! **Allowed dependencies (ADR-003).** `rhizoma-domain`, `rhizoma-observability`,
//! `rhizoma-temporal`, `rhizoma-intelligence`, `rhizoma-index`, `rhizoma-vector`,
//! `rhizoma-graph`. No `rhizoma-storage`, no `rhizoma-memory`: retrieval reads
//! through injected data/provider ports ([`providers`]).
//!
//! **Pure (ADR-003 rule 3).** No filesystem, no network, no thread spawning, no
//! wall-clock reads: clocks, capability snapshots and providers are parameters.

#![forbid(unsafe_code)]

pub mod adaptive;
pub mod dedup;
pub mod engine;
pub mod error;
pub mod evaluation;
mod expansion;
pub mod explain;
pub mod fusion;
pub mod plan;
pub mod providers;
pub mod query;
pub mod result;
pub mod telemetry;
pub mod tiering;

pub use adaptive::{AdaptiveFilterConfig, DEFAULT_ALPHA, DEFAULT_TAU_MIN, adaptive_threshold};
pub use dedup::{
    DEFAULT_DEDUP_THRESHOLD, DEFAULT_SHINGLE_SIZE, DedupCandidate, DedupConfig, DuplicateGroup,
    find_duplicates, jaccard, keep_indices, normalize_tokens, shingles,
};
pub use engine::{Retriever, SearchRequest};
pub use error::{RetrievalError, RetrievalResult};
pub use evaluation::{
    Checkpoint, CheckpointEvaluation, FactLabel, FactLabelEntry, evaluate_checkpoints,
};
pub use explain::{HitExplanation, PlanTrace, StageTrace};
pub use fusion::{
    DEFAULT_RRF_K, DEFAULT_W_KEYWORD, DEFAULT_W_RERANK, DEFAULT_W_SEMANTIC, FusionMode,
    NEUTRAL_SCORE, RRFFusion, WeightedFusion, fuse, fuse_convex, fuse_gated, fuse_logodds,
    lexical_gate_opens, normalize_convex, normalize_logodds,
};
pub use plan::{
    AMBIGUITY_MIN, CONCEPTUAL_SEMANTIC_MIN_TERMS, Capabilities, DEFAULT_RERANK_DEPTH,
    DEFAULT_TOP_K, GRAPH_MAX_DEPTH, MemoryKindTag, PARAPHRASE_DEFINITION_MIN,
    PARAPHRASE_IDENTIFIER_MAX, PLAN_VERSION, POOL_EXPANSION_FACTOR, PlanId, PlanSelector,
    PrunedStrategy, Query, RULE_TABLE, RetrievalPlan, RuleDoc, RuleId, RulePlanSelector, Strategy,
    WIDE_WINDOW_MIN_TOP_K, explicit_plan,
};
pub use providers::{
    Candidate, CandidateRequest, EmbedRole, Embedder, GraphProvider, GraphRelation, GraphRequest,
    RecordProvider, RecordSet, Reranker, VectorSource,
};
pub use query::{ANALYZER_VERSION, CandidateBand, QueryClass, QueryFeatures, analyze};
pub use result::{SearchHit, SearchResult};
pub use rhizoma_vector::{ScoredId, VectorEntry};
pub use telemetry::UsageEmission;
pub use tiering::{Tier, tiers};
