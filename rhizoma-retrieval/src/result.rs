//! The frozen result contract.
//!
//! The ten mandatory keys of the audited `_apply_contract_keys` are preserved
//! verbatim (`[Verificado]` in `src/rhizoma/core/rhizoma_core.py`): `id`,
//! `title`, `content`, `keyword_score`, `semantic_score`, `rerank_score`,
//! `fusion_score`, `hybrid_score`, `provider`, `tier`. `hybrid_score` is the
//! only ordering key. A degraded row carries its closed `degraded_reason` on top
//! of the ten keys, exactly like the audited keyword fallback, and the reason is
//! never swallowed: [`SearchResult::degraded_reason`] and
//! [`SearchResult::degraded_reasons`] state it at the result level too.

use rhizoma_domain::{DegradedReason, MemoryId};
use rhizoma_intelligence::AbstainReason;
use serde::{Deserialize, Serialize};

use crate::explain::{HitExplanation, PlanTrace};
use crate::query::QueryFeatures;
use crate::tiering::Tier;

/// One returned row of the frozen contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Short title (empty when the provider exposes none).
    pub title: String,
    /// Canonical text content.
    pub content: String,
    /// Lexical signal in `[0, 1]`.
    pub keyword_score: f64,
    /// Vector signal in `[0, 1]` (clipped cosine).
    pub semantic_score: f64,
    /// Rerank signal in `[0, 1]`.
    pub rerank_score: f64,
    /// Fusion output before the memory boost and invalidation multiplier.
    pub fusion_score: f64,
    /// The only ordering key.
    pub hybrid_score: f64,
    /// Provider name that produced the row.
    pub provider: String,
    /// Relative tier within the returned pool.
    pub tier: Tier,
    /// Closed degradation reason attached to a degraded row.
    pub degraded_reason: Option<DegradedReason>,
}

/// The frozen search result envelope: results plus the explanation of how they
/// were produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    /// Ranked results, `hybrid_score` descending.
    pub results: Vec<SearchHit>,
    /// Primary closed degradation reason of the whole search, when one degraded.
    pub degraded_reason: Option<DegradedReason>,
    /// Every closed degradation reason recorded, in execution order.
    pub degraded_reasons: Vec<DegradedReason>,
    /// The plan decision and its per-stage latency trace.
    pub plan_trace: PlanTrace,
    /// Analysed query features the plan was decided on.
    pub features: QueryFeatures,
    /// Per-stage scores of every returned hit, aligned with `results`.
    pub explanations: Vec<HitExplanation>,
    /// Whether the lexical gate abstained (inconclusive lexical signal).
    pub abstained: bool,
    /// Closed abstention reason, when the gate abstained.
    pub abstain_reason: Option<AbstainReason>,
}

impl SearchResult {
    /// An empty result with the plan trace already filled: a search never fails
    /// hard, it returns nothing and says why.
    pub fn empty(
        degraded: Vec<DegradedReason>,
        plan_trace: PlanTrace,
        features: QueryFeatures,
        abstained: bool,
        abstain_reason: Option<AbstainReason>,
    ) -> Self {
        Self {
            results: Vec::new(),
            degraded_reason: degraded.first().copied(),
            degraded_reasons: degraded,
            plan_trace,
            features,
            explanations: Vec::new(),
            abstained,
            abstain_reason,
        }
    }
}
