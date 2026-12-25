//! Explanation trace: per-stage scores, per-stage latency and the plan record.
//!
//! Studio's `/api/retrieval-explain` already exposes a keyword-only retrieval
//! explanation `[Verificado]`; the same shape is preserved here and extended
//! with the plan decision: every result carries its `plan_id`, the `rule_id`,
//! the stage scores (keyword, semantic, rerank, graph, temporal, fusion,
//! memory boost, invalidation, hybrid) plus the composite
//! [`rhizoma_intelligence::ScoreBreakdown`], and the per-stage latency measured with
//! the injected [`rhizoma_domain::Clock`]. With a `FixedClock` every duration is
//! `0.0` and the trace is byte-reproducible; with an advancing clock the fields
//! carry real milliseconds.

use rhizoma_domain::DegradedReason;
use rhizoma_intelligence::ScoreBreakdown;
use serde::{Deserialize, Serialize};

use crate::plan::{PlanId, RuleId, Strategy};
use crate::tiering::Tier;

/// Latency and row counts of one pipeline stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageTrace {
    /// Stage name (`plan`, `candidates`, `keyword`, `semantic`, `rerank`,
    /// `graph`, `temporal`, `fusion`, `dedup`, `tiers`, `select`).
    pub stage: String,
    /// Wall-clock duration of the stage in milliseconds, from the injected clock.
    pub duration_ms: f64,
    /// Candidates entering the stage.
    pub candidates_in: usize,
    /// Candidates leaving the stage.
    pub candidates_out: usize,
    /// Whether the stage actually ran (a skipped stage never pretends it did).
    pub ran: bool,
    /// Note about why the stage was skipped or degraded, when any.
    pub note: Option<String>,
}

impl StageTrace {
    /// Builds a stage that ran.
    pub fn ran(
        stage: &str,
        duration_ms: f64,
        candidates_in: usize,
        candidates_out: usize,
    ) -> Self {
        Self {
            stage: stage.to_string(),
            duration_ms,
            candidates_in,
            candidates_out,
            ran: true,
            note: None,
        }
    }

    /// Builds a stage that did not run, with the reason.
    pub fn skipped(stage: &str, duration_ms: f64, candidates: usize, note: &str) -> Self {
        Self {
            stage: stage.to_string(),
            duration_ms,
            candidates_in: candidates,
            candidates_out: candidates,
            ran: false,
            note: Some(note.to_string()),
        }
    }
}

/// The plan decision and its execution trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanTrace {
    /// Stable plan identifier.
    pub plan_id: PlanId,
    /// Rule that decided the plan.
    pub rule_id: RuleId,
    /// Closed reason the rule matched.
    pub rule_reason: String,
    /// Human-readable explanation of the plan.
    pub plan_reason: String,
    /// Strategies the plan executed, primary first.
    pub strategies: Vec<Strategy>,
    /// Fusion combiner name (audited `name()` string).
    pub fusion_name: String,
    /// Candidate pool width, separated from `top_k`.
    pub pool_width: usize,
    /// Requested number of results.
    pub top_k: usize,
    /// Rerank window depth.
    pub rerank_depth: usize,
    /// Plan version.
    pub plan_version: u32,
    /// Closed degradation reasons recorded across the whole pipeline, in order.
    pub degraded_reasons: Vec<DegradedReason>,
    /// Whether the lexical gate abstained (the lexical signal was inconclusive).
    pub abstained: bool,
    /// Per-stage latency and row counts, in execution order.
    pub stages: Vec<StageTrace>,
    /// Total duration of the search in milliseconds, from the injected clock.
    pub total_duration_ms: f64,
    /// Analyser version that produced the features.
    pub analyzer_version: String,
}

impl PlanTrace {
    /// Total latency of one named stage, summed over its occurrences.
    pub fn stage_duration_ms(&self, stage: &str) -> f64 {
        self.stages
            .iter()
            .filter(|entry| entry.stage == stage)
            .map(|entry| entry.duration_ms)
            .sum()
    }
}

/// Per-stage scores of one returned hit.
///
/// Nothing is recomputed here: the components are read from the stage lists the
/// pipeline filled, so an explanation cannot disagree with the number it
/// explains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitExplanation {
    /// Identifier of the explained hit.
    pub id: String,
    /// Plan that produced the hit.
    pub plan_id: PlanId,
    /// Rule that decided the plan.
    pub rule_id: RuleId,
    /// Tier the hit received.
    pub tier: Tier,
    /// Keyword (lexical) signal.
    pub keyword: f64,
    /// Semantic (vector) signal.
    pub semantic: f64,
    /// Rerank signal (`0.0` when rerank did not run).
    pub rerank: f64,
    /// Graph relational signal (`0.0` when the graph strategy did not run).
    pub graph: f64,
    /// Temporal signal in `[0, 1]` (`0.0` when the temporal strategy did not run).
    pub temporal: f64,
    /// Fusion output before the memory boost and invalidation multiplier.
    pub fusion: f64,
    /// Memory boost multiplier (recency decay; `1.0` when no temporal strategy).
    pub memory_boost: f64,
    /// Bi-temporal invalidation multiplier (`1.0` on every path of this crate).
    pub invalidation: f64,
    /// Final ordering key: `fusion * memory_boost * invalidation`.
    pub hybrid: f64,
    /// Composite rank breakdown (`rhizoma-intelligence`): lexical, vector,
    /// third-signal and temporal terms with the plan's weights. On the default
    /// weighted plan its `total` equals `fusion`.
    pub score_breakdown: Option<ScoreBreakdown>,
}
