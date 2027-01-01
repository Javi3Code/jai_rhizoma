//! The adaptive retrieval engine: analyse, plan, run strategies, fuse, dedup,
//! tier, select, explain.
//!
//! **Never fails hard.** A provider error, a missing capability, an empty pool, a
//! corrupt vector sidecar or a mismatched dimension degrades to the deterministic
//! keyword path (or to an empty result with a closed reason) and reports the
//! closed [`DegradedReason`]; no path returns an `Err` and no degradation is
//! swallowed.
//!
//! **The default path is the audited one.** On the default plan
//! (`HybridWeighted`): `prelim = 0.5 * keyword + 0.5 * semantic`, rerank over the
//! top `rerank_depth = 20` by `prelim`, weighted fusion `0.2 / 0.5 / 0.3`
//! (verbatim port in [`crate::fusion`]), `hybrid_score = fusion * memory_boost *
//! invalidation`, tiers over the surviving pool and selection by the total order
//! `hybrid_score` descending, then `updated_at` descending, then record id
//! ascending. `keyword_score` is the lexical layer's own overlap coefficient
//! ([`rhizoma_index::keyword_score`]), so the keyword-only path answers with no
//! provider and no network.
//!
//! **Pure.** No filesystem, no network, no thread spawning, no wall-clock reads:
//! the clock is injected ([`rhizoma_domain::Clock`]) and drives both the recency
//! decay and every reported latency.

use std::collections::{BTreeSet, HashMap};

use rhizoma_domain::{
    AgentId, Clock, DegradedReason, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope,
    SemanticBody, SourceRef, Timestamp,
};
use rhizoma_index::{Bm25Params, InvertedIndex};
use rhizoma_intelligence::{
    AbstainReason, DEFAULT_MIN_MARGIN, DEFAULT_MIN_TOP_SCORE, LexicalGate, RankSignals,
    ScoreBreakdown, should_use_semantics,
};
use rhizoma_observability::{RecordKind, RecordOutcome};
use rhizoma_temporal::{DEFAULT_HALF_LIFE_MS, decay_factor};
use rhizoma_vector::{VectorEntry, exact_scan};

use crate::adaptive::{AdaptiveFilterConfig, keep_indices as adaptive_keep_indices};
use crate::dedup::{DedupCandidate, DedupConfig, keep_indices};
use crate::error::RetrievalError;
use crate::explain::{HitExplanation, PlanTrace, StageTrace};
use crate::fusion::{FusionMode, WeightedFusion, fuse};
use crate::plan::{
    Capabilities, DEFAULT_RERANK_DEPTH, DEFAULT_TOP_K, GRAPH_MAX_DEPTH, MemoryKindTag,
    PlanSelector, Query, RetrievalPlan, Strategy, explicit_plan,
};
use crate::providers::{
    Candidate, CandidateRequest, EmbedRole, Embedder, GraphProvider, GraphRequest, RecordProvider,
    Reranker, VectorSource,
};
use crate::query::{self, QueryFeatures};
use crate::result::{SearchHit, SearchResult};
use crate::telemetry::{QueryDetails, UsageEmission};
use crate::tiering::{Tier, tiers};

/// One retrieval request.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchRequest {
    /// Query text verbatim.
    pub query: String,
    /// Requested number of results.
    pub top_k: usize,
    /// Optional dedup stage (off by default, exactly like the audited default).
    pub dedup: Option<DedupConfig>,
    /// Optional adaptive filtering stage (off by default): the query-adaptive
    /// threshold `τ(q) = max(τ_min, μ_s − α·σ_s)` over the fused pool scores
    /// drops candidates below the threshold before dedup and selection.
    pub adaptive_filter: Option<AdaptiveFilterConfig>,
    /// Optional explicit strategy override; it always wins over the router.
    pub strategy: Option<Strategy>,
    /// Rerank window depth (audited default 20).
    pub rerank_depth: usize,
    /// Optional usage emission handle (usage-telemetry T3): when `Some`, each
    /// search appends one best-effort usage record to the ledger. `None` (the
    /// default) keeps emission inert.
    pub usage: Option<UsageEmission>,
}

impl SearchRequest {
    /// Builds a request with the audited defaults (`top_k = 10`, depth `20`,
    /// no dedup, no adaptive filter, router decides the strategy).
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            top_k: DEFAULT_TOP_K,
            dedup: None,
            adaptive_filter: None,
            strategy: None,
            rerank_depth: DEFAULT_RERANK_DEPTH,
            usage: None,
        }
    }

    /// Sets the result count.
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Enables the dedup stage with `config`.
    pub fn with_dedup(mut self, config: DedupConfig) -> Self {
        self.dedup = Some(config);
        self
    }

    /// Enables the adaptive filtering stage with `config`.
    pub fn with_adaptive_filter(mut self, config: AdaptiveFilterConfig) -> Self {
        self.adaptive_filter = Some(config);
        self
    }

    /// Overrides the router with an explicit strategy.
    pub fn with_strategy(mut self, strategy: Strategy) -> Self {
        self.strategy = Some(strategy);
        self
    }

    /// Sets the rerank window depth.
    pub fn with_rerank_depth(mut self, rerank_depth: usize) -> Self {
        self.rerank_depth = rerank_depth;
        self
    }

    /// Attaches the usage emission handle (usage-telemetry T3): the search
    /// records one best-effort usage event through it; ledger refusals never
    /// fail the search.
    pub fn with_usage(mut self, usage: UsageEmission) -> Self {
        self.usage = Some(usage);
        self
    }
}

/// The composed retrieval engine: injected providers, capabilities, selector and
/// clock. No provider is required: with none, the keyword path answers.
pub struct Retriever<'a> {
    /// Plan selector (the deterministic rule router by default).
    pub selector: &'a dyn PlanSelector,
    /// The only data source: the record provider.
    pub records: &'a dyn RecordProvider,
    /// Optional embedding provider.
    pub embedder: Option<&'a dyn Embedder>,
    /// Optional rerank provider.
    pub reranker: Option<&'a dyn Reranker>,
    /// Optional vector sidecar source.
    pub vectors: Option<&'a dyn VectorSource>,
    /// Optional graph provider.
    pub graph: Option<&'a dyn GraphProvider>,
    /// Capability snapshot the plan is decided on.
    pub capabilities: Capabilities,
    /// Injected clock (recency decay and reported latencies).
    pub clock: &'a dyn Clock,
}

struct PreparedSearch {
    start_ms: i64,
    planned_ms: i64,
    plan: RetrievalPlan,
    candidates: CandidateRequest,
}

impl Retriever<'_> {
    /// Runs one retrieval. Never returns an error: every failure path degrades
    /// with a closed reason. When the request carries a usage emission handle,
    /// the search appends one best-effort usage record (query digest, the
    /// additive S5 query-mining details — query text, result count, empty
    /// reason and candidate count — per-stage latencies, derived outcome,
    /// caller-supplied instant and scopes); every ledger refusal is swallowed
    /// and never fails the search.
    pub fn search(&self, request: &SearchRequest) -> SearchResult {
        self.search_inner(request, self.prepare(request), None)
    }

    /// Search only a caller-authorized snapshot. Semantic plans can admit
    /// matches without lexical overlap. The embedder receives the snapshot
    /// texts, never a new lookup by ID. The caller must authorize that use.
    pub fn search_expanded(
        &self,
        request: &SearchRequest,
        snapshot: &crate::RecordSet,
    ) -> SearchResult {
        self.search_inner(request, self.prepare(request), Some(snapshot))
    }

    /// Search an authorized source one row at a time. The scan must supply
    /// unique IDs. It finishes before model work; a failed scan aborts search
    /// rather than using a partial snapshot.
    pub fn search_expanded_from<E>(
        &self,
        request: &SearchRequest,
        scan: impl FnOnce(&mut dyn FnMut(Candidate)) -> Result<(), E>,
    ) -> Result<SearchResult, E> {
        self.search_expanded_with_filter(request, |_, accept| scan(accept))
    }

    /// Like [Self::search_expanded_from], with a safe lexical prefilter hint.
    /// When absent, the authorized stream must include zero-overlap records.
    /// Otherwise it must include every record matching any content token.
    pub fn search_expanded_with_filter<E>(
        &self,
        request: &SearchRequest,
        scan: impl FnOnce(Option<&str>, &mut dyn FnMut(Candidate)) -> Result<(), E>,
    ) -> Result<SearchResult, E> {
        let prepared = self.prepare(request);
        let semantic = prepared.plan.needs_semantics();
        let filter = (!semantic && prepared.candidates.features.n_terms != 0)
            .then_some(request.query.as_str());
        let pool = crate::RecordSet::scan(&prepared.candidates, semantic, |accept| {
            scan(filter, accept)
        })?;
        Ok(self.search_inner(request, prepared, Some(&pool)))
    }

    fn search_inner(
        &self,
        request: &SearchRequest,
        prepared: PreparedSearch,
        snapshot: Option<&crate::RecordSet>,
    ) -> SearchResult {
        let result = self.run(request, prepared, snapshot);
        if let Some(usage) = request.usage.as_ref() {
            let outcome = if result.abstained {
                RecordOutcome::Abstain
            } else if !result.degraded_reasons.is_empty() {
                RecordOutcome::Degraded
            } else {
                RecordOutcome::Ok
            };
            let latencies: Vec<(String, f64)> = result
                .plan_trace
                .stages
                .iter()
                .map(|stage| (stage.stage.clone(), stage.duration_ms))
                .collect();
            // The S5 miss-classification details, only what the engine knows:
            // the query text, the result count, the abstain/empty reason and
            // the candidate count from the candidates stage.
            let empty_reason = if result.abstained {
                result
                    .abstain_reason
                    .as_ref()
                    .map(|reason| reason.as_str().to_string())
            } else if result.results.is_empty() {
                result
                    .degraded_reasons
                    .first()
                    .map(|reason| reason.as_str().to_string())
            } else {
                None
            };
            let n_candidates = result
                .plan_trace
                .stages
                .iter()
                .find(|stage| stage.stage == "candidates")
                .map(|stage| stage.candidates_out);
            let details = QueryDetails {
                query: Some(request.query.clone()),
                n_results: Some(result.results.len()),
                empty_reason,
                n_candidates,
            };
            usage.emit_with_query_details(
                RecordKind::Query,
                outcome,
                &request.query,
                &latencies,
                result.plan_trace.total_duration_ms,
                Some(&details),
            );
        }
        result
    }

    fn prepare(&self, request: &SearchRequest) -> PreparedSearch {
        let start_ms = self.clock.now().millis();
        let features = query::analyze(&request.query);
        let mut plan = match request.strategy {
            Some(strategy) => explicit_plan(
                strategy,
                request.top_k,
                request.rerank_depth,
                &self.capabilities,
            ),
            None => self.selector.select(
                &Query::new(request.query.clone(), request.top_k),
                &features,
                &self.capabilities,
            ),
        };
        if request.strategy.is_none() && request.rerank_depth != DEFAULT_RERANK_DEPTH {
            retune_depth(&mut plan, request.rerank_depth);
        }
        let kinds = plan
            .kind_filter()
            .map(|tag| vec![memory_kind(tag)])
            .unwrap_or_default();
        let candidate_request = CandidateRequest {
            query: request.query.clone(),
            features,
            pool_width: plan.pool_width,
            kinds,
        };
        PreparedSearch {
            start_ms,
            planned_ms: self.clock.now().millis(),
            plan,
            candidates: candidate_request,
        }
    }

    fn run(
        &self,
        request: &SearchRequest,
        prepared: PreparedSearch,
        snapshot: Option<&crate::RecordSet>,
    ) -> SearchResult {
        let PreparedSearch {
            start_ms,
            planned_ms,
            mut plan,
            candidates: candidate_request,
        } = prepared;
        let features = candidate_request.features.clone();
        let mut degraded: Vec<DegradedReason> = Vec::new();
        let mut stages: Vec<StageTrace> = Vec::new();
        let plan_reasons: Vec<DegradedReason> =
            plan.pruned.iter().map(|pruned| pruned.reason).collect();
        let mut mark = planned_ms;
        stages.push(StageTrace::ran("plan", duration(mark, start_ms), 0, 1));

        let source: &dyn RecordProvider = match snapshot {
            Some(set) => set,
            None => self.records,
        };
        let mut candidates = match source.candidates(&candidate_request) {
            Ok(candidates) => candidates,
            Err(_) => {
                push_reason(&mut degraded, DegradedReason::MemoryUnavailable);
                let fusion = plan.fusion;
                return self.finish(
                    (Vec::new(), Vec::new()),
                    degraded,
                    plan_reasons,
                    plan,
                    fusion,
                    features,
                    stages,
                    false,
                    None,
                    start_ms,
                );
            }
        };
        let mut now = self.clock.now().millis();
        let mut expanded_scores = None;
        if let Some(set) = snapshot.filter(|_| plan.needs_semantics()) {
            let lexical_count = candidates.len();
            stages.push(StageTrace::ran(
                "lexical_pool",
                duration(now, mark),
                0,
                lexical_count,
            ));
            mark = now;
            let scores = set.expand(
                &candidate_request,
                self.embedder,
                self.vectors,
                &mut candidates,
            );
            if let Err(reason) = scores.as_ref() {
                push_reason(&mut degraded, *reason);
            }
            expanded_scores = Some(scores);
            now = self.clock.now().millis();
            plan.pool_width = plan.pool_width.max(candidates.len());
            plan.plan_reason
                .push_str("; authorized semantic expansion requested");
        }
        let count = candidates.len();
        stages.push(StageTrace::ran("candidates", duration(now, mark), 0, count));
        mark = now;
        if candidates.is_empty() {
            push_reason(&mut degraded, DegradedReason::NoCandidates);
            let fusion = plan.fusion;
            return self.finish(
                (Vec::new(), Vec::new()),
                degraded,
                plan_reasons,
                plan,
                fusion,
                features,
                stages,
                true,
                Some(AbstainReason::LowLexicalSignal),
                start_ms,
            );
        }

        // --- keyword signal ----------------------------------------------
        let mut keyword: Vec<f64> = candidates
            .iter()
            .map(|candidate| {
                sanitize(rhizoma_index::keyword_score(
                    &request.query,
                    &candidate.content,
                ))
            })
            .collect();
        if plan.strategies.contains(&Strategy::Bm25) {
            keyword = bm25_scores(&request.query, &candidates, &keyword);
        }
        if plan.strategies.contains(&Strategy::EntityLookup) {
            for (index, candidate) in candidates.iter().enumerate() {
                let entity = entity_signal(&features, candidate);
                if entity > keyword[index] {
                    keyword[index] = entity;
                }
            }
        }
        now = self.clock.now().millis();
        stages.push(StageTrace::ran(
            "keyword",
            duration(now, mark),
            count,
            count,
        ));
        mark = now;

        // --- lexical gate (abstention) -----------------------------------
        let gate_opens = should_use_semantics(&keyword, DEFAULT_MIN_MARGIN, DEFAULT_MIN_TOP_SCORE);
        let abstained = gate_opens
            && !expanded_scores.as_ref().is_some_and(|scores| {
                scores.as_ref().is_ok_and(|values| {
                    values
                        .iter()
                        .any(|score| *score >= crate::expansion::MIN_COSINE)
                })
            });
        let abstain_reason = if abstained {
            Some(AbstainReason::LowLexicalSignal)
        } else {
            None
        };

        // --- semantic signal ---------------------------------------------
        let mut semantic = vec![0.0_f64; count];
        let mut effective_fusion = plan.fusion;
        let mut semantic_ran = false;
        let mut semantic_note: Option<String> = None;
        if plan.needs_semantics() {
            match expanded_scores.unwrap_or_else(|| self.semantic_scores(request, &candidates)) {
                Ok(scores) => {
                    semantic = scores;
                    semantic_ran = true;
                }
                Err(reason) => {
                    push_reason(&mut degraded, reason);
                    semantic_note = Some(format!(
                        "semantic stage degraded ({}); keyword floor",
                        reason.as_str()
                    ));
                    effective_fusion = FusionMode::KeywordOnly;
                }
            }
        } else {
            semantic_note = Some("plan does not request the semantic stage".to_string());
        }
        now = self.clock.now().millis();
        stages.push(match &semantic_note {
            Some(note) => StageTrace::skipped("semantic", duration(now, mark), count, note),
            None => StageTrace::ran("semantic", duration(now, mark), count, count),
        });
        mark = now;

        // --- third signal slot: graph on a graph plan, rerank otherwise ---
        let mut third = vec![0.0_f64; count];
        let mut graph_signal = vec![0.0_f64; count];
        let mut rerank_scores = vec![0.0_f64; count];
        let mut rerank_note: Option<String> = None;
        let mut graph_note: Option<String> = None;
        let mut graph_stage_ran = false;
        if snapshot.is_some() && plan.needs_semantics() && !semantic_ran {
            graph_note = Some("expansion degraded to keyword only".into());
            rerank_note = Some("expansion degraded to keyword only".into());
        } else if plan.has_graph() {
            match self.graph_scores(request, &candidates, &features) {
                Ok(scores) => {
                    graph_signal = scores;
                    third = graph_signal.clone();
                    graph_stage_ran = true;
                }
                Err(reason) => {
                    push_reason(&mut degraded, reason);
                    graph_note = Some(format!("graph stage degraded ({})", reason.as_str()));
                }
            }
            rerank_note =
                Some("graph plan: the third fusion slot carries the graph signal".to_string());
        } else if plan.needs_rerank() {
            match self.rerank_scores(request, &candidates, &keyword, &semantic, &mut degraded) {
                Ok(scores) => {
                    rerank_scores = scores;
                    third = rerank_scores.clone();
                }
                Err(note) => rerank_note = Some(note),
            }
        } else {
            rerank_note = Some("plan does not request the rerank window".to_string());
        }
        now = self.clock.now().millis();
        stages.push(match &graph_note {
            Some(note) if !graph_stage_ran => {
                StageTrace::skipped("graph", duration(now, mark), count, note)
            }
            _ if plan.has_graph() => StageTrace::ran("graph", duration(now, mark), count, count),
            _ => StageTrace::skipped(
                "graph",
                duration(now, mark),
                count,
                "plan does not request the graph stage",
            ),
        });
        stages.push(match &rerank_note {
            Some(note) => StageTrace::skipped("rerank", duration(now, mark), count, note),
            None => StageTrace::ran("rerank", duration(now, mark), count, count),
        });
        mark = now;

        // --- temporal signal (recency multiplier) -------------------------
        let mut temporal_signal = vec![0.0_f64; count];
        let mut memory_boost = vec![1.0_f64; count];
        let mut temporal_note: Option<String> = None;
        if plan.has_temporal() {
            let now_ms = self.clock.now().millis();
            let mut dated = 0_usize;
            let temporal_available = self.capabilities.temporal_fields.is_available();
            for (index, candidate) in candidates.iter().enumerate() {
                if !temporal_available {
                    break;
                }
                if let Some(instant) = candidate.latest_instant() {
                    dated += 1;
                    let age = now_ms.saturating_sub(instant.millis());
                    let factor = decay_factor(age, DEFAULT_HALF_LIFE_MS);
                    temporal_signal[index] = sanitize(factor);
                    memory_boost[index] = sanitize(factor);
                }
            }
            if !temporal_available {
                push_reason(&mut degraded, DegradedReason::NoTemporalFields);
                temporal_note = Some("no temporal fields on this build; boost identity".into());
            } else if dated == 0 {
                push_reason(&mut degraded, DegradedReason::NoTemporalFields);
                temporal_note = Some("no dated candidate; boost identity".into());
            }
        } else {
            temporal_note = Some("plan does not request the temporal stage".to_string());
        }
        now = self.clock.now().millis();
        stages.push(match &temporal_note {
            Some(note) => StageTrace::skipped("temporal", duration(now, mark), count, note),
            None => StageTrace::ran("temporal", duration(now, mark), count, count),
        });
        mark = now;

        // --- fusion -------------------------------------------------------
        let weights = WeightedFusion::default();
        let fusion_scores = match fuse(effective_fusion, &weights, &keyword, &semantic, &third) {
            Ok(scores) => scores,
            Err(_) => {
                push_reason(&mut degraded, DegradedReason::DegradedFusion);
                keyword.clone()
            }
        };
        let invalidation = vec![1.0_f64; count];
        let hybrid: Vec<f64> = (0..count)
            .map(|index| {
                sanitize(
                    fusion_scores.get(index).copied().unwrap_or(0.0)
                        * memory_boost[index]
                        * invalidation[index],
                )
            })
            .collect();
        now = self.clock.now().millis();
        stages.push(StageTrace::ran("fusion", duration(now, mark), count, count));
        mark = now;

        // --- adaptive filter (opt-in) ------------------------------------
        // The stage only appears in the trace when enabled, so the default
        // trace — and every default output — stays byte-identical.
        let mut pool_indices: Vec<usize> = (0..count).collect();
        if let Some(config) = request.adaptive_filter {
            let mut adaptive_note: Option<String> = None;
            // The rejection note names the rejected parameter through the
            // typed validation errors, so `InvalidTauMin`/`InvalidAlpha` are
            // observable from the trace instead of being discarded.
            let kept = match adaptive_keep_indices(&hybrid, &config) {
                Ok(kept) => kept,
                Err(RetrievalError::InvalidTauMin { value }) => {
                    push_reason(&mut degraded, DegradedReason::DegradedFusion);
                    adaptive_note = Some(format!(
                        "adaptive filter config rejected (tau_min = {value}); pool unchanged"
                    ));
                    (0..count).collect()
                }
                Err(RetrievalError::InvalidAlpha { value }) => {
                    push_reason(&mut degraded, DegradedReason::DegradedFusion);
                    adaptive_note = Some(format!(
                        "adaptive filter config rejected (alpha = {value}); pool unchanged"
                    ));
                    (0..count).collect()
                }
                Err(_) => {
                    // Unreachable today: `keep_indices` rejects only the two
                    // typed adaptive parameters above. Kept as the closed
                    // fallback so an unknown error still degrades loudly.
                    push_reason(&mut degraded, DegradedReason::DegradedFusion);
                    adaptive_note =
                        Some("adaptive filter config rejected; pool unchanged".to_string());
                    (0..count).collect()
                }
            };
            pool_indices = kept;
            now = self.clock.now().millis();
            stages.push(match &adaptive_note {
                Some(note) => StageTrace::skipped("adaptive", duration(now, mark), count, note),
                None => StageTrace::ran("adaptive", duration(now, mark), count, pool_indices.len()),
            });
            mark = now;
        }

        // --- dedup (opt-in) ----------------------------------------------
        // The audited dedup rule stays the single decision set: the adaptive
        // stage only decides which pool reaches it.
        let mut survivors = pool_indices;
        let dedup_in = survivors.len();
        let mut dedup_note: Option<String> = None;
        if let Some(config) = request.dedup {
            let pool: Vec<DedupCandidate> = survivors
                .iter()
                .map(|&index| DedupCandidate {
                    id: candidates[index].id.clone(),
                    content: candidates[index].content.clone(),
                    hybrid_score: hybrid[index],
                })
                .collect();
            match keep_indices(&pool, &config) {
                Ok(kept) => {
                    survivors = kept.iter().map(|&position| survivors[position]).collect();
                }
                Err(_) => {
                    push_reason(&mut degraded, DegradedReason::DegradedFusion);
                    dedup_note = Some("dedup config rejected; pool unchanged".to_string());
                }
            }
        }
        now = self.clock.now().millis();
        stages.push(match &dedup_note {
            Some(note) => StageTrace::skipped("dedup", duration(now, mark), dedup_in, note),
            None if request.dedup.is_some() => {
                StageTrace::ran("dedup", duration(now, mark), dedup_in, survivors.len())
            }
            None => StageTrace::skipped(
                "dedup",
                duration(now, mark),
                dedup_in,
                "dedup is off by default",
            ),
        });
        mark = now;

        // --- tiers over the surviving pool only ---------------------------
        let survivor_scores: Vec<f64> = survivors.iter().map(|index| hybrid[*index]).collect();
        let survivor_tiers = tiers(&survivor_scores, 1);
        now = self.clock.now().millis();
        stages.push(StageTrace::ran(
            "tiers",
            duration(now, mark),
            survivors.len(),
            survivors.len(),
        ));
        mark = now;

        // --- selection by the documented total order ----------------------
        let mut ordered: Vec<usize> = (0..survivors.len()).collect();
        ordered.sort_by(|left, right| {
            let left_index = survivors[*left];
            let right_index = survivors[*right];
            hybrid[right_index]
                .total_cmp(&hybrid[left_index])
                .then_with(|| {
                    instant_key(&candidates[right_index]).cmp(&instant_key(&candidates[left_index]))
                })
                .then_with(|| candidates[left_index].id.cmp(&candidates[right_index].id))
        });
        let take = survivor_tiers.len().min(ordered.len());
        let selected: Vec<(usize, Tier)> = ordered
            .into_iter()
            .take(take)
            .take(request.top_k)
            .map(|position| (survivors[position], survivor_tiers[position]))
            .collect();
        now = self.clock.now().millis();
        stages.push(StageTrace::ran(
            "select",
            duration(now, mark),
            survivors.len(),
            selected.len(),
        ));

        let semantic_ran_any = semantic_ran && effective_fusion != FusionMode::KeywordOnly;
        let provider = plan
            .strategies
            .first()
            .copied()
            .unwrap_or(Strategy::LexicalOnly)
            .as_str()
            .to_string();

        let mut results = Vec::with_capacity(selected.len());
        let mut explanations = Vec::with_capacity(selected.len());
        let breakdown_gate = LexicalGate::default();
        for (index, tier) in selected {
            let candidate = &candidates[index];
            let semantic_effective = if semantic_ran_any {
                semantic[index]
            } else {
                0.0
            };
            let fusion_score = fusion_scores.get(index).copied().unwrap_or(0.0);
            let signals = RankSignals::new()
                .with_lexical(keyword[index])
                .with_vector(semantic_effective)
                .with_graph(third[index])
                .with_temporal(temporal_signal[index]);
            let breakdown: Option<ScoreBreakdown> =
                rhizoma_intelligence::rank_score(&signals, &plan.weights, &breakdown_gate).ok();
            results.push(SearchHit {
                id: candidate.id.clone(),
                title: candidate.title.clone(),
                content: candidate.content.clone(),
                keyword_score: keyword[index],
                semantic_score: semantic_effective,
                rerank_score: rerank_scores[index],
                fusion_score,
                hybrid_score: hybrid[index],
                provider: provider.clone(),
                tier,
                degraded_reason: None,
            });
            explanations.push(HitExplanation {
                id: candidate.id.to_string(),
                plan_id: plan.id.clone(),
                rule_id: plan.rule_id,
                tier,
                keyword: keyword[index],
                semantic: semantic_effective,
                rerank: rerank_scores[index],
                graph: graph_signal[index],
                temporal: temporal_signal[index],
                fusion: fusion_score,
                memory_boost: memory_boost[index],
                invalidation: invalidation[index],
                hybrid: hybrid[index],
                score_breakdown: breakdown,
            });
        }
        self.finish(
            (results, explanations),
            degraded,
            plan_reasons,
            plan,
            effective_fusion,
            features,
            stages,
            abstained,
            abstain_reason,
            start_ms,
        )
    }

    /// Builds the result envelope, filling the plan trace and the total duration.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        payload: (Vec<SearchHit>, Vec<HitExplanation>),
        execution_reasons: Vec<DegradedReason>,
        plan_reasons: Vec<DegradedReason>,
        plan: RetrievalPlan,
        fusion: FusionMode,
        features: QueryFeatures,
        stages: Vec<StageTrace>,
        abstained: bool,
        abstain_reason: Option<AbstainReason>,
        start_ms: i64,
    ) -> SearchResult {
        let (results, explanations) = payload;
        // Execution reasons lead; capability prunings follow, so the primary
        // `degraded_reason` names what actually went wrong on this search.
        let mut degraded = execution_reasons;
        for reason in plan_reasons {
            push_reason(&mut degraded, reason);
        }
        let hit_reason = degraded.first().copied();
        let results: Vec<SearchHit> = results
            .into_iter()
            .map(|mut hit| {
                hit.degraded_reason = hit_reason;
                hit
            })
            .collect();
        let end_ms = self.clock.now().millis();
        let trace = PlanTrace {
            plan_id: plan.id.clone(),
            rule_id: plan.rule_id,
            rule_reason: plan.rule_reason.to_string(),
            plan_reason: plan.plan_reason.clone(),
            strategies: plan.strategies.clone(),
            fusion_name: fusion.name(),
            pool_width: plan.pool_width,
            top_k: plan.top_k,
            rerank_depth: plan.rerank_depth,
            plan_version: plan.plan_version,
            degraded_reasons: degraded.clone(),
            abstained,
            stages,
            total_duration_ms: duration(end_ms, start_ms),
            analyzer_version: features.analyzer_version.clone(),
        };
        SearchResult {
            results,
            degraded_reason: degraded.first().copied(),
            degraded_reasons: degraded,
            plan_trace: trace,
            features,
            explanations,
            abstained,
            abstain_reason,
        }
    }

    /// The semantic stage: embed the query, scan the injected vectors with the
    /// exact cosine scan, clip to `[0, 1]`. Every failure is a closed reason.
    fn semantic_scores(
        &self,
        request: &SearchRequest,
        candidates: &[Candidate],
    ) -> Result<Vec<f64>, DegradedReason> {
        let (Some(embedder), Some(vectors)) = (self.embedder, self.vectors) else {
            return Err(DegradedReason::NoSemanticProvider);
        };
        if candidates
            .iter()
            .all(|candidate| candidate.content.trim().is_empty())
        {
            return Err(DegradedReason::EmptyContent);
        }
        let query_vectors = embedder
            .embed(std::slice::from_ref(&request.query), EmbedRole::Query)
            .map_err(|_| DegradedReason::ProviderError)?;
        let Some(query_vector) = query_vectors.first() else {
            return Err(DegradedReason::EmptyCorpusEmbedding);
        };
        if query_vector.is_empty() {
            return Err(DegradedReason::NoEmbeddings);
        }
        let ids: Vec<MemoryId> = candidates
            .iter()
            .map(|candidate| candidate.id.clone())
            .collect();
        let entries: Vec<VectorEntry> = vectors
            .vectors(&ids)
            .map_err(|_| DegradedReason::ProviderError)?;
        if entries.is_empty() {
            return Err(DegradedReason::NoEmbeddings);
        }
        let scanned =
            exact_scan(query_vector, &entries, entries.len()).map_err(|error| match error {
                rhizoma_vector::VectorError::DimensionMismatch { .. } => {
                    DegradedReason::DimensionMismatch
                }
                _ => DegradedReason::ProviderError,
            })?;
        let mut scores = vec![0.0_f64; candidates.len()];
        // O(1) id→index map (first occurrence wins, exactly like the linear
        // `position()` scan this replaces); the scan hits are looked up by id.
        let index_by_id = id_index(candidates);
        for hit in scanned {
            if let Some(index) = index_by_id.get(&hit.id) {
                scores[*index] = sanitize(f64::from(hit.score).clamp(0.0, 1.0));
            }
        }
        Ok(scores)
    }

    /// The rerank stage: `prelim = 0.5 * keyword + 0.5 * semantic`, the top
    /// `rerank_depth` by `prelim` are reranked and the rest keep `0.0`.
    fn rerank_scores(
        &self,
        request: &SearchRequest,
        candidates: &[Candidate],
        keyword: &[f64],
        semantic: &[f64],
        degraded: &mut Vec<DegradedReason>,
    ) -> Result<Vec<f64>, String> {
        if !self.capabilities.reranker.is_available() {
            return Err("no rerank provider available".to_string());
        }
        let Some(reranker) = self.reranker else {
            return Err("no rerank provider available".to_string());
        };
        let depth = request.rerank_depth.max(1);
        let prelim: Vec<f64> = keyword
            .iter()
            .zip(semantic)
            .map(|(k, s)| 0.5 * k + 0.5 * s)
            .collect();
        let order = rerank_window(&prelim, depth);
        let documents: Vec<String> = order
            .iter()
            .map(|index| candidates[*index].content.clone())
            .collect();
        if documents.is_empty() {
            return Err("rerank window is empty".to_string());
        }
        let scores = match reranker.rerank(&request.query, &documents) {
            Ok(scores) => scores,
            Err(_) => {
                push_reason(degraded, DegradedReason::ProviderError);
                return Err("rerank provider failed; weighted fusion without rerank".to_string());
            }
        };
        if scores.is_empty() {
            push_reason(degraded, DegradedReason::DegradedFusion);
            return Err("rerank returned no scores; weighted fusion without rerank".to_string());
        }
        if scores.len() != documents.len() {
            push_reason(degraded, DegradedReason::ProviderError);
            return Err("rerank returned a mismatched score count".to_string());
        }
        let mut out = vec![0.0_f64; candidates.len()];
        for (slot, index) in order.into_iter().enumerate() {
            out[index] = sanitize(scores[slot].clamp(0.0, 1.0));
        }
        Ok(out)
    }

    /// The graph stage: bounded one-hop relations for the query terms.
    fn graph_scores(
        &self,
        request: &SearchRequest,
        candidates: &[Candidate],
        features: &QueryFeatures,
    ) -> Result<Vec<f64>, DegradedReason> {
        if !self.capabilities.graph.is_available() {
            return Err(DegradedReason::GraphProviderUnavailable);
        }
        let Some(graph) = self.graph else {
            return Err(DegradedReason::GraphProviderUnavailable);
        };
        let terms: Vec<String> = rhizoma_index::tokenize(&features.normalized)
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let relationships = graph
            .related(&GraphRequest {
                query: request.query.clone(),
                terms,
                max_depth: GRAPH_MAX_DEPTH,
            })
            .map_err(|_| DegradedReason::GraphProviderUnavailable)?;
        let mut scores = vec![0.0_f64; candidates.len()];
        // O(1) id→index map (first occurrence wins, exactly like the linear
        // `position()` scan this replaces); the relations are looked up by id.
        let index_by_id = id_index(candidates);
        for relation in relationships {
            if let Some(index) = index_by_id.get(&relation.id) {
                scores[*index] = sanitize(relation.weight.clamp(0.0, 1.0));
            }
        }
        Ok(scores)
    }
}

/// Return exactly the indices a full sort would send to the provider.
/// The index tie-breaker makes the order total even across the partition cut.
fn rerank_window(scores: &[f64], depth: usize) -> Vec<usize> {
    let compare = |left: &usize, right: &usize| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then_with(|| left.cmp(right))
    };
    // Keep the full sort for small pools and wide windows. The paired
    // selector benchmark started at 128 rows and went up to 32 of 128;
    // these are conservative limits, not a universal crossover point.
    if scores.len() < 128 || depth > scores.len() / 4 {
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(compare);
        order.truncate(depth);
        return order;
    }

    // Partitioning would lose the full sort's fast path for monotone inputs.
    if scores.windows(2).all(|p| !p[0].total_cmp(&p[1]).is_lt()) {
        return (0..depth).collect();
    }
    // Reversing is safe only when it cannot reverse a tie.
    if scores.windows(2).all(|p| p[0].total_cmp(&p[1]).is_lt()) {
        return (0..scores.len()).rev().take(depth).collect();
    }
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.select_nth_unstable_by(depth, compare);
    order.truncate(depth);
    order.sort_unstable_by(compare);
    order
}

/// BM25 lexical signal for the explicit `Bm25` plan: the audited Okapi BM25
/// formula over the derived inverted index ([`rhizoma_index::InvertedIndex`]),
/// mapped into `[0, 1]` by the bounded monotone transform `score / (1 + score)`
/// so a zero overlap stays zero and the signal competes on the same scale as
/// every other signal. A candidate that cannot be projected into a canonical
/// record (blank content) keeps its overlap score instead.
fn bm25_scores(query: &str, candidates: &[Candidate], fallback: &[f64]) -> Vec<f64> {
    let Ok(agent) = AgentId::new("retrieval-agent") else {
        return fallback.to_vec();
    };
    let Ok(source) = SourceRef::new("retrieval", None, None) else {
        return fallback.to_vec();
    };
    let mut records: Vec<MemoryRecord> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        if candidate.content.trim().is_empty() {
            continue;
        }
        let Ok(body) = SemanticBody::new("candidate", candidate.content.clone(), None) else {
            continue;
        };
        let millis = candidate
            .latest_instant()
            .map_or(0, |instant| instant.millis());
        let Ok(created_at) = Timestamp::from_millis(millis) else {
            continue;
        };
        let Ok(record) = MemoryRecord::new(
            candidate.id.clone(),
            candidate.content.clone(),
            MemoryKind::Semantic,
            KindBody::Semantic(body),
            Scope::Global,
            agent.clone(),
            source.clone(),
            created_at,
        ) else {
            continue;
        };
        records.push(record);
    }
    if records.is_empty() {
        return fallback.to_vec();
    }
    let index = InvertedIndex::build(&records);
    let Ok(hits) = index.search_bm25(query, Bm25Params::default(), None) else {
        return fallback.to_vec();
    };
    let mut scores = vec![0.0_f64; candidates.len()];
    // O(1) doc-id→index map (first occurrence wins, exactly like the linear
    // `position()` scan this replaces); the bm25 hits are looked up by doc id.
    let index_by_doc_id: HashMap<&str, usize> = id_index_by_str(candidates);
    for hit in hits {
        if let Some(position) = index_by_doc_id.get(hit.doc_id.as_str()) {
            let raw = if hit.score.is_finite() && hit.score > 0.0 {
                hit.score
            } else {
                0.0
            };
            scores[*position] = sanitize(raw / (1.0 + raw));
        }
    }
    scores
}

/// Builds the O(1) `MemoryId` → candidate-index map for one stage. The first
/// occurrence of an id wins, matching the linear `position()` scan semantics
/// exactly.
fn id_index(candidates: &[Candidate]) -> HashMap<MemoryId, usize> {
    let mut index_by_id: HashMap<MemoryId, usize> = HashMap::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        index_by_id.entry(candidate.id.clone()).or_insert(index);
    }
    index_by_id
}

/// The same O(1) map keyed by the borrowed id string, for stages that match
/// on `id.as_str()` (the bm25 doc ids).
fn id_index_by_str(candidates: &[Candidate]) -> HashMap<&str, usize> {
    let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        index_by_id.entry(candidate.id.as_str()).or_insert(index);
    }
    index_by_id
}

/// Fraction of the query's useful tokens matched by the record's entity keys.
fn entity_signal(features: &QueryFeatures, candidate: &Candidate) -> f64 {
    if candidate.entities.is_empty() {
        return 0.0;
    }
    let query_tokens: BTreeSet<String> = rhizoma_index::tokenize(&features.normalized)
        .into_iter()
        .filter(|token| token.chars().count() >= 2)
        .collect();
    if query_tokens.is_empty() {
        return 0.0;
    }
    let entity_tokens: BTreeSet<String> = candidate
        .entities
        .iter()
        .flat_map(|entity| rhizoma_index::tokenize(entity))
        .collect();
    let hits = query_tokens
        .iter()
        .filter(|token| entity_tokens.contains(*token))
        .count();
    hits as f64 / query_tokens.len() as f64
}

fn memory_kind(tag: MemoryKindTag) -> MemoryKind {
    match tag {
        MemoryKindTag::Episodic => MemoryKind::Episodic,
        MemoryKindTag::Prospective => MemoryKind::Prospective,
        MemoryKindTag::Metamemory => MemoryKind::Metamemory,
    }
}

fn instant_key(candidate: &Candidate) -> i64 {
    candidate
        .latest_instant()
        .map_or(i64::MIN, |instant| instant.millis())
}

fn duration(after_ms: i64, before_ms: i64) -> f64 {
    after_ms.saturating_sub(before_ms).max(0) as f64
}

fn sanitize(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn push_reason(reasons: &mut Vec<DegradedReason>, reason: DegradedReason) {
    if !reasons.contains(&reason) {
        reasons.push(reason);
    }
}

/// Applies a caller-supplied rerank depth to a selector-built plan, keeping
/// `pool_width` separated from `top_k` and consistent with the depth.
fn retune_depth(plan: &mut RetrievalPlan, rerank_depth: usize) {
    let ratio = if plan.pool_width >= plan.top_k.max(plan.rerank_depth) * 2 {
        2
    } else {
        1
    };
    plan.rerank_depth = rerank_depth;
    plan.pool_width = plan.top_k.max(rerank_depth).max(1) * ratio;
}
