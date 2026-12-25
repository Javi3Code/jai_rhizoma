//! Predictive warm-up (6.6): anticipating relevant memories from the agent's
//! task and context, assembling working contexts without retrieving the whole
//! memory, measurable and disabled by default.
//!
//! **A policy, not a model, stated honestly.** The prediction is a cheap,
//! deterministic candidate stage: it reads only the bounded candidate window
//! the caller supplies (at most [`WarmBudget::max_candidates`] records), scores
//! each candidate with three stated priors — recency in the task's recent
//! activity, adjacency to the task's entities (or, without entities, token
//! overlap with the task description) and the record's own importance — and
//! packs the best ones under the token budget. It never scans the whole corpus
//! on the hot path.
//!
//! **Disabled by default and reversible.** [`WarmBudget::default`] has
//! `enabled = false`: a disabled run reads nothing, warms nothing, creates no
//! working record and leaves the metrics untouched — byte-identical to a run
//! without the feature. Only an explicit opt-in enables the predictor.
//!
//! **Writes only working memory.** When `write_working_memory` is explicit, the
//! warm-up produces `Working` (kind F) records carrying the budget's TTL; the
//! memory engine's retention policy purges them. The report never writes,
//! retracts or invalidates anything else.
//!
//! **Measurable.** [`PredictionMetrics`] records each run (warmed items, tokens
//! spent) and each later use of a warmed record, so the hit rate and the
//! wasted warm-up ratio are data: only a recorded improvement justifies
//! enabling the predictor by default.

use std::collections::BTreeSet;

use rhizoma_domain::{
    AgentId, EntityKey, KindBody, MemoryId, MemoryKind, MemoryRecord, MemoryStatus, SourceRef,
    Timestamp, WorkingBody,
};
use rhizoma_intelligence::FeedbackParams;
use serde::{Deserialize, Serialize};

use crate::error::ContextResult;
use crate::gist::tokenize;
use crate::item::ContextItem;
use crate::packing::build_context;
use crate::scope_guard::ScopeGuard;
use crate::tokens::TokenBudget;

/// Default cap on the records one warm-up pre-assembles.
pub const DEFAULT_MAX_RECORDS: usize = 8;

/// Default token budget of one warm-up packet.
pub const DEFAULT_MAX_TOKENS: usize = 512;

/// Default TTL of the working records a warm-up creates, in milliseconds.
pub const DEFAULT_TTL_MS: u64 = 60_000;

/// Default cap on the candidate window the predictor reads (the hot-path
/// bound).
pub const DEFAULT_MAX_CANDIDATES: usize = 64;

/// Stated prior: weight of the record's own importance in the prediction score.
pub const WARM_IMPORTANCE_WEIGHT: f64 = 0.2;

/// Stated prior: weight of membership in the task's recent activity.
pub const WARM_RECENCY_WEIGHT: f64 = 0.4;

/// Stated prior: weight of adjacency to the task's entities or description.
pub const WARM_ADJACENCY_WEIGHT: f64 = 0.4;

/// The provenance system stamped on working records created by warm-up.
pub const WARM_SOURCE_SYSTEM: &str = "predictive-warmup";

/// Default `top_k` of the predictive warm-up: the maximum warmed items.
pub const DEFAULT_TOP_K: usize = 5;

/// Default per-unit age decay of the predictive warm-up's activation term
/// (`0.5` = the activation term halves every [`WARM_DECAY_UNIT_MS`]).
pub const DEFAULT_DECAY: f64 = 0.5;

/// Default `context_window`: the bounded candidate window the predictive
/// warm-up reads on the hot path.
pub const DEFAULT_CONTEXT_WINDOW: usize = 32;

/// Default `min_score`: the lowest prediction score a candidate needs to be
/// warmed.
pub const DEFAULT_MIN_SCORE: f64 = 0.0;

/// The age unit of the predictive warm-up decay: one day in milliseconds.
pub const WARM_DECAY_UNIT_MS: i64 = 86_400_000;

/// The predictive warm-up knobs (`enabled` is off by default).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarmupConfig {
    /// Whether the predictive warm-up runs at all; off by default. The warm-up
    /// also needs the [`WarmBudget`] gate open (`budget.enabled`) to run.
    pub enabled: bool,
    /// Maximum records one warm-up keeps (`min(top_k, budget.max_records)`).
    pub top_k: usize,
    /// Per-day decay of the activation term, within `(0, 1]`: the recency
    /// bonus of a record aged `days` days is multiplied by `decay.powf(days)`.
    pub decay: f64,
    /// Maximum candidates the predictor reads
    /// (`min(context_window, budget.max_candidates)`).
    pub context_window: usize,
    /// Lowest prediction score a candidate needs to be warmed; `0.0` keeps all
    /// scores (they are non-negative).
    pub min_score: f64,
}

impl Default for WarmupConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            top_k: DEFAULT_TOP_K,
            decay: DEFAULT_DECAY,
            context_window: DEFAULT_CONTEXT_WINDOW,
            min_score: DEFAULT_MIN_SCORE,
        }
    }
}

impl WarmupConfig {
    /// Builds a validated configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidConfiguration`](crate::ContextError) when a
    /// knob is outside its documented range.
    pub fn new(
        enabled: bool,
        top_k: usize,
        decay: f64,
        context_window: usize,
        min_score: f64,
    ) -> ContextResult<Self> {
        let config = Self {
            enabled,
            top_k,
            decay,
            context_window,
            min_score,
        };
        config.validate()?;
        Ok(config)
    }

    /// Rejects `top_k == 0`, `context_window == 0`, a `decay` outside
    /// `(0, 1]` or a non-finite `min_score`.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidConfiguration`](crate::ContextError) when a
    /// knob is outside its documented range.
    pub fn validate(&self) -> ContextResult<()> {
        if self.top_k == 0 {
            return Err(crate::ContextError::InvalidConfiguration(
                "top_k must be at least 1".to_string(),
            ));
        }
        if self.context_window == 0 {
            return Err(crate::ContextError::InvalidConfiguration(
                "context_window must be at least 1".to_string(),
            ));
        }
        if !self.decay.is_finite() || !(self.decay > 0.0 && self.decay <= 1.0) {
            return Err(crate::ContextError::InvalidConfiguration(format!(
                "decay must be finite and within (0, 1], got {}",
                self.decay
            )));
        }
        if !self.min_score.is_finite() {
            return Err(crate::ContextError::InvalidConfiguration(format!(
                "min_score must be finite, got {}",
                self.min_score
            )));
        }
        Ok(())
    }
}

/// The warm-up knobs (`predict.enabled` is off by default).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmBudget {
    /// Whether the predictor runs at all; off by default.
    pub enabled: bool,
    /// Maximum records one warm-up pre-assembles.
    pub max_records: usize,
    /// Token budget of the warmed packet.
    pub max_tokens: usize,
    /// TTL of the working records a warm-up creates, in milliseconds.
    pub ttl_ms: u64,
    /// Whether the warm-up produces `Working` records for the memory engine.
    pub write_working_memory: bool,
    /// Maximum candidate records the predictor reads (hot-path bound).
    pub max_candidates: usize,
}

impl Default for WarmBudget {
    fn default() -> Self {
        Self {
            enabled: false,
            max_records: DEFAULT_MAX_RECORDS,
            max_tokens: DEFAULT_MAX_TOKENS,
            ttl_ms: DEFAULT_TTL_MS,
            write_working_memory: false,
            max_candidates: DEFAULT_MAX_CANDIDATES,
        }
    }
}

/// The task context a prediction is made for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskContext {
    /// The agent the working context is prepared for.
    pub agent: AgentId,
    /// The session the warmed working records belong to.
    pub session_id: String,
    /// The task description.
    pub task: String,
    /// Recent activity: record ids the agent just touched.
    pub recent: Vec<MemoryId>,
    /// Entities adjacent to the task.
    pub entities: Vec<EntityKey>,
}

/// What one warm-up decided: the pre-assembled context and its cost data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarmReport {
    /// Whether the predictor was enabled (a disabled report is empty).
    pub enabled: bool,
    /// The warmed items, in packing order.
    pub items: Vec<ContextItem>,
    /// The warmed text.
    pub text: String,
    /// Tokens the warmed items cost.
    pub tokens_used: usize,
    /// The warm-up token budget.
    pub max_tokens: usize,
    /// Whether the packet is not the full candidate set.
    pub truncated: bool,
    /// How many candidates the predictor read (the bounded window size).
    pub considered: usize,
    /// How many records were pre-assembled.
    pub warmed: usize,
    /// How many considered candidates were not warmed.
    pub skipped: usize,
    /// The `Working` records the warm-up asks the memory engine to persist
    /// (empty unless `write_working_memory` is explicit).
    pub working: Vec<MemoryRecord>,
}

impl WarmReport {
    /// The empty report of a disabled run: nothing read, nothing warmed,
    /// nothing written.
    #[must_use]
    pub fn disabled(max_tokens: usize) -> Self {
        Self {
            enabled: false,
            items: Vec::new(),
            text: String::new(),
            tokens_used: 0,
            max_tokens,
            truncated: false,
            considered: 0,
            warmed: 0,
            skipped: 0,
            working: Vec::new(),
        }
    }
}

/// The predictive warm-up seam: a strategy that prepares a working context for
/// a task under a budget.
pub trait PredictiveWarmup {
    /// Predicts the working context for `task`, reading at most the bounded
    /// candidate window of `records`.
    ///
    /// # Errors
    ///
    /// Returns a [`ContextError`](crate::ContextError) when a produced working
    /// record violates a domain invariant.
    fn predict(
        &self,
        task: &TaskContext,
        budget: &WarmBudget,
        records: &[MemoryRecord],
        now: Timestamp,
    ) -> ContextResult<WarmReport>;
}

/// The deterministic context predictor: a scored candidate stage over the
/// bounded candidate window, disabled by default through [`WarmBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ContextPredictor;

impl ContextPredictor {
    /// Builds the predictor.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// The prediction score of one record for one task: a documented additive
    /// policy, not a trained model.
    ///
    /// `score = 0.2 * importance + 0.4 * recency + 0.4 * adjacency`, where
    /// recency is `1.0` when the record id is in the task's recent activity and
    /// adjacency is the fraction of the task's entities the record carries
    /// (or, when the task names no entities, the fraction of the task
    /// description's tokens present in the record content).
    #[must_use]
    pub fn score(&self, record: &MemoryRecord, task: &TaskContext) -> f64 {
        let importance = if record.importance.is_finite() {
            record.importance.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let recency = if task.recent.contains(&record.id) {
            1.0
        } else {
            0.0
        };
        let adjacency = adjacency(record, task);
        WARM_IMPORTANCE_WEIGHT * importance + WARM_RECENCY_WEIGHT * recency + WARM_ADJACENCY_WEIGHT * adjacency
    }
}

fn adjacency(record: &MemoryRecord, task: &TaskContext) -> f64 {
    if !task.entities.is_empty() {
        let overlap = task
            .entities
            .iter()
            .filter(|entity| record.entities.contains(*entity))
            .count();
        return overlap as f64 / task.entities.len() as f64;
    }
    let task_tokens: BTreeSet<String> = tokenize(&task.task).into_iter().collect();
    if task_tokens.is_empty() {
        return 0.0;
    }
    let content_tokens: BTreeSet<String> = tokenize(&record.content).into_iter().collect();
    let overlap = task_tokens
        .iter()
        .filter(|token| content_tokens.contains(*token))
        .count();
    overlap as f64 / task_tokens.len() as f64
}

impl PredictiveWarmup for ContextPredictor {
    fn predict(
        &self,
        task: &TaskContext,
        budget: &WarmBudget,
        records: &[MemoryRecord],
        now: Timestamp,
    ) -> ContextResult<WarmReport> {
        if !budget.enabled {
            return Ok(WarmReport::disabled(budget.max_tokens));
        }

        // The bounded candidate window: never the whole corpus on the hot path.
        let window_size = budget.max_candidates.min(records.len());
        assemble(
            task,
            budget,
            records,
            now,
            window_size,
            budget.max_records,
            f64::NEG_INFINITY,
            |record| self.score(record, task),
        )
    }
}

/// The prediction score of one record for one task under the configurable
/// `predictive_warmup` policy: a documented, deterministic, no-LLM additive
/// policy, not a trained model.
///
/// ```text
/// score = 0.2 * importance * feedback.vector
///       + 0.4 * recency * decay^(age_ms / WARM_DECAY_UNIT_MS) * feedback.temporal
///       + 0.4 * adjacency * feedback.graph
/// ```
///
/// where `importance` is the record's importance clamped to `[0, 1]`, `recency`
/// is `1.0` when the record id is in the task's recent activity (else `0.0`),
/// `age_ms` is `max(0, now - record.updated_at)`, `adjacency` is the same
/// documented fraction as [`ContextPredictor::score`], and the feedback
/// multipliers are [`FeedbackParams::NEUTRAL`] (`1.0` each) when no feedback
/// model is supplied.
#[must_use]
pub fn predictive_score(
    record: &MemoryRecord,
    task: &TaskContext,
    config: &WarmupConfig,
    feedback: Option<&FeedbackParams>,
    now: Timestamp,
) -> f64 {
    let importance = if record.importance.is_finite() {
        record.importance.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let recency = if task.recent.contains(&record.id) {
        1.0
    } else {
        0.0
    };
    let age_ms = now
        .millis()
        .saturating_sub(record.updated_at.millis())
        .max(0);
    let decay = if age_ms == 0 {
        1.0
    } else {
        config.decay.powf(age_ms as f64 / WARM_DECAY_UNIT_MS as f64)
    };
    let adjacency = adjacency(record, task);
    let weights = feedback.copied().unwrap_or(FeedbackParams::NEUTRAL);
    WARM_IMPORTANCE_WEIGHT * importance * weights.vector
        + WARM_RECENCY_WEIGHT * recency * decay * weights.temporal
        + WARM_ADJACENCY_WEIGHT * adjacency * weights.graph
}

/// The configurable predictive warm-up (6.6): a deterministic, no-LLM policy
/// that scores the bounded candidate window from activation (recency, decayed
/// by age), task adjacency, record importance and optional feedback weights,
/// then packs the best `top_k` candidates under the [`WarmBudget`].
///
/// **Disabled by default.** The run is a no-op ([`WarmReport::disabled`]) unless
/// both `config.enabled` and `budget.enabled` are `true`.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`](crate::ContextError) for an
/// invalid [`WarmupConfig`], and a domain error when a produced working record
/// violates a domain invariant.
pub fn predictive_warmup(
    task: &TaskContext,
    budget: &WarmBudget,
    config: &WarmupConfig,
    feedback: Option<&FeedbackParams>,
    records: &[MemoryRecord],
    now: Timestamp,
) -> ContextResult<WarmReport> {
    config.validate()?;
    if !config.enabled || !budget.enabled {
        return Ok(WarmReport::disabled(budget.max_tokens));
    }
    let window_size = config
        .context_window
        .min(budget.max_candidates)
        .min(records.len());
    let max_records = config.top_k.min(budget.max_records);
    assemble(
        task,
        budget,
        records,
        now,
        window_size,
        max_records,
        config.min_score,
        |record| predictive_score(record, task, config, feedback, now),
    )
}

/// The shared candidate-stage assembly of both warm-up policies: score the
/// bounded window, drop unreadable/inactive/below-threshold records, sort by
/// score descending, cap, pack under the token budget and (only when explicit)
/// emit `Working` records.
#[allow(clippy::too_many_arguments)]
fn assemble<F>(
    task: &TaskContext,
    budget: &WarmBudget,
    records: &[MemoryRecord],
    now: Timestamp,
    window_size: usize,
    max_records: usize,
    min_score: f64,
    score: F,
) -> ContextResult<WarmReport>
where
    F: Fn(&MemoryRecord) -> f64,
{
    let window = &records[..window_size];
    let guard = ScopeGuard::new(task.agent.clone());

    let mut candidates: Vec<(f64, &MemoryRecord)> = Vec::new();
    for record in window {
        if record.status != MemoryStatus::Active || !guard.can_read(&record.scope) {
            continue;
        }
        let value = score(record);
        if !value.is_finite() || value < min_score {
            continue;
        }
        candidates.push((value, record));
    }
    candidates.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| right.1.importance.total_cmp(&left.1.importance))
            .then_with(|| right.1.updated_at.cmp(&left.1.updated_at))
            .then_with(|| left.1.id.cmp(&right.1.id))
    });
    candidates.truncate(max_records);

    let items: Vec<ContextItem> = candidates
        .iter()
        .map(|(score, record)| {
            ContextItem::from_record(record)
                .with_score(*score)
                .with_timestamp_ms(record.updated_at.millis())
        })
        .collect();
    let considered = window_size;
    let bundle = build_context(&items, TokenBudget::new(budget.max_tokens));
    let warmed = bundle.items.len();
    let skipped = considered.saturating_sub(warmed);

    let mut working: Vec<MemoryRecord> = Vec::new();
    if budget.write_working_memory {
        let source = SourceRef::new(WARM_SOURCE_SYSTEM, None, None)?;
        for item in &bundle.items {
            let Some(record) = candidates
                .iter()
                .find(|(_, record)| Some(&record.id) == item.id.as_ref())
                .map(|(_, record)| *record)
            else {
                continue;
            };
            let warm_id = MemoryId::new(format!("warm:{}:{}", task.session_id, record.id))?;
            let body = WorkingBody::new(
                task.session_id.clone(),
                budget.ttl_ms,
                u32::try_from(budget.max_tokens).unwrap_or(u32::MAX),
            )?;
            let warm_record = MemoryRecord::new(
                warm_id,
                record.content.clone(),
                MemoryKind::Working,
                KindBody::Working(body),
                record.scope.clone(),
                record.owner.clone(),
                source.clone(),
                now,
            )?;
            working.push(warm_record);
        }
    }

    Ok(WarmReport {
        enabled: true,
        items: bundle.items,
        text: bundle.text,
        tokens_used: bundle.tokens_used,
        max_tokens: bundle.max_tokens,
        truncated: bundle.truncated,
        considered,
        warmed,
        skipped,
        working,
    })
}

/// A measurable snapshot of the predictor's behaviour so far.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricsSnapshot {
    /// Warm-up runs recorded.
    pub runs: usize,
    /// Records warmed across all runs (each run's warmed count summed).
    pub warmed: usize,
    /// Tokens warmed across all runs.
    pub tokens_warmed: usize,
    /// Warmed records later reported as used.
    pub hits: usize,
    /// Warmed records never reported as used.
    pub misses: usize,
    /// `hits / distinct warmed records`, `0.0` when nothing was warmed.
    pub hit_rate: f64,
    /// `misses / distinct warmed records` (the wasted warm-up ratio), `0.0`
    /// when nothing was warmed.
    pub wasted_ratio: f64,
}

/// The hit-rate instrument of the predictive warm-up: deterministic, pure
/// bookkeeping over recorded runs and later uses.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredictionMetrics {
    runs: usize,
    warmed_total: usize,
    tokens_warmed: usize,
    warmed_ids: BTreeSet<MemoryId>,
    used_ids: BTreeSet<MemoryId>,
}

impl PredictionMetrics {
    /// Builds an empty instrument.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one warm-up run; a disabled report changes nothing.
    pub fn record_run(&mut self, report: &WarmReport) {
        if !report.enabled {
            return;
        }
        self.runs += 1;
        self.warmed_total += report.warmed;
        self.tokens_warmed += report.tokens_used;
        for item in &report.items {
            if let Some(id) = &item.id {
                self.warmed_ids.insert(id.clone());
            }
        }
    }

    /// Records that a warmed record was used; returns whether this was a new
    /// hit (the id was warmed and not yet counted).
    pub fn record_use(&mut self, id: &MemoryId) -> bool {
        if !self.warmed_ids.contains(id) || self.used_ids.contains(id) {
            return false;
        }
        self.used_ids.insert(id.clone());
        true
    }

    fn hits(&self) -> usize {
        self.used_ids.len()
    }

    fn misses(&self) -> usize {
        self.warmed_ids.len().saturating_sub(self.used_ids.len())
    }

    /// The hit rate over the distinct warmed records, `0.0` when none.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.warmed_ids.is_empty() {
            0.0
        } else {
            self.hits() as f64 / self.warmed_ids.len() as f64
        }
    }

    /// The wasted warm-up ratio over the distinct warmed records, `0.0` when
    /// none.
    #[must_use]
    pub fn wasted_ratio(&self) -> f64 {
        if self.warmed_ids.is_empty() {
            0.0
        } else {
            self.misses() as f64 / self.warmed_ids.len() as f64
        }
    }

    /// The measured snapshot of this instrument.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            runs: self.runs,
            warmed: self.warmed_total,
            tokens_warmed: self.tokens_warmed,
            hits: self.hits(),
            misses: self.misses(),
            hit_rate: self.hit_rate(),
            wasted_ratio: self.wasted_ratio(),
        }
    }
}

/// A measurable snapshot of the configurable predictive warm-up.
#[derive(Debug, Clone, PartialEq)]
pub struct WarmupSnapshot {
    /// Warm-up runs recorded (disabled runs are never recorded).
    pub runs: usize,
    /// Records warmed across all recorded runs.
    pub warmed: usize,
    /// Warmed records later reported as used.
    pub hits: usize,
    /// Warmed records never reported as used.
    pub misses: usize,
    /// `hits / distinct warmed records`, `0.0` when nothing was warmed.
    pub hit_rate: f64,
    /// Relevant (used) records among the first `k` distinctly warmed ids over
    /// `min(k, distinct warmed)`, `0.0` when nothing was warmed.
    pub precision_at_k: f64,
    /// The `k` of `precision_at_k` (`0` means "every warmed id").
    pub k: usize,
    /// Total injected pre-warm duration in milliseconds.
    pub prewarm_ms: u64,
    /// The most recent injected pre-warm duration in milliseconds.
    pub last_prewarm_ms: Option<u64>,
}

/// The measurability instrument of the predictive warm-up (6.6): hit/miss
/// counters, `precision@k` over the warmed top-k and the pre-warm cost in
/// milliseconds measured by the caller's injected clock.
///
/// No method reads the wall clock: [`WarmupMetrics::record_timing`] takes the
/// start and finish [`Timestamp`]s the caller already holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarmupMetrics {
    k: usize,
    runs: usize,
    warmed_total: usize,
    ranked_ids: Vec<MemoryId>,
    warmed_ids: BTreeSet<MemoryId>,
    used_ids: BTreeSet<MemoryId>,
    prewarm_ms: u64,
    last_prewarm_ms: Option<u64>,
}

impl WarmupMetrics {
    /// Builds an empty instrument measuring `precision@top_k` (`0` measures over
    /// every distinctly warmed id).
    #[must_use]
    pub fn new(top_k: usize) -> Self {
        Self {
            k: top_k,
            ..Self::default()
        }
    }

    /// Records one warm-up run; a disabled report changes nothing and returns
    /// `false`.
    pub fn record_run(&mut self, report: &WarmReport) -> bool {
        if !report.enabled {
            return false;
        }
        self.runs += 1;
        self.warmed_total += report.warmed;
        for item in &report.items {
            if let Some(id) = &item.id {
                if self.warmed_ids.insert(id.clone()) {
                    self.ranked_ids.push(id.clone());
                }
            }
        }
        true
    }

    /// Records that a warmed record was used; returns `true` for a new hit
    /// (the id was warmed and not yet counted).
    pub fn record_use(&mut self, id: &MemoryId) -> bool {
        if !self.warmed_ids.contains(id) || self.used_ids.contains(id) {
            return false;
        }
        self.used_ids.insert(id.clone());
        true
    }

    /// Records one pre-warm duration from the injected clock (start and finish
    /// instants), accumulating it and returning the elapsed milliseconds
    /// (clamped at zero when `finished` precedes `started`).
    pub fn record_timing(&mut self, started: Timestamp, finished: Timestamp) -> u64 {
        let elapsed = finished
            .millis()
            .saturating_sub(started.millis())
            .max(0) as u64;
        self.prewarm_ms = self.prewarm_ms.saturating_add(elapsed);
        self.last_prewarm_ms = Some(elapsed);
        elapsed
    }

    /// The configured `k` (`0` means "every warmed id").
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Warmed records later reported as used.
    #[must_use]
    pub fn hits(&self) -> usize {
        self.used_ids.len()
    }

    /// Warmed records never reported as used.
    #[must_use]
    pub fn misses(&self) -> usize {
        self.warmed_ids.len().saturating_sub(self.used_ids.len())
    }

    /// The hit rate over the distinct warmed records, `0.0` when none.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.warmed_ids.is_empty() {
            0.0
        } else {
            self.hits() as f64 / self.warmed_ids.len() as f64
        }
    }

    /// `precision@k`: the used records among the first `k` distinctly warmed
    /// ids, over `min(k, distinct warmed)`, and `0.0` when nothing was warmed.
    #[must_use]
    pub fn precision_at_k(&self) -> f64 {
        if self.ranked_ids.is_empty() {
            return 0.0;
        }
        let window = if self.k == 0 {
            self.ranked_ids.len()
        } else {
            self.k.min(self.ranked_ids.len())
        };
        let relevant = self.ranked_ids[..window]
            .iter()
            .filter(|id| self.used_ids.contains(*id))
            .count();
        relevant as f64 / window as f64
    }

    /// Total injected pre-warm milliseconds.
    #[must_use]
    pub fn prewarm_ms(&self) -> u64 {
        self.prewarm_ms
    }

    /// The most recent injected pre-warm milliseconds.
    #[must_use]
    pub fn last_prewarm_ms(&self) -> Option<u64> {
        self.last_prewarm_ms
    }

    /// The measured snapshot of this instrument.
    #[must_use]
    pub fn snapshot(&self) -> WarmupSnapshot {
        WarmupSnapshot {
            runs: self.runs,
            warmed: self.warmed_total,
            hits: self.hits(),
            misses: self.misses(),
            hit_rate: self.hit_rate(),
            precision_at_k: self.precision_at_k(),
            k: self.k,
            prewarm_ms: self.prewarm_ms,
            last_prewarm_ms: self.last_prewarm_ms,
        }
    }
}
