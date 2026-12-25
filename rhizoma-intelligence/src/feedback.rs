//! Light, interpretable, reversible feedback weighting (ADR §6.7).
//!
//! A [`FeedbackModel`] carries one bounded multiplicative parameter per rank
//! signal, neutral at `1.0`. Applying a [`FeedbackEvent`] nudges the parameter
//! of the reported component by the bounded rule
//!
//! ```text
//! new = clamp(param * (1 + learning_rate * clamp(usefulness, -1, 1)),
//!             1 - max_delta, 1 + max_delta)
//! ```
//!
//! — no model training, no gradient step, no black box. [`FeedbackModel::learn`]
//! applies a batch of events through the same bounded rule with the audited
//! knobs of [`LearningConfig`] (`min_evidence`, `decay_of_old_events`,
//! `allow_association_updates`, `learning_rate`, `max_delta`) and explains
//! every event in a [`LearningReport`]. Every version is an
//! immutable value; the model keeps the snapshot of every applied step so
//! [`FeedbackModel::revert`] is an exact undo (apply then revert returns the
//! original model value and version), and [`FeedbackModel::neutral`] restores
//! the neutral parameters exactly.

use serde::{Deserialize, Serialize};

use crate::error::{IntelligenceError, IntelligenceResult};
use crate::rank_score::RankSignal;

/// Default learning rate of the bounded multiplicative nudge.
pub const DEFAULT_LEARNING_RATE: f64 = 0.05;

/// Default cumulative bound around `1.0` of every parameter.
pub const DEFAULT_MAX_WEIGHT_DELTA: f64 = 0.25;

/// Default minimum number of reported events a batch needs before learning
/// applies at all.
pub const DEFAULT_MIN_EVIDENCE: usize = 1;

/// Default decay per older-event rank (`1.0`: older events keep their full
/// weight unless the caller enables decay).
pub const DEFAULT_DECAY_OF_OLD_EVENTS: f64 = 1.0;

/// Default for whether feedback may update the association (graph) weight.
pub const DEFAULT_ALLOW_ASSOCIATION_UPDATES: bool = true;

/// Knobs of the feedback rule (ADR §6.7: `learning_rate`, `max_weight_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeedbackConfig {
    /// Learning rate, within `(0, 1]`.
    pub learning_rate: f64,
    /// Cumulative bound: every parameter stays within
    /// `[1 - max_delta, 1 + max_delta]`, with `max_delta` in `[0, 1)`.
    pub max_delta: f64,
}

impl Default for FeedbackConfig {
    fn default() -> Self {
        Self {
            learning_rate: DEFAULT_LEARNING_RATE,
            max_delta: DEFAULT_MAX_WEIGHT_DELTA,
        }
    }
}

impl FeedbackConfig {
    /// Builds a validated configuration.
    pub fn new(learning_rate: f64, max_delta: f64) -> IntelligenceResult<Self> {
        let config = Self {
            learning_rate,
            max_delta,
        };
        config.validate()?;
        Ok(config)
    }

    /// Rejects a learning rate outside `(0, 1]` or a `max_delta` outside `[0, 1)`.
    pub fn validate(&self) -> IntelligenceResult<()> {
        if !self.learning_rate.is_finite()
            || !(self.learning_rate > 0.0 && self.learning_rate <= 1.0)
        {
            return Err(IntelligenceError::InvalidValue {
                name: "learning_rate",
                value: self.learning_rate,
                reason: "learning_rate must be finite and within (0, 1]",
            });
        }
        if !self.max_delta.is_finite() || !((0.0..1.0).contains(&self.max_delta)) {
            return Err(IntelligenceError::InvalidValue {
                name: "max_delta",
                value: self.max_delta,
                reason: "max_delta must be finite and within [0, 1)",
            });
        }
        Ok(())
    }
}

/// Knobs of batch learning (ADR §6.7: `min_evidence`, `decay_of_old_events`,
/// `allow_association_updates`, `learning_rate`, `max_weight_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LearningConfig {
    /// Minimum number of events in a batch before any weight moves; a smaller
    /// batch is skipped whole with one explanation per event.
    pub min_evidence: usize,
    /// Per-rank decay of older events, within `(0, 1]`. Events are ranked by
    /// `at_ms` descending (ties keep input order); the newest event has rank
    /// `0` (factor `1.0`) and the event at rank `k` is multiplied by
    /// `decay_of_old_events.powf(k as f64)`.
    pub decay_of_old_events: f64,
    /// Whether feedback may nudge the association (graph) weight at all; when
    /// `false`, graph events are skipped and explained.
    pub allow_association_updates: bool,
    /// Learning rate, within `(0, 1]` (same rule as [`FeedbackConfig`]).
    pub learning_rate: f64,
    /// Cumulative bound around `1.0`, within `[0, 1)`.
    pub max_delta: f64,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            min_evidence: DEFAULT_MIN_EVIDENCE,
            decay_of_old_events: DEFAULT_DECAY_OF_OLD_EVENTS,
            allow_association_updates: DEFAULT_ALLOW_ASSOCIATION_UPDATES,
            learning_rate: DEFAULT_LEARNING_RATE,
            max_delta: DEFAULT_MAX_WEIGHT_DELTA,
        }
    }
}

impl LearningConfig {
    /// Builds a validated configuration.
    pub fn new(
        min_evidence: usize,
        decay_of_old_events: f64,
        allow_association_updates: bool,
        learning_rate: f64,
        max_delta: f64,
    ) -> IntelligenceResult<Self> {
        let config = Self {
            min_evidence,
            decay_of_old_events,
            allow_association_updates,
            learning_rate,
            max_delta,
        };
        config.validate()?;
        Ok(config)
    }

    /// Rejects a `learning_rate` outside `(0, 1]`, a `max_delta` outside
    /// `[0, 1)` or a `decay_of_old_events` outside `(0, 1]`.
    pub fn validate(&self) -> IntelligenceResult<()> {
        if !self.decay_of_old_events.is_finite()
            || !(self.decay_of_old_events > 0.0 && self.decay_of_old_events <= 1.0)
        {
            return Err(IntelligenceError::InvalidValue {
                name: "decay_of_old_events",
                value: self.decay_of_old_events,
                reason: "decay_of_old_events must be finite and within (0, 1]",
            });
        }
        self.feedback_config().validate()
    }

    /// The per-event rule this configuration feeds ([`FeedbackConfig`]).
    pub fn feedback_config(&self) -> FeedbackConfig {
        FeedbackConfig {
            learning_rate: self.learning_rate,
            max_delta: self.max_delta,
        }
    }
}

/// The interpretable explanation of one event in a learning batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearningExplanation {
    /// Record the event judged.
    pub record_id: String,
    /// Rank signal the event referred to.
    pub component: RankSignal,
    /// Whether the event moved the parameter.
    pub applied: bool,
    /// Multiplier before the event.
    pub weight_before: f64,
    /// Multiplier after the event (`weight_before` when skipped).
    pub weight_after: f64,
    /// `weight_after - weight_before`.
    pub delta: f64,
    /// Decay factor applied to the event's rank (`1.0` for the newest event).
    pub decay_factor: f64,
    /// Usefulness actually applied after clamping and decay.
    pub effective_usefulness: f64,
    /// Human-readable reason for the outcome (applied or skipped and why).
    pub reason: String,
}

/// The outcome of one [`FeedbackModel::learn`] batch: counts, whether the
/// weights changed, and one interpretable explanation per event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearningReport {
    /// Events that moved the model.
    pub applied: usize,
    /// Events that were skipped (with a reason each).
    pub skipped: usize,
    /// Whether any parameter differs from before the batch.
    pub weights_updated: bool,
    /// Number of events in the batch (the evidence count).
    pub evidence: usize,
    /// Model version before the batch.
    pub version_before: u32,
    /// Model version after the batch (`version_before + applied`).
    pub version_after: u32,
    /// Parameters before the batch.
    pub params_before: FeedbackParams,
    /// Parameters after the batch.
    pub params_after: FeedbackParams,
    /// One explanation per input event, in input order.
    pub explanations: Vec<LearningExplanation>,
}

/// One reported usefulness signal (ADR §6.7 `FeedbackEvent`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackEvent {
    /// Query the result was returned for.
    pub query: String,
    /// Plan that produced the result.
    pub plan_id: String,
    /// Record the consumer judged.
    pub record_id: String,
    /// Rank signal the feedback refers to.
    pub component: RankSignal,
    /// Score the result had before the feedback.
    pub score_before: f64,
    /// Reported usefulness, clamped to `[-1.0, 1.0]`.
    pub usefulness: f64,
    /// Actor that reported the feedback, when known.
    pub actor: Option<String>,
    /// Injected instant of the report, in Unix milliseconds.
    pub at_ms: i64,
}

/// Multiplicative adjustment per rank signal; all `1.0` when neutral.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeedbackParams {
    /// Multiplier applied to the lexical signal.
    pub lexical: f64,
    /// Multiplier applied to the vector signal.
    pub vector: f64,
    /// Multiplier applied to the graph signal.
    pub graph: f64,
    /// Multiplier applied to the temporal signal.
    pub temporal: f64,
}

impl Default for FeedbackParams {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

impl FeedbackParams {
    /// The neutral parameter set: every multiplier is `1.0`.
    pub const NEUTRAL: FeedbackParams = FeedbackParams {
        lexical: 1.0,
        vector: 1.0,
        graph: 1.0,
        temporal: 1.0,
    };

    /// The multiplier of one signal.
    pub const fn get(&self, signal: RankSignal) -> f64 {
        match signal {
            RankSignal::Lexical => self.lexical,
            RankSignal::Vector => self.vector,
            RankSignal::Graph => self.graph,
            RankSignal::Temporal => self.temporal,
        }
    }

    /// Sets the multiplier of one signal.
    pub fn set(&mut self, signal: RankSignal, value: f64) {
        match signal {
            RankSignal::Lexical => self.lexical = value,
            RankSignal::Vector => self.vector = value,
            RankSignal::Graph => self.graph = value,
            RankSignal::Temporal => self.temporal = value,
        }
    }

    /// Whether every multiplier is the neutral `1.0`.
    pub fn is_neutral(&self) -> bool {
        self.lexical == 1.0 && self.vector == 1.0 && self.graph == 1.0 && self.temporal == 1.0
    }
}

/// The state an undo restores.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeedbackSnapshot {
    /// Parameters before the applied step.
    pub params: FeedbackParams,
    /// Version before the applied step.
    pub version: u32,
}

/// The immutable, versioned feedback model (neutral by default).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackModel {
    /// Current multipliers.
    pub params: FeedbackParams,
    /// Version of this parameter set (`0` for the neutral model).
    pub version: u32,
    history: Vec<FeedbackSnapshot>,
}

impl Default for FeedbackModel {
    fn default() -> Self {
        Self::neutral()
    }
}

impl FeedbackModel {
    /// The neutral model: every multiplier `1.0`, version `0`, no history.
    pub fn neutral() -> Self {
        Self {
            params: FeedbackParams::NEUTRAL,
            version: 0,
            history: Vec::new(),
        }
    }

    /// Whether the parameters are the neutral ones.
    pub fn is_neutral(&self) -> bool {
        self.params.is_neutral()
    }

    /// Number of steps that can still be reverted.
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Applies one bounded multiplicative adjustment, returning the next
    /// immutable version; the current value is left untouched.
    pub fn apply(
        &self,
        event: &FeedbackEvent,
        config: &FeedbackConfig,
    ) -> IntelligenceResult<Self> {
        config.validate()?;
        if !event.usefulness.is_finite() {
            return Err(IntelligenceError::InvalidValue {
                name: "usefulness",
                value: event.usefulness,
                reason: "must be finite",
            });
        }
        if !event.score_before.is_finite() {
            return Err(IntelligenceError::InvalidValue {
                name: "score_before",
                value: event.score_before,
                reason: "must be finite",
            });
        }
        let usefulness = event.usefulness.clamp(-1.0, 1.0);
        let current = self.params.get(event.component);
        let factor = 1.0 + config.learning_rate * usefulness;
        let adjusted = (current * factor).clamp(1.0 - config.max_delta, 1.0 + config.max_delta);
        let mut params = self.params;
        params.set(event.component, adjusted);
        let mut history = self.history.clone();
        history.push(FeedbackSnapshot {
            params: self.params,
            version: self.version,
        });
        Ok(Self {
            params,
            version: self.version.saturating_add(1),
            history,
        })
    }

    /// Applies a batch of feedback events under [`LearningConfig`], mutating
    /// this model in place and returning an interpretable [`LearningReport`].
    ///
    /// The rule is the bounded multiplicative nudge of [`FeedbackModel::apply`]
    /// applied once per accepted event, with two extra gates:
    ///
    /// * `min_evidence` — a batch smaller than the threshold is skipped whole.
    /// * `decay_of_old_events` — events ranked by `at_ms` descending (ties keep
    ///   input order) have their usefulness multiplied by
    ///   `decay.powf(rank)` before the nudge, so the newest event counts most.
    /// * `allow_association_updates` — when `false`, `RankSignal::Graph` events
    ///   are skipped.
    ///
    /// Malformed events (non-finite usefulness or score) and an invalid
    /// configuration are skipped with a reason instead of failing the batch
    /// (the reasons travel inside the report's per-event explanations).
    /// Every applied event records its snapshot, so repeated [`Self::revert`]
    /// undoes the batch exactly and a skipped event adds no history.
    pub fn learn(&mut self, events: &[FeedbackEvent], config: &LearningConfig) -> LearningReport {
        let params_before = self.params;
        let version_before = self.version;
        let evidence = events.len();
        let mut explanations = Vec::with_capacity(events.len());
        let mut applied = 0usize;
        let mut skipped = 0usize;

        if let Err(error) = config.validate() {
            let reason = format!("invalid config: {error}");
            for event in events {
                let weight = self.params.get(event.component);
                explanations.push(LearningExplanation {
                    record_id: event.record_id.clone(),
                    component: event.component,
                    applied: false,
                    weight_before: weight,
                    weight_after: weight,
                    delta: 0.0,
                    decay_factor: 1.0,
                    effective_usefulness: 0.0,
                    reason: reason.clone(),
                });
                skipped += 1;
            }
            return LearningReport {
                applied: 0,
                skipped,
                weights_updated: false,
                evidence,
                version_before,
                version_after: self.version,
                params_before,
                params_after: self.params,
                explanations,
            };
        }

        if events.len() < config.min_evidence {
            let reason = format!(
                "insufficient evidence: {} < {}",
                events.len(),
                config.min_evidence
            );
            for event in events {
                let weight = self.params.get(event.component);
                explanations.push(LearningExplanation {
                    record_id: event.record_id.clone(),
                    component: event.component,
                    applied: false,
                    weight_before: weight,
                    weight_after: weight,
                    delta: 0.0,
                    decay_factor: 1.0,
                    effective_usefulness: 0.0,
                    reason: reason.clone(),
                });
                skipped += 1;
            }
            return LearningReport {
                applied: 0,
                skipped,
                weights_updated: false,
                evidence,
                version_before,
                version_after: self.version,
                params_before,
                params_after: self.params,
                explanations,
            };
        }

        let decay_ranks = decay_ranks(events);
        let feedback_config = config.feedback_config();
        for (index, event) in events.iter().enumerate() {
            let rank = decay_ranks[index];
            let decay_factor = config.decay_of_old_events.powf(rank as f64);
            let weight_before = self.params.get(event.component);

            let skip_reason =
                if event.component == RankSignal::Graph && !config.allow_association_updates {
                    Some("skipped: association updates disabled".to_string())
                } else if !event.usefulness.is_finite() {
                    Some("skipped: non-finite usefulness".to_string())
                } else if !event.score_before.is_finite() {
                    Some("skipped: non-finite score_before".to_string())
                } else {
                    None
                };

            if let Some(reason) = skip_reason {
                explanations.push(LearningExplanation {
                    record_id: event.record_id.clone(),
                    component: event.component,
                    applied: false,
                    weight_before,
                    weight_after: weight_before,
                    delta: 0.0,
                    decay_factor,
                    effective_usefulness: 0.0,
                    reason,
                });
                skipped += 1;
                continue;
            }

            let effective_usefulness = event.usefulness.clamp(-1.0, 1.0) * decay_factor;
            let mut decayed_event = event.clone();
            decayed_event.usefulness = effective_usefulness;
            match self.apply(&decayed_event, &feedback_config) {
                Ok(next) => {
                    *self = next;
                    let weight_after = self.params.get(event.component);
                    explanations.push(LearningExplanation {
                        record_id: event.record_id.clone(),
                        component: event.component,
                        applied: true,
                        weight_before,
                        weight_after,
                        delta: weight_after - weight_before,
                        decay_factor,
                        effective_usefulness,
                        reason: format!(
                            "applied: decayed usefulness {effective_usefulness:+.6} (decay {decay_factor:.6})"
                        ),
                    });
                    applied += 1;
                }
                Err(error) => {
                    explanations.push(LearningExplanation {
                        record_id: event.record_id.clone(),
                        component: event.component,
                        applied: false,
                        weight_before,
                        weight_after: weight_before,
                        delta: 0.0,
                        decay_factor,
                        effective_usefulness: 0.0,
                        reason: format!("skipped: {error}"),
                    });
                    skipped += 1;
                }
            }
        }

        LearningReport {
            applied,
            skipped,
            weights_updated: self.params != params_before,
            evidence,
            version_before,
            version_after: self.version,
            params_before,
            params_after: self.params,
            explanations,
        }
    }

    /// Exact undo of the last applied step, or `None` when nothing was applied.
    pub fn revert(&self) -> Option<Self> {
        let (last, rest) = self.history.split_last()?;
        Some(Self {
            params: last.params,
            version: last.version,
            history: rest.to_vec(),
        })
    }

    /// Scales one score by the component's multiplier; a non-finite score
    /// yields `0.0`.
    pub fn scale(&self, signal: RankSignal, score: f64) -> f64 {
        if !score.is_finite() {
            return 0.0;
        }
        score * self.params.get(signal)
    }
}

/// The age rank of every event: `0` for the newest, growing by one per older
/// event; equal instants keep their input order (deterministic tie-break).
fn decay_ranks(events: &[FeedbackEvent]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..events.len()).collect();
    order.sort_by(|&left, &right| {
        events[right]
            .at_ms
            .cmp(&events[left].at_ms)
            .then_with(|| left.cmp(&right))
    });
    let mut ranks = vec![0usize; events.len()];
    for (rank, index) in order.into_iter().enumerate() {
        ranks[index] = rank;
    }
    ranks
}
