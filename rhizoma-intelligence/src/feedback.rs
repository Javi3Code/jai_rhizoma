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
//! — no model training, no gradient step, no black box. Every version is an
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
        if !self.learning_rate.is_finite() || !(self.learning_rate > 0.0 && self.learning_rate <= 1.0)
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
