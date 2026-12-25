//! Composite rank scoring with an explainable breakdown and abstention
//! (ADR §2.8, ADR-008).
//!
//! `rank_score` combines the four retrieval signals — lexical, vector, graph,
//! temporal — with typed [`SignalWeights`] and returns a [`ScoreBreakdown`]
//! explaining every component (value, weight, contribution) and listing the
//! missing ones.
//!
//! **Abstention mirrors the audited `gating.py`.** The gate constants are the
//! audited ones (`DEFAULT_MIN_MARGIN = 0.1`, `DEFAULT_MIN_TOP_SCORE = 0.1`) and
//! [`should_use_semantics`] is a step-for-step port of the audited pure gate:
//! an empty pool, a top score `<= 0.0` or a flat/low distribution means the
//! lexical signal is inconclusive and semantics must be consulted. A single
//! candidate with a positive top score is confident; a candidate whose top
//! lexical score is below `min_top_score` is a low-lexical-signal abstention
//! (`AbstainReason::LowLexicalSignal`), which never zeroes the score — it is a
//! flag the caller reads to decide whether to answer.
//!
//! Non-finite signal values are treated as missing (they contribute `0.0` and
//! are listed in `missing`), so the function is total over its signals; only a
//! malformed weight set or gate is a typed error.

use serde::{Deserialize, Serialize};

use crate::error::{IntelligenceError, IntelligenceResult};

/// Version of the rank-score formula; bump on any change of terms or weights.
pub const RANK_FORMULA_VERSION: u32 = 1;

/// Audited gate threshold: minimum margin over the runner-up mean.
pub const DEFAULT_MIN_MARGIN: f64 = 0.1;

/// Audited gate threshold: minimum lexical top score.
pub const DEFAULT_MIN_TOP_SCORE: f64 = 0.1;

/// Audited weighted-fusion splits restated for the composite score.
///
/// The audited default fusion is keyword `0.2` / semantic `0.5` / rerank `0.3`
/// (`fusion.py` `DEFAULT_W_KEYWORD` / `DEFAULT_W_SEMANTIC` / `DEFAULT_W_RERANK`).
/// Here `lexical` carries the keyword weight, `vector` the semantic weight and
/// `graph` the third-signal weight; `temporal` defaults to `0.0` because the
/// audited default applies recency as a memory multiplier rather than as a
/// fusion term, so temporal scoring is opt-in.
pub const DEFAULT_WEIGHT_LEXICAL: f64 = 0.2;
/// Default weight of the vector signal.
pub const DEFAULT_WEIGHT_VECTOR: f64 = 0.5;
/// Default weight of the graph signal.
pub const DEFAULT_WEIGHT_GRAPH: f64 = 0.3;
/// Default weight of the temporal signal (opt-in).
pub const DEFAULT_WEIGHT_TEMPORAL: f64 = 0.0;

/// Signals a rank score is composed of, in breakdown order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RankSignal {
    /// Lexical signal (keyword / BM25).
    Lexical,
    /// Vector similarity signal.
    Vector,
    /// Graph / relational signal.
    Graph,
    /// Temporal signal.
    Temporal,
}

impl RankSignal {
    /// Every signal, in breakdown order.
    pub const ALL: [RankSignal; 4] = [
        RankSignal::Lexical,
        RankSignal::Vector,
        RankSignal::Graph,
        RankSignal::Temporal,
    ];

    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Vector => "vector",
            Self::Graph => "graph",
            Self::Temporal => "temporal",
        }
    }
}

/// Typed weights of the four rank signals.
///
/// Every weight is finite and within `[0, 1]` and the sum is positive; callers
/// normally use weights that sum to `1.0` so the total is in `[0, 1]` before
/// clamping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SignalWeights {
    /// Weight of the lexical signal.
    pub lexical: f64,
    /// Weight of the vector signal.
    pub vector: f64,
    /// Weight of the graph signal.
    pub graph: f64,
    /// Weight of the temporal signal.
    pub temporal: f64,
}

impl Default for SignalWeights {
    fn default() -> Self {
        Self {
            lexical: DEFAULT_WEIGHT_LEXICAL,
            vector: DEFAULT_WEIGHT_VECTOR,
            graph: DEFAULT_WEIGHT_GRAPH,
            temporal: DEFAULT_WEIGHT_TEMPORAL,
        }
    }
}

impl SignalWeights {
    /// Builds validated weights.
    pub fn new(
        lexical: f64,
        vector: f64,
        graph: f64,
        temporal: f64,
    ) -> IntelligenceResult<Self> {
        let weights = Self {
            lexical,
            vector,
            graph,
            temporal,
        };
        weights.validate()?;
        Ok(weights)
    }

    /// The weight of one signal.
    pub const fn get(&self, signal: RankSignal) -> f64 {
        match signal {
            RankSignal::Lexical => self.lexical,
            RankSignal::Vector => self.vector,
            RankSignal::Graph => self.graph,
            RankSignal::Temporal => self.temporal,
        }
    }

    /// Rejects a non-finite, out-of-range or all-zero weight set.
    pub fn validate(&self) -> IntelligenceResult<()> {
        let mut sum = 0.0;
        for signal in RankSignal::ALL {
            let name = signal.as_str();
            let value = self.get(signal);
            if !value.is_finite() {
                return Err(IntelligenceError::InvalidWeight {
                    name,
                    value,
                    reason: "weight must be finite",
                });
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(IntelligenceError::InvalidWeight {
                    name,
                    value,
                    reason: "weight must be within [0, 1]",
                });
            }
            sum += value;
        }
        if sum <= 0.0 {
            return Err(IntelligenceError::InvalidWeight {
                name: "total",
                value: sum,
                reason: "weights must not all be zero",
            });
        }
        Ok(())
    }
}

/// Input signals of one candidate; `None` is a missing signal.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RankSignals {
    /// Lexical signal, clamped to `[0, 1]`.
    pub lexical: Option<f64>,
    /// Vector signal, clamped to `[0, 1]`.
    pub vector: Option<f64>,
    /// Graph signal, clamped to `[0, 1]`.
    pub graph: Option<f64>,
    /// Temporal signal, clamped to `[0, 1]`.
    pub temporal: Option<f64>,
}

impl RankSignals {
    /// Empty signals: every component missing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the lexical signal.
    pub fn with_lexical(mut self, value: f64) -> Self {
        self.lexical = Some(value);
        self
    }

    /// Sets the vector signal.
    pub fn with_vector(mut self, value: f64) -> Self {
        self.vector = Some(value);
        self
    }

    /// Sets the graph signal.
    pub fn with_graph(mut self, value: f64) -> Self {
        self.graph = Some(value);
        self
    }

    /// Sets the temporal signal.
    pub fn with_temporal(mut self, value: f64) -> Self {
        self.temporal = Some(value);
        self
    }

    /// The raw value of one signal.
    pub const fn get(&self, signal: RankSignal) -> Option<f64> {
        match signal {
            RankSignal::Lexical => self.lexical,
            RankSignal::Vector => self.vector,
            RankSignal::Graph => self.graph,
            RankSignal::Temporal => self.temporal,
        }
    }
}

/// Why a rank score abstained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReason {
    /// The lexical top score is below the gate's `min_top_score`.
    LowLexicalSignal,
}

impl AbstainReason {
    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LowLexicalSignal => "low_lexical_signal",
        }
    }
}

/// One explained term of the composite score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreTerm {
    /// Signal the term explains.
    pub signal: RankSignal,
    /// Sanitised signal value in `[0, 1]` (`0.0` when missing).
    pub value: f64,
    /// Weight of the signal.
    pub weight: f64,
    /// `weight * value`.
    pub contribution: f64,
}

/// The explainable rank score (ADR §2.8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// Weighted sum of the terms, clamped to `[0.0, 1.0]`.
    pub total: f64,
    /// One term per signal, in [`RankSignal::ALL`] order.
    pub terms: Vec<ScoreTerm>,
    /// Signals whose input was missing or non-finite.
    pub missing: Vec<RankSignal>,
    /// Whether the lexical signal is too weak to answer without abstaining.
    pub abstained: bool,
    /// Reason of the abstention, when there is one.
    pub abstain_reason: Option<AbstainReason>,
    /// Version of the formula that produced this breakdown.
    pub formula_version: u32,
}

/// The audited lexical gate (`gating.py` thresholds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LexicalGate {
    /// Minimum margin over the mean of the other lexical scores.
    pub min_margin: f64,
    /// Minimum lexical top score.
    pub min_top_score: f64,
}

impl Default for LexicalGate {
    fn default() -> Self {
        Self {
            min_margin: DEFAULT_MIN_MARGIN,
            min_top_score: DEFAULT_MIN_TOP_SCORE,
        }
    }
}

impl LexicalGate {
    /// Builds a validated gate.
    pub fn new(min_margin: f64, min_top_score: f64) -> IntelligenceResult<Self> {
        let gate = Self {
            min_margin,
            min_top_score,
        };
        gate.validate()?;
        Ok(gate)
    }

    /// Rejects a non-finite or out-of-range threshold.
    pub fn validate(&self) -> IntelligenceResult<()> {
        for (name, value) in [
            ("min_margin", self.min_margin),
            ("min_top_score", self.min_top_score),
        ] {
            if !value.is_finite() {
                return Err(IntelligenceError::InvalidValue {
                    name,
                    value,
                    reason: "threshold must be finite",
                });
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(IntelligenceError::InvalidValue {
                    name,
                    value,
                    reason: "threshold must be within [0, 1]",
                });
            }
        }
        Ok(())
    }

    /// Whether the lexical signal is inconclusive and semantics must be
    /// consulted — a step-for-step port of the audited
    /// `gating.should_use_semantics`.
    pub fn should_use_semantics(&self, lexical_scores: &[f64]) -> bool {
        should_use_semantics(lexical_scores, self.min_margin, self.min_top_score)
    }

    /// Whether the lexical top score is below `min_top_score`: the lexical
    /// signal is too weak to answer and the ranker abstains.
    pub fn abstains(&self, lexical_scores: &[f64]) -> bool {
        let top = lexical_scores
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(0.0_f64, f64::max);
        top < self.min_top_score
    }
}

/// Free-function form of the audited pure gate
/// (`gating.should_use_semantics(keyword_scores, min_margin, min_top_score)`).
///
/// * an empty pool, a top score `<= 0.0` → `true` (semantics needed);
/// * a single candidate with a positive top score → `false`;
/// * otherwise `true` unless `top >= min_top_score` and
///   `top - mean(others) >= min_margin`.
pub fn should_use_semantics(lexical_scores: &[f64], min_margin: f64, min_top_score: f64) -> bool {
    if lexical_scores.is_empty() {
        return true;
    }
    let scores: Vec<f64> = lexical_scores
        .iter()
        .map(|value| if value.is_finite() { *value } else { 0.0 })
        .collect();
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top <= 0.0 {
        return true;
    }
    if scores.len() <= 1 {
        return false;
    }
    let sum: f64 = scores.iter().sum();
    let mean_others = (sum - top) / (scores.len() - 1) as f64;
    let margin = top - mean_others;
    let is_confident = top >= min_top_score && margin >= min_margin;
    !is_confident
}

/// Scores one candidate from its signals, weights and lexical gate.
///
/// Rejects malformed weights or gate; missing or non-finite signals contribute
/// `0.0` and are listed in `missing`. `abstained` is true when the lexical
/// signal is missing or below `gate.min_top_score`.
pub fn rank_score(
    signals: &RankSignals,
    weights: &SignalWeights,
    gate: &LexicalGate,
) -> IntelligenceResult<ScoreBreakdown> {
    weights.validate()?;
    gate.validate()?;
    let mut terms = Vec::with_capacity(RankSignal::ALL.len());
    let mut missing = Vec::new();
    let mut total = 0.0_f64;
    for signal in RankSignal::ALL {
        let weight = weights.get(signal);
        let value = signals
            .get(signal)
            .filter(|value| value.is_finite())
            .map(|value| value.clamp(0.0, 1.0));
        match value {
            Some(value) => {
                let contribution = weight * value;
                total += contribution;
                terms.push(ScoreTerm {
                    signal,
                    value,
                    weight,
                    contribution,
                });
            }
            None => {
                missing.push(signal);
                terms.push(ScoreTerm {
                    signal,
                    value: 0.0,
                    weight,
                    contribution: 0.0,
                });
            }
        }
    }
    let total = if total.is_finite() {
        total.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lexical = terms
        .iter()
        .find(|term| term.signal == RankSignal::Lexical)
        .map_or(0.0, |term| term.value);
    let abstained = lexical < gate.min_top_score;
    Ok(ScoreBreakdown {
        total,
        terms,
        missing,
        abstained,
        abstain_reason: abstained.then_some(AbstainReason::LowLexicalSignal),
        formula_version: RANK_FORMULA_VERSION,
    })
}
