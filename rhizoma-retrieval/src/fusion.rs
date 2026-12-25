//! Candidate fusion: weighted, reciprocal-rank, normalising and gated combiners.
//!
//! Verbatim port of the audited `src/rhizoma/core/fusion.py`
//! (`[Verificado]`): the one place the default fusion weights are stated is
//! [`DEFAULT_W_KEYWORD`] / [`DEFAULT_W_SEMANTIC`] / [`DEFAULT_W_RERANK`]
//! (`0.2 / 0.5 / 0.3`), and a caller that wants to know what "default" means
//! reads those constants.
//!
//! Every combiner takes the same three signal vectors (`keyword`, `semantic`,
//! `rerank`) and returns one score per candidate. The engine maps the third
//! *slot* to the rerank signal on the default path, to the graph signal on a
//! graph plan and to nothing (zeroes) when neither is available; the weight
//! semantics never change.
//!
//! Deterministic by construction: no clock, no randomness, no environment. The
//! log-odds normaliser rejects `k <= 0` instead of silently reversing a ranking.

use serde::{Deserialize, Serialize};

use rhizoma_intelligence::should_use_semantics;

use crate::error::{RetrievalError, RetrievalResult};

/// Default keyword weight of the audited weighted fusion.
pub const DEFAULT_W_KEYWORD: f64 = 0.2;
/// Default semantic weight of the audited weighted fusion.
pub const DEFAULT_W_SEMANTIC: f64 = 0.5;
/// Default third-signal (rerank) weight of the audited weighted fusion.
pub const DEFAULT_W_RERANK: f64 = 0.3;

/// Value a normaliser returns when it cannot rank anything (one candidate, or
/// every score equal): neutral, neither `0.0` nor `1.0`.
pub const NEUTRAL_SCORE: f64 = 0.5;

/// Default reciprocal-rank constant of the audited `RRFFusion`.
pub const DEFAULT_RRF_K: usize = 60;

/// Saturation bound of the logistic curve: `exp` overflows past ~710, and a
/// saturated logistic is indistinguishable from the bound anyway.
const SIGMOID_LIMIT: f64 = 700.0;

/// The fusion combiner a plan names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionMode {
    /// Weighted sum of the raw signals (the audited default, `0.2/0.5/0.3`).
    Weighted,
    /// Reciprocal rank fusion over the signals' ranks (`k = 60`).
    ReciprocalRank,
    /// Keyword scores only (the no-provider floor).
    KeywordOnly,
    /// Semantic fusion only when the lexical gate opens (`should_use_semantics`).
    Gated,
    /// Weighted fusion over min-max normalised signals.
    Convex,
    /// Weighted fusion over logistic-normalised signals.
    LogOdds,
}

impl FusionMode {
    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Weighted => "weighted",
            Self::ReciprocalRank => "rrf",
            Self::KeywordOnly => "keyword",
            Self::Gated => "gated",
            Self::Convex => "convex",
            Self::LogOdds => "logodds",
        }
    }

    /// The effective configuration, matching the audited `name()` strings.
    pub fn name(self) -> String {
        match self {
            Self::Weighted => WeightedFusion::default().name(),
            Self::ReciprocalRank => RRFFusion::default().name(),
            Self::KeywordOnly => "Keyword-Only".to_string(),
            Self::Gated => format!("Gated({})", RRFFusion::default().name()),
            Self::Convex => format!("Convex({})", WeightedFusion::default().name()),
            Self::LogOdds => format!("LogOdds({})", WeightedFusion::default().name()),
        }
    }
}

/// Weighted sum of the three signals (`WeightedFusion` in the audited module).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedFusion {
    /// Weight of the keyword signal.
    pub w_keyword: f64,
    /// Weight of the semantic signal.
    pub w_semantic: f64,
    /// Weight of the third (rerank) signal.
    pub w_rerank: f64,
}

impl Default for WeightedFusion {
    fn default() -> Self {
        Self {
            w_keyword: DEFAULT_W_KEYWORD,
            w_semantic: DEFAULT_W_SEMANTIC,
            w_rerank: DEFAULT_W_RERANK,
        }
    }
}

impl WeightedFusion {
    /// Builds validated weights: finite and within `[0, 1]`.
    pub fn new(w_keyword: f64, w_semantic: f64, w_rerank: f64) -> RetrievalResult<Self> {
        let fusion = Self {
            w_keyword,
            w_semantic,
            w_rerank,
        };
        for (name, value) in [
            ("w_keyword", w_keyword),
            ("w_semantic", w_semantic),
            ("w_rerank", w_rerank),
        ] {
            if !value.is_finite() {
                return Err(RetrievalError::InvalidWeight {
                    name,
                    value,
                    reason: "weight must be finite",
                });
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(RetrievalError::InvalidWeight {
                    name,
                    value,
                    reason: "weight must be within [0, 1]",
                });
            }
        }
        Ok(fusion)
    }

    /// `w_keyword * k + w_semantic * s + w_rerank * r` per candidate, zipped
    /// to the shortest input like the audited implementation.
    pub fn fuse(
        &self,
        keyword_scores: &[f64],
        semantic_scores: &[f64],
        rerank_scores: &[f64],
    ) -> Vec<f64> {
        keyword_scores
            .iter()
            .zip(semantic_scores)
            .zip(rerank_scores)
            .map(|((k, s), r)| (self.w_keyword * k) + (self.w_semantic * s) + (self.w_rerank * r))
            .collect()
    }

    /// The audited `name()` string.
    pub fn name(&self) -> String {
        format!(
            "Weighted(k={}, s={}, r={})",
            self.w_keyword, self.w_semantic, self.w_rerank
        )
    }
}

/// Reciprocal rank fusion (`RRFFusion` in the audited module): ranks only, so
/// signals of different magnitude scales never compete directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RRFFusion {
    /// Rank constant `k`: `1 / (k + rank)` per signal.
    pub k: usize,
}

impl Default for RRFFusion {
    fn default() -> Self {
        Self { k: DEFAULT_RRF_K }
    }
}

impl RRFFusion {
    /// Returns `1 / (k + rank)` summed over the signals that carry a rank.
    ///
    /// Ranks are one-based and derived from a stable descending score sort, so
    /// ties resolve by arrival order. An empty signal list carries no rank for
    /// any candidate; a signal list shorter than the keyword list carries no
    /// rank for the missing tail (the audited code assumes equal lengths, so
    /// this is the total extension of the same rule).
    pub fn fuse(
        &self,
        keyword_scores: &[f64],
        semantic_scores: &[f64],
        rerank_scores: &[f64],
    ) -> Vec<f64> {
        let count = keyword_scores.len();
        if count == 0 {
            return Vec::new();
        }
        let k_ranks = ranks_of(keyword_scores, count);
        let s_ranks = ranks_of(semantic_scores, count);
        let r_ranks = ranks_of(rerank_scores, count);
        (0..count)
            .map(|index| {
                let mut score = 0.0;
                for ranks in [&k_ranks, &s_ranks, &r_ranks] {
                    if let Some(rank) = ranks[index] {
                        score += 1.0 / (self.k as f64 + rank as f64);
                    }
                }
                score
            })
            .collect()
    }

    /// The audited `name()` string.
    pub fn name(&self) -> String {
        format!("RRF(k={})", self.k)
    }
}

/// One-based ranks of `scores` over a pool of `count` candidates; `None` where
/// the signal list carries no candidate.
fn ranks_of(scores: &[f64], count: usize) -> Vec<Option<usize>> {
    if scores.is_empty() {
        return vec![None; count];
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));
    let mut ranks = vec![None; count];
    for (rank, index) in order.into_iter().enumerate() {
        if index < count {
            ranks[index] = Some(rank + 1);
        }
    }
    ranks
}

/// Min-max normalisation: the pool's own range becomes `[0, 1]`.
///
/// An empty list stays empty; a collapsed range (one candidate, or every score
/// equal) is neutral ([`NEUTRAL_SCORE`]) rather than a division by zero.
pub fn normalize_convex(scores: &[f64]) -> Vec<f64> {
    let count = scores.len();
    if count == 0 {
        return Vec::new();
    }
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for score in scores {
        low = low.min(*score);
        high = high.max(*score);
    }
    if high == low {
        return vec![NEUTRAL_SCORE; count];
    }
    let span = high - low;
    scores.iter().map(|score| (score - low) / span).collect()
}

/// Logistic normalisation of the pool-standardised score onto `(0, 1)`.
///
/// An empty list stays empty and a flat pool is neutral. `k <= 0` would reverse
/// or flatten the order, so it is rejected instead of silently inverting a
/// ranking.
pub fn normalize_logodds(scores: &[f64], k: f64) -> RetrievalResult<Vec<f64>> {
    if !k.is_finite() || k <= 0.0 {
        return Err(RetrievalError::InvalidWeight {
            name: "logodds.k",
            value: k,
            reason: "k must be finite and positive",
        });
    }
    let count = scores.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let mean = scores.iter().sum::<f64>() / count as f64;
    let variance = scores
        .iter()
        .map(|score| (score - mean) * (score - mean))
        .sum::<f64>()
        / count as f64;
    if variance <= 0.0 {
        return Ok(vec![NEUTRAL_SCORE; count]);
    }
    let stdev = variance.sqrt();
    Ok(scores
        .iter()
        .map(|score| sigmoid(k * ((score - mean) / stdev)))
        .collect())
}

fn sigmoid(x: f64) -> f64 {
    if x >= SIGMOID_LIMIT {
        return 1.0;
    }
    if x <= -SIGMOID_LIMIT {
        return 0.0;
    }
    1.0 / (1.0 + (-x).exp())
}

/// Pads a normalised signal to `length` with [`NEUTRAL_SCORE`]: a shorter list
/// carries no information for the missing tail.
fn padded(scores: Vec<f64>, length: usize) -> Vec<f64> {
    let mut scores = scores;
    if scores.len() < length {
        scores.resize(length, NEUTRAL_SCORE);
    }
    scores
}

/// Weighted fusion over min-max normalised signals (`ConvexFusion`).
pub fn fuse_convex(
    weights: &WeightedFusion,
    keyword_scores: &[f64],
    semantic_scores: &[f64],
    rerank_scores: &[f64],
) -> Vec<f64> {
    let count = keyword_scores.len();
    if count == 0 {
        return Vec::new();
    }
    let keyword = padded(normalize_convex(keyword_scores), count);
    let semantic = padded(normalize_convex(semantic_scores), count);
    let rerank = padded(normalize_convex(rerank_scores), count);
    weights.fuse(&keyword, &semantic, &rerank)
}

/// Weighted fusion over logistic-normalised signals (`LogOddsFusion`).
pub fn fuse_logodds(
    weights: &WeightedFusion,
    keyword_scores: &[f64],
    semantic_scores: &[f64],
    rerank_scores: &[f64],
) -> RetrievalResult<Vec<f64>> {
    let count = keyword_scores.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let keyword = padded(normalize_logodds(keyword_scores, 1.0)?, count);
    let semantic = padded(normalize_logodds(semantic_scores, 1.0)?, count);
    let rerank = padded(normalize_logodds(rerank_scores, 1.0)?, count);
    Ok(weights.fuse(&keyword, &semantic, &rerank))
}

/// `GatedFusion`: uses the base fusion only when the lexical signal is
/// inconclusive ([`should_use_semantics`]), and the keyword scores otherwise.
pub fn fuse_gated(
    base: FusionMode,
    weights: &WeightedFusion,
    keyword_scores: &[f64],
    semantic_scores: &[f64],
    rerank_scores: &[f64],
) -> RetrievalResult<Vec<f64>> {
    let gate = rhizoma_intelligence::LexicalGate::default();
    if gate.should_use_semantics(keyword_scores) {
        fuse(
            base,
            weights,
            keyword_scores,
            semantic_scores,
            rerank_scores,
        )
    } else {
        Ok(keyword_scores.to_vec())
    }
}

/// Dispatches one fusion mode over the three signal vectors.
///
/// Output length always matches `keyword_scores`.
pub fn fuse(
    mode: FusionMode,
    weights: &WeightedFusion,
    keyword_scores: &[f64],
    semantic_scores: &[f64],
    rerank_scores: &[f64],
) -> RetrievalResult<Vec<f64>> {
    match mode {
        FusionMode::Weighted => Ok(weights.fuse(keyword_scores, semantic_scores, rerank_scores)),
        FusionMode::ReciprocalRank => {
            Ok(RRFFusion::default().fuse(keyword_scores, semantic_scores, rerank_scores))
        }
        FusionMode::KeywordOnly => Ok(keyword_scores.to_vec()),
        FusionMode::Gated => fuse_gated(
            FusionMode::ReciprocalRank,
            weights,
            keyword_scores,
            semantic_scores,
            rerank_scores,
        ),
        FusionMode::Convex => Ok(fuse_convex(
            weights,
            keyword_scores,
            semantic_scores,
            rerank_scores,
        )),
        FusionMode::LogOdds => {
            fuse_logodds(weights, keyword_scores, semantic_scores, rerank_scores)
        }
    }
}

/// The audited gate `should_use_semantics` re-exported for the engine.
pub fn lexical_gate_opens(keyword_scores: &[f64]) -> bool {
    should_use_semantics(
        keyword_scores,
        rhizoma_intelligence::DEFAULT_MIN_MARGIN,
        rhizoma_intelligence::DEFAULT_MIN_TOP_SCORE,
    )
}
