//! Post-retrieval adaptive filtering (M3, absorption-promotion-2027-01 T3):
//! a query-adaptive threshold over the fused pool scores, the cheap adaptive
//! filtering stage the source paper places between retrieval and the prompt.
//!
//! The formula is the paper's, verbatim: `τ(q) = max(τ_min, μ_s − α·σ_s)`
//! (arxiv 2612.39410, handoff M:406), where `μ_s` is the pool score mean and
//! `σ_s` its population standard deviation — the same estimator the audited
//! tiering uses (squared deviations over `n`, never `n−1`). Candidates below
//! the threshold are dropped from the output; the boundary is inclusive, a
//! candidate exactly at `τ(q)` survives.
//!
//! **The paper claims stay paper claims.** The source figures ("prompt −70%,
//! end-to-end GPU latency 1.8×, EM 46.0% preserved", 200 HotpotQA queries
//! with Qwen2.5-1.5B) are vendor/paper claims recorded in the research
//! handoff, never local measurements; this module measures nothing and
//! claims nothing.
//!
//! Deliberate boundaries carried from the dedup stage's contract: off by
//! default (a caller injects an [`AdaptiveFilterConfig`]; `None` runs no
//! stage at all and the default path stays byte-identical), filtering
//! selects output candidates only (no record is ever deleted; retrieval
//! remains lossless), and an empty pool has no distribution — the floor
//! [`DEFAULT_TAU_MIN`] is the only defined threshold and nothing drops.
//!
//! The dedup half of the increment is not re-implemented here: the stage
//! feeds the existing audited dedup rule ([`crate::dedup`]), which stays the
//! single decision set for duplication.

use serde::{Deserialize, Serialize};

use crate::error::{RetrievalError, RetrievalResult};

/// The threshold floor `τ_min`, aligned with the audited abstention floor
/// (`rhizoma_intelligence::DEFAULT_MIN_TOP_SCORE = 0.1`): a candidate below
/// it is already too weak to answer, so the adaptive cut never rises above
/// the floor nor sinks below it.
pub const DEFAULT_TAU_MIN: f64 = 0.1;

/// The sigma multiplier `α`: one population standard deviation below the pool
/// mean — the classic one-sigma adaptive cut.
pub const DEFAULT_ALPHA: f64 = 1.0;

/// The adaptive-filter cut and multiplier a request enables.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveFilterConfig {
    /// The threshold floor in `[0, 1]` (the fused score space is `[0, 1]`).
    pub tau_min: f64,
    /// The sigma multiplier, finite and `>= 0`.
    pub alpha: f64,
}

impl Default for AdaptiveFilterConfig {
    fn default() -> Self {
        Self {
            tau_min: DEFAULT_TAU_MIN,
            alpha: DEFAULT_ALPHA,
        }
    }
}

impl AdaptiveFilterConfig {
    /// Builds a validated configuration: floor in `[0, 1]`, multiplier
    /// finite and at least `0`.
    pub fn new(tau_min: f64, alpha: f64) -> RetrievalResult<Self> {
        let config = Self { tau_min, alpha };
        config.validate()?;
        Ok(config)
    }

    /// Rejects a floor outside `[0, 1]` and a negative or non-finite
    /// multiplier. A negative multiplier would raise the threshold above the
    /// mean and invert the filter; never silently accepted.
    pub fn validate(&self) -> RetrievalResult<()> {
        if !self.tau_min.is_finite() || !(0.0..=1.0).contains(&self.tau_min) {
            return Err(RetrievalError::InvalidTauMin {
                value: self.tau_min,
            });
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(RetrievalError::InvalidAlpha { value: self.alpha });
        }
        Ok(())
    }
}

/// The query-adaptive threshold `τ(q) = max(τ_min, μ_s − α·σ_s)` over the
/// pool scores, in arrival order for determinism.
///
/// An empty pool has no distribution: the configured floor `config.tau_min`
/// is the only defined threshold, and there is no candidate for it to drop.
/// A single candidate has `σ_s = 0`, so the threshold is
/// `max(config.tau_min, score)` and the candidate survives at or above the
/// floor.
pub fn adaptive_threshold(scores: &[f64], config: &AdaptiveFilterConfig) -> RetrievalResult<f64> {
    config.validate()?;
    if scores.is_empty() {
        return Ok(config.tau_min);
    }
    let count = scores.len() as f64;
    let mean = scores.iter().sum::<f64>() / count;
    let variance = scores
        .iter()
        .map(|score| (score - mean) * (score - mean))
        .sum::<f64>()
        / count;
    let std = variance.sqrt();
    Ok(config.tau_min.max(mean - config.alpha * std))
}

/// Indices of `scores` to keep, in arrival order: every score at or above
/// `τ(q)`. The boundary is inclusive — the stage drops candidates *below*
/// the threshold, never at it.
pub fn keep_indices(scores: &[f64], config: &AdaptiveFilterConfig) -> RetrievalResult<Vec<usize>> {
    let threshold = adaptive_threshold(scores, config)?;
    Ok((0..scores.len())
        .filter(|&index| scores[index] >= threshold)
        .collect())
}
