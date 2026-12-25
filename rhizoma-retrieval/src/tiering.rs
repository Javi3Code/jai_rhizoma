//! Relative result tiering: smart / soft / weak from per-query statistics.
//!
//! Verbatim port of the audited `src/rhizoma/core/tiering.py` (`[Verificado]`):
//! z-score plus top-k margin, never fixed absolute thresholds. All scores equal
//! means no z-score or margin is meaningful, so every score is `weak`.
//!
//! `min_results` floors how many results a query returns, not the tiers, and is
//! kept in the signature for parity with the audited function.

use serde::{Deserialize, Serialize};

/// Relative quality tier of one result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// Clear outlier: `z > 1.5` or the leading score with a real margin.
    Smart,
    /// Above the pool mean: `z > 0.5`.
    Soft,
    /// Everything else.
    Weak,
}

impl Tier {
    /// Every tier, strongest first.
    pub const ALL: [Tier; 3] = [Tier::Smart, Tier::Soft, Tier::Weak];

    /// Closed serialized name (the audited Python string).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Smart => "smart",
            Self::Soft => "soft",
            Self::Weak => "weak",
        }
    }
}

/// Assigns a tier to every score, in arrival order (the audited `tiers()`).
///
/// The margin reads only the top two scores, so the selection is O(n) and never
/// sorts the pool. `min_results` does not move any tier.
pub fn tiers(scores: &[f64], min_results: usize) -> Vec<Tier> {
    let _ = min_results;
    let count = scores.len();
    if count == 0 {
        return Vec::new();
    }
    if scores.iter().all(|score| *score == scores[0]) {
        return vec![Tier::Weak; count];
    }
    let mean = scores.iter().sum::<f64>() / count as f64;
    let variance = scores
        .iter()
        .map(|score| (score - mean) * (score - mean))
        .sum::<f64>()
        / count as f64;
    let std = variance.sqrt();

    let mut top_two: [f64; 2] = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    for score in scores {
        if *score >= top_two[0] {
            top_two[1] = top_two[0];
            top_two[0] = *score;
        } else if *score > top_two[1] {
            top_two[1] = *score;
        }
    }
    let top_score = top_two[0];
    let next_score = if count > 1 { top_two[1] } else { 0.0 };
    let margin = top_score - next_score;

    scores
        .iter()
        .map(|score| {
            let z = if std > 0.0 {
                (score - mean) / std
            } else {
                0.0
            };
            if z > 1.5 || (*score == top_score && margin > 0.0 && count > 1) {
                Tier::Smart
            } else if z > 0.5 {
                Tier::Soft
            } else {
                Tier::Weak
            }
        })
        .collect()
}
