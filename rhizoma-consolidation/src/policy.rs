//! Consolidation and contradiction knobs with documented defaults.
//!
//! Every default keeps the shipped behaviour unchanged: consolidation is **off**
//! (`enabled = false`) and must be enabled by an explicit policy; the
//! contradiction rules are **on** (`rules_enabled = true`) because detection is a
//! read-only workflow that never writes without a plan.

use serde::{Deserialize, Serialize};

use crate::error::{ConsolidationError, ConsolidationResult};

/// Minimum records in a related cluster (default `2`).
pub const DEFAULT_MIN_CLUSTER: usize = 2;
/// Lexical similarity threshold in `(0, 1]` (default `0.8`, the audited dedup
/// cut).
pub const DEFAULT_SIMILARITY_THRESHOLD: f64 = 0.8;
/// Tokens per shingle window (default `3`).
pub const DEFAULT_SHINGLE_SIZE: usize = 3;
/// Maximum write proposals applied per run (default `50`).
pub const DEFAULT_MAX_WRITES_PER_RUN: usize = 50;
/// Minimum support for a repeated pattern (default `2`).
pub const DEFAULT_MIN_PATTERN_SUPPORT: usize = 2;
/// Maximum tokens in a derived gist (default `6`).
pub const DEFAULT_MAX_GIST_TOKENS: usize = 6;
/// Record-time proximity window for the temporal clustering signal (1 day).
pub const DEFAULT_TEMPORAL_PROXIMITY_MS: i64 = 86_400_000;
/// Minimum confidence a contradiction record needs to bind (default `0.5`).
pub const DEFAULT_CONFIDENCE_FLOOR: f64 = 0.5;
/// Maximum pairs evaluated by one contradiction detection pass (default `200`).
pub const DEFAULT_MAX_PAIRS_PER_QUERY: usize = 200;

/// Knobs of the contradiction detection workflow (6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContradictionPolicy {
    /// Whether the lexical + bi-temporal rules run at all (default `true`).
    pub rules_enabled: bool,
    /// Minimum confidence for a case to bind (default `0.5`).
    pub confidence_floor: f64,
    /// Maximum record pairs one detection pass evaluates (default `200`).
    pub max_pairs_per_query: usize,
}

impl Default for ContradictionPolicy {
    fn default() -> Self {
        Self {
            rules_enabled: true,
            confidence_floor: DEFAULT_CONFIDENCE_FLOOR,
            max_pairs_per_query: DEFAULT_MAX_PAIRS_PER_QUERY,
        }
    }
}

impl ContradictionPolicy {
    /// Rejects a non-finite or out-of-range confidence floor and a zero pair cap.
    pub fn validate(&self) -> ConsolidationResult<()> {
        if !self.confidence_floor.is_finite() || !(0.0..=1.0).contains(&self.confidence_floor) {
            return Err(ConsolidationError::InvalidPolicy(format!(
                "confidence_floor must be finite and within [0, 1], got {}",
                self.confidence_floor
            )));
        }
        if self.max_pairs_per_query == 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "max_pairs_per_query must be at least 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// The consolidation policy (ADR §2.12, §6.1, §6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationPolicy {
    /// Master switch: consolidation is disabled by default.
    pub enabled: bool,
    /// Minimum records in a related cluster (default `2`).
    pub min_cluster: usize,
    /// Lexical similarity threshold in `(0, 1]` (default `0.8`).
    pub similarity_threshold: f64,
    /// Tokens per shingle window (default `3`).
    pub shingle_size: usize,
    /// Maximum write proposals per run (default `50`).
    pub max_writes_per_run: usize,
    /// Whether evidence is required for every write proposal (default `true`).
    pub require_evidence: bool,
    /// Minimum support for a repeated pattern (default `2`).
    pub min_pattern_support: usize,
    /// Maximum tokens in a derived gist (default `6`).
    pub max_gist_tokens: usize,
    /// Record-time proximity window for the temporal signal (default 1 day).
    pub temporal_proximity_ms: i64,
    /// Contradiction workflow knobs.
    pub contradiction: ContradictionPolicy,
}

impl Default for ConsolidationPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            min_cluster: DEFAULT_MIN_CLUSTER,
            similarity_threshold: DEFAULT_SIMILARITY_THRESHOLD,
            shingle_size: DEFAULT_SHINGLE_SIZE,
            max_writes_per_run: DEFAULT_MAX_WRITES_PER_RUN,
            require_evidence: true,
            min_pattern_support: DEFAULT_MIN_PATTERN_SUPPORT,
            max_gist_tokens: DEFAULT_MAX_GIST_TOKENS,
            temporal_proximity_ms: DEFAULT_TEMPORAL_PROXIMITY_MS,
            contradiction: ContradictionPolicy::default(),
        }
    }
}

impl ConsolidationPolicy {
    /// The shipped default: consolidation disabled.
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// The same knobs with consolidation explicitly enabled.
    #[must_use]
    pub fn enabled_default() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Rejects every knob outside its documented range.
    pub fn validate(&self) -> ConsolidationResult<()> {
        if !self.similarity_threshold.is_finite()
            || self.similarity_threshold <= 0.0
            || self.similarity_threshold > 1.0
        {
            return Err(ConsolidationError::InvalidPolicy(format!(
                "similarity_threshold must be finite and within (0, 1], got {}",
                self.similarity_threshold
            )));
        }
        if self.shingle_size == 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "shingle_size must be at least 1".to_string(),
            ));
        }
        if self.min_cluster == 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "min_cluster must be at least 1".to_string(),
            ));
        }
        if self.max_writes_per_run == 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "max_writes_per_run must be at least 1".to_string(),
            ));
        }
        if self.min_pattern_support == 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "min_pattern_support must be at least 1".to_string(),
            ));
        }
        if self.max_gist_tokens == 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "max_gist_tokens must be at least 1".to_string(),
            ));
        }
        if self.temporal_proximity_ms < 0 {
            return Err(ConsolidationError::InvalidPolicy(
                "temporal_proximity_ms must not be negative".to_string(),
            ));
        }
        self.contradiction.validate()
    }
}
