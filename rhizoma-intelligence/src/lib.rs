//! `rhizoma-intelligence` — pure, deterministic scoring and learning (ADR §2.8).
//!
//! This crate is the pure scoring layer of Rhizoma 2.0: it computes importance
//! and confidence signals with an explainable breakdown, calibration (ECE and
//! histogram binning), composite rank scores with abstention under a weak
//! lexical signal, the light reversible feedback model (6.7) and the lexical
//! contradiction rules over `rhizoma_domain::ConflictVerdict`.
//!
//! **Purity (ADR-003 rule 3).** No filesystem, no network, no thread spawning,
//! no wall-clock reads, no randomness: ages, instants and thresholds are
//! parameters, so every function here is byte-reproducible.
//!
//! **Allowed dependency.** `rhizoma-domain` only.
//!
//! **Total functions.** A missing input is reported in the `missing` list of the
//! signal with its documented neutral value; a malformed *parameter* (a
//! non-finite weight, an out-of-range confidence) is a typed
//! [`IntelligenceError`], never a panic.

#![forbid(unsafe_code)]

pub mod calibration;
pub mod contradiction_rules;
pub mod error;
pub mod feedback;
pub mod importance;
pub mod rank_score;

pub use calibration::{
    CalibrationBin, CalibrationObservation, CalibrationReport, DEFAULT_CALIBRATION_BINS,
    calibrate_confidence, calibration_report, expected_calibration_error, reliability_bins,
};
pub use contradiction_rules::{
    ClaimFeatures, FunctionalSlot, PairVerdict, RuleId, classify_pair, classify_texts,
    extract_claim_features, normalize_tokens,
};
pub use error::{IntelligenceError, IntelligenceResult};
pub use feedback::{
    DEFAULT_LEARNING_RATE, DEFAULT_MAX_WEIGHT_DELTA, FeedbackConfig, FeedbackEvent, FeedbackModel,
    FeedbackParams, FeedbackSnapshot, LearningConfig, LearningExplanation, LearningReport,
};
pub use importance::{
    DEFAULT_RECENCY_HALF_LIFE_MS, IMPORTANCE_FORMULA_VERSION, ImportanceComponent,
    ImportanceInputs, ImportanceScorer, ImportanceSignal, ImportanceTerm, ImportanceWeights,
    recency_factor,
};
pub use rank_score::{
    AbstainReason, DEFAULT_MIN_MARGIN, DEFAULT_MIN_TOP_SCORE, LexicalGate, RANK_FORMULA_VERSION,
    RankSignal, RankSignals, ScoreBreakdown, ScoreTerm, SignalWeights, rank_score,
    should_use_semantics,
};
