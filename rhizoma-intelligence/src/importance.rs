//! Importance scoring with an explainable breakdown (ADR §2.8, `ImportanceSignal`).
//!
//! The total is the weighted sum of five bounded components, clamped to
//! `[0.0, 1.0]`:
//!
//! | Component | Value | Missing input |
//! | --- | --- | --- |
//! | `base` | `clamp(base, 0, 1)` | neutral `0.0` |
//! | `recency` | `0.5^(age / half_life)` from the **injected** age | neutral `1.0` (fresh) |
//! | `confidence` | `clamp(confidence, 0, 1)` | neutral `0.5` |
//! | `relation_degree` | `degree / (1 + degree)` in `[0, 1)` | neutral `0.0` |
//! | `feedback` | `clamp(boost, -1, 1)` (signed) | neutral `0.0` |
//!
//! A missing input is **not** an error: the component takes its documented
//! neutral value, contributes `weight * neutral`, and its name is listed in
//! `missing` so a reader can see the term was neutral rather than measured
//! (the audited `missing`/`formula_version` pattern `[Declarado]`).
//!
//! No clock is read here: the age in milliseconds is a parameter and the
//! half-life defaults to the audited 30 days (`DEFAULT_HALF_LIFE_DAYS = 30.0`).

use serde::{Deserialize, Serialize};

use crate::error::{IntelligenceError, IntelligenceResult};

/// Version of the importance formula; bump on any change of weights or terms.
pub const IMPORTANCE_FORMULA_VERSION: u32 = 1;

/// Default half-life for the recency component: 30 days in milliseconds,
/// matching the audited `DEFAULT_HALF_LIFE_DAYS = 30.0`.
pub const DEFAULT_RECENCY_HALF_LIFE_MS: i64 = 30 * 24 * 60 * 60 * 1_000;

/// Neutral confidence when the caller carries none (audited `confidence = 0.5`).
const NEUTRAL_CONFIDENCE: f64 = 0.5;

/// Components of the importance score, in breakdown order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportanceComponent {
    /// Explicit base importance of the record, in `[0, 1]`.
    Base,
    /// Recency factor from the injected age, in `[0, 1]`.
    Recency,
    /// Record confidence, in `[0, 1]`.
    Confidence,
    /// Relation degree saturation `degree / (1 + degree)`, in `[0, 1)`.
    RelationDegree,
    /// Signed feedback boost, in `[-1, 1]`.
    Feedback,
}

impl ImportanceComponent {
    /// Every component, in breakdown order.
    pub const ALL: [ImportanceComponent; 5] = [
        ImportanceComponent::Base,
        ImportanceComponent::Recency,
        ImportanceComponent::Confidence,
        ImportanceComponent::RelationDegree,
        ImportanceComponent::Feedback,
    ];

    /// Closed serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Recency => "recency",
            Self::Confidence => "confidence",
            Self::RelationDegree => "relation_degree",
            Self::Feedback => "feedback",
        }
    }

    /// Documented neutral value used when the input is absent.
    pub const fn neutral(self) -> f64 {
        match self {
            Self::Base => 0.0,
            Self::Recency => 1.0,
            Self::Confidence => NEUTRAL_CONFIDENCE,
            Self::RelationDegree => 0.0,
            Self::Feedback => 0.0,
        }
    }
}

/// The value when it is usable: `None` for a non-finite input.
fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|candidate| candidate.is_finite())
}

/// Bounded exponential recency factor `0.5^(age_ms / half_life_ms)`.
///
/// - `age_ms <= 0` (future-dated or just-created evidence) decays nothing: `1.0`.
/// - `half_life_ms <= 0` forgets any positive age: `0.0`.
/// - The result is always finite and within `[0.0, 1.0]`.
pub fn recency_factor(age_ms: i64, half_life_ms: i64) -> f64 {
    if age_ms <= 0 {
        return 1.0;
    }
    if half_life_ms <= 0 {
        return 0.0;
    }
    let factor = 0.5_f64.powf(age_ms as f64 / half_life_ms as f64);
    if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Weights of the five importance components.
///
/// Every weight is finite, within `[0, 1]` and the sum is positive. The default
/// set sums to `1.0`, so without clamping the total is already a convex
/// combination of the components.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImportanceWeights {
    /// Weight of the base component.
    pub base: f64,
    /// Weight of the recency component.
    pub recency: f64,
    /// Weight of the confidence component.
    pub confidence: f64,
    /// Weight of the relation-degree component.
    pub relation_degree: f64,
    /// Weight of the feedback component.
    pub feedback: f64,
}

impl Default for ImportanceWeights {
    fn default() -> Self {
        Self {
            base: 0.4,
            recency: 0.2,
            confidence: 0.2,
            relation_degree: 0.1,
            feedback: 0.1,
        }
    }
}

impl ImportanceWeights {
    /// Builds validated weights.
    pub fn new(
        base: f64,
        recency: f64,
        confidence: f64,
        relation_degree: f64,
        feedback: f64,
    ) -> IntelligenceResult<Self> {
        let weights = Self {
            base,
            recency,
            confidence,
            relation_degree,
            feedback,
        };
        weights.validate()?;
        Ok(weights)
    }

    /// The weight of one component.
    pub const fn get(&self, component: ImportanceComponent) -> f64 {
        match component {
            ImportanceComponent::Base => self.base,
            ImportanceComponent::Recency => self.recency,
            ImportanceComponent::Confidence => self.confidence,
            ImportanceComponent::RelationDegree => self.relation_degree,
            ImportanceComponent::Feedback => self.feedback,
        }
    }

    /// Rejects a non-finite, out-of-range or all-zero weight set.
    pub fn validate(&self) -> IntelligenceResult<()> {
        let mut sum = 0.0;
        for component in ImportanceComponent::ALL {
            let name = component.as_str();
            let value = self.get(component);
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

/// Inputs of the importance score: one optional value per component.
///
/// `None` (or a non-finite value) is a missing input, reported in
/// [`ImportanceSignal::missing`] and scored with the neutral value.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportanceInputs {
    /// Base importance, clamped to `[0, 1]`.
    pub base: Option<f64>,
    /// Injected age in milliseconds since the record's reference instant.
    pub age_ms: Option<i64>,
    /// Half-life of the recency decay in milliseconds.
    pub half_life_ms: i64,
    /// Record confidence, clamped to `[0, 1]`.
    pub confidence: Option<f64>,
    /// Number of relations the record participates in.
    pub relation_degree: Option<u32>,
    /// Signed feedback boost, clamped to `[-1, 1]`.
    pub feedback_boost: Option<f64>,
}

impl ImportanceInputs {
    /// Starts from a base importance with every other component missing.
    pub fn new(base: f64) -> Self {
        Self {
            base: Some(base),
            age_ms: None,
            half_life_ms: DEFAULT_RECENCY_HALF_LIFE_MS,
            confidence: None,
            relation_degree: None,
            feedback_boost: None,
        }
    }

    /// Sets the injected age in milliseconds.
    pub fn with_age_ms(mut self, age_ms: i64) -> Self {
        self.age_ms = Some(age_ms);
        self
    }

    /// Sets the recency half-life in milliseconds.
    pub fn with_half_life_ms(mut self, half_life_ms: i64) -> Self {
        self.half_life_ms = half_life_ms;
        self
    }

    /// Sets the record confidence.
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = Some(confidence);
        self
    }

    /// Sets the relation degree.
    pub fn with_relation_degree(mut self, relation_degree: u32) -> Self {
        self.relation_degree = Some(relation_degree);
        self
    }

    /// Sets the signed feedback boost.
    pub fn with_feedback_boost(mut self, feedback_boost: f64) -> Self {
        self.feedback_boost = Some(feedback_boost);
        self
    }
}

/// One explained term of the importance score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportanceTerm {
    /// Component the term explains.
    pub component: ImportanceComponent,
    /// Component value in its own range (`[-1, 1]` for `feedback`, `[0, 1]` else).
    pub value: f64,
    /// Weight of the component.
    pub weight: f64,
    /// `weight * value`.
    pub contribution: f64,
}

/// The explainable importance signal (ADR §2.8 `ImportanceSignal`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportanceSignal {
    /// Total importance, clamped to `[0.0, 1.0]`.
    pub total: f64,
    /// One term per component, in [`ImportanceComponent::ALL`] order.
    pub terms: Vec<ImportanceTerm>,
    /// Components whose input was missing and therefore neutral.
    pub missing: Vec<ImportanceComponent>,
    /// Version of the formula that produced this signal.
    pub formula_version: u32,
}

/// Pure importance scorer over a validated weight set.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportanceScorer {
    weights: ImportanceWeights,
}

impl ImportanceScorer {
    /// Builds a scorer, validating the weights.
    pub fn new(weights: ImportanceWeights) -> IntelligenceResult<Self> {
        weights.validate()?;
        Ok(Self { weights })
    }

    /// The neutral scorer: [`ImportanceWeights::default`].
    pub fn neutral() -> Self {
        Self {
            weights: ImportanceWeights::default(),
        }
    }

    /// The effective weights.
    pub fn weights(&self) -> &ImportanceWeights {
        &self.weights
    }

    /// Scores the inputs; total, deterministic and never panicking.
    pub fn score(&self, inputs: &ImportanceInputs) -> ImportanceSignal {
        let mut terms = Vec::with_capacity(ImportanceComponent::ALL.len());
        let mut missing = Vec::new();
        let mut total = 0.0_f64;

        for component in ImportanceComponent::ALL {
            let (value, is_missing) = match component {
                ImportanceComponent::Base => finite(inputs.base)
                    .map(|value| (value.clamp(0.0, 1.0), false))
                    .unwrap_or((component.neutral(), true)),
                ImportanceComponent::Recency => match inputs.age_ms {
                    Some(age_ms) => (recency_factor(age_ms, inputs.half_life_ms), false),
                    None => (component.neutral(), true),
                },
                ImportanceComponent::Confidence => finite(inputs.confidence)
                    .map(|value| (value.clamp(0.0, 1.0), false))
                    .unwrap_or((component.neutral(), true)),
                ImportanceComponent::RelationDegree => match inputs.relation_degree {
                    Some(degree) => {
                        let degree = f64::from(degree);
                        ((degree / (1.0 + degree)).clamp(0.0, 1.0), false)
                    }
                    None => (component.neutral(), true),
                },
                ImportanceComponent::Feedback => finite(inputs.feedback_boost)
                    .map(|value| (value.clamp(-1.0, 1.0), false))
                    .unwrap_or((component.neutral(), true)),
            };
            if is_missing {
                missing.push(component);
            }
            let weight = self.weights.get(component);
            let contribution = weight * value;
            total += contribution;
            terms.push(ImportanceTerm {
                component,
                value,
                weight,
                contribution,
            });
        }

        let total = if total.is_finite() {
            total.clamp(0.0, 1.0)
        } else {
            0.0
        };
        ImportanceSignal {
            total,
            terms,
            missing,
            formula_version: IMPORTANCE_FORMULA_VERSION,
        }
    }
}
