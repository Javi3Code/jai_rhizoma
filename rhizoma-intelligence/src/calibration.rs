//! Confidence calibration and expected calibration error (ADR §2.8).
//!
//! Deterministic, pure ports of the audited `metamemory` statistics:
//! equal-width reliability bins, the ECE
//! `sum_b (count_b / N) * |accuracy_b - mean_confidence_b|` over the non-empty
//! bins, and a histogram-binning `calibrate_confidence` that maps a raw
//! confidence to the empirical accuracy of its bin (falling back to the raw
//! value when the bin has no observations). No clock, no randomness, no state.

use serde::{Deserialize, Serialize};

use crate::error::{IntelligenceError, IntelligenceResult};

/// Default number of equal-width calibration bins (audited `DEFAULT_N_BINS`).
pub const DEFAULT_CALIBRATION_BINS: usize = 10;

/// One scored prediction: the confidence the model reported and whether it was
/// correct.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationObservation {
    /// Reported confidence, within `[0.0, 1.0]`.
    pub confidence: f64,
    /// Whether the prediction was correct.
    pub correct: bool,
}

impl CalibrationObservation {
    /// Builds a validated observation.
    pub fn new(confidence: f64, correct: bool) -> IntelligenceResult<Self> {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(IntelligenceError::InvalidValue {
                name: "confidence",
                value: confidence,
                reason: "confidence must be finite and within [0, 1]",
            });
        }
        Ok(Self {
            confidence,
            correct,
        })
    }
}

/// One equal-width reliability bin (audited `reliability_bins` row).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBin {
    /// Bin index, `0..n_bins`.
    pub index: usize,
    /// Closed lower edge `index / n_bins`.
    pub low: f64,
    /// Open upper edge `(index + 1) / n_bins`.
    pub high: f64,
    /// Number of observations in the bin.
    pub count: usize,
    /// Mean reported confidence, or `None` for an empty bin.
    pub mean_confidence: Option<f64>,
    /// Empirical accuracy, or `None` for an empty bin.
    pub accuracy: Option<f64>,
}

impl CalibrationBin {
    /// `|accuracy - mean_confidence|`, or `None` for an empty bin.
    pub fn gap(&self) -> Option<f64> {
        match (self.accuracy, self.mean_confidence) {
            (Some(accuracy), Some(mean)) => Some((accuracy - mean).abs()),
            _ => None,
        }
    }
}

/// The full calibration report: bins, sample count and ECE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    /// Number of equal-width bins.
    pub n_bins: usize,
    /// Number of observations.
    pub sample_count: usize,
    /// Every bin, in index order, with its diagnostics.
    pub bins: Vec<CalibrationBin>,
    /// Expected calibration error over the observations.
    pub ece: f64,
}

/// Rejects a zero bin count.
fn validate_bin_count(n_bins: usize) -> IntelligenceResult<()> {
    if n_bins == 0 {
        return Err(IntelligenceError::InvalidBinCount {
            count: n_bins,
            reason: "bin count must be positive",
        });
    }
    Ok(())
}

/// Rejects an observation whose confidence is not a finite value in `[0, 1]`.
fn validate_observations(observations: &[CalibrationObservation]) -> IntelligenceResult<()> {
    for (index, observation) in observations.iter().enumerate() {
        if !observation.confidence.is_finite() || !(0.0..=1.0).contains(&observation.confidence) {
            return Err(IntelligenceError::InvalidObservation {
                index,
                reason: "confidence must be finite and within [0, 1]",
            });
        }
    }
    Ok(())
}

/// The equal-width bin a validated confidence falls in; `1.0` lands in the last.
fn bin_index(confidence: f64, n_bins: usize) -> usize {
    let scaled = (confidence * n_bins as f64) as usize;
    scaled.min(n_bins - 1)
}

/// Every equal-width bin, with `count`, `mean_confidence` and `accuracy`; empty
/// bins report `count == 0` and `None` diagnostics rather than invented numbers.
pub fn reliability_bins(
    observations: &[CalibrationObservation],
    n_bins: usize,
) -> IntelligenceResult<Vec<CalibrationBin>> {
    validate_bin_count(n_bins)?;
    validate_observations(observations)?;
    let width = n_bins as f64;
    let mut bins: Vec<CalibrationBin> = (0..n_bins)
        .map(|index| CalibrationBin {
            index,
            low: index as f64 / width,
            high: (index + 1) as f64 / width,
            count: 0,
            mean_confidence: None,
            accuracy: None,
        })
        .collect();
    let mut sums = vec![(0.0_f64, 0_usize); n_bins];
    for observation in observations {
        let index = bin_index(observation.confidence, n_bins);
        bins[index].count += 1;
        let entry = &mut sums[index];
        entry.0 += observation.confidence;
        if observation.correct {
            entry.1 += 1;
        }
    }
    for (index, (confidence_sum, correct)) in sums.iter().enumerate() {
        let count = bins[index].count;
        if count > 0 {
            bins[index].mean_confidence = Some(confidence_sum / count as f64);
            bins[index].accuracy = Some(*correct as f64 / count as f64);
        }
    }
    Ok(bins)
}

/// Expected calibration error of the observations.
///
/// Equal-width bins, weighted by bin count over the non-empty bins:
/// `sum_b (count_b / N) * |accuracy_b - mean_confidence_b|`. Empty input is
/// `0.0`; a zero bin count or a malformed observation is a typed error.
pub fn expected_calibration_error(
    observations: &[CalibrationObservation],
    n_bins: usize,
) -> IntelligenceResult<f64> {
    Ok(calibration_report(observations, n_bins)?.ece)
}

/// Bins, sample count and ECE in one value.
pub fn calibration_report(
    observations: &[CalibrationObservation],
    n_bins: usize,
) -> IntelligenceResult<CalibrationReport> {
    let bins = reliability_bins(observations, n_bins)?;
    let sample_count = observations.len();
    let mut ece = 0.0_f64;
    if sample_count > 0 {
        for bin in &bins {
            if let Some(gap) = bin.gap() {
                ece += (bin.count as f64 / sample_count as f64) * gap;
            }
        }
    }
    Ok(CalibrationReport {
        n_bins,
        sample_count,
        bins,
        ece,
    })
}

/// Histogram-binning calibration of one raw confidence.
///
/// The raw confidence picks its equal-width bin; when that bin carries
/// observations the calibrated confidence is the bin's empirical accuracy,
/// otherwise the raw value is returned unchanged (neutral fallback: no evidence
/// means no correction). The result is always within `[0.0, 1.0]`.
pub fn calibrate_confidence(
    raw: f64,
    observations: &[CalibrationObservation],
    n_bins: usize,
) -> IntelligenceResult<f64> {
    validate_bin_count(n_bins)?;
    if !raw.is_finite() || !(0.0..=1.0).contains(&raw) {
        return Err(IntelligenceError::InvalidValue {
            name: "confidence",
            value: raw,
            reason: "confidence must be finite and within [0, 1]",
        });
    }
    let bins = reliability_bins(observations, n_bins)?;
    let index = bin_index(raw, n_bins);
    let calibrated = bins[index].accuracy.unwrap_or(raw);
    Ok(calibrated.clamp(0.0, 1.0))
}
