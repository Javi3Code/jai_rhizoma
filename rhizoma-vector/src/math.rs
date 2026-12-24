//! Vector math on validated dimensions.
//!
//! Every paired operation refuses empty vectors ([`VectorError::ZeroDimension`]),
//! non-finite components ([`VectorError::NonFinite`]) and mismatched lengths
//! ([`VectorError::DimensionMismatch`]). Accumulation happens in `f64` and the
//! result is narrowed once, so scores are reproducible across runs.

use crate::error::{VectorError, VectorResult};

/// Validates that a vector is non-empty and carries only finite components.
pub fn validate_vector(vector: &[f32]) -> VectorResult<()> {
    if vector.is_empty() {
        return Err(VectorError::ZeroDimension);
    }
    for (index, value) in vector.iter().enumerate() {
        if !value.is_finite() {
            return Err(VectorError::NonFinite {
                index,
                value: *value,
            });
        }
    }
    Ok(())
}

fn validate_pair(a: &[f32], b: &[f32]) -> VectorResult<()> {
    validate_vector(a)?;
    validate_vector(b)?;
    if a.len() != b.len() {
        return Err(VectorError::DimensionMismatch {
            expected: a.len(),
            found: b.len(),
        });
    }
    Ok(())
}

/// Dot product of two same-dimension vectors.
pub fn dot(a: &[f32], b: &[f32]) -> VectorResult<f32> {
    validate_pair(a, b)?;
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    Ok(sum as f32)
}

/// Euclidean norm of a vector; the empty vector has norm `0.0`.
pub fn norm(vector: &[f32]) -> f32 {
    let sum: f64 = vector
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum();
    sum.sqrt() as f32
}

/// Euclidean distance between two same-dimension vectors.
pub fn l2(a: &[f32], b: &[f32]) -> VectorResult<f32> {
    validate_pair(a, b)?;
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let delta = f64::from(*x) - f64::from(*y);
            delta * delta
        })
        .sum();
    Ok(sum.sqrt() as f32)
}

/// Cosine similarity in `[-1, 1]`; a zero-norm operand yields `0.0` (never NaN).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> VectorResult<f32> {
    validate_pair(a, b)?;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        let x = f64::from(*x);
        let y = f64::from(*y);
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return Ok(0.0);
    }
    let denominator = norm_a.sqrt() * norm_b.sqrt();
    if denominator == 0.0 {
        return Ok(0.0);
    }
    Ok(((dot / denominator) as f32).clamp(-1.0, 1.0))
}
