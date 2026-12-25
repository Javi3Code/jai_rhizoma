//! Opt-in quantisation and binary packing helpers (ADR-007: q8/int8 with
//! per-row markers, opt-in).
//!
//! Each vector carries its own `scale = max_abs / 127.0`; every reconstructed
//! component is bounded by `scale / 2`, so the maximum component error is
//! `max_abs / 254.0`.

use serde::{Deserialize, Serialize};

use crate::error::{VectorError, VectorResult};
use crate::math::validate_vector;

/// Largest magnitude representable by the int8 code range.
const INT8_MAX: f32 = 127.0;

/// Symmetric int8 quantisation of one vector with its own scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedVector {
    /// Per-vector scale (`max_abs / 127.0`, or `0.0` for the zero vector).
    pub scale: f32,
    /// Quantised codes in `[-127, 127]`.
    pub codes: Vec<i8>,
}

impl QuantizedVector {
    /// Number of quantised components.
    pub fn dimension(&self) -> usize {
        self.codes.len()
    }

    /// Upper bound on the absolute per-component reconstruction error.
    pub fn error_bound(&self) -> f32 {
        self.scale * 0.5
    }
}

/// Quantises a finite, non-empty vector to int8 codes with a per-vector scale.
pub fn quantize_int8(vector: &[f32]) -> VectorResult<QuantizedVector> {
    validate_vector(vector)?;
    let max_abs = vector
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()));
    if max_abs == 0.0 {
        return Ok(QuantizedVector {
            scale: 0.0,
            codes: vec![0; vector.len()],
        });
    }
    let scale = max_abs / INT8_MAX;
    let codes = vector
        .iter()
        .map(|value| ((value / scale).round().clamp(-INT8_MAX, INT8_MAX)) as i8)
        .collect();
    Ok(QuantizedVector { scale, codes })
}

/// Reconstructs a vector from its int8 codes and per-vector scale.
pub fn dequantize(quantized: &QuantizedVector) -> Vec<f32> {
    if quantized.scale == 0.0 {
        return vec![0.0; quantized.codes.len()];
    }
    quantized
        .codes
        .iter()
        .map(|code| f32::from(*code) * quantized.scale)
        .collect()
}

/// Packs the sign bits of a vector into bytes: bit `i` is set when
/// `vector[i] > 0.0` (zero counts as negative).
pub fn pack_sign_bits(vector: &[f32]) -> VectorResult<Vec<u8>> {
    validate_vector(vector)?;
    let mut bits = vec![0u8; vector.len().div_ceil(8)];
    for (index, value) in vector.iter().enumerate() {
        if *value > 0.0 {
            bits[index / 8] |= 1 << (index % 8);
        }
    }
    Ok(bits)
}

/// Unpacks the first `dimension` sign bits from a packed byte slice.
pub fn unpack_sign_bits(bits: &[u8], dimension: usize) -> VectorResult<Vec<bool>> {
    if dimension == 0 {
        return Err(VectorError::ZeroDimension);
    }
    let required = dimension.div_ceil(8);
    if bits.len() != required {
        return Err(VectorError::InvalidInput(format!(
            "expected {required} packed bytes for {dimension} bits, found {}",
            bits.len()
        )));
    }
    Ok((0..dimension)
        .map(|index| (bits[index / 8] >> (index % 8)) & 1 == 1)
        .collect())
}

/// Hamming distance between two equally long packed bit vectors.
pub fn hamming_distance(a: &[u8], b: &[u8]) -> VectorResult<u32> {
    if a.len() != b.len() {
        return Err(VectorError::InvalidInput(format!(
            "hamming distance requires equal byte lengths, found {} and {}",
            a.len(),
            b.len()
        )));
    }
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| u32::from(x ^ y).count_ones())
        .sum())
}
