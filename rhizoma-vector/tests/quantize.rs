//! Quantisation contract: per-vector int8 scale, bounded reconstruction error
//! and binary packing helpers (ADR-007: q8/int8 opt-in quantisation).

use proptest::prelude::*;
use rhizoma_vector::{
    VectorError, dequantize, hamming_distance, pack_sign_bits, quantize_int8, unpack_sign_bits,
};

fn error_of<T>(result: Result<T, VectorError>) -> VectorError {
    match result {
        Ok(_) => panic!("expected a failure, got Ok"),
        Err(error) => error,
    }
}

#[test]
fn quantize_int8_keeps_the_error_within_the_per_component_bound() {
    let vector = vec![0.01, -0.02, 1.5, -3.25, 0.5, 2.0, -0.001, 0.75];
    let quantized = quantize_int8(&vector).expect("finite vector quantizes");
    assert_eq!(quantized.codes.len(), vector.len());

    let max_abs = vector.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
    let expected_scale = max_abs / 127.0;
    assert!(
        (quantized.scale - expected_scale).abs() <= f32::EPSILON * expected_scale.max(1.0),
        "scale {} does not match max_abs/127 = {}",
        quantized.scale,
        expected_scale
    );
    assert_eq!(quantized.error_bound(), quantized.scale * 0.5);

    let restored = dequantize(&quantized);
    assert_eq!(restored.len(), vector.len());
    for (original, restored) in vector.iter().zip(&restored) {
        let error = (original - restored).abs();
        assert!(
            error <= quantized.error_bound() + 1e-5,
            "component error {error} exceeds bound {}",
            quantized.error_bound()
        );
    }
    let max_error = vector
        .iter()
        .zip(&restored)
        .map(|(original, restored)| (original - restored).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_error <= max_abs / 254.0 + 1e-5,
        "max error {max_error} exceeds max_abs/254 = {}",
        max_abs / 254.0
    );
}

#[test]
fn quantize_int8_clamps_the_extremes_and_stays_faithful() {
    let quantized = quantize_int8(&[1.0, -1.0, 0.0]).expect("quantizes");
    assert_eq!(quantized.codes, vec![127, -127, 0]);
    let restored = dequantize(&quantized);
    assert!((restored[0] - 1.0).abs() < 1e-6);
    assert!((restored[1] + 1.0).abs() < 1e-6);
    assert!((restored[2] - 0.0).abs() < 1e-6);

    let wide = quantize_int8(&[1000.0, -0.4]).expect("quantizes");
    assert_eq!(wide.codes.len(), 2);
    let restored = dequantize(&wide);
    assert!(
        (restored[1] - (-0.4)).abs() <= wide.error_bound() + 1e-4,
        "small component in a wide-range vector is not lost"
    );
}

#[test]
fn quantize_zero_vector_yields_zero_scale_and_codes() {
    let quantized = quantize_int8(&[0.0, 0.0, 0.0]).expect("quantizes");
    assert_eq!(quantized.scale, 0.0);
    assert_eq!(quantized.codes, vec![0, 0, 0]);
    assert_eq!(quantized.error_bound(), 0.0);
    assert_eq!(dequantize(&quantized), vec![0.0, 0.0, 0.0]);
}

#[test]
fn quantize_refuses_empty_and_non_finite_vectors() {
    let error = error_of(quantize_int8(&[]));
    assert!(matches!(error, VectorError::ZeroDimension));

    let error = error_of(quantize_int8(&[1.0, f32::NAN]));
    assert!(
        matches!(error, VectorError::NonFinite { index: 1, value } if value.is_nan()),
        "unexpected error: {error:?}"
    );

    let error = error_of(quantize_int8(&[f32::INFINITY]));
    assert!(matches!(error, VectorError::NonFinite { index: 0, .. }));
}

#[test]
fn sign_bit_packing_sets_and_reads_the_documented_bits() {
    let vector = vec![1.0, -1.0, 0.0, 2.0, -3.0, 0.5, -0.5, 0.1, 9.0];
    let packed = pack_sign_bits(&vector).expect("packs");
    assert_eq!(packed, vec![0xA9, 0x01]);
    let unpacked = unpack_sign_bits(&packed, vector.len()).expect("unpacks");
    assert_eq!(
        unpacked,
        vec![true, false, false, true, false, true, false, true, true]
    );
    assert_eq!(hamming_distance(&packed, &[0, 0]).expect("same length"), 5);
    assert_eq!(
        hamming_distance(&packed, &packed).expect("same length"),
        0
    );
    assert_eq!(hamming_distance(&[0], &[0xFF]).expect("same length"), 8);
}

#[test]
fn sign_bit_packing_refuses_invalid_inputs() {
    let error = error_of(pack_sign_bits(&[]));
    assert!(matches!(error, VectorError::ZeroDimension));

    let error = error_of(pack_sign_bits(&[1.0, f32::NAN]));
    assert!(matches!(error, VectorError::NonFinite { index: 1, .. }));

    assert!(
        pack_sign_bits(&[1.0; 8])
            .expect("packs exactly one byte")
            .len()
            == 1
    );

    let error = error_of(unpack_sign_bits(&[0xA9], 9));
    assert!(
        matches!(error, VectorError::InvalidInput(_)),
        "unexpected error: {error:?}"
    );

    let error = error_of(unpack_sign_bits(&[0xA9, 0x01], 0));
    assert!(matches!(error, VectorError::ZeroDimension));

    let error = error_of(hamming_distance(&[0x01], &[0x01, 0x02]));
    assert!(
        matches!(error, VectorError::InvalidInput(_)),
        "unexpected error: {error:?}"
    );
}

proptest! {
    #[test]
    fn int8_quantization_stays_within_the_per_component_bound(
        vector in prop::collection::vec(-64.0f32..64.0, 1..=32),
    ) {
        let quantized = quantize_int8(&vector).expect("finite vector quantizes");
        let restored = dequantize(&quantized);
        prop_assert_eq!(restored.len(), vector.len());
        let max_abs = vector.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
        let tolerance = quantized.scale * 0.5 + 1e-4 * max_abs.max(1.0);
        for (original, restored) in vector.iter().zip(&restored) {
            prop_assert!((original - restored).abs() <= tolerance);
        }
    }

    #[test]
    fn sign_bit_packing_roundtrips(signs in prop::collection::vec(any::<bool>(), 1..=40)) {
        let vector: Vec<f32> = signs.iter().map(|&sign| if sign { 1.0 } else { -1.0 }).collect();
        let packed = pack_sign_bits(&vector).expect("packs");
        prop_assert_eq!(packed.len(), signs.len().div_ceil(8));
        let unpacked = unpack_sign_bits(&packed, signs.len()).expect("unpacks");
        prop_assert_eq!(unpacked, signs);
    }

    #[test]
    fn hamming_distance_matches_differing_bits(
        pairs in prop::collection::vec((any::<u8>(), any::<u8>()), 1..=32),
    ) {
        let left: Vec<u8> = pairs.iter().map(|(left, _)| *left).collect();
        let right: Vec<u8> = pairs.iter().map(|(_, right)| *right).collect();
        let expected: u32 = pairs
            .iter()
            .map(|(left, right)| u32::from(left ^ right).count_ones())
            .sum();
        prop_assert_eq!(hamming_distance(&left, &right).expect("same length"), expected);
    }
}
