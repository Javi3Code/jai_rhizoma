//! Vector math contract: validated dimensions, deterministic scores and the
//! documented zero-norm rule.

use rhizoma_vector::{VectorError, cosine_similarity, dot, l2, norm, validate_vector};

fn error_of<T>(result: Result<T, VectorError>) -> VectorError {
    match result {
        Ok(_) => panic!("expected a failure, got Ok"),
        Err(error) => error,
    }
}

#[test]
fn dot_norm_and_l2_match_known_values() {
    assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, -5.0, 6.0]).unwrap(), 12.0);
    assert_eq!(norm(&[3.0, 4.0]), 5.0);
    assert_eq!(norm(&[0.0, 0.0]), 0.0);
    assert_eq!(norm(&[]), 0.0);
    assert_eq!(l2(&[1.0, 2.0], &[4.0, 6.0]).unwrap(), 5.0);
    assert_eq!(l2(&[1.0, 2.0], &[1.0, 2.0]).unwrap(), 0.0);
}

#[test]
fn cosine_similarity_matches_known_values() {
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[2.0, 0.0]).unwrap(), 1.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 5.0]).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[-3.0, 0.0]).unwrap(), -1.0);
    let parallel = cosine_similarity(&[1.0, 2.0], &[2.0, 4.0]).unwrap();
    assert!(
        (parallel - 1.0).abs() < 1e-6,
        "parallel cosine was {parallel}"
    );
    let diagonal = cosine_similarity(&[1.0, 1.0], &[1.0, 0.0]).unwrap();
    assert!(
        (diagonal - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6,
        "diagonal cosine was {diagonal}"
    );
    assert!(
        cosine_similarity(&[1.0, 2.0], &[3.0, 4.0]).unwrap() <= 1.0,
        "cosine must stay bounded by one"
    );
}

#[test]
fn zero_norm_cosine_is_zero_not_nan() {
    let score = cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]).unwrap();
    assert_eq!(score, 0.0);
    assert!(score.is_finite());
    let reverse = cosine_similarity(&[1.0, 2.0], &[0.0, 0.0]).unwrap();
    assert_eq!(reverse, 0.0);
    assert!(reverse.is_finite());
}

#[test]
fn dimension_mismatch_is_refused_with_the_exact_bounds() {
    let error = error_of(dot(&[1.0], &[1.0, 2.0]));
    assert!(
        matches!(
            error,
            VectorError::DimensionMismatch {
                expected: 1,
                found: 2
            }
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(error.to_string(), "dimension mismatch: expected 1, found 2");

    let error = error_of(l2(&[1.0, 2.0, 3.0], &[1.0]));
    assert!(matches!(
        error,
        VectorError::DimensionMismatch {
            expected: 3,
            found: 1
        }
    ));

    let error = error_of(cosine_similarity(&[1.0, 2.0], &[1.0]));
    assert!(matches!(
        error,
        VectorError::DimensionMismatch {
            expected: 2,
            found: 1
        }
    ));
}

#[test]
fn empty_vectors_are_refused_by_paired_math() {
    for error in [
        error_of(dot(&[], &[])),
        error_of(l2(&[], &[])),
        error_of(cosine_similarity(&[], &[])),
    ] {
        assert!(
            matches!(error, VectorError::ZeroDimension),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            error.to_string(),
            "vector dimension must be greater than zero"
        );
    }
}

#[test]
fn non_finite_components_are_refused_with_the_offending_index() {
    let error = error_of(dot(&[1.0, f32::NAN], &[1.0, 1.0]));
    assert!(
        matches!(
            error,
            VectorError::NonFinite { index: 1, value } if value.is_nan()
        ),
        "unexpected error: {error:?}"
    );

    let error = error_of(cosine_similarity(&[f32::INFINITY, 1.0], &[1.0, 1.0]));
    assert!(
        matches!(
            error,
            VectorError::NonFinite { index: 0, value } if value.is_infinite()
        ),
        "unexpected error: {error:?}"
    );

    let error = error_of(validate_vector(&[1.0, f32::NEG_INFINITY]));
    assert!(matches!(
        error,
        VectorError::NonFinite { index: 1, value } if value.is_infinite()
    ));

    validate_vector(&[0.0, -1.0, 2.5]).expect("finite non-empty vectors validate");
}

#[test]
fn vector_errors_are_clone_and_partial_eq() {
    let error = VectorError::DimensionMismatch {
        expected: 2,
        found: 3,
    };
    assert_eq!(error.clone(), error);
}
