//! Exact cosine scan contract: exhaustive parity, bounded top-k selection and
//! deterministic tie-breaking by id (ADR-007: exact scan is the default).

use rhizoma_domain::MemoryId;
use rhizoma_vector::{ScoredId, VectorEntry, VectorError, cosine_similarity, exact_scan};

fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("literal id is valid")
}

fn entry(raw: &str, vector: Vec<f32>) -> VectorEntry {
    VectorEntry::new(id(raw), vector).expect("fixture entry is valid")
}

fn error_of<T>(result: Result<T, VectorError>) -> VectorError {
    match result {
        Ok(_) => panic!("expected a failure, got Ok"),
        Err(error) => error,
    }
}

/// Naive exhaustive reference: score every entry, sort by score descending and
/// id ascending, truncate to `top_k`.
fn exhaustive(query: &[f32], pool: &[VectorEntry], top_k: usize) -> Vec<(MemoryId, f32)> {
    let mut scored: Vec<(MemoryId, f32)> = pool
        .iter()
        .map(|entry| {
            (
                entry.id.clone(),
                cosine_similarity(query, &entry.vector).expect("fixture dimensions match"),
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

fn assert_same_results(actual: &[ScoredId], expected: &[(MemoryId, f32)]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "result count differs: {actual:?} vs {expected:?}"
    );
    for (actual, (expected_id, expected_score)) in actual.iter().zip(expected) {
        assert_eq!(&actual.id, expected_id, "ids differ at the same rank");
        assert_eq!(
            actual.score.to_bits(),
            expected_score.to_bits(),
            "score bits differ for {}: {} vs {}",
            actual.id,
            actual.score,
            expected_score
        );
    }
}

fn synthetic_vector(seed: usize, dimension: usize) -> Vec<f32> {
    let mut state = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..dimension)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let z = z ^ (z >> 31);
            let unit = (z >> 11) as f64 / (1u64 << 53) as f64;
            let value = (unit * 2.0 - 1.0) as f32;
            if value == 0.0 { 0.25 } else { value }
        })
        .collect()
}

fn synthetic_pool(count: usize, dimension: usize) -> Vec<VectorEntry> {
    (0..count)
        .map(|index| {
            entry(
                &format!("vec-{index:04}"),
                synthetic_vector(index, dimension),
            )
        })
        .collect()
}

#[test]
fn exact_scan_matches_exhaustive_reference_across_top_k_values() {
    let pool = synthetic_pool(12, 5);
    let query = synthetic_vector(99, 5);
    for top_k in [0usize, 1, 2, 3, 7, 12, 50] {
        let actual = exact_scan(&query, &pool, top_k).expect("scan succeeds");
        let expected = exhaustive(&query, &pool, top_k);
        assert_same_results(&actual, &expected);
    }
}

#[test]
fn exact_scan_is_bounded_to_the_requested_top_k() {
    let pool = synthetic_pool(100, 3);
    let query = synthetic_vector(500, 3);
    let actual = exact_scan(&query, &pool, 10).expect("scan succeeds");
    assert_eq!(actual.len(), 10);
    assert_same_results(&actual, &exhaustive(&query, &pool, 10));
    for window in actual.windows(2) {
        let [a, b] = window else {
            unreachable!("windows of two always yield a pair")
        };
        assert!(
            a.score > b.score || (a.score == b.score && a.id < b.id),
            "ranking violates score-descending/id-ascending: {a:?} before {b:?}"
        );
    }
}

#[test]
fn exact_scan_handles_empty_pool_and_oversized_top_k() {
    let query = vec![1.0, 0.0];
    let empty: Vec<VectorEntry> = Vec::new();
    assert!(
        exact_scan(&query, &empty, 5)
            .expect("scan of empty pool succeeds")
            .is_empty()
    );

    let pool = vec![
        entry("a", vec![1.0, 0.0]),
        entry("b", vec![0.0, 1.0]),
        entry("c", vec![-1.0, 0.0]),
    ];
    let actual = exact_scan(&query, &pool, usize::MAX).expect("scan succeeds");
    assert_eq!(actual.len(), 3);
    assert_same_results(&actual, &exhaustive(&query, &pool, usize::MAX));
}

#[test]
fn exact_scan_breaks_ties_by_id_ascending() {
    let query = vec![1.0, 0.0];
    let pool = vec![
        entry("c", vec![1.0, 0.0]),
        entry("a", vec![1.0, 0.0]),
        entry("b", vec![1.0, 0.0]),
    ];
    let top_two = exact_scan(&query, &pool, 2).expect("scan succeeds");
    let ids: Vec<&str> = top_two.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b"]);
    for hit in &top_two {
        assert_eq!(hit.score.to_bits(), 1.0f32.to_bits());
    }

    let all = exact_scan(&query, &pool, 3).expect("scan succeeds");
    let ids: Vec<&str> = all.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b", "c"]);
}

#[test]
fn exact_scan_result_is_independent_of_pool_permutation() {
    let pool = synthetic_pool(15, 4);
    let query = synthetic_vector(700, 4);
    let reversed: Vec<VectorEntry> = pool.iter().rev().cloned().collect();
    let forward = exact_scan(&query, &pool, 6).expect("scan succeeds");
    let backward = exact_scan(&query, &reversed, 6).expect("scan succeeds");
    assert_eq!(forward.len(), backward.len());
    for (a, b) in forward.iter().zip(&backward) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
    }
}

#[test]
fn exact_scan_refuses_dimension_mismatch_and_invalid_vectors() {
    let query = vec![1.0, 2.0, 3.0];
    let pool = vec![entry("a", vec![1.0, 2.0])];
    let error = error_of(exact_scan(&query, &pool, 5));
    assert!(
        matches!(
            error,
            VectorError::DimensionMismatch {
                expected: 3,
                found: 2
            }
        ),
        "unexpected error: {error:?}"
    );

    let error = error_of(exact_scan(&[], &pool, 5));
    assert!(matches!(error, VectorError::ZeroDimension));

    let malformed = vec![VectorEntry {
        id: id("empty"),
        vector: Vec::new(),
    }];
    let error = error_of(exact_scan(&query, &malformed, 1));
    assert!(matches!(error, VectorError::ZeroDimension));

    let non_finite = vec![VectorEntry {
        id: id("nan"),
        vector: vec![1.0, f32::NAN, 0.0],
    }];
    let error = error_of(exact_scan(&query, &non_finite, 1));
    assert!(
        matches!(error, VectorError::NonFinite { index: 1, value } if value.is_nan()),
        "unexpected error: {error:?}"
    );

    let error = error_of(exact_scan(
        &[1.0, f32::NAN],
        &[entry("a", vec![1.0, 1.0])],
        1,
    ));
    assert!(matches!(error, VectorError::NonFinite { index: 1, .. }));
}

#[test]
fn vector_entry_constructor_validates_its_vector() {
    let error = VectorEntry::new(id("a"), Vec::new()).expect_err("empty vector is refused");
    assert!(matches!(error, VectorError::ZeroDimension));

    let error = VectorEntry::new(id("a"), vec![1.0, f32::INFINITY])
        .expect_err("non-finite vector is refused");
    assert!(matches!(
        error,
        VectorError::NonFinite { index: 1, value } if value.is_infinite()
    ));

    let entry = VectorEntry::new(id("a"), vec![1.0, -2.0]).expect("valid entry");
    assert_eq!(entry.id.as_str(), "a");
    assert_eq!(entry.vector, vec![1.0, -2.0]);
}
