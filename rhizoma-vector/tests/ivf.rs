//! Opt-in IVF approximate index contract (ADR-007: sidecar, fingerprint-validated,
//! opt-in): deterministic seeded centroids, `nprobe` cell scan, exactness at
//! `nprobe >= n_cells` and a versioned serializable snapshot.

use rhizoma_domain::MemoryId;
use rhizoma_vector::{
    IvfConfig, IvfIndex, ScoredId, VectorEntry, VectorError, cosine_similarity, exact_scan,
};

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

fn fixture_query(dimension: usize) -> Vec<f32> {
    (0..dimension)
        .map(|index| ((index as f32) - 3.5) / 4.0 + 0.125)
        .collect()
}

fn assert_same_bits(actual: &[ScoredId], expected: &[ScoredId]) {
    assert_eq!(actual.len(), expected.len(), "result count differs");
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.id, e.id, "ids differ at the same rank");
        assert_eq!(
            a.score.to_bits(),
            e.score.to_bits(),
            "score bits differ for {}: {} vs {}",
            a.id,
            a.score,
            e.score
        );
    }
}

fn config(n_cells: usize, seed: u64) -> IvfConfig {
    IvfConfig {
        n_cells,
        seed,
        iterations: 16,
    }
}

#[test]
fn full_probe_reproduces_exact_scan_scores_byte_for_byte() {
    let pool = synthetic_pool(64, 8);
    let query = fixture_query(8);
    let index = IvfIndex::build(&pool, config(4, 7)).expect("builds");
    assert_eq!(index.n_cells(), 4);
    assert_eq!(index.dimension(), 8);
    assert_eq!(index.len(), 64);
    assert!(!index.is_empty());

    for top_k in [0usize, 1, 5, 10, 64, 100] {
        let exact = exact_scan(&query, &pool, top_k).expect("exact scan succeeds");
        for nprobe in [index.n_cells(), index.n_cells() + 1, index.n_cells() + 7] {
            let approx = index
                .search(&query, nprobe, top_k)
                .expect("search succeeds");
            assert_same_bits(&approx, &exact);
        }
    }
}

#[test]
fn ivf_build_and_search_are_deterministic_for_a_seed() {
    let pool = synthetic_pool(48, 6);
    let query = fixture_query(6);
    let first = IvfIndex::build(&pool, config(5, 42)).expect("builds");
    let second = IvfIndex::build(&pool, config(5, 42)).expect("builds");
    assert_eq!(
        first.encode().expect("encodes"),
        second.encode().expect("encodes")
    );
    let first_hits = first.search(&query, 2, 7).expect("search succeeds");
    let second_hits = second.search(&query, 2, 7).expect("search succeeds");
    assert_same_bits(&first_hits, &second_hits);

    let other_seed = IvfIndex::build(&pool, config(5, 43)).expect("builds");
    let exact = exact_scan(&query, &pool, 7).expect("exact scan succeeds");
    let other_hits = other_seed
        .search(&query, other_seed.n_cells(), 7)
        .expect("search succeeds");
    assert_same_bits(&other_hits, &exact);
}

#[test]
fn partial_probe_scans_a_bounded_set_of_cells_and_keeps_the_ranking_valid() {
    let pool = synthetic_pool(64, 8);
    let query = fixture_query(8);
    let index = IvfIndex::build(&pool, config(8, 11)).expect("builds");

    let hits = index.search(&query, 1, 5).expect("search succeeds");
    assert!(hits.len() <= 5);
    assert!(
        !hits.is_empty(),
        "a one-cell probe must still find candidates"
    );
    let mut seen = std::collections::BTreeSet::new();
    for hit in &hits {
        assert!(seen.insert(hit.id.clone()), "duplicate id {}", hit.id);
        let entry = pool
            .iter()
            .find(|entry| entry.id == hit.id)
            .expect("hit belongs to the pool");
        let expected = cosine_similarity(&query, &entry.vector).expect("same dimension");
        assert_eq!(hit.score.to_bits(), expected.to_bits());
    }
    for window in hits.windows(2) {
        let [a, b] = window else {
            unreachable!("windows of two always yield a pair")
        };
        assert!(
            a.score > b.score || (a.score == b.score && a.id < b.id),
            "ranking violates score-descending/id-ascending: {a:?} before {b:?}"
        );
    }
    assert!(
        hits.len() < pool.len(),
        "one probe cannot reach every entry"
    );

    assert!(
        index
            .search(&query, 0, 5)
            .expect("zero probe succeeds")
            .is_empty()
    );
    assert!(
        index
            .search(&query, 2, 0)
            .expect("zero top_k succeeds")
            .is_empty()
    );
}

#[test]
fn ivf_clamps_effective_cells_when_the_pool_is_smaller_than_n_cells() {
    let pool = synthetic_pool(2, 3);
    let query = fixture_query(3);
    let index = IvfIndex::build(&pool, config(8, 1)).expect("builds");
    assert_eq!(index.n_cells(), 2);
    let approx = index
        .search(&query, index.n_cells(), 2)
        .expect("search succeeds");
    let exact = exact_scan(&query, &pool, 2).expect("exact scan succeeds");
    assert_same_bits(&approx, &exact);
}

#[test]
fn ivf_build_refuses_invalid_pools_and_configs() {
    let error = error_of(IvfIndex::build(&[], config(4, 1)));
    assert!(
        matches!(error, VectorError::InvalidInput(_)),
        "unexpected error: {error:?}"
    );

    let pool = synthetic_pool(4, 3);
    let error = error_of(IvfIndex::build(&pool, config(0, 1)));
    assert!(
        matches!(error, VectorError::InvalidInput(_)),
        "unexpected error: {error:?}"
    );

    let mixed = vec![entry("a", vec![1.0, 2.0]), entry("b", vec![1.0, 2.0, 3.0])];
    let error = error_of(IvfIndex::build(&mixed, config(2, 1)));
    assert!(
        matches!(
            error,
            VectorError::DimensionMismatch {
                expected: 2,
                found: 3
            }
        ),
        "unexpected error: {error:?}"
    );

    let duplicates = vec![entry("a", vec![1.0, 0.0]), entry("a", vec![0.0, 1.0])];
    let error = error_of(IvfIndex::build(&duplicates, config(2, 1)));
    assert!(
        matches!(error, VectorError::InvalidInput(_)),
        "unexpected error: {error:?}"
    );

    let empty = vec![VectorEntry {
        id: id("empty"),
        vector: Vec::new(),
    }];
    let error = error_of(IvfIndex::build(&empty, config(1, 1)));
    assert!(matches!(error, VectorError::ZeroDimension));

    let non_finite = vec![VectorEntry {
        id: id("nan"),
        vector: vec![1.0, f32::NAN],
    }];
    let error = error_of(IvfIndex::build(&non_finite, config(1, 1)));
    assert!(matches!(error, VectorError::NonFinite { index: 1, .. }));
}

#[test]
fn ivf_search_refuses_queries_of_the_wrong_shape() {
    let pool = synthetic_pool(8, 4);
    let index = IvfIndex::build(&pool, config(2, 5)).expect("builds");

    let error = error_of(index.search(&[1.0, 2.0], 2, 3));
    assert!(
        matches!(
            error,
            VectorError::DimensionMismatch {
                expected: 4,
                found: 2
            }
        ),
        "unexpected error: {error:?}"
    );

    let error = error_of(index.search(&[], 2, 3));
    assert!(matches!(error, VectorError::ZeroDimension));

    let error = error_of(index.search(&[1.0, f32::NAN, 0.0, 0.0], 2, 3));
    assert!(matches!(error, VectorError::NonFinite { index: 1, .. }));
}

#[test]
fn snapshot_roundtrip_preserves_structure_and_search_results() {
    let pool = synthetic_pool(40, 6);
    let query = fixture_query(6);
    let index = IvfIndex::build(&pool, config(4, 9)).expect("builds");
    let bytes = index.encode().expect("encodes");
    let decoded = IvfIndex::decode(&bytes).expect("decodes");

    assert_eq!(decoded.n_cells(), index.n_cells());
    assert_eq!(decoded.dimension(), index.dimension());
    assert_eq!(decoded.len(), index.len());
    assert_eq!(decoded.config(), index.config());
    assert_eq!(decoded.encode().expect("re-encodes"), bytes);

    for nprobe in [1usize, 2, 4] {
        let original = index.search(&query, nprobe, 6).expect("search succeeds");
        let restored = decoded.search(&query, nprobe, 6).expect("search succeeds");
        assert_same_bits(&restored, &original);
    }
}

#[test]
fn snapshot_with_unknown_version_is_refused_loudly() {
    let pool = synthetic_pool(8, 3);
    let index = IvfIndex::build(&pool, config(2, 1)).expect("builds");
    let mut bytes = index.encode().expect("encodes");
    bytes[4..8].copy_from_slice(&99u32.to_le_bytes());

    let error = error_of(IvfIndex::decode(&bytes));
    assert!(
        matches!(
            error,
            VectorError::UnsupportedVersion {
                kind: "ivf snapshot",
                found: 99
            }
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(error.to_string(), "unsupported ivf snapshot version: 99");
}

#[test]
fn corrupt_snapshots_are_refused_without_panicking() {
    let pool = synthetic_pool(8, 3);
    let index = IvfIndex::build(&pool, config(2, 1)).expect("builds");
    let valid = index.encode().expect("encodes");

    let mut flipped = valid.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0xFF;
    let error = error_of(IvfIndex::decode(&flipped));
    assert!(
        matches!(
            error,
            VectorError::Corrupt {
                kind: "ivf snapshot",
                ..
            }
        ),
        "unexpected error: {error:?}"
    );

    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    let error = error_of(IvfIndex::decode(&bad_magic));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "ivf snapshot",
            ..
        }
    ));

    let error = error_of(IvfIndex::decode(&valid[..6]));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "ivf snapshot",
            ..
        }
    ));

    let error = error_of(IvfIndex::decode(&[]));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "ivf snapshot",
            ..
        }
    ));
}
