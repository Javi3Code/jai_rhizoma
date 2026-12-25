//! Property-based evidence for score-ordering determinism and IVF exactness
//! (S4: property-based testing; ADR-007: exact scan is the default).

use std::cmp::Ordering;

use proptest::prelude::*;
use rhizoma_domain::MemoryId;
use rhizoma_vector::{IvfConfig, IvfIndex, ScoredId, VectorEntry, cosine_similarity, exact_scan};

fn component() -> impl Strategy<Value = f32> {
    prop::sample::select(vec![-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
}

fn entry(raw: &str, vector: Vec<f32>) -> VectorEntry {
    VectorEntry::new(MemoryId::new(raw).expect("generated id is valid"), vector)
        .expect("generated entry is valid")
}

fn exhaustive(query: &[f32], pool: &[VectorEntry], top_k: usize) -> Vec<(MemoryId, f32)> {
    let mut scored: Vec<(MemoryId, f32)> = pool
        .iter()
        .map(|entry| {
            (
                entry.id.clone(),
                cosine_similarity(query, &entry.vector).expect("same dimension"),
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

fn assert_ordering(hits: &[ScoredId]) {
    for window in hits.windows(2) {
        let [a, b] = window else {
            unreachable!("windows of two always yield a pair")
        };
        match a.score.total_cmp(&b.score) {
            Ordering::Greater => {}
            Ordering::Equal => assert!(
                a.id < b.id,
                "equal scores must break ties by id ascending: {a:?} before {b:?}"
            ),
            Ordering::Less => panic!("scores must be non-increasing: {a:?} before {b:?}"),
        }
    }
}

fn scan_case() -> impl Strategy<Value = (Vec<f32>, Vec<VectorEntry>, usize)> {
    (1usize..=4, 1usize..=12, 0usize..=6).prop_flat_map(|(dimension, count, top_k)| {
        (
            prop::collection::vec(component(), dimension..=dimension),
            prop::collection::vec(
                prop::collection::vec(component(), dimension..=dimension),
                count..=count,
            ),
        )
            .prop_map(move |(query, vectors)| {
                let pool: Vec<VectorEntry> = vectors
                    .into_iter()
                    .enumerate()
                    .map(|(index, vector)| entry(&format!("v-{index:02}"), vector))
                    .collect();
                (query, pool, top_k)
            })
    })
}

fn ivf_case() -> impl Strategy<Value = (Vec<f32>, Vec<VectorEntry>, usize, u64, usize)> {
    (
        1usize..=3,
        1usize..=10,
        1usize..=4,
        any::<u64>(),
        0usize..=5,
    )
        .prop_flat_map(|(dimension, count, n_cells, seed, top_k)| {
            (
                prop::collection::vec(component(), dimension..=dimension),
                prop::collection::vec(
                    prop::collection::vec(component(), dimension..=dimension),
                    count..=count,
                ),
            )
                .prop_map(move |(query, vectors)| {
                    let pool: Vec<VectorEntry> = vectors
                        .into_iter()
                        .enumerate()
                        .map(|(index, vector)| entry(&format!("v-{index:02}"), vector))
                        .collect();
                    (query, pool, n_cells, seed, top_k)
                })
        })
}

proptest! {
    #[test]
    fn exact_scan_is_deterministic_and_matches_the_exhaustive_reference(
        (query, pool, top_k) in scan_case(),
    ) {
        let first = exact_scan(&query, &pool, top_k).expect("scan succeeds");
        let second = exact_scan(&query, &pool, top_k).expect("scan succeeds");
        prop_assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(&second) {
            prop_assert_eq!(&a.id, &b.id);
            prop_assert_eq!(a.score.to_bits(), b.score.to_bits());
        }

        assert_ordering(&first);
        let reference = exhaustive(&query, &pool, top_k);
        prop_assert_eq!(first.len(), reference.len());
        for (actual, (expected_id, expected_score)) in first.iter().zip(&reference) {
            prop_assert_eq!(&actual.id, expected_id);
            prop_assert_eq!(actual.score.to_bits(), expected_score.to_bits());
        }
    }

    #[test]
    fn exact_scan_of_a_permuted_pool_keeps_the_same_ranking(
        (query, pool, top_k) in scan_case(),
        rotation in any::<prop::sample::Index>(),
    ) {
        let offset = if pool.is_empty() { 0 } else { rotation.index(pool.len()) };
        let mut rotated = pool.clone();
        rotated.rotate_left(offset);
        let base = exact_scan(&query, &pool, top_k).expect("scan succeeds");
        let permuted = exact_scan(&query, &rotated, top_k).expect("scan succeeds");
        prop_assert_eq!(base.len(), permuted.len());
        for (a, b) in base.iter().zip(&permuted) {
            prop_assert_eq!(&a.id, &b.id);
            prop_assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
    }

    #[test]
    fn ivf_full_probe_reproduces_exact_scan_byte_for_byte(
        (query, pool, n_cells, seed, top_k) in ivf_case(),
    ) {
        let config = IvfConfig { n_cells, seed, iterations: 8 };
        let index = IvfIndex::build(&pool, config).expect("index builds");
        let exact = exact_scan(&query, &pool, top_k).expect("exact scan succeeds");
        let approx = index
            .search(&query, index.n_cells(), top_k)
            .expect("full probe succeeds");
        prop_assert_eq!(approx.len(), exact.len());
        for (a, e) in approx.iter().zip(&exact) {
            prop_assert_eq!(&a.id, &e.id);
            prop_assert_eq!(a.score.to_bits(), e.score.to_bits());
        }
        let encoded = index.encode().expect("encodes");
        let decoded = IvfIndex::decode(&encoded).expect("decodes");
        let restored = decoded
            .search(&query, decoded.n_cells(), top_k)
            .expect("restored full probe succeeds");
        prop_assert_eq!(restored.len(), exact.len());
        for (a, e) in restored.iter().zip(&exact) {
            prop_assert_eq!(&a.id, &e.id);
            prop_assert_eq!(a.score.to_bits(), e.score.to_bits());
        }
    }
}
