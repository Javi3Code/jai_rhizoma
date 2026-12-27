//! BM25 scoring over the inverted index with configurable `k1` and `b`.

mod common;

use common::record;
use rhizoma_index::{Bm25Params, IndexError, InvertedIndex, ScoredHit};

fn reference_bm25(n: f64, df: f64, tf: f64, dl: f64, avgdl: f64, k1: f64, b: f64) -> f64 {
    let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
    idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
}

fn assert_close(left: f64, right: f64) {
    assert!(
        (left - right).abs() < 1e-12,
        "expected {right} but got {left}"
    );
}

fn corpus() -> Vec<rhizoma_domain::MemoryRecord> {
    vec![
        record("doc-a", "rust rust rust memory", &[], 100),
        record("doc-b", "rust memory vector cache", &[], 200),
        record("doc-c", "memory vector cache graph", &[], 300),
    ]
}

#[test]
fn bm25_scores_match_the_formula_and_rank_term_frequency_first() {
    let index = InvertedIndex::build(&corpus());
    let hits = index
        .search_bm25("rust", Bm25Params::default(), None)
        .expect("valid default parameters");

    let idf_expected_a = reference_bm25(3.0, 2.0, 3.0, 4.0, 4.0, 1.2, 0.75);
    let idf_expected_b = reference_bm25(3.0, 2.0, 1.0, 4.0, 4.0, 1.2, 0.75);

    assert_eq!(
        hits,
        vec![
            ScoredHit {
                doc_id: "doc-a".to_string(),
                score: hits[0].score,
                updated_at_ms: 100,
            },
            ScoredHit {
                doc_id: "doc-b".to_string(),
                score: hits[1].score,
                updated_at_ms: 200,
            },
        ]
    );
    assert_close(hits[0].score, idf_expected_a);
    assert_close(hits[1].score, idf_expected_b);
    assert!(hits[0].score > hits[1].score);
}

#[test]
fn bm25_length_normalization_is_governed_by_b() {
    let records = vec![
        record("doc-short", "rust memory", &[], 100),
        record(
            "doc-long",
            "rust memory vector cache graph store index query",
            &[],
            100,
        ),
    ];
    let index = InvertedIndex::build(&records);

    let normalized = index
        .search_bm25("rust", Bm25Params::default(), None)
        .expect("valid parameters");
    assert_eq!(normalized[0].doc_id, "doc-short");
    assert!(normalized[0].score > normalized[1].score);

    let plain = index
        .search_bm25("rust", Bm25Params::new(1.2, 0.0).expect("valid b"), None)
        .expect("valid parameters");
    assert_eq!(plain.len(), 2);
    assert_close(plain[0].score, plain[1].score);
    // Equal scores fall back to recency then record id ascending.
    assert_eq!(plain[0].doc_id, "doc-long");
    assert_eq!(plain[1].doc_id, "doc-short");
}

#[test]
fn bm25_term_frequency_saturation_is_governed_by_k1() {
    let index = InvertedIndex::build(&corpus());
    let flat = index
        .search_bm25("rust", Bm25Params::new(0.0, 0.75).expect("valid k1"), None)
        .expect("valid parameters");
    assert_eq!(flat.len(), 2);
    assert_close(flat[0].score, flat[1].score);
}

#[test]
fn bm25_top_k_is_a_prefix_of_the_exhaustive_ranking() {
    let index = InvertedIndex::build(&corpus());
    let full = index
        .search_bm25("memory vector rust", Bm25Params::default(), None)
        .expect("valid parameters");
    assert_eq!(full.len(), 3);

    for top_k in 0..=4 {
        let partial = index
            .search_bm25("memory vector rust", Bm25Params::default(), Some(top_k))
            .expect("valid parameters");
        assert_eq!(partial, full[..top_k.min(full.len())]);
    }
}

#[test]
fn bm25_rejects_invalid_parameters() {
    assert!(matches!(
        Bm25Params::new(-1.0, 0.75),
        Err(IndexError::InvalidBm25Params(_))
    ));
    assert!(matches!(
        Bm25Params::new(1.2, 1.5),
        Err(IndexError::InvalidBm25Params(_))
    ));
    assert!(matches!(
        Bm25Params::new(f64::NAN, 0.75),
        Err(IndexError::InvalidBm25Params(_))
    ));
    assert!(matches!(
        Bm25Params::new(1.2, f64::NAN),
        Err(IndexError::InvalidBm25Params(_))
    ));
    assert!(matches!(
        Bm25Params::new(f64::INFINITY, 0.75),
        Err(IndexError::InvalidBm25Params(_))
    ));

    let index = InvertedIndex::build(&corpus());
    let raw = Bm25Params { k1: -1.0, b: 0.5 };
    assert!(matches!(
        index.search_bm25("rust", raw, None),
        Err(IndexError::InvalidBm25Params(_))
    ));
}

#[test]
fn bm25_abstains_on_empty_and_zero_overlap_queries() {
    let index = InvertedIndex::build(&corpus());
    let params = Bm25Params::default();
    assert!(index.search_bm25("", params, None).unwrap().is_empty());
    assert!(index.search_bm25("!!!", params, None).unwrap().is_empty());
    assert!(index.search_bm25("omega", params, None).unwrap().is_empty());
    assert!(
        index
            .search_bm25("rust", params, Some(0))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn corpus_length_and_bm25_survive_replacements_removals_and_rebuilds() {
    let mut docs = corpus();
    let mut index = InvertedIndex::build(&docs);
    let check = |idx: &InvertedIndex, current: &[rhizoma_domain::MemoryRecord], tokens| {
        assert_eq!(idx.rebuild_report().tokens, tokens);
        let fresh = InvertedIndex::build(current);
        for query in ["rust memory", "absent_corpus_term"] {
            assert_eq!(
                idx.search_bm25(query, Bm25Params::default(), None).unwrap(),
                fresh
                    .search_bm25(query, Bm25Params::default(), None)
                    .unwrap()
            );
        }
    };
    check(&index, &docs, 12);
    docs[0] = record("doc-a", "rust", &[], 400);
    index.upsert_record(&docs[0]);
    check(&index, &docs, 9);
    let removed = docs.pop().unwrap();
    assert!(index.remove_record(&removed.id));
    assert!(!index.remove_record(&removed.id));
    check(&index, &docs, 5);
    index.rebuild(&[docs[0].clone(), docs[0].clone()]);
    check(&index, &docs[..1], 1);
    index.rebuild(&[]);
    check(&index, &[], 0);
}
