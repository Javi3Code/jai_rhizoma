//! Exact inverted index: postings, deterministic build, top-k parity, facets, verify.

mod common;

use common::{id, record};
use rhizoma_index::{
    IndexReport, InvertedIndex, Posting, RebuildReport, ScoredHit, TagFacet, keyword_score,
};

#[test]
fn underscore_identifiers_index_as_one_term_and_decline_word_substrings() {
    let records = vec![
        record("doc-env", "definida en NAN_API_KEY del proyecto", &[], 100),
        record("doc-other", "otro texto distinto", &[], 200),
    ];
    let index = InvertedIndex::build(&records);

    assert_eq!(
        index.postings("nan_api_key"),
        &[Posting {
            doc_id: "doc-env".to_string(),
            term_freq: 1,
            positions: vec![2],
        }]
    );
    assert!(index.postings("nan").is_empty());
    assert!(index.postings("api").is_empty());
    assert!(index.postings("key").is_empty());

    let hit_ids = |query: &str| -> Vec<String> {
        index
            .search_exact_keyword(query, None)
            .into_iter()
            .map(|hit| hit.doc_id)
            .collect()
    };
    assert_eq!(hit_ids("NAN_API_KEY"), vec!["doc-env"]);
    assert_eq!(hit_ids("nan_api_key"), vec!["doc-env"]);
    assert!(
        hit_ids("nan").is_empty(),
        "a word inside an underscore identifier must not match"
    );
    assert_eq!(
        keyword_score("NAN_API_KEY", "definida en NAN_API_KEY del proyecto"),
        1.0
    );
}

fn snapshot(index: &InvertedIndex) -> Vec<(String, Vec<Posting>)> {
    index
        .terms()
        .into_iter()
        .map(|term| {
            let postings = index.postings(&term).to_vec();
            (term, postings)
        })
        .collect()
}

#[test]
fn build_indexes_terms_postings_with_frequencies_and_positions() {
    let records = vec![
        record(
            "doc-1",
            "the quick brown fox jumps over the quick",
            &["Rust"],
            100,
        ),
        record("doc-2", "quick study", &["Memory"], 200),
    ];
    let index = InvertedIndex::build(&records);

    assert_eq!(index.len(), 2);
    assert!(!index.is_empty());

    assert_eq!(
        index.postings("quick"),
        &[
            Posting {
                doc_id: "doc-1".to_string(),
                term_freq: 2,
                positions: vec![1, 7],
            },
            Posting {
                doc_id: "doc-2".to_string(),
                term_freq: 1,
                positions: vec![0],
            },
        ]
    );
    assert_eq!(
        index.postings("the"),
        &[Posting {
            doc_id: "doc-1".to_string(),
            term_freq: 2,
            positions: vec![0, 6],
        }]
    );
    // Tags join the indexed stream after the content tokens.
    assert_eq!(
        index.postings("rust"),
        &[Posting {
            doc_id: "doc-1".to_string(),
            term_freq: 1,
            positions: vec![8],
        }]
    );
    assert!(index.postings("missing").is_empty());

    assert_eq!(
        index.rebuild_report(),
        RebuildReport {
            documents: 2,
            terms: 9,
            postings: 10,
            tokens: 12,
        }
    );
    assert_eq!(
        index.terms(),
        vec![
            "brown", "fox", "jumps", "memory", "over", "quick", "rust", "study", "the"
        ]
    );
}

#[test]
fn build_is_deterministic_regardless_of_input_order() {
    let forward = vec![
        record("doc-1", "alpha beta", &["Rust"], 100),
        record("doc-2", "beta gamma", &["Memory"], 200),
        record("doc-3", "gamma delta", &[], 300),
    ];
    let mut reverse = forward.clone();
    reverse.reverse();

    let left = InvertedIndex::build(&forward);
    let right = InvertedIndex::build(&reverse);
    assert_eq!(snapshot(&left), snapshot(&right));
    assert_eq!(left.rebuild_report(), right.rebuild_report());
    assert_eq!(
        left.search_exact_keyword("beta gamma", None),
        right.search_exact_keyword("beta gamma", None)
    );
}

#[test]
fn rebuild_after_mutation_equals_fresh_build() {
    let corpus = vec![
        record("doc-1", "alpha beta", &["Rust"], 100),
        record("doc-2", "beta gamma", &[], 200),
    ];
    let other = vec![
        record("doc-9", "unrelated content", &["Other"], 900),
        record("doc-1", "stale content", &[], 50),
    ];

    let fresh = InvertedIndex::build(&corpus);
    let mut index = InvertedIndex::build(&other);
    let report = index.rebuild(&corpus);

    assert_eq!(report, fresh.rebuild_report());
    assert_eq!(index.rebuild_report(), fresh.rebuild_report());
    assert_eq!(snapshot(&index), snapshot(&fresh));
    assert_eq!(
        index.search_exact_keyword("beta", None),
        fresh.search_exact_keyword("beta", None)
    );
}

#[test]
fn remove_record_drops_its_postings() {
    let records = vec![
        record("doc-1", "alpha beta", &[], 100),
        record("doc-2", "beta gamma", &[], 200),
    ];
    let mut index = InvertedIndex::build(&records);
    assert!(index.remove_record(&id("doc-1")));
    assert!(!index.remove_record(&id("doc-1")));
    assert_eq!(index.len(), 1);
    assert!(index.postings("alpha").is_empty());
    assert_eq!(index.postings("beta").len(), 1);
    assert_eq!(index.postings("beta")[0].doc_id, "doc-2");
}

#[test]
fn upsert_record_replaces_previous_postings() {
    let mut index = InvertedIndex::new();
    let records = [record("doc-x", "alpha beta", &[], 100)];
    index.upsert_record(&records[0]);
    assert_eq!(index.postings("alpha").len(), 1);

    let updated = record("doc-x", "gamma", &[], 200);
    index.upsert_record(&updated);
    assert_eq!(index.len(), 1);
    assert!(index.postings("alpha").is_empty());
    assert!(index.postings("beta").is_empty());
    assert_eq!(index.postings("gamma").len(), 1);
    assert!(index.verify(&[updated]).is_clean());
}

#[test]
fn duplicate_ids_last_write_wins_in_build() {
    let records = vec![
        record("dup", "first content", &[], 100),
        record("dup", "second content", &[], 200),
    ];
    let index = InvertedIndex::build(&records);
    assert_eq!(index.len(), 1);
    assert!(index.postings("first").is_empty());
    assert_eq!(index.postings("second").len(), 1);
    assert_eq!(index.rebuild_report().documents, 1);
}

#[test]
fn exact_keyword_search_scores_overlap_and_orders_by_score_then_recency_then_id() {
    let records = vec![
        record("doc-a", "alpha beta gamma", &[], 100),
        record("doc-b", "alpha beta", &[], 200),
        record("doc-c", "alpha", &[], 150),
        record("doc-d", "delta", &[], 300),
    ];
    let index = InvertedIndex::build(&records);

    assert_eq!(
        index.search_exact_keyword("alpha beta", None),
        vec![
            ScoredHit {
                doc_id: "doc-b".to_string(),
                score: 1.0,
                updated_at_ms: 200,
            },
            ScoredHit {
                doc_id: "doc-a".to_string(),
                score: 1.0,
                updated_at_ms: 100,
            },
            ScoredHit {
                doc_id: "doc-c".to_string(),
                score: 0.5,
                updated_at_ms: 150,
            },
        ]
    );

    // Duplicate query tokens count once, exactly like the parity helper.
    assert_eq!(
        index.search_exact_keyword("alpha alpha beta", None),
        index.search_exact_keyword("alpha beta", None)
    );
}

#[test]
fn exact_keyword_parity_with_exhaustive_scan_for_every_top_k() {
    let records = vec![
        record("doc-a", "alpha beta gamma", &["Rust"], 100),
        record("doc-b", "alpha beta", &[], 200),
        record("doc-c", "alpha", &[], 150),
        record("doc-d", "delta epsilon", &[], 300),
        record("doc-e", "gamma delta", &["Rust"], 50),
    ];
    let index = InvertedIndex::build(&records);

    for query in ["alpha", "alpha beta", "gamma delta rust", "delta", "omega"] {
        let full = index.search_exact_keyword(query, None);

        // Exhaustive reference: score every canonical record with the parity helper.
        let mut expected: Vec<ScoredHit> = records
            .iter()
            .map(|record| ScoredHit {
                doc_id: record.id.to_string(),
                score: keyword_score(query, &rhizoma_index::indexed_text(record)),
                updated_at_ms: record.updated_at.millis(),
            })
            .filter(|hit| hit.score > 0.0)
            .collect();
        expected.sort();
        assert_eq!(full, expected, "query `{query}` full ranking drifted");

        assert_eq!(
            index.search_exact_keyword(query, Some(0)),
            Vec::<ScoredHit>::new()
        );
        for top_k in 1..=records.len() + 1 {
            let partial = index.search_exact_keyword(query, Some(top_k));
            let cut = top_k.min(full.len());
            assert_eq!(
                partial,
                full[..cut],
                "query `{query}` top_k={top_k} diverged from the exhaustive ranking"
            );
        }
    }
}

#[test]
fn search_declines_substrings_and_zero_overlap_queries() {
    let records = vec![
        record("doc-cat", "cat", &[], 100),
        record("doc-category", "category", &[], 200),
        record("doc-concat", "concatenate", &[], 300),
        record("doc-tag", "unrelated text", &["rustic"], 400),
    ];
    let index = InvertedIndex::build(&records);

    let hit_ids = |query: &str| -> Vec<String> {
        index
            .search_exact_keyword(query, None)
            .into_iter()
            .map(|hit| hit.doc_id)
            .collect()
    };

    assert_eq!(hit_ids("cat"), vec!["doc-cat"]);
    assert!(
        hit_ids("cate").is_empty(),
        "a substring of `category` must not match"
    );
    assert_eq!(hit_ids("category"), vec!["doc-category"]);
    assert_eq!(hit_ids("concatenate"), vec!["doc-concat"]);
    assert!(
        hit_ids("rust").is_empty(),
        "a substring of the tag `rustic` must not match"
    );
    assert_eq!(hit_ids("rustic"), vec!["doc-tag"]);
    assert!(hit_ids("").is_empty());
    assert!(hit_ids("!!! ...").is_empty());
    assert!(hit_ids("omega").is_empty());
}

#[test]
fn tag_facets_count_normalized_tags_and_order_deterministically() {
    let records = vec![
        record("doc-1", "alpha", &["Rust", "Memory"], 100),
        record("doc-2", "beta", &["rust"], 200),
        record("doc-3", "gamma", &["#memory"], 300),
        record("doc-4", "delta", &["café"], 400),
    ];
    let index = InvertedIndex::build(&records);
    assert_eq!(
        index.tag_facets(),
        vec![
            TagFacet {
                tag: "memory".to_string(),
                count: 2,
            },
            TagFacet {
                tag: "rust".to_string(),
                count: 2,
            },
            TagFacet {
                tag: "cafe".to_string(),
                count: 1,
            },
        ]
    );

    let mut index = index;
    assert!(index.remove_record(&id("doc-1")));
    assert_eq!(
        index.tag_facets(),
        vec![
            TagFacet {
                tag: "cafe".to_string(),
                count: 1,
            },
            TagFacet {
                tag: "memory".to_string(),
                count: 1,
            },
            TagFacet {
                tag: "rust".to_string(),
                count: 1,
            },
        ]
    );
}

#[test]
fn verify_reports_missing_extra_and_mismatched_documents() {
    let alpha = record("doc-a", "alpha", &["Rust"], 100);
    let beta = record("doc-b", "beta", &[], 200);
    let gamma = record("doc-c", "gamma", &[], 300);

    let index = InvertedIndex::build(&[alpha.clone(), beta.clone()]);
    assert_eq!(
        index.verify(&[alpha.clone(), beta.clone()]),
        IndexReport {
            indexed: 2,
            missing: Vec::new(),
            extra: Vec::new(),
            mismatches: Vec::new(),
        }
    );
    assert!(index.verify(&[alpha.clone(), beta.clone()]).is_clean());

    let missing = index.verify(&[alpha.clone(), beta.clone(), gamma]);
    assert_eq!(missing.indexed, 2);
    assert_eq!(missing.missing, vec!["doc-c".to_string()]);
    assert!(missing.extra.is_empty());
    assert!(missing.mismatches.is_empty());
    assert!(!missing.is_clean());

    let extra = index.verify(std::slice::from_ref(&alpha));
    assert_eq!(extra.indexed, 2);
    assert!(extra.missing.is_empty());
    assert_eq!(extra.extra, vec!["doc-b".to_string()]);

    let changed = record("doc-a", "alpha changed", &["Rust"], 100);
    let report = index.verify(&[changed, beta]);
    assert_eq!(report.indexed, 2);
    assert_eq!(report.mismatches.len(), 1);
    assert_eq!(report.mismatches[0].record_id, "doc-a");
    assert_ne!(report.mismatches[0].expected, report.mismatches[0].actual);
    assert_eq!(report.mismatches[0].expected.len(), 16);
    assert_eq!(report.mismatches[0].actual.len(), 16);
}

#[test]
fn verify_reports_timestamp_only_drift_that_changes_tie_order() {
    let mut records = vec![
        record("a", "alpha", &[], 100),
        record("b", "alpha", &[], 200),
    ];
    let mut index = InvertedIndex::build(&records);
    records[0] = record("a", "alpha", &[], 300);
    let report = index.verify(&records);
    assert_eq!(report.mismatches.len(), 1);
    let drift = &report.mismatches[0];
    assert_eq!(drift.record_id, "a");
    assert_ne!(drift.expected, drift.actual);
    assert_eq!(index.search_exact_keyword("alpha", Some(1))[0].doc_id, "b");
    index.upsert_record(&records[0]);
    assert!(index.verify(&records).is_clean());
    assert_eq!(index.search_exact_keyword("alpha", Some(1))[0].doc_id, "a");
}
