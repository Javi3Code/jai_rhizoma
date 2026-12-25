//! Exact keyword parity helpers (the shipped overlap-coefficient contract).

mod common;

use common::record;
use rhizoma_index::{InvertedIndex, indexed_text, keyword_score};

#[test]
fn keyword_score_is_the_overlap_coefficient_with_distinct_token_denominator() {
    assert_eq!(keyword_score("alpha beta", "beta gamma alpha"), 1.0);
    assert_eq!(keyword_score("alpha alpha beta", "alpha"), 0.5);
    assert_eq!(keyword_score("alpha", "gamma"), 0.0);
    assert_eq!(keyword_score("", "alpha"), 0.0);
    assert_eq!(keyword_score("alpha", ""), 0.0);
    assert_eq!(keyword_score("alpha BETA", "beta alpha"), 1.0);
    assert_eq!(keyword_score("cat", "category concatenate"), 0.0);
}

#[test]
fn indexed_text_projects_content_tokens_then_tag_tokens() {
    let rec = record("doc-a", "alpha beta", &["Rust", "Memory"], 100);
    assert_eq!(indexed_text(&rec), "alpha beta Memory Rust");
    let plain = record("doc-b", "alpha beta", &[], 100);
    assert_eq!(indexed_text(&plain), "alpha beta");
}

#[test]
fn index_scores_equal_the_exhaustive_keyword_score() {
    let records = vec![
        record("doc-a", "alpha beta gamma", &["Rust"], 100),
        record("doc-b", "alpha beta", &[], 200),
        record("doc-c", "cat category", &[], 150),
    ];
    let index = InvertedIndex::build(&records);
    for query in [
        "alpha",
        "alpha beta",
        "rust",
        "cat",
        "category",
        "alpha cat",
    ] {
        for record in &records {
            let indexed = index
                .search_exact_keyword(query, None)
                .into_iter()
                .find(|hit| hit.doc_id == record.id.as_str())
                .map(|hit| hit.score)
                .unwrap_or(0.0);
            let parity = keyword_score(query, &indexed_text(record));
            assert_eq!(indexed, parity, "record {} query `{query}`", record.id);
        }
    }
}
