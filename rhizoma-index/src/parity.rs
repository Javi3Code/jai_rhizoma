//! Exact keyword parity helpers.
//!
//! [`keyword_score`] is the bit-for-bit overlap coefficient of the shipped
//! keyword fallback: the number of *distinct* query tokens present in the
//! document divided by the number of distinct query tokens. Duplicate query
//! tokens count once, duplicate document tokens count once, and a query with no
//! tokens abstains with `0.0`. [`InvertedIndex::search_exact_keyword`] scores
//! every hit through exactly this number, so an exhaustive scan and the index
//! agree bit for bit.
//!
//! [`InvertedIndex::search_exact_keyword`]: crate::InvertedIndex::search_exact_keyword

use std::collections::BTreeSet;

use rhizoma_domain::MemoryRecord;

use crate::tokenize::tokenize;

/// The indexed text of a record: its canonical `content` followed by its tags —
/// the exact string whose tokens the lexical layer indexes.
pub fn indexed_text(record: &MemoryRecord) -> String {
    let mut text = record.content.clone();
    for tag in &record.tags {
        text.push(' ');
        text.push_str(tag);
    }
    text
}

/// Exact overlap-coefficient score of `query` against `document`.
///
/// `0.0` for a query with no tokens or with zero overlap; `1.0` when every
/// distinct query token occurs in the document. Matching is exact-token, never
/// substring: `keyword_score("cat", "category")` is `0.0`.
pub fn keyword_score(query: &str, document: &str) -> f64 {
    let query_terms: BTreeSet<String> = tokenize(query).into_iter().collect();
    if query_terms.is_empty() {
        return 0.0;
    }
    let document_terms: BTreeSet<String> = tokenize(document).into_iter().collect();
    let hits = query_terms
        .iter()
        .filter(|term| document_terms.contains(*term))
        .count();
    hits as f64 / query_terms.len() as f64
}
