//! Exact inverted index over canonical records (ADR-007: disposable, rebuildable).
//!
//! `term -> postings (doc_id, term_freq, positions)` built deterministically
//! from the canonical records. A query walks only the postings of its query
//! tokens — `O(sum |postings|)` — never the whole corpus, and `top_k` selects
//! the best hits without sorting the full candidate set.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use rhizoma_domain::{MemoryId, MemoryRecord};
use serde::{Deserialize, Serialize};

use crate::error::{IndexError, IndexResult};
use crate::projection::{Projection, fingerprint, hex_fingerprint, project};
use crate::tokenize::distinct_terms;

/// One `(document, term)` posting: which record holds the term, how often, and
/// at which token positions of the record's indexed stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Posting {
    /// Canonical record id.
    pub doc_id: String,
    /// Number of occurrences of the term in the document.
    pub term_freq: u32,
    /// Token positions (0-based over content tokens then tag tokens).
    pub positions: Vec<u32>,
}

/// One ranked hit. Ordered by the total order documented on the `Ord` impl:
/// score descending, then most recent `updated_at`, then record id ascending,
/// so any two insert orders produce the identical ranking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredHit {
    /// Canonical record id.
    pub doc_id: String,
    /// Score (overlap coefficient or BM25, depending on the search path).
    pub score: f64,
    /// Record update instant in epoch milliseconds; tie-break key.
    pub updated_at_ms: i64,
}

impl PartialEq for ScoredHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ScoredHit {}

impl PartialOrd for ScoredHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredHit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.updated_at_ms.cmp(&self.updated_at_ms))
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

/// BM25 parameters: term-frequency saturation `k1` and length normalisation `b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    /// Term-frequency saturation. Finite and `>= 0`.
    pub k1: f64,
    /// Length normalisation within `[0, 1]`: `0` ignores document length.
    pub b: f64,
}

impl Bm25Params {
    /// Default `k1` (Okapi BM25 default).
    pub const DEFAULT_K1: f64 = 1.2;
    /// Default `b` (Okapi BM25 default).
    pub const DEFAULT_B: f64 = 0.75;

    /// Validated constructor.
    pub fn new(k1: f64, b: f64) -> IndexResult<Self> {
        let params = Self { k1, b };
        params.validate()?;
        Ok(params)
    }

    /// Rejects non-finite values, `k1 < 0` and `b` outside `[0, 1]`.
    pub fn validate(&self) -> IndexResult<()> {
        if !self.k1.is_finite() || self.k1 < 0.0 {
            return Err(IndexError::InvalidBm25Params(format!(
                "k1 must be finite and >= 0, got {}",
                self.k1
            )));
        }
        if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) {
            return Err(IndexError::InvalidBm25Params(format!(
                "b must be finite and within [0, 1], got {}",
                self.b
            )));
        }
        Ok(())
    }
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: Self::DEFAULT_K1,
            b: Self::DEFAULT_B,
        }
    }
}

/// Deterministic summary of the indexed state (and of a rebuild).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildReport {
    /// Number of indexed documents.
    pub documents: usize,
    /// Number of distinct terms.
    pub terms: usize,
    /// Total number of postings (`doc, term` pairs).
    pub postings: usize,
    /// Total number of indexed tokens over every document.
    pub tokens: u64,
}

/// One indexed field that drifted between the canonical record and the index.
///
/// For the in-memory index, if only recency differs, each hexadecimal value
/// is the shared content fingerprint XOR the corresponding update timestamp
/// in milliseconds (cast to `u64`). Content mismatches retain the original
/// term-and-tag fingerprints. These values are diagnostics, not record IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMismatch {
    /// Canonical record id whose indexed fields drifted.
    pub record_id: String,
    /// Fingerprint of the canonical indexed fields (16 lowercase hex chars).
    pub expected: String,
    /// Fingerprint of the indexed state (16 lowercase hex chars, or a
    /// `duplicate_rows:N` marker when the derived table holds repeated rows).
    pub actual: String,
}

/// Structured verification report: what the index holds against what the
/// canonical records say.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexReport {
    /// Number of rows/documents currently held by the derived structure.
    pub indexed: usize,
    /// Canonical record ids absent from the derived structure.
    pub missing: Vec<String>,
    /// Derived ids with no canonical record.
    pub extra: Vec<String>,
    /// Records present on both sides whose indexed fields differ.
    pub mismatches: Vec<IndexMismatch>,
}

impl IndexReport {
    /// True when the derived structure matches the canonical records exactly.
    pub fn is_clean(&self) -> bool {
        self.missing.is_empty() && self.extra.is_empty() && self.mismatches.is_empty()
    }
}

/// One tag facet: a canonical tag key and how many records carry it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagFacet {
    /// Canonical tag key ([`crate::normalize_tag`]).
    pub tag: String,
    /// Number of records carrying the tag.
    pub count: usize,
}

#[derive(Debug, Clone)]
struct DocumentEntry {
    term_counts: BTreeMap<String, u32>,
    token_count: u32,
    tag_keys: Vec<String>,
    updated_at_ms: i64,
}

/// Exact inverted index over canonical records.
///
/// Built from [`MemoryRecord`] values only: it never reads the canonical store,
/// so it stays a disposable derived structure (ADR-007) that can be rebuilt
/// from canonical data with a verified identical result.
#[derive(Debug, Clone, Default)]
pub struct InvertedIndex {
    documents: BTreeMap<String, DocumentEntry>,
    postings: BTreeMap<String, Vec<Posting>>,
}

impl InvertedIndex {
    /// Creates an empty index.
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministically builds an index from `records` (later duplicates win).
    pub fn build(records: &[MemoryRecord]) -> Self {
        let mut index = Self::new();
        index.rebuild(records);
        index
    }

    /// Discards the current state and rebuilds from `records`, returning the
    /// report of the rebuilt state.
    pub fn rebuild(&mut self, records: &[MemoryRecord]) -> RebuildReport {
        self.documents.clear();
        self.postings.clear();
        for record in records {
            self.upsert_record(record);
        }
        self.rebuild_report()
    }

    /// The structured summary of the current indexed state.
    pub fn rebuild_report(&self) -> RebuildReport {
        RebuildReport {
            documents: self.documents.len(),
            terms: self.postings.len(),
            postings: self.postings.values().map(Vec::len).sum(),
            tokens: self
                .documents
                .values()
                .map(|document| u64::from(document.token_count))
                .sum(),
        }
    }

    /// Inserts or replaces one record's entry and postings.
    pub fn upsert_record(&mut self, record: &MemoryRecord) {
        let doc_id = record.id.as_str().to_string();
        if let Some(previous) = self.documents.remove(&doc_id) {
            self.drop_postings(&doc_id, &previous.term_counts);
        }

        let projection = project(record);
        self.insert_postings(&doc_id, &projection);
        let token_count = u32::try_from(projection.token_count()).unwrap_or(u32::MAX);
        self.documents.insert(
            doc_id,
            DocumentEntry {
                term_counts: projection.term_counts,
                token_count,
                tag_keys: projection.tag_keys,
                updated_at_ms: record.updated_at.millis(),
            },
        );
    }

    /// Drops one record and every posting that names it; `false` when absent.
    pub fn remove_record(&mut self, id: &MemoryId) -> bool {
        let Some(previous) = self.documents.remove(id.as_str()) else {
            return false;
        };
        self.drop_postings(id.as_str(), &previous.term_counts);
        true
    }

    /// Number of indexed documents.
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// True when no record is indexed.
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// Every indexed term, sorted.
    pub fn terms(&self) -> Vec<String> {
        self.postings.keys().cloned().collect()
    }

    /// The postings of `term`, sorted by `doc_id`; empty for an unknown term.
    pub fn postings(&self, term: &str) -> &[Posting] {
        self.postings.get(term).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Exact keyword search with the shipped overlap coefficient.
    ///
    /// Walks only the postings of the distinct query tokens — `O(sum |postings|)`
    /// — and scores each candidate as the parity score of
    /// [`crate::keyword_score`]. `top_k` performs a partial selection
    /// (`O(h)` partition plus `O(k log k)` sort) whose result is always a prefix
    /// of the exhaustive ranking; `Some(0)` returns no hits.
    pub fn search_exact_keyword(&self, query: &str, top_k: Option<usize>) -> Vec<ScoredHit> {
        let query_terms = distinct_terms(query);
        if query_terms.is_empty() || self.documents.is_empty() {
            return Vec::new();
        }
        let denominator = query_terms.len() as f64;
        let mut counts: BTreeMap<&str, u32> = BTreeMap::new();
        for term in &query_terms {
            for posting in self.postings(term) {
                *counts.entry(posting.doc_id.as_str()).or_insert(0) += 1;
            }
        }
        let hits = counts
            .into_iter()
            .map(|(doc_id, count)| ScoredHit {
                doc_id: doc_id.to_string(),
                score: f64::from(count) / denominator,
                updated_at_ms: self
                    .documents
                    .get(doc_id)
                    .map_or(0, |document| document.updated_at_ms),
            })
            .collect();
        top_k_select(hits, top_k)
    }

    /// BM25 search over the inverted index with configurable `k1` and `b`.
    ///
    /// Skips corpus length calculation for misses. For matches, scores the
    /// postings of distinct query terms with the Okapi formula
    /// `idf * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))` with
    /// `idf = ln(1 + (N - df + 0.5)/(df + 0.5))`. `top_k` behaves exactly as in
    /// [`Self::search_exact_keyword`].
    pub fn search_bm25(
        &self,
        query: &str,
        params: Bm25Params,
        top_k: Option<usize>,
    ) -> IndexResult<Vec<ScoredHit>> {
        params.validate()?;
        let query_terms = distinct_terms(query);
        if query_terms.is_empty() || self.documents.is_empty() {
            return Ok(Vec::new());
        }

        let n = self.documents.len() as f64;
        let mut matching = query_terms
            .iter()
            .map(|term| self.postings(term))
            .filter(|rows| !rows.is_empty())
            .peekable();
        if matching.peek().is_none() {
            return Ok(Vec::new());
        }
        let total_tokens: u64 = self
            .documents
            .values()
            .map(|d| u64::from(d.token_count))
            .sum();
        let avgdl = total_tokens as f64 / n;

        // Read length and recency once per hit, even across multiple query terms.
        let mut scores = BTreeMap::new();
        for postings in matching {
            let df = postings.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for posting in postings {
                let (score, dl, _) = scores.entry(posting.doc_id.as_str()).or_insert_with(|| {
                    // Postings normally have a live document. Retain the original
                    // zero length and recency fallback if that invariant breaks.
                    self.documents
                        .get(&posting.doc_id)
                        .map_or((0.0, 0.0, 0), |document| {
                            (0.0, f64::from(document.token_count), document.updated_at_ms)
                        })
                });
                let tf = f64::from(posting.term_freq);
                let normalization = if avgdl > 0.0 {
                    1.0 - params.b + params.b * *dl / avgdl
                } else {
                    1.0
                };
                let contribution =
                    idf * (tf * (params.k1 + 1.0)) / (tf + params.k1 * normalization);
                *score += contribution;
            }
        }

        let hits = scores
            .into_iter()
            .map(|(doc_id, (score, _, updated_at_ms))| ScoredHit {
                doc_id: doc_id.to_string(),
                score,
                updated_at_ms,
            })
            .collect();
        Ok(top_k_select(hits, top_k))
    }

    /// Tag facet counts over the indexed records: canonical tag keys with how
    /// many records carry each, ordered by count descending then tag ascending.
    pub fn tag_facets(&self) -> Vec<TagFacet> {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for document in self.documents.values() {
            for tag in &document.tag_keys {
                *counts.entry(tag.as_str()).or_insert(0) += 1;
            }
        }
        let mut facets: Vec<TagFacet> = counts
            .into_iter()
            .map(|(tag, count)| TagFacet {
                tag: tag.to_string(),
                count,
            })
            .collect();
        facets.sort_by(|left, right| {
            right
                .count
                .cmp(&left.count)
                .then_with(|| left.tag.cmp(&right.tag))
        });
        facets
    }

    /// Verifies the index against the canonical records, reporting absent
    /// (`missing`), orphan (`extra`) and drifted (`mismatches`) documents.
    /// Checks the update time as well: it determines the order of tied hits.
    pub fn verify(&self, records: &[MemoryRecord]) -> IndexReport {
        let mut canonical = BTreeMap::new();
        for record in records {
            canonical.insert(
                record.id.as_str().to_string(),
                (project(record).fingerprint, record.updated_at.millis()),
            );
        }

        let mut missing = Vec::new();
        let mut mismatches = Vec::new();
        for (record_id, &(expected, updated)) in &canonical {
            match self.documents.get(record_id) {
                None => missing.push(record_id.clone()),
                Some(document) => {
                    let actual = fingerprint(&document.term_counts, &document.tag_keys);
                    if actual != expected || document.updated_at_ms != updated {
                        // Preserve existing content-drift fingerprints. For a time-only
                        // mismatch include the tie-break key in both diagnostics.
                        let (expected, actual) = if actual == expected {
                            (
                                expected ^ updated as u64,
                                actual ^ document.updated_at_ms as u64,
                            )
                        } else {
                            (expected, actual)
                        };
                        mismatches.push(IndexMismatch {
                            record_id: record_id.clone(),
                            expected: hex_fingerprint(expected),
                            actual: hex_fingerprint(actual),
                        });
                    }
                }
            }
        }
        let extra: Vec<String> = self
            .documents
            .keys()
            .filter(|record_id| !canonical.contains_key(*record_id))
            .cloned()
            .collect();
        IndexReport {
            indexed: self.documents.len(),
            missing,
            extra,
            mismatches,
        }
    }

    fn insert_postings(&mut self, doc_id: &str, projection: &Projection) {
        let mut positions: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
        for (index, token) in projection.all_tokens().enumerate() {
            positions
                .entry(token.as_str())
                .or_default()
                .push(u32::try_from(index).unwrap_or(u32::MAX));
        }
        for (term, positions) in positions {
            let postings = self.postings.entry(term.to_string()).or_default();
            let posting = Posting {
                doc_id: doc_id.to_string(),
                term_freq: u32::try_from(positions.len()).unwrap_or(u32::MAX),
                positions,
            };
            match postings.binary_search_by(|existing| existing.doc_id.cmp(&posting.doc_id)) {
                Ok(index) => postings[index] = posting,
                Err(index) => postings.insert(index, posting),
            }
        }
    }

    fn drop_postings(&mut self, doc_id: &str, term_counts: &BTreeMap<String, u32>) {
        for term in term_counts.keys() {
            let remove_term = match self.postings.get_mut(term) {
                Some(postings) => {
                    postings.retain(|posting| posting.doc_id != doc_id);
                    postings.is_empty()
                }
                None => false,
            };
            if remove_term {
                self.postings.remove(term);
            }
        }
    }
}

/// Total-order ranking with partial selection: the best `top_k` hits as a prefix
/// of the full ranking, without sorting the candidates that cannot make the cut.
fn top_k_select(mut hits: Vec<ScoredHit>, top_k: Option<usize>) -> Vec<ScoredHit> {
    let Some(top_k) = top_k else {
        hits.sort();
        return hits;
    };
    let keep = top_k.min(hits.len());
    if keep < hits.len() {
        hits.select_nth_unstable_by(keep, |left, right| left.cmp(right));
        hits.truncate(keep);
    }
    hits.sort();
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orphan_posting_preserves_zero_metadata_fallback() {
        // Only a broken internal invariant can produce this state.
        let mut index = InvertedIndex::new();
        index.documents.insert(
            "live".into(),
            DocumentEntry {
                term_counts: BTreeMap::new(),
                token_count: 0,
                tag_keys: Vec::new(),
                updated_at_ms: 99,
            },
        );
        index.postings.insert(
            "rust".into(),
            vec![Posting {
                doc_id: "missing".into(),
                term_freq: 1,
                positions: vec![0],
            }],
        );
        let hits = index
            .search_bm25("rust", Bm25Params::default(), None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "missing");
        assert_eq!(hits[0].updated_at_ms, 0);
        assert!((hits[0].score - (1.0_f64 + 0.5 / 1.5).ln()).abs() < 1e-12);
    }
}
