//! `rhizoma-index` — lexical derived structures (ADR-007, ADR-003 rule 1).
//!
//! Every structure in this crate is **derived and disposable**: it is built
//! only from canonical [`rhizoma_domain::MemoryRecord`] values, it never owns
//! the canonical schema, and deleting it loses nothing because `rebuild`
//! reproduces it with a verified identical result.
//!
//! * [`tokenize`] / [`normalize_tag`] — the deterministic Unicode tokenizer and
//!   canonical tag keys.
//! * [`InvertedIndex`] — the exact inverted index (`term -> postings` with
//!   term frequencies and positions), BM25 scoring with configurable `k1`/`b`,
//!   exact keyword parity ([`keyword_score`]), [`tag_facets`](InvertedIndex::tag_facets),
//!   and structured [`IndexReport`] verification.
//! * [`ensure_fts5_schema`], [`index_record`], [`remove_record`],
//!   [`search_bm25`], [`rebuild_from`], [`verify_index`] — the FTS5 derived
//!   tables managed on an injected `&rusqlite::Connection`; the crate never
//!   depends on `rhizoma-storage` (ADR-003 rule 1).
//!
//! Ranking is a total order — score descending, then `updated_at` descending,
//! then record id ascending — so any insertion order yields the identical hit
//! list, and `top_k` partial selection is always a prefix of the exhaustive
//! ranking. Matching is exact-token, never substring: a query for `cat` never
//! matches a document that only holds `category`.

#![forbid(unsafe_code)]

mod error;
mod fts;
mod inverted;
mod parity;
mod projection;
mod tokenize;

pub use error::{IndexError, IndexResult};
pub use fts::{
    FTS_INDEX_VERSION, FTS_META_TABLE, FTS_TABLE, ensure_fts5_schema, index_record, rebuild_from,
    remove_record, search_bm25, verify_index,
};
pub use inverted::{
    Bm25Params, IndexMismatch, IndexReport, InvertedIndex, Posting, RebuildReport, ScoredHit,
    TagFacet,
};
pub use parity::{indexed_text, keyword_score};
pub use tokenize::{normalize_tag, tokenize};
