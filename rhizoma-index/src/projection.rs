//! The indexed projection of a canonical record (ADR-007).
//!
//! Both derived structures of this crate — the in-memory exact inverted index
//! and the SQLite FTS5 table — index the *same* projection of a canonical
//! [`MemoryRecord`]: its content tokens followed by its tag tokens, plus the
//! canonical facet keys of its tags. The projection also yields a deterministic
//! FNV-1a fingerprint of exactly those indexed fields, which is the value
//! `verify` compares to detect drift between the canonical record and a derived
//! row without storing the canonical text twice.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::MemoryRecord;

use crate::tokenize::{normalize_tag, tokenize};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The indexed fields derived from one canonical record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Projection {
    /// Tokens of `record.content`, in order.
    pub content_tokens: Vec<String>,
    /// Tokens of every tag, in `BTreeSet` (sorted) order.
    pub tag_tokens: Vec<String>,
    /// Term frequencies over the full token stream (content then tags).
    pub term_counts: BTreeMap<String, u32>,
    /// Canonical facet keys of the record's tags, sorted and de-duplicated.
    pub tag_keys: Vec<String>,
    /// Fingerprint of the indexed fields.
    pub fingerprint: u64,
}

impl Projection {
    /// The full token stream: content tokens followed by tag tokens.
    pub fn all_tokens(&self) -> impl Iterator<Item = &String> {
        self.content_tokens.iter().chain(self.tag_tokens.iter())
    }

    /// Number of tokens in the full stream.
    pub fn token_count(&self) -> usize {
        self.content_tokens.len() + self.tag_tokens.len()
    }
}

/// Derives the indexed projection of a canonical record.
pub(crate) fn project(record: &MemoryRecord) -> Projection {
    let content_tokens = tokenize(&record.content);
    let mut tag_tokens = Vec::new();
    let mut tag_keys: BTreeSet<String> = BTreeSet::new();
    for tag in &record.tags {
        tag_tokens.extend(tokenize(tag));
        if let Some(key) = normalize_tag(tag) {
            tag_keys.insert(key);
        }
    }

    let mut term_counts: BTreeMap<String, u32> = BTreeMap::new();
    for token in content_tokens.iter().chain(tag_tokens.iter()) {
        *term_counts.entry(token.clone()).or_insert(0) += 1;
    }

    let tag_keys: Vec<String> = tag_keys.into_iter().collect();
    let fingerprint = fingerprint(&term_counts, &tag_keys);
    Projection {
        content_tokens,
        tag_tokens,
        term_counts,
        tag_keys,
        fingerprint,
    }
}

/// FNV-1a fingerprint of the indexed fields of one record.
pub(crate) fn fingerprint(term_counts: &BTreeMap<String, u32>, tag_keys: &[String]) -> u64 {
    let mut hash = FNV_OFFSET;
    for (term, count) in term_counts {
        hash = feed(hash, term.as_bytes());
        hash = feed(hash, &[0x1f]);
        hash = feed(hash, &count.to_le_bytes());
    }
    hash = feed(hash, &[0x1e]);
    for tag in tag_keys {
        hash = feed(hash, tag.as_bytes());
        hash = feed(hash, &[0x1c]);
    }
    hash
}

fn feed(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Lowercase hexadecimal rendering of a fingerprint (fixed 16 characters).
pub(crate) fn hex_fingerprint(value: u64) -> String {
    format!("{value:016x}")
}
