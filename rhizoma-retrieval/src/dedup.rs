//! Semantic candidate deduplication: collapse near-duplicates inside the pool.
//!
//! Verbatim port of the audited `src/rhizoma/core/dedup.py` decision rule
//! (`[Verificado]`):
//!
//! * [`normalize_tokens`] folds case, accents and punctuation through the
//!   lexical tokenizer ([`rhizoma_index::tokenize`]) — `Configuración` and
//!   `configuracion` are the same token;
//! * [`shingles`] turns the token list into overlapping 3-token windows, because
//!   a bag of shared words is not a shared sentence ("el servidor reinicia la
//!   caché" and "la caché reinicia el servidor" must not collapse);
//! * [`jaccard`] decides a pair, and the documented rule is
//!   `jaccard >= threshold` (default `0.8`), never a signature estimate;
//! * [`find_duplicates`] closes groups transitively and keeps the highest
//!   `hybrid_score` of each group, breaking ties by arrival order so two runs
//!   over the same pool cannot disagree about which id survived.
//!
//! **No false negatives.** The audited module uses banded LSH only to *propose*
//! candidate pairs (the decision is still an explicit `jaccard` check), so a
//! proposed-pair miss is a false negative. This port compares every pair of the
//! bounded candidate pool directly: the decision set is the documented rule's,
//! and every pair the audited LSH layout would have proposed is still decided by
//! the same `jaccard >= threshold` predicate.
//!
//! Deliberate boundaries carried over verbatim: off by default (a caller injects
//! a [`DedupConfig`]; `None` runs no dedup stage at all), suppression rather
//! than rewriting (a suppressed candidate is removed; nothing is merged into the
//! survivor), and no evidence is not duplication (a candidate without content
//! has no shingles, so its jaccard against anything is `0.0` and it is never
//! suppressed).

use serde::{Deserialize, Serialize};

use rhizoma_domain::MemoryId;

use crate::error::{RetrievalError, RetrievalResult};

/// 0.8 keeps paraphrases (one clause appended: ~0.875 with 3-shingles) while
/// leaving paraphrases that merely share the topic apart.
pub const DEFAULT_DEDUP_THRESHOLD: f64 = 0.8;

/// Tokens per shingle window.
pub const DEFAULT_SHINGLE_SIZE: usize = 3;

/// The dedup cut and window size a request enables.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DedupConfig {
    /// Jaccard cut in `(0, 1]`.
    pub threshold: f64,
    /// Tokens per window.
    pub shingle_size: usize,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_DEDUP_THRESHOLD,
            shingle_size: DEFAULT_SHINGLE_SIZE,
        }
    }
}

impl DedupConfig {
    /// Builds a validated configuration: threshold in `(0, 1]`, positive window.
    pub fn new(threshold: f64, shingle_size: usize) -> RetrievalResult<Self> {
        let config = Self {
            threshold,
            shingle_size,
        };
        config.validate()?;
        Ok(config)
    }

    /// Rejects a threshold outside `(0, 1]` and a zero-width window.
    pub fn validate(&self) -> RetrievalResult<()> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold > 1.0 {
            return Err(RetrievalError::InvalidThreshold {
                value: self.threshold,
            });
        }
        if self.shingle_size < 1 {
            return Err(RetrievalError::InvalidShingleSize {
                value: self.shingle_size,
            });
        }
        Ok(())
    }
}

/// One candidate as the dedup stage sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct DedupCandidate {
    /// Record identifier of the candidate.
    pub id: MemoryId,
    /// Canonical text content.
    pub content: String,
    /// Ordering key of the pool as it enters the dedup stage.
    pub hybrid_score: f64,
}

/// One duplication group: the survivor and the candidates it suppressed.
///
/// `similarity` is the highest jaccard between the winner and any suppressed
/// member, reported for auditability; it never reorders anything.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateGroup {
    /// Index of the surviving candidate in arrival order.
    pub winner_index: usize,
    /// Indices of the suppressed candidates in arrival order.
    pub suppressed_indices: Vec<usize>,
    /// Highest jaccard between the winner and any suppressed member.
    pub similarity: f64,
    /// Identifier of the surviving candidate.
    pub winner_id: MemoryId,
    /// Identifiers of the suppressed candidates.
    pub suppressed_ids: Vec<MemoryId>,
}

/// Folded, lowercased, punctuation-free tokens of `text`.
///
/// The lexical layer already owns "what a word is": this is
/// [`rhizoma_index::tokenize`], so the analyser and the dedup stage can never
/// disagree about the same text.
pub fn normalize_tokens(text: &str) -> Vec<String> {
    rhizoma_index::tokenize(text)
}

/// Overlapping token windows of `size` tokens, as a sorted set.
///
/// A token list shorter than the window falls back to its own tokens, so a
/// one-line memory still has a shingle set instead of an empty one. `size < 1`
/// is rejected: a zero-width window would declare every text identical.
pub fn shingles(tokens: &[String], size: usize) -> RetrievalResult<Vec<String>> {
    if size < 1 {
        return Err(RetrievalError::InvalidShingleSize { value: size });
    }
    if tokens.len() < size {
        let mut out = tokens.to_vec();
        out.sort();
        out.dedup();
        return Ok(out);
    }
    let mut out: Vec<String> = (0..=tokens.len() - size)
        .map(|start| tokens[start..start + size].join(" "))
        .collect();
    out.sort();
    out.dedup();
    Ok(out)
}

/// Jaccard similarity of two shingle sets, in `[0, 1]`.
///
/// An empty side has no evidence to compare, so the answer is `0.0` — including
/// when both sides are empty. Returning `1.0` there would declare every
/// content-less candidate a duplicate of every other one.
pub fn jaccard(left: &[String], right: &[String]) -> f64 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let intersection = left
        .iter()
        .filter(|item| right.binary_search(item).is_ok())
        .count();
    let union = left.len() + right.len() - intersection;
    if union == 0 {
        return 0.0;
    }
    intersection as f64 / union as f64
}

/// Duplication groups of `candidates`, winners by `hybrid_score`.
///
/// Only candidates that carry content take part: without shingles there is
/// nothing to compare and the candidate always survives. Groups are closed
/// transitively, so a chain of near-duplicates collapses once. Within a group
/// the highest `hybrid_score` wins and an exact tie goes to the earlier
/// candidate. The returned groups are sorted by survivor index, so the report is
/// stable.
pub fn find_duplicates(
    candidates: &[DedupCandidate],
    config: &DedupConfig,
) -> RetrievalResult<Vec<DuplicateGroup>> {
    config.validate()?;
    let count = candidates.len();
    if count < 2 {
        return Ok(Vec::new());
    }
    let mut shingle_sets: Vec<Vec<String>> = Vec::with_capacity(count);
    for candidate in candidates {
        let tokens = normalize_tokens(&candidate.content);
        shingle_sets.push(shingles(&tokens, config.shingle_size)?);
    }

    // Connected components over the verified pairs (union-find, smallest root).
    let mut parent: Vec<usize> = (0..count).collect();
    fn find(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    for left in 0..count {
        for right in left + 1..count {
            if jaccard(&shingle_sets[left], &shingle_sets[right]) >= config.threshold {
                let left_root = find(&mut parent, left);
                let right_root = find(&mut parent, right);
                if left_root != right_root {
                    parent[left_root.max(right_root)] = left_root.min(right_root);
                }
            }
        }
    }

    let mut members_by_root: Vec<Vec<usize>> = vec![Vec::new(); count];
    for index in 0..count {
        let root = find(&mut parent, index);
        members_by_root[root].push(index);
    }

    let mut groups: Vec<DuplicateGroup> = Vec::new();
    for members in members_by_root {
        if members.len() < 2 {
            continue;
        }
        // Highest score wins; a tie goes to the earliest arrival.
        let winner = members
            .iter()
            .copied()
            .min_by(|left, right| {
                score_of(&candidates[*right])
                    .total_cmp(&score_of(&candidates[*left]))
                    .then_with(|| left.cmp(right))
            })
            .expect("members is non-empty");
        let suppressed: Vec<usize> = members
            .iter()
            .copied()
            .filter(|index| *index != winner)
            .collect();
        let similarity = suppressed
            .iter()
            .map(|index| jaccard(&shingle_sets[winner], &shingle_sets[*index]))
            .fold(0.0_f64, f64::max);
        groups.push(DuplicateGroup {
            winner_index: winner,
            suppressed_ids: suppressed
                .iter()
                .map(|index| candidates[*index].id.clone())
                .collect(),
            suppressed_indices: suppressed,
            similarity,
            winner_id: candidates[winner].id.clone(),
        });
    }
    groups.sort_by_key(|group| group.winner_index);
    Ok(groups)
}

/// Indices of `candidates` to keep, in arrival order.
pub fn keep_indices(
    candidates: &[DedupCandidate],
    config: &DedupConfig,
) -> RetrievalResult<Vec<usize>> {
    let count = candidates.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let suppressed: Vec<usize> = find_duplicates(candidates, config)?
        .into_iter()
        .flat_map(|group| group.suppressed_indices)
        .collect();
    Ok((0..count)
        .filter(|index| !suppressed.contains(index))
        .collect())
}

fn score_of(candidate: &DedupCandidate) -> f64 {
    if candidate.hybrid_score.is_finite() {
        candidate.hybrid_score
    } else {
        0.0
    }
}
