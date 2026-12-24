//! Exact cosine scan with bounded top-k selection (ADR-007: the verified
//! default; no vector database by default).
//!
//! Selection keeps at most `top_k` candidates in a bounded heap and orders the
//! final hits by score descending, breaking ties by id ascending, so the result
//! is deterministic for any input permutation.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rhizoma_domain::MemoryId;
use serde::{Deserialize, Serialize};

use crate::error::{VectorError, VectorResult};
use crate::math::{cosine_similarity, validate_vector};

/// One embedding in a scan pool or derived sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorEntry {
    /// Stable record identifier the vector belongs to.
    pub id: MemoryId,
    /// Finite, non-empty embedding vector.
    pub vector: Vec<f32>,
}

impl VectorEntry {
    /// Builds a validated entry, refusing empty or non-finite vectors.
    pub fn new(id: MemoryId, vector: Vec<f32>) -> VectorResult<Self> {
        validate_vector(&vector)?;
        Ok(Self { id, vector })
    }
}

/// One scored hit of an exact or approximate scan.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredId {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Cosine similarity against the query.
    pub score: f32,
}

/// Heap candidate ordered so the *worst* kept hit is the greatest element:
/// lower score is worse, and on equal scores the larger id is worse.
#[derive(Debug, Clone)]
struct Candidate {
    score: f32,
    id: MemoryId,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Bounded top-k selection shared by the exact scan and the IVF cell scan.
///
/// Consumes scored candidates lazily so memory stays `O(top_k)`; the same
/// comparator is used by every caller, which is what makes a full-probe IVF
/// search reproduce [`exact_scan`] byte-for-byte.
pub(crate) fn select_top_k<I>(scored: I, top_k: usize) -> VectorResult<Vec<ScoredId>>
where
    I: Iterator<Item = VectorResult<(MemoryId, f32)>>,
{
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let mut heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(top_k.min(256));
    for item in scored {
        let (id, score) = item?;
        let candidate = Candidate { score, id };
        if heap.len() < top_k {
            heap.push(candidate);
        } else {
            let is_better = heap
                .peek()
                .is_some_and(|worst| candidate.cmp(worst) == Ordering::Less);
            if is_better {
                heap.pop();
                heap.push(candidate);
            }
        }
    }
    let mut hits: Vec<ScoredId> = heap
        .into_iter()
        .map(|candidate| ScoredId {
            id: candidate.id,
            score: candidate.score,
        })
        .collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    Ok(hits)
}

/// Exact cosine scan over a pool, returning at most `top_k` hits ordered by
/// score descending and id ascending.
pub fn exact_scan(
    query: &[f32],
    pool: &[VectorEntry],
    top_k: usize,
) -> VectorResult<Vec<ScoredId>> {
    validate_vector(query)?;
    let dimension = query.len();
    for entry in pool {
        validate_vector(&entry.vector)?;
        if entry.vector.len() != dimension {
            return Err(VectorError::DimensionMismatch {
                expected: dimension,
                found: entry.vector.len(),
            });
        }
    }
    let scored = pool.iter().map(|entry| {
        cosine_similarity(query, &entry.vector).map(|score| (entry.id.clone(), score))
    });
    select_top_k(scored, top_k)
}
