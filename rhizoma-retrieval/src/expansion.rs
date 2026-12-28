//! Bounded semantic admission for an already authorized snapshot.

use std::collections::HashMap;

use rhizoma_domain::DegradedReason;
use rhizoma_vector::cosine_similarity;

use crate::{Candidate, CandidateRequest, EmbedRole, Embedder, RecordSet};

// A weak similarity alone should not turn every empty search into a hit.
pub(crate) const MIN_COSINE: f64 = 0.60;
const MAX_ROWS: usize = 256;
const MAX_BYTES: usize = 512 * 1024;

impl RecordSet {
    /// Append at most one plan-width of dense hits. Keep the lexical pool
    /// intact on any failure, including malformed later batches. Never
    /// truncate the snapshot by insertion order to satisfy a work budget.
    pub(crate) fn expand(
        &self,
        request: &CandidateRequest,
        embedder: Option<&dyn Embedder>,
        vectors: Option<&dyn crate::VectorSource>,
        lexical: &mut Vec<Candidate>,
    ) -> Result<Vec<f64>, DegradedReason> {
        let rows: Vec<_> = self
            .records
            .iter()
            .filter(|row| {
                !row.content.trim().is_empty()
                    && (request.kinds.is_empty() || request.kinds.contains(&row.kind))
            })
            .take(MAX_ROWS + 1)
            .collect();
        if rows.is_empty() || request.features.n_terms == 0 {
            return Err(DegradedReason::EmptyContent);
        }
        if rows.len() > MAX_ROWS
            || rows.iter().map(|row| row.content.len()).sum::<usize>() > MAX_BYTES
        {
            return Err(DegradedReason::LlmBudgetExhausted);
        }
        let embedder = embedder.ok_or(DegradedReason::NoSemanticProvider)?;
        let queries = embedder
            .embed(std::slice::from_ref(&request.query), EmbedRole::Query)
            .map_err(|_| DegradedReason::ProviderError)?;
        let [query] = queries.as_slice() else {
            return Err(DegradedReason::ProviderError);
        };
        let mut scores = HashMap::new();
        let source = vectors.ok_or(DegradedReason::NoEmbeddings)?;
        for chunk in rows.chunks(16) {
            let entries = source
                .snapshot_vectors(chunk)
                .map_err(|_| DegradedReason::ProviderError)?;
            if entries.len() != chunk.len() {
                return Err(DegradedReason::ProviderError);
            }
            for (row, entry) in chunk.iter().zip(entries) {
                if row.id != entry.id {
                    return Err(DegradedReason::ProviderError);
                }
                let score = cosine_similarity(query, &entry.vector).map_err(|err| match err {
                    rhizoma_vector::VectorError::DimensionMismatch { .. } => {
                        DegradedReason::DimensionMismatch
                    }
                    _ => DegradedReason::ProviderError,
                })?;
                if scores.insert(&row.id, f64::from(score.max(0.0))).is_some() {
                    return Err(DegradedReason::ProviderError);
                }
            }
        }
        let mut extra: Vec<_> = rows
            .into_iter()
            .filter(|row| {
                scores[&row.id] >= MIN_COSINE && !lexical.iter().any(|hit| hit.id == row.id)
            })
            .collect();
        extra.sort_by(|a, b| {
            scores[&b.id]
                .total_cmp(&scores[&a.id])
                .then_with(|| a.id.cmp(&b.id))
        });
        lexical.extend(extra.into_iter().take(request.pool_width).cloned());
        Ok(lexical
            .iter()
            .map(|row| scores.get(&row.id).copied().unwrap_or(0.0))
            .collect())
    }
}
