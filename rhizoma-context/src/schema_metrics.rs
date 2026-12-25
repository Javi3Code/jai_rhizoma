//! Deterministic schema measurements, migrated from the audited
//! `src/rhizoma/memory/memory_schema.py` (`gist_coverage`, `gist_coverage_all`
//! and `compression_ratio`).
//!
//! The derivation itself lives in [`crate::gist`]; this module is the
//! measurement half of the audited contract:
//!
//! - [`gist_coverage`] is the occurrence-weighted fraction in `[0.0, 1.0]` of
//!   the source episodes' content tokens that the gist's token set covers: a
//!   token repeated five times counts five times. The sources are the episodes
//!   whose id is in `schema.source_ids` (empty content was filtered at
//!   derivation).
//! - [`gist_coverage_all`] maps the same measure over a slice of schemas, in
//!   order.
//! - [`compression_ratio`] is the schema's gist token count over its sources'
//!   total content token count.
//!
//! Both helpers are bounded at `0.0` when the sources carry no tokens at all
//! (stopword-only content, an unknown source id, or no episodes): no evidence
//! to cover and no division by zero. They never clamp above `1.0` for a
//! hand-built record — they report what the data says. Episodes are validated
//! like the derivation's: a blank title or a duplicated episode id (among the
//! episodes that carry content) is refused loudly with its position, and empty
//! content is filtered, never an error.

use std::collections::BTreeSet;

use rhizoma_domain::MemoryId;

use crate::error::{ContextError, ContextResult};
use crate::gist::{EpisodeRow, SchemaRecord, tokenize};

/// The episodes that count as evidence for `context`, validated like the
/// audited `_episode_rows`: blank titles refused with their position, empty
/// content filtered before the duplicate-id check (an empty episode is no
/// evidence, never an error).
fn source_rows<'a>(
    episodes: &'a [EpisodeRow],
    context: &str,
) -> ContextResult<Vec<&'a EpisodeRow>> {
    let mut seen_ids: BTreeSet<&MemoryId> = BTreeSet::new();
    let mut rows: Vec<&'a EpisodeRow> = Vec::new();
    for (position, episode) in episodes.iter().enumerate() {
        if episode.title.trim().is_empty() {
            return Err(ContextError::InvalidConfiguration(format!(
                "{context} episode at position {position} needs a non-empty string title, got {:?}",
                episode.title
            )));
        }
        if episode.content.trim().is_empty() {
            // Empty content is filtered, never an error: no evidence to read.
            continue;
        }
        if !seen_ids.insert(&episode.id) {
            return Err(ContextError::InvalidConfiguration(format!(
                "{context}: duplicate episode id {}; episode ids must be unique",
                episode.id
            )));
        }
        rows.push(episode);
    }
    Ok(rows)
}

/// The fraction in `[0.0, 1.0]` of the source episodes' content token
/// occurrences that the gist's token set covers.
///
/// The sources are the episodes whose id is in `schema.source_ids`; every token
/// occurrence counts once and one is covered when its token is in the gist's
/// token set. Sources that carry no tokens at all yield exactly `0.0`.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] when an episode has a blank
/// title or two content-carrying episodes share one id.
pub fn gist_coverage(episodes: &[EpisodeRow], schema: &SchemaRecord) -> ContextResult<f64> {
    let rows = source_rows(episodes, "gist_coverage")?;
    let source_ids: BTreeSet<&MemoryId> = schema.source_ids.iter().collect();
    let gist_tokens: BTreeSet<String> = tokenize(&schema.gist).into_iter().collect();
    let mut total = 0usize;
    let mut covered = 0usize;
    for row in rows {
        if !source_ids.contains(&row.id) {
            continue;
        }
        for token in tokenize(&row.content) {
            total += 1;
            if gist_tokens.contains(&token) {
                covered += 1;
            }
        }
    }
    if total == 0 {
        return Ok(0.0);
    }
    #[allow(clippy::cast_precision_loss)]
    Ok(covered as f64 / total as f64)
}

/// [`gist_coverage`] over a slice of schemas, one fraction per schema in order.
///
/// An empty `schemas` slice is the empty vector (no episode validation runs).
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] from [`gist_coverage`].
pub fn gist_coverage_all(
    episodes: &[EpisodeRow],
    schemas: &[SchemaRecord],
) -> ContextResult<Vec<f64>> {
    let mut coverage = Vec::with_capacity(schemas.len());
    for schema in schemas {
        coverage.push(gist_coverage(episodes, schema)?);
    }
    Ok(coverage)
}

/// The schema's gist token count over its sources' total content token count.
///
/// Bounded at `0.0` when the sources carry no tokens at all. For derived
/// schemas it is bounded by `1.0` because a gist is a subset of its sources'
/// tokens; a hand-built record is not clamped above `1.0`.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] when an episode has a blank
/// title or two content-carrying episodes share one id.
pub fn compression_ratio(episodes: &[EpisodeRow], schema: &SchemaRecord) -> ContextResult<f64> {
    let rows = source_rows(episodes, "compression_ratio")?;
    let source_ids: BTreeSet<&MemoryId> = schema.source_ids.iter().collect();
    let total: usize = rows
        .iter()
        .filter(|row| source_ids.contains(&row.id))
        .map(|row| tokenize(&row.content).len())
        .sum();
    if total == 0 {
        return Ok(0.0);
    }
    #[allow(clippy::cast_precision_loss)]
    Ok(tokenize(&schema.gist).len() as f64 / total as f64)
}
