//! Deterministic episode->gist derivation, migrated from the audited
//! `src/rhizoma/memory/memory_schema.py` (`derive_schemas`, the `schema_derive`
//! mechanism).
//!
//! The compaction ladder never invents a summary: above the soft threshold the
//! compactable detail collapses through this derivation, with each gist
//! recorded together with the `source_ids` it was derived from. The rules,
//! preserved head for head:
//!
//! - Episodes are grouped by tag **slug**: lowercased, every run of
//!   non-alphanumeric characters collapsed to `-` and trimmed, so `"Deploy Ops"`,
//!   `"deploy ops"` and `"deploy-ops"` share one group. An episode joins one
//!   group per tag it carries; an episode without a usable tag is skipped (a
//!   schema must earn its topic).
//! - A group below `min_support` episodes is skipped ([`DEFAULT_MIN_SUPPORT`]
//!   is `2`), and a group whose members carry no tokenizable content derives no
//!   gist.
//! - Members are read in `id` asc order, so the gist never depends on the input
//!   order. Content is tokenized with the documented tokenizer ([`tokenize`]);
//!   tokens are ordered by frequency desc, ties by first-seen position over the
//!   id-ordered members, cut at `max_gist_tokens` ([`DEFAULT_MAX_GIST_TOKENS`]
//!   is `6`) and joined with single spaces.
//! - Each surviving group yields one [`SchemaRecord`] with id
//!   `schema:<slug>`, topic the group's lexicographically smallest raw tag,
//!   `source_ids` the sorted member ids and the gist's token count.
//! - The result is ordered by `(topic, id)`, one documented total order; empty
//!   content is filtered (no evidence), and a duplicated episode id is refused
//!   loudly.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::MemoryId;
use serde::{Deserialize, Serialize};

use crate::error::{ContextError, ContextResult};

/// A schema needs at least two episodes to be a pattern (stated prior).
pub const DEFAULT_MIN_SUPPORT: usize = 2;

/// A gist is short by construction (stated prior).
pub const DEFAULT_MAX_GIST_TOKENS: usize = 6;

/// The audited tokenization convention: lowercase alphanumeric tokens (plus
/// `_`) minus the small English/Spanish stopword list.
const STOPWORDS: [&str; 59] = [
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "without", "how", "what",
    "why", "when", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "from", "by", "as", "at", "de", "la", "el", "los", "las", "un", "una", "unos", "unas",
    "y", "o", "que", "como", "para", "con", "sin", "por", "en", "al", "del", "se", "su", "sus",
    "es", "son", "fue", "era",
];

/// One episode input of the derivation: the explicit curated fields
/// (`id`, `title`, `content`, `tags`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeRow {
    /// Episode identifier; must be unique in one derivation call.
    pub id: MemoryId,
    /// Required provenance; never read for the gist.
    pub title: String,
    /// The episode content the gist tokens come from.
    pub content: String,
    /// Tags the episode joins groups by.
    pub tags: Vec<String>,
}

impl EpisodeRow {
    /// Builds an episode row, refusing a blank title (required provenance).
    ///
    /// Blank content is allowed: it is filtered by the derivation, never an
    /// error (no evidence to read).
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidConfiguration`] when `title` is blank.
    pub fn new(
        id: MemoryId,
        title: impl Into<String>,
        content: impl Into<String>,
        tags: Vec<String>,
    ) -> ContextResult<Self> {
        let title = title.into();
        if title.trim().is_empty() {
            return Err(ContextError::InvalidConfiguration(format!(
                "derive_schemas episode {id} needs a non-empty string title"
            )));
        }
        Ok(Self {
            id,
            title,
            content: content.into(),
            tags,
        })
    }
}

/// One derived schema: the gist of a tag group and the episodes behind it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaRecord {
    /// Derived identifier, `schema:<slug>`.
    pub id: MemoryId,
    /// The group's lexicographically smallest raw tag.
    pub topic: String,
    /// The derived gist, tokens joined by single spaces.
    pub gist: String,
    /// Sorted ids of the episodes the gist was derived from.
    pub source_ids: Vec<MemoryId>,
    /// Sorted unique raw tags of the group.
    pub tags: Vec<String>,
    /// The gist's token count.
    pub token_count: usize,
}

/// The documented tokenizer: lowercase alphanumeric tokens (plus `_`) minus the
/// stopword list.
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    let mut tokens = Vec::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            current.push(character);
        } else if !current.is_empty() {
            let token = std::mem::take(&mut current);
            if !is_stopword(&token) {
                tokens.push(token);
            }
        }
    }
    if !current.is_empty() && !is_stopword(&current) {
        tokens.push(current);
    }
    tokens
}

fn is_stopword(token: &str) -> bool {
    STOPWORDS.contains(&token)
}

/// The grouping slug of one already-trimmed tag: lowercase with every run of
/// non-alphanumeric characters collapsed to a single `-` and trimmed.
#[must_use]
pub fn slug(tag: &str) -> String {
    let lowered = tag.to_lowercase();
    let mut out = String::new();
    let mut pending_dash = false;
    for character in lowered.chars() {
        if character.is_ascii_alphanumeric() {
            if pending_dash && !out.is_empty() {
                out.push('-');
            }
            pending_dash = false;
            out.push(character);
        } else {
            pending_dash = true;
        }
    }
    out
}

/// Derives the schema gists with the documented priors
/// ([`DEFAULT_MIN_SUPPORT`], [`DEFAULT_MAX_GIST_TOKENS`]).
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on a duplicated episode id.
pub fn derive_schemas(episodes: &[EpisodeRow]) -> ContextResult<Vec<SchemaRecord>> {
    derive_schemas_with(episodes, DEFAULT_MIN_SUPPORT, DEFAULT_MAX_GIST_TOKENS)
}

/// Derives the schema gists with explicit `min_support` and `max_gist_tokens`.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] when `max_gist_tokens` is
/// zero or an episode id is duplicated.
pub fn derive_schemas_with(
    episodes: &[EpisodeRow],
    min_support: usize,
    max_gist_tokens: usize,
) -> ContextResult<Vec<SchemaRecord>> {
    if max_gist_tokens == 0 {
        return Err(ContextError::InvalidConfiguration(
            "derive_schemas max_gist_tokens must be a positive integer".to_string(),
        ));
    }
    let mut seen_ids: BTreeSet<&MemoryId> = BTreeSet::new();
    let mut rows: Vec<&EpisodeRow> = Vec::new();
    for episode in episodes {
        if !seen_ids.insert(&episode.id) {
            return Err(ContextError::InvalidConfiguration(format!(
                "derive_schemas: duplicate episode id {}; episode ids must be unique",
                episode.id
            )));
        }
        if episode.content.trim().is_empty() {
            // Empty content is filtered, never an error: no evidence to read.
            continue;
        }
        rows.push(episode);
    }

    let mut groups: BTreeMap<String, (Vec<usize>, BTreeSet<String>)> = BTreeMap::new();
    for (position, row) in rows.iter().enumerate() {
        for tag in &row.tags {
            let stripped = tag.trim();
            if stripped.is_empty() {
                continue;
            }
            let group_slug = slug(stripped);
            if group_slug.is_empty() {
                continue;
            }
            let entry = groups.entry(group_slug).or_default();
            entry.0.push(position);
            entry.1.insert(stripped.to_string());
        }
    }

    let mut schemas: Vec<SchemaRecord> = Vec::new();
    for (group_slug, (member_positions, raw_tags)) in groups {
        if member_positions.len() < min_support {
            continue;
        }
        let mut members: Vec<&EpisodeRow> = member_positions
            .into_iter()
            .map(|position| rows[position])
            .collect();
        members.sort_by(|left, right| left.id.cmp(&right.id));

        let mut frequencies: BTreeMap<String, usize> = BTreeMap::new();
        let mut first_seen: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (member_position, row) in members.iter().enumerate() {
            for (token_position, token) in tokenize(&row.content).into_iter().enumerate() {
                *frequencies.entry(token.clone()).or_insert(0) += 1;
                first_seen
                    .entry(token)
                    .or_insert((member_position, token_position));
            }
        }
        if frequencies.is_empty() {
            continue;
        }
        let mut ordered: Vec<&String> = frequencies.keys().collect();
        ordered.sort_by(|left, right| {
            frequencies[*right]
                .cmp(&frequencies[*left])
                .then_with(|| first_seen[*left].cmp(&first_seen[*right]))
        });
        let gist_tokens: Vec<&String> = ordered.into_iter().take(max_gist_tokens).collect();
        let gist = gist_tokens
            .iter()
            .map(|token| token.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let topic = raw_tags.iter().next().cloned().unwrap_or_default();
        let mut source_ids: Vec<MemoryId> = members.iter().map(|row| row.id.clone()).collect();
        source_ids.sort();
        schemas.push(SchemaRecord {
            id: MemoryId::new(format!("schema:{group_slug}"))?,
            topic,
            gist,
            source_ids,
            tags: raw_tags.into_iter().collect(),
            token_count: gist_tokens.len(),
        });
    }
    schemas.sort_by(|left, right| {
        left.topic
            .cmp(&right.topic)
            .then_with(|| left.id.cmp(&right.id))
    });
    Ok(schemas)
}
