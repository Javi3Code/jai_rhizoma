//! Episode -> gist / semantic promotion (6.1).
//!
//! Mirrors the deterministic `schema_derive` derivation migrated into
//! `rhizoma-context::gist`: `rhizoma-context` is **not** an allowed dependency of
//! this crate (ADR-003), so the pure rule is implemented here with the exact same
//! contract instead of adding a forbidden edge:
//!
//! - Episodes are active `Episodic` (kind A) records. Episodes whose content has
//!   no tokenizable text are filtered (no evidence), never an error.
//! - Episodes group by tag **slug**: lowercased, every run of non-alphanumeric
//!   characters collapsed to `-` and trimmed, so `"Deploy Ops"`, `"deploy ops"`
//!   and `"deploy-ops"` share one group. An episode without a usable tag is
//!   skipped.
//! - A group below `min_support` episodes (`policy.min_cluster`) is skipped.
//! - Members are read in `id` asc order; tokens are ordered by frequency desc,
//!   ties by first-seen position over the id-ordered members, cut at
//!   `max_gist_tokens` and joined with single spaces.
//! - Each surviving group yields one derived `Semantic` (kind B) record with id
//!   `schema:<slug>`, content the gist, `references` the sorted source ids,
//!   `ConsolidatedInto` edges from every source, `merge` provenance
//!   contributions naming every source and `metadata.derives_from` listing every
//!   source id.

use std::collections::BTreeMap;

use rhizoma_domain::{
    Contribution, EntityKey, KindBody, MemoryId, MemoryKind, MemoryRecord, MemoryStatus, OpKind,
    Relation, RelationKind, SemanticBody, SourceRef,
};
use serde::{Deserialize, Serialize};

use crate::error::{ConsolidationError, ConsolidationResult};
use crate::merge::{CONSOLIDATED_TAG, DERIVES_FROM_KEY};
use crate::policy::ConsolidationPolicy;

/// Derived-record identifier prefix (audited `memory_schema` convention).
pub const SCHEMA_PREFIX: &str = "schema:";
/// Domain stamped on a derived semantic body.
pub const CONSOLIDATED_DOMAIN: &str = "consolidated";
/// Provenance source system of a derived record.
pub const CONSOLIDATION_SOURCE: &str = "consolidation";

/// Stopword list of the derivation tokenizer (English/Spanish, audited).
const STOPWORDS: [&str; 59] = [
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "without", "how", "what",
    "why", "when", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "from", "by", "as", "at", "de", "la", "el", "los", "las", "un", "una", "unos", "unas",
    "y", "o", "que", "como", "para", "con", "sin", "por", "en", "al", "del", "se", "su", "sus",
    "es", "son", "fue", "era",
];

/// Evidence behind one promotion proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionEvidence {
    /// Number of episodes supporting the gist.
    pub support: usize,
    /// The minimum support the derivation required.
    pub min_support: usize,
    /// The group's topic (lexicographically smallest raw tag).
    pub topic: String,
    /// Token frequencies in gist order (frequency desc, first-seen asc).
    pub token_frequencies: Vec<(String, usize)>,
}

/// One episode -> semantic promotion proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionProposal {
    /// The complete derived semantic record.
    pub record: MemoryRecord,
    /// Sorted source episode ids.
    pub sources: Vec<MemoryId>,
    /// The group's topic.
    pub topic: String,
    /// The derived gist.
    pub gist: String,
    /// The evidence behind the proposal.
    pub evidence: PromotionEvidence,
}

/// Sluggifies a raw tag: lowercased, non-alphanumeric runs collapsed to `-`,
/// trimmed. Empty when the tag carries no alphanumeric character.
#[must_use]
pub fn slug(raw: &str) -> String {
    let lowered = raw.to_lowercase();
    let mut out = String::new();
    for character in lowered.chars() {
        if character.is_alphanumeric() {
            out.push(character);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// The documented tokenizer: lowercase alphanumeric tokens (plus `_`) minus the
/// stopword list.
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    let mut tokens = Vec::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_alphanumeric() || character == '_' {
            current.push(character);
        } else if !current.is_empty() {
            let token = std::mem::take(&mut current);
            if !STOPWORDS.contains(&token.as_str()) {
                tokens.push(token);
            }
        }
    }
    if !current.is_empty() && !STOPWORDS.contains(&current.as_str()) {
        tokens.push(current);
    }
    tokens
}

/// Derives one promotion proposal per tag group of the active episodes.
pub fn derive_gists(
    episodes: &[MemoryRecord],
    policy: &ConsolidationPolicy,
) -> ConsolidationResult<Vec<PromotionProposal>> {
    policy.validate()?;
    derive_gists_with(episodes, policy.min_cluster, policy.max_gist_tokens)
}

/// Derives promotion proposals with explicit `min_support` and `max_gist_tokens`.
pub fn derive_gists_with(
    episodes: &[MemoryRecord],
    min_support: usize,
    max_gist_tokens: usize,
) -> ConsolidationResult<Vec<PromotionProposal>> {
    if min_support == 0 {
        return Err(ConsolidationError::InvalidPolicy(
            "min_support must be at least 1".to_string(),
        ));
    }
    if max_gist_tokens == 0 {
        return Err(ConsolidationError::InvalidPolicy(
            "max_gist_tokens must be at least 1".to_string(),
        ));
    }

    let mut ordered: Vec<&MemoryRecord> = episodes
        .iter()
        .filter(|record| {
            record.status == MemoryStatus::Active && record.kind == MemoryKind::Episodic
        })
        .collect();
    ordered.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));

    // Tokenize once; an episode with no tokenizable content is no evidence.
    let mut usable: Vec<(&MemoryRecord, Vec<String>)> = Vec::new();
    for record in ordered {
        let tokens = tokenize(&record.content);
        if !tokens.is_empty() {
            usable.push((record, tokens));
        }
    }

    let mut groups: BTreeMap<String, Vec<(&MemoryRecord, Vec<String>)>> = BTreeMap::new();
    for (record, tokens) in &usable {
        for tag in &record.tags {
            let group = slug(tag);
            if group.is_empty() {
                continue;
            }
            groups
                .entry(group)
                .or_default()
                .push((*record, tokens.clone()));
        }
    }

    let mut proposals = Vec::new();
    for (group_slug, members) in groups {
        if members.len() < min_support {
            continue;
        }
        let mut topic: Option<String> = None;
        for (record, _) in &members {
            for tag in &record.tags {
                if slug(tag) == group_slug
                    && topic
                        .as_ref()
                        .is_none_or(|current| tag.as_str() < current.as_str())
                {
                    topic = Some(tag.clone());
                }
            }
        }
        let topic = topic.unwrap_or_else(|| group_slug.clone());

        let mut frequencies: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut position = 0usize;
        for (_, tokens) in &members {
            for token in tokens {
                let entry = frequencies.entry(token.clone()).or_insert((0, position));
                entry.0 += 1;
                position += 1;
            }
        }
        let mut ordered_tokens: Vec<(String, usize)> = frequencies
            .into_iter()
            .map(|(token, (count, _))| (token, count))
            .collect();
        let first_seen: BTreeMap<String, usize> = {
            let mut map = BTreeMap::new();
            let mut cursor = 0usize;
            for (_, tokens) in &members {
                for token in tokens {
                    map.entry(token.clone()).or_insert(cursor);
                    cursor += 1;
                }
            }
            map
        };
        ordered_tokens.sort_by(|left, right| {
            right
                .1
                .cmp(&left.1)
                .then_with(|| {
                    first_seen
                        .get(&left.0)
                        .copied()
                        .unwrap_or(usize::MAX)
                        .cmp(&first_seen.get(&right.0).copied().unwrap_or(usize::MAX))
                })
                .then_with(|| left.0.cmp(&right.0))
        });
        let token_frequencies: Vec<(String, usize)> = ordered_tokens.clone();
        let gist_tokens: Vec<String> = ordered_tokens
            .into_iter()
            .take(max_gist_tokens)
            .map(|(token, _)| token)
            .collect();
        if gist_tokens.is_empty() {
            continue;
        }
        let gist = gist_tokens.join(" ");
        let sources: Vec<MemoryId> = members
            .iter()
            .map(|(record, _)| record.id.clone())
            .collect();

        let anchor = members[0].0;
        let created_at = members
            .iter()
            .map(|(record, _)| record.created_at)
            .min()
            .unwrap_or(anchor.created_at);
        let derived_id = MemoryId::new(format!("{SCHEMA_PREFIX}{group_slug}"))?;
        let source_ref = SourceRef::new(
            CONSOLIDATION_SOURCE,
            None,
            Some(format!("{SCHEMA_PREFIX}{group_slug}")),
        )?;
        let body = KindBody::Semantic(SemanticBody::new(
            topic.clone(),
            gist.clone(),
            Some(CONSOLIDATED_DOMAIN.to_string()),
        )?);
        let mut record = MemoryRecord::new(
            derived_id.clone(),
            gist.clone(),
            MemoryKind::Semantic,
            body,
            anchor.scope.clone(),
            anchor.owner.clone(),
            source_ref,
            created_at,
        )?;
        record.tags.insert(CONSOLIDATED_TAG.to_string());
        let mut entities: std::collections::BTreeSet<EntityKey> = std::collections::BTreeSet::new();
        for (member, _) in &members {
            entities.extend(member.entities.iter().cloned());
            record.provenance.contributions.push(Contribution::new(
                member.owner.clone(),
                member.created_at,
                OpKind::Merge,
                Some(member.provenance.source.clone()),
            ));
            record.relations.push(Relation::new(
                member.id.clone(),
                derived_id.clone(),
                RelationKind::ConsolidatedInto,
                1.0,
                record.provenance.source.clone(),
            )?);
        }
        record.entities = entities;
        record.references = sources.clone();
        let source_values: Vec<serde_json::Value> = sources
            .iter()
            .map(|id| serde_json::Value::String(id.to_string()))
            .collect();
        record.metadata.insert(
            DERIVES_FROM_KEY.to_string(),
            serde_json::Value::Array(source_values),
        );
        record.validate()?;

        proposals.push(PromotionProposal {
            record,
            sources,
            gist,
            evidence: PromotionEvidence {
                support: members.len(),
                min_support,
                topic: topic.clone(),
                token_frequencies,
            },
            topic,
        });
    }
    proposals.sort_by(|left, right| {
        left.topic
            .cmp(&right.topic)
            .then_with(|| left.record.id.as_str().cmp(right.record.id.as_str()))
    });
    Ok(proposals)
}
