//! Repeated-pattern extraction (6.1).
//!
//! A pattern is a signal that recurs across at least `policy.min_pattern_support`
//! distinct active records:
//!
//! * **entity pattern** — an indexed [`EntityKey`] present in the records;
//! * **tag pattern** — a tag slug present in the records.
//!
//! The claim text is a deterministic closed-format phrase naming the signal and
//! its count, the support list is the sorted record ids, and the evidence records
//! the kind, the required minimum support and the observed support. Patterns are
//! ordered by kind (`entity` before `tag`) then topic, independent of input
//! order. Pure: no clock, no I/O, no randomness.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{MemoryId, MemoryRecord, MemoryStatus};
use serde::{Deserialize, Serialize};

use crate::error::ConsolidationResult;
use crate::policy::ConsolidationPolicy;
use crate::promotion::slug;

/// Closed pattern vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatternKind {
    /// A repeated indexed entity key.
    Entity,
    /// A repeated tag slug.
    Tag,
}

impl PatternKind {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Entity => "entity",
            Self::Tag => "tag",
        }
    }
}

/// Evidence behind one pattern proposal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternEvidence {
    /// Pattern kind.
    pub kind: PatternKind,
    /// The minimum support the extraction required.
    pub min_support: usize,
    /// The observed number of supporting records.
    pub support: usize,
}

/// One extracted repeated pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternProposal {
    /// Pattern topic (the entity key or the tag slug).
    pub topic: String,
    /// Deterministic claim sentence.
    pub claim: String,
    /// Sorted ids of the supporting records.
    pub support: Vec<MemoryId>,
    /// Number of supporting records.
    pub count: usize,
    /// The evidence behind the pattern.
    pub evidence: PatternEvidence,
}

/// Extracts every repeated entity and tag pattern of the active records.
pub fn extract_patterns(
    records: &[MemoryRecord],
    policy: &ConsolidationPolicy,
) -> ConsolidationResult<Vec<PatternProposal>> {
    policy.validate()?;
    let mut active: Vec<&MemoryRecord> = records
        .iter()
        .filter(|record| record.status == MemoryStatus::Active)
        .collect();
    active.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));

    let mut entity_support: BTreeMap<String, BTreeSet<MemoryId>> = BTreeMap::new();
    let mut tag_support: BTreeMap<String, BTreeSet<MemoryId>> = BTreeMap::new();
    for record in &active {
        for key in &record.entities {
            entity_support
                .entry(key.as_str().to_string())
                .or_default()
                .insert(record.id.clone());
        }
        for tag in &record.tags {
            let slug = slug(tag);
            if slug.is_empty() {
                continue;
            }
            tag_support
                .entry(slug)
                .or_default()
                .insert(record.id.clone());
        }
    }

    let mut patterns = Vec::new();
    for (entity, ids) in entity_support {
        if ids.len() < policy.min_pattern_support {
            continue;
        }
        let count = ids.len();
        patterns.push(PatternProposal {
            claim: format!("entity {entity} recurs across {count} records"),
            topic: entity,
            support: ids.into_iter().collect(),
            count,
            evidence: PatternEvidence {
                kind: PatternKind::Entity,
                min_support: policy.min_pattern_support,
                support: count,
            },
        });
    }
    for (slug, ids) in tag_support {
        if ids.len() < policy.min_pattern_support {
            continue;
        }
        let count = ids.len();
        patterns.push(PatternProposal {
            claim: format!("topic {slug} recurs across {count} records"),
            topic: slug,
            support: ids.into_iter().collect(),
            count,
            evidence: PatternEvidence {
                kind: PatternKind::Tag,
                min_support: policy.min_pattern_support,
                support: count,
            },
        });
    }
    patterns.sort_by(|left, right| {
        left.evidence
            .kind
            .cmp(&right.evidence.kind)
            .then_with(|| left.topic.cmp(&right.topic))
    });
    Ok(patterns)
}
