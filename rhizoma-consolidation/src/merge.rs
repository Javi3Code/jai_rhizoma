//! Duplicate merge proposals and fusion with preserved provenance (6.1).
//!
//! The duplicate decision is the audited dedup rule, composed from
//! `rhizoma-retrieval` (`rhizoma_retrieval::find_duplicates`, `DedupConfig`,
//! `DedupCandidate`): the pool is the scope's active records ordered by id, each
//! record's ordering key is its `importance`, and the survivor is the highest
//! `importance` with ties broken by id ascending (arrival order in the sorted
//! pool). The evidence records the exact similarity, threshold and window size
//! the decision used; a proposal without evidence is refused at apply time when
//! `require_evidence` is set.
//!
//! Fusion never discards a source: the fused content joins every distinct source
//! content in id order, `references` names every absorbed record, each absorbed
//! record's `SourceRef` is kept as a `Merge` contribution, every absorbed record
//! gets a `ConsolidatedInto` edge to the survivor, and `metadata.derives_from`
//! lists every source id.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{
    AgentId, Contribution, MemoryId, MemoryRecord, OpKind, Relation, RelationKind, Timestamp,
};
use rhizoma_retrieval::{DedupCandidate, DedupConfig, DuplicateGroup, find_duplicates};
use serde::{Deserialize, Serialize};

use crate::error::{ConsolidationError, ConsolidationResult};
use crate::policy::ConsolidationPolicy;
use crate::relation::RelatedSignalKind;

/// Tag every consolidated record carries.
pub const CONSOLIDATED_TAG: &str = "consolidated";
/// Metadata key naming the source record ids of a derived record.
pub const DERIVES_FROM_KEY: &str = "derives_from";

/// The evidence behind one merge proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeEvidence {
    /// Highest Jaccard similarity between the survivor and an absorbed record.
    pub similarity: f64,
    /// The threshold the decision was taken at.
    pub threshold: f64,
    /// Tokens per shingle window the similarity was computed with.
    pub shingle_size: usize,
    /// Signals that supported the decision.
    pub signals: Vec<RelatedSignalKind>,
}

/// One duplicate-fusion proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeProposal {
    /// Record that survives the merge.
    pub keep: MemoryId,
    /// Records absorbed into `keep`, sorted by id.
    pub absorbed: Vec<MemoryId>,
    /// Every source (survivor included), sorted by id.
    pub sources: Vec<MemoryId>,
    /// Fused content preserving every distinct source content.
    pub fused_content: String,
    /// The evidence behind the proposal.
    pub evidence: MergeEvidence,
}

/// Proposes one merge per duplicate group of the active records.
pub fn propose_merges(
    records: &[MemoryRecord],
    policy: &ConsolidationPolicy,
) -> ConsolidationResult<Vec<MergeProposal>> {
    policy.validate()?;
    let mut active: Vec<&MemoryRecord> = records
        .iter()
        .filter(|record| record.status == rhizoma_domain::MemoryStatus::Active)
        .collect();
    active.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));
    if active.len() < 2 {
        return Ok(Vec::new());
    }
    let candidates: Vec<DedupCandidate> = active
        .iter()
        .map(|record| DedupCandidate {
            id: record.id.clone(),
            content: record.content.clone(),
            hybrid_score: record.importance,
        })
        .collect();
    let config = DedupConfig::new(policy.similarity_threshold, policy.shingle_size)
        .map_err(|error| ConsolidationError::InvalidPolicy(format!("dedup knobs: {error}")))?;
    let groups: Vec<DuplicateGroup> = find_duplicates(&candidates, &config)
        .map_err(|error| ConsolidationError::InvalidPolicy(format!("dedup knobs: {error}")))?;

    let content_by_id: BTreeMap<&str, &str> = active
        .iter()
        .map(|record| (record.id.as_str(), record.content.as_str()))
        .collect();

    let mut proposals = Vec::with_capacity(groups.len());
    for group in groups {
        let mut sources: Vec<MemoryId> = group.suppressed_ids.clone();
        sources.push(group.winner_id.clone());
        sources.sort_by(|left, right| left.as_str().cmp(right.as_str()));
        let mut absorbed: Vec<MemoryId> = group.suppressed_ids.clone();
        absorbed.sort_by(|left, right| left.as_str().cmp(right.as_str()));
        let fused_content = fuse_content(&sources, &content_by_id);
        proposals.push(MergeProposal {
            keep: group.winner_id,
            absorbed,
            sources,
            fused_content,
            evidence: MergeEvidence {
                similarity: group.similarity,
                threshold: policy.similarity_threshold,
                shingle_size: policy.shingle_size,
                signals: vec![RelatedSignalKind::Lexical],
            },
        });
    }
    proposals.sort_by(|left, right| left.keep.as_str().cmp(right.keep.as_str()));
    Ok(proposals)
}

fn fuse_content(sources: &[MemoryId], content_by_id: &BTreeMap<&str, &str>) -> String {
    let mut distinct: Vec<&str> = Vec::new();
    for source in sources {
        if let Some(content) = content_by_id.get(source.as_str()) {
            let trimmed = content.trim();
            if !trimmed.is_empty() && !distinct.contains(&trimmed) {
                distinct.push(trimmed);
            }
        }
    }
    distinct.join("\n")
}

/// Fuses `absorbed` into `keep`, preserving every source's content, references
/// and provenance. The returned record is validated and stamped at `now`.
pub fn fuse_records(
    keep: &MemoryRecord,
    absorbed: &[&MemoryRecord],
    evidence: &MergeEvidence,
    actor: &AgentId,
    now: Timestamp,
) -> ConsolidationResult<MemoryRecord> {
    let mut ordered: BTreeMap<&str, &MemoryRecord> = BTreeMap::new();
    ordered.insert(keep.id.as_str(), keep);
    for record in absorbed {
        ordered.insert(record.id.as_str(), record);
    }
    let ids: Vec<MemoryId> = ordered.values().map(|record| record.id.clone()).collect();

    let content_by_id: BTreeMap<&str, &str> = ordered
        .values()
        .map(|record| (record.id.as_str(), record.content.as_str()))
        .collect();
    let fused_content = fuse_content(&ids, &content_by_id);

    let weight = if evidence.similarity.is_finite() {
        evidence.similarity.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut fused = keep.clone();
    fused.content = fused_content;
    fused.tags = keep.tags.clone();
    for record in absorbed {
        fused.tags.extend(record.tags.iter().cloned());
    }
    fused.tags.insert(CONSOLIDATED_TAG.to_string());
    fused.tags.insert(keep.id.to_string());
    fused.entities = keep.entities.clone();
    for record in absorbed {
        fused.entities.extend(record.entities.iter().cloned());
    }

    let mut reference_set: BTreeSet<MemoryId> = keep.references.iter().cloned().collect();
    for record in absorbed {
        reference_set.insert(record.id.clone());
    }
    fused.references = reference_set.into_iter().collect();

    let mut relations = keep.relations.clone();
    for record in absorbed {
        let exists = relations.iter().any(|relation| {
            relation.from == record.id
                && relation.to == keep.id
                && relation.kind == RelationKind::ConsolidatedInto
        });
        if !exists {
            relations.push(Relation::new(
                record.id.clone(),
                keep.id.clone(),
                RelationKind::ConsolidatedInto,
                weight,
                keep.provenance.source.clone(),
            )?);
        }
    }
    fused.relations = relations;

    for record in absorbed {
        fused.provenance.contributions.push(Contribution::new(
            actor.clone(),
            now,
            OpKind::Merge,
            Some(record.provenance.source.clone()),
        ));
    }

    let source_ids: Vec<serde_json::Value> = ids
        .iter()
        .map(|id| serde_json::Value::String(id.to_string()))
        .collect();
    fused.metadata.insert(
        DERIVES_FROM_KEY.to_string(),
        serde_json::Value::Array(source_ids),
    );

    fused.updated_at = now;
    fused.bi_temporal.record_time = now;
    fused.validate()?;
    Ok(fused)
}
