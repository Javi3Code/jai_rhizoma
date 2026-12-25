//! Related-memory clustering (6.1).
//!
//! Three deterministic signals are read from the injected domain records and the
//! retrieval crate's lexical layer (ADR-003 allows the `retrieval` edge):
//!
//! * **lexical** — shingle Jaccard similarity at or above
//!   `policy.similarity_threshold`, computed with
//!   [`rhizoma_retrieval::normalize_tokens`], [`rhizoma_retrieval::shingles`]
//!   and [`rhizoma_retrieval::jaccard`] (the audited dedup rule);
//! * **shared entity** — at least one indexed [`EntityKey`] in common;
//! * **temporal proximity** — record times within `policy.temporal_proximity_ms`
//!   or overlapping event-time windows.
//!
//! Two records are **related** when the lexical signal fires, or when both the
//! shared-entity and the temporal-proximity signals fire. A shared entity alone
//! is not enough: two memories about the same person a year apart are not one
//! cluster. Clusters close transitively (union-find) and carry the exact pair
//! evidence behind every edge, so a proposal without evidence cannot be built
//! from this pass.
//!
//! Pure and total: no clock, no I/O, no randomness; the input order never
//! changes the result (records are sorted by id before any comparison).

use std::collections::BTreeSet;

use rhizoma_domain::{EntityKey, MemoryId, MemoryRecord, MemoryStatus};
use serde::{Deserialize, Serialize};

use crate::error::{ConsolidationError, ConsolidationResult};
use crate::policy::ConsolidationPolicy;

/// One clustering signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelatedSignalKind {
    /// Shingle Jaccard similarity at or above the configured threshold.
    Lexical,
    /// At least one entity key in common.
    SharedEntity,
    /// Record times within the proximity window or overlapping event time.
    TemporalProximity,
}

impl RelatedSignalKind {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::SharedEntity => "shared_entity",
            Self::TemporalProximity => "temporal_proximity",
        }
    }
}

/// Evidence for one related pair (`left < right` by id).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairEvidence {
    /// Smaller record id.
    pub left: MemoryId,
    /// Larger record id.
    pub right: MemoryId,
    /// Shingle Jaccard similarity in `[0, 1]`.
    pub lexical_similarity: f64,
    /// Entity keys both records index.
    pub shared_entities: Vec<EntityKey>,
    /// Whether the temporal proximity signal fires.
    pub temporal_proximity: bool,
    /// Every signal that fired, in enum order.
    pub signals: Vec<RelatedSignalKind>,
}

/// One related cluster with its pair evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelatedCluster {
    /// Sorted member ids.
    pub members: Vec<MemoryId>,
    /// Evidence for every related pair inside the cluster.
    pub pairs: Vec<PairEvidence>,
    /// Highest lexical similarity among the cluster's pairs.
    pub max_similarity: f64,
    /// Union of the pair signals, in enum order.
    pub signals: Vec<RelatedSignalKind>,
}

/// Lexical shingle Jaccard similarity of two texts (audited dedup rule).
pub fn lexical_similarity(
    left: &str,
    right: &str,
    shingle_size: usize,
) -> ConsolidationResult<f64> {
    if shingle_size == 0 {
        return Err(ConsolidationError::InvalidPolicy(
            "shingle_size must be at least 1".to_string(),
        ));
    }
    let left_tokens = rhizoma_retrieval::normalize_tokens(left);
    let right_tokens = rhizoma_retrieval::normalize_tokens(right);
    let left_shingles = rhizoma_retrieval::shingles(&left_tokens, shingle_size)
        .map_err(|error| ConsolidationError::InvalidPolicy(format!("shingle window: {error}")))?;
    let right_shingles = rhizoma_retrieval::shingles(&right_tokens, shingle_size)
        .map_err(|error| ConsolidationError::InvalidPolicy(format!("shingle window: {error}")))?;
    Ok(rhizoma_retrieval::jaccard(&left_shingles, &right_shingles))
}

/// Whether two records are temporally proximate: record times within
/// `proximity_ms`, or overlapping event-time windows.
#[must_use]
pub fn temporal_proximity(left: &MemoryRecord, right: &MemoryRecord, proximity_ms: i64) -> bool {
    let left_ms = left.bi_temporal.record_time.millis();
    let right_ms = right.bi_temporal.record_time.millis();
    let gap = (left_ms - right_ms).abs();
    if gap <= proximity_ms {
        return true;
    }
    match (
        &left.bi_temporal.event_time,
        &right.bi_temporal.event_time,
    ) {
        (Some(left_time), Some(right_time)) => left_time.overlaps(right_time),
        _ => false,
    }
}

fn shared_entities(left: &MemoryRecord, right: &MemoryRecord) -> Vec<EntityKey> {
    left.entities
        .iter()
        .filter(|key| right.entities.contains(*key))
        .cloned()
        .collect()
}

/// Pair evidence between two records; `signals` is empty when they are unrelated.
pub(crate) fn pair_evidence(
    left: &MemoryRecord,
    right: &MemoryRecord,
    policy: &ConsolidationPolicy,
) -> ConsolidationResult<PairEvidence> {
    let lexical = lexical_similarity(&left.content, &right.content, policy.shingle_size)?;
    let shared = shared_entities(left, right);
    let temporal = temporal_proximity(left, right, policy.temporal_proximity_ms);
    let mut signals = Vec::new();
    if lexical >= policy.similarity_threshold {
        signals.push(RelatedSignalKind::Lexical);
    }
    if !shared.is_empty() {
        signals.push(RelatedSignalKind::SharedEntity);
    }
    if temporal {
        signals.push(RelatedSignalKind::TemporalProximity);
    }
    let related = signals.contains(&RelatedSignalKind::Lexical)
        || (!shared.is_empty() && temporal);
    Ok(PairEvidence {
        left: left.id.clone(),
        right: right.id.clone(),
        lexical_similarity: lexical,
        shared_entities: shared,
        temporal_proximity: temporal,
        signals: if related { signals } else { Vec::new() },
    })
}

fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// Clusters the active records of `records` that share at least `policy.min_cluster`
/// members under the documented signal rule.
pub fn cluster_related(
    records: &[MemoryRecord],
    policy: &ConsolidationPolicy,
) -> ConsolidationResult<Vec<RelatedCluster>> {
    policy.validate()?;
    let mut active: Vec<&MemoryRecord> = records
        .iter()
        .filter(|record| record.status == MemoryStatus::Active)
        .collect();
    active.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));

    let count = active.len();
    if count < policy.min_cluster.max(2) {
        return Ok(Vec::new());
    }

    let mut parent: Vec<usize> = (0..count).collect();
    let mut evidence: Vec<PairEvidence> = Vec::new();
    let mut related_pairs: Vec<(usize, usize)> = Vec::new();
    for left in 0..count {
        for right in (left + 1)..count {
            let pair = pair_evidence(active[left], active[right], policy)?;
            if !pair.signals.is_empty() {
                related_pairs.push((left, right));
                evidence.push(pair);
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

    let mut clusters = Vec::new();
    for members in members_by_root {
        if members.len() < policy.min_cluster {
            continue;
        }
        let member_ids: BTreeSet<&str> = members
            .iter()
            .map(|index| active[*index].id.as_str())
            .collect();
        let mut pairs: Vec<PairEvidence> = evidence
            .iter()
            .filter(|pair| {
                member_ids.contains(pair.left.as_str()) && member_ids.contains(pair.right.as_str())
            })
            .cloned()
            .collect();
        pairs.sort_by(|left, right| {
            (left.left.as_str(), left.right.as_str())
                .cmp(&(right.left.as_str(), right.right.as_str()))
        });
        let mut signals: BTreeSet<RelatedSignalKind> = BTreeSet::new();
        let mut max_similarity = 0.0_f64;
        for pair in &pairs {
            signals.extend(pair.signals.iter().copied());
            if pair.lexical_similarity > max_similarity {
                max_similarity = pair.lexical_similarity;
            }
        }
        clusters.push(RelatedCluster {
            members: members
                .iter()
                .map(|index| active[*index].id.clone())
                .collect(),
            pairs,
            max_similarity,
            signals: signals.into_iter().collect(),
        });
    }
    clusters.sort_by(|left, right| {
        left.members
            .first()
            .map(|id| id.as_str())
            .cmp(&right.members.first().map(|id| id.as_str()))
    });
    Ok(clusters)
}
