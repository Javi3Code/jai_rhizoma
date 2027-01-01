//! Structural-Fidelity-style drift metric for consolidation cluster
//! integration (M1, `odd/tasks/absorption-promotion-2027-01.md` T1).
//!
//! The metric scores the **cluster-transition drift** a consolidation plan
//! introduces: how the input records and clusters are reassigned, merged,
//! split or promoted relative to the input structure. It is the local,
//! measurement-free counterpart of the Structural Fidelity Score idea
//! (citation `https://arxiv.org/abs/2612.34056`, class `experiment`, label
//! `documented` — paper claims stay paper claims, never local measurements).
//!
//! Definition (pure and total; no clock, no I/O, no randomness, no LLM):
//!
//! * The **input partition** is the crate's own [`cluster_related`] clustering
//!   of the active records under `policy`; every other active record is a
//!   singleton. Records the plan supersedes leave the structure.
//! * The **post-apply partition** starts from the input partition and applies
//!   only the structural proposals, in canonical plan order:
//!   a [`Proposal::Merge`] relabels the survivor and every absorbed record
//!   that is a member of the partition at processing time into one group;
//!   a [`Proposal::Promote`] regroups its source episodes under the derived
//!   record (a promotion consolidates its sources into the new gist);
//!   [`Proposal::Contradiction`], [`Proposal::Pattern`] and
//!   [`Proposal::Summary`] record rows without changing cluster structure.
//!   Introduced (derived) records — promotions whose record is not already
//!   active — are not partition members while proposals are processed: they
//!   enter the structure in a separate pass after every proposal, always as
//!   one group under their promotion. Because canonical order places merges
//!   before promotions, a merge proposal naming an introduced derived record
//!   can never absorb it; the derived record always keeps its promotion
//!   group. This mirrors the apply path, where such a merge is refused as a
//!   missing record (the promotion has not created it yet).
//! * The **drift** is the fraction of record pairs over the universe whose
//!   co-membership relation changed between the two partitions, in `[0, 1]`;
//!   the **structural fidelity** is `1 - drift`. An identical mapping is
//!   zero drift / full fidelity; a merge, a split or a promotion moves the
//!   score. With no pairs to compare (empty input, single record) the drift
//!   is `0.0` by definition.
//!
//! Determinism: every map and set is keyed by record id, clusters and
//! proposals are read in canonical order, and the result depends only on the
//! input sets — never on the order records or proposals were supplied. The
//! pair scan is O(n²) over the universe, the same asymptotic cost as
//! [`cluster_related`] itself.
//!
//! **Additive and reporting-only.** Nothing in the default `propose`,
//! `apply`, `revert`, journal or CLI/MCP contracts reads this metric; a plan
//! without structural proposals scores exactly zero drift.
//!
//! [`cluster_related`]: crate::relation::cluster_related
//! [`Proposal::Merge`]: crate::plan::Proposal::Merge
//! [`Proposal::Promote`]: crate::plan::Proposal::Promote
//! [`Proposal::Contradiction`]: crate::plan::Proposal::Contradiction
//! [`Proposal::Pattern`]: crate::plan::Proposal::Pattern
//! [`Proposal::Summary`]: crate::plan::Proposal::Summary

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{MemoryId, MemoryRecord, MemoryStatus};
use serde::{Deserialize, Serialize};

use crate::error::ConsolidationResult;
use crate::plan::{ConsolidationPlan, Proposal};
use crate::policy::ConsolidationPolicy;
use crate::relation::cluster_related;

/// The structural drift a consolidation plan introduces, with its counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    /// Cluster-transition drift in `[0, 1]`; `0.0` means full structural
    /// fidelity.
    pub drift: f64,
    /// Structural fidelity: `1.0 - drift`.
    pub fidelity: f64,
    /// Related clusters of the active records under the policy.
    pub input_clusters: usize,
    /// Input clusters whose surviving membership no longer matches the input
    /// label (reassigned, merged into or split by the plan, or removed from).
    pub transitioned_clusters: usize,
    /// Merge proposals that reassigned at least one active record.
    pub merged_groups: usize,
    /// Promotion proposals that regrouped at least one active source record.
    pub promoted_groups: usize,
    /// Active records the plan removes from the structure (supersession).
    pub removed_records: usize,
    /// Records the plan introduces (derived gists not already active).
    pub introduced_records: usize,
    /// Record pairs whose co-membership was compared over the universe.
    pub compared_pairs: usize,
    /// Compared pairs whose co-membership relation changed.
    pub pair_disagreements: usize,
}

/// Scores the cluster-transition drift the `plan` argument introduces over the
/// active records of `records` under `policy` (the policy the plan was proposed
/// under). Pure and deterministic: the plan, the records, the journal and the
/// store are only read, never written.
pub fn score_plan_drift(
    records: &[MemoryRecord],
    plan: &ConsolidationPlan,
    policy: &ConsolidationPolicy,
) -> ConsolidationResult<DriftReport> {
    policy.validate()?;
    let clusters = cluster_related(records, policy)?;

    let mut active: BTreeSet<MemoryId> = BTreeSet::new();
    for record in records {
        if record.status == MemoryStatus::Active {
            active.insert(record.id.clone());
        }
    }

    // Input partition: every active record starts as a singleton, then each
    // related cluster relabels its members (clusters are sorted by their first
    // member id, so the labels are canonical).
    let mut input_labels: BTreeMap<MemoryId, String> = BTreeMap::new();
    for record_id in &active {
        input_labels.insert(record_id.clone(), format!("s:{record_id}"));
    }
    for (index, cluster) in clusters.iter().enumerate() {
        let label = format!("c{index}");
        for member in &cluster.members {
            if active.contains(member) {
                input_labels.insert(member.clone(), label.clone());
            }
        }
    }

    // Post-apply partition: start from the input partition, then apply the
    // structural proposals in canonical plan order.
    let mut output_labels = input_labels.clone();
    let mut removed: BTreeSet<MemoryId> = BTreeSet::new();
    let mut introduced: BTreeSet<MemoryId> = BTreeSet::new();
    let mut merged_groups = 0_usize;
    let mut promoted_groups = 0_usize;

    let mut proposals = plan.proposals.clone();
    proposals.sort_by(|left, right| {
        left.rank()
            .cmp(&right.rank())
            .then_with(|| left.key().cmp(&right.key()))
    });
    for proposal in &proposals {
        match proposal {
            Proposal::Merge(merge) => {
                let label = format!("m:{}", merge.keep);
                let mut touched = false;
                for member in std::iter::once(&merge.keep).chain(merge.absorbed.iter()) {
                    if output_labels.contains_key(member) {
                        output_labels.insert(member.clone(), label.clone());
                        touched = true;
                    }
                }
                if touched {
                    merged_groups += 1;
                }
            }
            Proposal::Promote(promotion) => {
                let derived = promotion.record.id.clone();
                let label = format!("p:{derived}");
                let mut touched = false;
                for source in &promotion.sources {
                    if output_labels.contains_key(source) {
                        output_labels.insert(source.clone(), label.clone());
                        touched = true;
                    }
                }
                if touched {
                    promoted_groups += 1;
                }
                if !active.contains(&derived) {
                    introduced.insert(derived);
                }
            }
            Proposal::Supersede(supersede) => {
                if active.contains(&supersede.earlier) {
                    removed.insert(supersede.earlier.clone());
                }
            }
            Proposal::Contradiction(_) | Proposal::Pattern(_) | Proposal::Summary(_) => {}
        }
    }

    // Introduced derived records enter the structure as new units: a singleton
    // in the input structure, grouped under their promotion in the output.
    for derived in &introduced {
        input_labels
            .entry(derived.clone())
            .or_insert_with(|| format!("s:{derived}"));
        output_labels.insert(derived.clone(), format!("p:{derived}"));
    }

    let universe: Vec<MemoryId> = active
        .union(&introduced)
        .filter(|record_id| !removed.contains(*record_id))
        .cloned()
        .collect();

    let mut compared_pairs = 0_usize;
    let mut pair_disagreements = 0_usize;
    for (index, left) in universe.iter().enumerate() {
        for right in universe.iter().skip(index + 1) {
            compared_pairs += 1;
            let co_in = input_labels.get(left) == input_labels.get(right);
            let co_out = output_labels.get(left) == output_labels.get(right);
            if co_in != co_out {
                pair_disagreements += 1;
            }
        }
    }

    let drift = if compared_pairs == 0 {
        0.0
    } else {
        pair_disagreements as f64 / compared_pairs as f64
    };

    let mut transitioned_clusters = 0_usize;
    for cluster in &clusters {
        let Some(first) = cluster.members.first() else {
            continue;
        };
        let original = input_labels.get(first).map(String::as_str);
        let surviving: BTreeSet<&str> = cluster
            .members
            .iter()
            .filter(|member| !removed.contains(*member))
            .filter_map(|member| output_labels.get(member).map(String::as_str))
            .collect();
        let any_removed = cluster
            .members
            .iter()
            .any(|member| removed.contains(member));
        let unchanged = surviving.len() == 1 && surviving.iter().next().copied() == original;
        if any_removed || !unchanged {
            transitioned_clusters += 1;
        }
    }

    Ok(DriftReport {
        drift,
        fidelity: 1.0 - drift,
        input_clusters: clusters.len(),
        transitioned_clusters,
        merged_groups,
        promoted_groups,
        removed_records: removed.len(),
        introduced_records: introduced.len(),
        compared_pairs,
        pair_disagreements,
    })
}
