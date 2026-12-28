//! Longitudinal evaluation of one stable query (task T5, S1).
//!
//! A pure helper over caller-labelled chronological checkpoints of ONE stable
//! query. Each checkpoint carries the ranked identifiers returned, the measured
//! token count of the evaluated context, and an explicit label for every
//! tracked fact at that reference time. The evaluator never infers a label, a
//! fact or a denominator from unlabeled data: every ratio is computed from
//! explicit counts, a zero denominator yields `None`, and no result is ever
//! non-finite. Synthetic fixtures only — these numbers measure caller-labelled
//! scenarios, never a production corpus.
//!
//! Metrics, per checkpoint and cutoff `k` (the first `k` ranked positions;
//! duplicate identifiers occupy their positions, count once and never pull in
//! hits beyond `k`):
//!
//! - **recall@k** — distinct identifiers labelled [`FactLabel::Relevant`] among
//!   the first `k` positions divided by every fact labelled Relevant at this
//!   reference time. `None` when no fact is labelled Relevant.
//! - **contradictory hits at k** — distinct identifiers labelled
//!   [`FactLabel::Contradictory`] among the first `k` positions, and their
//!   ratio over the distinct hits at `k` (`None` when nothing was returned).
//! - **forgetting rate** — of the previous checkpoint's relevant top-`k` hits
//!   still labelled Relevant now, the fraction missing from the current top
//!   `k`. Retired, newly relevant and unlabelled facts never enter this
//!   comparison. `None` if no eligible previous hit exists.
//! - **relevant hits per 1,000 supplied tokens** — relevant hits at `k` scaled
//!   by the measured tokens of the evaluated context. `None` when zero tokens
//!   were supplied.
//!
//! Identifiers are validated at the boundary with [`rhizoma_domain::MemoryId`]
//! (ADR-011): blank, oversized or control-character values are rejected.
//! Checkpoint instants must be strictly increasing; a fact labelled twice in
//! one checkpoint is ambiguous and rejected. A returned hit without a label at
//! its reference time is unknown: it counts as returned, never as relevant or
//! contradictory.
//!
//! ```
//! use rhizoma_retrieval::evaluation::{
//!     Checkpoint, FactLabel, FactLabelEntry, evaluate_checkpoints,
//! };
//!
//! let checkpoints = vec![
//!     Checkpoint {
//!         at_ms: 1_000,
//!         hits: vec!["m1".into(), "m2".into()],
//!         supplied_tokens: 2_000,
//!         labels: vec![
//!             FactLabelEntry { id: "m1".into(), label: FactLabel::Relevant },
//!             FactLabelEntry { id: "m2".into(), label: FactLabel::Relevant },
//!             FactLabelEntry { id: "m3".into(), label: FactLabel::Relevant },
//!         ],
//!     },
//!     Checkpoint {
//!         at_ms: 2_000,
//!         hits: vec!["m1".into()],
//!         supplied_tokens: 1_000,
//!         labels: vec![
//!             FactLabelEntry { id: "m1".into(), label: FactLabel::Relevant },
//!             FactLabelEntry { id: "m2".into(), label: FactLabel::Relevant },
//!             FactLabelEntry { id: "m3".into(), label: FactLabel::Retired },
//!         ],
//!     },
//! ];
//!
//! let evals = evaluate_checkpoints(&checkpoints, 5).unwrap();
//! // cp1: 2 of 3 labelled relevant facts returned -> recall 2/3.
//! assert_eq!(evals[0].recall_at_k, Some(2.0 / 3.0));
//! // cp2: m2 still relevant but no longer returned; m3 retired and excluded
//! // -> forgetting 1/2.
//! assert_eq!(evals[1].forgetting_rate, Some(0.5));
//! ```

use std::collections::{HashMap, HashSet};

use rhizoma_domain::MemoryId;
use serde::{Deserialize, Serialize};

use crate::error::{RetrievalError, RetrievalResult};

/// The caller's explicit label for a tracked fact at one checkpoint reference
/// time. Labels never change implicitly: only the caller re-labels a fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FactLabel {
    /// The fact is relevant to the stable query at this reference time.
    Relevant,
    /// The fact exists but is not relevant at this reference time.
    Irrelevant,
    /// The fact explicitly contradicts the stable query at this reference time.
    Contradictory,
    /// The fact has been retired; excluded from the forgetting denominator.
    Retired,
}

/// One explicit label entry: a fact and the caller's label for it at one
/// reference time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactLabelEntry {
    /// The labelled fact identifier.
    pub id: String,
    /// The caller's explicit label.
    pub label: FactLabel,
}

/// One caller-labelled checkpoint of the stable query: the ranked hits
/// returned, the measured tokens of the evaluated context, and the explicit
/// labels of every tracked fact at this reference time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Reference time in milliseconds; strictly increasing across checkpoints.
    pub at_ms: i64,
    /// Ranked identifiers returned for the stable query. Duplicates occupy
    /// their positions but never count twice.
    pub hits: Vec<String>,
    /// Measured token count of the evaluated context at this reference time.
    pub supplied_tokens: u64,
    /// Explicit label of every tracked fact at this reference time. A fact
    /// without a label here is unknown and never inferred.
    pub labels: Vec<FactLabelEntry>,
}

/// Auditable counts and optional ratios for one checkpoint at one cutoff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointEvaluation {
    /// Reference time of the evaluated checkpoint.
    pub at_ms: i64,
    /// Cutoff used for this evaluation.
    pub k: usize,
    /// Measured token count of the evaluated context.
    pub supplied_tokens: u64,
    /// Distinct identifiers among the first `k` ranked positions.
    pub distinct_hits_at_k: usize,
    /// Distinct identifiers labelled [`FactLabel::Relevant`] among the first
    /// `k` ranked positions.
    pub relevant_at_k: usize,
    /// Distinct identifiers labelled [`FactLabel::Contradictory`] among the
    /// first `k` ranked positions.
    pub contradictory_at_k: usize,
    /// Facts labelled Relevant at this reference time (recall denominator).
    pub relevant_total: usize,
    /// `relevant_at_k / relevant_total`; `None` when `relevant_total` is zero.
    pub recall_at_k: Option<f64>,
    /// `contradictory_at_k / distinct_hits_at_k`; `None` when nothing was
    /// returned within `k`.
    pub contradiction_rate: Option<f64>,
    /// Previous relevant top-k hits still labelled Relevant (forgetting denominator).
    pub still_relevant_facts: usize,
    /// Of those, the ones absent from this top-k (forgetting
    /// numerator).
    pub forgotten_facts: usize,
    /// `forgotten_facts / still_relevant_facts`; `None` for the first
    /// checkpoint or an empty denominator.
    pub forgetting_rate: Option<f64>,
    /// `relevant_at_k * 1000 / supplied_tokens`; `None` when zero tokens were
    /// supplied.
    pub relevant_per_1k_tokens: Option<f64>,
}

/// Evaluate one stable query over chronological labelled checkpoints at cutoff
/// `k`. Returns one [`CheckpointEvaluation`] per checkpoint, in input order.
///
/// Rejects `k = 0`, duplicate or out-of-order instants, ambiguous labels (a
/// fact labelled twice in one checkpoint) and invalid identifiers; see the
/// module documentation for the exact metric definitions.
pub fn evaluate_checkpoints(
    checkpoints: &[Checkpoint],
    k: usize,
) -> RetrievalResult<Vec<CheckpointEvaluation>> {
    if k == 0 {
        return Err(RetrievalError::InvalidRequest(
            "k must be positive".to_string(),
        ));
    }
    let mut evaluations = Vec::with_capacity(checkpoints.len());
    let mut previous_relevant = HashSet::<MemoryId>::new();
    for (index, checkpoint) in checkpoints.iter().enumerate() {
        if index > 0 && checkpoint.at_ms <= checkpoints[index - 1].at_ms {
            return Err(RetrievalError::InvalidRequest(format!(
                "checkpoint instants must be strictly increasing, got {} after {}",
                checkpoint.at_ms,
                checkpoints[index - 1].at_ms
            )));
        }
        let labels = label_map(&checkpoint.labels, checkpoint.at_ms)?;
        let mut top = HashSet::new();
        for (rank, raw) in checkpoint.hits.iter().enumerate() {
            let id = validate_id(raw)?;
            if rank < k {
                top.insert(id);
            }
        }
        let relevant_total = labels
            .values()
            .filter(|label| **label == FactLabel::Relevant)
            .count();
        let relevant_at_k = top
            .iter()
            .filter(|id| labels.get(*id) == Some(&FactLabel::Relevant))
            .count();
        let contradictory_at_k = top
            .iter()
            .filter(|id| labels.get(*id) == Some(&FactLabel::Contradictory))
            .count();
        previous_relevant.retain(|id| labels.get(id) == Some(&FactLabel::Relevant));
        let still_relevant_facts = previous_relevant.len();
        let forgotten_facts = previous_relevant.difference(&top).count();
        evaluations.push(CheckpointEvaluation {
            at_ms: checkpoint.at_ms,
            k,
            supplied_tokens: checkpoint.supplied_tokens,
            distinct_hits_at_k: top.len(),
            relevant_at_k,
            contradictory_at_k,
            relevant_total,
            recall_at_k: non_zero_ratio(relevant_at_k, relevant_total),
            contradiction_rate: non_zero_ratio(contradictory_at_k, top.len()),
            still_relevant_facts,
            forgotten_facts,
            forgetting_rate: non_zero_ratio(forgotten_facts, still_relevant_facts),
            relevant_per_1k_tokens: if checkpoint.supplied_tokens > 0 {
                Some(relevant_at_k as f64 * 1000.0 / checkpoint.supplied_tokens as f64)
            } else {
                None
            },
        });
        top.retain(|id| labels.get(id) == Some(&FactLabel::Relevant));
        previous_relevant = top;
    }
    Ok(evaluations)
}

/// `numerator / denominator`, or `None` when the denominator is zero. Counts
/// are finite and the denominator is guarded, so the result is always finite.
fn non_zero_ratio(numerator: usize, denominator: usize) -> Option<f64> {
    if denominator == 0 {
        None
    } else {
        Some(numerator as f64 / denominator as f64)
    }
}

/// Build the label map of one checkpoint, rejecting a fact labelled twice.
fn label_map(
    labels: &[FactLabelEntry],
    at_ms: i64,
) -> RetrievalResult<HashMap<MemoryId, FactLabel>> {
    let mut map = std::collections::HashMap::new();
    for entry in labels {
        let id = validate_id(&entry.id)?;
        if map.insert(id, entry.label).is_some() {
            return Err(RetrievalError::InvalidRequest(format!(
                "ambiguous label: fact {} labelled twice at {}",
                entry.id, at_ms
            )));
        }
    }
    Ok(map)
}

/// Validate one identifier at the evaluation boundary (ADR-011 rules via
/// [`MemoryId::new`]).
fn validate_id(raw: &str) -> RetrievalResult<MemoryId> {
    MemoryId::new(raw)
        .map_err(|err| RetrievalError::InvalidRequest(format!("invalid memory id {raw:?}: {err}")))
}
