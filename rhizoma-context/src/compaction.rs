//! Structure-aware context compaction, migrated from the audited
//! `src/rhizoma/context/context_compaction.py`.
//!
//! Two documented modes:
//!
//! - [`CompactionMode::Deterministic`] delegates to the plain packing
//!   ([`crate::build_context`]) on the same items and budget and carries its
//!   bundle unchanged, plus an empty compaction record. For the same inputs it
//!   is byte-identical to the plain builder.
//! - [`CompactionMode::StructureAware`] runs the three-level deterministic
//!   ladder: the budget usage is measured by the packed cost of the candidate
//!   set; above [`TAU_SOFT`] the compactable items are replaced by their gist
//!   derived through the episode->gist derivation ([`crate::gist`]) — never an
//!   invented summary — recording each gist with its `source_ids`; still above
//!   [`TAU_HARD`] the remaining compactable detail is pruned deterministically.
//!   Pinned, canonical and protected items are never compacted.
//!
//! The three named mechanisms, each recorded in the result:
//!
//! - `summarised` — gist replacements, one entry per derived schema carrying
//!   `id`, `topic`, `gist`, `source_ids` and `token_count`;
//! - `pruned` — compactable items dropped to fit the budget, each carrying
//!   `id`, `kind`, `reason` (`budget` or `duplicate`) and `source_ids`;
//! - `retracted` — items the bi-temporal invalidation reading says are
//!   invalidated: recorded, never deleted, one entry per invalidated id, the
//!   last binding decision winning, ordered by id asc. The lexical verdicts
//!   come from `rhizoma-intelligence` ([`rhizoma_intelligence::classify_pair`]);
//!   the event-time window composition that turns a bare value difference into
//!   a succession is the caller's job and lives here.
//!
//! Classification rule, stated. Every item is exactly one of:
//!
//! - `pinned` — the item is flagged pinned or its id is in
//!   [`CompactionConfig::pinned`];
//! - `canonical` — it carries one of the two audited canonical signals: a
//!   `schema:` identifier (a derived gist is canonical by construction) or a
//!   durable provenance source (`knowledge`, `ontology`);
//! - `compactable` — its kind (read from `kind`, falling back to `layer`,
//!   trimmed and lowercased) is in [`CompactionConfig::compactable_kinds`];
//! - `protected` — everything else. An item declaring no kind is protected:
//!   compaction never guesses.
//!
//! Degenerate budgets mirror the audited builder: a zero budget yields empty
//! text, empty items, every candidate reported in `dropped` with reason
//! `budget`, zero usage and level `0` (the retraction record is
//! budget-independent and still computed).

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{ConflictVerdict, MemoryId, RelationKind};
use rhizoma_intelligence::{ClaimFeatures, classify_pair, extract_claim_features};
use serde::{Deserialize, Serialize};

use crate::error::{ContextError, ContextResult};
use crate::gist::{EpisodeRow, SchemaRecord, derive_schemas};
use crate::item::ContextItem;
use crate::packing::{
    ContextBundle, DropReason, DroppedItem, PackConfig, build_context_with, pack_with,
};
use crate::tokens::{HeuristicTokenCounter, TokenBudget, TokenCounter};

/// Above this budget usage the compactable detail collapses to gists.
pub const TAU_SOFT: f64 = 0.9;

/// Still above this budget usage the remaining compactable detail is pruned.
pub const TAU_HARD: f64 = 1.0;

/// The default compactable kind vocabulary (the audited default `("episode",)`).
pub const DEFAULT_COMPACTABLE_KINDS: [&str; 1] = ["episode"];

/// The kind given to a derived gist item.
pub const GIST_KIND: &str = "gist";

/// The two documented compaction modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionMode {
    /// Plain packing, byte-identical to [`crate::build_context`].
    Deterministic,
    /// The `TAU_SOFT`/`TAU_HARD` ladder with gists, pruning and retraction.
    StructureAware,
}

impl CompactionMode {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::StructureAware => "structure_aware",
        }
    }

    /// Parses one of the two documented mode names.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidConfiguration`] with the audited refusal
    /// message for any other value.
    pub fn parse(raw: &str) -> ContextResult<Self> {
        match raw {
            "deterministic" => Ok(Self::Deterministic),
            "structure_aware" => Ok(Self::StructureAware),
            other => Err(ContextError::InvalidConfiguration(format!(
                "compact_context mode must be 'deterministic' or 'structure_aware', got {other:?}"
            ))),
        }
    }
}

/// Compaction configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionConfig {
    /// The mode; [`CompactionMode::StructureAware`] by default.
    pub mode: CompactionMode,
    /// Kinds eligible for gist replacement and pruning (`episode` by default).
    pub compactable_kinds: Vec<String>,
    /// Item ids that are pinned: never compacted, never pruned.
    pub pinned: Vec<String>,
    /// The instant the bi-temporal reading is taken at, when the caller pins
    /// one. The compaction record drops the clock-derived transaction stamp, so
    /// the recorded set is data-derived and byte-identical for identical input.
    pub now_ms: Option<i64>,
    /// Whether sections carry their `ID:` line (mirrors the builder).
    pub include_ids: bool,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            mode: CompactionMode::StructureAware,
            compactable_kinds: DEFAULT_COMPACTABLE_KINDS
                .iter()
                .map(|kind| (*kind).to_string())
                .collect(),
            pinned: Vec::new(),
            now_ms: None,
            include_ids: true,
        }
    }
}

/// One gist replacement recorded by level 1 of the ladder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryRecord {
    /// The derived gist identifier, `schema:<slug>`.
    pub id: MemoryId,
    /// The group's lexicographically smallest raw tag.
    pub topic: String,
    /// The derived gist.
    pub gist: String,
    /// Sorted ids of the episodes the gist was derived from.
    pub source_ids: Vec<MemoryId>,
    /// The gist's token count.
    pub token_count: usize,
}

/// One compactable item dropped by the ladder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunedEntry {
    /// The pruned item's identifier, when it carried one.
    pub id: Option<MemoryId>,
    /// The item's declared kind (the gist kind for a derived gist).
    pub kind: Option<String>,
    /// Why it was dropped.
    pub reason: DropReason,
    /// Derivation provenance when the item is a gist.
    pub source_ids: Vec<MemoryId>,
}

/// One invalidated item recorded by the bi-temporal reading. Recorded, never
/// deleted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetractedEntry {
    /// The earlier memory whose window closes.
    pub id: MemoryId,
    /// The binding verdict: `contradiction` or `temporal_change`.
    pub kind: ConflictVerdict,
    /// The relation the verdict records, when it records one.
    pub relation: Option<RelationKind>,
    /// The later memory that supersedes it.
    pub superseded_by: MemoryId,
    /// `1.0` exactly when the verdict binds state (the audited weight).
    pub weight: f64,
    /// The earlier memory's `created_at`, when it carried one.
    pub valid_at_ms: Option<i64>,
    /// The later memory's `created_at`, when it carried one.
    pub invalid_at_ms: Option<i64>,
}

/// What the ladder did: the three named mechanisms plus the reached level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionRecord {
    /// Gist replacements (level 1).
    pub summarised: Vec<SummaryRecord>,
    /// Compactable detail dropped (level 2).
    pub pruned: Vec<PrunedEntry>,
    /// Bi-temporal invalidation entries (recorded at every level).
    pub retracted: Vec<RetractedEntry>,
    /// `0` (no compaction needed), `1` (gists replaced) or `2` (pruning ran).
    pub level: u8,
}

impl CompactionRecord {
    /// The empty record of a mode that ran no ladder step.
    #[must_use]
    pub fn empty(level: u8) -> Self {
        Self {
            summarised: Vec::new(),
            pruned: Vec::new(),
            retracted: Vec::new(),
            level,
        }
    }
}

/// The compaction result: the mode, the assembled packet and the compaction
/// record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionResult {
    /// The mode the call ran in.
    pub mode: CompactionMode,
    /// The assembled packet (byte-identical to plain packing in deterministic
    /// mode).
    pub bundle: ContextBundle,
    /// The ladder record (empty at level 0 in deterministic mode).
    pub compaction: CompactionRecord,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Pinned,
    Canonical,
    Compactable,
    Protected,
}

fn validate_config(config: &CompactionConfig) -> ContextResult<(BTreeSet<String>, BTreeSet<String>)> {
    for kind in &config.compactable_kinds {
        if kind.trim().is_empty() {
            return Err(ContextError::InvalidConfiguration(format!(
                "compact_context compactable_kinds must be a sequence of non-empty strings, got {kind:?}"
            )));
        }
    }
    for pinned in &config.pinned {
        if pinned.trim().is_empty() {
            return Err(ContextError::InvalidConfiguration(format!(
                "compact_context pinned must be a sequence of non-empty strings, got {pinned:?}"
            )));
        }
    }
    let kinds: BTreeSet<String> = config
        .compactable_kinds
        .iter()
        .map(|kind| kind.trim().to_lowercase())
        .collect();
    let pinned: BTreeSet<String> = config.pinned.iter().cloned().collect();
    Ok((kinds, pinned))
}

fn classify(item: &ContextItem, pinned_ids: &BTreeSet<String>, kinds: &BTreeSet<String>) -> Class {
    if item.pinned
        || item
            .id
            .as_ref()
            .is_some_and(|id| pinned_ids.contains(id.as_str()))
    {
        return Class::Pinned;
    }
    if item.is_canonical() {
        return Class::Canonical;
    }
    if let Some(kind) = item.kind_of() {
        if kinds.contains(&kind) {
            return Class::Compactable;
        }
    }
    Class::Protected
}

fn is_pinned_for(pinned_ids: &BTreeSet<String>) -> impl Fn(&ContextItem) -> bool + '_ {
    move |item: &ContextItem| {
        item.pinned
            || item
                .id
                .as_ref()
                .is_some_and(|id| pinned_ids.contains(id.as_str()))
    }
}

fn packed_usage(items: &[ContextItem], counter: &dyn TokenCounter, config: &PackConfig) -> usize {
    build_context_with(items, TokenBudget::unbounded(), counter, config).tokens_used
}

fn derivation_rows(compactable_items: &[&ContextItem]) -> Vec<EpisodeRow> {
    let mut rows: Vec<EpisodeRow> = Vec::new();
    let mut seen: BTreeSet<MemoryId> = BTreeSet::new();
    for item in compactable_items {
        let Some(id) = &item.id else { continue };
        if item.title.trim().is_empty() {
            continue;
        }
        if !seen.insert(id.clone()) {
            continue;
        }
        rows.push(EpisodeRow {
            id: id.clone(),
            title: item.title.clone(),
            content: item.content.clone(),
            tags: item.tags.clone(),
        });
    }
    rows
}

fn gist_item(schema: &SchemaRecord) -> ContextItem {
    ContextItem::new(schema.gist.clone())
        .with_id(schema.id.clone())
        .with_title(schema.topic.clone())
        .with_kind(GIST_KIND)
        .with_source_ids(schema.source_ids.clone())
}

fn join_non_empty(parts: [&str; 2]) -> String {
    parts
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Compacts `items` into `budget` with the default heuristic token counter.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] when `compactable_kinds` or
/// `pinned` carries a blank entry.
pub fn compact_context(
    items: &[ContextItem],
    budget: TokenBudget,
    config: &CompactionConfig,
) -> ContextResult<CompactionResult> {
    compact_context_with(items, budget, config, &HeuristicTokenCounter)
}

/// Compacts `items` into `budget` with an injected token counter.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] when `compactable_kinds` or
/// `pinned` carries a blank entry.
pub fn compact_context_with(
    items: &[ContextItem],
    budget: TokenBudget,
    config: &CompactionConfig,
    counter: &dyn TokenCounter,
) -> ContextResult<CompactionResult> {
    let (kinds, pinned_ids) = validate_config(config)?;
    let pack_config = PackConfig {
        include_ids: config.include_ids,
    };

    if config.mode == CompactionMode::Deterministic {
        // The plain packing, called on the same items and budget: the
        // byte-identical differential pin.
        return Ok(CompactionResult {
            mode: CompactionMode::Deterministic,
            bundle: build_context_with(items, budget, counter, &pack_config),
            compaction: CompactionRecord::empty(0),
        });
    }

    let retracted = retracted_records(items);
    let max_tokens = budget.max_tokens();
    let pinned_pred = is_pinned_for(&pinned_ids);

    if max_tokens == 0 {
        // The degenerate budget: every non-pinned candidate is reported
        // dropped with reason budget, pinned items are still kept, level 0
        // and the budget-independent retraction record still computed.
        let bundle = pack_with(items, budget, counter, &pack_config, &pinned_pred);
        return Ok(CompactionResult {
            mode: CompactionMode::StructureAware,
            bundle,
            compaction: CompactionRecord {
                summarised: Vec::new(),
                pruned: Vec::new(),
                retracted,
                level: 0,
            },
        });
    }
    let classes: Vec<Class> = items
        .iter()
        .map(|item| classify(item, &pinned_ids, &kinds))
        .collect();
    let usage = packed_usage(items, counter, &pack_config);

    let mut summarised: Vec<SummaryRecord> = Vec::new();
    let mut pruned: Vec<PrunedEntry> = Vec::new();
    let mut level: u8 = 0;
    let mut working: Vec<ContextItem> = items.to_vec();
    let mut working_classes: Vec<Class> = classes.clone();

    if usage as f64 > TAU_SOFT * max_tokens as f64 {
        level = 1;
        // Level 1: the compactable detail collapses to gists through the
        // derivation -- never an invented summary.
        let compactable_items: Vec<&ContextItem> = items
            .iter()
            .zip(&classes)
            .filter(|(_, class)| **class == Class::Compactable)
            .map(|(item, _)| item)
            .collect();
        let schemas = derive_schemas(&derivation_rows(&compactable_items))?;
        let mut gisted_ids: BTreeSet<MemoryId> = BTreeSet::new();
        for schema in &schemas {
            summarised.push(SummaryRecord {
                id: schema.id.clone(),
                topic: schema.topic.clone(),
                gist: schema.gist.clone(),
                source_ids: schema.source_ids.clone(),
                token_count: schema.token_count,
            });
            gisted_ids.extend(schema.source_ids.iter().cloned());
        }
        let mut next_items: Vec<ContextItem> = Vec::new();
        let mut next_classes: Vec<Class> = Vec::new();
        for (item, class) in items.iter().zip(&classes) {
            if *class == Class::Compactable {
                if let Some(id) = &item.id {
                    if gisted_ids.contains(id) {
                        continue;
                    }
                }
            }
            next_items.push(item.clone());
            next_classes.push(*class);
        }
        for schema in &schemas {
            next_items.push(gist_item(schema));
            next_classes.push(Class::Compactable);
        }
        if packed_usage(&next_items, counter, &pack_config) as f64 > TAU_HARD * max_tokens as f64 {
            level = 2;
        }
        working = next_items;
        working_classes = next_classes;
    }

    if level == 2 {
        // Two-stage packing: the protected/pinned set first against the full
        // budget (never compacted; over-budget non-pinned items are reported in
        // ``dropped``), then the compactable detail (gists included) against
        // the remaining budget (whatever it cannot carry is pruned).
        let mut must_keep: Vec<ContextItem> = Vec::new();
        let mut optional: Vec<ContextItem> = Vec::new();
        for (item, class) in working.iter().zip(&working_classes) {
            match class {
                Class::Pinned | Class::Canonical | Class::Protected => must_keep.push(item.clone()),
                Class::Compactable => optional.push(item.clone()),
            }
        }
        let packed_must = pack_with(&must_keep, budget, counter, &pack_config, &pinned_pred);
        let dropped: Vec<DroppedItem> = packed_must.dropped.clone();
        let remaining = max_tokens.saturating_sub(packed_must.tokens_used);
        let packed_optional =
            build_context_with(&optional, TokenBudget::new(remaining), counter, &pack_config);
        for entry in &packed_optional.dropped {
            pruned.push(PrunedEntry {
                id: entry.item.id.clone(),
                kind: entry.item.kind_of(),
                reason: entry.reason,
                source_ids: entry.item.source_ids.clone(),
            });
        }
        let tokens_used = packed_must.tokens_used + packed_optional.tokens_used;
        let text = join_non_empty([packed_must.text.as_str(), packed_optional.text.as_str()]);
        let truncated = !dropped.is_empty() || !pruned.is_empty() || tokens_used > max_tokens;
        let mut bundle_items = packed_must.items;
        bundle_items.extend(packed_optional.items);
        return Ok(CompactionResult {
            mode: CompactionMode::StructureAware,
            bundle: ContextBundle {
                text,
                items: bundle_items,
                dropped,
                tokens_used,
                max_tokens,
                truncated,
            },
            compaction: CompactionRecord {
                summarised,
                pruned,
                retracted,
                level,
            },
        });
    }

    // Levels 0 and 1: the measured usage fits the budget, so the single
    // packing pass includes everything; anything the pass still dropped is
    // reported (compactable detail as pruned, everything else as dropped).
    let packed = pack_with(&working, budget, counter, &pack_config, &pinned_pred);
    let mut dropped: Vec<DroppedItem> = Vec::new();
    for entry in packed.dropped {
        if classify(&entry.item, &pinned_ids, &kinds) == Class::Compactable {
            pruned.push(PrunedEntry {
                id: entry.item.id.clone(),
                kind: entry.item.kind_of(),
                reason: entry.reason,
                source_ids: entry.item.source_ids.clone(),
            });
        } else {
            dropped.push(entry);
        }
    }
    let truncated = !dropped.is_empty() || !pruned.is_empty() || packed.tokens_used > max_tokens;
    Ok(CompactionResult {
        mode: CompactionMode::StructureAware,
        bundle: ContextBundle {
            text: packed.text,
            items: packed.items,
            dropped,
            tokens_used: packed.tokens_used,
            max_tokens: packed.max_tokens,
            truncated,
        },
        compaction: CompactionRecord {
            summarised,
            pruned,
            retracted,
            level,
        },
    })
}

// ---------------------------------------------------------------------------
// Bi-temporal invalidation reading
// ---------------------------------------------------------------------------

/// The shipped resolution rule over the pool: every ordered pair is decided,
/// binding verdicts (`contradiction`, `temporal_change`) record against the
/// earlier memory, the last binding decision per id wins and entries are
/// ordered by id asc. The clock-derived transaction stamp is dropped so the
/// record stays byte-identical for identical inputs.
fn retracted_records(pool: &[ContextItem]) -> Vec<RetractedEntry> {
    let mut latest: BTreeMap<MemoryId, RetractedEntry> = BTreeMap::new();
    for reference_index in 0..pool.len() {
        for candidate_index in (reference_index + 1)..pool.len() {
            let (earlier, later) = order_pair(&pool[reference_index], &pool[candidate_index]);
            if let Some(entry) = decide_pair(earlier, later) {
                latest.insert(entry.id.clone(), entry);
            }
        }
    }
    latest.into_values().collect()
}

/// `created_at` orders the pair whenever both memories carry one; on a tie,
/// and when either lacks a date, the reference memory stays earlier.
fn order_pair<'a>(reference: &'a ContextItem, candidate: &'a ContextItem) -> (&'a ContextItem, &'a ContextItem) {
    match (reference.timestamp_ms, candidate.timestamp_ms) {
        (Some(reference_at), Some(candidate_at)) if candidate_at < reference_at => {
            (candidate, reference)
        }
        _ => (reference, candidate),
    }
}

fn decide_pair(earlier: &ContextItem, later: &ContextItem) -> Option<RetractedEntry> {
    let (Some(src_id), Some(dst_id)) = (&earlier.id, &later.id) else {
        return None;
    };
    if src_id == dst_id {
        return None;
    }
    let (Some(earlier_features), Some(later_features)) = (
        extract_claim_features(&earlier.content),
        extract_claim_features(&later.content),
    ) else {
        return None;
    };
    let pair = classify_pair(&earlier_features, &later_features);
    let (verdict, relation, weight) =
        if pair.verdict == ConflictVerdict::Unknown
            && windowed_succession(
                &earlier_features,
                &later_features,
                earlier.timestamp_ms,
                later.timestamp_ms,
            )
        {
            (
                ConflictVerdict::TemporalChange,
                Some(RelationKind::Supersedes),
                1.0,
            )
        } else {
            (pair.verdict, pair.relation, pair.weight)
        };
    if !matches!(
        verdict,
        ConflictVerdict::Contradiction | ConflictVerdict::TemporalChange
    ) {
        return None;
    }
    Some(RetractedEntry {
        id: src_id.clone(),
        kind: verdict,
        relation,
        superseded_by: dst_id.clone(),
        weight,
        valid_at_ms: earlier.timestamp_ms,
        invalid_at_ms: later.timestamp_ms,
    })
}

/// The bi-temporal composition that `rhizoma-intelligence` deliberately leaves
/// to the caller that owns the windows: two readable claims under one predicate
/// key whose record-time moved forward read as a succession. A slot mismatch or
/// an empty subject is not a succession.
fn windowed_succession(
    earlier: &ClaimFeatures,
    later: &ClaimFeatures,
    earlier_at: Option<i64>,
    later_at: Option<i64>,
) -> bool {
    if earlier.subject_key.is_empty() || earlier.subject_key != later.subject_key {
        return false;
    }
    match (earlier.slot, later.slot) {
        (Some(left), Some(right)) if left != right => return false,
        (Some(_), None) | (None, Some(_)) => return false,
        _ => {}
    }
    match (earlier_at, later_at) {
        (Some(before), Some(after)) => after > before,
        _ => false,
    }
}
