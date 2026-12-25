//! Deterministic token-budgeted packing (migrated from the audited
//! `src/rhizoma/context/context_builder.py`).
//!
//! The audited contract, preserved head for head:
//!
//! - **Priority order:** relevance score desc, then trust desc, then recency
//!   desc, then original input index asc, so ties are deterministic.
//! - **Strict budget:** an item is included only while it fits the remaining
//!   budget; one that does not fit is dropped and iteration continues, so a
//!   smaller later item may still fit. A zero budget yields an empty packet
//!   with every candidate dropped for budget.
//! - **Dedup:** duplicate ids and duplicate normalized contents are emitted
//!   once, the higher-priority occurrence winning; later duplicates are
//!   reported dropped. Items without an id are not id-deduplicated and blank
//!   content is not content-deduplicated.
//! - **Rendering:** sections carry `Title: ...`, `ID: ...` (when
//!   [`PackConfig::include_ids`]) and the content, joined by a blank line, and
//!   the token counter is charged for exactly that rendered text
//!   ([`item_token_share`] is the public seam that recomputes it).
//!
//! On top of the audited contract this crate adds the two things the roadmap
//! requires: **pinned items are never dropped** and the packet carries
//! **explicit budget accounting** (`used`, `dropped`, `truncated`).
//!
//! Pinned reservation rule, stated so it is not mistaken for a bug: pinned
//! items are packed first, in priority order, and charged their full cost;
//! non-pinned items are then packed against what remains of the budget, in
//! priority order. Output order is always the audited priority order (pinned
//! items are not reordered to the front). The budget is therefore a strict
//! ceiling for every non-pinned inclusion, and the only allowed overrun is the
//! **pinned floor** ([`pinned_floor`]): pinned items are never dropped, so when
//! the pinned set alone costs more than the budget the packet keeps them and
//! marks itself with `truncated` and [`ContextBundle::over_budget`].

use std::collections::HashSet;

use rhizoma_domain::MemoryId;
use rhizoma_observability::{RecordKind, RecordOutcome};
use rhizoma_retrieval::{SearchHit, UsageEmission};
use serde::{Deserialize, Serialize};

use crate::item::{ContextItem, normalized_content, render_section};
use crate::tokens::{HeuristicTokenCounter, TokenBudget, TokenCounter};

/// Why a candidate item is not part of the packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    /// The item did not fit the remaining token budget.
    Budget,
    /// A higher-priority item already carried the same id or normalized content.
    Duplicate,
}

impl DropReason {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Budget => "budget",
            Self::Duplicate => "duplicate",
        }
    }
}

/// One candidate item that was excluded from the packet, with its reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DroppedItem {
    /// The excluded candidate, unchanged.
    pub item: ContextItem,
    /// Why it was excluded.
    pub reason: DropReason,
}

/// The explicit budget accounting of one assembled packet.
///
/// `used` is the tokens the included sections cost, `limit` the budget the
/// packet was built against, `dropped` how many candidates were excluded
/// (duplicates or over budget) and `truncated` whether the packet is not the
/// full candidate set (anything dropped, or a pinned overrun).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetAccounting {
    /// Tokens the included sections cost.
    pub used: usize,
    /// The budget the packet was built against.
    pub limit: usize,
    /// How many candidates were excluded from the packet.
    pub dropped: usize,
    /// Whether the packet is not the full candidate set.
    pub truncated: bool,
}

/// The assembled context packet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextBundle {
    /// The assembled context: included sections joined by a blank line, in
    /// priority order.
    pub text: String,
    /// The included items, in output (priority) order.
    pub items: Vec<ContextItem>,
    /// The excluded candidates, with their reasons, in priority order.
    pub dropped: Vec<DroppedItem>,
    /// Tokens the included sections cost.
    pub tokens_used: usize,
    /// The budget the packet was built against.
    pub max_tokens: usize,
    /// Whether the packet is not the full candidate set.
    pub truncated: bool,
}

impl ContextBundle {
    /// The explicit budget accounting of this packet.
    #[must_use]
    pub fn accounting(&self) -> BudgetAccounting {
        BudgetAccounting {
            used: self.tokens_used,
            limit: self.max_tokens,
            dropped: self.dropped.len(),
            truncated: self.truncated,
        }
    }

    /// Whether the packet exceeds its budget. Only possible when the pinned
    /// items alone cost more than the budget, since pinned items are never
    /// dropped.
    #[must_use]
    pub fn over_budget(&self) -> bool {
        self.tokens_used > self.max_tokens
    }

    /// Whether the packet carries no item.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Packing options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackConfig {
    /// When true, each section carries its item's `ID:` line (the audited
    /// `include_ids`).
    pub include_ids: bool,
}

impl Default for PackConfig {
    fn default() -> Self {
        Self { include_ids: true }
    }
}

/// The token cost [`build_context`] charges for one item's section: the
/// rendered section counted by `counter`. Public seam so a caller can recompute
/// a per-item share without reaching into private helpers.
#[must_use]
pub fn item_token_share(
    item: &ContextItem,
    include_header: bool,
    counter: &dyn TokenCounter,
) -> usize {
    counter.count(&render_section(item, include_header))
}

/// The audited priority comparison: score desc, trust desc, recency desc,
/// input index asc.
fn priority_cmp(
    a: &ContextItem,
    a_index: usize,
    b: &ContextItem,
    b_index: usize,
) -> std::cmp::Ordering {
    b.relevance()
        .total_cmp(&a.relevance())
        .then_with(|| b.trust_signal().total_cmp(&a.trust_signal()))
        .then_with(|| b.recency_ms().cmp(&a.recency_ms()))
        .then_with(|| a_index.cmp(&b_index))
}

/// The cost the pinned set alone reserves: pinned items in priority order,
/// deduplicated by id and normalized content, summed.
///
/// This is the only amount by which [`ContextBundle::tokens_used`] may exceed
/// the budget, and only when the floor itself exceeds it.
#[must_use]
pub fn pinned_floor(
    items: &[ContextItem],
    counter: &dyn TokenCounter,
    config: &PackConfig,
) -> usize {
    pinned_floor_with(items, counter, config, &|item| item.pinned)
}

/// [`pinned_floor`] over a caller-supplied pinned predicate (used by the
/// compaction ladder, where the pinned set also names ids).
pub(crate) fn pinned_floor_with(
    items: &[ContextItem],
    counter: &dyn TokenCounter,
    config: &PackConfig,
    is_pinned: &dyn Fn(&ContextItem) -> bool,
) -> usize {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| priority_cmp(&items[a], a, &items[b], b));
    let mut seen_ids: HashSet<MemoryId> = HashSet::new();
    let mut seen_contents: HashSet<String> = HashSet::new();
    let mut total = 0usize;
    for index in order {
        let item = &items[index];
        if !is_pinned(item) {
            continue;
        }
        if let Some(id) = &item.id {
            if seen_ids.contains(id) {
                continue;
            }
        }
        let normalized = normalized_content(&item.content);
        if !normalized.is_empty() && seen_contents.contains(&normalized) {
            continue;
        }
        if let Some(id) = &item.id {
            seen_ids.insert(id.clone());
        }
        if !normalized.is_empty() {
            seen_contents.insert(normalized);
        }
        total += item_token_share(item, config.include_ids, counter);
    }
    total
}

/// Packs `items` into `budget` with the default heuristic counter and `include_ids`.
#[must_use]
pub fn build_context(items: &[ContextItem], budget: TokenBudget) -> ContextBundle {
    build_context_with(
        items,
        budget,
        &HeuristicTokenCounter,
        &PackConfig::default(),
    )
}

/// Packs `items` into `budget` with an optional usage emission handle
/// (usage-telemetry T3): when the handle is present, the assembled packet
/// appends one best-effort usage record (kind `context`, the packet kept only
/// as its digest, the caller-supplied instant and scopes). The outcome is
/// derived from the packet: empty → `abstain`, over budget → `degraded`,
/// otherwise `ok`. Every ledger refusal is swallowed and never fails the
/// assembly; with `None` the call is identical to [`build_context`].
#[must_use]
pub fn build_context_with_usage(
    items: &[ContextItem],
    budget: TokenBudget,
    usage: Option<&UsageEmission>,
) -> ContextBundle {
    build_context_with_usage_and_config(
        items,
        budget,
        &HeuristicTokenCounter,
        &PackConfig::default(),
        usage,
    )
}

/// The config-aware counterpart of [`build_context_with_usage`]
/// (usage-telemetry T3b advisory R3-001): the emission seam packs with the
/// caller's own counter and packing config instead of the shipped defaults,
/// so a configured caller (for example a `ContextAssembler` carrying a
/// non-default `PackConfig`) produces the same bundle through the usage path
/// as through the plain path, with `None` and with `Some` alike. The emission
/// itself is identical: one best-effort record per call, refusals swallowed.
#[must_use]
pub fn build_context_with_usage_and_config(
    items: &[ContextItem],
    budget: TokenBudget,
    counter: &dyn TokenCounter,
    config: &PackConfig,
    usage: Option<&UsageEmission>,
) -> ContextBundle {
    let bundle = build_context_with(items, budget, counter, config);
    if let Some(usage) = usage {
        let outcome = if bundle.is_empty() {
            RecordOutcome::Abstain
        } else if bundle.over_budget() {
            RecordOutcome::Degraded
        } else {
            RecordOutcome::Ok
        };
        usage.emit(RecordKind::Context, outcome, &bundle.text, &[], 0.0);
    }
    bundle
}

/// Packs `items` into `budget` with an injected counter and options.
#[must_use]
pub fn build_context_with(
    items: &[ContextItem],
    budget: TokenBudget,
    counter: &dyn TokenCounter,
    config: &PackConfig,
) -> ContextBundle {
    pack_with(items, budget, counter, config, &|item| item.pinned)
}

/// Packs ranked retrieval hits: the audited `build_context` over `SearchHit`
/// results (`hybrid_score` is the score).
#[must_use]
pub fn build_context_from_hits(hits: &[SearchHit], budget: TokenBudget) -> ContextBundle {
    let items: Vec<ContextItem> = hits.iter().map(ContextItem::from_hit).collect();
    build_context(&items, budget)
}

/// The one packing implementation: everything else delegates here.
pub(crate) fn pack_with(
    items: &[ContextItem],
    budget: TokenBudget,
    counter: &dyn TokenCounter,
    config: &PackConfig,
    is_pinned: &dyn Fn(&ContextItem) -> bool,
) -> ContextBundle {
    let max_tokens = budget.max_tokens();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| priority_cmp(&items[a], a, &items[b], b));

    let mut seen_ids: HashSet<MemoryId> = HashSet::new();
    let mut seen_contents: HashSet<String> = HashSet::new();
    let mut slots: Vec<Option<(ContextItem, String)>> = vec![None; items.len()];
    let mut dropped: Vec<(usize, DroppedItem)> = Vec::new();
    let mut tokens_used = 0usize;

    for pinned_pass in [true, false] {
        for (position, &index) in order.iter().enumerate() {
            let item = &items[index];
            let pinned = is_pinned(item);
            if pinned != pinned_pass {
                continue;
            }
            if let Some(id) = &item.id {
                if seen_ids.contains(id) {
                    dropped.push((
                        position,
                        DroppedItem {
                            item: item.clone(),
                            reason: DropReason::Duplicate,
                        },
                    ));
                    continue;
                }
            }
            let normalized = normalized_content(&item.content);
            if !normalized.is_empty() && seen_contents.contains(&normalized) {
                dropped.push((
                    position,
                    DroppedItem {
                        item: item.clone(),
                        reason: DropReason::Duplicate,
                    },
                ));
                continue;
            }
            let section = render_section(item, config.include_ids);
            let cost = counter.count(&section);
            // A zero budget is the degenerate case: every non-pinned candidate
            // is dropped for budget, even a zero-cost one; pinned items are
            // never dropped.
            if !pinned && (max_tokens == 0 || !budget.fits(tokens_used, cost)) {
                dropped.push((
                    position,
                    DroppedItem {
                        item: item.clone(),
                        reason: DropReason::Budget,
                    },
                ));
                continue;
            }
            if let Some(id) = &item.id {
                seen_ids.insert(id.clone());
            }
            if !normalized.is_empty() {
                seen_contents.insert(normalized);
            }
            tokens_used += cost;
            slots[position] = Some((item.clone(), section));
        }
    }

    let mut out_items = Vec::new();
    let mut sections = Vec::new();
    for (item, section) in slots.into_iter().flatten() {
        out_items.push(item);
        sections.push(section);
    }
    dropped.sort_by_key(|(position, _)| *position);
    let dropped: Vec<DroppedItem> = dropped.into_iter().map(|(_, entry)| entry).collect();
    let truncated = !dropped.is_empty() || tokens_used > max_tokens;

    ContextBundle {
        text: sections.join("\n\n"),
        items: out_items,
        dropped,
        tokens_used,
        max_tokens,
        truncated,
    }
}
