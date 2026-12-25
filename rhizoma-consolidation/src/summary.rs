//! Structured summaries with explicit source links (6.1).
//!
//! A summary groups the active records of one scope by `(kind, topic)` — the
//! topic is the record's smallest tag slug, or `untagged` when the record carries
//! no usable tag — and renders one deterministic line per group that names every
//! source record id. `sources` lists every record id in sorted order, so a
//! summary can never reference a record it did not read.
//!
//! An injected [`Completer`] may phrase the summary: when it is present, reports
//! itself available and returns non-blank text, that text is used and the
//! provider is `ai:<name>`; on any error, blank reply or absence the deterministic
//! rendering is used and the provider is `deterministic`. Nothing here reads a
//! clock: `generated_at` is a parameter.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_ai::{Completer, CompletionRequest};
use rhizoma_domain::{MemoryId, MemoryKind, MemoryRecord, MemoryStatus, Scope, Timestamp};
use serde::{Deserialize, Serialize};

use crate::error::ConsolidationResult;
use crate::policy::ConsolidationPolicy;
use crate::promotion::slug;

/// Topic of a record that carries no usable tag.
pub const UNTAGGED_TOPIC: &str = "untagged";
/// Provider name reported when the deterministic rendering was used.
pub const DETERMINISTIC_PROVIDER: &str = "deterministic";

/// One summary group with its explicit source links.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryEntry {
    /// Record kind of the group.
    pub kind: MemoryKind,
    /// Topic (tag slug or `untagged`).
    pub topic: String,
    /// Sorted record ids of the group.
    pub record_ids: Vec<MemoryId>,
}

/// One structured summary of a scope's active records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredSummary {
    /// Scope summarized.
    pub scope: Scope,
    /// Injected instant the summary was generated at.
    pub generated_at: Timestamp,
    /// Number of summarized records.
    pub record_count: usize,
    /// Summary groups, ordered by `(kind, topic)`.
    pub entries: Vec<SummaryEntry>,
    /// Every source record id, sorted ascending.
    pub sources: Vec<MemoryId>,
    /// Rendered summary text with explicit source links.
    pub text: String,
    /// `deterministic` or `ai:<name>`.
    pub provider: String,
}

fn topic_of(record: &MemoryRecord) -> String {
    record
        .tags
        .iter()
        .map(|tag| slug(tag))
        .find(|slug| !slug.is_empty())
        .unwrap_or_else(|| UNTAGGED_TOPIC.to_string())
}

/// Builds the deterministic structured summary of the active records in `scope`.
pub fn summarize(
    records: &[MemoryRecord],
    scope: &Scope,
    policy: &ConsolidationPolicy,
    now: Timestamp,
) -> ConsolidationResult<StructuredSummary> {
    summarize_with(records, scope, policy, now, None)
}

/// Builds the structured summary, optionally phrased by an injected completer.
pub fn summarize_with(
    records: &[MemoryRecord],
    scope: &Scope,
    policy: &ConsolidationPolicy,
    now: Timestamp,
    completer: Option<&dyn Completer>,
) -> ConsolidationResult<StructuredSummary> {
    policy.validate()?;
    let mut active: Vec<&MemoryRecord> = records
        .iter()
        .filter(|record| record.status == MemoryStatus::Active && record.scope == *scope)
        .collect();
    active.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));

    let mut grouped: BTreeMap<(MemoryKind, String), BTreeSet<MemoryId>> = BTreeMap::new();
    for record in &active {
        grouped
            .entry((record.kind, topic_of(record)))
            .or_default()
            .insert(record.id.clone());
    }
    let entries: Vec<SummaryEntry> = grouped
        .into_iter()
        .map(|((kind, topic), ids)| SummaryEntry {
            kind,
            topic,
            record_ids: ids.into_iter().collect(),
        })
        .collect();
    let sources: Vec<MemoryId> = active.iter().map(|record| record.id.clone()).collect();

    let mut text = format!(
        "summary: {} records in {} groups",
        active.len(),
        entries.len()
    );
    for entry in &entries {
        let ids: Vec<&str> = entry
            .record_ids
            .iter()
            .map(|id| id.as_str())
            .collect();
        text.push_str(&format!(
            "\n- [{}] {}: {}",
            entry.kind.as_str(),
            entry.topic,
            ids.join(", ")
        ));
    }
    let mut provider = DETERMINISTIC_PROVIDER.to_string();
    if let Some(completer) = completer {
        if completer.is_available() {
            let prompt = format!(
                "Summarize these memory groups in one sentence, keeping every source id:\n{text}"
            );
            if let Ok(completion) = completer.complete(&CompletionRequest::new(prompt)) {
                let trimmed = completion.text.trim();
                if !trimmed.is_empty() {
                    text = trimmed.to_string();
                    provider = format!("ai:{}", completer.name());
                }
            }
        }
    }

    Ok(StructuredSummary {
        scope: scope.clone(),
        generated_at: now,
        record_count: active.len(),
        entries,
        sources,
        text,
        provider,
    })
}
