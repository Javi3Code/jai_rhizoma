//! The context candidate item and its audited rendering, dedup normalization
//! and priority signals.
//!
//! The audited `context_builder` consumes mappings shaped like `smart_search`
//! results (`id`, `title`, `content`, `score`/`hybrid_score`/`fusion_score`,
//! `trust`, `timestamp`/`created_at`/`updated_at`, `kind`/`layer`, `source`,
//! `source_ids`, `tags`). [`ContextItem`] is that shape as one typed value, and
//! it converts from a ranked [`SearchHit`] and from a canonical [`MemoryRecord`].

use rhizoma_domain::{MemoryId, MemoryRecord};
use rhizoma_retrieval::SearchHit;
use serde::{Deserialize, Serialize};

/// The provenance sources the audited compaction contract treats as canonical:
/// the only `source` values stamped by the authoritative adapters.
pub const CANONICAL_SOURCES: [&str; 2] = ["knowledge", "ontology"];

/// The identifier prefix the audited schema derivation gives every derived
/// gist: a derived gist is canonical by construction and citable.
pub const CANONICAL_SCHEMA_PREFIX: &str = "schema:";

/// One candidate item of a context packet.
///
/// Every field mirrors one input key of the audited `context_builder`; the
/// priority order is the audited one: relevance score desc, then trust desc,
/// then recency desc, then input index asc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextItem {
    /// Stable record identifier (the audited `id`). Items without one are not
    /// id-deduplicated.
    pub id: Option<MemoryId>,
    /// Short title (the audited `title`); empty when absent.
    pub title: String,
    /// Canonical text content (the audited `content`).
    pub content: String,
    /// Relevance score, the first priority dimension (audited `score` /
    /// `hybrid_score` / `fusion_score` chain; [`ContextItem::from_hit`] reads
    /// `hybrid_score`).
    pub score: f64,
    /// Trust signal, the second priority dimension (audited `trust`).
    pub trust: f64,
    /// Recency instant in Unix milliseconds (audited `timestamp` /
    /// `created_at` / `updated_at`); `None` sorts as oldest (`0`).
    pub timestamp_ms: Option<i64>,
    /// Pinned items are never dropped by packing and never compacted or
    /// pruned by the compaction ladder.
    pub pinned: bool,
    /// Memory kind declared by the record (audited `kind`).
    pub kind: Option<String>,
    /// Legacy kind fallback (audited `layer`), read only when `kind` declares
    /// nothing usable.
    pub layer: Option<String>,
    /// Provenance source (audited `source`); [`CANONICAL_SOURCES`] are the
    /// canonical signals.
    pub source: Option<String>,
    /// Derivation provenance of a gist (the audited `source_ids`).
    pub source_ids: Vec<MemoryId>,
    /// Tags (audited `tags`), used by the episode->gist derivation.
    pub tags: Vec<String>,
}

impl ContextItem {
    /// A content-only item: no id, no title, score `0.0`, trust `0.0`, not
    /// pinned, no kind, no source.
    #[must_use]
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            id: None,
            title: String::new(),
            content: content.into(),
            score: 0.0,
            trust: 0.0,
            timestamp_ms: None,
            pinned: false,
            kind: None,
            layer: None,
            source: None,
            source_ids: Vec::new(),
            tags: Vec::new(),
        }
    }

    /// Sets the item identifier.
    #[must_use]
    pub fn with_id(mut self, id: MemoryId) -> Self {
        self.id = Some(id);
        self
    }

    /// Sets the item title.
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Sets the relevance score.
    #[must_use]
    pub fn with_score(mut self, score: f64) -> Self {
        self.score = score;
        self
    }

    /// Sets the trust signal.
    #[must_use]
    pub fn with_trust(mut self, trust: f64) -> Self {
        self.trust = trust;
        self
    }

    /// Sets the recency instant, in Unix milliseconds.
    #[must_use]
    pub fn with_timestamp_ms(mut self, timestamp_ms: i64) -> Self {
        self.timestamp_ms = Some(timestamp_ms);
        self
    }

    /// Marks the item pinned (never dropped, never compacted).
    #[must_use]
    pub fn with_pinned(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    /// Sets the declared kind.
    #[must_use]
    pub fn with_kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = Some(kind.into());
        self
    }

    /// Sets the legacy kind fallback.
    #[must_use]
    pub fn with_layer(mut self, layer: impl Into<String>) -> Self {
        self.layer = Some(layer.into());
        self
    }

    /// Sets the provenance source.
    #[must_use]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Sets the derivation provenance ids.
    #[must_use]
    pub fn with_source_ids(mut self, source_ids: Vec<MemoryId>) -> Self {
        self.source_ids = source_ids;
        self
    }

    /// Sets the tags.
    #[must_use]
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    /// Converts a ranked retrieval hit: the score is `hybrid_score` (the only
    /// ordering key of the frozen result contract), trust `0.0` and no
    /// timestamp.
    #[must_use]
    pub fn from_hit(hit: &SearchHit) -> Self {
        Self {
            id: Some(hit.id.clone()),
            title: hit.title.clone(),
            content: hit.content.clone(),
            score: hit.hybrid_score,
            trust: 0.0,
            timestamp_ms: None,
            pinned: false,
            kind: None,
            layer: None,
            source: Some(hit.provider.clone()),
            source_ids: Vec::new(),
            tags: Vec::new(),
        }
    }

    /// Converts a canonical memory record: score is `importance`, trust is
    /// `confidence`, recency is `updated_at`, the kind is the taxonomy kind and
    /// the source is the record's provenance system.
    #[must_use]
    pub fn from_record(record: &MemoryRecord) -> Self {
        let title = record
            .metadata
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        Self {
            id: Some(record.id.clone()),
            title,
            content: record.content.clone(),
            score: record.importance,
            trust: record.confidence,
            timestamp_ms: Some(record.updated_at.millis()),
            pinned: false,
            kind: Some(record.kind.as_str().to_string()),
            layer: None,
            source: Some(record.provenance.source.system.clone()),
            source_ids: Vec::new(),
            tags: record.tags.iter().cloned().collect(),
        }
    }

    /// The relevance signal as a finite number: a non-finite score sorts as
    /// `0.0`, exactly like a missing score in the audited builder.
    #[must_use]
    pub fn relevance(&self) -> f64 {
        if self.score.is_finite() {
            self.score
        } else {
            0.0
        }
    }

    /// The trust signal as a finite number: non-finite sorts as `0.0`.
    #[must_use]
    pub fn trust_signal(&self) -> f64 {
        if self.trust.is_finite() {
            self.trust
        } else {
            0.0
        }
    }

    /// The recency signal in Unix milliseconds; absent sorts as oldest (`0`).
    #[must_use]
    pub fn recency_ms(&self) -> i64 {
        self.timestamp_ms.unwrap_or(0)
    }

    /// The declared kind: `kind` first, `layer` as fallback, trimmed and
    /// lowercased; `None` when the item declares no usable kind (compaction
    /// never guesses).
    #[must_use]
    pub fn kind_of(&self) -> Option<String> {
        for value in [self.kind.as_deref(), self.layer.as_deref()]
            .into_iter()
            .flatten()
        {
            let trimmed = value.trim().to_lowercase();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
        None
    }

    /// Whether the item carries one of the two audited canonical signals: a
    /// `schema:` identifier (a derived gist) or a durable provenance source.
    #[must_use]
    pub fn is_canonical(&self) -> bool {
        if let Some(id) = &self.id {
            if id.as_str().starts_with(CANONICAL_SCHEMA_PREFIX) {
                return true;
            }
        }
        self.source
            .as_deref()
            .is_some_and(|source| CANONICAL_SOURCES.contains(&source))
    }
}

impl From<&SearchHit> for ContextItem {
    fn from(hit: &SearchHit) -> Self {
        Self::from_hit(hit)
    }
}

impl From<SearchHit> for ContextItem {
    fn from(hit: SearchHit) -> Self {
        Self::from_hit(&hit)
    }
}

/// The audited dedup normalization: whitespace-collapsed, lowercased form used
/// for content deduplication.
///
/// The audited Python builder uses `str.casefold()`; Rust's standard library
/// has no full case-folding table, so `str::to_lowercase` is used. The two
/// agree on ASCII and on ordinary Latin text and differ only on case-folding
/// specials such as `ß`.
#[must_use]
pub fn normalized_content(content: &str) -> String {
    content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Renders one item's section exactly as the audited builder does:
/// `Title: <title>` when the title is non-empty, `ID: <id>` when `include_ids`
/// is true and the item carries an id, then the content, joined by newlines.
#[must_use]
pub fn render_section(item: &ContextItem, include_ids: bool) -> String {
    let mut lines: Vec<String> = Vec::new();
    if !item.title.is_empty() {
        lines.push(format!("Title: {}", item.title));
    }
    if include_ids {
        if let Some(id) = &item.id {
            lines.push(format!("ID: {id}"));
        }
    }
    lines.push(item.content.clone());
    lines.join("\n")
}
